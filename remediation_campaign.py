#!/usr/bin/env python3
"""Fresh, development-only campaign. Run as a controller or isolated worker."""
import os, sys, json, time, math, signal, subprocess, traceback, hashlib, shutil, fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
CAMPAIGN='research_remediation_20261129'
PREVIOUS='research_structured_20261127'
DS={'cvd':('cvd_v2_nodbp','cvd_v2_fidelity','src/refined_v2/hpo_fidelity.py'),
    'diabetes':('diabetes_v1','diabetes_fidelity','src/hpo_fidelity.py')}
NEURAL=['tvae','tabddpm','ctgan']
CPU=['smotenc','synthpop','independent_marginals','gaussian_copula','chow_liu','mixed_gmm','ganblrpp','ganblrpp_calibrated']
MODELS=NEURAL+CPU
SEEDS=[481,54363,73129]
FINAL=[42,43,44]
PY=ROOT/'.venv/bin/python'
def stamp(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n'); tmp.replace(p)
def event(p,kind,**kw):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f: f.write(json.dumps(dict(timestamp_utc=stamp(),kind=kind,**kw),allow_nan=False,default=str)+'\n')
def paths(ds):
    version,family,script=DS[ds]; w=ROOT/ds
    return w,w/'results/generators'/family/CAMPAIGN,w/'data/processed'/version,w/script
def plan(ds):
    w,out,data,script=paths(ds); old=out.parent/PREVIOUS
    old_design=read(old/'structured_design.json')['models']
    design={}
    for m in MODELS:
        if m=='smotenc':
            rows=[dict(label=f'k={k}',params={'k_neighbors':k}) for k in [3,5,10,15]]
        elif m=='synthpop':
            rows=[dict(label=f'{o}, bucket={b}, proper={p}',params=dict(order=o,minbucket=b,proper=p))
                  for o in ['target_first','target_last'] for b,p in [(5,False),(15,False),(30,False),(15,True)]]
        else:
            incumbent=read(old/m/'tuning/final_manifest.json')['best_params']
            # All prior designs are refitted from scratch; previous scores are not imported.
            rows=[dict(label='Previous incumbent refit',params=incumbent),*old_design[m]]
            extras={
                'tvae':[dict(epochs=150,batch_size=256,embedding_dim=256,compress_width=512,decompress_width=512,n_layers=3,loss_factor=4,l2scale=1e-5),
                        dict(epochs=300,batch_size=512,embedding_dim=512,compress_width=768,decompress_width=768,n_layers=3,loss_factor=6,l2scale=1e-5),
                        dict(epochs=1800,batch_size=512,loss_factor=6,l2scale=1e-5),
                        dict(epochs=250,batch_size=256,loss_factor=8,l2scale=1e-4)],
                'tabddpm':[dict(steps=80000 if ds=='diabetes' else 60000,lr=1e-4,width=768,batch_size=1024),
                           dict(steps=60000,lr=5e-5,width=512,dropout=.1),dict(steps=40000,width=1024,batch_size=1024,dropout=.1)],
                'ctgan':[dict(epochs=2100 if ds=='diabetes' else 1500,batch_size=512,pac=16),dict(log_frequency=True,batch_size=512,pac=8),dict(g_width=1024,d_width=768,batch_size=1024)],
                'ganblrpp':[dict(epochs=25,warmup_epochs=20),dict(epochs=50,warmup_epochs=25),dict(k=0,epochs=25,warmup_epochs=25)],
                'ganblrpp_calibrated':[dict(n_components=10,alpha=.5),dict(native_blend=.1,epochs=5)],
                'mixed_gmm':[dict(n_components=64 if ds=='diabetes' else 48,reg_covar=1e-4)],
                'chow_liu':[dict(n_bins=24,alpha=.05)],
                'gaussian_copula':[], 'independent_marginals':[]
            }.get(m,[])
            # Short TVAE alternatives evaluated first to detect collapse early.
            extra=[dict(label='Expanded '+str(i+1),params={**incumbent,**p}) for i,p in enumerate(extras)]
            rows=(extra+rows) if m=='tvae' else (rows+extra)
        unique=[]
        for row in rows:
            if row['params'] not in [x['params'] for x in unique]: unique.append(row)
        design[m]=unique
    return dict(campaign=CAMPAIGN,dataset=data.name,models_in_order=MODELS,
                hpo_trial_budgets={m:len(v) for m,v in design.items()},design=design,
                data_hashes=read(data/'manifest.json')['file_hashes'],schema_sha256=sha(data/'schema.json'),
                runner_sha256=sha(Path(__file__)),baseline_sha256=sha(ROOT/'remediation_baselines.py'),
                r_sha256=sha(ROOT/'remediation_synthpop.R'),
                old_source_hashes=read(old/'plan.json')['source_hashes'],
                hpo_seeds=SEEDS,final_fit_seeds=FINAL,
                scoring='Original predictor surrogate (55%) + outcome TV (20%) + worst categorical TV (10%) + outcome pair mean (10%) + undefined pair fraction (5%); feasibility gates for supported-category loss and severe prevalence loss. Robust selection across three seeds.',
                test_untouched=True,created=stamp())
def setup(ds):
    w,out,data,script=paths(ds)
    sys.path.insert(0,str(script.parent))
    import hpo_fidelity as h
    import importlib
    f=importlib.import_module('fidelity_objective' if ds=='diabetes' else 'fidelity_objective_v2')
    return h,f,data
def assess(ref,syn,schema,f):
    import numpy as np, pandas as pd
    from marginal_pairwise_comparison import pairwise,marginals
    syn=f.canonicalize(syn,schema); ref=f.canonicalize(ref,schema)
    q=f.screening_failure(syn,schema)
    if q['invalid_schema_fraction']>0: raise ValueError('Invalid schema rows: '+str(q))
    base,details=f.evaluate_fidelity(ref,syn,schema,pair_rows=6000)
    if not np.isfinite(base) or 'components' not in details: raise ValueError('Invalid base objective')
    num=schema['numerical_columns']; target=schema['target']; cat=schema['categorical_columns']+[target]
    target_ref=float(ref[target].mean()); target_syn=float(syn[target].mean())
    tv=[]
    collapse=[]
    for c in cat:
        a=ref[c].value_counts(normalize=True); b=syn[c].value_counts(normalize=True)
        ix=a.index.union(b.index)
        tv.append(float(.5*abs(a.reindex(ix,fill_value=0)-b.reindex(ix,fill_value=0)).sum()))
        # >=1% reference prevalence and >=30 expected generated observations.
        supported=a[(a>=.01)&(a*len(syn)>=30)]
        for v,p in supported.items():
            if b.get(v,0)==0: collapse.append({'column':c,'level':str(v),'reference_p':float(p)})
    # Use the original association routine; add the outcome and penalise undefined pairs.
    pairs,_,_=pairwise(ref,syn,num,cat,max_rows=6000,seed=8364)
    defined=np.isfinite(pairs.real_association)
    lost=defined & ~np.isfinite(pairs.synthetic_association)
    # Mixed eta returns zero for constant categories; explicitly mark collapsed columns.
    constant={c for c in num+cat if ref[c].nunique()>1 and syn[c].nunique()<2}
    lost=lost | (defined & (pairs.variable_1.isin(constant)|pairs.variable_2.isin(constant)))
    outcome=(pairs.variable_1==target)|(pairs.variable_2==target)
    diff=pairs.absolute_difference.copy(); diff.loc[lost]=1.
    outcome_diff=float(diff[defined & outcome].mean())
    undefined=float(lost.sum()/max(1,defined.sum()))
    gap=abs(target_ref-target_syn)
    # Gates are training safeguards, not framework acceptance rules.
    severe_outcome=gap>max(.03,.5*min(target_ref,1-target_ref)) or not 0<target_syn<1
    feasible=not collapse and not constant and not severe_outcome
    val=.55*base+.20*gap+.10*max(tv)+.10*outcome_diff+.05*undefined
    return dict(score=float(val),feasible=bool(feasible),base=float(base),outcome_tv=gap,outcome_pair_error=outcome_diff,
                max_category_tv=max(tv),undefined_fraction=undefined,constant_columns=sorted(constant),
                collapsed_levels=collapse,real_prevalence=target_ref,synthetic_prevalence=target_syn,screening=q)
def worker(spec):
    import numpy as np,pandas as pd
    from remediation_baselines import smote_sample,synthpop_sample,patch_ganblrpp
    ds,m,seed=spec['ds'],spec['model'],spec['seed']; folder=Path(spec['folder']); folder.mkdir(parents=True,exist_ok=True)
    h,f,data=setup(ds); train,tune,schema,manifest=h.load_data(data,False,42)
    params=spec['params']; final=spec.get('final',False); smoke=spec.get('smoke',False)
    if smoke:
        train=train.sample(n=1200,random_state=42).reset_index(drop=True)
        tune=tune.sample(n=800,random_state=43).reset_index(drop=True)
    fit=pd.concat([train,tune],ignore_index=True) if final else train
    h.seed_everything(seed)
    if m=='smotenc':
        sample=lambda n,s:smote_sample(fit,schema,params,n,s)
        module=None
    elif m=='synthpop':
        sample=lambda n,s:synthpop_sample(fit,schema,params,n,s,folder)
        module=None
    else:
        module=h.get_generator(m,'cuda' if m in NEURAL else 'cpu',data)
        if m=='ganblrpp':
            from arf_compat import get_ganblrpp_class
            get_ganblrpp_class();patch_ganblrpp()
        model,sample=module.fit(fit.copy(deep=True),params,seed,folder,False)
    n=len(fit) if final else (800 if smoke else 8000)
    draws=[]
    if final:
        raw=sample(n,seed+900005); syn=f.canonicalize(raw,schema)
        if module is not None: module.persist(model,folder)
        # Baselines retain configuration and split hashes, not source records or donor rows.
        if len(syn)!=n or list(syn.columns)!=schema['all_columns']: raise ValueError('Bad shape/schema')
        diagnostic=assess(fit,syn,schema,f)
        tmp=folder/'synthetic.csv.tmp'; syn.to_csv(tmp,index=False); tmp.replace(folder/'synthetic.csv')
        write(folder.parent/'final_manifest.json',dict(model=m,dataset=data.name,seed_final=seed,seed_sample=seed+900005,
             best_params=params,best_tune_objective=spec['selection_score'],selection_feasible=spec['selection_feasible'],
             source_file_hashes=manifest['file_hashes'],schema_sha256=sha(data/'schema.json'),synthetic_sha256=sha(folder/'synthetic.csv'),
             source_script_hashes={'remediation_campaign.py':sha(Path(__file__)),'remediation_baselines.py':sha(ROOT/'remediation_baselines.py'),'remediation_synthpop.R':sha(ROOT/'remediation_synthpop.R')},
             fitted_on='TRAIN+TUNE; real TEST sealed',test_not_accessed=True,is_smoke=False,
             generation_checks=diagnostic['screening'],development_diagnostics=diagnostic,synthetic_n=n,created_utc=stamp()))
    else:
        for rep in range(1 if smoke else 2):
            raw=sample(n,seed+77000+rep*739); draws.append(assess(tune,raw,schema,f))
        write(folder/'fidelity_metrics.json',dict(value=float(np.mean([x['score'] for x in draws])),
            feasible=all(x['feasible'] for x in draws),replicate_diagnostics=draws,params=params,seed=seed,smoke=smoke))
def prepare():
    for ds in DS:
        w,out,data,script=paths(ds); p=plan(ds)
        if out.exists(): raise FileExistsError(out)
        for path,digest in p['old_source_hashes'].items():
            if sha(w/path)!=digest: raise RuntimeError('Changed frozen source: '+path)
        write(out/'plan.json',p)
        write(out/'structured_design.json',dict(models=p['design']))
        print(ds,p['hpo_trial_budgets'],flush=True)
def controller(lanes):
    import psutil
    locks=[]
    for ds in DS:
        _,out,_,_=paths(ds)
        for root in [out,out.parent/PREVIOUS]:
            for filename in ['campaign.lock','queue.lock']:
                fh=(root/filename).open('a');fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fh)
        p=read(out/'plan.json')
        assert p['runner_sha256']==sha(Path(__file__))
        assert p['baseline_sha256']==sha(ROOT/'remediation_baselines.py')
        assert p['r_sha256']==sha(ROOT/'remediation_synthpop.R')
        w,_,data,_=paths(ds)
        assert p['schema_sha256']==sha(data/'schema.json')
        for path,digest in p['old_source_hashes'].items(): assert sha(w/path)==digest
    def stopped(out): return (out/'STOP').exists() or (ROOT/'remediation_STOP').exists()
    def job(ds,m,params,seed,folder,lane,final=False,selection=None):
        w,out,_,_=paths(ds)
        result=folder.parent/'final_manifest.json' if final else folder/'fidelity_metrics.json'
        if result.exists(): return read(result)
        if stopped(out): return None
        folder.mkdir(parents=True,exist_ok=True)
        spec=dict(ds=ds,model=m,params=params,seed=seed,folder=str(folder),final=final)
        if final: spec.update(selection_score=selection['score'],selection_feasible=selection['feasible'])
        write(folder/'worker_spec.json',spec)
        env=os.environ.copy(); env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(lane) if m in NEURAL else '',
          OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',
          TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='2',PYTHONUNBUFFERED='1',TF_CPP_MIN_LOG_LEVEL='2')
        state=out/f'state_{lane}.json'; logfile=folder/'worker.log'
        with logfile.open('a') as log:
            p=subprocess.Popen([str(PY),'-u',str(Path(__file__)),'worker',str(folder/'worker_spec.json')],
                               cwd=w,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            reason=None; start=time.monotonic()
            try:
                while p.poll() is None:
                    avail=psutil.virtual_memory().available/2**30
                    disk=shutil.disk_usage(ROOT).free/2**30
                    write(state,dict(status='running',dataset=ds,model=m,seed=seed,phase='final' if final else 'hpo',
                                     pid=p.pid,gpu=lane if m in NEURAL else None,log=str(logfile),ram_available_GiB=avail,updated=stamp()))
                    if stopped(out): reason='operator stop'
                    elif avail<5 or disk<30: reason='resource reserve'
                    elif time.monotonic()-start>(12 if final else 8)*3600: reason='per-fit time cap'
                    if reason: break
                    time.sleep(3)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        write(state,dict(status='idle',updated=stamp(),model=m,last_exit=p.returncode,reason=reason))
        if p.returncode!=0 or reason or not result.exists():
            event(out/'jobs.jsonl','job_failed',model=m,seed=seed,folder=str(folder),reason=reason,exit=p.returncode)
            return None
        event(out/'jobs.jsonl','job_completed',model=m,seed=seed,folder=str(folder),seconds=time.monotonic()-start)
        return read(result)
    def run_model(ds,m,lane):
        _,out,_,_=paths(ds); p=read(out/'plan.json'); base=out/m; tuning=base/'tuning'; ev=tuning/'events.jsonl'
        rows=p['design'][m]; candidates=[]
        for i,row in enumerate(rows):
            if stopped(out):return
            folder=tuning/'trials'/f'trial_{i:04d}'
            r=job(ds,m,row['params'],SEEDS[0],folder,lane)
            if r:
                candidates.append((i,r))
                event(ev,'trial_completed',trial=i,objective=r['value'],feasible=r['feasible'],params=row['params'])
            else:event(ev,'trial_failed',trial=i)
        if not candidates:return
        # Feasible candidates always outrank infeasible ones. No silent infeasible fallback.
        candidates.sort(key=lambda a:(not a[1]['feasible'],a[1]['value'],a[0]))
        shortlist=candidates[:1 if m=='independent_marginals' else 3]
        ranked=[]
        for i,r in shortlist:
            results=[r]
            if m!='independent_marginals':
                for seed in SEEDS[1:]:
                    x=job(ds,m,rows[i]['params'],seed,tuning/'confirmation'/f'trial_{i:04d}'/str(seed),lane)
                    if x: results.append(x)
            if len(results)!=(1 if m=='independent_marginals' else 3):continue
            values=[x['value'] for x in results]
            import statistics
            robust=statistics.mean(values)+.5*(statistics.stdev(values) if len(values)>1 else 0)
            ranked.append(dict(trial=i,score=robust,feasible=all(x['feasible'] for x in results),scores=values,params=rows[i]['params']))
        if not ranked:return
        ranked.sort(key=lambda x:(not x['feasible'],x['score'],x['trial']))
        selection=ranked[0]
        write(tuning/'confirmation_summary.json',ranked); write(tuning/'structured_selection.json',selection)
        write(tuning/'study_summary.json',dict(best_params=selection['params'],best_score=selection['score'],best_trial_number=selection['trial'],feasible=selection['feasible'],trials_complete=len(candidates)))
        if not selection['feasible']:
            event(ev,'no_feasible_candidate',note='Final samples retained as explicitly flagged failed-fit diagnostic, not successful model.')
        for seed in (FINAL[:1] if m=='independent_marginals' else FINAL):
            dest=tuning if seed==42 else base/f'replicate_{seed-41:02d}'
            r=job(ds,m,selection['params'],seed,dest/'final',lane,True,selection)
            if r:event(ev,'final_completed',seed=seed,feasible=selection['feasible'])
    def lane_run(lane,tasks):
        for ds,m in tasks:
            try:run_model(ds,m,lane)
            except Exception as e:
                traceback.print_exc();event(paths(ds)[1]/'jobs.jsonl','controller_error',model=m,error=str(e))
        print('Lane finished',lane,flush=True)
    tasks={0:[('cvd',m) for m in NEURAL],1:[('diabetes',m) for m in NEURAL],
           'cpu':[(ds,m) for m in CPU for ds in DS]}
    with ThreadPoolExecutor(max_workers=len(lanes)) as ex:
        fs=[ex.submit(lane_run,l,tasks[l]) for l in lanes]
        for x in fs:x.result()
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':worker(read(Path(sys.argv[2])))
    elif sys.argv[1]=='run':controller([0,1,'cpu'])

