#!/usr/bin/env python3
"""Regenerate research final samples from trusted local fits, with atomic CSV replacement.
No test rows are read. Historical small-sample manifests are archived, not old CSVs.
Run inventory / queue / worker / status. Each worker has an exclusive run lock.
"""
import argparse, collections, csv, datetime, fcntl, hashlib, importlib, io, json, os, pathlib, subprocess, sys, time, traceback
ROOT=pathlib.Path(__file__).resolve().parent
N=1_000_000
LOG=ROOT/'million_regeneration_20261206'
SCHEMAS={'cvd':('cvd_v2_fidelity','cvd_v2_nodbp'),'diabetes':('diabetes_fidelity','diabetes_v1')}
GPU={'ctgan','tvae','tabddpm'}
REFIT={'smotenc','synthpop'}
PRIORITY={'research_structured_20261127':0,'research_remediation_20261129':1}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def write(p,x):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=str)+'\n');os.replace(tmp,p)
def inventory():
    cases=[]
    for ds,(family,version) in SCHEMAS.items():
        base=ROOT/ds/'results/generators'/family
        for p in sorted(base.glob('research*/**/final/synthetic.csv')):
            run=p.parent.parent; mf=run/'final_manifest.json'
            if not mf.is_file():continue
            m=json.loads(mf.read_text());rel=p.relative_to(base)
            if m.get('is_smoke') or m.get('dataset')!=version:continue
            key=hashlib.sha256(str(run.relative_to(ROOT)).encode()).hexdigest()[:18]
            cases.append(dict(ds=ds,model=m['model'],campaign=rel.parts[0],run=str(run.relative_to(ROOT)),
                              replicate=run.name,key=key,selection_feasible=m.get('selection_feasible'),
                              old_n=m.get('synthetic_n'),priority=PRIORITY.get(rel.parts[0],2)))
    # Tuning first within each campaign; GPU finish faster models before diffusion replicates except tuning.
    return sorted(cases,key=lambda c:(c['priority'],c['replicate']!='tuning',c['model']=='tabddpm',c['ds'],c['model'],c['run']))
def logpath(c):return LOG/(c['key']+'.json')
def status(c,state,**kwargs):write(logpath(c),dict(c,state=state,updated=now(),**kwargs))
def is_done(c):
    p=logpath(c)
    return p.exists() and json.loads(p.read_text()).get('state')=='completed'
def get_generator(c,run,schema,device,m):
    ds=c['ds']; model=c['model']; src=ROOT/ds/'src'
    sys.path.insert(0,str(src))
    sys.path.insert(1,str(ROOT))
    import numpy as np,pandas as pd
    if model in REFIT:
        from remediation_baselines import smote_sample,synthpop_sample
        data=ROOT/ds/'data/processed'/SCHEMAS[ds][1]
        fit=pd.concat([pd.read_csv(data/'train.csv',dtype={k:str for k in schema['categorical_columns']}),
                       pd.read_csv(data/'tune.csv',dtype={k:str for k in schema['categorical_columns']})],ignore_index=True)
        params=m['best_params']
        if model=='smotenc':return lambda n,seed:smote_sample(fit,schema,params,n,seed)
        import tempfile
        def synth(n,seed):
            with tempfile.TemporaryDirectory(prefix='million_synthpop_',dir=LOG) as tmp:
                return synthpop_sample(fit,schema,params,n,seed,pathlib.Path(tmp))
        return synth
    if model in ('ctgan','tvae','gaussian_copula'):
        import torch,cloudpickle
        from generator_common import seed_all
        from torch import storage
        orig=storage._load_from_bytes
        # Deserialise onto CPU, then move the fitted neural sampler to the selected GPU.
        storage._load_from_bytes=lambda blob:torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
        try:
            with (run/'final'/f'{model}_sdv.pkl').open('rb') as f: fitted=cloudpickle.load(f)
        finally: storage._load_from_bytes=orig
        if model!='gaussian_copula':
            fitted._model.set_device(device)
        def sample(n,seed):
            seed_all(seed);fitted.reset_sampling();fitted._set_random_state(int(seed))
            result=fitted.sample(num_rows=n)
            if isinstance(result,dict):return result['cvd']
            return result
        return sample
    if model=='tabddpm':
        # Use original loader and diffusion transitions; only increase GPU batch size.
        from generator_common import seed_all
        import torch
        sys.path.insert(0,str(ROOT/ds/'external/TabDDPM'))
        from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
        original=GaussianMultinomialDiffusion.sample_all
        def sample_all(self,num_samples,batch_size,y_dist,ddim=False):
            return original(self,num_samples,num_samples,y_dist,ddim)
        GaussianMultinomialDiffusion.sample_all=sample_all
    loader=importlib.import_module('generate_cvd_v2' if ds=='cvd' else 'generate_diabetes')
    return loader.load(run,device)[2]
def worker(c):
    import numpy as np,pandas as pd
    run=ROOT/c['run']; p=run/'final/synthetic.csv';mf=run/'final_manifest.json'
    with (run/'.million_regeneration.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if is_done(c):return
        m=json.loads(mf.read_text())
        if m.get('synthetic_n')==N and m.get('million_regeneration'):
            status(c,'completed',rows=N,sha256=m['synthetic_sha256'],recovered=True);return
        old_sha=sha(p)
        schema_file=ROOT/c['ds']/'data/processed'/SCHEMAS[c['ds']][1]/'schema.json'
        schema=json.loads(schema_file.read_text())
        if m.get('schema_sha256') and m['schema_sha256']!=sha(schema_file):raise ValueError('Schema hash mismatch')
        # Never overwrite without proving the previous file matches its recorded fingerprint where available.
        if m.get('synthetic_sha256') and m['synthetic_sha256']!=old_sha:raise ValueError('Existing CSV hash mismatch')
        device='cuda' if c['model'] in GPU else 'cpu'
        sys.path.insert(0,str(ROOT/c['ds']/'src'))
        f=importlib.import_module('fidelity_objective_v2' if c['ds']=='cvd' else 'fidelity_objective')
        gen=get_generator(c,run,schema,device,m)
        seed=100000000+int(c['key'][:7],16)
        batch={'tabddpm':8192,'ctgan':50000,'tvae':50000,'ganblrpp':10000,'smotenc':100000,'synthpop':1000000}.get(c['model'],100000)
        tmp=p.with_name('synthetic.million.inprogress.csv')
        # A prior failed attempt never replaced the original; start a fresh deterministic draw.
        done=0;counts=collections.Counter();fractional=collections.Counter();started=time.monotonic();chunk=0
        status(c,'running',rows=0,batch=batch,seed=seed)
        with tmp.open('w',newline='') as out:
            while done<N:
                take=min(batch,N-done)
                draw_seed=int(np.random.SeedSequence([seed,chunk]).generate_state(1)[0] % 2147483647)
                try:raw=gen(take,draw_seed)
                except Exception as exc:
                    if c['model']=='tabddpm' and 'out of memory' in str(exc).lower() and batch>512:
                        import torch,gc
                        batch//=2;gc.collect();torch.cuda.empty_cache()
                        print('Reducing diffusion batch to',batch,flush=True);continue
                    raise
                if len(raw)!=take:raise ValueError(f'Expected {take}, got {len(raw)}')
                for col in schema.get('integer_columns',[]):
                    x=pd.to_numeric(raw[col],errors='coerce').to_numpy(float)
                    fractional[col]+=int((~np.isclose(x,np.round(x),atol=1e-7,rtol=0)).sum())
                data=f.canonicalize(raw,schema)
                if list(data.columns)!=schema['all_columns']:raise ValueError('Column order mismatch')
                checks=f.screening_failure(data,schema)
                for k,v in checks.items():counts[k]+=round(v*take)
                # Do not filter, clip, duplicate or silently repair records. Schema failure blocks replacement.
                if checks['invalid_schema_fraction']>0:raise ValueError(f'Invalid schema rows in generated batch: {checks}')
                data.to_csv(out,index=False,header=done==0)
                done+=take;chunk+=1;out.flush()
                if chunk==1 or done==N or chunk%5==0:
                    status(c,'running',rows=done,batch=batch,seed=seed,elapsed_seconds=time.monotonic()-started)
                    print(c['ds'],c['model'],c['replicate'],done,flush=True)
            out.flush();os.fsync(out.fileno())
        # Independently validate stored CSV record count and column order, including quoted fields.
        with tmp.open(newline='') as stream:
            r=csv.reader(stream);header=next(r)
            if header!=schema['all_columns']:raise ValueError('Stored CSV header mismatch')
            count=0
            for row in r:
                if len(row)!=len(header):raise ValueError('Stored CSV malformed')
                count+=1
            if count!=N:raise ValueError(f'Stored CSV has {count} records')
        digest=sha(tmp)
        archived=run/'final_manifest.before_million_20261206.json'
        if not archived.exists():write(archived,m)
        meta=dict(m)
        for k in ('development_diagnostics','raw_fractional_count_rates'):
            meta.pop(k,None)
        meta.update(synthetic_n=N,synthetic_sha256=digest,seed_sample=seed,
                    generation_checks={k:v/N for k,v in counts.items()},
                    raw_fractional_count_rates={k:v/N for k,v in fractional.items()},
                    million_regeneration=dict(created_utc=now(),old_sha256=old_sha,old_n=m.get('synthetic_n'),
                      method='refit saved baseline configuration on TRAIN+TUNE' if c['model'] in REFIT else 'fresh draws from existing fitted checkpoint',
                      batch_size=batch,seed_scheme='numpy SeedSequence([seed_sample,chunk_index]) modulo 2147483647',
                      original_manifest=archived.name,elapsed_seconds=time.monotonic()-started,
                      note='Operational screening violations are measured, never silently removed. Historical fit/tuning metrics refer to original experiment.'))
        # CSV replacement is atomic; preserve the prior manifest and stage the new one before replacing.
        staged=run/'final_manifest.million.pending.json';write(staged,meta)
        os.replace(tmp,p);os.replace(staged,mf)
        status(c,'completed',rows=N,sha256=digest,checks=meta['generation_checks'],elapsed_seconds=time.monotonic()-started)
        print('COMPLETED',c['run'],digest,flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=['inventory','worker','queue','status']);a.add_argument('--key');a.add_argument('--lane',choices=['gpu0','gpu1','cpu0','cpu1','cpu2']);args=a.parse_args()
    LOG.mkdir(exist_ok=True)
    plan=LOG/'inventory.json'
    if not plan.exists():write(plan,inventory())
    cases=json.loads(plan.read_text())
    if args.action=='inventory':
        print('Total',len(cases));print(collections.Counter((c['ds'],c['campaign']) for c in cases));print(collections.Counter(c['model'] for c in cases));return
    if args.action=='status':
        groups=collections.Counter();states=[]
        for c in cases:
            p=logpath(c);s=json.loads(p.read_text()) if p.exists() else dict(c,state='queued')
            groups[(s['ds'],s['state'])]+=1
            if s['state'] in ('running','failed'):states.append(s)
        print('Counts:',dict(groups))
        for s in states:print(s['ds'],s['campaign'],s['model'],s['replicate'],s['state'],s.get('rows'),s.get('error',''))
        return
    if args.action=='worker':
        c=next(c for c in cases if c['key']==args.key)
        try:worker(c)
        except Exception as e:
            status(c,'failed',error=str(e),traceback=traceback.format_exc())
            traceback.print_exc();sys.exit(1)
        return
    # Separate child processes release GPU/CPU memory and isolate model-specific dependencies.
    lane=args.lane
    if lane.startswith('gpu'):
        ds='cvd' if lane=='gpu0' else 'diabetes'
        selected=[c for c in cases if c['ds']==ds and c['model'] in GPU]
    else:
        cpu=[c for c in cases if c['model'] not in GPU]
        selected=cpu[int(lane[-1])::3]
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=lane[-1] if lane.startswith('gpu') else '',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='3',MKL_NUM_THREADS='3',TF_NUM_INTRAOP_THREADS='3',TF_NUM_INTEROP_THREADS='2',TF_CPP_MIN_LOG_LEVEL='2',PYTHONUNBUFFERED='1')
    for c in selected:
        if is_done(c):continue
        py=ROOT/c['ds']/'.venv/bin/python'
        with (LOG/(c['key']+'.log')).open('a') as f:
            f.write('\nSTART '+now()+' '+c['run']+'\n');f.flush()
            result=subprocess.run([str(py),str(__file__),'worker','--key',c['key']],env=env,stdout=f,stderr=subprocess.STDOUT)
        print('EXIT',result.returncode,c['run'],flush=True)
if __name__=='__main__':main()
