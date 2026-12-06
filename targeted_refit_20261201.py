#!/usr/bin/env python3
"""Targeted continuation/refit, preserving the frozen campaign and previous evidence."""
import os,sys,time,signal,subprocess,shutil,fcntl,statistics,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import psutil
import remediation_campaign as r
ROOT=r.ROOT
DS='diabetes'
w,out,data,script=r.paths(DS)
ext=out/'targeted_refit_20261201'
stop=ROOT/'remediation_STOP'
def stopped():return stop.exists() or (out/'STOP').exists()
def event(kind,**kw):r.event(ext/'events.jsonl',kind,**kw)
def job(m,params,seed,folder,lane,final=False,selection=None,original=False):
    result=folder.parent/'final_manifest.json' if final else folder/'fidelity_metrics.json'
    if result.exists():return r.read(result)
    if stopped():return None
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(ds=DS,model=m,params=params,seed=seed,folder=str(folder),final=final)
    if final:spec.update(selection_score=selection['score'],selection_feasible=selection['feasible'])
    r.write(folder/'worker_spec.json',spec)
    env=os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0' if lane==0 else '',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',
        TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='2',PYTHONUNBUFFERED='1',TF_CPP_MIN_LOG_LEVEL='2')
    state=out/f'state_{lane}.json' if original else ext/f'state_{lane}.json'
    jobs=out/'jobs.jsonl' if original else ext/'jobs.jsonl'
    logpath=folder/'worker.log'
    with logpath.open('a') as log:
        p=subprocess.Popen([str(r.PY),'-u',str(ROOT/'remediation_campaign.py'),'worker',str(folder/'worker_spec.json')],cwd=w,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        reason=None; start=time.monotonic()
        try:
            while p.poll() is None:
                avail=psutil.virtual_memory().available/2**30
                r.write(state,dict(status='running',dataset=DS,model=m,seed=seed,phase='final' if final else 'hpo',pid=p.pid,gpu=lane if lane==0 else None,log=str(logpath),ram_available_GiB=avail,updated=r.stamp()))
                if stopped():reason='operator stop'
                elif avail<5 or shutil.disk_usage(ROOT).free/2**30<30:reason='resource reserve'
                elif time.monotonic()-start>(12 if final else 8)*3600:reason='per-fit time cap'
                if reason:break
                time.sleep(3)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    r.write(state,dict(status='idle',updated=r.stamp(),model=m,last_exit=p.returncode,reason=reason))
    ok=p.returncode==0 and reason is None and result.exists()
    r.event(jobs,'job_completed' if ok else 'job_failed',model=m,seed=seed,folder=str(folder),seconds=time.monotonic()-start,reason=reason,exit=p.returncode,gpu=lane if lane==0 else None)
    return r.read(result) if ok else None
def ctgan():
    base=out/'ctgan'; tune=base/'tuning'; selection=r.read(tune/'structured_selection.json')
    for seed in r.FINAL:
        if stopped():return
        dest=tune if seed==42 else base/f'replicate_{seed-41:02d}'
        folder=dest/'final'
        if (dest/'final_manifest.json').exists():continue
        if folder.exists() and any(folder.iterdir()):
            archive=ext/'interrupted_ctgan'/f'seed_{seed}_{time.time_ns()}'
            archive.parent.mkdir(parents=True,exist_ok=True)
            folder.rename(archive)
            event('interrupted_fit_archived',seed=seed,archive=str(archive))
        result=job('ctgan',selection['params'],seed,folder,0,True,selection,True)
        if result:r.event(tune/'events.jsonl','final_completed',seed=seed,feasible=selection['feasible'])
        else:raise RuntimeError(f'CTGAN seed {seed} did not complete')
def refit(m,lane):
    plan=r.read(ext/'plan.json')['models'][m]
    b=ext/m;tune=b/'tuning'
    candidates=[]
    for i,params in enumerate(plan):
        if stopped():return
        folder=tune/'trials'/f'trial_{i:04d}'
        x=job(m,params,r.SEEDS[0],folder,lane)
        if x:candidates.append((i,x))
    candidates.sort(key=lambda q:(not q[1]['feasible'],q[1]['value'],q[0]))
    ranked=[]
    for i,x in candidates[:3]:
        vals=[x]
        for seed in r.SEEDS[1:]:
            if stopped():return
            y=job(m,plan[i],seed,tune/'confirmation'/f'trial_{i:04d}'/str(seed),lane)
            if y:vals.append(y)
        if len(vals)==3:
            scores=[v['value'] for v in vals]
            ranked.append(dict(trial=i,params=plan[i],feasible=all(v['feasible'] for v in vals),scores=scores,score=statistics.mean(scores)+.5*statistics.stdev(scores)))
    if not ranked:raise RuntimeError(f'No confirmed candidate: {m}')
    ranked.sort(key=lambda x:(not x['feasible'],x['score'],x['trial']))
    selection=ranked[0]
    r.write(tune/'confirmation_summary.json',ranked)
    r.write(tune/'structured_selection.json',selection)
    event('selection',model=m,**selection)
    # Fixed three final seeds; retain failed fits as diagnostics, never silently promote.
    for seed in r.FINAL:
        if stopped():return
        dest=tune if seed==42 else b/f'replicate_{seed-41:02d}'
        job(m,selection['params'],seed,dest/'final',lane,True,selection)
    manifests=[r.read(p) for p in b.glob('*/final_manifest.json')]
    r.write(b/'refit_summary.json',dict(selection=selection,final_count=len(manifests),final_feasibility=[dict(seed=x['seed_final'],feasible=x['development_diagnostics']['feasible']) for x in manifests],original_retained=True,test_not_accessed=True))
def gpu():
    ctgan()
    if not stopped():refit('tvae',0)
def main():
    locks=[]
    for ds in r.DS:
        _,base,_,_=r.paths(ds)
        for root in [base,base.parent/r.PREVIOUS]:
            for name in ['campaign.lock','queue.lock']:
                fh=(root/name).open('a');fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fh)
        p=r.read(base/'plan.json')
        assert p['runner_sha256']==r.sha(ROOT/'remediation_campaign.py')
        assert p['baseline_sha256']==r.sha(ROOT/'remediation_baselines.py')
        assert p['r_sha256']==r.sha(ROOT/'remediation_synthpop.R')
        wd,_,dd,_=r.paths(ds)
        assert p['schema_sha256']==r.sha(dd/'schema.json')
        for path,digest in p['old_source_hashes'].items():assert r.sha(wd/path)==digest
    ext.mkdir(exist_ok=True)
    p=ext/'plan.json'
    if not p.exists():
        b=r.read(out/'tvae/tuning/structured_selection.json')['params']
        # Bounded development search, chosen before fitting; no TEST access.
        variants=[dict(b,epochs=400,loss_factor=12),dict(b,epochs=800,loss_factor=16),
                  dict(b,epochs=800,loss_factor=20,embedding_dim=256,compress_width=512,decompress_width=512),
                  dict(b,epochs=600,loss_factor=12,embedding_dim=256,compress_width=512,decompress_width=512,l2scale=1e-5),
                  dict(b,epochs=1200,loss_factor=24,batch_size=512,l2scale=1e-5),
                  dict(b,epochs=400,loss_factor=16,batch_size=128,l2scale=1e-5)]
        r.write(p,dict(created=r.stamp(),dataset=DS,parent_campaign=r.CAMPAIGN,models={'tvae':variants,'smotenc':[{'k_neighbors':k} for k in [1,2,3]]},
          seeds=r.SEEDS,final_seeds=r.FINAL,selection='same feasibility gates, shortlist three, mean + 0.5 SD; final TRAIN+TUNE; no TEST',original_results_retained=True,runner_sha256=r.sha(Path(__file__))))
    else:assert r.read(p)['runner_sha256']==r.sha(Path(__file__))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={'gpu':pool.submit(gpu),'cpu':pool.submit(refit,'smotenc','cpu')}
        for name,f in jobs.items():
            try:f.result()
            except Exception as e:event('lane_error',lane=name,error=str(e));traceback.print_exc()
    event('controller_finished',stopped=stopped())
if __name__=='__main__':main()
