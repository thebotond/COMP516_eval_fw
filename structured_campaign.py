#!/usr/bin/env python3
"""Matched, structured local HPO design; development-only scoring.

Historical searches are pilots, never mixed into the new trial budget.
All new configurations are evaluated on full TRAIN and the same TUNE
protocol, then the two best are rechecked with an independent fit seed.
"""
import bounded_campaign as b
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=b.ROOT
MODELS=b.MODELS
NEURAL=b.NEURAL
OLD=dict(b.PATHS)
NEW={ds:(rel.rsplit("/",1)[0]+"/research_structured_20261127",data,script)
     for ds,(rel,data,script) in OLD.items()}
b.PATHS=NEW
paths=b.paths
read=b.read
write=b.write
log=b.log
events=b.events
completed=b.completed
utc=b.utc
SEEDS=(481,54363)
FINAL_SEEDS=(42,43,44)

def old_path(ds):
    return ROOT/ds/"results/generators"/OLD[ds][0]

def prior(ds,m):
    p=old_path(ds)/m/"tuning/study_summary.json"
    return read(p)["best_params"] if p.exists() else {}

def design(ds,m):
    d=ds=="diabetes"
    old=prior(ds,m)
    rows=[]
    def add(label,params):
        assert params and all(v is not None for v in params.values())
        if any(r["params"]==params for r in rows):
            raise ValueError(f"Duplicate design {ds} {m}: {label}")
        rows.append(dict(label=label,params=params))
    def center(params):
        add("Centre",params)
        return params
    def pair(base,label,lo,hi):
        add(label+" / low",{**base,**lo})
        add(label+" / high",{**base,**hi})
    if m=="independent_marginals":
        add("Negative control",{"control":"independent_empirical"})
    elif m=="ctgan":
        # Larger feature/cardinality burden in diabetes. Pilot 13 was strong,
        # but expensive; centre deliberately avoids a 256-row mini-batch.
        p=center(dict(epochs=900 if d else 600,batch_size=512,embedding_dim=256 if d else 128,
            g_width=384 if d else 256,d_width=512 if d else 256,g_layers=2,d_layers=3,
            generator_lr=.00025 if d else .00015,discriminator_lr=.00012 if d else .00025,
            generator_decay=1e-6,discriminator_decay=1e-6,discriminator_steps=1,
            pac=8,log_frequency=False,enforce_bounds=False))
        pair(p,"Epochs",{"epochs":450 if d else 300},{"epochs":1500 if d else 1200})
        pair(p,"Hidden width (G and D)",{"g_width":192 if d else 128,"d_width":256 if d else 128},
             {"g_width":768 if d else 512,"d_width":768 if d else 512})
        pair(p,"Batch size",{"batch_size":256},{"batch_size":1024})
        pair(p,"Embedding dimension",{"embedding_dim":128 if d else 64},{"embedding_dim":512 if d else 256})
        pair(p,"Generator learning rate",{"generator_lr":p["generator_lr"]/2},{"generator_lr":p["generator_lr"]*2})
        pair(p,"Discriminator learning rate",{"discriminator_lr":p["discriminator_lr"]/2},{"discriminator_lr":p["discriminator_lr"]*2})
        add("Prior pilot incumbent (re-evaluated)",old)
        add("Discriminator updates", {**p,"discriminator_steps":2})
    elif m=="tvae":
        p=center(dict(epochs=900 if d else 800,batch_size=512,embedding_dim=256 if d else 128,
            compress_width=512 if d else 256,decompress_width=512 if d else 256,n_layers=2,
            l2scale=1e-6,loss_factor=2,enforce_bounds=True))
        pair(p,"Epochs",{"epochs":450 if d else 400},{"epochs":1500 if d else 1400})
        pair(p,"Hidden width (encoder and decoder)",{"compress_width":256 if d else 128,"decompress_width":256 if d else 128},
             {"compress_width":768 if d else 512,"decompress_width":768 if d else 512})
        pair(p,"Batch size",{"batch_size":256},{"batch_size":1024})
        pair(p,"Latent dimension",{"embedding_dim":128 if d else 64},{"embedding_dim":512 if d else 256})
        pair(p,"L2 regularisation",{"l2scale":1e-7},{"l2scale":1e-5})
        pair(p,"Reconstruction loss weight",{"loss_factor":1},{"loss_factor":4})
        add("Prior pilot incumbent (re-evaluated)",old)
        add("Network depth",{**p,"n_layers":3})
    elif m=="tabddpm":
        p=center(dict(steps=40000 if d else 24000,batch_size=512,width=512 if d else 256,
             dropout=0.,lr=.0002 if d else .00015,weight_decay=.0001,num_timesteps=1000))
        pair(p,"Optimiser steps",{"steps":20000 if d else 12000},{"steps":60000 if d else 40000})
        pair(p,"Denoiser width",{"width":256 if d else 128},{"width":768 if d else 512})
        pair(p,"Batch size",{"batch_size":256},{"batch_size":1024})
        pair(p,"Learning rate",{"lr":p["lr"]/2},{"lr":p["lr"]*2})
        pair(p,"Diffusion horizon",{"num_timesteps":500},{"num_timesteps":1500})
        pair(p,"Weight decay",{"weight_decay":1e-5},{"weight_decay":1e-3})
        add("Prior pilot incumbent (re-evaluated)",old)
        add("Dropout",{**p,"dropout":.1})
    elif m=="chow_liu":
        bins=(5,8,16) if d else (6,12,18); alphas=(.01,.1,1.) if d else (.1,1.,5.)
        p=center(dict(n_bins=bins[1],alpha=alphas[1],root_strategy="max_information"))
        for i,n in enumerate(bins):
            for j,a in enumerate(alphas):
                if (i,j)!=(1,1):
                    add(f"Bins {n} × smoothing {a}",{**p,"n_bins":n,"alpha":a})
        add("Alternative root strategy",{**p,"root_strategy":"target"})
    elif m=="gaussian_copula":
        nums=read(paths(ds)[2]/"schema.json")["numerical_columns"]
        p=center({**{f"marginal_{c}":old.get(f"marginal_{c}","gamma") for c in nums},"enforce_bounds":True})
        groups=[["time_in_hospital","number_diagnoses"],["num_lab_procedures","num_medications"],["num_procedures","number_inpatient"],["number_outpatient","number_emergency"]] if d else [[c] for c in nums]
        assert sorted(sum(groups,[]))==sorted(nums)
        for group in groups:
            for k in (0,1):
                change={}
                for c in group:
                    key="marginal_"+c
                    alternatives=[x for x in ("norm","gamma","beta","truncnorm") if x!=p[key]]
                    change[key]=alternatives[k]
                add("Marginal family "+"/".join(group)+f" / alternative {k+1}",{**p,**change})
        add("Disable bounds enforcement",{**p,"enforce_bounds":False})
    elif m=="mixed_gmm":
        p=center(dict(n_components=24 if d else 16,covariance_type="full",reg_covar=1e-4,
                      alpha=.5,max_iter=240,numeric_transform="quantile_normal"))
        pair(p,"Mixture components",{"n_components":12 if d else 8},{"n_components":48 if d else 32})
        pair(p,"Covariance regularisation",{"reg_covar":1e-5},{"reg_covar":1e-3})
        pair(p,"Categorical smoothing",{"alpha":.05},{"alpha":2.})
        pair(p,"EM iterations",{"max_iter":120},{"max_iter":360})
        add("Diagonal covariance",{**p,"covariance_type":"diag"})
        add("Standard scaling",{**p,"numeric_transform":"standard"})
    elif m=="ganblrpp":
        p=center(dict(k=1 if d else 0,epochs=5,warmup_epochs=10,batch_size=256))
        pair(p,"Adversarial epochs",{"epochs":2},{"epochs":10})
        pair(p,"Warm-up epochs",{"warmup_epochs":5},{"warmup_epochs":20})
        pair(p,"Batch size",{"batch_size":128},{"batch_size":512})
        add("Alternative parent limit",{**p,"k":0 if d else 1})
        add("Longer training combination",{**p,"epochs":10,"warmup_epochs":20})
    elif m=="ganblrpp_calibrated":
        p=center(dict(k=1,epochs=0,warmup_epochs=10,batch_size=256,n_components=6,
                      native_blend=0.,alpha=1.))
        pair(p,"Warm-up epochs",{"warmup_epochs":5},{"warmup_epochs":20})
        pair(p,"Mixture components",{"n_components":4},{"n_components":8})
        pair(p,"Categorical smoothing",{"alpha":.1},{"alpha":5.})
        add("Alternative parent limit",{**p,"k":0})
        add("Smaller batch",{**p,"batch_size":128})
        add("Native blend 5%",{**p,"native_blend":.05})
        add("Native blend 20%",{**p,"native_blend":.2})
        add("Adversarial refinement",{**p,"epochs":2})
    else: raise ValueError(m)
    return rows

def prepare():
    # Check the frozen original worker implementation and data identity,
    # and prepare entirely separate result directories.
    designs={ds:{m:design(ds,m) for m in MODELS} for ds in NEW}
    assert all(len(designs["diabetes"][m])==len(designs["cvd"][m]) for m in MODELS)
    for ds in NEW:
        w,out,data,script=paths(ds); old=old_path(ds); original=read(old/"plan.json")
        assert not out.exists(),f"Campaign already exists: {out}"
        for name,digest in original["source_hashes"].items():
            assert b.sha(w/name)==digest,f"Changed frozen source: {name}"
        assert read(data/"manifest.json")["file_hashes"]==original["data_hashes"]
        assert b.sha(data/"schema.json")==original["dataset_schema_sha256"]
    for ds in NEW:
        w,out,data,script=paths(ds); old=old_path(ds); original=read(old/"plan.json")
        out.mkdir(parents=True)
        cfg=designs[ds]; counts={m:len(v) for m,v in cfg.items()}
        # Preserve the archived stopped campaign and explicitly correct its stale live state.
        oldstate=read(old/"state.json")
        if not (old/"state.json.pre_structured").exists(): shutil.copy2(old/"state.json",old/"state.json.pre_structured")
        oldstate.update(status="operator_stopped",model=None,phase=None,active_pid=None,updated=utc())
        oldstate.pop("deadline",None);write(old/"state.json",oldstate)
        plan={**original,"campaign":f"{ds}: matched structured local search","created_utc":utc(),
              "models_in_order":MODELS,"hpo_trial_budgets":counts,"final_fit_seeds":list(FINAL_SEEDS),
              "configuration_confirmation":"Two lowest successful distinct candidates, one independent confirmation seed; select lowest mean across two fit seeds.",
              "neural_extension_max":0,"extension_rule":"None; fixed common design; no wall-clock deadline",
              "search_design":"Dataset-specific centre; paired perturbations of individual factors or explicitly labelled factor groups; prior neural pilot incumbent re-evaluated.",
              "historical_pilot":str(old),"candidate_training_seed":SEEDS[0],"confirmation_seed":SEEDS[1],
              "source_hashes":original["source_hashes"],"structured_runner_sha256":b.sha(Path(__file__))}
        plan.pop("bounded_revision",None)
        write(out/"plan.json",plan)
        write(out/"structured_design.json",{"models":cfg,"seed":SEEDS[0],"confirmation_seed":SEEDS[1],"selection":"lowest two-seed mean; tie by trial ID","no_time_limit":True})
        spaces={}
        for m,rows in cfg.items():
            cs=[r["params"] for r in rows];keys=sorted(set().union(*(c.keys() for c in cs)))
            choices={k:list(dict.fromkeys(json.dumps(c.get(k),sort_keys=True) for c in cs)) for k in keys}
            spaces[m]={"base_attempt_budget":len(cs),"device":"CUDA" if m in NEURAL else "CPU",
                "search":{k:{"type":"structured candidate levels","choices":[json.loads(v) for v in vs]} for k,vs in choices.items() if len(vs)>1},
                "fixed_in_search_function":{k:json.loads(vs[0]) for k,vs in choices.items() if len(vs)==1},
                "candidates":cs,"candidate_labels":[r["label"] for r in rows]}
        write(out/"structured_search_space.json",{"campaign":str(out.relative_to(w)),"models":spaces})
        write(out/"state.json",dict(status="queued_structured_campaign",updated=utc(),model=None,phase="waiting",failures=[],completed=[]))
        print(ds,counts,flush=True)

def final_worker(ds,m,selection,dest,seed):
    b.final_worker(ds,m,selection,dest,seed)
    f=dest/"final_manifest.json"; rec=read(f)
    rec["source_script_hashes"]["structured_campaign.py"]=b.sha(Path(__file__))
    rec["protocol"]="structured_20261127";write(f,rec)

def run():
    import psutil
    locks=[]
    # Prevent old or new controllers from using the same machine simultaneously.
    for ds in NEW:
        for directory in (old_path(ds),paths(ds)[1]):
            for name in (["campaign.lock"] if ds=="diabetes" else ["queue.lock","campaign.lock"]):
                f=(directory/name).open("a");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    plans={ds:read(paths(ds)[1]/"plan.json") for ds in NEW}
    cfg={ds:read(paths(ds)[1]/"structured_design.json")["models"] for ds in NEW}
    states={}
    for ds in NEW:
        w,out,data,script=paths(ds)
        assert plans[ds]["structured_runner_sha256"]==b.sha(Path(__file__))
        for name,digest in plans[ds]["source_hashes"].items():
            assert b.sha(w/name)==digest
        states[ds]=dict(status="queued_structured_campaign",updated=utc(),runner_pid=os.getpid(),model=None,phase="waiting",completed=[],failures=[])
    def update(ds,**kw):
        states[ds].update(kw,updated=utc());write(paths(ds)[1]/"state.json",states[ds])
    for ds in NEW:update(ds)
    def stopped(ds):return (paths(ds)[1]/"STOP").exists()
    def fail(ds,m,phase,error):
        states[ds]["failures"].append(dict(model=m,phase=phase,error=str(error)));update(ds)
    def job(ds,m,phase,cmd):
        w,out,_,_=paths(ds); lp=out/"logs"/f"{m}_{phase}.log";lp.parent.mkdir(exist_ok=True)
        if stopped(ds):return False,"Operator stop requested"
        env=os.environ.copy();env.update(PYTHONUNBUFFERED="1",OMP_NUM_THREADS="6",MKL_NUM_THREADS="6",OPENBLAS_NUM_THREADS="6",NUMEXPR_NUM_THREADS="6",TF_CPP_MIN_LOG_LEVEL="2",CUDA_VISIBLE_DEVICES="0" if m in NEURAL else "")
        for other in NEW:
            if other!=ds:update(other,status="queued_structured_campaign",model=None,phase="waiting_for_other_dataset",active_pid=None)
        start=time.monotonic();reason=None
        with lp.open("a") as stream:
            stream.write("\n=== "+utc()+" ===\n");stream.flush()
            p=subprocess.Popen(cmd,cwd=w,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while p.poll() is None:
                    ram=psutil.virtual_memory().available/1024**3;disk=shutil.disk_usage(ROOT).free/1024**3
                    try:
                        pr=psutil.Process(p.pid);pss=sum(getattr(x.memory_full_info(),"pss",x.memory_info().rss) for x in [pr,*pr.children(recursive=True)])/1024**3
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pss=0.
                    update(ds,status="running",model=m,phase=phase,active_pid=p.pid,elapsed_sec=round(time.monotonic()-start,1),RAM_available_GiB=round(ram,2),disk_free_GiB=round(disk,2),PSS_GiB=round(pss,2),active_log=str(lp))
                    # No time cutoff. Only explicit operator stop or hardware safeguards.
                    if stopped(ds): reason="Operator stop requested"
                    elif ram<3 or pss>22 or disk<25:reason="Resource safety limit reached"
                    if reason:break
                    time.sleep(3)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        ok=p.returncode==0 and reason is None
        log(out/"jobs.jsonl","structured_job",model=m,phase=phase,exit_code=p.returncode,reason=reason,elapsed_sec=round(time.monotonic()-start,1),log=str(lp))
        return ok,reason or (None if ok else f"Worker exit {p.returncode}")
    def score(ds,m,params,seed,folder,phase):
        w,out,data,script=paths(ds);folder.mkdir(parents=True,exist_ok=True)
        spec=dict(model=m,data=str(data),device="cuda" if m in NEURAL else "cpu",folder=str(folder),params=params,seed=seed,split_seed=42,smoke=False,samples=6000 if m=="independent_marginals" else 8000,repeats=2,pair_rows=6000)
        write(folder/"params.json",params);write(folder/"worker_spec.json",spec)
        ok,why=job(ds,m,phase,[str(w/".venv/bin/python"),"-u",str(script),"--worker",str(folder/"worker_spec.json")])
        if not ok:raise RuntimeError(why)
        r=read(folder/"fidelity_metrics.json");v=float(r["value"])
        if not math.isfinite(v):raise ValueError("Non-finite objective")
        parts=r["replicate_diagnostics"]
        comp={k:sum(p["details"]["components"][k] for p in parts)/len(parts) for k in parts[0]["details"]["components"]}
        return v,comp
    def trial(ds,m,tid):
        out=paths(ds)[1];tuning=out/m/"tuning";ev=tuning/"events.jsonl"
        existing=[r for r in events(ev) if r.get("trial")==tid and r["kind"] in ("trial_completed","trial_failed")]
        if existing or stopped(ds):return
        row=cfg[ds][m][tid];params=row["params"]
        folder=tuning/"trials"/f"trial_{tid:04d}"
        # Interrupted runs retain logs in distinct attempt directories.
        attempts=len([r for r in events(ev) if r.get("trial")==tid and r["kind"]=="trial_started"])
        if attempts:folder=folder/f"restart_{attempts}"
        log(ev,"trial_started",model=m,trial=tid,params=params,design_label=row["label"])
        start=time.monotonic()
        try:
            v,comp=score(ds,m,params,SEEDS[0],folder,f"hpo_trial_{tid+1}")
            log(ev,"trial_completed",model=m,trial=tid,objective=v,components=comp,seconds=round(time.monotonic()-start,1))
        except Exception as ex:
            log(ev,"trial_interrupted" if stopped(ds) else "trial_failed",model=m,trial=tid,error=str(ex),elapsed_seconds=round(time.monotonic()-start,1))
    def select(ds,m):
        out=paths(ds)[1];tuning=out/m/"tuning";ev=tuning/"events.jsonl";sel=tuning/"structured_selection.json"
        if sel.exists():return sel
        good=sorted([r for r in events(ev) if r["kind"]=="trial_completed"],key=lambda r:(r["objective"],r["trial"]))
        if not good:raise RuntimeError("No successful candidate")
        records=[]
        shortlist=good[:1 if m=="independent_marginals" else 2]
        for r in shortlist:
            if stopped(ds):return None
            tid=r["trial"];params=cfg[ds][m][tid]["params"]
            if m=="independent_marginals":
                records.append(dict(trial=tid,scores=[r["objective"]],mean=r["objective"],sd=None,status="complete"));continue
            folder=tuning/"confirmation"/f"trial_{tid:04d}"/f"seed_{SEEDS[1]}"
            log(ev,"confirmation_started",model=m,trial=tid,seed=SEEDS[1])
            try:
                if (folder/"fidelity_metrics.json").is_file():
                    v=float(read(folder/"fidelity_metrics.json")["value"])
                    if not math.isfinite(v):raise ValueError("Non-finite confirmation objective")
                else:v,_=score(ds,m,params,SEEDS[1],folder,f"confirmation_trial_{tid+1}")
                a=r["objective"];records.append(dict(trial=tid,scores=[a,v],mean=(a+v)/2,sd=abs(a-v)/math.sqrt(2),status="complete"))
                log(ev,"confirmation_completed",model=m,trial=tid,seed=SEEDS[1],objective=v)
            except Exception as ex:
                records.append(dict(trial=tid,scores=[r["objective"]],status="failed",error=str(ex)))
                log(ev,"confirmation_failed",model=m,trial=tid,error=str(ex))
            write(tuning/"confirmation_summary.json",records)
        if stopped(ds):return None
        valid=[r for r in records if r["status"]=="complete"]
        if not valid:raise RuntimeError("Both shortlisted candidates failed confirmation; no unconfirmed fallback")
        best=min(valid,key=lambda r:(r["mean"],r["trial"]));tid=best["trial"];params=cfg[ds][m][tid]["params"]
        selection=dict(best_trial=tid,best_tune_objective=best["mean"],best_params=params,
             source_file_hashes=plans[ds]["data_hashes"],selection_method="Lowest mean across two training seeds (negative control: one)")
        write(sel,selection);write(tuning/"best_params.json",params)
        write(tuning/"study_summary.json",dict(model=m,best_trial_number=tid,best_score=best["mean"],best_params=params,
             selection_method=selection["selection_method"],trials_complete=len(good),test_untouched=True))
        log(ev,"hpo_finished",model=m,best_trial=tid,best_score=best["mean"])
        return sel
    def fit(ds,m,seed):
        out=paths(ds)[1];base=out/m;tuning=base/"tuning";sel=tuning/"structured_selection.json"
        dest=tuning if seed==42 else base/f"replicate_{seed-41:02d}"
        if completed(dest) or not sel.exists() or stopped(ds):return
        w=paths(ds)[0];phase="final_seed_"+str(seed)
        log(dest/"events.jsonl","final_fit_started",model=m,seed=seed,params=read(sel)["best_params"])
        ok,why=job(ds,m,phase,[str(w/".venv/bin/python"),"-u",str(Path(__file__)),"--final",ds,m,str(sel),str(dest),str(seed)])
        if ok and completed(dest):log(dest/"events.jsonl","completed",model=m,seed=seed)
        else:fail(ds,m,phase,why or "Missing final output")
    # Interleave datasets at candidate level; complete each model's two
    # matched searches and first fit before moving to the next family.
    for m in MODELS:
        for tid in range(len(cfg["diabetes"][m])):
            for ds in NEW:
                if stopped(ds):continue
                try:trial(ds,m,tid)
                except Exception as ex:fail(ds,m,"trial orchestration",ex);traceback.print_exc()
        for ds in NEW:
            if stopped(ds):continue
            try:
                if select(ds,m):fit(ds,m,42)
            except Exception as ex:fail(ds,m,"selection/final fit",ex);traceback.print_exc()
    for seed in FINAL_SEEDS[1:]:
        for m in MODELS[1:]:
            for ds in NEW:
                if stopped(ds):continue
                try:fit(ds,m,seed)
                except Exception as ex:fail(ds,m,"replicate",ex);traceback.print_exc()
    for ds in NEW:
        out=paths(ds)[1]
        done=[m for m in MODELS if all(completed(out/m/s) for s in (["tuning"] if m=="independent_marginals" else ["tuning","replicate_02","replicate_03"]))]
        status="operator_stopped" if stopped(ds) else "training_completed_requires_independent_evaluation" if len(done)==len(MODELS) else "complete_with_incomplete_runs"
        update(ds,status=status,completed=done,model=None,phase=None,active_pid=None)
    print("STRUCTURED CAMPAIGN FINISHED",utc(),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--prepare":prepare()
    elif sys.argv[1]=="--run":run()
    elif sys.argv[1]=="--final":final_worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]),int(sys.argv[6]))
