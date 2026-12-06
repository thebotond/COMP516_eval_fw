#!/usr/bin/env python3
"""Time-bounded revision of the two fidelity campaigns; original workers unchanged."""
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

ROOT=Path(__file__).resolve().parent
MODELS=["independent_marginals","chow_liu","gaussian_copula","mixed_gmm","ctgan","tvae","tabddpm","ganblrpp","ganblrpp_calibrated"]
NEURAL={"ctgan","tvae","tabddpm"}
PATHS={
 "diabetes":("diabetes_fidelity/research_20261125","diabetes_v1","src/hpo_fidelity.py"),
 "cvd":("cvd_v2_fidelity/research_refined_20261125","cvd_v2_nodbp","src/refined_v2/hpo_fidelity.py"),
}
def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p): return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".bounded.tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False,default=str)+"\n")
    tmp.replace(p)
def events(p):
    out=[]
    if p.exists():
        for line in p.read_text().splitlines():
            try: out.append(json.loads(line))
            except ValueError: pass
    return out
def log(p,kind,**kw):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("a") as f: f.write(json.dumps(dict(timestamp_utc=utc(),kind=kind,**kw),allow_nan=False,default=str)+"\n")
def paths(ds):
    rel,data,script=PATHS[ds]; workspace=ROOT/ds
    return workspace,workspace/"results/generators"/rel,workspace/"data/processed"/data,workspace/script
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def completed(path):
    return (path/"final_manifest.json").is_file() and (path/"final/synthetic.csv").is_file()
def historical_cvd(model,plan):
    f=ROOT/"cvd/results/generators/cvd_v2_fidelity/research_20261123"/model/"tuning/final_manifest.json"
    if not f.exists(): return {}
    obj=read(f)
    assert obj["source_file_hashes"]==plan["data_hashes"] and not obj.get("is_smoke")
    return obj["best_params"]
def candidates(ds,model,plan):
    if ds=="diabetes" and model in ("independent_marginals","chow_liu","gaussian_copula","mixed_gmm","ctgan"): return []
    warm=historical_cvd(model,plan) if ds=="cvd" else {}
    if model=="independent_marginals": return [{"control":"independent_empirical"}]
    if model=="chow_liu": return [warm,{"n_bins":5,"alpha":.1,"root_strategy":"max_information"},{"n_bins":16,"alpha":1.,"root_strategy":"target"}]
    if model=="gaussian_copula":
        nums=read(paths(ds)[2]/"schema.json")["numerical_columns"]
        return [{**warm,"enforce_bounds":True},{**{f"marginal_{c}":"gamma" for c in nums},"enforce_bounds":True},{**{f"marginal_{c}":"norm" for c in nums},"enforce_bounds":False}]
    if model=="mixed_gmm":
        return [{**warm,"numeric_transform":"standard"},{"n_components":16,"covariance_type":"full","reg_covar":.001,"alpha":.5,"max_iter":120,"numeric_transform":"quantile_normal"},{"n_components":24,"covariance_type":"diag","reg_covar":.001,"alpha":.5,"max_iter":120,"numeric_transform":"standard"}]
    if model=="ctgan":
        return [warm,{**warm,"epochs":600,"batch_size":512,"discriminator_steps":1},{**warm,"epochs":900,"batch_size":512,"embedding_dim":128,"g_width":256,"d_width":256,"discriminator_steps":1}]
    if model=="tvae":
        base=dict(epochs=500,batch_size=1024,embedding_dim=128,compress_width=256,decompress_width=256,n_layers=2,l2scale=1e-6,loss_factor=2,enforce_bounds=True)
        return [warm or base,{**base,"epochs":700,"embedding_dim":256,"compress_width":512},{**base,"epochs":350,"l2scale":1e-5,"loss_factor":4}]
    if model=="tabddpm":
        base=dict(steps=12000,batch_size=512,width=256,dropout=0.,lr=.0002,weight_decay=.0001,num_timesteps=500)
        return [warm or base,{**base,"steps":16000,"width":256,"lr":.00012},{**base,"steps":8000,"width":128,"dropout":.1}]
    if model=="ganblrpp":
        return [dict(k=0,epochs=2,warmup_epochs=5,batch_size=512),dict(k=1,epochs=5,warmup_epochs=10,batch_size=512)]
    return [dict(k=0,epochs=0,warmup_epochs=5,batch_size=256,n_components=6,native_blend=0.,alpha=1.),dict(k=1,epochs=0,warmup_epochs=5,batch_size=256,n_components=4,native_blend=0.,alpha=1.)]

def limits(ds,m):
    # Minutes, including sampling and persistence. Explicit stop rather than unlimited optimisation.
    if m=="ctgan": return (95,270) if ds=="diabetes" else (85,150)
    if m=="tvae": return (45,90) if ds=="diabetes" else (30,60)
    if m=="tabddpm": return (35,90) if ds=="diabetes" else (25,60)
    if m.startswith("ganblrpp"): return (30,60)
    return (12,20)

def prepare():
    for ds in PATHS:
        workspace,out,data,script=paths(ds)
        assert not (out/"bounded_revision.json").exists(), "Revision already exists"
        old=read(out/"plan.json")
        for name in ("plan.json","state.json"):
            shutil.copy2(out/name,out/(name+".pre_72h"))
        old_events=events(out/"ctgan/tuning/events.jsonl")
        if ds=="diabetes":
            # Preserve all completed trials; mark the operator-cancelled attempt explicitly.
            starts={r["trial"] for r in old_events if r["kind"]=="trial_started"}
            ends={r["trial"] for r in old_events if r["kind"] in ("trial_completed","trial_failed")}
            for tid in sorted(starts-ends):
                log(out/"ctgan/tuning/events.jsonl","trial_failed",model="ctgan",trial=tid,error="Operator cancelled original HPO campaign; not a model failure")
        configs={m:candidates(ds,m,old) for m in MODELS}
        budgets={}
        for m in MODELS:
            hist=events(out/m/"tuning/events.jsonl")
            prior=len({r["trial"] for r in hist if r["kind"] in ("trial_completed","trial_failed")})
            budgets[m]=prior if not configs[m] else len(configs[m])
            assert all(isinstance(c,dict) and c for c in configs[m])
        rev=dict(revision="bounded_72h",created=utc(),source_plan_sha256=sha(out/"plan.json"),
                 old_budgets=old["hpo_trial_budgets"],budgets=budgets,candidates=configs,
                 per_job_limits_minutes={m:dict(candidate=limits(ds,m)[0],final=limits(ds,m)[1]) for m in MODELS},
                 final_fit_seeds=[42,43,44],selection="Best successful single TRAIN/TUNE candidate; completed earlier confirmed models retained. No new multi-seed confirmation.",
                 test_untouched=True,source_code_sha256=sha(script),
                 priority="First final fit for every model on both datasets, then replicates; 70h overall ceiling.")
        write(out/"bounded_revision.json",rev)
        old["hpo_trial_budgets"]=budgets
        old["configuration_confirmation"]=rev["selection"]
        old["bounded_revision"]="bounded_revision.json"
        old["neural_extension_max"]=0
        old["extension_rule"]="Disabled for 72-hour campaign"
        write(out/"plan.json",old)
        # Dashboard displays exact finite candidate list instead of superseded broad search.
        space={"campaign":str(out.relative_to(workspace)),"models":{}}
        for m,cs in configs.items():
            if not cs: continue
            keys=sorted(set().union(*(c.keys() for c in cs)))
            choices={k:list(dict.fromkeys(json.dumps(c.get(k),sort_keys=True) for c in cs)) for k in keys}
            space["models"][m]={"base_attempt_budget":len(cs),"device":"CUDA" if m in NEURAL else "CPU",
                "search":{k:{"type":"fixed candidate list","choices":[json.loads(v) for v in vs]} for k,vs in choices.items() if len(vs)>1},
                "fixed_in_search_function":{k:json.loads(vs[0]) for k,vs in choices.items() if len(vs)==1},
                "candidates":cs}
        write(out/"bounded_search_space.json",space)
        # Stop flag from old campaign is preserved under a new name.
        if (out/"STOP").exists(): (out/"STOP").rename(out/"STOP.pre_72h")
        write(out/"state.json",dict(status="queued_bounded_campaign",updated=utc(),model=None,phase="waiting",completed=[],failures=[]))
    write(ROOT/"BOUNDED_CAMPAIGN_PLAN.json",dict(created=utc(),deadline_hours=70,revision="bounded_72h",datasets=list(PATHS),notes="Old Optuna DBs and original scripts left unchanged; fixed-candidate search uses same scoring workers. All test rows sealed."))

def final_worker(ds,model,selection_path,dest,seed):
    # Import the frozen original implementation, keeping its source and import path.
    workspace,out,data,script=paths(ds)
    sys.path.insert(0,str(script.parent))
    import hpo_fidelity as h
    import pandas as pd
    import numpy as np
    from importlib import import_module
    fidelity=import_module("fidelity_objective" if ds=="diabetes" else "fidelity_objective_v2")
    selected=read(selection_path)
    train,tune,schema,manifest=h.load_data(data,False,42)
    assert selected["source_file_hashes"]==manifest["file_hashes"]
    params=selected["best_params"]
    dest.mkdir(parents=True,exist_ok=True); final=dest/"final"; final.mkdir(exist_ok=True)
    h.seed_everything(seed+800003)
    full=pd.concat([train,tune],ignore_index=True)
    module=h.get_generator(model,"cuda" if model in NEURAL else "cpu",data)
    t=time.monotonic()
    fitted,sample=module.fit(full.copy(deep=True),params,seed+800003,final,False)
    module.persist(fitted,final)
    raw=sample(len(full),seed+900005)
    syn=fidelity.canonicalize(raw,schema)
    assert syn.shape==(len(full),len(schema["all_columns"])) and list(syn.columns)==schema["all_columns"]
    checks=fidelity.screening_failure(syn,schema)
    if checks["invalid_schema_fraction"]>(.01 if ds=="diabetes" else 0): raise ValueError(f"Final schema failure: {checks}")
    tmp=final/"synthetic.csv.tmp"; syn.to_csv(tmp,index=False); tmp.replace(final/"synthetic.csv")
    checksum=h.digest(final/"synthetic.csv")
    for f in dest.parent.glob("*/final/synthetic.csv"):
        if f!=final/"synthetic.csv" and completed(f.parent.parent) and h.digest(f)==checksum:
            raise RuntimeError("Duplicate final synthetic dataset: "+str(f))
    write(dest/"best_params.json",params)
    if ds=="cvd":
        score,details=fidelity.evaluate_fidelity(full,syn,schema,pair_rows=6000)
        write(dest/"development_fidelity.json",dict(objective=score,details=details,reference="TRAIN+TUNE"))
    record=dict(model=model,dataset=data.name,created_utc=utc(),source_file_hashes=manifest["file_hashes"],
       schema_sha256=h.digest(data/"schema.json"),source_script_hashes={script.name:h.digest(script),Path(module.__file__).name:h.digest(Path(module.__file__)),"bounded_campaign.py":h.digest(Path(__file__))},
       best_trial=selected["best_trial"],best_tune_objective=selected["best_tune_objective"],best_params=params,
       selection_method=selected["selection_method"],source_selection=str(selection_path),
       source_train_rows=len(train),source_tune_rows=len(tune),n_development=len(full),synthetic_n=len(syn),
       columns=schema["all_columns"],fitted_on="TRAIN+TUNE; real TEST sealed",seed_final=seed+800003,seed_sample=seed+900005,
       test_not_accessed=True,is_smoke=False,generation_checks=checks,synthetic_sha256=checksum,
       elapsed_seconds=time.monotonic()-t,model_methodology_warning="Modified Bayesian-network variant, not original GANBLR++" if model=="ganblrpp_calibrated" else None)
    if ds=="diabetes":
        record["raw_fractional_count_rates"]={c:float((~np.isclose(pd.to_numeric(raw[c],errors="coerce"),np.round(pd.to_numeric(raw[c],errors="coerce")),atol=1e-7,rtol=0)).mean()) for c in schema["integer_columns"]}
    write(dest/"final_manifest.json",record)
    print("FINAL COMPLETE",ds,model,seed,flush=True)

def run():
    import psutil
    global_plan=read(ROOT/"BOUNDED_CAMPAIGN_PLAN.json")
    deadline=dt.datetime.fromisoformat(global_plan["created"]).timestamp()+global_plan["deadline_hours"]*3600
    # Hold the old locks for the entire joint run, preventing either legacy campaign from starting.
    locks=[]
    for ds in PATHS:
        out=paths(ds)[1]
        for name in (["campaign.lock"] if ds=="diabetes" else ["queue.lock","campaign.lock"]):
            f=(out/name).open("a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); locks.append(f)
    states={}
    revs={}
    for ds in PATHS:
        out=paths(ds)[1]; revs[ds]=read(out/"bounded_revision.json")
        states[ds]=dict(status="queued_bounded_campaign",updated=utc(),runner_pid=os.getpid(),model=None,phase="waiting",completed=[],failures=[],deadline=dt.datetime.fromtimestamp(deadline,dt.timezone.utc).isoformat())
    def update(ds,**kw):
        state=states[ds]; state.update(kw,updated=utc()); write(paths(ds)[1]/"state.json",state)
    for ds in PATHS: update(ds)
    def job(ds,m,phase,cmd,cap):
        workspace,out,_,_=paths(ds); logpath=out/"logs"/f"bounded_{m}_{phase}.log"; logpath.parent.mkdir(exist_ok=True)
        start=time.monotonic(); reason=None
        if time.time()>=deadline or (out/"STOP").exists(): return False,"Campaign deadline or stop request"
        env=os.environ.copy()
        env.update(PYTHONUNBUFFERED="1",OMP_NUM_THREADS="6",MKL_NUM_THREADS="6",OPENBLAS_NUM_THREADS="6",NUMEXPR_NUM_THREADS="6",TF_CPP_MIN_LOG_LEVEL="2",CUDA_VISIBLE_DEVICES="0" if m in NEURAL else "")
        for other in PATHS:
            if other!=ds: update(other,status="queued_bounded_campaign",model=None,phase="waiting_for_other_dataset")
        with logpath.open("a") as stream:
            p=subprocess.Popen(cmd,cwd=workspace,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while p.poll() is None:
                    elapsed=time.monotonic()-start; ram=psutil.virtual_memory().available/1024**3; disk=shutil.disk_usage(ROOT).free/1024**3
                    try:
                        pr=psutil.Process(p.pid); pss=sum(getattr(x.memory_full_info(),"pss",x.memory_info().rss) for x in [pr,*pr.children(recursive=True)])/1024**3
                    except (psutil.NoSuchProcess,psutil.AccessDenied): pss=0.
                    update(ds,status="running",model=m,phase=phase,active_pid=p.pid,elapsed_sec=round(elapsed,1),RAM_available_GiB=round(ram,2),disk_free_GiB=round(disk,2),PSS_GiB=round(pss,2),active_log=str(logpath))
                    if time.time()>=deadline or (out/"STOP").exists(): reason="Campaign deadline or stop request"
                    elif elapsed>cap*60: reason="Per-job time budget exceeded"
                    elif ram<3 or pss>22 or disk<25: reason="Resource safety limit reached"
                    if reason: break
                    time.sleep(5)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL);p.wait()
        ok=p.returncode==0 and reason is None
        log(out/"jobs.jsonl","bounded_job",model=m,phase=phase,exit_code=p.returncode,reason=reason,elapsed_sec=round(time.monotonic()-start,1),log=str(logpath))
        return ok,reason or (None if ok else f"Worker exit {p.returncode}")
    def first(ds,m):
        workspace,out,data,script=paths(ds); base=out/m; tuning=base/"tuning"
        if completed(tuning): return
        rev=revs[ds]; ev=tuning/"events.jsonl"; selection=tuning/"bounded_selection.json"
        if not selection.exists():
            cs=rev["candidates"][m]
            prior=events(ev)
            for tid,params in enumerate(cs):
                if time.time()>=deadline or (out/"STOP").exists(): break
                if any(r.get("trial")==tid and r["kind"] in ("trial_completed","trial_failed") for r in prior): continue
                folder=tuning/"trials"/f"trial_{tid:04d}"; folder.mkdir(parents=True,exist_ok=True)
                spec=dict(model=m,data=str(data),device="cuda" if m in NEURAL else "cpu",folder=str(folder),params=params,seed=481,split_seed=42,smoke=False,samples=6000 if m=="independent_marginals" else 8000,repeats=2,pair_rows=6000)
                write(folder/"params.json",params);write(folder/"worker_spec.json",spec)
                log(ev,"trial_started",model=m,trial=tid,params=params)
                start=time.monotonic()
                ok,reason=job(ds,m,f"hpo_trial_{tid+1}",[str(workspace/".venv/bin/python"),"-u",str(script),"--worker",str(folder/"worker_spec.json")],limits(ds,m)[0])
                report=folder/"fidelity_metrics.json"
                try:
                    if not ok: raise RuntimeError(reason)
                    r=read(report); score=float(r["value"])
                    if not math.isfinite(score): raise ValueError("Nonfinite objective")
                    parts=r["replicate_diagnostics"]
                    components={k:sum(p["details"]["components"][k] for p in parts)/len(parts) for k in parts[0]["details"]["components"]}
                    log(ev,"trial_completed",model=m,trial=tid,objective=score,components=components,seconds=round(time.monotonic()-start,1))
                except Exception as ex: log(ev,"trial_failed",model=m,trial=tid,error=str(ex),elapsed_seconds=round(time.monotonic()-start,1))
            hist=events(ev); starts={r["trial"]:r["params"] for r in hist if r["kind"]=="trial_started"}
            good=[r for r in hist if r["kind"]=="trial_completed" and math.isfinite(r.get("objective",float("nan")))]
            if not good:
                states[ds]["failures"].append(dict(model=m,phase="selection",error="No successful candidate"));update(ds);return
            best=min(good,key=lambda r:r["objective"]); tid=best["trial"]; params=starts[tid]
            chosen=dict(best_trial=tid,best_tune_objective=best["objective"],best_params=params,source_file_hashes=read(data/"manifest.json")["file_hashes"],selection_method="lowest successful single TRAIN/TUNE objective; no new confirmation")
            write(selection,chosen);write(tuning/"best_params.json",params)
            write(tuning/"study_summary.json",dict(model=m,best_trial_number=tid,best_score=best["objective"],best_params=params,selection_method=chosen["selection_method"],trials_complete=len(good),test_untouched=True))
            log(ev,"hpo_finished",model=m,best_trial=tid,best_score=best["objective"])
        fit(ds,m,42,tuning,selection)
    def fit(ds,m,seed,dest,selection):
        workspace,out,_,_=paths(ds)
        if completed(dest): return
        if not selection.exists(): return
        phase="final_seed_"+str(seed)
        log(dest/"events.jsonl","final_fit_started",model=m,seed=seed,params=read(selection)["best_params"])
        ok,reason=job(ds,m,phase,[str(workspace/".venv/bin/python"),"-u",str(Path(__file__)), "--final",ds,m,str(selection),str(dest),str(seed)],limits(ds,m)[1])
        if ok and completed(dest): log(dest/"events.jsonl","completed",model=m,seed=seed)
        else:
            states[ds]["failures"].append(dict(model=m,phase=phase,error=reason or "Missing final output"));update(ds)
    # Alternate datasets so a slow model cannot block all coverage on the other.
    # First final fits before any additional repetitions.
    for m in MODELS:
        for ds in PATHS:
            if time.time()>=deadline or (paths(ds)[1]/"STOP").exists(): continue
            try:first(ds,m)
            except Exception as ex: states[ds]["failures"].append(dict(model=m,phase="first",error=str(ex)));update(ds);traceback.print_exc()
    for seed in (43,44):
        for m in MODELS[1:]:
            for ds in PATHS:
                if time.time()>=deadline or (paths(ds)[1]/"STOP").exists():continue
                base=paths(ds)[1]/m; tuning=base/"tuning"; dest=base/f"replicate_{seed-41:02d}"
                if completed(dest) or not completed(tuning):continue
                selection=tuning/"bounded_selection.json"
                # Only newly selected models need replicas; previously completed statistical runs remain untouched.
                if not selection.exists():continue
                try:fit(ds,m,seed,dest,selection)
                except Exception as ex:states[ds]["failures"].append(dict(model=m,phase="replicate",error=str(ex)));update(ds);traceback.print_exc()
    for ds in PATHS:
        out=paths(ds)[1]
        done=[m for m in MODELS if all(completed(out/m/s) for s in (["tuning"] if m=="independent_marginals" else ["tuning","replicate_02","replicate_03"]))]
        status="training_completed_requires_independent_evaluation" if len(done)==len(MODELS) else "bounded_campaign_complete_with_incomplete_runs"
        update(ds,status=status,completed=done,model=None,phase=None,active_pid=None)
    print("BOUNDED CAMPAIGN FINISHED",utc(),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--prepare": prepare()
    elif sys.argv[1]=="--run": run()
    elif sys.argv[1]=="--final": final_worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]),int(sys.argv[6]))
