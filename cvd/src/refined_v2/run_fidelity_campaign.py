#!/usr/bin/env python3
"""Unattended CVD multi-generator fidelity-HPO campaign.

Train each model sequentially: Optuna TPE on real TRAIN/TUNE, full-development
final fit, two independent final refits. Each completed synthetic set is
immediately assessed on *development-only* marginal/pairwise diagnostics.
The independent real TEST set is NEVER opened by these routines.

Output: results/generators/cvd_v2_fidelity/research_refined_20261125/
        results/comparisons/cvd_v2_fidelity/

Commands:
  python src/run_fidelity_campaign.py --status
  python src/run_fidelity_campaign.py --run
  python src/run_fidelity_campaign.py --stop
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
sys.path.append(str(ROOT/"src"))
DATA=ROOT/"data/processed/cvd_v2_nodbp"
OUT=ROOT/"results/generators/cvd_v2_fidelity/research_refined_20261125"
REPORTS=ROOT/"results/comparisons/cvd_v2_refined_fidelity"
SEEDS=[42,43,44]
BUDGETS={
    "independent_marginals":1,
    "chow_liu":40,
    "gaussian_copula":50,
    "mixed_gmm":48,
    "ganblrpp_calibrated":40,
    "ganblrpp":32,
    "ctgan":80,
    "tvae":64,
    "tabddpm":60,
}
ORDER=list(BUDGETS)
CPU={"gaussian_copula","chow_liu","mixed_gmm",
     "ganblrpp","ganblrpp_calibrated","independent_marginals"}
MODEL_FILES={model:(CODE/f"train_{model}.py" if (CODE/f"train_{model}.py").exists()
                    else ROOT/"src"/f"train_{model}.py") for model in BUDGETS}
SOURCES=[
    CODE/"hpo_fidelity.py",CODE/"run_fidelity_campaign.py",CODE/"statistical_models.py",
    ROOT/"src/prepare_cvd_v2_nodbp.py",ROOT/"src/fidelity_objective_v2.py",
    ROOT/"src/marginal_pairwise_comparison.py",ROOT/"src/generator_common.py",
    ROOT/"src/ganblrpp_stabilized.py",ROOT/"src/arf_compat.py",*MODEL_FILES.values(),
]
RAM_LIMIT_PSS=22*1024**3
RAM_AVAILABLE_MIN=3*1024**3
DISK_RESERVE=25*1024**3
SINGLE_JOB_MAX=14*24*3600
POLL=5

def utc():
    return datetime.now(timezone.utc).isoformat()

def json_write(p:Path,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".temp")
    tmp.write_text(json.dumps(x,indent=2,default=str)+"\n")
    tmp.replace(p)

def sha(p:Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source_state():
    return {str(p.relative_to(ROOT)):sha(p) for p in SOURCES}

def new_plan():
    schema=json.loads((DATA/"schema.json").read_text())
    manifest=json.loads((DATA/"manifest.json").read_text())
    assert schema["version"]==2 and schema["target"]=="cardio" and "dbp" not in schema["all_columns"]
    return {
        "campaign":"CVD: feature fidelity TPE HPO",
        "created_utc":utc(),
        "dataset_schema_sha256":sha(DATA/"schema.json"),
        "data_hashes":manifest["file_hashes"],
        "data_rows":manifest["counts"],
        "dataset_warning":manifest["inherited_screening_criteria"],
        "variables":schema["all_columns"],
        "target_excluded_from_HPO":schema["target"],
        "weights":{
            "numerical_ks":.18,"numerical_w1":.16,
            "categorical_tv":.15,"pair_nn":.14,
            "pair_cc":.12,"pair_nc":.12,
            "measurement_spikes":.08,
            "invalid_or_implausible":.05,
        },
        "models_in_order":ORDER,
        "hpo_trial_budgets":BUDGETS,
        "neural_extension_max":20,
        "extension_rule":"Extend neural searches by up to 20 if relative improvement over last 20 successful trials is at least 1%.",
        "warm_start":"Previous CVD parameters only; all candidates rescored under refined protocol.",
        "final_fit_seeds":SEEDS,
        "candidate_train_rows":manifest["counts"]["train"],
        "tuning_reference":manifest["counts"]["tune"],
        "configuration_confirmation":"Top three distinct configurations evaluated on two additional training seeds; select by mean over three training seeds.",
        "trial_isolation":"Separate subprocess for each candidate/confirmation; per-worker PSS guard and available memory reserve.",
        "synthetic_draws_per_trial":2,
        "synthetic_draw_size":8000,
        "candidate_pairwise_rows":6000,
        "independent_real_TEST":"not accessed or used for selection",
        "model_roles":{
            "independent_marginals":"negative control; no substantive HPO",
            "ganblrpp":"unmodified package; failures retained honestly",
            "ganblrpp_calibrated":
                "SEPARATE modified empirical CPT kDB variant, not original",
        },
        "source_hashes":source_state(),
        "cpu":platform.processor(),
        "python":sys.version.split()[0],
        "ram_gib":round(psutil.virtual_memory().total/1024**3,2),
        "disk_free_gib":round(shutil.disk_usage(ROOT).free/1024**3,2),
        "limitations":[
            "Finite HPO cannot guarantee global optimality.",
            "The objective measures marginal/pairwise fidelity, not target risk utility.",
            "Real TUNE is model-selection data; final evaluation must use sealed TEST.",
            "No privacy guarantee or domain-general claims from this dataset.",
            "GANBLR++ official can fail due upstream implementation defects.",
        ],
    }

def resources(proc):
    tree=[proc,*proc.children(recursive=True)]
    pss=0
    for item in tree:
        try:
            info=item.memory_full_info()
            pss+=getattr(info,"pss",getattr(info,"uss",info.rss))
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            pass
    return pss

def status():
    if (OUT/"state.json").is_file():
        s=json.loads((OUT/"state.json").read_text())
        print("STATE",s.get("status"),"ACTIVE",s.get("model"),
              "PHASE",s.get("phase"),"UPDATED",s.get("updated"),
              "PSS_GIB",s.get("PSS_GiB"),"RAM_AVAILABLE_GIB",
              s.get("RAM_available_GiB"))
        if s.get("failure"):print("FAILURE",s["failure"])
    print("MODEL                       HPO RECORDED   SUCCESSFUL   FINAL SEED FITS")
    for model in ORDER:
        base=OUT/model
        attempts=0; successful=0
        try:
            import optuna
            db=base/"tuning/optuna.db"
            if db.exists():
                st=optuna.load_study(
                    study_name=f"fidelity_{model}_cvd_v2_nodbp",
                    storage=f"sqlite:///{db.resolve()}"
                )
                attempts=len(st.trials)
                successful=sum(t.state==optuna.trial.TrialState.COMPLETE for t in st.trials)
        except Exception:
            attempts=-1
        flags=[]
        for slot in ("tuning","replicate_02","replicate_03"):
            file=base/slot/"final_manifest.json"
            flags.append("Y" if file.exists() else "-")
        if model=="independent_marginals":
            flags[-2:]=["n/a","n/a"]
        print(f"{model:27} {attempts:3}/{BUDGETS[model]:<3}          {successful:3}       "
              f"{' / '.join(flags)}")
    print("PLAN",OUT/"plan.json")

def kill(p):
    try:
        os.killpg(p.pid,signal.SIGTERM)
        for _ in range(16):
            if p.poll() is not None:return
            time.sleep(1)
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass

def exec_job(cmd:list[str],model:str,phase:str,state:dict)->bool:
    folder=OUT/"logs"
    folder.mkdir(exist_ok=True,parents=True)
    log=folder/f"{model}_{phase}.log"
    env=os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED":"1",
        "OMP_NUM_THREADS":"6","MKL_NUM_THREADS":"6",
        "OPENBLAS_NUM_THREADS":"6","NUMEXPR_NUM_THREADS":"6",
        "TF_CPP_MIN_LOG_LEVEL":"2",
        "TOKENIZERS_PARALLELISM":"false",
        "CUDA_VISIBLE_DEVICES":"" if model in CPU else "0",
    })
    state.update({
        "status":"running","model":model,
        "phase":phase,"updated":utc(),
        "active_log":str(log),"command":cmd,
    })
    json_write(OUT/"state.json",state)
    start=time.monotonic()
    print("START",utc(),model,phase,flush=True)
    with log.open("a") as stream:
        stream.write("\n\n==== JOB "+utc()+" ====\n")
        stream.flush()
        p=subprocess.Popen(
            cmd,env=env,cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state["active_pid"]=p.pid
        json_write(OUT/"state.json",state)
        proc=psutil.Process(p.pid)
        why=None
        while p.poll() is None:
            if (OUT/"STOP").exists():
                why="STOP requested by user"
            elif time.monotonic()-start>SINGLE_JOB_MAX:
                why="job exceeded 14-day safety ceiling"
            elif shutil.disk_usage(ROOT).free<DISK_RESERVE:
                why="disk free below 25-GiB reserve"
            elif psutil.virtual_memory().available<RAM_AVAILABLE_MIN:
                why="available RAM below 3-GiB reserve"
            elif resources(proc)>RAM_LIMIT_PSS:
                why="process tree PSS over 22GiB"
            if why:
                print("RESOURCE_STOP",utc(),model,phase,why,flush=True)
                kill(p)
                break
            state.update({
                "updated":utc(),
                "elapsed_sec":round(time.monotonic()-start,1),
                "PSS_GiB":round(resources(proc)/1024**3,2),
                "RAM_available_GiB":round(
                    psutil.virtual_memory().available/1024**3,2
                ),
                "disk_free_GiB":round(
                    shutil.disk_usage(ROOT).free/1024**3,2
                ),
            })
            json_write(OUT/"state.json",state)
            time.sleep(POLL)
    code=p.wait()
    outcome={
        "model":model,"phase":phase,"finished_utc":utc(),
        "elapsed_sec":round(time.monotonic()-start,1),
        "exit_code":code,"reason":why,"log":str(log),
    }
    with (OUT/"jobs.jsonl").open("a") as f:
        f.write(json.dumps(outcome)+"\n")
    state.update({"updated":utc(),"active_pid":None})
    json_write(OUT/"state.json",state)
    print("FINISH",utc(),model,phase,"EXIT",code,
          "SECONDS",outcome["elapsed_sec"],flush=True)
    if code!=0 or why is not None:
        state["failure"]=(f"{model} / {phase}: exit {code}; "
                           f"{why or 'consult job log'}")
        json_write(OUT/"state.json",state)
        return False
    return True

def after_fit_compare(model:str,stage:str):
    """Save visible marginal/pairwise plots for each completed v2 run."""
    import sys
    sys.path.insert(0,str(ROOT/"src"))
    from marginal_pairwise_comparison import Entry,evaluate_entry
    file=OUT/model/stage/"final/synthetic.csv"
    if not file.is_file():
        return
    schema=json.loads((DATA/"schema.json").read_text())
    for other in (OUT/model).glob("*/final/synthetic.csv"):
        if other!=file and sha(other)==sha(file):raise ValueError(f"Duplicate final synthetic datasets: {file} and {other}")
    cat=schema["categorical_columns"]
    dtype={c:"string" for c in cat}
    # TRAIN and TUNE ONLY; independent real TEST never read.
    ref=pd.concat([
        pd.read_csv(DATA/"train.csv",dtype=dtype),
        pd.read_csv(DATA/"tune.csv",dtype=dtype),
    ],ignore_index=True)
    entry=Entry(
        model=model,experiment=f"cvd_v2_nodbp__{stage}",
        filepath=file,origin="v2_refined_research_fit",
    )
    print("PLOTTING",model,stage,flush=True)
    results=evaluate_entry(
        entry,ref,
        numerical=schema["numerical_columns"],
        categorical=cat,
        output_root=REPORTS,max_pair_rows=12000,save_plots=True,
    )
    json_write(REPORTS/f"latest_{model}_{stage}.json",results)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"campaign.lock").open("w") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An optimiser campaign is already running.")
        p=OUT/"plan.json"
        if p.exists():
            saved=json.loads(p.read_text())
            if saved["source_hashes"]!=source_state():
                raise RuntimeError("Frozen training code changed. Do not silently resume.")
            if saved["data_hashes"]!=json.loads((DATA/"manifest.json").read_text())["file_hashes"]:raise RuntimeError("Data manifest changed.")
            if saved["dataset_schema_sha256"]!=sha(DATA/"schema.json"):
                raise RuntimeError("Dataset schema changed.")
        else:
            saved=new_plan()
            json_write(p,saved)
        for part in ("train","tune"):
            if sha(DATA/(part+".csv"))!=saved["data_hashes"][part]:
                raise RuntimeError(f"Frozen {part} checksum mismatch")
        state={
            "status":"running","created":utc(),
            "runner_pid":os.getpid(),
            "model":None,"phase":None,
            "completed":[],"failures":[],
        }
        json_write(OUT/"state.json",state)
        print("RESEARCH V2 CAMPAIGN START",utc(),flush=True)
        print("BUDGETS",BUDGETS,flush=True)
        for model in ORDER:
            if (OUT/"STOP").exists():
                state["status"]="operator_stopped"
                break
            base=OUT/model
            tuning=base/"tuning"
            if not (tuning/"final_manifest.json").is_file():
                cmd=[
                    sys.executable,"-u",str(CODE/"hpo_fidelity.py"),
                    "--model",model,"--data",str(DATA),
                    "--output",str(tuning),
                    "--trials",str(BUDGETS[model]),
                    "--seed",str(SEEDS[0]),
                    "--samples","8000","--sample-repeats","2",
                    "--pair-rows","6000",
                    "--device","cpu" if model in CPU else "cuda",
                ]
                if model=="independent_marginals":
                    cmd[cmd.index("--samples")+1]="6000"
                success=exec_job(cmd,model,"hpo_and_final_seed42",state)
                if not success or not (tuning/"final_manifest.json").exists():
                    state["failures"].append(
                        {"model":model,"phase":"tune","note":"failed / incomplete"}
                    )
                    json_write(OUT/"state.json",state)
                    continue
            try:after_fit_compare(model,"tuning")
            except Exception as ex:
                print("PLOT_ERROR",model,str(ex),flush=True)
                state["failures"].append({
                    "model":model,"phase":"plots","error":str(ex)
                })
            if model=="independent_marginals":
                state["completed"].append(model)
                json_write(OUT/"state.json",state)
                continue
            for i,seed in [(2,43),(3,44)]:
                if (OUT/"STOP").exists():
                    state["status"]="operator_stopped"
                    break
                dest=base/f"replicate_{i:02d}"
                if not (dest/"final_manifest.json").is_file():
                    cmd=[
                        sys.executable,"-u",str(CODE/"hpo_fidelity.py"),
                        "--model",model,
                        "--data",str(DATA),
                        "--output",str(dest),
                        "--seed",str(seed),
                        "--refit-from",str(tuning),
                        "--device","cpu" if model in CPU else "cuda",
                    ]
                    success=exec_job(cmd,model,f"replicate_{i:02d}",state)
                    if not success or not (dest/"final_manifest.json").is_file():
                        state["failures"].append({
                            "model":model,"phase":f"replicate_{i:02d}"
                        })
                        json_write(OUT/"state.json",state)
                        continue
                try:after_fit_compare(model,f"replicate_{i:02d}")
                except Exception as ex:
                    print("PLOT_ERROR",model,i,str(ex),flush=True)
                    state["failures"].append({"model":model,"phase":f"replicate_{i:02d}_plots","error":str(ex)})
            if all((base/stage/"final_manifest.json").is_file() for stage in ("tuning","replicate_02","replicate_03")):
                state["completed"].append(model)
            state["updated"]=utc()
            json_write(OUT/"state.json",state)
        if state.get("status")!="operator_stopped":
            state["status"]=(
                "complete_with_failures" if state["failures"]
                else "training_completed_requires_independent_evaluation"
            )
        state["updated"]=utc()
        state["model"]=None
        state["phase"]=None
        json_write(OUT/"state.json",state)
        print("CAMPAIGN_FINISHED",state["status"],utc(),flush=True)
        status()

def run_with_resource_lock(wait:bool):
    lock=ROOT.parent/"diabetes/results/generators/diabetes_fidelity/research_20261125/campaign.lock"
    if not lock.exists():
        raise RuntimeError("Expected diabetes campaign lock does not exist")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"queue.lock").open("a") as queue_lock:
        try:fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("CVD campaign is already queued or active")
        with lock.open("a") as shared:
            while True:
                if (OUT/"STOP").exists():
                    json_write(OUT/"state.json",{"status":"operator_stopped","updated":utc()})
                    return
                try:
                    fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if not wait:raise RuntimeError("Diabetes campaign active; use --queue")
                    json_write(OUT/"state.json",{"status":"queued_behind_diabetes","updated":utc(),"runner_pid":os.getpid(),"model":None,"phase":"waiting_for_resource_lock"})
                    time.sleep(10)
            run()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run",action="store_true")
    action.add_argument("--queue",action="store_true",help="Wait for the diabetes campaign lock before training.")
    action.add_argument("--status",action="store_true")
    action.add_argument("--stop",action="store_true")
    action.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.status:
        status()
    elif args.stop:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"STOP").write_text("Operator stop request: "+utc()+"\n")
        print("STOP requested; current worker will terminate safely.")
    elif args.dry_run:
        print(json.dumps(new_plan(),indent=2))
    else:
        if (OUT/"STOP").exists():
            raise SystemExit("Remove the existing STOP file before resuming.")
        run_with_resource_lock(args.queue)
