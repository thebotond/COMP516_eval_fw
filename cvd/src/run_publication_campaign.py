#!/usr/bin/env python3
"""Resumable overnight/publication-candidate optimisation campaign for CVD v1.

This is a finite-budget RESEARCH campaign, not a guarantee of finding a
global optimum or of publication-grade validity/privacy. Final real TEST
observations remain sealed. Only 7 substantive generators are optimised;
independent marginals are a fixed negative control (one bookkeeping trial).
Whole-row bootstrap is excluded: it reproduces real records verbatim.

What it does:
  - freezes data hashes, script SHA-256s, budgets and hardware context
  - runs exactly ONE generator process at a time (GPU and RAM safety)
  - uses real TRAIN for HPO fits and real TUNE only for selection
  - chooses a reproducible Optuna/TPE search, with research search ranges
  - refits the selected parameters on TRAIN+TUNE for 3 final seeds
  - writes a 54,723-row synthetic.csv with each fitted checkpoint
  - saves persistent Optuna SQLite DB, per-trial logs, run manifests, status
  - resumes interrupted work without redoing completed trials/refits
  - protects against disk exhaustion, excessive process-tree resident memory
  - stops only the generator process group on cancellation/limits
  - never touches real test.csv and never runs privacy-unsafe row bootstrap.

Commands:
    python src/run_publication_campaign.py --dry-run
    python src/run_publication_campaign.py --run
    python src/run_publication_campaign.py --status
    python src/run_publication_campaign.py --stop

Run from the project's Python environment. Launch detached via the
systemd-inhibit wrapper created alongside this script.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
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

import optuna
import psutil

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN_ID="cvd_v1_research_20261123"
OUT=ROOT/"results"/"generators"/"cvd_v1"/"publication_campaigns"/CAMPAIGN_ID
TRAINING=OUT/"training"
SEEDS=[42,43,44]
# Research budgets: fixed in advance, sensible search resources for 16 GB GPU.
# No claim of global optimality or equal mathematical search-space complexity.
BUDGETS={
    "gaussian_copula":36,
    "chow_liu":40,
    "mixed_gmm":36,
    "independent_marginals":1, # fixed control, not an optimisable model
    "tvae":32,
    "ctgan":32,
    "tabddpm":30,
    "ganblrpp":24,
}
ORDER=list(BUDGETS)
CPU_MODELS={"gaussian_copula","chow_liu","mixed_gmm",
            "independent_marginals","ganblrpp"}
# Cap on PROPORTIONAL set size (PSS), not the sum of RSS of forked
# Python workers. RSS would count shared memory once per child and would
# spuriously terminate SDV/PyTorch transformations with many workers.
PSS_LIMIT_BYTES=25*1024**3
MIN_AVAILABLE_BYTES=2*1024**3
DISK_RESERVE_BYTES=30*1024**3
MAX_SINGLE_JOB_SECONDS=24*3600
POLL_SECONDS=10
SOURCE_FILES=[
    "src/generator_common.py",
    "src/train_gaussian_copula.py",
    "src/train_chow_liu.py",
    "src/train_mixed_gmm.py",
    "src/train_independent_marginals.py",
    "src/train_tvae.py",
    "src/train_ctgan.py",
    "src/train_tabddpm.py",
    "src/train_ganblrpp.py",
    "src/arf_compat.py",
    "src/statistical_models.py",
    "src/generate_cvd.py",
]


def now()->str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path:Path,data:dict)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,indent=2,default=str)+"\n")
    tmp.replace(path)


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def frozen_source_hashes()->dict:
    return {name:sha256(ROOT/name) for name in SOURCE_FILES}


def system_info()->dict:
    try:
        gpu=subprocess.run(
            ["nvidia-smi","--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],capture_output=True,text=True,
            timeout=5,check=False,
        ).stdout.strip()
    except Exception:
        gpu="nvidia-smi unavailable"
    return {
        "machine":platform.node(),
        "python":sys.version,
        "platform":platform.platform(),
        "cpu_count":os.cpu_count(),
        "ram_total":psutil.virtual_memory().total,
        "gpu":gpu,
        "free_disk_at_start":shutil.disk_usage(ROOT).free,
    }


def data_manifest()->dict:
    # The manifest was created by preprocessing. Do NOT read TEST.csv.
    p=ROOT/"data/processed/cvd_v1/manifest.json"
    d=json.loads(p.read_text())
    return {"counts":d["counts"],"file_hashes":d["file_hashes"],
            "source_sha256":d.get("source_sha256")}


def plan()->dict:
    return {
        "campaign_id":CAMPAIGN_ID,
        "created_utc":now(),
        "status":"initialized",
        "dataset":"CVD v1 (recorded cross-sectional status, not incident 10-year risk)",
        "data":data_manifest(),
        "models":ORDER,
        "tuning_trial_budgets":BUDGETS,
        "tune_train_rows":20000,
        "synthetic_rows_per_trial":6000,
        "seeds":SEEDS,
        "final_fit":"TRAIN+TUNE only; 54,723 rows, final TEST sealed",
        "model_selection":"TSTR logistic Brier on TUNE + 0.5×invalid-rate",
        "optimization":"Optuna TPE, seed 42, native model research-mode hyperparameters",
        "resource_limits":{
            "serial_jobs":True,
             "child_plus_descendants_max_pss_bytes":PSS_LIMIT_BYTES,
            "minimum_available_system_memory_bytes":MIN_AVAILABLE_BYTES,
            "min_free_disk_bytes":DISK_RESERVE_BYTES,
            "max_single_job_sec":MAX_SINGLE_JOB_SECONDS,
        },
        "model_roles":{
            "independent_marginals":"fixed, deliberately dependence-destroying control",
            "row_bootstrap":"EXCLUDED (exact real-record disclosure)",
        },
        "code_hashes_sha256":frozen_source_hashes(),
        "hardware":system_info(),
        "citation_warning":
            "Final generator fitting is not publication readiness. Requires "
            "independent TEST evaluation, controlled failure detection, privacy "
            "and subgroup assessment, repeated-sample uncertainty.",
    }


def summary_paths(model:str):
    base=TRAINING/model
    return base/"tuning",base/"replicate_02",base/"replicate_03"


def trials_so_far(folder:Path,model:str)->int:
    database=folder/"optuna.db"
    if not database.exists():return 0
    study=optuna.load_study(
        study_name=f"{model}_cvd_v1",
        storage=f"sqlite:///{database.resolve()}",
    )
    return len(study.trials)


def is_complete(folder:Path,model:str)->bool:
    manifest=folder/"final_manifest.json"
    if not manifest.is_file():return False
    try:
        meta=json.loads(manifest.read_text())
        return (
            meta.get("model")==model and
            meta.get("test_not_accessed") is True and
            meta.get("n_development")==54723 and
            meta.get("synthetic_n")==54723 and
            (folder/"final"/"synthetic.csv").is_file()
        )
    except (ValueError,OSError,TypeError):
        return False


def status_table()->list[dict]:
    rows=[]
    for model in ORDER:
        tuning,rep2,rep3=summary_paths(model)
        events=tuning/"progress.jsonl"
        last=""
        if events.is_file():
            try:
                lines=events.read_text().splitlines()
                if lines:last=json.loads(lines[-1]).get("kind","")
            except (OSError,ValueError):pass
        try:attempted=trials_so_far(tuning,model)
        except Exception:attempted=-1
        rows.append({
            "model":model,
            "hpo_trials_attempted":attempted,
            "hpo_trials_budget":BUDGETS[model],
            "tuning_completed":is_complete(tuning,model),
            "replicate_02_completed":(
                is_complete(rep2,model)
                if model!="independent_marginals" else "not_applicable"
            ),
            "replicate_03_completed":(
                is_complete(rep3,model)
                if model!="independent_marginals" else "not_applicable"
            ),
            "last_hpo_event":last,
        })
    return rows


def print_status():
    if (OUT/"state.json").is_file():
        state=json.loads((OUT/"state.json").read_text())
        print("Campaign:",state.get("state"),"model:",state.get("active_model"),
              "phase:",state.get("active_phase"),
              "time:",state.get("updated_utc"))
        if state.get("last_error"):print("Last error:",state["last_error"])
    for item in status_table():
        print(f"{item['model']:24} HPO "
              f"{item['hpo_trials_attempted']:>3}/{item['hpo_trials_budget']:<3}"
              f" tuning={'Y' if item['tuning_completed'] else '-'}"
              f" rep2={item['replicate_02_completed']}"
              f" rep3={item['replicate_03_completed']}"
              f" last_event={item['last_hpo_event']}")
    print("Full campaign dir:",OUT)


def source_checks(original_plan:dict):
    if original_plan["code_hashes_sha256"]!=frozen_source_hashes():
        raise RuntimeError(
            "Training source code differs from frozen campaign plan. "
            "Refusing to silently mix research implementations; "
            "restore source code or start a NEW campaign ID."
        )
    if original_plan["data"]!=data_manifest():
        raise RuntimeError(
            "Dataset source manifest has changed during campaign."
        )


def process_pss_bytes(proc:psutil.Process)->int:
    """Sum proportional resident memory, avoiding double-counted fork pages.

    PSS counts shared memory fractionally across processes. This is
    essential for TVAE/CTGAN's worker processes, which show large RSS from
    the SAME shared parent memory. Also monitor system-available RAM.
    """
    total=0
    for item in [proc,*proc.children(recursive=True)]:
        try:
            info=item.memory_full_info()
            total+=getattr(info,"pss",getattr(info,"uss",info.rss))
        except (psutil.NoSuchProcess,psutil.AccessDenied,ProcessLookupError):
            pass
    return total


def kill_group(p:subprocess.Popen):
    try:
        os.killpg(p.pid,signal.SIGTERM)
        for _ in range(20):
            if p.poll() is not None:return
            time.sleep(1)
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_one(cmd:list[str], log:Path, model:str,
            phase:str, state:dict)->bool:
    OUT.mkdir(exist_ok=True,parents=True)
    log.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(ROOT).free<DISK_RESERVE_BYTES:
        raise RuntimeError("Disk free below 30 GiB reserve; stopping campaign.")
    env=os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED":"1",
        "OMP_NUM_THREADS":"6",
        "OPENBLAS_NUM_THREADS":"6",
        "MKL_NUM_THREADS":"6",
        "NUMEXPR_NUM_THREADS":"6",
        "TF_CPP_MIN_LOG_LEVEL":"2",
        "TOKENIZERS_PARALLELISM":"false",
    })
    env["CUDA_VISIBLE_DEVICES"]="" if model in CPU_MODELS else "0"
    start=time.monotonic()
    state.update({
        "state":"running","active_model":model,
        "active_phase":phase,"updated_utc":now(),
        "active_log":str(log),"command":cmd,
        "active_pid":None,
    })
    atomic_json(OUT/"state.json",state)
    print(f"[{now()}] START {model} {phase} -> {log}",flush=True)
    with log.open("a",encoding="utf-8") as loghandle:
        loghandle.write("\n======= CAMPAIGN JOB "+now()+" =======\n")
        loghandle.flush()
        p=subprocess.Popen(
            cmd,env=env,cwd=ROOT,
            stdout=loghandle,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        state["active_pid"]=p.pid
        atomic_json(OUT/"state.json",state)
        proc=psutil.Process(p.pid)
        reason=None
        next_state_write=0.
        try:
            while p.poll() is None:
                if (OUT/"STOP").exists():
                    reason="Operator requested stop via STOP file."
                elif time.monotonic()-start > MAX_SINGLE_JOB_SECONDS:
                    reason="Single-model run exceeded 24-hour safety ceiling."
                elif shutil.disk_usage(ROOT).free < DISK_RESERVE_BYTES:
                    reason="Free disk below 30-GiB reserve."
                elif psutil.virtual_memory().available<MIN_AVAILABLE_BYTES:
                    reason="System available RAM below 2 GiB reserve."
                elif process_pss_bytes(proc)>PSS_LIMIT_BYTES:
                    reason="Generator proportional resident memory exceeded 25 GiB."
                if reason:
                    print(f"[{now()}] SAFETY STOP {model}: {reason}",flush=True)
                    kill_group(p)
                    break
                if time.monotonic()>next_state_write:
                    state.update({
                        "updated_utc":now(),
                         "active_pss_gib":round(process_pss_bytes(proc)/1024**3,2),
                        "system_available_gib":round(
                            psutil.virtual_memory().available/1024**3,2),
                        "active_elapsed_sec":round(time.monotonic()-start,1),
                        "free_disk_gib":round(shutil.disk_usage(ROOT).free/1024**3,2),
                    })
                    atomic_json(OUT/"state.json",state)
                    next_state_write=time.monotonic()+20
                time.sleep(POLL_SECONDS)
        except (KeyboardInterrupt,SystemExit):
            kill_group(p)
            raise
    code=p.wait()
    finished={
        "model":model,"phase":phase,
        "returncode":code,"started_utc":None,
        "finished_utc":now(),
        "duration_sec":round(time.monotonic()-start,1),
        "log_file":str(log),
        "reason":reason,
    }
    with (OUT/"jobs.jsonl").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(finished)+"\n")
    state.update({
        "updated_utc":now(),"active_pid":None,
        "last_job":finished,
        "active_model":None,"active_phase":None,
    })
    atomic_json(OUT/"state.json",state)
    print(f"[{now()}] FINISH {model} {phase} "
          f"code={code} elapsed={finished['duration_sec']}s",flush=True)
    if code!=0 or reason is not None:
        state["last_error"]=(
            f"{model} {phase}: exit {code}; "
            f"{reason or 'inspect job log for failure'}"
        )
        atomic_json(OUT/"state.json",state)
        return False
    return True


def run_campaign():
    OUT.mkdir(parents=True,exist_ok=True)
    lockfile=OUT/"campaign.lock"
    with lockfile.open("w") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another optimiser campaign is running. Use --status.",flush=True)
            raise SystemExit(2)
        plan_file=OUT/"plan.json"
        if plan_file.exists():
            frozen=json.loads(plan_file.read_text())
        else:
            frozen=plan()
            atomic_json(plan_file,frozen)
        source_checks(frozen)
        state={
            "campaign_id":CAMPAIGN_ID,
            "state":"running",
            "updated_utc":now(),
            "active_model":None,
            "active_phase":None,
            "campaign_pid":os.getpid(),
            "completed_jobs":[],
            "failed_jobs":[],
        }
        atomic_json(OUT/"state.json",state)
        print("CAMPAIGN START",CAMPAIGN_ID,now(),flush=True)
        print("MODEL ORDER",ORDER,flush=True)
        print("TPE BUDGETS",BUDGETS,flush=True)
        print("REPLICATE SEEDS",SEEDS,flush=True)
        print("STOP: python src/run_publication_campaign.py --stop",flush=True)
        for model in ORDER:
            if (OUT/"STOP").exists():
                state["state"]="stopped_by_operator"
                break
            source_checks(frozen)
            tune,rep2,rep3=summary_paths(model)
            if not is_complete(tune,model):
                try:
                    previous=trials_so_far(tune,model)
                except Exception as exc:
                    state["failed_jobs"].append({
                        "model":model,"phase":"resume_check","error":str(exc)
                    })
                    atomic_json(OUT/"state.json",state)
                    continue
                remaining=max(0,BUDGETS[model]-previous)
                cmd=[
                    sys.executable,"-u",str(ROOT/"src"/f"train_{model}.py"),
                    "--out-dir",str(tune),
                    "--device",("cpu" if model in CPU_MODELS else "cuda"),
                    "--seed",str(SEEDS[0]),
                    "--trials",str(remaining),
                    "--tune-train-rows","20000",
                    "--eval-samples","6000",
                ]
                if (tune/"optuna.db").exists():
                    cmd.append("--resume")
                outcome=run_one(
                    cmd,OUT/"logs"/f"{model}_tuning.log",
                    model,"hpo_and_initial_fit",state,
                )
                if not outcome or not is_complete(tune,model):
                    print("MODEL FAILED / INCOMPLETE:",model,flush=True)
                    state["failed_jobs"].append({
                        "model":model,"phase":"hpo_and_initial_fit",
                        "note":"See study SQLite, progress and job log."
                    })
                    atomic_json(OUT/"state.json",state)
                    continue
            state["completed_jobs"].append(
                {"model":model,"phase":"hpo_and_initial_fit"}
            )
            atomic_json(OUT/"state.json",state)
            if model=="independent_marginals":
                # No genuinely independent *fitted* parameters exist.
                # Additional sampling seeds can be generated separately.
                continue
            for replicate_number,folder in [(2,rep2),(3,rep3)]:
                if (OUT/"STOP").exists():
                    state["state"]="stopped_by_operator"
                    break
                source_checks(frozen)
                if is_complete(folder,model):
                    continue
                cmd=[
                    sys.executable,"-u",str(ROOT/"src"/f"train_{model}.py"),
                    "--out-dir",str(folder),
                    "--device",("cpu" if model in CPU_MODELS else "cuda"),
                    "--seed",str(SEEDS[replicate_number-1]),
                    "--refit-from",str(tune),
                ]
                outcome=run_one(
                    cmd,OUT/"logs"/f"{model}_replicate_{replicate_number:02d}.log",
                    model,f"independent_final_fit_{replicate_number:02d}",
                    state,
                )
                if not outcome or not is_complete(folder,model):
                    state["failed_jobs"].append({
                        "model":model,
                        "phase":f"independent_final_fit_{replicate_number:02d}",
                        "note":"See logs; incomplete runs can resume.",
                    })
                    atomic_json(OUT/"state.json",state)
                    continue
                state["completed_jobs"].append({
                    "model":model,
                    "phase":f"independent_final_fit_{replicate_number:02d}",
                })
                atomic_json(OUT/"state.json",state)
        if state.get("state")!="stopped_by_operator":
            state["state"]=(
                "finished_with_failures" if state["failed_jobs"]
                else "training_complete_requires_independent_evaluation"
            )
        state["updated_utc"]=now()
        state["active_model"]=None
        state["active_phase"]=None
        atomic_json(OUT/"state.json",state)
        print("CAMPAIGN STATUS",state["state"],now(),flush=True)
        print_status()


def stop():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"STOP").write_text("Stop requested by operator "+now()+"\n")
    print("STOP REQUESTED. The runner will stop its ACTIVE generator process "
          "group and preserve earlier checkpoints and Optuna trials. "
          "To resume, delete the STOP file and run --run again.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    actions=p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run",action="store_true")
    actions.add_argument("--run",action="store_true")
    actions.add_argument("--status",action="store_true")
    actions.add_argument("--stop",action="store_true")
    args=p.parse_args()
    if args.dry_run:
        print(json.dumps(plan(),indent=2,default=str))
    elif args.status:
        print_status()
    elif args.stop:
        stop()
    elif args.run:
        if (OUT/"STOP").exists():
            raise SystemExit("STOP file exists. Remove it to resume the campaign.")
        run_campaign()
