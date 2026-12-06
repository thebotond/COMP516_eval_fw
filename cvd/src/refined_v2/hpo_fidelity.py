#!/usr/bin/env python3
"""Leakage-safe CVD fidelity-focused Optuna generator training.

Why a NEW runner? The old runner optimised TSTR CVD-status Brier, which
does not prioritise marginal and pairwise feature fidelity. This
runner uses a transparent, prespecified multi-component fidelity loss
and writes per-trial metrics and fitted model checkpoints for each seed.

Runs are durable/resumable. Source TRAIN is fit data; source TUNE is
only for HPO. Real TEST is never opened here.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib
import json
import logging
import os
import random
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from fidelity_objective_v2 import (
    WEIGHTS,evaluate_fidelity,real_real_noise,screening_failure
)

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
sys.path.append(str(ROOT/"src"))
DATA=ROOT/"data/processed/cvd_v2_nodbp"
DEST=ROOT/"results/generators/cvd_v2_fidelity/research_refined_20261125"
RESEARCH_MODELS=(
    "ctgan","tvae","tabddpm","gaussian_copula",
    "chow_liu","mixed_gmm","independent_marginals",
    "ganblrpp","ganblrpp_calibrated",
)
CPU_MODELS={
    "gaussian_copula","chow_liu","mixed_gmm",
    "independent_marginals","ganblrpp","ganblrpp_calibrated",
}


def timestamp()->str:
    return datetime.now(timezone.utc).isoformat()


def digest(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path:Path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,indent=2,default=str)+"\n")
    tmp.replace(path)


def event(path:Path,name:str,**fields):
    row={"timestamp_utc":timestamp(),"kind":name,**fields}
    with path.open("a") as stream:
        stream.write(json.dumps(row,default=str)+"\n")
        stream.flush()
    logging.info("EVENT %s %s",name,fields)


def seed_everything(seed:int):
    random.seed(seed)
    np.random.seed(seed%(2**32-1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def space(trial:optuna.Trial,model:str,smoke:bool)->dict:
    """Prespecified search ranges, valid for v2 schema and hardware."""
    if smoke:
        if model=="ctgan":
            return {
                "epochs":2,"batch_size":128,"embedding_dim":32,
                "g_width":64,"d_width":64,"g_layers":2,"d_layers":2,
                "generator_lr":2e-4,"discriminator_lr":2e-4,
                "generator_decay":1e-6,"discriminator_decay":1e-6,
                "discriminator_steps":1,"pac":8,"log_frequency":True,
                "enforce_bounds":False,
            }
        if model=="tvae":
            return {
                "epochs":2,"batch_size":128,"embedding_dim":32,
                "compress_width":64,"decompress_width":64,
                "n_layers":2,"l2scale":1e-5,"loss_factor":2,
                "enforce_bounds":False,
            }
        if model=="tabddpm":
            return {
                "steps":3,"batch_size":64,"width":64,
                "dropout":0.,"lr":1e-3,
                "weight_decay":1e-5,"num_timesteps":16,
            }
        if model=="gaussian_copula":
            return {
                f"marginal_{c}":"norm"
                for c in json.loads((DATA/"schema.json").read_text())["numerical_columns"]
            }
        if model=="chow_liu":
            return {"n_bins":3,"alpha":.5,"root_strategy":"target"}
        if model=="mixed_gmm":
            return {
                "n_components":2,"covariance_type":"diag",
                "reg_covar":1e-3,"alpha":.5,"max_iter":10,
            }
        if model=="independent_marginals":
            return {"control":"independent_empirical"}
        if model=="ganblrpp":
            return {
                "k":0,"epochs":1,"warmup_epochs":1,"batch_size":128
            }
        return {
            "k":0,"epochs":0,"warmup_epochs":3,"batch_size":128,
            "n_components":4,"native_blend":0.,"alpha":2.,
        }
    c=lambda name,options:trial.suggest_categorical(name,options)
    f=lambda name,low,high:trial.suggest_float(name,low,high,log=True)
    if model=="ctgan":
        batch=c("batch_size",[256,512,1024])
        return {
            "epochs":c("epochs",[300,600,900,1200,1800,2400]),
            "batch_size":batch,
            "embedding_dim":c("embedding_dim",[64,128,256,512]),
            "g_width":c("g_width",[128,256,512,768,1024]),
            "d_width":c("d_width",[128,256,512,768,1024]),
            "g_layers":c("g_layers",[2,3]),
            "d_layers":c("d_layers",[2,3]),
            "generator_lr":f("generator_lr",7e-5,5e-4),
            "discriminator_lr":f("discriminator_lr",7e-5,5e-4),
            "generator_decay":c("generator_decay",[1e-6,1e-5]),
            "discriminator_decay":c("discriminator_decay",[1e-6,1e-5]),
            "discriminator_steps":c("discriminator_steps",[1,2,3,5]),
            "pac":c("pac",[4,8,16]),
            "log_frequency":c("log_frequency",[True,False]),
            "enforce_bounds":c("enforce_bounds",[True,False]),
        }
    if model=="tvae":
        return {
            "epochs":c("epochs",[350,700,1100,1500,2200,3000]),
            "batch_size":c("batch_size",[256,512,1024]),
            "embedding_dim":c("embedding_dim",[64,128,256,512]),
            "compress_width":c("compress_width",[128,256,512,768,1024]),
            "decompress_width":c("decompress_width",[128,256,512,768,1024]),
            "n_layers":c("n_layers",[2,3]),
            "l2scale":f("l2scale",1e-7,1e-4),
            "loss_factor":c("loss_factor",[1,2,4,6]),
            "enforce_bounds":c("enforce_bounds",[True,False]),
        }
    if model=="tabddpm":
        return {
            "steps":c("steps",[8000,16000,24000,30000,40000,60000]),
            "batch_size":c("batch_size",[256,512,1024]),
            "width":c("width",[128,256,512,768,1024]),
            "dropout":c("dropout",[0.,.1,.2]),
            "lr":f("lr",1e-4,1.5e-3),
            "weight_decay":f("weight_decay",1e-6,1e-3),
            "num_timesteps":c("num_timesteps",[500,1000]),
        }
    if model=="gaussian_copula":
        return {
            **{"marginal_"+column:c("marginal_"+column,
                                ["norm","truncnorm","beta","gamma","uniform"])
                for column in json.loads((DATA/"schema.json").read_text())["numerical_columns"]},
            "enforce_bounds":c("enforce_bounds",[True,False]),
        }
    if model=="chow_liu":
        return {
            "n_bins":c("n_bins",[3,5,8,12,16]),
            "alpha":c("alpha",[.001,.01,.1,1.,5.]),
            "root_strategy":c("root_strategy",["target","max_information"]),
        }
    if model=="mixed_gmm":
        return {
            "n_components":c("n_components",[4,8,12,16,24,32,48]),
            "covariance_type":c("covariance_type",["diag","full"]),
            "reg_covar":c("reg_covar",[1e-5,1e-4,1e-3]),
            "alpha":c("alpha",[.05,.5,2.]),
            "max_iter":c("max_iter",[120,240,360]),
            "numeric_transform":c("numeric_transform",["standard","quantile_normal"]),
        }
    if model=="independent_marginals":
        return {"control":c("control",["independent_empirical"])}
    if model=="ganblrpp":
        return {
            "k":c("k",[0,1]),"epochs":c("epochs",[2,5,10]),
            "warmup_epochs":c("warmup_epochs",[5,10,20,40]),
            "batch_size":c("batch_size",[128,256,512,768,1024]),
        }
    if model=="ganblrpp_calibrated":
        return {
            "k":c("k",[0,1,2]),
            "epochs":c("epochs",[0,2,5]),
            "warmup_epochs":c("warmup_epochs",[5,15,30]),
            "batch_size":c("batch_size",[128,256]),
            "n_components":c("n_components",[4,6,8]),
            "native_blend":c("native_blend",[0.,.05,.2,.5]),
            "alpha":c("alpha",[.1,1.,5.]),
        }
    raise ValueError(model)


def load_data(folder:Path,smoke:bool,seed:int):
    manifest=json.loads((folder/"manifest.json").read_text())
    schema=json.loads((folder/"schema.json").read_text())
    if schema["version"]!=2 or schema["target"]!="cardio" or "dbp" in schema["all_columns"]:
        raise ValueError("This campaign requires the frozen CVD v2 schema.")
    for part in ("train","tune"):
        if digest(folder/(part+".csv"))!=manifest["file_hashes"][part]:
            raise ValueError(f"Frozen {part} checksum mismatch")
    dtype={c:"string" for c in schema["categorical_columns"]}
    train=pd.read_csv(folder/"train.csv",dtype=dtype)
    tune=pd.read_csv(folder/"tune.csv",dtype=dtype)
    assert list(train.columns)==schema["all_columns"]
    assert list(tune.columns)==schema["all_columns"]
    for c in schema["categorical_columns"]:
        train[c]=train[c].astype(str)
        tune[c]=tune[c].astype(str)
    if smoke:
        train=train.sample(n=700,random_state=seed)
        tune=tune.sample(n=400,random_state=seed+1)
    return train.reset_index(drop=True),tune.reset_index(drop=True),schema,manifest


def get_generator(model_name:str,device:str,data:Path):
    module=importlib.import_module("train_"+model_name)
    module.args=SimpleNamespace(
        data_dir=data,preview=False,device=device,smoke=False
    )
    return module


def score_worker(spec):
    train,tune,schema,_=load_data(Path(spec["data"]),spec["smoke"],spec["split_seed"])
    module=get_generator(spec["model"],spec["device"],Path(spec["data"]))
    folder=Path(spec["folder"])
    seed=int(spec["seed"])
    seed_everything(seed)
    started=time.monotonic()
    fitted,sample=module.fit(train.copy(deep=True),spec["params"],seed,folder,spec["smoke"])
    parts=[]
    hashes=[]
    from fidelity_objective_v2 import canonicalize
    for rep in range(spec["repeats"]):
        syn=sample(spec["samples"],seed+77000+rep*739)
        canonical=canonicalize(syn,schema)
        hashes.append(hashlib.sha256(pd.util.hash_pandas_object(canonical,index=False).values.tobytes()).hexdigest())
        score,details=evaluate_fidelity(tune,syn,schema,pair_rows=spec["pair_rows"])
        if not np.isfinite(score) or "components" not in details:
            raise ValueError(f"Invalid synthetic candidate: {details.get('error')}")
        details["outcome_prevalence_real"]=float(tune[schema["target"]].mean())
        details["outcome_prevalence_synthetic"]=float(canonical[schema["target"]].mean())
        parts.append({"score":score,"details":details})
    if len(set(hashes))!=len(hashes):raise RuntimeError("Duplicate synthetic draws despite different seeds")
    vals=[p["score"] for p in parts]
    report={"model":spec["model"],"params":spec["params"],"value":float(np.mean(vals)),
            "training_seed":seed,"sample_hashes":hashes,"replicate_objectives":vals,
            "replicate_sd":float(np.std(vals,ddof=1)) if len(vals)>1 else 0.,
            "replicate_diagnostics":parts,"elapsed_seconds":time.monotonic()-started}
    atomic_json(folder/"fidelity_metrics.json",report)

def isolated_score(args,params,seed,folder):
    import subprocess,psutil
    folder.mkdir(parents=True,exist_ok=True)
    spec={"model":args.model,"data":str(args.data.resolve()),"device":args.device,
          "folder":str(folder.resolve()),"params":params,"seed":seed,"split_seed":args.seed,
          "smoke":args.smoke,"samples":args.samples,"repeats":args.sample_repeats,
          "pair_rows":args.pair_rows}
    path=folder/"worker_spec.json"
    atomic_json(path,spec)
    with (folder/"worker.log").open("a") as log:
        child=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(path.resolve())],
                               stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        proc=psutil.Process(child.pid)
        started=time.monotonic()
        while child.poll() is None:
            if time.monotonic()-started>12*3600 or psutil.virtual_memory().available<4*1024**3:
                reason="trial time/memory reserve"
            else:
                try:
                    pss=sum(getattr(x.memory_full_info(),"pss",x.memory_info().rss)
                            for x in [proc,*proc.children(recursive=True)])
                    reason="trial PSS exceeded 18 GiB" if pss>18*1024**3 else None
                except (psutil.NoSuchProcess,psutil.AccessDenied):reason=None
            if reason:
                for x in proc.children(recursive=True):
                    try:x.kill()
                    except psutil.NoSuchProcess:pass
                child.kill();child.wait()
                raise RuntimeError(reason)
            time.sleep(3)
        if child.returncode!=0:raise RuntimeError(f"Trial worker exited {child.returncode}; see {folder/'worker.log'}")
    return json.loads((folder/"fidelity_metrics.json").read_text())

def run(args):
    model=args.model
    folder=args.output.expanduser().resolve()
    folder.mkdir(parents=True,exist_ok=True)
    logfolder=folder/"trials"
    logfolder.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(folder/"training.log",mode="a"),
        ],
        force=True,
    )
    logfile=folder/"events.jsonl"
    if not logfile.exists():logfile.write_text("")
    train,tune,schema,data_manifest=load_data(args.data,args.smoke,args.seed)
    final=folder/"final"
    finmeta=folder/"final_manifest.json"
    if finmeta.is_file():
        print("ALREADY COMPLETED",model,finmeta,flush=True)
        return
    module=get_generator(model,args.device,args.data)
    if args.refit_from is not None:
        # Independent refit with a new fit seed, exactly the tuning run's
        # selected parameters and EXACT same source-train/tune hashes.
        source=args.refit_from.expanduser().resolve()
        source_manifest=source/"final_manifest.json"
        best_file=source/"best_params.json"
        if not source_manifest.is_file() or not best_file.is_file():
            raise FileNotFoundError(
                f"Provide a complete HPO run to --refit-from: {source}"
            )
        selected=json.loads(source_manifest.read_text())
        if selected.get("model")!=model:
            raise ValueError("Model mismatch for repeated fit.")
        if selected.get("source_file_hashes")!=data_manifest["file_hashes"]:
            raise ValueError("Repeated fit data provenance mismatch.")
        if selected.get("is_smoke"):
            raise ValueError("Cannot publication-refit smoke parameters.")
        params=json.loads(best_file.read_text())
        full=pd.concat([train,tune],ignore_index=True)
        final.mkdir(parents=True,exist_ok=True)
        seed_final=args.seed+800_003
        seed_everything(seed_final)
        event(logfile,"replicate_fit_started",model=model,
              rows=len(full),source=str(source),seed=seed_final)
        started=time.monotonic()
        fitted,sample=module.fit(
            full.copy(deep=True),params,seed_final,final,False
        )
        module.persist(fitted,final)
        from fidelity_objective_v2 import canonicalize
        raw=sample(len(full),args.seed+900_005)

        generated=canonicalize(raw,schema)
        assert generated.shape==(len(full),len(schema["all_columns"]))
        checks=screening_failure(generated,schema)
        if checks["invalid_schema_fraction"]>0:raise ValueError(f"Final replicate schema failure: {checks}")
        generated.to_csv(final/"synthetic.csv",index=False)
        for other in folder.parent.glob("*/final/synthetic.csv"):
            if other!=final/"synthetic.csv" and (other.parent.parent/"final_manifest.json").exists() and digest(other)==digest(final/"synthetic.csv"):
                raise RuntimeError(f"Duplicate final synthetic dataset: {other}")
        atomic_json(folder/"best_params.json",params)
        atomic_json(folder/"run_context.json",{
            "mode":"independent_final_fit",
            "source_HPO_run":str(source),
            "seed":args.seed,
            "data_hashes":data_manifest["file_hashes"],
            "model":model,
        })
        final_score,final_details=evaluate_fidelity(full,generated,schema,pair_rows=6000)
        atomic_json(folder/"development_fidelity.json",{"objective":final_score,"details":final_details,"reference":"TRAIN+TUNE"})
        atomic_json(finmeta,{
            "model":model,"dataset":"cvd_v2_nodbp",
            "source_HPO_run":str(source),
            "best_trial":selected["best_trial"],
            "best_tune_objective":selected["best_tune_objective"],
            "best_params":params,
            "source_file_hashes":data_manifest["file_hashes"],
            "n_development":len(full),
            "synthetic_n":len(generated),
            "removed_predictor":"dbp",
            "seed_final":seed_final,
            "test_not_accessed":True,
            "is_smoke":False,
            "generation_checks":checks,
            "synthetic_sha256":digest(final/"synthetic.csv"),
            
            "seed_sample":args.seed+900_005,
            "elapsed_seconds":time.monotonic()-started,
            "model_methodology_warning":(
                "GANBLR++ calibrated is a modified Bayesian-network variant."
                if model=="ganblrpp_calibrated" else None
            ),
        })
        event(logfile,"replicate_fit_completed",
              model=model,synthetic_n=len(generated),
              seconds=round(time.monotonic()-started,1))
        print("REPLICATE_COMPLETE",model,folder,flush=True)
        return
    # Frozen experiment identity: don't silently mix data or scoring code
    # changes into a resumed Optuna study.
    fingerprint={
        "model":model,
        "dataset_schema_sha256":digest(args.data/"schema.json"),
        "data_train_sha256":data_manifest["file_hashes"]["train"],
        "data_tune_sha256":data_manifest["file_hashes"]["tune"],
        "source_sha256s":{
            file.name:digest(file)
            for file in [
                Path(__file__),ROOT/"src/fidelity_objective_v2.py",
                ROOT/"src/marginal_pairwise_comparison.py",
                ROOT/"src/generator_common.py",
                Path(module.__file__), CODE/"statistical_models.py", ROOT/"src/ganblrpp_stabilized.py", ROOT/"src/arf_compat.py",
            ]
        },
        "seed":args.seed,"smoke":args.smoke,"sample_repeats":args.sample_repeats,
        "train_rows":len(train),"tune_rows":len(tune),
        "synth_samples_per_trial":args.samples,
        "pairwise_rows":args.pair_rows,
        "metric_weights":WEIGHTS,
        "device":args.device,
    }
    context=folder/"run_context.json"
    if context.exists():
        if json.loads(context.read_text())!=fingerprint:
            raise RuntimeError("Run context differs: refusing unsafe resume.")
    else:
        atomic_json(context,fingerprint)
    (folder/"dataset_provenance.json").write_text(json.dumps({
        "source_manifest":data_manifest,
        "schema":schema,
        "test_not_opened":True,
    },indent=2)+"\n")
    noise=folder/"real_real_reference.json"
    if not noise.is_file():
        atomic_json(noise,real_real_noise(
            train,tune,schema,size=min(6000,len(train),len(tune)),
            seed=args.seed,
        ))
    study_path=(folder/"optuna.db").resolve()
    storage=f"sqlite:///{study_path}"
    study=optuna.create_study(
        direction="minimize",
        study_name=f"fidelity_{model}_cvd_v2_nodbp",
        storage=storage,load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=args.seed,n_startup_trials=min(12,args.trials),
            multivariate=True,
        ),
    )
    # Warm-start from prior CVD configurations, rescoring every configuration under the new protocol.
    if not args.smoke and not study.trials:
        old=ROOT/"results/generators/cvd_v2_fidelity/research_20261123"/model/"tuning"
        candidates=[]
        if (old/"optuna.db").exists():
            import sqlite3
            # Read parameters from original study read-only; no old objective values are imported.
            with sqlite3.connect(f"file:{old/'optuna.db'}?mode=ro",uri=True) as db:
                ranked=db.execute("SELECT trial_id FROM trials JOIN trial_values USING(trial_id) WHERE state='COMPLETE' ORDER BY value,number").fetchall()
                prior_params=[]
                for (tid,) in ranked:
                    params={}
                    for key,val,dist in db.execute("SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?",(tid,)):
                        params[key]=optuna.distributions.json_to_distribution(dist).to_external_repr(val)
                    prior_params.append(params)
            seen=set()
            for params in prior_params:
                if model in ("ctgan","tvae","gaussian_copula"):params["enforce_bounds"]=False
                if model=="ctgan":params["pac"]=8
                if model=="mixed_gmm":params["numeric_transform"]="standard"
                key=json.dumps(params,sort_keys=True)
                if key in seen:continue
                seen.add(key);candidates.append(params)
                if len(candidates)>=3:break
        if model=="ganblrpp_calibrated":
            candidates.append({"k":0,"epochs":0,"warmup_epochs":5,"batch_size":128,
                               "n_components":6,"native_blend":0.,"alpha":1.})
        if model=="mixed_gmm":
            candidates.append({"n_components":24,"covariance_type":"full","reg_covar":.001,
                               "alpha":.5,"max_iter":240,"numeric_transform":"quantile_normal"})
        for params in candidates:study.enqueue_trial(params,skip_if_exists=True)
    # Duration per trial can vary enormously (neural vs statistical).
    for old in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(old.number,state=optuna.trial.TrialState.FAIL)
    required=max(0,args.trials-sum(t.state!=optuna.trial.TrialState.WAITING for t in study.trials))
    event(logfile,"started",model=model,requested_trials=args.trials,
          completed_existing=len(study.trials),
          remaining_trials=required)
    if args.only_refit and not any(
        t.state==optuna.trial.TrialState.COMPLETE for t in study.trials
    ):
        raise RuntimeError("Cannot refit without any complete HPO trial.")

    def objective(trial):
        t0=time.monotonic()
        trial_dir=logfolder/f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True,exist_ok=True)
        params=space(trial,model,args.smoke)
        atomic_json(trial_dir/"params.json",params)
        event(logfile,"trial_started",model=model,trial=trial.number,
              params=params)
        model_seed=args.seed+439
        try:
            report=isolated_score(args,params,model_seed,trial_dir)
            score=float(report["value"])
            parts=report["replicate_diagnostics"]
            trial.set_user_attr("components",{
                k:float(np.mean([p["details"]["components"][k] for p in parts]))
                for k in WEIGHTS
            })
            trial.set_user_attr("runtime_sec",report["elapsed_seconds"])
            event(logfile,"trial_completed",model=model,trial=trial.number,
                  objective=score,seconds=round(time.monotonic()-t0,1),
                  components=trial.user_attrs["components"])
            return score
        except Exception as error:
            (trial_dir/"exception.txt").write_text(traceback.format_exc())
            event(logfile,"trial_failed",trial=trial.number,
                  error=str(error),elapsed_seconds=time.monotonic()-t0)
            raise

    if required and not args.only_refit:
        study.optimize(
            objective,n_trials=required,gc_after_trial=True,
            catch=(Exception,),
            show_progress_bar=False,
        )
    if not args.smoke and not args.only_refit and model in ("ctgan","tvae","tabddpm"):
        ok=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE and t.value is not None]
        if len(ok)>20:
            before=min(t.value for t in ok[:-20]); now=min(t.value for t in ok)
            improvement=(before-now)/max(abs(before),1e-12)
            extra=max(0,args.trials+20-len(study.trials))
            if improvement>=.01 and extra:
                event(logfile,"search_extended",model=model,relative_improvement=improvement,extra_trials=extra)
                study.optimize(objective,n_trials=extra,gc_after_trial=True,catch=(Exception,),show_progress_bar=False)
    complete=[
        t for t in study.trials
        if t.state==optuna.trial.TrialState.COMPLETE
        and t.value is not None
    ]
    if not complete:
        raise RuntimeError(
            f"No successful {model} HPO trials. Inspect trials/*/exception.txt"
        )
    best=study.best_trial
    if not args.smoke and model!="independent_marginals":
        shortlist=[]
        seen=set()
        for candidate in sorted(complete,key=lambda t:t.value):
            params=space_for_completed_best(candidate,model,False)
            key=json.dumps(params,sort_keys=True)
            if key not in seen:
                shortlist.append((candidate,params));seen.add(key)
            if len(shortlist)>=6:break
        confirmed=[]
        records=[]
        for candidate,params in shortlist:
            if len(confirmed)>=3:break
            scores=[float(candidate.value)]
            try:
                for check_seed in (args.seed+54321,args.seed+65432):
                    cdir=folder/"confirmation"/f"trial_{candidate.number:04d}"/f"seed_{check_seed}"
                    existing=cdir/"fidelity_metrics.json"
                    report=json.loads(existing.read_text()) if existing.exists() else isolated_score(args,params,check_seed,cdir)
                    scores.append(float(report["value"]))
                mean=float(np.mean(scores))
                confirmed.append((mean,candidate,params))
                records.append({"trial":candidate.number,"scores":scores,"mean":mean,"sd":float(np.std(scores,ddof=1)),"status":"complete"})
            except Exception as ex:
                records.append({"trial":candidate.number,"scores":scores,"status":"failed","error":str(ex)})
            atomic_json(folder/"confirmation_summary.json",records)
        if not confirmed:raise RuntimeError("No shortlisted configuration completed multi-seed confirmation")
        selected_score,best,best_params=min(confirmed,key=lambda x:x[0])
    else:
        best_params=space_for_completed_best(best,model,args.smoke)
        selected_score=float(best.value)
    ordered=sorted(complete,key=lambda t:t.number)
    recent_improvement=None
    if len(ordered)>20:
        earlier=min(t.value for t in ordered[:-20]);latest=min(t.value for t in ordered)
        recent_improvement=float((earlier-latest)/max(abs(earlier),1e-12))
    boundary_keys={"ctgan":["epochs","embedding_dim","g_width","d_width","discriminator_steps","pac"],
                   "tvae":["epochs","embedding_dim","compress_width","decompress_width"],
                   "tabddpm":["steps","width","num_timesteps"],"mixed_gmm":["n_components","max_iter"]}.get(model,[])
    boundary_hits={}
    for key in boundary_keys:
        distribution=best.distributions.get(key)
        if isinstance(distribution,optuna.distributions.CategoricalDistribution) and best_params[key]==max(distribution.choices):
            boundary_hits[key]=best_params[key]
    atomic_json(folder/"search_diagnostics.json",{
        "last_20_successful_relative_improvement":recent_improvement,
        "plateau_below_1_percent":None if recent_improvement is None else recent_improvement<.01,
        "successful_trials":len(complete),"attempted_trials":len(study.trials),
        "selected_params":best_params,"upper_search_boundary_hits":boundary_hits,"global_optimality_claim":False})
    atomic_json(folder/"best_params.json",best_params)
    atomic_json(folder/"study_summary.json",{
        "model":model,"budget":args.trials,
        "trials_attempted":len(study.trials),
        "trials_complete":len(complete),
        "trials_failed":sum(
            t.state==optuna.trial.TrialState.FAIL for t in study.trials
        ),
        "best_trial_number":best.number,
        "best_score":selected_score,
        "initial_trial_score":float(best.value),
        "best_params":best_params,
        "selection_target":"real TUNE multivariate marginal+pairwise feature fidelity",
        "outcome_excluded":schema["target"],
        "fit":"candidate TRAIN only; final TRAIN+TUNE",
        "test_untouched":True,
        "score_overlap_warning":"Do not reuse this TUNE score as an unbiased evaluation result.",
    })
    event(logfile,"hpo_finished",model=model,best_trial=best.number,
          best_score=best.value,attempts=len(study.trials))
    if args.no_refit:
        print("SEARCH_COMPLETE_NO_REFIT",model,best.value,flush=True)
        return
    full=pd.concat([train,tune],ignore_index=True)
    final.mkdir(parents=True,exist_ok=True)
    seed_final=args.seed+800_003
    seed_everything(seed_final)
    event(logfile,"final_fit_started",model=model,rows=len(full),
          params=best_params)
    start=time.monotonic()
    fitted,sample=module.fit(
        full.copy(deep=True),best_params,seed_final,final,args.smoke
    )
    module.persist(fitted,final)
    event(logfile,"final_fit_complete",model=model,
          seconds=round(time.monotonic()-start,1))
    n_output=512 if args.smoke else len(full)
    syn=sample(n_output,args.seed+900_005)

    from fidelity_objective_v2 import canonicalize
    syn=canonicalize(syn,schema)
    assert len(syn)==n_output
    assert list(syn.columns)==schema["all_columns"]
    assert "dbp" not in syn
    checks=screening_failure(syn,schema)
    if checks["invalid_schema_fraction"]>0:raise ValueError(f"Final schema failure: {checks}")
    syn.to_csv(final/"synthetic.csv",index=False)
    final_score,final_details=evaluate_fidelity(full,syn,schema,pair_rows=6000)
    atomic_json(folder/"development_fidelity.json",{"objective":final_score,"details":final_details,
                "reference":"TRAIN+TUNE"})
    manifest={
        "model":model,
        "created_utc":timestamp(),
        "dataset":"cvd_v2_nodbp",
        "source_train_rows":len(train),
        "source_tune_rows":len(tune),
        "n_development":len(full),
        "synthetic_n":len(syn),
        "columns":schema["all_columns"],
        "removed_predictor":"dbp",
        "best_trial":best.number,
        "best_tune_objective":selected_score,
        "initial_trial_score":float(best.value),
        "best_params":best_params,
        "study_trials":len(study.trials),
        "fitted_on":"TRAIN+TUNE, real TEST sealed",
        "hpo_target":"Prespecified feature marginal+pairwise fidelity; outcome excluded",
        "seed_hpo":args.seed,
        "seed_final":seed_final,
        "seed_sample":args.seed+900_005,
        "source_file_hashes":data_manifest["file_hashes"],
        "schema_sha256":fingerprint["dataset_schema_sha256"],
        "source_script_hashes":fingerprint["source_sha256s"],
        "model_methodology_warning":(
            "ganblrpp_calibrated is a modified BN research variant, "
            "not original GANBLR++"
        ) if model=="ganblrpp_calibrated" else None,
        "test_not_accessed":True,
        "generation_checks":checks,
            "synthetic_sha256":digest(final/"synthetic.csv"),
        
        "is_smoke":args.smoke,
    }
    atomic_json(finmeta,manifest)
    event(logfile,"completed",model=model,saved_csv=str(
        (final/"synthetic.csv").resolve()
    ),best_objective=float(best.value))
    print("MODEL_COMPLETED",model,"best",best.value,
          "size",len(syn),"folder",folder,flush=True)
    del fitted,sample
    gc.collect()


def space_for_completed_best(trial:optuna.trial.FrozenTrial,
                             model:str,smoke:bool)->dict:
    """Reconstitute fixed non-suggested params for top trial refitting."""
    if smoke:
        # Fixed smoke settings also need to be reconstituted.
        class Dummy:
            def suggest_categorical(self,name,values):return values[0]
            def suggest_float(self,name,a,b,log=False):return a
        return space(Dummy(),model,True)
    out=dict(trial.params)
    if model=="independent_marginals":
        out["control"]="independent_empirical"
    return out


def build_cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=RESEARCH_MODELS)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--output",type=Path)
    p.add_argument("--trials",type=int,default=24)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--samples",type=int,default=7000)
    p.add_argument("--pair-rows",type=int,default=6000)
    p.add_argument("--sample-repeats",type=int,default=2)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--no-refit",action="store_true")
    p.add_argument("--only-refit",action="store_true")
    p.add_argument("--refit-from",type=Path,default=None,
                   help="Independent final fit from a completed HPO run.")
    args=p.parse_args()
    if args.output is None:
        args.output=DEST/args.model
    if args.smoke:
        args.output=args.output/"SMOKE_ONLY"
        args.trials=1
        args.samples=256
        args.pair_rows=200
        args.sample_repeats=2
    if args.model in CPU_MODELS:
        args.device="cpu"
    if args.trials<1 or args.samples<100 or args.sample_repeats<1:
        p.error("Invalid trial/sample/replication budget")
    return args


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--worker":
        score_worker(json.loads(Path(sys.argv[2]).read_text()))
    else:
        args=build_cli()
        run(args)
