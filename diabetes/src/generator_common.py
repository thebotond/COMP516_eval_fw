#!/usr/bin/env python3
"""Shared, leakage-safe training and Optuna HPO utilities for CVD generators.

IMPORTANT:
- train.csv: candidate model fitting only;
- tune.csv: model selection only;
- test.csv: NEVER opened by this file or any training runner.
- Final fit uses train+tune only after selection, before a single audit on test.
- All training and sampling is full-joint (including target), unless otherwise
  documented by the generator (TabDDPM uses label-conditional sampling).

This module scores synthetic-trained logistic regression on an INDEPENDENT
REAL TUNING SPLIT using Brier score; it does not use final test information.
The evaluation framework's ultimate diagnostics must be computed on the
separately sealed test split, not on these tuning predictions.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed/diabetes_v1"
RESULTS_DIR = ROOT / "results/generators/diabetes_v1"
SEED_DEFAULT = 42

def cli(model: str) -> argparse.Namespace:
    p=argparse.ArgumentParser(description=f"{model.upper()} generator training with Optuna HPO")
    p.add_argument("--data-dir",type=Path,default=DATA_DIR)
    p.add_argument("--out-dir",type=Path,default=RESULTS_DIR / model)
    p.add_argument("--seed",type=int,default=SEED_DEFAULT)
    p.add_argument("--trials",type=int,default=8,
                   help="Optuna trials. Defaults are preliminary; expand for paper.")
    p.add_argument("--tune-train-rows",type=int,default=20_000,
                   help="Stratified training subset per HPO trial; 0 means all.")
    p.add_argument("--eval-samples",type=int,default=6_000,
                   help="Synthetic rows per HPO trial (smaller than final development size).")
    p.add_argument("--smoke",action="store_true",
                   help="Tiny CPU/GPU integration check only.")
    p.add_argument("--preview",action="store_true",
                   help="Preliminary reduced-budget training on all development rows at final refit; NOT publication-quality.")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--no-refit",action="store_true",
                   help="Tune only; do not fit final model or generate final samples.")
    p.add_argument("--overwrite",action="store_true",
                   help="Allow writing to an existing output directory.")
    p.add_argument("--resume",action="store_true",
                   help="Resume the Optuna SQLite study; final refit is not repeated by default.")
    p.add_argument("--refit-from",type=Path,default=None,
                   help="Refit the best hyperparameters from an existing completed "
                        "research run, with this run's independent seed. "
                        "No Optuna trials are repeated; no real TEST data are accessed.")
    args=p.parse_args()
    if args.trials<1 and not (args.trials==0 and args.resume):
        p.error("--trials must be >= 1 (or 0 only with --resume to finish a tuned study)")
    if args.smoke and args.preview:
        p.error("Use either --smoke or --preview, not both")
    if args.preview:
        args.tune_train_rows=5000
        args.eval_samples=1500
    if args.smoke:
        args.trials=1
        args.tune_train_rows=700
        args.eval_samples=256
        args.out_dir=args.out_dir / "SMOKE_ONLY"
    return args

def emit_event(kind: str, **fields) -> None:
    """Append durable JSONL progress records for Jupyter/CLI monitoring.

    The run lives in a separate Python process, so Jupyter can poll without
    blocking or interfering with the fitted model.
    """
    target=os.environ.get("EVAL_FW_PROGRESS_FILE")
    if not target:
        return
    record={
        "kind":kind,
        "timestamp":datetime.now(timezone.utc).isoformat(),
        "monotonic_sec":round(time.monotonic(),3),
        **fields,
    }
    with open(target,"a",encoding="utf-8") as stream:
        stream.write(json.dumps(record,default=str)+"\n")
        stream.flush()


def setup(args, model_name: str) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done=args.out_dir/"final_manifest.json"
    if done.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"Model already finalized: {done}. Use --overwrite or new directory.")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.out_dir/"training.log",mode="a"),
        ],
        force=True,
    )
    logging.info("MODEL %s; configuration: %s",model_name,vars(args))
    os.environ["EVAL_FW_PROGRESS_FILE"]=str((args.out_dir/"progress.jsonl").resolve())
    seed_all(args.seed)

def seed_all(seed: int) -> None:
    os.environ["PYTHONHASHSEED"]=str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # May be non-deterministic on GPU due to third-party libraries:
    # record software versions and seeds instead of claiming exact bitwise reproducibility.

def select_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return name

def read_development(args):
    schema_path=args.data_dir/"schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"{schema_path} missing. Run python src/prepare_cvd.py")
    schema=json.loads(schema_path.read_text())
    if schema["version"] not in (1,2):
        raise ValueError("Unknown schema version.")
    paths=[args.data_dir/"train.csv", args.data_dir/"tune.csv"]
    train,tune=[pd.read_csv(path, dtype={k:"string" for k in schema["categorical_columns"]})
                for path in paths]
    if list(train.columns)!=schema["all_columns"] or list(tune.columns)!=schema["all_columns"]:
        raise ValueError("Columns do not match the frozen training schema.")
    for col in schema["categorical_columns"]:
        train[col]=train[col].astype(str)
        tune[col]=tune[col].astype(str)
    if not set(train[schema["target"]].unique()) == {0,1}:
        raise ValueError("Training labels not binary.")
    logging.info("Development shapes: train=%s, tune=%s; TEST never opened.",
                 train.shape,tune.shape)
    return train,tune,schema

def stratified_sample(df: pd.DataFrame, n: int, target: str, seed: int):
    if n<=0 or n>=len(df): return df.copy().reset_index(drop=True)
    from sklearn.model_selection import train_test_split
    subset,_=train_test_split(df,train_size=n,stratify=df[target],random_state=seed)
    return subset.reset_index(drop=True)

def normalize_generated(syn: pd.DataFrame | np.ndarray, schema: dict) -> pd.DataFrame:
    cols=schema["all_columns"]
    if not isinstance(syn,pd.DataFrame):
        syn=pd.DataFrame(syn,columns=cols)
    if set(syn.columns)!=set(cols):
        raise ValueError(f"Generated columns mismatch: {syn.columns.tolist()}")
    syn=syn.loc[:,cols].copy()
    for col in schema["numerical_columns"]:
        syn[col]=pd.to_numeric(syn[col],errors="coerce")
    for col in schema["categorical_columns"]:
        # Convert floats like 1.0 to canonical '1' without changing out-of-range codes.
        x=pd.to_numeric(syn[col],errors="coerce")
        syn[col]=x.map(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else str(v))
    syn[schema["target"]]=pd.to_numeric(syn[schema["target"]],errors="coerce")
    return syn.reset_index(drop=True)

def invalid_rate(syn: pd.DataFrame, schema: dict) -> float:
    invalid=np.zeros(len(syn),dtype=bool)
    for c,values in schema["category_levels"].items():
        invalid |= ~syn[c].isin(values).to_numpy()
    for c in schema["numerical_columns"]:
        invalid |= ~np.isfinite(syn[c].to_numpy(dtype=float))
    invalid |= ~syn[schema["target"]].isin([0,1]).to_numpy()
    # Deliberately do not clip plausibility violations or silently repair samples.
    return float(invalid.mean()) if len(invalid) else 1.

def operational_screening_rate(syn: pd.DataFrame, schema: dict) -> float:
    """Share satisfying documented initial source-screening rules.

    Not a clinical normality test, not evidence of privacy or overall fidelity.
    No samples are clipped, deleted or otherwise repaired.
    """
    rules=schema["screening_bounds"]
    accepted=np.ones(len(syn),dtype=bool)
    if not len(syn):
        return 0.
    for name,bounds in rules.items():
        if name=="bmi_derived":
            continue
        if name not in syn.columns:
            raise ValueError(f"Screening column absent: {name}")
        x=pd.to_numeric(syn[name],errors="coerce")
        accepted &= x.between(*bounds).to_numpy()
    if "bmi_derived" in rules:
        h=pd.to_numeric(syn["height_cm"],errors="coerce")
        w=pd.to_numeric(syn["weight_kg"],errors="coerce")
        bmi=w/(h/100)**2
        accepted &= bmi.between(*rules["bmi_derived"]).to_numpy()
    if schema.get("screening_extra_rule")=="sbp > dbp":
        accepted &= (
            pd.to_numeric(syn["sbp"],errors="coerce")>
            pd.to_numeric(syn["dbp"],errors="coerce")
        ).to_numpy()
    return float(accepted.mean())


def utility_brier(syn: pd.DataFrame, tune: pd.DataFrame, schema: dict,
                  train_prevalence: float) -> tuple[float, dict]:
    """Train one fixed and reproducible logistic predictor on generated data.

    For this specific preliminary experiment, use logistic-regression TSTR
    Brier score as the COMMON model-selection criterion across generators.
    The audit test set and downstream evaluation framework are strictly separate.
    """
    target=schema["target"]
    y=pd.to_numeric(syn[target],errors="coerce")
    good=y.isin([0,1]).to_numpy()
    for c in schema["numerical_columns"]:
        good &= np.isfinite(syn[c].to_numpy(dtype=float))
    for c, levels in schema["category_levels"].items():
        good &= syn[c].isin(levels).to_numpy()
    invalid_fraction=1-float(good.mean())
    valid=syn.loc[good].copy()
    if len(valid)<100 or valid[target].nunique()<2:
        return 10.0,{"invalid_fraction":invalid_fraction,"error":"Insufficient valid or diverse samples"}

    cat=schema["categorical_columns"]
    num=schema["numerical_columns"]
    ct=ColumnTransformer([
        ("num",Pipeline([
            ("impute",SimpleImputer(strategy="median")),
            ("scale",StandardScaler()),
        ]),num),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),cat),
    ])
    model=Pipeline([
        ("columns",ct),
        ("clf",LogisticRegression(C=1.0,max_iter=500,solver="lbfgs")),
    ])
    model.fit(valid[cat+num],valid[target].astype(int))
    predictions=model.predict_proba(tune[cat+num])[:,1]
    score=float(brier_score_loss(tune[target].astype(int),predictions))
    synth_prevalence=float(valid[target].mean())
    # Minor penalty for categorical/outcome invalidity; the main objective is
    # Brier deterioration. Prevalence is reported but not directly penalized.
    objective=score+0.50*invalid_fraction
    return objective,{
        "tstr_brier_tune":score,
        "invalid_fraction":invalid_fraction,
        "synthetic_target_prevalence":synth_prevalence,
        "real_train_target_prevalence":train_prevalence,
        "valid_sample_count":int(len(valid)),
    }

def optimise_and_refit(
    *, model_name: str,
    args: argparse.Namespace,
    suggest: Callable,
    fit: Callable,
    persist: Callable,
):
    """Run Optuna, select best parameters, refit once on all development rows.

    fit(data_frame, params, seed, out_dir, smoke) -> (model, synthetic_sample_fn)
    synthetic_sample_fn(n, seed) -> DataFrame with columns schema['all_columns'].
    persist(model, target_directory) -> save model and encoder/checkpoints.
    """
    setup(args,model_name)
    train,tune,schema=read_development(args)
    trial_data=stratified_sample(train,args.tune_train_rows,schema["target"],args.seed)
    if args.smoke: tune=stratified_sample(tune,400,schema["target"],args.seed+9)
    data_hashes=json.loads((args.data_dir/"manifest.json").read_text())["file_hashes"]
    if args.refit_from is not None:
        # Replicate selected architecture with a genuinely independent final
        # fitted seed, WITHOUT reusing data or scores from the real TEST set.
        # This is repeat-fitting, not additional hyperparameter searching.
        source=args.refit_from.expanduser().resolve()
        source_manifest=source/"final_manifest.json"
        source_params=source/"best_params.json"
        if not source_manifest.is_file() or not source_params.is_file():
            raise FileNotFoundError(
                f"--refit-from must point to a COMPLETED tuning run: {source}"
            )
        selected=json.loads(source_manifest.read_text())
        if selected.get("model")!=model_name:
            raise ValueError("Selected run model does not match refit model.")
        if selected.get("is_preview") or selected.get("is_smoke_test"):
            raise ValueError("Refusing paper refit from preview/smoke parameters.")
        if selected.get("source_file_hashes")!=data_hashes:
            raise ValueError("Source data hash mismatch; unsafe refit.")
        params=json.loads(source_params.read_text())
        (args.out_dir/"best_params.json").write_text(
            json.dumps(params,indent=2)+"\n"
        )
        (args.out_dir/"run_context.json").write_text(
            json.dumps({
                "model":model_name,"mode":"replicated_final_fit",
                "selected_from":str(source),"seed":args.seed,
                "data_hashes":data_hashes,"parameters":params,
                "real_test_not_accessed":True,
            },indent=2)+"\n"
        )
        (args.out_dir/"progress.jsonl").write_text("")
        emit_event("started",model=model_name,trials=0,
                   refit_from=str(source),seed=args.seed)
        full=pd.concat([train,tune],ignore_index=True)
        final_dir=args.out_dir/"final"
        final_dir.mkdir(parents=True,exist_ok=True)
        emit_event("final_fit_started",rows=len(full),params=params)
        seed_final=args.seed+800_001
        seed_all(seed_final)
        model,sample=fit(
            full.copy(deep=True),params,seed_final,final_dir,False
        )
        persist(model,final_dir)
        emit_event("final_fit_finished",rows=len(full))
        generated=normalize_generated(
            sample(len(full),args.seed+900_001),schema
        )
        generated.to_csv(final_dir/"synthetic.csv",index=False)
        emit_event("final_sample_saved",rows=len(generated))
        compliance=operational_screening_rate(generated,schema)
        report={
            "model":model_name,
            "created_utc":datetime.now(timezone.utc).isoformat(),
            "is_smoke_test":False,"is_preview":False,
            "refit_replication":True,
            "source_tuning_run":str(source),
            "source_tuning_best_objective":selected.get("best_tune_objective"),
            "source_tuning_best_trial":selected.get("trial_best"),
            "best_params":params,
            "best_tune_objective":selected.get("best_tune_objective"),
            "synthetic_n":int(len(generated)),
            "n_development":int(len(full)),
            "fitted_on":"TRAIN+TUNE; TEST sealed",
            "test_not_accessed":True,
            "seed_final":seed_final,
            "seed_synth":args.seed+900_001,
            "source_file_hashes":data_hashes,
            "generated_invalid_fraction":invalid_rate(generated,schema),
            "operational_screening_compliance_share":compliance,
            "operational_screening_note":
                "Illustrative source screening constraints, not clinical validation.",
            "generated_target_prevalence":
                float(generated[schema["target"]].mean()),
            "development_target_prevalence":
                float(full[schema["target"]].mean()),
            "source_code":"src/train_"+model_name+".py",
            "env":{
                "python":os.sys.version.split()[0],
                "numpy":np.__version__,"torch":torch.__version__,
                "optuna":optuna.__version__,"pandas":pd.__version__,
            },
        }
        (args.out_dir/"final_manifest.json").write_text(
            json.dumps(report,indent=2,default=str)+"\n"
        )
        if compliance<.90:
            (final_dir/"QUALITY_WARNING.txt").write_text(
                f"Only {compliance*100:.1f}% satisfy the predefined screening rules. "
                "No generated records were modified.\n"
            )
            logging.warning("Low screening compliance for replicate: %.2f%%",
                            100*compliance)
        emit_event("completed",path=str(final_dir.resolve()),
                   refit_replication=True)
        logging.info("REPLICATE COMPLETE model=%s seed=%d source=%s",
                     model_name,seed_final,source)
        return

    study_path=(args.out_dir/"optuna.db").resolve()
    context_path=args.out_dir/"run_context.json"
    context={
        "model":model_name, "data_hashes":data_hashes, "preview":bool(args.preview),
        "seed":args.seed, "trial_train_rows":int(len(trial_data)),
        "n_synthetic_per_trial":args.eval_samples, "is_smoke":bool(args.smoke),
        "tuning_objective":"TSTR Brier + 0.5 * invalid fraction",
    }
    existing_context=json.loads(context_path.read_text()) if context_path.exists() else None
    if args.overwrite:
        # Preserve old experiments before replacing them: never silently
        # mix Optuna trials from incompatible datasets or search settings.
        previous=[args.out_dir/name for name in (
            "optuna.db","optuna.db-shm","optuna.db-wal","run_context.json",
            "best_params.json","hpo_trials.json","final_manifest.json",
            "trials","final",
        ) if (args.out_dir/name).exists()]
        if previous:
            archive=args.out_dir/("previous_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
            archive.mkdir(parents=True)
            for path in previous:
                shutil.move(str(path),str(archive/path.name))
            logging.info("Previous run archived at %s",archive)
    elif study_path.exists():
        if not args.resume:
            raise FileExistsError(f"Study database already exists at {study_path}; use --resume or --overwrite.")
        if existing_context != context:
            raise ValueError("Resume blocked: data hashes or HPO settings differ from saved run_context.json.")
    elif args.resume:
        raise FileNotFoundError(f"No Optuna study to resume at {study_path}")
    (args.out_dir/"progress.jsonl").write_text("") if not args.resume else None
    context_path.write_text(json.dumps(context,indent=2)+"\n")
    emit_event("started",model=model_name,trials=args.trials,preview=args.preview,smoke=args.smoke)
    study=optuna.create_study(
        direction="minimize",
        study_name=f"{model_name}_cvd_v1",
        storage=f"sqlite:///{study_path}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed,n_startup_trials=min(5,args.trials)),
    )

    def objective(trial):
        trial_dir=args.out_dir/"trials"/f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True,exist_ok=True)
        params=suggest(trial,args.smoke)
        seed=args.seed+trial.number*107
        start=time.perf_counter()
        obj=None
        try:
            emit_event("trial_started",trial=trial.number,total_trials=args.trials,params=params)
            seed_all(seed)
            model,sample=fit(trial_data.copy(deep=True),params,seed,trial_dir,args.smoke)
            syn=normalize_generated(sample(args.eval_samples,seed+1),schema)
            val,details=utility_brier(syn,tune,schema,float(trial_data[schema["target"]].mean()))
            details["elapsed_sec"]=round(time.perf_counter()-start,2)
            (trial_dir/"metrics.json").write_text(json.dumps({
                "parameters":params,"objective":val,**details},indent=2)+"\n")
            trial.set_user_attr("metrics",details)
            emit_event("trial_finished",trial=trial.number,score=float(val),
                       tstr_brier=details.get("tstr_brier_tune"),
                       elapsed_sec=details["elapsed_sec"])
            logging.info("trial %d %s Brier %.5f score %.5f (%.1fs)",
                         trial.number,params,details.get("tstr_brier_tune",float("nan")),
                         val,details["elapsed_sec"])
            return val
        except Exception:
            (trial_dir/"error.txt").write_text(traceback.format_exc())
            logging.exception("Trial %d failed",trial.number)
            emit_event("trial_failed",trial=trial.number,elapsed_sec=time.perf_counter()-start)
            raise
        finally:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    emit_event("hpo_started",trials=args.trials)
    study.optimize(objective,n_trials=args.trials,gc_after_trial=True,catch=(Exception,))
    emit_event("hpo_finished",trials_total=len(study.trials))
    if not any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("All trials failed. Read trials/*/error.txt before retrying.")
    best=study.best_trial
    best_params=best.params
    (args.out_dir/"best_params.json").write_text(json.dumps(best_params,indent=2)+"\n")
    (args.out_dir/"hpo_trials.json").write_text(
        json.dumps([{
            "trial":t.number,"value":t.value,"state":str(t.state),
            "params":t.params,"metrics":t.user_attrs.get("metrics",{})
        } for t in study.trials],indent=2,default=str)+"\n")
    logging.info("BEST trial %d; objective %.5f; params %s",
                 best.number,best.value,best_params)

    if args.no_refit:
        emit_event("search_only_complete",best_score=float(best.value))
        return
    full=pd.concat([train,tune],ignore_index=True)
    if args.smoke:
        full=stratified_sample(full,850,schema["target"],args.seed+1)
    final_dir=args.out_dir/"final"
    final_dir.mkdir(parents=True,exist_ok=True)
    emit_event("final_fit_started",rows=len(full),params=best_params)
    seed_all(args.seed+800_001)
    model,sample=fit(full.copy(deep=True),best_params,args.seed+800_001,
                     final_dir,args.smoke)
    persist(model,final_dir)
    emit_event("final_fit_finished",rows=len(full))
    # Sample exactly one development-sized synthetic file. Never use real test
    # observations to determine sample size or fit anything.
    n_out=512 if args.smoke else len(full)
    synthetic=normalize_generated(sample(n_out,args.seed+900_001),schema)
    synthetic.to_csv(final_dir/"synthetic.csv",index=False)
    emit_event("final_sample_saved",rows=len(synthetic),
               path=str((final_dir/"synthetic.csv").resolve()))
    final_stats={
        "model":model_name,"created_utc":datetime.now(timezone.utc).isoformat(),
        "is_smoke_test":bool(args.smoke),"is_preview":bool(args.preview),
        "synthetic_n":len(synthetic),
        "fitted_on":"train+tune (or smoke subset) ONLY; real test held out",
        "n_development":len(full),"n_train_hpo":len(trial_data),
        "test_not_accessed":True,"trial_best":best.number,
        "hpo_objective":"Real-tuning Brier (synthetic-trained logistic) + 0.5*invalid fraction",
        "best_params":best_params,"best_tune_objective":best.value,
        "generated_invalid_fraction":invalid_rate(synthetic,schema),
        "operational_screening_compliance_share":operational_screening_rate(synthetic,schema),
        "operational_screening_note":"Initial CVD screening thresholds are not clinical normal ranges.",
        "generated_target_prevalence":float(synthetic[schema["target"]].mean()),
        "development_target_prevalence":float(full[schema["target"]].mean()),
        "source_file_hashes":data_hashes,
        "seed_hpo":args.seed,"seed_final":args.seed+800_001,
        "source_code":"src/train_"+model_name+".py",
        "env":{
            "python":os.sys.version.split()[0],
            "numpy":np.__version__,"torch":torch.__version__,
            "optuna":optuna.__version__,"pandas":pd.__version__,
        }
    }
    (args.out_dir/"final_manifest.json").write_text(
        json.dumps(final_stats,indent=2,default=str)+"\n")
    if final_stats["operational_screening_compliance_share"] < 0.90:
        warning=(f"{model_name} produces only "
                 f"{100*final_stats['operational_screening_compliance_share']:.1f}% of samples "
                 "meeting the source screening rules. Inspect its numerical distribution, "
                 "support, and training stability before using it for research. "
                 "Samples have not been automatically repaired.\n")
        (final_dir/"QUALITY_WARNING.txt").write_text(warning)
        logging.warning(warning.strip())
    logging.info("FINAL saved: %s",final_dir)
    emit_event("completed",path=str(final_dir.resolve()),
               best_score=float(best.value))
