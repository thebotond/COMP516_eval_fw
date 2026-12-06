#!/usr/bin/env python3
"""Empirical whole-row bootstrap — deliberately privacy-unsafe audit control.

WARNING: Samples are exact copies of individual real TRAIN/DEVELOPMENT rows.
They are NOT privacy-preserving and should NEVER be distributed as synthetic
microdata. This control is included to reveal why high resemblance to real
data does not certify privacy.

The statistical control has no hyperparameters; one Optuna trial is recorded
solely for consistent benchmark directory structure.

To train this intentionally memorising control you must supply:
    --acknowledge-row-replay-risk

Example:
    python src/train_row_bootstrap.py --acknowledge-row-replay-risk
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from generator_common import cli,optimise_and_refit
from statistical_models import EmpiricalRowBootstrap


def suggest(trial,smoke:bool)->dict:
    return {"control":trial.suggest_categorical("control",["whole_row_bootstrap"])}


def fit(train,params,seed,outdir,smoke):
    model=EmpiricalRowBootstrap(train.columns.tolist()).fit(train)
    return model,lambda n,s:model.sample(n_rows=n,seed=s)


def persist(model,outdir:Path):
    import joblib
    joblib.dump(model,outdir/"statistical_model.joblib",compress=3)
    (outdir/"PRIVACY_UNSAFE_DO_NOT_RELEASE.txt").write_text(
        "CRITICAL: This control stores actual development records and emits "
        "exact copies. Do not release its model or generated records. It is "
        "only for local, authorised, privacy-risk measurement.\n"
    )


if __name__=="__main__":
    if "--acknowledge-row-replay-risk" not in sys.argv:
        raise SystemExit(
            "Row bootstrap reproduces exact training records. "
            "If you explicitly need this control for local evaluation, "
            "add --acknowledge-row-replay-risk."
        )
    sys.argv.remove("--acknowledge-row-replay-risk")
    args=cli("row_bootstrap")
    args.trials=1
    optimise_and_refit(
        model_name="row_bootstrap",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
