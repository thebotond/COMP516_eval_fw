#!/usr/bin/env python3
"""Independent empirical-marginal resampling — deliberately weak control.

The distribution factorises as product_j P_empirical(X_j). Pairwise and
higher-order dependencies are destroyed while each univariate distribution
is reproduced in expectation. Do not present it as a sophisticated method.

There are NO substantive hyperparameters. The standard experiment runner
executes one Optuna trial for a consistent output structure; that trial is
not meaningful hyperparameter optimisation.
"""
from __future__ import annotations
import logging
from pathlib import Path

from generator_common import cli,optimise_and_refit
from statistical_models import IndependentMarginals


def suggest(trial,smoke:bool)->dict:
    return {"control":trial.suggest_categorical("control",["independent_empirical"])}


def fit(train,params,seed,outdir,smoke):
    model=IndependentMarginals(train.columns.tolist()).fit(train)
    return model,lambda n,s:model.sample(n_rows=n,seed=s)


def persist(model,outdir:Path):
    import joblib
    joblib.dump(model,outdir/"statistical_model.joblib",compress=3)
    (outdir/"CONTROL_WARNING.txt").write_text(
        "This model intentionally destroys cross-column dependence. "
        "It is a negative control, not a proposed realistic synthesizer.\n"
    )


if __name__=="__main__":
    args=cli("independent_marginals")
    if args.trials != 1:
        logging.warning("Independent marginal model has no tunable parameters; using one trial.")
        args.trials=1
    optimise_and_refit(
        model_name="independent_marginals",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
