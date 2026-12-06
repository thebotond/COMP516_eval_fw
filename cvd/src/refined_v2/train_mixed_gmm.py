#!/usr/bin/env python3
"""Joint mixed Gaussian–categorical finite-mixture synthesizer with Optuna HPO.

A latent component determines both a multivariate Gaussian numerical vector
and categorical multinomial probabilities. The joint parameters are fitted
with EM on both numerical and categorical features; unlike a GMM fitted
solely to numerical variables, all fields contribute to posterior component
assignments. Model assumptions and convergence are exported.

    python src/train_mixed_gmm.py --preview --trials 4
"""
from __future__ import annotations
import json
import logging
from pathlib import Path

import pandas as pd
from generator_common import cli, optimise_and_refit, emit_event
from statistical_models import MixedGaussianCategoricalMixture


def suggest(trial,smoke:bool)->dict:
    if smoke:
        return {
            "n_components":trial.suggest_categorical("n_components",[2]),
            "covariance_type":trial.suggest_categorical("covariance_type",["diag"]),
            "reg_covar":trial.suggest_categorical("reg_covar",[1e-3]),
            "alpha":trial.suggest_categorical("alpha",[.5]),
            "max_iter":trial.suggest_categorical("max_iter",[12]),
        }
    if args.preview:
        choices={
            "n_components":[2,4,8],
            "covariance_type":["diag","full"],
            "reg_covar":[1e-4,1e-3],
            "alpha":[.1,1.],
            "max_iter":[50],
        }
    else:
        choices={
            "n_components":[2,4,8,12],
            "covariance_type":["diag","full"],
            "reg_covar":[1e-5,1e-4,1e-3],
            "alpha":[.05,.5,2.],
            "max_iter":[100,180],
        }
    return {key:trial.suggest_categorical(key,value)
            for key,value in choices.items()}


def fit(train,params,seed,outdir,smoke):
    schema=json.loads((args.data_dir/"schema.json").read_text())
    model=MixedGaussianCategoricalMixture(
        schema=schema,n_components=int(params["n_components"]),
        covariance_type=params["covariance_type"],
        reg_covar=float(params["reg_covar"]),
        alpha=float(params["alpha"]),
        max_iter=int(params["max_iter"]),
        tol=1e-4,seed=seed,numeric_transform=params.get("numeric_transform","standard"),
    ).fit(
        train,
        progress_callback=lambda step,total,ll,elapsed,eta: emit_event(
            "model_step",step=step,total_steps=total,
            log_likelihood=ll,elapsed_sec=elapsed,
            estimated_remaining_sec=eta,
        ),
    )
    if model.loglike_history_:
        pd.DataFrame({
            "em_iteration":range(1,len(model.loglike_history_)+1),
            "log_likelihood":model.loglike_history_,
        }).to_csv(outdir/"em_training_curve.csv",index=False)
    if not model.converged_:
        logging.warning("Mixture EM not converged at budget %d; interpret carefully.",
                        params["max_iter"])
        (outdir/"CONVERGENCE_WARNING.txt").write_text(
            "Maximum EM iteration budget reached; the last parameters "
            "may still provide a useful preliminary sample, but a paper "
            "requires convergence diagnostics and repeated initialisations.\n"
        )
    return model,lambda n,s:model.sample(n_rows=n,seed=s)


def persist(model,outdir:Path):
    import joblib
    joblib.dump(model,outdir/"statistical_model.joblib",compress=3)
    (outdir/"mixture_diagnostics.json").write_text(
        json.dumps(model.training_diagnostics(),indent=2)+"\n"
    )


if __name__=="__main__":
    args=cli("mixed_gmm")
    optimise_and_refit(
        model_name="mixed_gmm",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
