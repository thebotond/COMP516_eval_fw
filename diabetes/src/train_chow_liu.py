#!/usr/bin/env python3
"""Chow-Liu Tree Bayesian-network statistical synthesizer.

A tree is fitted using empirical mutual information after fitting
quantile bins on real training observations ONLY. Bin-conditional tables
have Dirichlet smoothing. Mixed-type numerical values are reconstructed
from fitted within-bin empirical quantile interpolations.
Tree edges are statistical—not causal.

    python src/train_chow_liu.py --preview --trials 4
"""
from __future__ import annotations
import json
from pathlib import Path
from generator_common import cli,optimise_and_refit
from statistical_models import ChowLiuTabular


def suggest(trial,smoke:bool)->dict:
    if smoke:
        bins=[3];smoothing=[.5];roots=["target"]
    elif args.preview:
        bins=[4,6];smoothing=[.1,1.0];roots=["target"]
    else:
        bins=[3,5,8,10];smoothing=[.01,.1,1.0,5.0]
        roots=["target","max_information"]
    return {
        "n_bins":trial.suggest_categorical("n_bins",bins),
        "alpha":trial.suggest_categorical("alpha",smoothing),
        "root_strategy":trial.suggest_categorical("root_strategy",roots),
    }


def fit(train,params,seed,outdir,smoke):
    schema=json.loads((args.data_dir/"schema.json").read_text())
    model=ChowLiuTabular(
        schema=schema,
        n_bins=int(params["n_bins"]),
        alpha=float(params["alpha"]),
        root_strategy=params["root_strategy"],
    ).fit(train)
    (outdir/"dependency_tree.json").write_text(json.dumps(
        model.structure(),indent=2
    )+"\n")
    return model,lambda n,s:model.sample(n_rows=n,seed=s)


def persist(model,outdir:Path):
    import joblib
    joblib.dump(model,outdir/"statistical_model.joblib",compress=3)
    (outdir/"dependency_tree.json").write_text(
        json.dumps(model.structure(),indent=2)+"\n"
    )


if __name__=="__main__":
    args=cli("chow_liu")
    optimise_and_refit(
        model_name="chow_liu",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
