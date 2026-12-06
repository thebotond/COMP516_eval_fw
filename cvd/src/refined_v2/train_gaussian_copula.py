#!/usr/bin/env python3
"""Gaussian Copula statistical baseline (SDV 2.2.0) with Optuna tuning.

Examples:
    python src/train_gaussian_copula.py --smoke
    python src/train_gaussian_copula.py --preview --trials 3
    python src/train_gaussian_copula.py --trials 20

No GPU required. Source code does not touch data/processed/cvd_v1/test.csv.
"""
from __future__ import annotations
import json
from pathlib import Path
from generator_common import cli, optimise_and_refit, seed_all


def suggest(trial,smoke:bool)->dict:
    if smoke:
        distributions=["norm"]
    elif args.preview:
        distributions=["norm","truncnorm"]
    else:
        # All positive CVD numerical variables; gamma/beta may approximate
        # positive/skewed/range-limited features, but are not assumed optimal.
        distributions=["norm","truncnorm","beta","gamma"]
    # Tune the marginal family INDEPENDENTLY for each numerical feature.
    # A single shared family across age, height, BP, etc. would be too
    # restrictive for a fair statistical comparison.
    schema=json.loads((args.data_dir/"schema.json").read_text())
    return {
        "marginal_"+name:trial.suggest_categorical(
            "marginal_"+name,distributions
        )
        for name in schema["numerical_columns"]
    }


def fit(train,params,seed,outdir,smoke):
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer

    seed_all(seed)
    schema=json.loads((args.data_dir/"schema.json").read_text())
    metadata=Metadata.detect_from_dataframes(data={"cvd":train})
    for column in schema["categorical_columns"]+[schema["target"]]:
        metadata.update_column(
            column_name=column,table_name="cvd",sdtype="categorical"
        )
    for col in schema["numerical_columns"]:
        metadata.update_column(column_name=col,table_name="cvd",sdtype="numerical")
    metadata.validate()
    metadata.save_to_json(filepath=str(outdir/"metadata.json"),mode="overwrite")

    per_column={
        name:params["marginal_"+name]
        for name in schema["numerical_columns"]
    }
    (outdir/"numeric_marginal_families.json").write_text(
        json.dumps(per_column,indent=2)+"\n"
    )
    model=GaussianCopulaSynthesizer(
        metadata=metadata,
        numerical_distributions=per_column,
        default_distribution="norm",
        enforce_min_max_values=bool(params.get("enforce_bounds",False)),
        enforce_rounding=False,
    )
    model.fit({"cvd":train})

    def sample(n:int,sample_seed:int):
        seed_all(sample_seed)
        model.reset_sampling()
        model._set_random_state(int(sample_seed))
        result=model.sample(num_rows=n)
        if isinstance(result,dict):
            return result["cvd"]
        return result

    return model,sample


def persist(model,outdir:Path):
    model.save(filepath=str(outdir/"gaussian_copula_sdv.pkl"))
    (outdir/"model_note.txt").write_text(
        "Statistical Gaussian copula with fitted numerical marginals. "
        "Each numerical column has an independently selected parametric family. "
        "Bounds handling is recorded in the selected hyperparameters. "
        "No claims of higher-order fidelity, causal dependence or privacy.\\n"
    )


if __name__=="__main__":
    args=cli("gaussian_copula")
    optimise_and_refit(
        model_name="gaussian_copula",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
