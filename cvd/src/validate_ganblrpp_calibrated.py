#!/usr/bin/env python3
"""Assess original GANBLR++ versus empirically calibrated GANBLR++-derived variant.

Reads TRAIN+TUNE only; independent TEST remains sealed.
This is an implementation readiness audit, not a clinical/privacy certificate.
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd
import numpy as np
from marginal_pairwise_comparison import (
    load_reference,infer_columns,marginals,pairwise
)
from audit_synthetic_cvd import screening

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"results/generators/cvd_v1/publication_campaigns/cvd_v1_research_20261123/training/ganblrpp"
NEW=ROOT/"results/generators/cvd_v1/ganblrpp_calibrated/research_20261123"
OUTPUT=ROOT/"results/comparisons/marginals_pairwise_cvd_v1"
OUTPUT.mkdir(parents=True,exist_ok=True)

reference=load_reference()
numerics,categories=infer_columns(reference)
columns=[*numerics,*categories]
rows=[]
for name,root in (
    ("ganblrpp_official_0_1_3",OLD),
    ("ganblrpp_cpt_calibrated_variant",NEW),
):
    for run in ("tuning","replicate_02","replicate_03"):
        folder=root/run if name=="ganblrpp_official_0_1_3" else (
            root if run=="tuning" else root.parent/(root.name+"_"+run)
        )
        file=folder/"final"/"synthetic.csv"
        if not file.is_file():
            continue
        synthetic=pd.read_csv(file)
        marg=marginals(reference[columns],synthetic[columns],numerics,categories)
        pairs,_,_=pairwise(reference[columns],synthetic[columns],numerics,categories)
        rule=screening(synthetic)
        record={
            "generator":name,"run":run,
            "records":len(synthetic),
            "numerical_W1_over_IQR":float(marg["wasserstein_over_IQR"].mean()),
            "categorical_TV":float(marg["total_variation"].mean()),
            "numerical_pair_Spearman_error":float(pairs.loc[
                pairs.pair_type=="numerical–numerical",
                "absolute_difference"
            ].mean()),
            "categorical_pair_CramersV_error":float(pairs.loc[
                pairs.pair_type=="categorical–categorical",
                "absolute_difference"
            ].mean()),
            "mixed_pair_eta_error":float(pairs.loc[
                pairs.pair_type=="numerical–categorical",
                "absolute_difference"
            ].mean()),
            "screening_failure_rate":rule["any_screening_failure"]/len(synthetic),
            "outcome_assessed":False,
        }
        rows.append(record)
if not rows:
    raise FileNotFoundError("No saved GANBLR++ generated datasets found.")
report=pd.DataFrame(rows)
report.to_csv(OUTPUT/"ganblrpp_original_vs_calibrated.csv",index=False)
print("GANBLR++ ORIGINAL VS CALIBRATED RESEARCH VARIANT")
print(report.round(4).to_string(index=False))
main=NEW/"final_manifest.json"
if main.is_file():
    manifest=json.loads(main.read_text())
    params=manifest.get("best_params",{})
    if float(params.get("native_blend",1))==0 or int(params.get("epochs",1))==0:
        print(
            "ALGORITHM WARNING: the selected hyperparameters disable all "
            "or part of the original adversarial/weight-generated pipeline. "
            "This is NOT the original GANBLR++ generator; describe it as "
            "an empirical CPT-calibrated Bayesian-network variant."
        )
    print("PATTERN_VALIDITY",manifest.get("operational_screening_compliance_share"))
print("TEST_SEALED",True)
