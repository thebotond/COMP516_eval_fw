#!/usr/bin/env python3
"""Regression tests for CVD v2 DBP removal and fidelity-HPO interface.

No access to independent real TEST values during these tests:
its file exists and its hash is recorded in the manifest, but it is
not loaded or scored. The separate deterministic preparation procedure
tests the TEST split overlap when creating v2.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fidelity_objective_v2 import (
    WEIGHTS,evaluate_fidelity,real_real_noise,
    screening_failure,heaping_error
)
from hpo_fidelity_v2 import space,RESEARCH_MODELS
from marginal_pairwise_comparison import pairwise,marginals
from run_fidelity_campaign_v2 import ORDER,BUDGETS,DATA,OUT


def basic_data_validation():
    s=json.loads((DATA/"schema.json").read_text())
    m=json.loads((DATA/"manifest.json").read_text())
    assert s["version"]==2
    assert s["dataset"]=="CVD_no_DBP"
    assert "dbp" not in s["all_columns"]
    assert "dbp" not in s["numerical_columns"]
    assert "dbp" not in s["screening_bounds"]
    assert len(s["all_columns"])==11
    assert m["removed_tune_rows"]==4
    assert m["train_tune_test_exact_row_overlap"]==0
    assert m["counts"]=={"train":41040,"tune":13679,"test":13679}
    assert sum(BUDGETS.values())==271
    assert len(RESEARCH_MODELS)==len(ORDER)==9
    assert abs(sum(WEIGHTS.values())-1)<1e-10
    print("V2_SCHEMA_AND_BUDGETS_PASS")


def score_response_to_controlled_errors():
    s=json.loads((DATA/"schema.json").read_text())
    train=pd.read_csv(DATA/"train.csv")
    tune=pd.read_csv(DATA/"tune.csv")
    train=train.sample(n=1300,random_state=27)
    tune=tune.sample(n=1300,random_state=28)
    refscore,ref=evaluate_fidelity(tune,train,s,pair_rows=1000)
    assert np.isfinite(refscore) and refscore>=0
    assert ref["outcome_not_scored"]=="cardio"
    assert len(ref["marginal_per_column"])==10
    assert len(ref["pairwise_per_pair"])==45
    contaminated=train.copy()
    rng=np.random.default_rng(159)
    for col in s["categorical_columns"][:3]:
        contaminated[col]=rng.permutation(contaminated[col].to_numpy())
    # Numeric associations intentionally destroyed without changing
    # the two isolated numerical marginal vectors.
    contaminated["sbp"]=rng.permutation(contaminated["sbp"].to_numpy())
    badscore,bad=evaluate_fidelity(tune,contaminated,s,pair_rows=1000)
    assert badscore>refscore,(
        "The fitness function should detect strong structural corruption.",
        badscore,refscore
    )
    # An actual physically out-of-support SBP must increase
    # screening invalidity without being clipped back to range.
    invalid=train.copy()
    invalid.loc[invalid.index[:100],"sbp"]=999
    quality=screening_failure(invalid,s)
    assert quality["outside_operational_screening_fraction"]>0.05
    print("FIDELITY_SENSITIVITY_PASS",round(refscore,4),
          round(badscore,4),"screen",round(
              quality["outside_operational_screening_fraction"],3))


def all_generator_smokes_valid():
    root=ROOT/"results/generators/cvd_v2_fidelity/_integration"
    found={}
    for model in RESEARCH_MODELS:
        p=root/model/"SMOKE_ONLY/final_manifest.json"
        if not p.exists():
            print("MISSING_SMOKE",model)
            continue
        record=json.loads(p.read_text())
        assert record["synthetic_n"]==512
        assert "dbp" not in record["columns"]
        assert record["model"]==model
        assert record["test_not_accessed"] is True
        data=pd.read_csv(
            root/model/"SMOKE_ONLY/final/synthetic.csv"
        )
        assert len(data)==512
        assert "dbp" not in data
        found[model]=True
    assert len(found)==len(RESEARCH_MODELS),(
        "All nine integration fits should have succeeded",found
    )
    print("NINE_MODEL_CPU_GPU_SMOKES_PASS",sorted(found))


def frozen_campaign_identity():
    plan=json.loads((OUT/"plan.json").read_text())
    assert plan["dataset_schema_sha256"]
    assert plan["models_in_order"]==ORDER
    assert plan["hpo_trial_budgets"]==BUDGETS
    assert plan["target_excluded_from_HPO"]=="cardio"
    assert plan["independent_real_TEST"].startswith("not accessed")
    print("FROZEN_CAMPAIGN_PLAN_PASS")


if __name__=="__main__":
    basic_data_validation()
    score_response_to_controlled_errors()
    all_generator_smokes_valid()
    frozen_campaign_identity()
    print("ALL_CVD_V2_TESTS_PASSED")
