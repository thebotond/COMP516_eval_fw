#!/usr/bin/env python3
"""Automated regression checks for statistical generator baselines.

These tests use a small TRAIN-only CVD subset and temporary checkpoint
files. They never open test.csv. Executable from the project root:

    python src/test_statistical_models.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from statistical_models import (
    IndependentMarginals,EmpiricalRowBootstrap,ChowLiuTabular,
    MixedGaussianCategoricalMixture,
)
from generator_common import ROOT,normalize_generated,invalid_rate
from generate_cvd import generate_to_file

SCHEMA=json.loads((ROOT/"data/processed/cvd_v1/schema.json").read_text())


def main():
    train=pd.read_csv(ROOT/"data/processed/cvd_v1/train.csv").head(1400)
    columns=SCHEMA["all_columns"]
    generators={
        "independent_marginals":IndependentMarginals(columns),
        "row_bootstrap":EmpiricalRowBootstrap(columns),
        "chow_liu":ChowLiuTabular(SCHEMA,n_bins=4,alpha=.5),
        "mixed_gmm":MixedGaussianCategoricalMixture(
            SCHEMA,n_components=3,covariance_type="full",
            alpha=.5,reg_covar=.0001,max_iter=25,seed=7,
        ),
    }
    with tempfile.TemporaryDirectory(prefix="eval_fw_stat_tests_") as td:
        directory=Path(td)
        for name,model in generators.items():
            model.fit(train)
            first=normalize_generated(model.sample(250,2026),SCHEMA)
            second=normalize_generated(model.sample(250,2026),SCHEMA)
            pd.testing.assert_frame_equal(first,second,check_dtype=False)
            assert list(first.columns)==columns and len(first)==250
            assert invalid_rate(first,SCHEMA)==0, name
            assert first.isna().sum().sum()==0, name
            path=directory/f"{name}.joblib"
            joblib.dump(model,path)
            restored=joblib.load(path)
            reloaded=normalize_generated(restored.sample(250,2026),SCHEMA)
            pd.testing.assert_frame_equal(first,reloaded,check_dtype=False)
            if name=="row_bootstrap":
                original_hashes=set(pd.util.hash_pandas_object(
                    normalize_generated(train[columns],SCHEMA),index=False
                ))
                sampled_hashes=set(pd.util.hash_pandas_object(
                    first[columns],index=False
                ))
                assert sampled_hashes <= original_hashes, (
                    "Bootstrap must emit only original development records."
                )
            if name=="chow_liu":
                assert len(model.parents_)==len(columns), "Incomplete tree."
                assert sum(p is None for p in model.parents_.values())==1
                assert len(set(model.parents_)-set(columns))==0
            if name=="mixed_gmm":
                assert len(model.loglike_history_)>=2
                assert np.all(np.isfinite(model.loglike_history_))
                assert np.isclose(model.weights_.sum(),1.)
            print("REGRESSION_PASS",name,"sampled_rows",len(first),
                  "reloaded_identical",True,flush=True)

    # Check independent marginal resampling destroys a known dependence.
    c=IndependentMarginals(columns).fit(train)
    sample=c.sample(4000,141)
    real_corr=float(train["sbp"].corr(train["dbp"],method="spearman"))
    synth_corr=float(sample["sbp"].corr(sample["dbp"],method="spearman"))
    assert real_corr>.4 and abs(synth_corr)<.1, (
        f"Unexpected independence diagnostic real={real_corr} synthetic={synth_corr}"
    )
    print("NEGATIVE_CONTROL_PASS","real_rho",round(real_corr,3),
          "independent_rho",round(synth_corr,3))

    # Explicit safeguard: privacy-unsafe row reproduction requires opt-in.
    try:
        generate_to_file(
            model_name="row_bootstrap",
            run_dir=ROOT/"results/generators/cvd_v1/row_bootstrap/SMOKE_ONLY",
            count=4,
        )
    except PermissionError:
        print("PRIVACY_GUARD_PASS")
    else:
        raise AssertionError("Unsafe row bootstrap was allowed without acknowledgement.")
    print("ALL_STATISTICAL_MODEL_TESTS_PASSED")


if __name__=="__main__":
    main()
