#!/usr/bin/env python3
"""Produce a descriptive training/export table for statistical baselines.

Reads ONLY run manifests and generated-model data; never reads final real TEST.
Brier is on TUNE and not an unbiased performance estimate after HPO.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd

from generator_common import ROOT

NAMES=["gaussian_copula","chow_liu","mixed_gmm",
       "independent_marginals","row_bootstrap"]
BASE=ROOT/"results/generators/cvd_v1"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true",help="Save compact CSV and JSON summaries.")
    args=p.parse_args()
    records=[]
    for name in NAMES:
        candidate_paths=[
            BASE/"notebook_runs"/name/"initial_20261123/final_manifest.json",
            BASE/name/"final_manifest.json",
        ]
        for path in candidate_paths:
            if not path.exists():continue
            report=json.loads(path.read_text())
            if report["model"]!=name:
                raise ValueError(f"Manifest model mismatch: {path}")
            records.append({
                "model":name,
                "run_directory":str(path.parent),
                "fitted_development_rows":int(report["n_development"]),
                "synthetic_rows":int(report["synthetic_n"]),
                "tune_objective_Brier_plus_invalid":float(report["best_tune_objective"]),
                "basic_schema_invalid_fraction":float(report["generated_invalid_fraction"]),
                "initial_screening_rule_compliance":float(
                    report["operational_screening_compliance_share"]
                ),
                "preview":bool(report.get("is_preview",False)),
                "parameters":json.dumps(report["best_params"],sort_keys=True),
                "privacy_unsafe_row_replay":name=="row_bootstrap",
            })
    if not records:
        raise FileNotFoundError("No final statistical model manifests found.")
    table=pd.DataFrame(records)
    print(table.to_string(index=False,max_colwidth=60))
    print(
        "\nWARNING: Metrics shown are PRELIMINARY TUNE scores. Not independent "
        "TEST estimates, utility rankings, privacy proofs or clinical validation."
    )
    if args.save:
        out=BASE/"statistical_baseline_preliminary_summary.csv"
        table.to_csv(out,index=False)
        (BASE/"statistical_baseline_preliminary_summary.json").write_text(
            json.dumps(records,indent=2)+"\n"
        )
        print("\nSaved",out)


if __name__=="__main__":
    main()
