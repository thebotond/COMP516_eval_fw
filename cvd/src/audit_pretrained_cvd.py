#!/usr/bin/env python3
"""Audit saved preliminary generator outputs without using the final real TEST set.

This is a modest data-validity sanity check, NOT the evaluation framework
and NOT evidence of overall joint fidelity, calibration, privacy or fairness.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from generator_common import ROOT,invalid_rate,operational_screening_rate

BASE=ROOT/"results/generators/cvd_v1/notebook_runs"
SCHEMA=json.loads((ROOT/"data/processed/cvd_v1/schema.json").read_text())

def inspect_run(run:Path)->dict:
    manifest_path=run/"final_manifest.json"
    source=run/"final/synthetic.csv"
    if not manifest_path.is_file() or not source.is_file():
        raise FileNotFoundError(f"Incomplete saved run {run}")
    manifest=json.loads(manifest_path.read_text())
    generated=pd.read_csv(source)
    for c in SCHEMA["categorical_columns"]:
        generated[c]=generated[c].astype(str)
    screen=operational_screening_rate(generated,SCHEMA)
    invalid=invalid_rate(generated,SCHEMA)
    dev=pd.concat([
        pd.read_csv(ROOT/"data/processed/cvd_v1/train.csv"),
        pd.read_csv(ROOT/"data/processed/cvd_v1/tune.csv"),
    ],ignore_index=True)
    fractions={}
    for col in SCHEMA["numerical_columns"]:
        lo,hi=dev[col].min(),dev[col].max()
        x=generated[col].to_numpy(dtype=float)
        # Point mass at fitted min or max may indicate inverse-quantile
        # saturation or model clipping. Exact equality tolerance is modest.
        boundary=np.isclose(x,lo,atol=1e-6,rtol=0)|np.isclose(x,hi,atol=1e-6,rtol=0)
        fractions[col]=round(float(boundary.mean()),6)
    warnings=[]
    if screen<.90:
        warnings.append(f"Only {screen*100:.1f}% satisfy documented screening rules")
    problematic={name:value for name,value in fractions.items() if value>.10}
    if problematic:
        warnings.append(f"More than 10% at a fitted numerical boundary: {problematic}")
    if (run/"final/TRAINING_INSTABILITY_WARNING.txt").is_file():
        warnings.append("Non-finite GANBLR adversarial loss recorded")
    if warnings:
        (run/"final/QUALITY_WARNING.txt").write_text(
            "Initial CVD synthetic data validity check (not statistical fidelity):\n"
            +"\n".join(f"- {w}" for w in warnings)+"\n"
        )
    manifest["operational_screening_compliance_share"]=screen
    manifest["basic_schema_invalid_fraction_recomputed"]=invalid
    manifest["boundary_mass_at_development_extrema"]=fractions
    manifest["postfit_quality_check"]={
        "method":"Initial source screening rules; no independent test observations",
        "warnings":warnings,
        "no_data_modified":True,
    }
    manifest_path.write_text(json.dumps(manifest,indent=2,default=str)+"\n")
    return {
        "model":manifest["model"],"run":run.name,
        "rows":len(generated),"screening_compliant_percent":round(100*screen,2),
        "basic_schema_invalid_percent":round(100*invalid,2),
        "outcome_1_percent":round(100*float(generated[SCHEMA["target"]].mean()),2),
        "largest_boundary_mass_percent":round(100*max(fractions.values()),2),
        "warning": " | ".join(warnings),
    }

def main():
    records=[]
    for model in ("ctgan","ganblrpp","tvae","tabddpm"):
        for path in sorted((BASE/model).glob("*/final_manifest.json")):
            run=path.parent
            if run.name.startswith("TEST_"): continue
            records.append(inspect_run(run))
    if not records:
        print("No complete runs found.")
        return
    table=pd.DataFrame(records)
    out=ROOT/"results/generators/cvd_v1"
    table.to_csv(out/"PRELIMINARY_MODEL_QC.csv",index=False)
    (out/"PRELIMINARY_MODEL_QC.json").write_text(json.dumps(records,indent=2)+"\n")
    print(table.to_string(index=False))
    print("Development-data validity checks")

if __name__=="__main__":
    main()
