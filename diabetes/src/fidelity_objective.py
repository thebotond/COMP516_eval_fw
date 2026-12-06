#!/usr/bin/env python3
"""Fidelity-focused Optuna objective for versioned CVD v2 (DBP removed).

Fully independent of the CVD outcome variable as an evaluation target.
Real TRAIN provides candidate fit rows; real TUNE is used exclusively
for HPO and real-real noise context; real TEST remains sealed.

Metrics deliberately group by measurement type, with unmodified synthetic
observations (no clipping/rounding to hide generator failure):
- KS and Wasserstein / IQR for numerical marginals.
- Total variation for categorical marginals.
- Spearman for NN, Cramer's V for CC, eta for numerical–categorical.
- Original-data exact-value heaping mismatch (integer measured columns).
- Overall numerical/categorical schema and screening violations.

The objective is a declared optimisation surrogate, NOT a universal
"synthetic data quality" metric. It overlaps marginal/pairwise checks in
the later framework: the final paper MUST disclose this selection
criterion and preserve a wholly independent evaluation target/test.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from marginal_pairwise_comparison import marginals,pairwise

WEIGHTS={
    "numerical_ks":.18,
    "numerical_w1":.16,
    "categorical_tv":.15,
    "pair_nn":.14,
    "pair_cc":.12,
    "pair_nc":.12,
    "measurement_spikes":.08,
    "invalid_or_implausible":.05,
}
assert abs(sum(WEIGHTS.values())-1.0)<1e-9


def canonicalize(generated:pd.DataFrame,schema:dict)->pd.DataFrame:
    cols=schema["all_columns"]
    if not isinstance(generated,pd.DataFrame):
        generated=pd.DataFrame(generated,columns=cols)
    if set(generated.columns)!=set(cols):
        raise ValueError(
            f"Synthetic schema mismatch. Expected {cols}, got "
            f"{generated.columns.tolist()}"
        )
    out=generated[cols].copy()
    for c in schema["numerical_columns"]+[schema["target"]]:
        out[c]=pd.to_numeric(out[c],errors="coerce")
    # Hospital utilisation variables are integer counts; decode without clipping.
    for c in schema.get("integer_columns",[]):
        out[c]=out[c].round()
    for c in schema["categorical_columns"]:
        def code(v):
            if pd.isna(v):return "<MISSING>"
            try:
                f=float(v)
                if np.isfinite(f) and f.is_integer():
                    return str(int(f))
            except (ValueError,TypeError):
                pass
            return str(v)
        out[c]=out[c].map(code)
    return out


def screening_failure(syn:pd.DataFrame,schema:dict)->dict:
    errors=np.zeros(len(syn),dtype=bool)
    for c in schema["numerical_columns"]:
        values=syn[c].to_numpy(dtype=float)
        errors|=~np.isfinite(values)
    for c,valid_levels in schema["category_levels"].items():
        errors|=~syn[c].isin(valid_levels).to_numpy()
    errors|=~syn[schema["target"]].isin([0,1]).to_numpy()
    invalid=float(errors.mean())
    boundary=np.zeros(len(syn),dtype=bool)
    for c,bounds in schema["screening_bounds"].items():
        if c=="bmi_derived":
            bmi=syn["weight_kg"].to_numpy(float)/(
                syn["height_cm"].to_numpy(float)/100
            )**2
            boundary|=~pd.Series(bmi).between(*bounds).to_numpy()
        else:
            boundary|=~syn[c].between(*bounds).to_numpy()
    return {
        "invalid_schema_fraction":invalid,
        "outside_operational_screening_fraction":float(boundary.mean()),
        "combined_invalid_fraction":float((errors|boundary).mean()),
    }


def heaping_error(real:pd.DataFrame,syn:pd.DataFrame,
                  numerical:list[str],limit:int=12)->tuple[float,dict]:
    """Compare real-dominant exact-value spikes; do not silently round."""
    per_column={}
    for c in numerical:
        x=real[c].to_numpy(dtype=float)
        y=syn[c].to_numpy(dtype=float)
        x=x[np.isfinite(x)];y=y[np.isfinite(y)]
        if len(x)==0 or len(y)==0:continue
        # One-dimensional heaping only where >=95% are recorded as
        # integers. Age (days/365.25) and non-integer weight excluded.
        if np.isclose(x,np.rint(x),atol=1e-7).mean()<.95:
            continue
        values=pd.Series(x).value_counts(normalize=True).head(limit)
        errs=[]
        for v,px in values.items():
            py=float(np.isclose(y,v,rtol=0,atol=1e-7).mean())
            errs.append(abs(float(px)-py))
        per_column[c]=float(sum(errs)/max(1,len(errs)))
    return (
        float(np.mean(list(per_column.values())))
        if per_column else 0.,
        per_column
    )


def evaluate_fidelity(real_tune:pd.DataFrame,syn_raw:pd.DataFrame,
                      schema:dict,pair_rows:int=6000)->tuple[float,dict]:
    """One trial, no real-test access, no outcome-conditioned scoring."""
    syn=canonicalize(syn_raw,schema)
    quality=screening_failure(syn,schema)
    if quality["invalid_schema_fraction"]>.01:
        # Invalid category or numerical values cannot form sound
        # pairwise statistics; assign transparent large penalty.
        return 5.+quality["invalid_schema_fraction"],{
            **quality,
            "error":"More than 1% invalid schema (no auto repairs)",
            "objective_weights":WEIGHTS,
        }

    numerics=schema["numerical_columns"]
    categoricals=schema["categorical_columns"]
    outcome=schema["target"]
    # Project columns used for this objective, excluding the outcome.
    ref=real_tune[numerics+categoricals].copy()
    syn=syn[numerics+categoricals].copy()
    # Filter only invalid sampling rows for numerical estimation, with
    # penalty recorded above. No value clipping, no imputations.
    valid=np.ones(len(syn),dtype=bool)
    for c in numerics:
        valid&=np.isfinite(syn[c].to_numpy(dtype=float))
    for c in categoricals:
        valid&=syn[c].isin(schema["category_levels"][c]).to_numpy()
    syn=syn.loc[valid].reset_index(drop=True)
    if len(syn)<200:
        return 5.0,{**quality,"error":"Too few valid rows"}
    m=marginals(ref,syn,numerics,categoricals)
    pairs,_,_=pairwise(
        ref,syn,numerics,categoricals,
        max_rows=min(pair_rows,len(ref),len(syn)),seed=8364,
    )
    nm=m[m.role=="numerical"]
    cm=m[m.role=="categorical"]
    groups={
        "pair_nn":"numerical–numerical",
        "pair_cc":"categorical–categorical",
        "pair_nc":"numerical–categorical",
    }
    components={
        "numerical_ks":float(nm["ks_statistic"].mean()),
        "numerical_w1":float(nm["wasserstein_over_IQR"].mean()),
        "categorical_tv":float(cm["total_variation"].mean()),
        "invalid_or_implausible":quality["combined_invalid_fraction"],
    }
    for key,typ in groups.items():
        subset=pairs[pairs.pair_type==typ]["absolute_difference"].dropna()
        components[key]=float(subset.mean()) if len(subset) else 0.0
    spike,per_col=heaping_error(ref,syn,numerics)
    components["measurement_spikes"]=spike
    # Explicit finite and unconstrained overall objective; document
    # components rather than ranking based on a single opaque score.
    if not np.isfinite(list(components.values())).all():
        raise FloatingPointError(f"Non-finite fidelity components: {components}")
    objective=float(sum(
        weight*components[key] for key,weight in WEIGHTS.items()
    ))
    details={
        "objective":objective,
        "components":components,
        "component_weights":WEIGHTS,
        "heaping_by_numerical_column":per_col,
        "marginal_per_column":m.replace({np.nan:None}).to_dict("records"),
        "pairwise_per_pair":pairs.replace({np.nan:None}).to_dict("records"),
        "number_valid_synthetic":len(syn),
        "number_tuning_real":len(ref),
        "outcome_not_scored":outcome,
        "pairwise_method":"Spearman NN, Cramer's V CC, eta NC",
        **quality,
    }
    return objective,details


def real_real_noise(train:pd.DataFrame,tune:pd.DataFrame,
                    schema:dict,size:int=6000,seed:int=42)->dict:
    """Context only: compare two independent *real* development partitions.

    This is NOT used to tune generator hyperparameters or to assert
    a formal statistical hypothesis test.
    """
    count=min(size,len(train),len(tune))
    a=train.sample(n=count,random_state=seed+1)
    b=tune.sample(n=count,random_state=seed+2)
    score,details=evaluate_fidelity(a,b,schema,pair_rows=count)
    return {
        "reference_real_real_objective":score,
        "components":details["components"],
        "n":count,
        "calibration_role":"descriptive noise anchor; not acceptance threshold",
    }
