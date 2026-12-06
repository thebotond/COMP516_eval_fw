#!/usr/bin/env python3
"""Prepare the public Kaggle CVD dataset for generator experiments.

Run:
    python src/prepare_cvd.py
    python src/prepare_cvd.py --seed 42 --test-size 0.20 --val-size 0.20

Creates schema, manifest, train/tuning/test CSVs. Raw data are read-only.
The held-out TEST split must not be used for HPO, data transformations, or
generator training. Tuning split is used only for model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/cvd/cardio_train.csv"
OUTPUT = ROOT / "data/processed/cvd_v1"
TARGET = "cardio"
NUMERIC = ["age_years", "height_cm", "weight_kg", "sbp", "dbp"]
CATEGORICAL = [
    "gender", "cholesterol", "glucose_category", "smoking",
    "alcohol", "physical_activity",
]
ALL_COLS = NUMERIC + CATEGORICAL + [TARGET]

# These are operational screening ranges, not diagnostic/clinical boundaries.
# They intentionally exclude impossible/extreme records for initial experiments.
BOUNDS = {
    "age_years": [30, 65],
    "height_cm": [135, 210],
    "weight_kg": [35, 200],
    "sbp": [85, 220],
    "dbp": [45, 130],
    "bmi_derived": [15, 60],
}

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()

def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply prespecified screening and domain-type mapping without imputation."""
    if raw.isna().any().any():
        raise ValueError("Unexpected raw missing values; review before extending pipeline.")
    if not raw["id"].is_unique:
        raise ValueError("Source ID is not unique; investigate duplicate patients.")
    d = pd.DataFrame(index=raw.index)
    # Age in the source is measured in days; 365.25 is a conventional conversion.
    d["age_years"] = raw["age"].astype(float) / 365.25
    d["height_cm"] = raw["height"].astype(float)
    d["weight_kg"] = raw["weight"].astype(float)
    d["sbp"] = raw["ap_hi"].astype(float)
    d["dbp"] = raw["ap_lo"].astype(float)

    # Preserve categorical codes as categories. The source's gender coding
    # should not be interpreted as biological sex without source validation.
    mapping = {
        "gender": "gender",
        "cholesterol": "cholesterol",
        "glucose_category": "gluc",
        "smoking": "smoke",
        "alcohol": "alco",
        "physical_activity": "active",
    }
    permitted = {
        "gender": {1, 2}, "cholesterol": {1, 2, 3},
        "glucose_category": {1, 2, 3},
        "smoking": {0, 1}, "alcohol": {0, 1},
        "physical_activity": {0, 1},
    }
    for dest, source in mapping.items():
        x = raw[source].astype(int)
        if not set(x.unique()).issubset(permitted[dest]):
            raise ValueError(f"Unexpected category in {dest}: {sorted(x.unique())}")
        d[dest] = x.astype(str)

    d[TARGET] = raw[TARGET].astype(int)
    if not set(d[TARGET].unique()).issubset({0, 1}):
        raise ValueError("CVD outcome must be a binary 0/1 label.")

    # Compute BMI ONLY for screening, not as an extra generator feature:
    # it is algebraically determined by height/weight, and duplicating it as
    # a generated feature creates avoidable deterministic constraints.
    derived_bmi = d["weight_kg"] / (d["height_cm"] / 100) ** 2
    masks: dict[str, pd.Series] = {
        name: d[name].between(*bounds)
        for name, bounds in BOUNDS.items() if name != "bmi_derived"
    }
    masks["bmi_derived"] = derived_bmi.between(*BOUNDS["bmi_derived"])
    masks["sbp_gt_dbp"] = d["sbp"] > d["dbp"]
    for name in masks:
        logging.info("%s: %d violations", name, int((~masks[name]).sum()))
    include = pd.DataFrame(masks).all(axis=1)
    result = d.loc[include, ALL_COLS].copy().reset_index(drop=True)
    if result.isna().any().any():
        raise AssertionError("Unexpected missing values after cleaning.")

    report = {
        "raw_n": int(len(raw)),
        "filtered_n": int(len(result)),
        "excluded_n": int((~include).sum()),
        "individual_rule_violations": {
            k: int((~v).sum()) for k, v in masks.items()
        },
        "outcome_counts_before": {str(k): int(v) for k, v in
                                  raw[TARGET].value_counts().sort_index().items()},
        "outcome_counts_after": {str(k): int(v) for k, v in
                                 result[TARGET].value_counts().sort_index().items()},
        "missing_counts": result.isna().sum().to_dict(),
    }
    return result, report

def build_splits(df: pd.DataFrame, seed: int, test_size: float,
                 val_size: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create disjoint stratified train / tuning / untouched final-test sets."""
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("Must have 0 < test_size + val_size < 1.")
    # Group ALL identical feature+outcome records so that an observation
    # duplicated in the source cannot occur in different partitions.
    # IDs were removed above; hashes represent the actual model inputs.
    groups = pd.util.hash_pandas_object(df[ALL_COLS], index=False)
    unique_groups = (
        pd.DataFrame({"group": groups.to_numpy(), TARGET: df[TARGET].to_numpy()})
        .drop_duplicates(subset=["group"])
        .reset_index(drop=True)
    )
    group_dev, group_test = train_test_split(
        unique_groups, test_size=test_size,
        stratify=unique_groups[TARGET], random_state=seed
    )
    group_train, group_tune = train_test_split(
        group_dev, test_size=val_size/(1-test_size),
        stratify=group_dev[TARGET], random_state=seed+1
    )
    train=df.loc[groups.isin(group_train["group"])].copy()
    tune=df.loc[groups.isin(group_tune["group"])].copy()
    test=df.loc[groups.isin(group_test["group"])].copy()
    for left, right in ((train,tune),(train,test),(tune,test)):
        overlap=set(pd.util.hash_pandas_object(left[ALL_COLS],index=False)).intersection(
            set(pd.util.hash_pandas_object(right[ALL_COLS],index=False))
        )
        if overlap:
            raise AssertionError("Exact duplicate rows appear across splits.")
    return (part.reset_index(drop=True) for part in (train, tune, test))

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--val-size", type=float, default=0.20)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("train.csv", "tune.csv", "test.csv", "schema.json", "manifest.json")
    if any((args.output / n).exists() for n in names) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists in {args.output}; use --overwrite to regenerate."
        )

    original = pd.read_csv(SOURCE, sep=";", low_memory=False)
    cleaned, report = preprocess(original)
    train, tune, test = build_splits(cleaned, args.seed, args.test_size, args.val_size)
    for name, part in (("train", train), ("tune", tune), ("test", test)):
        path = args.output / f"{name}.csv"
        part.to_csv(path, index=False)
        logging.info("%s: %d rows, class 1 %.2f%%", name, len(part),
                     100 * part[TARGET].mean())

    categories = {col: sorted(train[col].unique().tolist()) for col in CATEGORICAL}
    schema = {
        "dataset": "CVD",
        "version": 1,
        "target": TARGET,
        "numerical_columns": NUMERIC,
        "categorical_columns": CATEGORICAL,
        "all_columns": ALL_COLS,
        "category_levels": categories,
        "numerical_training_bounds": {
            col: [float(train[col].min()), float(train[col].max())]
            for col in NUMERIC
        },
        "categorical_semantics": {
            "cholesterol": "Ordinal codes 1,2,3, not concentration values",
            "glucose_category": "Ordinal codes 1,2,3, not glucose units",
            "gender": "Source codes 1/2; do not infer sex semantics without verification",
        },
        "screening_bounds": BOUNDS,
        "screening_extra_rule": "sbp > dbp",
        "note": "Outcome label ~50% is dataset design, not population risk. "
                "Filters are operational for initial study only.",
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE),
        "source_sha256": digest(SOURCE),
        "seed": args.seed,
        "train_share": 1-args.val_size-args.test_size,
        "tune_share": args.val_size,
        "test_share": args.test_size,
        "counts": {n: len(x) for n,x in [("train",train),("tune",tune),("test",test)]},
        "source_report": report,
        "file_hashes": {
            n: digest(args.output / f"{n}.csv") for n in ("train","tune","test")
        },
        "limitations": [
            "No source patient identifier beyond row ID; unique IDs do not prove independent patients",
            "Cross-sectional risk-status label, not 10-year prospective CVD incidence",
            "Plausibility exclusion thresholds are illustrative rather than clinically adjudicated",
            "Categorical source codes treated as categories; no ordinal arithmetic forced",
        ],
    }
    (args.output/"schema.json").write_text(json.dumps(schema, indent=2)+"\n")
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    logging.info("Preprocessing complete: %s", args.output)

if __name__ == "__main__":
    main()
