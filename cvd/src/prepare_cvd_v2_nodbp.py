#!/usr/bin/env python3
"""Build immutable CVD v2_nodbp using v1 partitions without DBP.

Reasons:
- SBP and DBP share substantial information; DBP is excluded by user request.
- Keep the previous held-out real TEST partition membership unchanged.
- Removing DBP creates a few feature-identical TRAIN/TUNE rows; remove the
  overlapping TUNE records so they cannot leak across the split.
- TEST.csv is opened only for this deterministic projection, never scored,
  fitted, plotted, or used in hyperparameter selection.

CRITICAL SOURCE SELECTION CAVEAT:
The v1 cohort was filtered using DBP and SBP>DBP. Those exclusions are
inherited. This makes the v2 dataset comparable with prior experiments
and preserves the sealed v1 TEST people, but is NOT a DBP-independent
cohort selection. For a DBP-independent target population a separately
versioned raw-data re-screening/split is needed, with a NEW untouched TEST.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
FROM=ROOT/"data/processed/cvd_v1"
DEST=ROOT/"data/processed/cvd_v2_nodbp"
DROP_COLUMN="dbp"


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def create(output:Path=DEST):
    files=["train.csv","tune.csv","test.csv","schema.json","manifest.json"]
    if any((output/name).exists() for name in files):
        raise FileExistsError(
            f"Refusing overwrite of an existing split at {output}."
        )
    original_schema=json.loads((FROM/"schema.json").read_text())
    original_manifest=json.loads((FROM/"manifest.json").read_text())
    assert DROP_COLUMN in original_schema["numerical_columns"]
    # Inspect the reference column identity only, not any test outcome.
    partitions={
        name:pd.read_csv(FROM/f"{name}.csv").drop(columns=[DROP_COLUMN])
        for name in ("train","tune","test")
    }
    expected=[c for c in original_schema["all_columns"] if c!=DROP_COLUMN]
    for name,p in partitions.items():
        if list(p.columns)!=expected:
            raise AssertionError(f"Unexpected {name} schema.")

    # New collisions appeared only because the column was removed.
    train_hash=set(pd.util.hash_pandas_object(
        partitions["train"],index=False
    ).to_numpy())
    tune_hash=pd.util.hash_pandas_object(partitions["tune"],index=False)
    collisions=tune_hash.isin(train_hash)
    excluded=int(collisions.sum())
    partitions["tune"]=partitions["tune"].loc[~collisions].reset_index(
        drop=True
    )
    groups={
        key:set(pd.util.hash_pandas_object(p,index=False).to_numpy())
        for key,p in partitions.items()
    }
    for first,second in [("train","tune"),("train","test"),("tune","test")]:
        n=len(groups[first]&groups[second])
        if n:
            raise AssertionError(
                f"After dropping DBP, {first}/{second} have {n} "
                "record-identical groups; must not leak."
            )
    output.mkdir(parents=True,exist_ok=True)
    for name,p in partitions.items():
        p.to_csv(output/f"{name}.csv",index=False)
    schema=original_schema.copy()
    schema["version"]=2
    schema["dataset"]="CVD_no_DBP"
    schema["numerical_columns"]=[
        c for c in original_schema["numerical_columns"]
        if c!=DROP_COLUMN
    ]
    schema["all_columns"]=expected
    schema["numerical_training_bounds"]={
        k:v for k,v in original_schema["numerical_training_bounds"].items()
        if k!=DROP_COLUMN
    }
    schema["screening_bounds"]={
        k:v for k,v in original_schema["screening_bounds"].items()
        if k!=DROP_COLUMN
    }
    schema["screening_extra_rule"]=None
    schema["derivation"]="Versioned projection from CVD v1, DBP removed"
    schema["selection_warning"]=(
        "The v1 source cohort was screened on DBP and SBP>DBP. "
        "This v2 dataset does not contain DBP, but retains that "
        "initial cohort selection."
    )
    schema["note"]=(
        "Outcome is cross-sectional CVD status, not prospective "
        "cardiovascular event risk."
    )
    manifest={
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "version":2,
        "source_version":"cvd_v1",
        "source_manifest_sha256":sha256(FROM/"manifest.json"),
        "source_raw_sha256":original_manifest["source_sha256"],
        "source_file_hashes":original_manifest["file_hashes"],
        "removed_feature":"dbp",
        "removal_reason":"Requested removal for SBP/DBP multicollinearity",
        "retain_original_source_cohort":True,
        "inherited_screening_criteria":(
            "v1 inclusion depended on DBP and SBP>DBP; "
            "not re-screened from original raw dataset"
        ),
        "duplicate_resolution":"Dropped TUNE observations matching TRAIN after DBP removal",
        "removed_tune_rows":excluded,
        "counts":{name:len(p) for name,p in partitions.items()},
        "file_hashes":{
            name:sha256(output/f"{name}.csv")
            for name in partitions
        },
        "test_usage":(
            "TEST projected by dropping a column only; it was not analysed "
            "or used for tuning, fitting or model comparison."
        ),
        "train_tune_test_exact_row_overlap":0,
        "seed":original_manifest["seed"],
        "train_share":len(partitions["train"])/sum(map(len,partitions.values())),
        "tune_share":len(partitions["tune"])/sum(map(len,partitions.values())),
        "test_share":len(partitions["test"])/sum(map(len,partitions.values())),
    }
    (output/"schema.json").write_text(json.dumps(schema,indent=2)+"\n")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({
        "output":str(output.resolve()),
        "removed_tune_rows":excluded,
        "counts":manifest["counts"],
        "feature_count":len(expected),
        "unseen_test_records_used_for_model_selection":False,
    },indent=2))
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEST)
    args=parser.parse_args()
    create(args.output)
