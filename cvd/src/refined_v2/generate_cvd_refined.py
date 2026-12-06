#!/usr/bin/env python3
"""Generate any chosen number of CVD v2 (DBP-free) synthetic observations.

Only uses trusted LOCAL exported model checkpoints. Pickle/joblib
checkpoint deserialization can execute arbitrary code; do not load
untrusted model archives. This module is read-only with respect to
source real TRAIN/TUNE/TEST tables and original research checkpoints.

Example:
  python src/generate_cvd_v2.py \
    --run-dir results/generators/cvd_v2_fidelity/research_refined_20261125/ctgan/tuning \
    --n 15000 --device cuda --batch-size 1000
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from generator_common import ROOT,normalize_generated,invalid_rate,seed_all
from fidelity_objective_v2 import screening_failure

DATA=ROOT/"data/processed/cvd_v2_nodbp"
OUT=ROOT/"data/synthetic/cvd_v2_refined"


def load(run_dir:Path,device:str):
    run_dir=run_dir.expanduser().resolve()
    manifest=json.loads((run_dir/"final_manifest.json").read_text())
    if manifest.get("dataset")!="cvd_v2_nodbp":
        raise ValueError("Not a version-2 DBP-free fitted model.")
    model_name=manifest["model"]
    schema=json.loads((DATA/"schema.json").read_text())
    if model_name=="ganblrpp_calibrated":
        import joblib
        from ganblrpp_stabilized import StabilizedGANBLRPP
        model=joblib.load(run_dir/"final/ganblrpp_calibrated.joblib")
        if not isinstance(model,StabilizedGANBLRPP):
            raise TypeError("Unexpected patched model checkpoint class.")
        cols=schema["all_columns"]
        def generator(n,seed):
            return pd.DataFrame(
                model.sample_with_seed(n,seed),columns=cols
            )
    else:
        # Dynamic version-2 schema for the re-usable v1-era model loaders.
        import checkpoint_loader as previous
        previous.SCHEMA=DATA/"schema.json"
        generator=previous.load_generator(model_name,run_dir,device)
    return model_name,schema,generator


def synthesize(run_dir:Path,n:int,seed:int=42,
               batch_size:int=1000,device:str="auto",
               path:Path|None=None)->Path:
    if n<1 or n>1_000_000:
        raise ValueError("n must be in [1,1,000,000]")
    if batch_size<1 or batch_size>10000:
        raise ValueError("batch_size must be in [1,10000]")
    model,schema,generate=load(run_dir,device)
    OUT.mkdir(parents=True,exist_ok=True)
    if path is None:
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path=OUT/model/f"{model}_{n}_seed{seed}_{stamp}.csv"
    path=path.expanduser()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Won't overwrite existing synthetic CSV: {path}")
    started=time.monotonic()
    done=0
    schema_bad=0
    screening_bad=0
    with path.open("w",encoding="utf-8") as stream:
        while done<n:
            k=min(batch_size,n-done)
            if model=="tabddpm":
                k=min(256,k) # avoid GPU sampler memory spikes
            result=normalize_generated(generate(k,seed+done),schema)
            assert list(result.columns)==schema["all_columns"]
            if len(result)!=k:
                raise ValueError(f"Generated {len(result)}, expected {k}")
            quality=screening_failure(result,schema)
            schema_bad+=round(quality["invalid_schema_fraction"]*k)
            screening_bad+=round(quality["combined_invalid_fraction"]*k)
            result.to_csv(stream,index=False,header=done==0)
            done+=k
            elapsed=time.monotonic()-started
            eta=elapsed*(n-done)/max(1,done)
            print(f"PROGRESS {done:,}/{n:,} rows | "
                  f"{done/n:.1%} | approx ETA {eta:.1f}s",flush=True)
    checksum=hashlib.sha256(path.read_bytes()).hexdigest()
    meta={
        "source_checkpoint":str(run_dir.resolve()),
        "model":model,
        "dataset":"cvd_v2_nodbp",
        "rows":done,"seed":seed,
        "columns":schema["all_columns"],
        "basic_invalid_rows":schema_bad,
        "screening_failed_rows":screening_bad,
        "file_sha256":checksum,
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "test_not_accessed":True,
        "warning":"No privacy or clinical validity guarantee.",
    }
    path.with_suffix(".manifest.json").write_text(
        json.dumps(meta,indent=2)+"\n"
    )
    print("SAVED",path.resolve(),flush=True)
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch-size",type=int,default=1000)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--output",type=Path,default=None)
    args=p.parse_args()
    synthesize(args.run_dir,args.n,args.seed,args.batch_size,
               args.device,args.output)
