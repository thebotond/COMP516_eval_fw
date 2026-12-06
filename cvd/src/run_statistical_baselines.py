#!/usr/bin/env python3
"""Run statistical baseline experiments SEQUENTIALLY with reproducible settings.

Examples:
    python src/run_statistical_baselines.py --mode smoke
    python src/run_statistical_baselines.py --mode preview --trials 4
    python src/run_statistical_baselines.py --mode research --trials 24
    python src/run_statistical_baselines.py --mode research --models gaussian_copula chow_liu

Default: the 3 statistical generators + independent-marginal negative control.
The privacy-unsafe whole-row bootstrap must be selected explicitly and requires
--acknowledge-row-replay-risk. No jobs run concurrently by design.

Uses the existing project's Python environment and CVD split. If a run has
a valid final_manifest.json, use --skip-existing or select a fresh run name.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

from generator_common import ROOT

DEFAULT=["gaussian_copula","chow_liu","mixed_gmm","independent_marginals"]
ALL=DEFAULT+["row_bootstrap"]


def main():
    p=argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode",choices=["smoke","preview","research"],default="preview")
    p.add_argument("--models",nargs="+",choices=ALL,default=DEFAULT)
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output-tag",type=str,default=None)
    p.add_argument("--skip-existing",action="store_true")
    p.add_argument("--acknowledge-row-replay-risk",action="store_true")
    args=p.parse_args()
    if args.trials<1: p.error("--trials must be at least one.")
    if "row_bootstrap" in args.models and not args.acknowledge_row_replay_risk:
        p.error("Row bootstrap needs --acknowledge-row-replay-risk.")
    tag=args.output_tag or (
        args.mode+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output=ROOT/"results/generators/cvd_v1/statistical_runs"
    started=time.monotonic()
    for model in args.models:
        model_dir=output/model/tag
        checkpoint=model_dir/("SMOKE_ONLY" if args.mode=="smoke" else "")/"final_manifest.json"
        if checkpoint.exists():
            if args.skip_existing:
                print(f"SKIPPING {model} (already trained): {checkpoint}",flush=True)
                continue
            raise FileExistsError(
                f"{checkpoint} already exists; use --skip-existing or --output-tag."
            )
        n_trials=1 if model in ("row_bootstrap","independent_marginals") else args.trials
        cmd=[
            sys.executable,"-u",str(ROOT/"src"/f"train_{model}.py"),
            "--trials",str(n_trials),"--seed",str(args.seed),
            "--device","cpu",
            "--out-dir",str(model_dir),
        ]
        if args.mode!="research":cmd.append("--"+args.mode)
        if model=="row_bootstrap":cmd.append("--acknowledge-row-replay-risk")
        print("START",model,"mode",args.mode,"trials",n_trials,
              "out",model_dir,flush=True)
        tick=time.monotonic()
        subprocess.run(cmd,cwd=ROOT,check=True)
        actual=model_dir/("SMOKE_ONLY" if args.mode=="smoke" else "")/"final_manifest.json"
        if not actual.exists():
            raise FileNotFoundError(f"Expected manifest not found: {actual}")
        result=json.loads(actual.read_text())
        print(
            "FINISHED",model,
            "training_seconds",round(time.monotonic()-tick,2),
            "best_tune",round(float(result["best_tune_objective"]),5),
            "synthetic_rows",result["synthetic_n"],
            "screening_fraction",round(result["operational_screening_compliance_share"],4),
            flush=True,
        )
    print("ALL_REQUESTED_BASELINES_FINISHED",
          "wall_seconds",round(time.monotonic()-started,2),flush=True)


if __name__=="__main__":
    main()
