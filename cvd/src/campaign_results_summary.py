#!/usr/bin/env python3
"""Read-only (except optional report export) status and quality summaries.

No final real TEST data are opened. This is not a synthetic-data evaluation.
It summarises operational progress and tuning partition model-selection scores.

Usage:
   python src/campaign_results_summary.py
   python src/campaign_results_summary.py --save
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import optuna
import pandas as pd
from run_publication_campaign import OUT,ORDER,BUDGETS,summary_paths,is_complete


def progress_table()->pd.DataFrame:
    result=[]
    for model in ORDER:
        tuning,second,third=summary_paths(model)
        study_path=tuning/"optuna.db"
        trials=[]
        if study_path.is_file():
            try:
                study=optuna.load_study(
                    study_name=f"{model}_cvd_v1",
                    storage=f"sqlite:///{study_path.resolve()}",
                )
                trials=study.trials
            except Exception:
                pass
        completed=[x for x in trials
                   if x.state==optuna.trial.TrialState.COMPLETE]
        failed=[x for x in trials
                if x.state==optuna.trial.TrialState.FAIL]
        best=min((x.value for x in completed if x.value is not None),
                 default=None)
        manifest_path=tuning/"final_manifest.json"
        metadata=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        perseed=[]
        for path in (tuning,second,third):
            if is_complete(path,model):
                record=json.loads((path/"final_manifest.json").read_text())
                perseed.append({
                    "seed_final":record.get("seed_final"),
                    "generated_invalid_fraction":record.get("generated_invalid_fraction"),
                    "operational_screening_compliance_share":
                        record.get("operational_screening_compliance_share"),
                })
        result.append({
            "model":model,
            "attempts":len(trials),
            "budget":BUDGETS[model],
            "complete_trials":len(completed),
            "failed_trials":len(failed),
            "tune_objective_best":best,
            "fit_1_done":is_complete(tuning,model),
            "fit_2_done":is_complete(second,model)
                if model!="independent_marginals" else None,
            "fit_3_done":is_complete(third,model)
                if model!="independent_marginals" else None,
            "saved_final_synthetic_sets":len(perseed),
            "mean_source_rule_compliance":(
                sum(x["operational_screening_compliance_share"] for x in perseed)
                /len(perseed) if perseed else None
            ),
            "selected_params":json.dumps(metadata.get("best_params",{})),
        })
    return pd.DataFrame(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    table=progress_table()
    if (OUT/"state.json").exists():
        state=json.loads((OUT/"state.json").read_text())
        print(f"Campaign status: {state.get('state')} / "
              f"active model: {state.get('active_model')} / "
              f"phase: {state.get('active_phase')}")
    with pd.option_context("display.max_colwidth",64,"display.width",180):
        print(table.to_string(index=False))
    print("\nThe TUNE score is used for parameter selection, NOT an independent "
          "quality or publication-readiness assessment.")
    if args.save:
        OUT.mkdir(parents=True,exist_ok=True)
        table.to_csv(OUT/"campaign_progress_summary.csv",index=False)
        (OUT/"campaign_progress_summary.json").write_text(
            table.to_json(orient="records",indent=2)+"\n"
        )
        print("Saved campaign_progress_summary.csv and .json")


if __name__=="__main__":
    main()
