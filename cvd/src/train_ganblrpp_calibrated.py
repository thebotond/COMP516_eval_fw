#!/usr/bin/env python3
"""GANBLR++ v0.1.3 patched + CPT calibrated research-variant trainer.

NOT vanilla GANBLR++: distributional calibration and empirical mode-specific
decoding are methodological modifications. Keep upstream results separate.
Useful as a stable *variant* comparator, not as claimed reproduction of the
original authors' algorithm.

Fits using the shared TRAIN/TUNE Optuna protocol, preserves independent TEST.
Predeclared TRAIN-only quality gate rejects severe marginal collapse.

Example:
  python src/train_ganblrpp_calibrated.py --preview --trials 6
  python src/train_ganblrpp_calibrated.py --trials 20
"""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import numpy as np
import pandas as pd
from generator_common import cli,optimise_and_refit,seed_all
from marginal_pairwise_comparison import marginals

LOGGER=logging.getLogger(__name__)


def suggest(trial,smoke:bool):
    if smoke:
        grid={
            "k":[0],"warmup_epochs":[5],"epochs":[0],
            "batch_size":[256],"n_components":[4],
            "native_blend":[.1],"alpha":[2.],
        }
    elif args.preview:
        grid={
            "k":[0,1],"warmup_epochs":[8,15],
            "epochs":[0,2],"batch_size":[256],
            "n_components":[4,6],"native_blend":[0.,.1],
            "alpha":[1.,5.],
        }
    else:
        grid={
            "k":[0,1],"warmup_epochs":[10,25],
            "epochs":[0,2,5],"batch_size":[128,256],
            "n_components":[4,6],"native_blend":[0.,.05,.15],
            "alpha":[1.,5.],
        }
    return {
        key:trial.suggest_categorical(key,choice)
        for key,choice in grid.items()
    }


def fit(train,params,seed,outdir,smoke):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    from ganblrpp_stabilized import StabilizedGANBLRPP
    from contextlib import redirect_stdout
    import tensorflow as tf

    seed_all(seed)
    tf.random.set_seed(seed)
    schema=json.loads((args.data_dir/"schema.json").read_text())
    numerics=schema["numerical_columns"]
    categories=schema["categorical_columns"]
    cols=numerics+categories
    data=train[cols].copy()
    for col in categories:
        data[col]=pd.to_numeric(data[col],errors="raise").astype(int)
    raw=data.to_numpy(dtype=float,copy=True)
    labels=train[schema["target"]].to_numpy(dtype=int,copy=True)

    model=StabilizedGANBLRPP(
        numerical_columns=list(range(len(numerics))),
        seed=int(seed),
        n_components=int(params["n_components"]),
        reg_covar=1e-5,
        measurement_rounding=True,
        native_blend=float(params["native_blend"]),
        alpha=float(params["alpha"]),
        decoder="empirical",
    )
    model.fit(
        raw.copy(),labels,k=int(params["k"]),
        batch_size=int(params["batch_size"]),
        epochs=int(params["epochs"]),
        warmup_epochs=int(params["warmup_epochs"]),
        verbose=0,
    )
    diag=model.diagnostics()
    (outdir/"patched_model_diagnostics.json").write_text(
        json.dumps(diag,indent=2)+"\n"
    )
    epochs=pd.DataFrame(diag.get("epoch_diagnostics",[]))
    if not epochs.empty:
        epochs.to_csv(outdir/"training_losses.csv",index=False)
    # Assess the training generator on TRAIN ONLY to reject collapse.
    # These gate bounds are engineering checks, not a scientific fidelity
    # acceptance criterion. Independent real TEST is never touched.
    probe_n=min(2000,max(500,len(train)//3))
    probe_raw=model.sample_with_seed(probe_n,int(seed)+3000)
    probe=pd.DataFrame(probe_raw,columns=cols+[schema["target"]])
    features=marginals(train[cols],probe[cols],numerics,categories)
    numeric_w1=float(features["wasserstein_over_IQR"].mean())
    categorical_tv=float(features["total_variation"].mean())
    schema_bad=(
        probe[cols+[schema["target"]]].isna().any().any()
        or ~np.isfinite(probe[numerics].to_numpy(dtype=float)).all()
    )
    q={"numerical_w1_iqr_mean_train_probe":numeric_w1,
       "categorical_tv_mean_train_probe":categorical_tv,
       "sample_count":probe_n,
       "basic_schema_invalid":bool(schema_bad),
       "selection_guard":"Reject if Categorical TV>0.20 or numeric W1/IQR>0.50",
       "train_data_only":True}
    (outdir/"training_quality_gate.json").write_text(
        json.dumps(q,indent=2)+"\n"
    )
    if schema_bad or categorical_tv>.20 or numeric_w1>.50:
        raise ValueError(
            f"Patched GANBLR++ quality gate: numeric W1/IQR={numeric_w1:.3f}, "
            f"categorical TV={categorical_tv:.3f}, schema_bad={schema_bad}"
        )

    def sample(n,sample_seed):
        raw_syn=model.sample_with_seed(int(n),int(sample_seed))
        result=pd.DataFrame(raw_syn,columns=cols+[schema["target"]])
        return result

    LOGGER.info("CALIBRATED GANBLR++ READY: train-only W1/IQR=%.4f, "
                "TV=%.4f, k=%d, blend=%g",numeric_w1,categorical_tv,
                params["k"],params["native_blend"])
    return model,sample


def persist(model,outdir:Path):
    import joblib
    checkpoint=outdir/"ganblrpp_calibrated.joblib"
    joblib.dump(model,checkpoint,compress=3)
    from ganblrpp_stabilized import StabilizedGANBLRPP
    restored=joblib.load(checkpoint)
    if not isinstance(restored,StabilizedGANBLRPP):
        raise RuntimeError("GANBLR++ checkpoint class mismatch.")
    (outdir/"RESEARCH_VARIANT_WARNING.txt").write_text(
        "MODEL IDENTITY: GANBLR++ v0.1.3 corrected and empirically CPT-"
        "calibrated research variant, not original published GANBLR++. "
        "Features include corrected DMM component indexing, regularized "
        "mixture fitting, bounded discriminator log loss, empirical "
        "within-mode numeric decoding and train-only class-conditional "
        "CPT regularisation. Upstream scalar adversarial loss has no "
        "generator-parameter gradient; do not present this as a validated "
        "faithful implementation of the published GANBLR++ algorithm.\n"
    )


if __name__=="__main__":
    args=cli("ganblrpp_calibrated")
    optimise_and_refit(
        model_name="ganblrpp_calibrated",
        args=args,
        suggest=suggest,
        fit=fit,
        persist=persist,
    )
