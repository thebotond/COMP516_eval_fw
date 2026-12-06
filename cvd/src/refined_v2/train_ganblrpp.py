#!/usr/bin/env python3
"""Optuna GANBLR++ training (official ganblr 0.1.3).

GANBLR++ has an explicitly class-conditional model with a discretisation
stage for numeric features. Its fit method mutates its NumPy x array in place.
This adapter passes copies, records numerical-feature indices, and
returns the original continuous numeric scale on sampling.

Run: python src/train_ganblrpp.py --trials 8
"""
from __future__ import annotations
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from generator_common import cli,optimise_and_refit,seed_all,DATA_DIR

def suggest(trial,smoke: bool) -> dict:
    if args.preview:
        return {
            "k":trial.suggest_categorical("k",[0]),
            "epochs":trial.suggest_categorical("epochs",[2,4]),
            "warmup_epochs":trial.suggest_categorical("warmup_epochs",[1]),
            "batch_size":trial.suggest_categorical("batch_size",[256]),
        }

    if smoke:
        return {
            "k":trial.suggest_categorical("k",[0]),
            "epochs":trial.suggest_categorical("epochs",[1]),
            "warmup_epochs":trial.suggest_categorical("warmup_epochs",[1]),
            "batch_size":trial.suggest_categorical("batch_size",[128]),
        }
    return {
        # k controls BN dependency order; k=2 omitted initially because
        # numeric mixture bins create high-cardinality discrete features.
        "k":trial.suggest_categorical("k",[0,1]),
        "epochs":trial.suggest_categorical("epochs",[5,10,20]),
        "warmup_epochs":trial.suggest_categorical("warmup_epochs",[1,3,5]),
        "batch_size":trial.suggest_categorical("batch_size",[128,256,512]),
    }

def fit(train,params,seed,outdir,smoke):
    # GANBLR++ uses TensorFlow; leave NVIDIA GPU free for PyTorch models.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    from arf_compat import get_ganblrpp_class
    GANBLRPP=get_ganblrpp_class()
    seed_all(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)

    schema=json.loads((args.data_dir/"schema.json").read_text())
    num=schema["numerical_columns"]
    cat=schema["categorical_columns"]
    cols=num+cat
    x=train[cols].copy()
    for c in cat:
        x[c]=x[c].astype(int)
    arr=x.to_numpy(dtype=np.float64,copy=True)
    y=train[schema["target"]].to_numpy(dtype=int,copy=True)
    model=GANBLRPP(numerical_columns=list(range(len(num))),random_state=seed)
    # Tee GANBLR++'s native adversarial epoch logs to a portable CSV, while
    # continuing to stream live messages to the notebook process monitor.
    from contextlib import redirect_stdout
    class _Tee:
        def __init__(self,a,b):
            self.a=a;self.b=b
        def write(self,text):
            self.a.write(text);self.a.flush()
            self.b.write(text);self.b.flush()
        def flush(self):
            self.a.flush();self.b.flush()
    textlog=outdir/"ganblrpp_native_epochs.log"
    with textlog.open("w",encoding="utf-8") as logfile:
        with redirect_stdout(_Tee(sys.stdout,logfile)):
            model.fit(arr.copy(),y,k=int(params["k"]),
                      epochs=int(params["epochs"]),
                      warmup_epochs=int(params["warmup_epochs"]),
                      batch_size=int(params["batch_size"]),verbose=1)
    regex=re.compile(
        r"Epoch\s+(\d+)/(\d+):\s*G_loss\s*=\s*(inf|nan|[\d.eE+-]+),"
        r"\s*G_accuracy\s*=\s*([\d.eE+-]+),"
        r"\s*D_loss\s*=\s*(inf|nan|[\d.eE+-]+),"
        r"\s*D_accuracy\s*=\s*([\d.eE+-]+)", re.IGNORECASE
    )
    epochs=[{
        "epoch":int(e),"total_epochs":int(total),
        "G_loss":float(g_loss),"D_loss":float(d_loss),
        "G_accuracy":float(g_acc),"D_accuracy":float(d_acc),
    } for e,total,g_loss,g_acc,d_loss,d_acc in regex.findall(textlog.read_text())]
    if len(epochs)<int(params["epochs"]):
        raise RuntimeError("Incomplete native adversarial loss history")
    if epochs:
        losses=pd.DataFrame(epochs)
        losses.to_csv(outdir/"training_losses.csv",index=False)
        if not np.isfinite(losses[["G_loss","D_loss"]].to_numpy()).all():
            import logging
            logging.warning("GANBLR++ non-finite native adversarial loss observed; review training_losses.csv and rerun stability checks.")
            (outdir/"TRAINING_INSTABILITY_WARNING.txt").write_text(
                "At least one native GANBLR++ G/D training loss was NaN/inf. "
                "Rejecting this candidate or final refit as unstable.\n")
            # A finite downstream Brier score can conceal adversarial training
            # divergence. Never select/report an unstable fit for publication.
            raise FloatingPointError(
                "GANBLR++ non-finite adversarial G/D loss; candidate rejected."
            )
    def sample(n: int,sample_seed: int):
        seed_all(sample_seed)
        mixture=getattr(model,"_GANBLRPP__discritizer")
        mixture._random_state=np.random.default_rng(sample_seed)
        raw=np.asarray(model.sample(size=n,verbose=0))
        if raw.shape != (n,len(schema["all_columns"])):
            raise ValueError(f"Unexpected GANBLR++ output shape: {raw.shape}")
        return pd.DataFrame(raw,columns=cols+[schema["target"]])
    return model,sample

def persist(model,outdir:Path):
    import joblib
    path=outdir/"ganblrpp.joblib"
    joblib.dump(model,path,compress=3)
    _=joblib.load(path)

if __name__=="__main__":
    args=cli("ganblrpp")
    optimise_and_refit(model_name="ganblrpp",args=args,
                       suggest=suggest,fit=fit,persist=persist)
