#!/usr/bin/env python3
"""Train and optimise TabDDPM using the OFFICIAL diffusion/model classes.

The official ICML 2023 TabDDPM core at external/TabDDPM/tab_ddpm is used:
  GaussianMultinomialDiffusion + MLPDiffusion.
A modern small wrapper replaces the original scripts' legacy zero/lib pipeline.

Mixed data: standardised numerical features plus categorical integer indices.
Binary label y is provided as a conditioning variable (is_y_cond=True),
as in the original classification setup. Synthetic y is sampled from the
real TRAINING split's empirical class distribution only.

Run: python src/train_tabddpm.py --trials 8
"""
from __future__ import annotations

import copy
import io
import json
import logging
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from generator_common import (ROOT,DATA_DIR,cli,optimise_and_refit,
                              select_device,seed_all,emit_event)

# Use the downloaded official TabDDPM core in-place without modifying it.
VENDOR = ROOT/"external"/"TabDDPM"
if not (VENDOR/"tab_ddpm"/"gaussian_multinomial_diffsuion.py").exists():
    raise FileNotFoundError("Missing original TabDDPM source at external/TabDDPM")
sys.path.insert(0,str(VENDOR))
from tab_ddpm.modules import MLPDiffusion
from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion

def suggest(trial,smoke: bool) -> dict:
    if args.preview:
        return {
            "steps":trial.suggest_categorical("steps",[3000,5000]),
            "batch_size":trial.suggest_categorical("batch_size",[512]),
            "width":trial.suggest_categorical("width",[128,256]),
            "dropout":trial.suggest_categorical("dropout",[0.0]),
            "lr":trial.suggest_categorical("lr",[1e-3]),
            "weight_decay":trial.suggest_categorical("weight_decay",[1e-5]),
            "num_timesteps":trial.suggest_categorical("num_timesteps",[1000]),
        }

    if smoke:
        return {
            "steps":trial.suggest_categorical("steps",[3]),
            "batch_size":trial.suggest_categorical("batch_size",[64]),
            "width":trial.suggest_categorical("width",[64]),
            "dropout":trial.suggest_categorical("dropout",[0.0]),
            "lr":trial.suggest_categorical("lr",[1e-3]),
            "weight_decay":trial.suggest_categorical("weight_decay",[1e-5]),
            "num_timesteps":trial.suggest_categorical("num_timesteps",[16]),
        }
    return {
        # Training steps and diffusion horizon are distinct: denoiser
        # optimisation budget vs number of reverse-generation transitions.
        "steps":trial.suggest_categorical("steps",[3000,6000,12000]),
        "batch_size":trial.suggest_categorical("batch_size",[256,512]),
        "width":trial.suggest_categorical("width",[128,256,512]),
        "dropout":trial.suggest_categorical("dropout",[0.0,0.1]),
        "lr":trial.suggest_float("lr",1e-4,2e-3,log=True),
        "weight_decay":trial.suggest_float("weight_decay",1e-6,1e-4,log=True),
        "num_timesteps":trial.suggest_categorical("num_timesteps",[500,1000]),
    }

@dataclass
class ModelPackage:
    diffusion: GaussianMultinomialDiffusion
    scaler: QuantileTransformer
    levels: dict[str,list[str]]
    schema: dict
    params: dict
    device: str
    class_counts: np.ndarray
    loss_log: list

def fit(train,params,seed,outdir,smoke):
    seed_all(seed)
    device=torch.device(select_device(args.device))
    schema=json.loads((args.data_dir/"schema.json").read_text())
    num=schema["numerical_columns"];cat=schema["categorical_columns"];target=schema["target"]
    if train[list(num)].isna().any().any():
        raise ValueError("Unexpected numerical NaNs in training data.")
    # Use the ORIGINAL TabDDPM's recommended quantile-to-Gaussian
    # numerical transformation, learned ONLY from training observations.
    # Unlike unconstrained standardisation, inverse quantile mapping respects
    # the training-domain support and reduces heavy-tail instability.
    scaler=QuantileTransformer(
        n_quantiles=min(1000,len(train)),
        output_distribution="normal",
        random_state=seed,
    )
    X_num=scaler.fit_transform(train[num].to_numpy(dtype=np.float64)).astype("float32")
    levels={c:sorted(map(str,train[c].unique().tolist())) for c in cat}
    encoded=[]
    for c in cat:
        lookup={value:i for i,value in enumerate(levels[c])}
        x=train[c].astype(str).map(lookup)
        if x.isna().any(): raise ValueError(f"Unknown category in training {c}")
        encoded.append(x.to_numpy(dtype=np.int64))
    X_cat=np.column_stack(encoded).astype("float32")
    X=np.concatenate([X_num,X_cat],axis=1)
    y=train[target].astype(int).to_numpy()
    class_counts=np.bincount(y,minlength=2).astype(np.float32)
    n_num=len(num)
    K=np.array([len(levels[c]) for c in cat],dtype=np.int64)
    n_inputs=int(n_num+K.sum())
    width=int(params["width"])
    denoiser=MLPDiffusion(
        d_in=n_inputs,num_classes=2,is_y_cond=True,
        rtdl_params={"d_layers":[width,width],"dropout":float(params["dropout"])},
        dim_t=128,
    ).to(device)
    diffusion=GaussianMultinomialDiffusion(
        num_classes=K,
        num_numerical_features=n_num,
        denoise_fn=denoiser,
        gaussian_loss_type="mse",
        num_timesteps=int(params["num_timesteps"]),
        scheduler="cosine",
        device=device,
    ).to(device)
    diffusion.train()
    ema=copy.deepcopy(diffusion._denoise_fn).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    ema_decay=0.999

    optimizer=torch.optim.AdamW(
        diffusion.parameters(),lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    X_t=torch.from_numpy(X)
    y_t=torch.from_numpy(y).long()
    # Draw random mini-batches with replacement; training step budget is
    # independent of the number of passes through the dataset.
    rng=np.random.default_rng(seed)
    n_steps=int(params["steps"])
    batch=int(params["batch_size"])
    logs=[]
    report_every=max(1,n_steps//20)
    import time
    fit_start=time.monotonic()
    for step in range(n_steps):
        indices=torch.from_numpy(rng.integers(0,len(X),size=batch))
        xb=X_t[indices].to(device,non_blocking=False)
        yb=y_t[indices].to(device,non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        loss_cat,loss_num=diffusion.mixed_loss(xb,{"y":yb})
        loss=loss_cat+loss_num
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(diffusion.parameters(),1.0)
        optimizer.step()
        # EMA stabilises sampling; same mathematical form as original training.
        with torch.no_grad():
            for old,new in zip(ema.parameters(),diffusion._denoise_fn.parameters()):
                old.mul_(ema_decay).add_(new,alpha=1-ema_decay)
        if (step+1)%report_every==0 or step==0:
            row={"step":step+1,"loss_cat":float(loss_cat.detach().cpu()),
                 "loss_num":float(loss_num.detach().cpu())}
            logs.append(row)
            elapsed=time.monotonic()-fit_start
            eta=(elapsed/(step+1))*(n_steps-step-1)
            emit_event("train_step",step=step+1,total_steps=n_steps,
                       progress=round((step+1)/n_steps,4),
                       estimated_remaining_sec=round(eta,1),
                       loss_num=row["loss_num"],loss_cat=row["loss_cat"])
            logging.info("TabDDPM step %s/%s, loss_cat=%.4f, loss_num=%.4f",
                         step+1,n_steps,row["loss_cat"],row["loss_num"])
    if logs:
        pd.DataFrame(logs).to_csv(outdir/"training_losses.csv",index=False)
    # Sample from EMA parameters, preserving the official TabDDPM diffusion
    # sampler and denoising transition equations.
    diffusion._denoise_fn=ema.to(device)
    diffusion.eval()
    package=ModelPackage(diffusion,scaler,levels,schema,dict(params),str(device),
                         class_counts,logs)
    def sample(n: int, sample_seed: int):
        seed_all(sample_seed)
        y_dist=torch.as_tensor(package.class_counts,dtype=torch.float32,device=device)
        # The official sampler prints every reverse step; suppress that
        # extremely verbose output while retaining error exceptions.
        # Chunk the reverse process to control memory and report progress.
        # The class-conditional label distribution remains fixed to TRAIN.
        import time
        t0=time.monotonic()
        pieces=[]
        labels=[]
        per_call=256 if smoke else 512
        for offset in range(0,n,per_call):
            take=min(per_call,n-offset)
            with torch.no_grad(),redirect_stdout(io.StringIO()):
                x_chunk,y_chunk=package.diffusion.sample_all(
                    num_samples=take,batch_size=take,y_dist=y_dist,ddim=False
                )
            pieces.append(x_chunk)
            labels.append(y_chunk)
            finished=min(offset+take,n)
            elapsed=time.monotonic()-t0
            eta=elapsed*max(0,n-finished)/max(1,finished)
            emit_event("generator_sample_step",rows_done=finished,rows_total=n,
                       progress=round(finished/n,4),
                       estimated_remaining_sec=round(eta,2))
        generated=torch.cat(pieces,dim=0)
        targets=torch.cat(labels,dim=0)
        z=generated.numpy()
        numeric=package.scaler.inverse_transform(z[:,:n_num])
        frame=pd.DataFrame(numeric,columns=num)
        for j,c in enumerate(cat):
            choices=package.levels[c]
            codes=z[:,n_num+j].round().astype(int)
            # Keep invalid category indices explicitly as a visible
            # sentinel; do NOT replace with an in-support value.
            frame[c]=[choices[k] if 0<=k<len(choices) else "__INVALID__"
                      for k in codes]
        frame[target]=targets.numpy().astype(int)
        return frame[schema["all_columns"]]
    return package,sample

def persist(model:ModelPackage,outdir:Path):
    import joblib
    # The trained denoiser is a neural network; save its PyTorch weights
    # and all preprocessing metadata independently.
    torch.save(model.diffusion._denoise_fn.state_dict(),outdir/"tabddpm_ema.pt")
    joblib.dump(model.scaler,outdir/"numeric_scaler.joblib")
    (outdir/"tabddpm_config.json").write_text(json.dumps({
        "params":model.params,
        "categorical_levels":model.levels,
        "schema":model.schema,
        "class_counts":model.class_counts.tolist(),
        "loss_history":model.loss_log,
        "model_architecture":"MLPDiffusion (official TabDDPM core), EMA",
        "training_mode":"class-conditional",
        "numerical_transformation":"QuantileTransformer(output_distribution=normal)",
        "warning":"Inverse quantiles respect fitted training support; check output boundary pileups and joint constraints.",
        "gpu_device":model.device,
    },indent=2)+"\n")

if __name__=="__main__":
    args=cli("tabddpm")
    optimise_and_refit(model_name="tabddpm",args=args,
                       suggest=suggest,fit=fit,persist=persist)
