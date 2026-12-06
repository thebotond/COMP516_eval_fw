#!/usr/bin/env python3
"""Optuna TVAE training. Run: python src/train_tvae.py --trials 8"""
from __future__ import annotations
import json
from pathlib import Path
from generator_common import (cli, optimise_and_refit, select_device, DATA_DIR)

def suggest(trial, smoke: bool) -> dict:
    if args.preview:
        return {
            "epochs":trial.suggest_categorical("epochs",[25,40]),
            "batch_size":trial.suggest_categorical("batch_size",[512]),
            "embedding_dim":trial.suggest_categorical("embedding_dim",[64]),
            "width":trial.suggest_categorical("width",[128,256]),
            "l2scale":trial.suggest_categorical("l2scale",[1e-5]),
            "loss_factor":trial.suggest_categorical("loss_factor",[2]),
        }

    if smoke:
        return {
            "epochs":trial.suggest_categorical("epochs",[2]),
            "batch_size":trial.suggest_categorical("batch_size",[128]),
            "embedding_dim":trial.suggest_categorical("embedding_dim",[32]),
            "width":trial.suggest_categorical("width",[64]),
            "l2scale":trial.suggest_categorical("l2scale",[1e-5]),
            "loss_factor":trial.suggest_categorical("loss_factor",[2]),
        }
    return {
        "epochs":trial.suggest_categorical("epochs",[100,250,400]),
        "batch_size":trial.suggest_categorical("batch_size",[256,512,1024]),
        "embedding_dim":trial.suggest_categorical("embedding_dim",[64,128,256]),
        "width":trial.suggest_categorical("width",[128,256,512]),
        "l2scale":trial.suggest_float("l2scale",1e-6,1e-4,log=True),
        "loss_factor":trial.suggest_categorical("loss_factor",[1,2,4]),
    }

def fit(train,params,seed,outdir,smoke):
    from sdv.metadata import Metadata
    from sdv.single_table import TVAESynthesizer
    from generator_common import seed_all
    seed_all(seed)
    metadata=Metadata.detect_from_dataframes(data={"cvd":train})
    schema=json.loads((args.data_dir/"schema.json").read_text())
    for col in schema["categorical_columns"]+[schema["target"]]:
        metadata.update_column(column_name=col,table_name="cvd",sdtype="categorical")
    for col in schema["numerical_columns"]:
        metadata.update_column(column_name=col,table_name="cvd",sdtype="numerical")
    metadata.validate()
    metadata.save_to_json(filepath=str(outdir/"metadata.json"),mode="overwrite")
    model=TVAESynthesizer(
        metadata,epochs=int(params["epochs"]),
        batch_size=int(params["batch_size"]),
        embedding_dim=int(params["embedding_dim"]),
        compress_dims=tuple([int(params.get("compress_width",params.get("width",256)))]
                            *int(params.get("n_layers",2))),
        decompress_dims=tuple([int(params.get("decompress_width",params.get("width",256)))]
                              *int(params.get("n_layers",2))),
        l2scale=float(params["l2scale"]),
        loss_factor=int(params["loss_factor"]),
        enable_gpu=select_device(args.device)=="cuda",
        verbose=bool(params.get("verbose",False)),
        enforce_rounding=True,
        enforce_min_max_values=bool(params.get("enforce_bounds",False)),
    )
    model.fit({"cvd":train})
    import numpy as np
    losses=model.get_loss_values()
    if len(losses):
        losses.to_csv(outdir/"training_losses.csv",index=False)
        if not np.isfinite(losses.select_dtypes(include="number").to_numpy()).all():
            raise FloatingPointError("Non-finite native training loss")
    else:
        raise RuntimeError("No native loss history recorded")
    def sample(n: int,sample_seed: int):
        seed_all(sample_seed)
        model.reset_sampling()
        model._set_random_state(int(sample_seed))
        return model.sample(num_rows=n)["cvd"]  # SDV 2.2.0 returns {table_name: DataFrame}
    return model,sample

def persist(model,outdir:Path):
    model.save(filepath=str(outdir/"tvae_sdv.pkl"))
    try:
        model.get_loss_values().to_csv(outdir/"training_losses.csv",index=False)
    except Exception as ex:
        (outdir/"loss_export_error.txt").write_text(str(ex))


if __name__=="__main__":
    args=cli("tvae")
    optimise_and_refit(model_name="tvae",args=args,
                       suggest=suggest,fit=fit,persist=persist)
