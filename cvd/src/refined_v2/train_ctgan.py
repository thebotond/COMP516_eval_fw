#!/usr/bin/env python3
"""Optuna CTGAN training. Run: python src/train_ctgan.py --trials 8"""
from __future__ import annotations
import json
from pathlib import Path
from generator_common import (cli, optimise_and_refit, select_device, DATA_DIR)

def suggest(trial, smoke: bool) -> dict:
    if args.preview:
        return {
            "epochs":trial.suggest_categorical("epochs",[20,35]),
            "batch_size":trial.suggest_categorical("batch_size",[512]),
            "embedding_dim":trial.suggest_categorical("embedding_dim",[64]),
            "width":trial.suggest_categorical("width",[128,256]),
            "generator_lr":trial.suggest_categorical("generator_lr",[2e-4]),
            "discriminator_steps":trial.suggest_categorical("discriminator_steps",[1]),
        }

    if smoke:
        # Still create a valid Optuna parameter record in smoke runs.
        return {
            "epochs":trial.suggest_categorical("epochs",[2]),
            "batch_size":trial.suggest_categorical("batch_size",[128]),
            "embedding_dim":trial.suggest_categorical("embedding_dim",[32]),
            "width":trial.suggest_categorical("width",[64]),
            "generator_lr":trial.suggest_categorical("generator_lr",[2e-4]),
            "discriminator_steps":trial.suggest_categorical("discriminator_steps",[1]),
        }
    return {
        "epochs":trial.suggest_categorical("epochs",[100,200,350]),
        "batch_size":trial.suggest_categorical("batch_size",[512,1024]),
        "embedding_dim":trial.suggest_categorical("embedding_dim",[64,128]),
        "width":trial.suggest_categorical("width",[128,256,512]),
        "generator_lr":trial.suggest_float("generator_lr",1e-4,5e-4,log=True),
        "discriminator_steps":trial.suggest_categorical("discriminator_steps",[1,2]),
    }

def fit(train,params,seed,outdir,smoke):
    from sdv.metadata import Metadata
    from sdv.single_table import CTGANSynthesizer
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
    use_gpu=select_device(args.device)=="cuda"
    model=CTGANSynthesizer(
        metadata,
        epochs=int(params["epochs"]),
        batch_size=int(params["batch_size"]),
        embedding_dim=int(params["embedding_dim"]),
        generator_dim=tuple([int(params.get("g_width",params.get("width",256)))]
                            *int(params.get("g_layers",2))),
        discriminator_dim=tuple([int(params.get("d_width",params.get("width",256)))]
                                *int(params.get("d_layers",2))),
        generator_lr=float(params["generator_lr"]),
        discriminator_lr=float(params.get("discriminator_lr",
                                           params["generator_lr"])),
        discriminator_steps=int(params["discriminator_steps"]),
        pac=int(params.get("pac",8)),
        generator_decay=float(params.get("generator_decay",1e-6)),
        discriminator_decay=float(params.get("discriminator_decay",1e-6)),
        log_frequency=bool(params.get("log_frequency",True)),
        verbose=bool(params.get("verbose",False)),
        enforce_rounding=True,
        enforce_min_max_values=bool(params.get("enforce_bounds",False)),
        enable_gpu=use_gpu,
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
    def sample(n: int, sample_seed: int):
        seed_all(sample_seed)
        model.reset_sampling()
        model._set_random_state(int(sample_seed))
        # SDV returns a dictionary keyed by the table name.
        return model.sample(num_rows=n)["cvd"]  # SDV 2.2.0 returns {table_name: DataFrame}
    return model,sample

def persist(model,outdir:Path):
    model.save(filepath=str(outdir/"ctgan_sdv.pkl"))
    try:
        model.get_loss_values().to_csv(outdir/"training_losses.csv",index=False)
    except Exception as ex:
        (outdir/"loss_export_error.txt").write_text(str(ex))


if __name__=="__main__":
    args=cli("ctgan")
    optimise_and_refit(
        model_name="ctgan",args=args,
        suggest=suggest,fit=fit,persist=persist,
    )
