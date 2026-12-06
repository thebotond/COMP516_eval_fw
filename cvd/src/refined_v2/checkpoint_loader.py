#!/usr/bin/env python3
"""Load an exported CVD generator and synthesise an arbitrary number of rows.

Usage:
  python src/checkpoint_loader.py --model ctgan --run-dir PATH --n 10000
  python src/checkpoint_loader.py --model ganblrpp --run-dir PATH --n 2500
  python src/checkpoint_loader.py --model tvae --run-dir PATH --n 10000
  python src/checkpoint_loader.py --model tabddpm --run-dir PATH --n 10000

Save output under data/synthetic/cvd_v2_nodbp/model by default, never touch test.csv.
Only load model artifacts created by YOUR OWN trusted workstation scripts:
cloudpickle and joblib deserialization can execute arbitrary code.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import random
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from generator_common import ROOT, normalize_generated, invalid_rate, seed_all

EXPORTS = ROOT/"data"/"synthetic"/"cvd_v2_nodbp"
SCHEMA = ROOT/"data"/"processed"/"cvd_v2_nodbp"/"schema.json"
MODEL_NAMES = (
    "ctgan","ganblrpp","tvae","tabddpm",
    "gaussian_copula","chow_liu","mixed_gmm",
    "independent_marginals","row_bootstrap","ganblrpp_calibrated",
)


def load_generator(model_name: str, run_dir: Path, device: str):
    """Return callable: generate(n_rows: int, seed: int) -> pandas DataFrame."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; expected {MODEL_NAMES}")
    final=run_dir/"final"
    manifest=run_dir/"final_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Exported model manifest missing: {manifest}")
    if not final.is_dir():
        raise FileNotFoundError(f"Exported model folder missing: {final}")
    config=json.loads(manifest.read_text())
    if config.get("model")!=model_name:
        raise ValueError("Model name does not match the saved manifest.")

    if model_name in ("ctgan","tvae","gaussian_copula"):
        import cloudpickle
        filename={
            "ctgan":"ctgan_sdv.pkl",
            "tvae":"tvae_sdv.pkl",
            "gaussian_copula":"gaussian_copula_sdv.pkl",
        }[model_name]
        # SDV 2.2.0 cloudpickle checkpoints embed PyTorch tensors with their
        # original CUDA device. Remap those tensors when CPU inference is
        # requested; safely restore the loader after reading this TRUSTED file.
        want_cpu=(device=="cpu" or (device=="auto" and not torch.cuda.is_available()))
        from torch import storage as torch_storage
        original_loader=torch_storage._load_from_bytes
        if want_cpu:
            def _load_storage_on_cpu(blob):
                return torch.load(io.BytesIO(blob),map_location="cpu",weights_only=False)
            torch_storage._load_from_bytes=_load_storage_on_cpu
        try:
            with (final/filename).open("rb") as f:
                model=cloudpickle.load(f)
        finally:
            torch_storage._load_from_bytes=original_loader
        if model_name in ("ctgan","tvae"):
            if want_cpu:
                model._model.set_device("cpu")
            elif device in ("cuda","auto") and torch.cuda.is_available():
                model._model.set_device("cuda")
        def generate(n,seed):
            seed_all(seed)
            model.reset_sampling()
            model._set_random_state(int(seed))
            sampled=model.sample(num_rows=n)
            if not isinstance(sampled,dict) or "cvd" not in sampled:
                raise TypeError("Expected SDV 2.2.0 {cvd: DataFrame} output.")
            return sampled["cvd"]
        return generate

    if model_name=="ganblrpp_calibrated":
        import joblib
        from ganblrpp_stabilized import StabilizedGANBLRPP
        model=joblib.load(final/"ganblrpp_calibrated.joblib")
        if not isinstance(model,StabilizedGANBLRPP):
            raise TypeError("Wrong GANBLR++ calibrated checkpoint class.")
        schema=json.loads(
            (ROOT/"data/processed/cvd_v2_nodbp/schema.json").read_text()
        )
        cols=(schema["numerical_columns"]+
              schema["categorical_columns"]+[schema["target"]])
        def generate(n,seed):
            return pd.DataFrame(
                model.sample_with_seed(int(n),int(seed)),
                columns=cols,
            )
        return generate

    if model_name in ("chow_liu","mixed_gmm",
                      "independent_marginals","row_bootstrap"):
        # These statistical estimators use deterministic, local NumPy
        # generators for sampling. Joblib must be loaded only from trusted runs.
        import joblib
        import statistical_models  # Import classes before deserialisation.
        model=joblib.load(final/"statistical_model.joblib")
        def generate(n,seed):
            return model.sample(n_rows=n,seed=seed)
        return generate

    if model_name=="ganblrpp":
        # Apply only the compatibility shims already used for fitting.
        from arf_compat import get_ganblrpp_class
        get_ganblrpp_class()
        import joblib
        model=joblib.load(final/"ganblrpp.joblib")
        schema=json.loads(SCHEMA.read_text())
        cols=schema["numerical_columns"]+schema["categorical_columns"]+[schema["target"]]
        def generate(n,seed):
            seed_all(seed)
            # The mixture sampler accepts a NumPy Generator as random state.
            mixture=getattr(model,"_GANBLRPP__discritizer")
            mixture._random_state=np.random.default_rng(seed)
            raw=np.asarray(model.sample(size=n,verbose=0))
            if raw.shape!=(n,len(cols)):
                raise ValueError(f"GANBLR++ produced shape {raw.shape}; expected {(n,len(cols))}")
            return pd.DataFrame(raw,columns=cols)
        return generate

    # TabDDPM: use the ORIGINAL checked-in diffusion/denoiser classes
    # with the saved architecture config and train-fitted standardiser.
    vendor=ROOT/"external"/"TabDDPM"
    sys.path.insert(0,str(vendor))
    from tab_ddpm.modules import MLPDiffusion
    from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
    import joblib

    settings=json.loads((final/"tabddpm_config.json").read_text())
    schema=settings["schema"]
    params=settings["params"]
    levels=settings["categorical_levels"]
    cats=schema["categorical_columns"];nums=schema["numerical_columns"]
    category_sizes=np.array([len(levels[c]) for c in cats],dtype=np.int64)
    n_num=len(nums)
    d_in=int(n_num+category_sizes.sum())
    width=int(params["width"])
    actual_device=("cuda" if device=="auto" and torch.cuda.is_available()
                   else "cpu" if device=="auto" else device)
    if actual_device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    net=MLPDiffusion(
        d_in=d_in,num_classes=2,is_y_cond=True,
        rtdl_params={"d_layers":[width,width],"dropout":float(params["dropout"])},
        dim_t=128,
    ).to(actual_device)
    weights=torch.load(final/"tabddpm_ema.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(weights,strict=True)
    diffusion=GaussianMultinomialDiffusion(
        num_classes=category_sizes,
        num_numerical_features=n_num,
        denoise_fn=net,
        gaussian_loss_type="mse",
        num_timesteps=int(params["num_timesteps"]),
        scheduler="cosine",
        device=torch.device(actual_device),
    ).to(actual_device).eval()
    scaler=joblib.load(final/"numeric_scaler.joblib")
    y_dist=torch.tensor(settings["class_counts"],dtype=torch.float32,
                        device=actual_device)

    def generate(n,seed):
        seed_all(seed)
        with torch.no_grad(),redirect_stdout(io.StringIO()):
            xt,yt=diffusion.sample_all(
                num_samples=n,
                batch_size=min(n,256),  # Keep GPU peak memory bounded.
                y_dist=y_dist,
                ddim=False,
            )
        values=xt.numpy()
        reconstructed=scaler.inverse_transform(values[:,:n_num])
        syn=pd.DataFrame(reconstructed,columns=nums)
        for j,name in enumerate(cats):
            options=levels[name]
            indices=values[:,n_num+j].round().astype(int)
            syn[name]=[options[k] if 0<=k<len(options) else "__INVALID__"
                       for k in indices]
        syn[schema["target"]]=yt.numpy().astype(int)
        return syn[schema["all_columns"]]

    return generate


def clinical_screening_compliance(data: pd.DataFrame, schema: dict) -> int:
    """Return the number of records satisfying PREPROCESSING screening rules.

    These thresholds are not clinical normal ranges, diagnostic tests or a
    guarantee of scientifically valid synthetic observations. We report them
    without deleting or silently modifying any generated records.
    """
    rule=schema["screening_bounds"]
    flags=np.ones(len(data),dtype=bool)
    for col in ("age_years","height_cm","weight_kg","sbp","dbp"):
        values=pd.to_numeric(data[col],errors="coerce")
        flags &= values.between(*rule[col]).to_numpy()
    bmi=pd.to_numeric(data["weight_kg"],errors="coerce") / (
        pd.to_numeric(data["height_cm"],errors="coerce")/100
    )**2
    flags &= bmi.between(*rule["bmi_derived"]).to_numpy()
    flags &= (pd.to_numeric(data["sbp"],errors="coerce")
              >pd.to_numeric(data["dbp"],errors="coerce")).to_numpy()
    return int(flags.sum())


def output_path(model_name: str, count: int) -> Path:
    folder=EXPORTS/model_name
    folder.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return folder/f"{model_name}_{count}rows_{timestamp}.csv"


def generate_to_file(*,model_name: str,run_dir: Path,count: int,
                     seed: int=42,batch_size: int=2000,
                     device: str="auto",destination: Path | None=None,
                     progress_path: Path | None=None,
                     acknowledge_row_replay_risk: bool=False) -> Path:
    if model_name=="row_bootstrap" and not acknowledge_row_replay_risk:
        raise PermissionError(
            "Row-bootstrap controls repeat actual development records. "
            "For authorised LOCAL auditing only, set "
            "--acknowledge-row-replay-risk; never release those records."
        )
    if count<1 or count>1_000_000:
        raise ValueError("Requested record count must be 1 to 1,000,000.")
    if batch_size<1 or batch_size>10000:
        raise ValueError("Batch size must be 1 to 10000.")
    schema=json.loads(SCHEMA.read_text())
    runner=load_generator(model_name,run_dir.resolve(),device)
    dest=destination or output_path(model_name,count)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"Output file already exists: {dest}")
    start=time.monotonic()
    produced=0
    invalid_n=0
    rule_compliant_n=0
    with dest.open("w",encoding="utf-8",newline="") as f:
        while produced<count:
            size=min(batch_size,count-produced)
            # Prevent large one-shot allocations for the diffusion sampler.
            if model_name=="tabddpm":size=min(size,256)
            generated=runner(size,seed+produced)
            data=normalize_generated(generated,schema)
            if len(data)!=size:
                raise ValueError(f"Incorrect sample size: requested {size}, got {len(data)}")
            invalid_n+=round(invalid_rate(data,schema)*len(data))
            rule_compliant_n+=clinical_screening_compliance(data,schema)
            data.to_csv(f,index=False,header=(produced==0))
            produced+=len(data)
            elapsed=max(time.monotonic()-start,1e-6)
            remaining=elapsed/max(produced,1)*(count-produced)
            record={
                "kind":"sample_progress","rows_done":produced,"rows_total":count,
                "progress":round(produced/count,5),
                "estimated_remaining_sec":round(remaining,2),
                "elapsed_sec":round(elapsed,2),
            }
            if progress_path:
                progress_path.parent.mkdir(parents=True,exist_ok=True)
                with progress_path.open("a") as out:
                    out.write(json.dumps(record)+"\n")
            print(f"Generated {produced:,}/{count:,} records; ETA {remaining:.1f}s",flush=True)

    hasher=hashlib.sha256()
    with dest.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""):
            hasher.update(buf)
    manifest={
        "model":model_name,"source_run":str(run_dir.resolve()),
        "records":count,"seed":seed,"batch_size_requested":batch_size,
        "output":str(dest.resolve()),"sha256":hasher.hexdigest(),
        "invalid_share_basic_schema":invalid_n/count,
        "screening_rule_compliance_share":rule_compliant_n/count,
        "screening_rule_note":"Illustrative CVD preprocessing rules only; not a clinical validity certificate.",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "disclaimer":"Generative quality and privacy are not established by sampling.",
    }
    dest.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"SAVED {dest.resolve()}",flush=True)
    return dest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=MODEL_NAMES)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--n",type=int,required=True)
    parser.add_argument("--batch-size",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--progress-file",type=Path)
    parser.add_argument("--acknowledge-row-replay-risk",action="store_true",
                        help="DANGEROUS audit-only replay of original development records.")
    args=parser.parse_args()
    generate_to_file(model_name=args.model,run_dir=args.run_dir,count=args.n,
                     seed=args.seed,batch_size=args.batch_size,device=args.device,
                     destination=args.output,progress_path=args.progress_file,
                     acknowledge_row_replay_risk=args.acknowledge_row_replay_risk)


if __name__=="__main__":
    main()
