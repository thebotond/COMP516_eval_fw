"""JupyterLab modelling controls for CTGAN, GANBLR++, TVAE and TabDDPM.

Designed for ipywidgets 8.x. Training/generation runs in subprocesses,
so notebook UI stays responsive and each experiment has an independent log,
exported checkpoint, and synthetic CSV. No final TEST data are read.

Launch each chapter with:
    from notebook_modelling_ui import model_panel
    ctgan = model_panel("ctgan")
"""
from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results"/"generators"/"cvd_v1"/"notebook_runs"
SYNTH=ROOT/"data"/"synthetic"/"cvd_v1"
MODEL_LABELS={
    "ctgan":"CTGAN — conditional generative adversarial network",
    "ganblrpp":"GANBLR++ — Bayesian-network / adversarial hybrid",
    "tvae":"TVAE — variational autoencoder",
    "tabddpm":"TabDDPM — mixed Gaussian/multinomial diffusion",
}
_JOB_LOCK=threading.Lock()
_CURRENT_JOB={"panel":None}

MODEL_DESC={
    "ctgan":"Adversarial fitting with conditional sampling; optimise training duration, capacity and discriminator updates.",
    "ganblrpp":"Hybrid learned Bayesian network; fits mixed numerical/categorical distributions with discretisation. CPU training.",
    "tvae":"Latent-variable generative model; optimise encoding capacity, regularisation and reconstruction emphasis.",
    "tabddpm":"Denoising diffusion model with numeric/categorical transitions. Step-wise progress and ETA are directly observable.",
}


def duration(seconds):
    if seconds is None or not np.isfinite(seconds):
        return "Calibrating…"
    seconds=max(0,int(round(seconds)))
    if seconds < 60: return f"{seconds}s"
    if seconds < 3600: return f"{seconds//60}m {seconds%60:02d}s"
    return f"{seconds//3600}h {(seconds%3600)//60:02d}m"


def safe_tail(path:Path, chars:int=1600):
    if not path.exists():return ""
    with path.open("rb") as f:
        f.seek(0,2)
        f.seek(max(0,f.tell()-chars),0)
        return f.read().decode("utf-8",errors="replace").replace("\r","\n")


def read_events(path:Path):
    if not path.exists():return []
    events=[]
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:pass  # Concurrent writer may be appending.
    return events


def plot_training(run_dir:Path, model:str):
    """Return a PNG image of HPO objective and saved training loss histories."""
    hist=run_dir/"hpo_trials.json"
    losses=run_dir/"final"/"training_losses.csv"
    diffusion=run_dir/"final"/"tabddpm_config.json"
    nplots=1 + int(losses.exists() or (model=="tabddpm" and diffusion.exists()))
    fig,axes=plt.subplots(1,nplots,figsize=(11.8,3.3) if nplots==2 else (7,3.3))
    if not isinstance(axes,np.ndarray):axes=[axes]
    a=axes[0]
    if hist.exists():
        trials=json.loads(hist.read_text())
    else:
        trials=[]
        for file in sorted((run_dir/"trials").glob("trial_*/metrics.json")):
            row=json.loads(file.read_text())
            try: index=int(file.parent.name.split("_")[-1])
            except ValueError: continue
            trials.append({"trial":index,"value":row.get("objective")})
    valid=[(d["trial"],d["value"]) for d in trials
           if d.get("value") is not None and np.isfinite(float(d["value"]))]
    if valid:
        ix,values=zip(*valid)
        a.plot(ix,values,marker="o",color="#137E85",lw=2)
        a.set_xticks(ix)
        a.set_xlabel("Optuna trial")
        a.set_ylabel("Tuning objective (lower is better)")
    else:
        a.text(.5,.5,"Trial scores appear here",ha="center",va="center",
               transform=a.transAxes)
    a.set_title("Hyperparameter optimisation")
    a.grid(alpha=.18)
    if nplots>1:
        ax=axes[1]
        if losses.exists():
            df=pd.read_csv(losses)
            df=df.replace([np.inf,-np.inf],np.nan)
            numcols=[c for c in df.columns
                     if pd.api.types.is_numeric_dtype(df[c]) and c.lower() not in
                     ("epoch","step","total_epochs")]
            # Loss curves only; accuracies have a different scale and meaning.
            losscols=[c for c in numcols if "loss" in c.lower()]
            for c in (losscols if losscols else numcols)[:3]:
                ax.plot(np.arange(1,len(df)+1),df[c].values,label=c,alpha=.85)
        elif diffusion.exists():
            rows=json.loads(diffusion.read_text()).get("loss_history",[])
            if rows:
                df=pd.DataFrame(rows)
                for c in ("loss_num","loss_cat"):
                    if c in df:ax.plot(df["step"],df[c],label=c)
        ax.set_title("Native training loss")
        ax.set_xlabel("Epoch or optimiser step")
        ax.legend(fontsize=8,loc="best")
        ax.grid(alpha=.18)
    fig.tight_layout()
    buffer=io.BytesIO()
    fig.savefig(buffer,format="png",dpi=130,bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


class ModellingPanel:
    def __init__(self,model:str):
        if model not in MODEL_LABELS:
            raise ValueError(f"Unsupported generator {model}")
        self.model=model
        self.proc: subprocess.Popen | None=None
        self.thread:threading.Thread|None=None
        self.operation=None

        self.mode=widgets.Dropdown(
            options=[("Preview — reduced training budget, all development rows","preview"),
                     ("Research — full Optuna search","research")],
            value="preview",description="Training mode:",style={"description_width":"initial"},
            layout=widgets.Layout(width="390px"))
        self.ntrials=widgets.BoundedIntText(
            value=2,min=1,max=100,description="Optuna trials:",
            style={"description_width":"initial"},
            layout=widgets.Layout(width="195px"))
        self.seed=widgets.IntText(value=42,description="Seed:",
            style={"description_width":"initial"},layout=widgets.Layout(width="160px"))
        self.device=widgets.Dropdown(
            options=["auto","cuda","cpu"] if model!="ganblrpp" else ["cpu"],
            value="auto" if model!="ganblrpp" else "cpu",
            description="Device:",style={"description_width":"initial"},
            layout=widgets.Layout(width="180px"))
        self.train=widgets.Button(description="Train + export model",button_style="success",
            icon="play",layout=widgets.Layout(width="225px"))
        self.stop=widgets.Button(description="Stop current job",button_style="warning",
            icon="stop",disabled=True,layout=widgets.Layout(width="190px"))
        self.training_message=widgets.HTML(
            value=f"<b>{MODEL_LABELS[model]}</b><br><span>{MODEL_DESC[model]}</span>")

        self.progress=widgets.FloatProgress(value=0,min=0,max=100,
            description="Progress",bar_style="",layout=widgets.Layout(width="100%"))
        self.stage=widgets.HTML(value="<b>Status:</b> Ready")
        self.eta=widgets.HTML(value="<b>ETA:</b> Not running")
        self.log=widgets.Textarea(
            value="Training status and output appear here.",
            description="Run log:",
            disabled=True,layout=widgets.Layout(width="100%",height="145px"),
            style={"description_width":"initial"})

        self.models=widgets.Dropdown(options=[("No saved runs","")],
            description="Saved model:",
            style={"description_width":"initial"},
            layout=widgets.Layout(width="70%"))
        self.refresh=widgets.Button(description="Refresh models",icon="refresh")
        self.count=widgets.BoundedIntText(
            value=10_000,min=1,max=1_000_000,step=1000,
            description="Records:",style={"description_width":"initial"},
            layout=widgets.Layout(width="225px"))
        self.batch=widgets.BoundedIntText(
            value=1000,min=1,max=10_000,step=250,
            description="Batch:",style={"description_width":"initial"},
            layout=widgets.Layout(width="190px"))
        self.sample=widgets.Button(description="Generate synthetic CSV",
            button_style="info",icon="database",layout=widgets.Layout(width="245px"))
        self.sample_status=widgets.HTML(value="Generated files are saved under data/synthetic/cvd_v1.")
        self.example=widgets.HTML(value="")
        self.chart=widgets.Image(format="png",layout=widgets.Layout(width="100%"))

        self.train.on_click(self._start_training)
        self.stop.on_click(self._stop)
        self.refresh.on_click(lambda _:self.refresh_models())
        self.sample.on_click(self._start_sampling)
        self.models.observe(self._selected_changed,names="value")
        self.refresh_models()
        self._show_saved_plot()

        self.root=widgets.VBox([
            widgets.HTML(f"<h3 style='margin:0.6em 0 0.3em'>{MODEL_LABELS[model]}</h3>"),
            self.training_message,
            widgets.HTML("<h4>1. Fit and export a generator</h4>"),
            widgets.HBox([self.mode,self.ntrials,self.seed]),
            widgets.HBox([self.device,self.train,self.stop]),
            self.progress,widgets.HBox([self.stage,self.eta],
                                      layout=widgets.Layout(justify_content="space-between",width="100%")),
            self.log,
            widgets.HTML("<h4>2. Load the exported generator and synthesise records</h4>"),
            widgets.HBox([self.models,self.refresh]),
            widgets.HBox([self.count,self.batch,self.sample]),
            self.sample_status,self.example,
            widgets.HTML("<h4>3. Optimisation and training curves</h4>"),
            self.chart,
            widgets.HTML("<small>Approximate ETA is based on observed progress. "
                         "Preview models are for exploration, not publication-quality inference. "
                         "The independent real test set is never used here.</small>"),
        ],layout=widgets.Layout(width="100%"))

    def display(self):
        display(self.root)
        return self

    def refresh_models(self):
        base=BASE/self.model
        found=[]
        if base.exists():
            for manifest in base.glob("*/final_manifest.json"):
                if manifest.parent.name=="SMOKE_ONLY":continue
                try:
                    meta=json.loads(manifest.read_text())
                    issues=[f.name for f in (manifest.parent/"final").glob("*WARNING*.txt")]
                    warn=" ⚠ review quality warning" if issues else ""
                    label=(f"{manifest.parent.name} — "
                           f"{'preview' if meta.get('is_preview') else 'research'}, "
                           f"{meta.get('n_development', '?'):,} rows{warn}")
                    found.append((manifest.stat().st_mtime,label,str(manifest.parent)))
                except Exception: continue
        # Discover the FINISHED research campaign separately from older
        # notebook preview runs. This is read-only discovery: clicking a
        # saved checkpoint generates from it but never retrains it.
        campaigns=ROOT/"results/generators/cvd_v1/publication_campaigns"
        if campaigns.is_dir():
            for manifest in campaigns.glob(
                f"*/training/{self.model}/*/final_manifest.json"
            ):
                try:
                    meta=json.loads(manifest.read_text())
                    directory=manifest.parent
                    if meta.get("is_smoke_test") or meta.get("is_preview"):
                        continue
                    if meta.get("model")!=self.model:
                        continue
                    if not (directory/"final"/"synthetic.csv").is_file():
                        continue
                    issues=[f.name for f in (directory/"final").glob("*WARNING*.txt")]
                    warning=(" ⚠ inspect quality warning" if issues else "")
                    seed=meta.get("seed_final",meta.get("seed_hpo","?"))
                    label=(f"CAMPAIGN {manifest.parents[3].name} / "
                           f"{directory.name} / seed {seed} / "
                           f"{meta.get('n_development','?'):,} rows{warning}")
                    found.append((manifest.stat().st_mtime,label,str(directory)))
                except (ValueError,TypeError,OSError,KeyError):
                    continue

        # Also include production model dirs created by the earlier scripts.
        standard=ROOT/"results/generators/cvd_v1"/self.model
        if (standard/"final_manifest.json").exists():
            found.append(((standard/"final_manifest.json").stat().st_mtime,
                          "Prior production model",str(standard)))
        found.sort(reverse=True)
        previous=self.models.value
        options=[(label,path) for _,label,path in found] if found else [("No saved model yet","")]
        self.models.options=options
        available=[v for _,v in options]
        self.models.value=previous if previous in available else available[0]
        self.sample.disabled=(not bool(self.models.value)) or (self.proc is not None)

    def _selected_changed(self,change):
        if change.get("new"):
            self._show_saved_plot()
            run=Path(change["new"])
            issues=[p.name for p in (run/"final").glob("*WARNING*.txt")]
            if issues:
                self.sample_status.value=(
                    "<b>Warning for selected model:</b> "
                    +", ".join(issues)
                    +". Open its run folder and inspect before downstream use."
                )

    def _show_saved_plot(self):
        if not self.models.value:return
        try:
            self.chart.value=plot_training(Path(self.models.value),self.model)
        except Exception as ex:
            self.sample_status.value=f"Could not display training curves: {ex}"

    def _start_training(self,_):
        if self.proc is not None:return
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run=BASE/self.model/f"{self.mode.value}_{stamp}"
        run.mkdir(parents=True,exist_ok=False)
        cmd=[
            sys.executable,"-u",str(ROOT/"src"/f"train_{self.model}.py"),
            "--out-dir",str(run),
            "--trials",str(self.ntrials.value),
            "--seed",str(self.seed.value),
            "--device",self.device.value,
        ]
        if self.mode.value=="preview":cmd.append("--preview")
        self._launch(cmd,run,operation="training")

    def _start_sampling(self,_):
        if self.proc is not None or not self.models.value:return
        count=int(self.count.value)
        if not 1<=count<=1_000_000:
            self.sample_status.value="Invalid number of records."
            return
        run=Path(self.models.value)
        timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out=SYNTH/self.model/f"{self.model}_{count}rows_{timestamp}.csv"
        log_dir=ROOT/"results/generators/cvd_v1/notebook_generation_jobs"/self.model/timestamp
        log_dir.mkdir(parents=True,exist_ok=True)
        cmd=[
            sys.executable,"-u",str(ROOT/"src"/"generate_cvd.py"),
            "--model",self.model,"--run-dir",str(run),
            "--n",str(count),"--batch-size",str(self.batch.value),
            "--seed",str(self.seed.value),"--device",self.device.value,
            "--output",str(out),
            "--progress-file",str(log_dir/"sample_progress.jsonl"),
        ]
        self.sample_status.value=f"<b>Generating {count:,} rows…</b>"
        self._launch(cmd,log_dir,operation="sampling",generated_path=out)

    def _launch(self,cmd,run_dir:Path,operation:str,generated_path=None):
        if self.proc is not None:
            raise RuntimeError("A training or generation operation is already running.")
        with _JOB_LOCK:
            if _CURRENT_JOB["panel"] is not None:
                self.stage.value=("<b>Status:</b> Another model job is running in "
                                  "this notebook kernel; finish or stop it first.")
                return
            _CURRENT_JOB["panel"]=self
        env=os.environ.copy()
        env.update({
            "PYTHONUNBUFFERED":"1",
            "OPENBLAS_NUM_THREADS":"4",
            "OMP_NUM_THREADS":"4",
            "TF_CPP_MIN_LOG_LEVEL":"2",
        })
        if self.model=="ganblrpp":env["CUDA_VISIBLE_DEVICES"]="-1"
        logpath=run_dir/"ui_process.log"
        stream=logpath.open("w",encoding="utf-8",buffering=1)
        try:
            proc=subprocess.Popen(
                cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                env=env,start_new_session=True,
            )
        except Exception:
            stream.close()
            with _JOB_LOCK:
                if _CURRENT_JOB["panel"] is self:
                    _CURRENT_JOB["panel"]=None
            raise
        self.proc=proc
        self.operation=operation
        self.stop.disabled=False;self.train.disabled=True;self.sample.disabled=True
        self.progress.value=0
        self.progress.bar_style=""
        self.stage.value=f"<b>Status:</b> {operation.capitalize()} started (PID {proc.pid})"
        self.eta.value="<b>ETA:</b> Calibrating…"
        self.log.value="Launching process…"
        self.thread=threading.Thread(
            target=self._monitor,args=(proc,stream,run_dir,logpath,operation,generated_path),
            daemon=True,
        )
        self.thread.start()

    def _stop(self,_):
        p=self.proc
        if p is None or p.poll() is not None:return
        try:
            os.killpg(p.pid,signal.SIGTERM)
            self.stage.value="<b>Status:</b> Stop signal sent; waiting for process exit…"
        except ProcessLookupError:
            pass

    def _monitor(self,proc,stream,run_dir,logpath,operation,generated_path):
        start=time.monotonic()
        last_plot=-1
        try:
            while proc.poll() is None:
                self._update_progress(run_dir,logpath,operation,start)
                if operation=="training":
                    paths=list((run_dir/"trials").glob("trial_*/metrics.json"))
                    if len(paths)!=last_plot and paths:
                        last_plot=len(paths)
                        self.chart.value=plot_training(run_dir,self.model)
                time.sleep(1.0)
            code=proc.wait()
            self._update_progress(run_dir,logpath,operation,start)
            if code==0:
                self.progress.value=100
                self.progress.bar_style="success"
                self.eta.value=f"<b>Elapsed:</b> {duration(time.monotonic()-start)}"
                if operation=="training":
                    self.stage.value="<b>Status:</b> Training completed and checkpoint exported ✓"
                    self.refresh_models()
                    self._show_saved_plot()
                else:
                    self.stage.value="<b>Status:</b> Synthetic file exported ✓"
                    qc_manifest=generated_path.with_suffix(".manifest.json")
                    qc=json.loads(qc_manifest.read_text()) if qc_manifest.exists() else {}
                    rule_compliance=qc.get("screening_rule_compliance_share")
                    qc_line=(f"<br><b>Illustrative screening-rule compliance:</b> "
                             f"{rule_compliance*100:.1f}% of generated rows"
                             if rule_compliance is not None else "")
                    self.sample_status.value=f"<b>Saved:</b> {generated_path}{qc_line}"
                    try:
                        preview=pd.read_csv(generated_path,nrows=5)
                        self.example.value=("<h5>Preview of generated data (first five rows)</h5>"
                                            +preview.to_html(index=False,escape=True,
                                                             classes="table table-sm"))
                    except Exception as ex:
                        self.example.value=f"File saved but preview failed: {ex}"
            else:
                self.progress.bar_style="danger"
                self.stage.value=f"<b>Status:</b> Process ended with exit code {code}; read the log below."
                self.eta.value=f"<b>Elapsed:</b> {duration(time.monotonic()-start)}"
        except Exception as ex:
            self.progress.bar_style="danger"
            self.stage.value=f"<b>Monitor error:</b> {type(ex).__name__}: {ex}"
        finally:
            stream.close()
            self.proc=None;self.operation=None
            with _JOB_LOCK:
                if _CURRENT_JOB["panel"] is self:
                    _CURRENT_JOB["panel"]=None
            self.train.disabled=False;self.stop.disabled=True
            self.sample.disabled=not bool(self.models.value)
            self.log.value=safe_tail(logpath,chars=3000)

    def _update_progress(self,run_dir,logpath,operation,start):
        tail=safe_tail(logpath,chars=2000)
        self.log.value=tail[-2000:] or "Waiting for output…"
        events=read_events(run_dir/(
            "progress.jsonl" if operation=="training" else "sample_progress.jsonl"))
        if operation=="sampling":
            samples=[e for e in events if e.get("kind")=="sample_progress"]
            if samples:
                item=samples[-1]
                self.progress.value=100*float(item["progress"])
                self.stage.value=(f"<b>Status:</b> Generated "
                                  f"{item['rows_done']:,}/{item['rows_total']:,} rows")
                self.eta.value=("<b>ETA:</b> ~"
                                +duration(item["estimated_remaining_sec"]))
            else:
                self.stage.value="<b>Status:</b> Loading exported generator…"
                self.eta.value="<b>ETA:</b> Calibrating…"
            return
        if not events:
            self.stage.value="<b>Status:</b> Preparing training process…"
            return

        ntrials=int(next((e.get("trials",1) for e in events if e["kind"]=="started"),1))
        done=[e for e in events if e["kind"] in ("trial_finished","trial_failed")]
        active=next((e for e in reversed(events)
                     if e["kind"] in ("trial_started","final_fit_started")),None)
        final_started=any(e["kind"]=="final_fit_started" for e in events)
        complete=any(e["kind"]=="completed" for e in events)
        stage_frac=None
        stage_elapsed=None
        stage_name="Preparing model…"

        if active:
            stage_elapsed=time.monotonic()-float(active["monotonic_sec"])
            if active["kind"]=="final_fit_started":
                stage_name="Final refit on all development rows"
            else:
                stage_name=f"Optuna trial {active['trial']+1}/{ntrials}"
            params=active.get("params",{})
            if self.model=="tabddpm":
                # Event contains actual optimiser step / total, not guesswork.
                steps=[e for e in events
                       if e["kind"]=="train_step"
                       and e["monotonic_sec"] >= active["monotonic_sec"]]
                if steps:stage_frac=float(steps[-1]["progress"])
            else:
                if self.model in ("ctgan","tvae"):
                    pattern=r"(\d{1,3})%\|"
                    # Latest tqdm epoch-percentage (robust to carriage returns).
                    matches=re.findall(pattern,tail)
                    if matches:
                        stage_frac=min(1.0,int(matches[-1])/100)
                else:
                    matches=re.findall(r"Epoch\s+(\d+)\s*/\s*(\d+)",tail)
                    if matches:
                        k,t=matches[-1]
                        if int(t)>0:stage_frac=min(1.,int(k)/int(t))

        if complete:
            overall=100.0
            stage_name="Training complete"
        elif final_started:
            if any(e["kind"]=="final_fit_finished" for e in events):
                final_samples=[e for e in events
                               if e["kind"]=="generator_sample_step"
                               and e["monotonic_sec"]>=active["monotonic_sec"]]
                if final_samples:
                    sample_event=final_samples[-1]
                    overall=96.0+4.0*float(sample_event["progress"])
                    stage_name=(f"Initial synthetic CSV: {sample_event['rows_done']:,}/"
                                f"{sample_event['rows_total']:,} rows")
                    estimate=float(sample_event["estimated_remaining_sec"])
                else:
                    overall=96.0
                    stage_name="Saving / sampling final generator"
            else:
                overall=72.0+24.0*(stage_frac or 0.0)
        else:
            already=len(done)
            current=max(0,1 if active and active["kind"]=="trial_started" else 0)
            frac=(stage_frac or 0.0) if current else 0.0
            overall=72.0*min(1.0,(already+frac)/max(ntrials,1))
            if any(e["kind"]=="hpo_finished" for e in events):
                overall=72.0
                stage_name="Selecting best parameters"

        self.progress.value=max(0,min(100,overall))
        self.stage.value=f"<b>Status:</b> {stage_name} — {overall:.1f}% (approx.)"
        estimate=None
        if stage_frac and stage_frac>0.05 and stage_elapsed is not None:
            estimate=stage_elapsed*(1-stage_frac)/stage_frac
        durations=[float(e["elapsed_sec"]) for e in done
                   if e.get("elapsed_sec") is not None]
        if not final_started:
            future=max(0,ntrials-len(done)-1)
            if durations:
                estimate=(estimate or 0)+future*median(durations)
        if estimate is None:
            self.eta.value=(f"<b>Elapsed:</b> {duration(time.monotonic()-start)}"
                            " · <b>ETA:</b> Calibrating…")
        else:
            scope="current fit + remaining HPO" if not final_started else "final refit"
            self.eta.value=f"<b>ETA ({scope}):</b> ~{duration(estimate)}"


def model_panel(name:str):
    """Build and display the standalone modelling chapter widgets."""
    panel=ModellingPanel(name)
    return panel.display()
