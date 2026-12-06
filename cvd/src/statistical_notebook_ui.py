"""Interactive JupyterLab panels for classical statistical CVD generators.

Reuses the already-tested background subprocess and progress infrastructure
of notebook_modelling_ui, but adds:
  * CPU-only statistical training
  * real Optuna progress and meaningful no-HPO controls
  * EM iteration telemetry, timing and likelihood charts
  * Chow-Liu statistical dependency-tree visualisation
  * saved-model selection and arbitrary-size CSV generation
  * explicit opt-in privacy protection for the whole-row bootstrap

No independent real TEST observations are loaded by this module or its
training and sampling subprocesses. Reference data contain CVD STATUS labels,
not a prospective incident-risk event.

Python (eval_fw_paper) kernel. Launch:
    from statistical_notebook_ui import statistical_panel
    gaussian_panel = statistical_panel("gaussian_copula")
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from html import escape
from pathlib import Path
from statistics import median

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from notebook_modelling_ui import (
    ModellingPanel,
    MODEL_LABELS,MODEL_DESC,
    ROOT,BASE,SYNTH,
    duration,read_events,safe_tail,
)

STATISTICAL_MODELS={
    "gaussian_copula":{
        "name":"Gaussian Copula",
        "role":"Parametric dependence baseline",
        "description":"Fits univariate numerical families and a Gaussian copula. "
                      "Optuna selects candidate marginal distributions.",
        "optimisable":True,
    },
    "chow_liu":{
        "name":"Chow–Liu Tree",
        "role":"Statistical dependency-tree baseline",
        "description":"Fits a maximum-mutual-information spanning tree to train-fitted "
                      "numeric bins and categorical values, with smoothed conditional tables.",
        "optimisable":True,
    },
    "mixed_gmm":{
        "name":"Mixed Gaussian–Categorical Mixture",
        "role":"Joint finite-mixture baseline (EM)",
        "description":"Jointly fits numerical Gaussian and categorical multinomial "
                      "distributions with EM. Shows an EM likelihood trace and step-wise ETA.",
        "optimisable":True,
    },
    "independent_marginals":{
        "name":"Independent Empirical Marginals",
        "role":"Deliberately broken-dependence negative control",
        "description":"Resamples each column independently. Preserves marginals in expectation "
                      "but removes cross-column dependencies; no substantive HPO.",
        "optimisable":False,
    },
    "row_bootstrap":{
        "name":"Whole-Row Bootstrap — PRIVACY UNSAFE",
        "role":"Intentional record-memorisation stress test",
        "description":"Copies whole real development records with replacement. "
                      "Not privacy-preserving or publishable as anonymous microdata.",
        "optimisable":False,
    },
}

for _key,_cfg in STATISTICAL_MODELS.items():
    MODEL_LABELS[_key]=_cfg["name"]
    MODEL_DESC[_key]=_cfg["description"]


def _trial_values(folder:Path)->list[tuple[int,float]]:
    file=folder/"hpo_trials.json"
    if file.is_file():
        try:
            records=json.loads(file.read_text())
        except (OSError,json.JSONDecodeError):
            records=[]
    else:
        records=[]
        for path in sorted((folder/"trials").glob("trial_*/metrics.json")):
            try:
                record=json.loads(path.read_text())
                number=int(path.parent.name.split("_")[-1])
                records.append({"trial":number,"value":record.get("objective")})
            except (ValueError,OSError,json.JSONDecodeError):
                continue
    result=[]
    for record in records:
        try:
            score=float(record["value"])
            if np.isfinite(score):
                result.append((int(record["trial"]),score))
        except (KeyError,TypeError,ValueError):
            pass
    return result


def plot_statistical_training(folder:Path,name:str)->bytes:
    """Return a static notebook chart of HPO objective and fitted-model diagnostics.

    A single compatibility trial for parameter-free controls is NOT mislabelled
    as meaningful hyperparameter optimisation.
    """
    folder=Path(folder)
    model_dir=folder/"final"
    additional=("em_training_curve.csv" if name=="mixed_gmm"
                else "dependency_tree.json" if name=="chow_liu"
                else None)
    show_additional=bool(additional and (model_dir/additional).is_file())
    nplots=2 if show_additional else 1
    fig,axes=plt.subplots(1,nplots,
                          figsize=(12.5,4.2) if nplots==2 else (7.7,3.7))
    if nplots==1:
        axes=[axes]
    objective=axes[0]
    values=_trial_values(folder)
    if values:
        xx,yy=zip(*values)
        if STATISTICAL_MODELS[name]["optimisable"]:
            objective.plot(xx,yy,marker="o",linewidth=1.8,
                           color="#236c9b",markersize=5)
            objective.set_title("Optuna selection objective — lower is better")
        else:
            objective.scatter(xx,yy,color="#236c9b",s=54)
            objective.set_title("Single fixed-control score (no genuine HPO)")
        objective.set_xticks(list(xx))
        objective.set_xlabel("Candidate trial")
        objective.set_ylabel("Real-TUNE TSTR Brier + invalidity penalty")
        objective.grid(alpha=.17)
    else:
        objective.text(.5,.5,"Scores appear here as trials finish",
                       ha="center",va="center",transform=objective.transAxes)
        objective.set_title("Candidate model scores")
    if show_additional and name=="mixed_gmm":
        ax=axes[1]
        curve=pd.read_csv(model_dir/additional)
        if "log_likelihood" in curve and len(curve):
            ix=curve["em_iteration"]
            ax.plot(ix,curve["log_likelihood"],color="#9462a7",linewidth=2)
        ax.set_title("Final mixture fit — observed-data log likelihood")
        ax.set_xlabel("EM iteration")
        ax.set_ylabel("Log likelihood (not Brier score)")
        ax.grid(alpha=.17)
        final_diag=model_dir/"mixture_diagnostics.json"
        if final_diag.is_file():
            info=json.loads(final_diag.read_text())
            ax.text(.03,.03,"Converged: "+str(info.get("converged")),
                    transform=ax.transAxes,fontsize=9,va="bottom")
    elif show_additional and name=="chow_liu":
        ax=axes[1]
        import networkx as nx
        graph_data=json.loads((model_dir/additional).read_text())
        edges=graph_data.get("directed_tree_edges",[])
        if edges:
            network=nx.DiGraph()
            network.add_edges_from(edges)
            network.add_node(graph_data.get("root"))
            positions=nx.spring_layout(network,seed=42,iterations=65)
            nx.draw_networkx_nodes(network,positions,ax=ax,
                                   node_size=780,node_color="#a9d4e5")
            nx.draw_networkx_labels(network,positions,ax=ax,
                                    font_size=7,font_weight="normal")
            nx.draw_networkx_edges(network,positions,ax=ax,
                                   arrows=True,arrowsize=13,
                                   arrowstyle="-|>",width=1.5)
            ax.set_title("Fitted statistical dependency tree")
        else:
            ax.text(.5,.5,"Tree unavailable",ha="center",va="center",
                    transform=ax.transAxes)
        ax.axis("off")
    fig.tight_layout()
    buffer=io.BytesIO()
    fig.savefig(buffer,format="png",dpi=125,bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


class StatisticalPanel(ModellingPanel):
    """Statistical generator panel using the existing background job manager."""

    def __init__(self,model:str):
        if model not in STATISTICAL_MODELS:
            raise ValueError("Expected one of "+", ".join(STATISTICAL_MODELS))
        super().__init__(model)
        self.kind=STATISTICAL_MODELS[model]
        self.device.options=[("CPU (statistical models)","cpu")]
        self.device.value="cpu"
        self.device.disabled=True
        self.ntrials.value=4 if self.kind["optimisable"] else 1
        if not self.kind["optimisable"]:
            self.ntrials.disabled=True
            self.ntrials.description="Fixed trial:"

        self.methods_note=widgets.HTML(
            value=("<div><b>Role:</b> "+escape(self.kind["role"])
                   +"<br><b>Selection:</b> "+(
                        "Optuna optimisation on TRAIN, scoring against real TUNE."
                        if self.kind["optimisable"]
                        else "Parameter-free reference: one bookkeeping trial; no HPO."
                   )+"</div>")
        )
        self.info=widgets.HTML(value="")
        self.privacy_ack:widgets.Checkbox|None=None
        extra=[self.methods_note]
        if self.model=="row_bootstrap":
            self.privacy_ack=widgets.Checkbox(
                value=False,
                description="I acknowledge these are EXACT COPIES of development records; "
                            "I will only use them for local, authorised evaluation, never release them.",
                indent=False,
                layout=widgets.Layout(width="99%"),
            )
            self.privacy_ack.observe(self._ack_changed,names="value")
            warning=widgets.HTML(value=(
                "<p><strong>PRIVACY WARNING:</strong> The bootstrap checkpoint "
                "and generated rows contain exact real records. This is "
                "deliberate memorisation for an internal stress test, "
                "not synthetic anonymisation. Do not distribute its files.</p>"
            ))
            extra=[warning,self.privacy_ack,*extra]
            self.example.layout.display="none"

        old=list(self.root.children)
        # Insert warnings before chapter controls; metadata after model selection.
        old[1:1]=extra
        # The model selector is nested inside a HBox, not a direct VBox child.
        index=next(
            i for i,w in enumerate(old)
            if w is self.models or self.models in getattr(w,"children",())
        )
        old.insert(index+1,self.info)
        self.root.children=tuple(old)
        self.mode.observe(self._mode_changed,names="value")
        self.refresh_models()
        self._show_saved_plot()
        self._update_guard()

    def _mode_changed(self,change):
        if not self.kind["optimisable"]:
            return
        if change.get("new")=="research" and self.ntrials.value<16:
            self.ntrials.value=24
        elif change.get("new")=="preview" and self.ntrials.value>=16:
            self.ntrials.value=4

    def _ack_changed(self,change):
        self._update_guard()

    def _update_guard(self):
        authorised=(self.model!="row_bootstrap"
                    or (self.privacy_ack is not None and self.privacy_ack.value))
        self.train.disabled=(self.proc is not None or not authorised)
        self.sample.disabled=(self.proc is not None or not bool(self.models.value)
                              or not authorised)
        if self.model=="row_bootstrap" and not authorised:
            self.sample_status.value=(
                "<b>Locked:</b> Authorise the record-replay stress test "
                "explicitly before training or exporting data."
            )

    def _show_saved_plot(self):
        if not self.models.value:
            return
        folder=Path(self.models.value)
        try:
            self.chart.value=plot_statistical_training(folder,self.model)
        except Exception as ex:
            self.sample_status.value="Chart unavailable: "+escape(str(ex))
        if not hasattr(self,"info"):
            return  # super().__init__ invokes this before the extra UI is built.
        try:
            manifest=json.loads((folder/"final_manifest.json").read_text())
            warnings_list=[
                path.name for path in (folder/"final").glob("*WARNING*.txt")
            ]
            params=manifest.get("best_params",{})
            meta_text=(
                "<b>Selected checkpoint:</b> "+escape(folder.name)
                +"<br><b>Development rows:</b> "+
                str(manifest.get("n_development","?"))
                +"<br><b>Saved synthetic rows:</b> "+
                str(manifest.get("synthetic_n","?"))
                +"<br><b>Tuning objective:</b> "+
                str(round(float(manifest.get("best_tune_objective",float("nan"))),5))
                +" (selection only, not final test)"
                +"<br><b>Screening-rule compliance:</b> "+
                (f"{100*manifest['operational_screening_compliance_share']:.1f}%"
                 if "operational_screening_compliance_share" in manifest else "Not computed")
                +"<br><b>Selected parameters:</b> "+escape(str(params))
            )
            if warnings_list:
                meta_text+="<br><b>Saved warnings:</b> "+escape(
                    ", ".join(warnings_list)
                )
            self.info.value="<div>"+meta_text+"</div>"
        except Exception as ex:
            self.info.value="Could not load run metadata: "+escape(str(ex))

    def refresh_models(self):
        # The original base class discovers the same notebook_runs hierarchy.
        super().refresh_models()
        if hasattr(self,"privacy_ack"):
            self._update_guard()

    def _start_training(self,_):
        if self.proc is not None:
            return
        if self.model=="row_bootstrap" and (
            self.privacy_ack is None or not self.privacy_ack.value
        ):
            self.stage.value="<b>Refused:</b> Explicit privacy acknowledgement required."
            return
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run=BASE/self.model/f"{self.mode.value}_{stamp}"
        run.mkdir(parents=True,exist_ok=False)
        cmd=[
            sys.executable,"-u",str(ROOT/"src"/f"train_{self.model}.py"),
            "--out-dir",str(run),
            "--trials",str(self.ntrials.value if self.kind["optimisable"] else 1),
            "--seed",str(self.seed.value),
            "--device","cpu",
        ]
        if self.mode.value=="preview":
            cmd.append("--preview")
        if self.model=="row_bootstrap":
            cmd.append("--acknowledge-row-replay-risk")
        self._launch(cmd,run,operation="training")
        self._update_guard()

    def _start_sampling(self,_):
        if self.proc is not None or not self.models.value:
            return
        if self.model=="row_bootstrap" and (
            self.privacy_ack is None or not self.privacy_ack.value
        ):
            self.stage.value="<b>Refused:</b> Explicit privacy acknowledgement required."
            return
        count=int(self.count.value)
        if not 1<=count<=1_000_000:
            self.sample_status.value="Number of records must be 1–1,000,000."
            return
        path=Path(self.models.value)
        timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        target=SYNTH/self.model/f"{self.model}_{count}rows_{timestamp}.csv"
        job_dir=ROOT/"results/generators/cvd_v1/notebook_generation_jobs"/self.model/timestamp
        job_dir.mkdir(parents=True,exist_ok=True)
        cmd=[
            sys.executable,"-u",str(ROOT/"src"/"generate_cvd.py"),
            "--model",self.model,
            "--run-dir",str(path),
            "--n",str(count),
            "--batch-size",str(self.batch.value),
            "--seed",str(self.seed.value),
            "--device","cpu",
            "--output",str(target),
            "--progress-file",str(job_dir/"sample_progress.jsonl"),
        ]
        if self.model=="row_bootstrap":
            cmd.append("--acknowledge-row-replay-risk")
            self.example.value=""
        self.sample_status.value="<b>Generating</b> "+str(count)+" rows…"
        self._launch(cmd,job_dir,operation="sampling",generated_path=target)
        self._update_guard()

    def _monitor(self,*args,**kwargs):
        # After a successful fit, automatically select the newly exported
        # checkpoint so Generate uses the model the researcher just trained.
        run_dir=Path(args[2]) if len(args)>=3 else None
        operation=args[4] if len(args)>=5 else kwargs.get("operation")
        try:
            return super()._monitor(*args,**kwargs)
        finally:
            if operation=="training" and run_dir is not None:
                if (run_dir/"final_manifest.json").is_file():
                    self.refresh_models()
                    if str(run_dir) in [v for _,v in self.models.options]:
                        self.models.value=str(run_dir)
            if self.model=="row_bootstrap":
                self.example.value=""  # Never display copies of real participants.
            self._update_guard()

    def _update_progress(self,run_dir,logpath,operation,start):
        if operation=="sampling":
            return super()._update_progress(run_dir,logpath,operation,start)
        tail=safe_tail(logpath,chars=2400)
        self.log.value=tail[-2400:] or "Waiting for training output…"
        events=read_events(run_dir/"progress.jsonl")
        if not events:
            self.stage.value="<b>Status:</b> Preparing data and model…"
            self.eta.value="<b>ETA:</b> Calibrating…"
            return
        started=next((e for e in events if e["kind"]=="started"),None)
        ntrials=int(started.get("trials",1)) if started else 1
        ntrials=1 if not self.kind["optimisable"] else ntrials
        done=[e for e in events if e["kind"] in ("trial_finished","trial_failed")]
        final_started=next((e for e in events if e["kind"]=="final_fit_started"),None)
        final_finished=next((e for e in events if e["kind"]=="final_fit_finished"),None)
        finished=any(e["kind"]=="completed" for e in events)
        elapsed=time.monotonic()-start
        estimate=None
        stage_frac=0.
        name="Initialising…"
        if finished:
            progress=100.
            name="Training and export complete"
            estimate=0
        elif final_finished:
            progress=96.
            name="Sampling and saving the initial synthetic CSV"
        elif final_started:
            name="Final model fit on all TRAIN + TUNE rows"
            progress=75.
            model_steps=[e for e in events if e["kind"]=="model_step"
                         and e["monotonic_sec"]>=final_started["monotonic_sec"]]
            if model_steps:
                step=model_steps[-1]
                stage_frac=min(1.,step["step"]/max(1,step["total_steps"]))
                progress=75.+20.*stage_frac
                name+=(f" — EM {step['step']}/{step['total_steps']}")
                estimate=float(step.get("estimated_remaining_sec",0))
            else:
                durations=[float(e["elapsed_sec"]) for e in done
                           if e.get("elapsed_sec") is not None]
                if durations:
                    trainrows=5000 if self.mode.value=="preview" else 20000
                    # Training may scale non-linearly, so this is explicitly
                    # a rough extrapolation until progress telemetry exists.
                    estimated_fit=median(durations)*54723/trainrows
                    stage_elapsed=time.monotonic()-final_started["monotonic_sec"]
                    estimate=max(0.,estimated_fit-stage_elapsed)
        else:
            hpo_complete=any(e["kind"]=="hpo_finished" for e in events)
            active=next((e for e in reversed(events)
                         if e["kind"]=="trial_started"),None)
            progress=75.*min(len(done)/max(1,ntrials),1.)
            if hpo_complete:
                progress=75.
                name="Selecting best parameters"
            elif active:
                name=f"Optuna candidate {active['trial']+1}/{ntrials}"
                steps=[e for e in events if e["kind"]=="model_step"
                       and e["monotonic_sec"]>=active["monotonic_sec"]]
                if steps:
                    step=steps[-1]
                    stage_frac=min(1.,step["step"]/max(1,step["total_steps"]))
                    progress=75.*min((len(done)+stage_frac)/max(1,ntrials),1.)
                    name+=f" — EM {step['step']}/{step['total_steps']}"
                    estimate=float(step.get("estimated_remaining_sec",0))
            else:
                name=f"Completed {len(done)}/{ntrials} HPO candidates"
            observed=[float(e["elapsed_sec"]) for e in done
                      if e.get("elapsed_sec") is not None]
            remaining=max(0,ntrials-len(done)-(1 if active else 0))
            if observed:
                estimate=(estimate or 0)+remaining*median(observed)
                # Final fit has a different data size and may be nonlinear.
                # Its time is purposely excluded from ETA on this stage.
        self.progress.value=float(np.clip(progress,0.,100.))
        if not self.kind["optimisable"] and not final_started:
            name=name.replace("Optuna candidate","Fixed-control fit")
        self.stage.value=f"<b>Status:</b> {escape(name)} · {progress:.1f}% (approx.)"
        if estimate is None:
            self.eta.value=(f"<b>Elapsed:</b> {duration(elapsed)}"
                            " · <b>ETA:</b> Calibrating…")
        else:
            if final_started:
                scope="final model fit"
            elif final_finished:
                scope="initial synthetic sample"
            else:
                scope="remaining HPO trials only"
            self.eta.value=("<b>ETA ("+scope+"):</b> ~"
                            +duration(estimate)+" · <b>Elapsed:</b> "
                            +duration(elapsed))


def statistical_panel(name:str)->StatisticalPanel:
    panel=StatisticalPanel(name)
    display(panel.root)
    return panel
