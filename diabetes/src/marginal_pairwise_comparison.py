#!/usr/bin/env python3
"""Every-run synthetic tabular comparison: marginals and pairwise dependence.

No outcome-task evaluation, TSTR or TEST-file access. The default CVD
reference is real TRAIN + real TUNE, both used to fit final generators.
The notebook/catalog can include all saved generator families, final-fit
replicates, previews and additional ad-hoc CSVs; smoke-only and raw-row
bootstrap data remain opt-in.

General-purpose functions do not require CVD column names or schema.
Metrics are computed on original data types with no post hoc repairs.

Reference formulas:
- Numeric: KS, normalized Wasserstein W_1 / max(real IQR, 1)
- Categorical: total variation (TV), Jensen-Shannon distance
- Numeric–numeric: Spearman rank correlation
- Categorical–categorical: Cramer's V
- Numeric–categorical: correlation ratio eta (numeric ~ groups)
Different pairwise measures are not interchangeable, so separate
type-specific summary errors are retained in tables.

Command:
  python src/marginal_pairwise_comparison.py --campaign
  python src/marginal_pairwise_comparison.py --all --include-previews
  python src/marginal_pairwise_comparison.py --help
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance, chi2_contingency

PROJECT=Path(__file__).resolve().parents[1]
SCHEMA_PATH=PROJECT/"data/processed/diabetes_v1/schema.json"
REAL_PATHS=(
    PROJECT/"data/processed/diabetes_v1/train.csv",
    PROJECT/"data/processed/diabetes_v1/tune.csv",
)
CAMPAIGN_ROOT=(PROJECT/"results/generators/diabetes_fidelity/research_20261125")
BENCH_ROOT=PROJECT/"results/generators/diabetes_fidelity"
SYNTH_ROOT=PROJECT/"data/synthetic/diabetes_v1"
DEFAULT_REPORT=PROJECT/"results/comparisons/diabetes_fidelity"

MODELS=(
    "gaussian_copula","chow_liu","mixed_gmm","independent_marginals",
    "ctgan","tvae","tabddpm","ganblrpp","ganblrpp_calibrated",
    "row_bootstrap",
)
LOGGER=logging.getLogger(__name__)


@dataclass(frozen=True)
class Entry:
    model:str
    experiment:str
    filepath:Path
    origin:str
    is_smoke:bool=False
    is_bootstrap:bool=False
    @property
    def key(self)->str:
        rel=str(self.filepath.resolve())
        digest=hashlib.sha256(rel.encode()).hexdigest()[:10]
        slug=re.sub(r"[^A-Za-z0-9_-]","_",self.experiment)[:62]
        return f"{self.model}__{slug}__{digest}"


def entry_for_file(file:Path)->Entry|None:
    """Classify a known generator artifact based on path, never filename alone."""
    file=file.expanduser().resolve()
    pieces=file.parts
    matched=[name for name in MODELS if name in pieces]
    if not matched:
        return None
    model=matched[-1]
    smoke="SMOKE_ONLY" in pieces or "smoke" in str(file).lower()
    if "diabetes_fidelity" in pieces:
        exp="diabetes_v1__"+file.parent.parent.name
        origin="research_campaign"
    elif "publication_campaigns" in pieces:
        run=file.parent.parent.name
        campaign=pieces[pieces.index("publication_campaigns")+1]
        exp=f"{campaign}__{run}"
        origin="research_campaign"
    elif model=="ganblrpp_calibrated" and any(
        str(item).startswith("research_") for item in pieces
    ):
        # The patched model is a NEW, separately versioned research
        # variant, not part of the original eight-model frozen campaign.
        exp=next(item for item in pieces if str(item).startswith("research_"))
        origin="research_variant"
    elif "notebook_runs" in pieces:
        i=pieces.index("notebook_runs")
        run=pieces[i+2] if i+2<len(pieces) else "unknown"
        exp=f"notebook__{run}"
        origin="notebook_fit"
    elif "data" in pieces and "synthetic" in pieces:
        exp=f"ad_hoc__{file.stem}"
        origin="user_generated"
    else:
        exp="other_fit__"+file.parent.parent.name
        origin="other_fit"
    return Entry(model=model,experiment=exp,filepath=file,
                 origin=origin,is_smoke=smoke,
                 is_bootstrap=model=="row_bootstrap")


def discover(
    include_previews:bool=False,
    include_ad_hoc:bool=False,
    include_smoke:bool=False,
    include_bootstrap:bool=False,
    additional_paths:Iterable[str|Path]=(),
)->list[Entry]:
    """Discover every saved model output; exclude privacy-unsafe by default."""
    files=[]
    if BENCH_ROOT.is_dir():
        files.extend(BENCH_ROOT.glob("**/final/synthetic.csv"))
    if include_ad_hoc and SYNTH_ROOT.is_dir():
        files.extend(SYNTH_ROOT.glob("**/*.csv"))
    files.extend(Path(p).expanduser() for p in additional_paths)
    entries={}
    for file in files:
        if not file.is_file():
            LOGGER.warning("Missing supplied synthetic CSV: %s",file)
            continue
        entry=entry_for_file(file)
        if entry is None:
            # Explicit file inputs for non-CVD datasets may be arbitrary.
            if not any(Path(p).expanduser().resolve()==file.resolve()
                       for p in additional_paths):
                continue
            entry=Entry("custom",file.stem,file.resolve(),"explicit")
        if entry.is_smoke and not include_smoke:
            continue
        if entry.is_bootstrap and not include_bootstrap:
            continue
        if entry.origin not in ("research_campaign","research_variant") and not include_previews:
            continue
        entries[str(entry.filepath)]=entry
    return sorted(entries.values(),
                  key=lambda e:(e.model,e.origin,e.experiment,e.key))


def infer_columns(
    df:pd.DataFrame,schema_path:Path|None=SCHEMA_PATH,
    exclude_columns:Iterable[str]=("readmitted_30d",),
    category_overrides:Iterable[str]=(),
    numeric_overrides:Iterable[str]=(),
)->tuple[list[str],list[str]]:
    """Infer role from reference ONLY; categorical schema wins for coded fields."""
    excluded=set(exclude_columns)
    cats=set(category_overrides)
    nums=set(numeric_overrides)
    if cats&nums:
        raise ValueError(f"Conflicting role overrides {cats&nums}")
    if schema_path and schema_path.is_file():
        schema=json.loads(schema_path.read_text())
        cats.update(schema.get("categorical_columns",[]))
        nums.update(schema.get("numerical_columns",[]))
    continuous=[]
    categorical=[]
    for column in df.columns:
        if column in excluded:
            continue
        if column in cats:
            categorical.append(column)
        elif column in nums:
            continuous.append(column)
        elif pd.api.types.is_bool_dtype(df[column]):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(df[column]):
            valid=df[column].dropna()
            if valid.nunique()<=12 and (
                pd.api.types.is_integer_dtype(df[column])
                or valid.nunique()<=2
            ):
                categorical.append(column)
            else:
                continuous.append(column)
        else:
            categorical.append(column)
    return continuous,categorical


def load_reference(paths:Iterable[Path]=REAL_PATHS)->pd.DataFrame:
    paths=[Path(p).expanduser() for p in paths]
    if any(p.name=="test.csv" for p in paths):
        raise ValueError("Independent test.csv is sealed in this project.")
    frames=[pd.read_csv(p) for p in paths]
    ref=pd.concat(frames,ignore_index=True)
    if ref.columns.duplicated().any():
        raise ValueError("Duplicate reference column names are unsupported.")
    return ref


def aligned(reference:pd.DataFrame,synthetic:pd.DataFrame,
            columns:list[str])->tuple[pd.DataFrame,pd.DataFrame]:
    missing_ref=[x for x in columns if x not in reference.columns]
    missing_syn=[x for x in columns if x not in synthetic.columns]
    if missing_ref or missing_syn:
        raise ValueError(f"Incompatible variables: ref={missing_ref}, syn={missing_syn}")
    return reference[columns],synthetic[columns]


def numeric_arrays(a:pd.Series,b:pd.Series)->tuple[np.ndarray,np.ndarray]:
    a=pd.to_numeric(a,errors="coerce").to_numpy(dtype=float)
    b=pd.to_numeric(b,errors="coerce").to_numpy(dtype=float)
    return a[np.isfinite(a)],b[np.isfinite(b)]


def category_probs(a:pd.Series,b:pd.Series)->tuple[list[str],np.ndarray,np.ndarray]:
    real=_canonical_category(a)
    synthetic=_canonical_category(b)
    labels=sorted(set(real.unique())|set(synthetic.unique()))
    first=real.value_counts(normalize=True).reindex(labels,fill_value=0).to_numpy(float)
    second=synthetic.value_counts(normalize=True).reindex(labels,fill_value=0).to_numpy(float)
    return labels,first,second


def marginals(reference:pd.DataFrame,synthetic:pd.DataFrame,
              numerical:list[str],categorical:list[str])->pd.DataFrame:
    """Full-loaded-row marginal diagnostics; no smoothing of synthetic values."""
    records=[]
    for name in numerical:
        x,y=numeric_arrays(reference[name],synthetic[name])
        if not len(x) or not len(y):
            records.append({"column":name,"role":"numerical",
                            "error":"no finite numeric observations"})
            continue
        iqr=float(np.subtract(*np.quantile(x,[.75,.25])))
        denom=max(abs(iqr),1.0)
        ks=float(ks_2samp(x,y,method="asymp").statistic)
        records.append({
            "column":name,"role":"numerical","real_n":len(x),"synthetic_n":len(y),
            "ks_statistic":ks,
            "wasserstein_1":float(wasserstein_distance(x,y)),
            "wasserstein_over_IQR":float(wasserstein_distance(x,y)/denom),
            "mean_real":float(np.mean(x)),"mean_synthetic":float(np.mean(y)),
            "median_real":float(np.median(x)),"median_synthetic":float(np.median(y)),
            "std_real":float(np.std(x,ddof=1)),
            "std_synthetic":float(np.std(y,ddof=1)),
            "missing_fraction_real":float(reference[name].isna().mean()),
            "missing_fraction_synthetic":float(synthetic[name].isna().mean()),
        })
    for name in categorical:
        levels,p,q=category_probs(reference[name],synthetic[name])
        tv=float(.5*np.abs(p-q).sum())
        js=float(jensenshannon(p,q,base=2))
        records.append({
            "column":name,"role":"categorical",
            "real_n":len(reference),"synthetic_n":len(synthetic),
            "total_variation":tv,"js_distance":js,
            "n_real_categories":int((p>0).sum()),
            "n_synthetic_categories":int((q>0).sum()),
            "n_extra_categories":int(((p==0)&(q>0)).sum()),
            "n_missing_categories":int(((p>0)&(q==0)).sum()),
            "missing_fraction_real":float(reference[name].isna().mean()),
            "missing_fraction_synthetic":float(synthetic[name].isna().mean()),
        })
    return pd.DataFrame(records)


def sample_for_pairwise(df:pd.DataFrame,max_rows:int=15000,
                        seed:int=42)->pd.DataFrame:
    if max_rows<10:raise ValueError("max_rows must be >= 10")
    if len(df)<=max_rows:return df.copy()
    return df.sample(n=max_rows,random_state=seed).copy()


def _canonical_category(values:pd.Series)->pd.Series:
    """Make category 1 and 1.0 equivalent when they represent the same code."""
    series=values.astype("object")
    out=[]
    for v in series:
        if pd.isna(v):
            out.append("<MISSING>")
        elif isinstance(v,(int,float,np.integer,np.floating)):
            if np.isfinite(v) and float(v).is_integer():
                out.append(str(int(v)))
            else:
                out.append(str(v))
        else:
            out.append(str(v))
    return pd.Series(out,index=values.index,dtype="string")


def cramers_v(frame:pd.DataFrame,col1:str,col2:str)->float:
    first=_canonical_category(frame[col1])
    second=_canonical_category(frame[col2])
    cross=pd.crosstab(first,second)
    if min(cross.shape)<2:return float("nan")
    if cross.to_numpy().sum()<3:return float("nan")
    try:
        chi2=chi2_contingency(cross,correction=False)[0]
    except ValueError:
        return float("nan")
    return float(np.sqrt(max(0,chi2/(
        cross.values.sum()*(min(cross.shape)-1)
    ))))


def eta_numerical_given_category(
    frame:pd.DataFrame,num:str,cat:str,
)->float:
    """Correlation ratio η=√(SS_between / SS_total), nonnegative."""
    x=pd.to_numeric(frame[num],errors="coerce").to_numpy(dtype=float)
    group=_canonical_category(frame[cat])
    good=np.isfinite(x)&group.notna().to_numpy()
    if good.sum()<3:
        return float("nan")
    x=x[good]
    values=group.to_numpy()[good]
    mean=float(x.mean())
    total=float(((x-mean)**2).sum())
    if total<=0:return float("nan")
    between=0.
    for level in np.unique(values):
        part=x[values==level]
        if len(part):
            between+=len(part)*(float(part.mean())-mean)**2
    return float(np.sqrt(np.clip(between/total,0,1)))


def pairwise(
    reference:pd.DataFrame,synthetic:pd.DataFrame,
    numerical:list[str],categorical:list[str],
    max_rows:int=15000,seed:int=42,
)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Pairwise association metrics per pair plus real/syn matrices.

    Spearman: signed [-1,1].
    Cramer's V: unsigned [0,1].
    Correlation ratio eta: unsigned [0,1].
    Their numerical values are not mathematically equivalent; do not form
    an unqualified average across types.
    """
    cols=[*numerical,*categorical]
    real=sample_for_pairwise(reference[cols],max_rows=max_rows,seed=seed)
    synth=sample_for_pairwise(synthetic[cols],max_rows=max_rows,seed=seed+1)
    mreal=pd.DataFrame(np.eye(len(cols)),index=cols,columns=cols,dtype=float)
    msyn=pd.DataFrame(np.eye(len(cols)),index=cols,columns=cols,dtype=float)
    records=[]
    for i,col1 in enumerate(cols):
        for col2 in cols[i+1:]:
            if col1 in numerical and col2 in numerical:
                kind="numerical–numerical"
                a=pd.to_numeric(real[col1],errors="coerce").replace(
                    [np.inf,-np.inf],np.nan)
                b=pd.to_numeric(real[col2],errors="coerce").replace(
                    [np.inf,-np.inf],np.nan)
                sr=float(a.corr(b,method="spearman"))
                a=pd.to_numeric(synth[col1],errors="coerce").replace(
                    [np.inf,-np.inf],np.nan)
                b=pd.to_numeric(synth[col2],errors="coerce").replace(
                    [np.inf,-np.inf],np.nan)
                ss=float(a.corr(b,method="spearman"))
                estimator="Spearman rho (signed)"
            elif col1 in categorical and col2 in categorical:
                kind="categorical–categorical"
                sr=cramers_v(real,col1,col2)
                ss=cramers_v(synth,col1,col2)
                estimator="Cramer's V (unsigned)"
            else:
                kind="numerical–categorical"
                num=col1 if col1 in numerical else col2
                cat=col2 if col1 in numerical else col1
                sr=eta_numerical_given_category(real,num,cat)
                ss=eta_numerical_given_category(synth,num,cat)
                estimator="Correlation ratio eta (unsigned)"
            difference=ss-sr
            absolute=abs(difference)
            mreal.loc[col1,col2]=mreal.loc[col2,col1]=sr
            msyn.loc[col1,col2]=msyn.loc[col2,col1]=ss
            records.append({
                "variable_1":col1,
                "variable_2":col2,
                "pair_type":kind,
                "estimator":estimator,
                "real_association":sr,
                "synthetic_association":ss,
                "signed_difference":difference,
                "absolute_difference":absolute,
                "real_pairwise_rows":len(real),
                "synthetic_pairwise_rows":len(synth),
            })
    return pd.DataFrame(records),mreal,msyn


def plot_marginal(
    reference:pd.DataFrame,synthetic:pd.DataFrame,
    column:str,role:str,destination:Path,
    max_categories:int=18,
)->None:
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    fig.suptitle(column+" — marginal distribution",fontsize=12)
    if role=="numerical":
        x,y=numeric_arrays(reference[column],synthetic[column])
        if not len(x) or not len(y):
            raise ValueError(f"No valid numeric observations: {column}")
        p01,p99=np.quantile(x,[.005,.995])
        low=min(float(p01),float(np.quantile(y,.005)))
        high=max(float(p99),float(np.quantile(y,.995)))
        if low==high:low-=1;high+=1
        # Robust plotting bounds only; metrics use ALL finite observations.
        real_view=x[(x>=low)&(x<=high)]
        syn_view=y[(y>=low)&(y<=high)]
        bins=min(55,max(15,int(np.sqrt(min(len(real_view),len(syn_view)))/2)))
        axes[0].hist(real_view,bins=bins,range=(low,high),density=True,
                     alpha=.48,label="Real",color="#176a94")
        axes[0].hist(syn_view,bins=bins,range=(low,high),density=True,
                     alpha=.48,label="Synthetic",color="#d0783c")
        axes[0].set(xlabel=column,ylabel="Density",title="Histogram (central 99%)")
        for values,label,color in ((x,"Real","#176a94"),(y,"Synthetic","#d0783c")):
            sorted_x=np.sort(values)
            axes[1].plot(sorted_x,np.arange(1,len(sorted_x)+1)/len(sorted_x),
                         linewidth=1.4,label=label,color=color)
        axes[1].set_xlim(low,high)
        axes[1].set(xlabel=column,ylabel="Cumulative probability",
                    title="ECDF (central 99%)")
        axes[1].set_ylim(0,1.01)
        for ax in axes:ax.legend(fontsize=9);ax.grid(alpha=.18)
    else:
        labels,p,q=category_probs(reference[column],synthetic[column])
        # Compare dominant categories plus pooled "other"; preserve
        # excluded category mass exactly without renormalising.
        idx=np.argsort(p)[::-1]
        keep=idx[:max_categories]
        extra=idx[max_categories:]
        display_labels=[labels[i] for i in keep]
        rp=p[keep]
        sp=q[keep]
        if len(extra):
            display_labels.append("<OTHER>")
            rp=np.append(rp,p[extra].sum())
            sp=np.append(sp,q[extra].sum())
        positions=np.arange(len(display_labels))
        axes[0].bar(positions-.2,rp,width=.4,label="Real",color="#176a94")
        axes[0].bar(positions+.2,sp,width=.4,label="Synthetic",color="#d0783c")
        axes[0].set_xticks(positions,display_labels,rotation=40,ha="right")
        axes[0].set(ylabel="Proportion",title="Categorical frequencies")
        axes[1].bar(positions,sp-rp,color="#6e8290")
        axes[1].axhline(0,color="#222222",linewidth=.8)
        axes[1].set_xticks(positions,display_labels,rotation=40,ha="right")
        axes[1].set(ylabel="Synthetic − real",title="Category proportion error")
        for ax in axes:ax.grid(axis="y",alpha=.18)
        axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(destination,dpi=120,bbox_inches="tight")
    plt.close(fig)


def plot_dependency_matrices(
    real:pd.DataFrame,synthetic:pd.DataFrame,root:Path,
)->None:
    root.mkdir(parents=True,exist_ok=True)
    cols=real.columns.tolist()
    difference=synthetic-real
    maxdiff=max(.03,float(np.nanmax(np.abs(difference.to_numpy()))))
    series=[
        (real,"pairwise_real.png","Real — signed ρ / unsigned V, η",(-1,1),"coolwarm"),
        (synthetic,"pairwise_synthetic.png",
         "Synthetic — signed ρ / unsigned V, η",(-1,1),"coolwarm"),
        (difference.abs(),"pairwise_absolute_difference.png",
         "Absolute real−synthetic difference", (0,maxdiff),"magma"),
    ]
    for matrix,name,title,limit,cmap in series:
        fig,ax=plt.subplots(figsize=(max(8,len(cols)*.55+2),
                                      max(6,len(cols)*.47+1)))
        img=ax.imshow(matrix.to_numpy(),cmap=cmap,
                      vmin=limit[0],vmax=limit[1])
        ax.set_xticks(range(len(cols)),labels=cols,rotation=48,ha="right")
        ax.set_yticks(range(len(cols)),labels=cols)
        ax.set_title(title)
        for i in range(len(cols)):
            for j in range(len(cols)):
                val=matrix.iloc[i,j]
                if np.isfinite(val) and len(cols)<=16:
                    ax.text(j,i,f"{val:.2f}",fontsize=7,ha="center",
                            va="center",color="black" if name!="pairwise_absolute_difference"
                            else ("white" if val>maxdiff*.58 else "black"))
        fig.colorbar(img,ax=ax,shrink=.8)
        fig.text(.5,.012,
          "NN: Spearman ρ (signed); CC: Cramér's V; NC: correlation ratio η. "
          "Do not interpret mixed measures as one common correlation scale.",
          ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.03,1,1))
        fig.savefig(root/name,dpi=125,bbox_inches="tight")
        plt.close(fig)


def evaluate_entry(
    entry:Entry,reference:pd.DataFrame,
    numerical:list[str],categorical:list[str],
    output_root:Path=DEFAULT_REPORT,
    max_pair_rows:int=15000,
    save_plots:bool=True,
)->dict:
    columns=[*numerical,*categorical]
    syn=pd.read_csv(entry.filepath)
    r,s=aligned(reference,syn,columns)
    path=output_root/"runs"/entry.key
    path.mkdir(parents=True,exist_ok=True)

    marginal=marginals(r,s,numerical,categorical)
    association,heat_real,heat_synth=pairwise(
        r,s,numerical,categorical,max_rows=max_pair_rows,
    )
    marginal.to_csv(path/"marginals.csv",index=False)
    association.to_csv(path/"pairwise_metrics.csv",index=False)
    heat_real.to_csv(path/"pairwise_real.csv")
    heat_synth.to_csv(path/"pairwise_synthetic.csv")
    (heat_synth-heat_real).abs().to_csv(path/"pairwise_absolute_error.csv")
    if save_plots:
        plot_dependency_matrices(heat_real,heat_synth,path)
        for row in marginal.itertuples():
            plot_marginal(r,s,row.column,row.role,
                          path/"marginal_plots"/f"{row.column}.png")

    stats={}
    for type_name,key in [
        ("numerical–numerical","nn_spearman_MAE"),
        ("categorical–categorical","cc_cramersV_MAE"),
        ("numerical–categorical","nc_eta_MAE"),
    ]:
        values=association.loc[
            association.pair_type==type_name,"absolute_difference"].dropna()
        stats[key]=float(values.mean()) if len(values) else None
        stats[key.replace("_MAE","_MAX")]=float(values.max()) if len(values) else None

    numeric=marginal[marginal.role=="numerical"]
    categorical_rows=marginal[marginal.role=="categorical"]
    result={
        "run_key":entry.key,
        "model":entry.model,
        "experiment":entry.experiment,
        "origin":entry.origin,
        "synthetic_csv":str(entry.filepath),
        "run_directory":str(path),
        "real_n":len(r),"synthetic_n":len(s),
        "variables":columns,
        "n_numeric":len(numerical),"n_categorical":len(categorical),
        "numeric_w1_iqr_mean":float(numeric["wasserstein_over_IQR"].mean()) if len(numeric) else None,
        "numeric_ks_mean":float(numeric["ks_statistic"].mean()) if len(numeric) else None,
        "categorical_TV_mean":float(categorical_rows["total_variation"].mean()) if len(categorical_rows) else None,
        "categorical_JS_mean":float(categorical_rows["js_distance"].mean()) if len(categorical_rows) else None,
        "is_smoke":entry.is_smoke,
        "is_bootstrap":entry.is_bootstrap,
        "is_research_campaign":entry.origin in ("research_campaign","research_variant"),
        "any_missing_in_synthetic":bool(s.isna().any().any()),
        **stats,
    }
    (path/"result.json").write_text(json.dumps(result,indent=2,default=str)+"\n")
    if save_plots:
        link=lambda name:html.escape(name,quote=True)
        mlinks="".join(
            f'<li><a href="marginal_plots/{link(c)}.png">{html.escape(c)}</a> '
            f'<img loading="lazy" width="790" src="marginal_plots/{link(c)}.png"></li>'
            for c in columns
        )
        met_table=marginal[[
            "column","role","ks_statistic","wasserstein_over_IQR",
            "total_variation","js_distance"
        ]].round(4).to_html(index=False)
        pairs_table=association.sort_values(
            "absolute_difference",ascending=False
        ).head(25)[[
            "variable_1","variable_2","pair_type","real_association",
            "synthetic_association","absolute_difference"
        ]].round(4).to_html(index=False)
        html_body=f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(entry.key)}</title><style>
body{{font:15px/1.5 Arial,sans-serif;max-width:1150px;margin:30px auto;
padding:0 20px;color:#1f2937}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border:1px solid #cbd5e1;padding:7px}}th{{background:#edf2f7}}
img{{max-width:100%;display:block;margin:14px 0}}
section{{border-top:1px solid #dbe4ec;margin:20px 0;padding:15px 0}}
</style></head><body>
<h1>{html.escape(entry.model)} / {html.escape(entry.experiment)}</h1>
<p>Reference: real TRAIN+TUNE (development only). Synthetic: {len(s):,} rows.
Outcome-task assessment intentionally excluded.
Note: pairwise measures are different statistics by pair type.</p>
<p><a href="marginals.csv">Marginal metrics CSV</a> ·
<a href="pairwise_metrics.csv">Pairwise metrics CSV</a></p>
<h2>Marginal metrics</h2>{met_table}
<h2>Marginal plots</h2><ol>{mlinks}</ol>
<h2>Pairwise-dependence matrices</h2>
<img src="pairwise_real.png"><img src="pairwise_synthetic.png">
<img src="pairwise_absolute_difference.png">
<h2>Largest pairwise discrepancies</h2>{pairs_table}
</body></html>"""
        (path/"report.html").write_text(html_body)
    return result


def run_batch(
    entries:list[Entry],
    reference:pd.DataFrame,
    numerical:list[str],
    categorical:list[str],
    output:Path=DEFAULT_REPORT,
    max_pair_rows:int=15000,
    save_plots:bool=True,
    progress=None,
)->pd.DataFrame:
    output.mkdir(parents=True,exist_ok=True)
    catalog=[]
    errors=[]
    for i,entry in enumerate(entries,1):
        print(f"[{i}/{len(entries)}] {entry.model} — {entry.experiment} "
              f"({entry.origin})",flush=True)
        try:
            record=evaluate_entry(
                entry,reference,numerical,categorical,
                output,max_pair_rows,save_plots,
            )
            catalog.append(record)
        except Exception as exc:
            errors.append({
                "model":entry.model,"experiment":entry.experiment,
                "csv":str(entry.filepath),
                "error_type":type(exc).__name__,"error":str(exc),
            })
            LOGGER.exception("Failed comparing %s",entry.filepath)
        if progress is not None:
            progress(i,len(entries),entry,len(errors))
    (output/"errors.json").write_text(json.dumps(errors,indent=2)+"\n")
    result=pd.DataFrame(catalog)
    if not result.empty:
        safe=result.drop(columns=["variables"])
        safe.to_csv(output/"all_runs_metrics.csv",index=False)
        numeric=["numeric_w1_iqr_mean","numeric_ks_mean",
                 "categorical_TV_mean","categorical_JS_mean",
                 "nn_spearman_MAE","cc_cramersV_MAE","nc_eta_MAE"]
        # NEVER aggregate smoke/preview/ad-hoc samples into the research
        # campaign's primary model summary: differing fit sizes make their
        # fidelity numbers inappropriate for a model-level comparison.
        research=result.loc[result.is_research_campaign]
        aggregate=research.groupby("model",as_index=False).agg(
            datasets_compared=("run_key","count"),
            research_fits=("is_research_campaign","sum"),
            **{key:(key,"mean") for key in numeric},
        )
        aggregate.to_csv(output/"model_summary.csv",index=False)
        # A separate grouped table retains all generated data provenance.
        by_origin=result.groupby(["model","origin"],as_index=False).agg(
            datasets_compared=("run_key","count"),
            **{key:(key,"mean") for key in numeric},
        )
        by_origin.to_csv(output/"model_by_run_type_summary.csv",index=False)
        links=[]
        for _,record in result.iterrows():
            rel=Path(record["run_directory"]).relative_to(output)/"report.html"
            links.append(
                f'<tr><td>{html.escape(record["model"])}</td>'
                f'<td>{html.escape(record["experiment"])}</td>'
                f'<td>{int(record["synthetic_n"]):,}</td>'
                f'<td>{record["numeric_w1_iqr_mean"]:.4f}</td>'
                f'<td>{record["categorical_TV_mean"]:.4f}</td>'
                f'<td>{record["nn_spearman_MAE"]:.4f}</td>'
                f'<td><a href="{html.escape(str(rel))}">View plots & metrics</a></td></tr>'
            )
        body="""<!doctype html><html><head><meta charset="utf-8">
<title>All synthetic-data marginal and pairwise comparisons</title>
<style>body{font:15px/1.5 Arial,sans-serif;max-width:1200px;margin:32px auto;
color:#263341}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccd7e1;padding:8px}th{background:#ecf3f7}
tr:nth-child(even){background:#f7fafb}</style></head><body>
<h1>Every synthetic generator — marginals and pairwise dependence</h1>
<p>Real reference: TRAIN+TUNE development only. Independent real TEST sealed.
Outcome-specific, privacy and decision evaluation not performed here.
Numerical variables: KS, W1/IQR. Categorical: TV, JS. Pairwise:
Spearman, Cramér's V and η, reported separately by variable pair type.</p>
<p><a href="all_runs_metrics.csv">Every run (CSV)</a> ·
<a href="model_summary.csv">Model aggregation (CSV)</a> ·
<a href="errors.json">Skipped/error records (JSON)</a></p>
<table><tr><th>Model</th><th>Experiment</th><th>Rows</th>
<th>Mean W1/IQR</th><th>Mean TV</th><th>Mean |Δρ|</th><th>Report</th></tr>"""
        body+="".join(links)+"</table></body></html>"
        (output/"index.html").write_text(body)
    return result


def make_parser():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--campaign",action="store_true",
                      help="Evaluate all 22 final research-campaign synthetic datasets.")
    mode.add_argument("--all",action="store_true",
                      help="Discover all eligible generator CSVs, including older fits.")
    p.add_argument("--include-previews",action="store_true",
                   help="Include older notebook fit outputs, not only research campaign.")
    p.add_argument("--include-ad-hoc",action="store_true",
                   help="Include ad-hoc user-generated CSVs from data/synthetic.")
    p.add_argument("--include-smoke",action="store_true",
                   help="Include tiny smoke-only engineering test data.")
    p.add_argument("--include-bootstrap",action="store_true",
                   help="Privacy-unsafe: include copied-real bootstrap records.")
    p.add_argument("--synthetic",action="append",default=[],
                   help="Additional synthetic CSV path; may be repeated.")
    p.add_argument("--reference",action="append",default=[],
                   help="Real reference CSV path; may be repeated.")
    p.add_argument("--schema",type=Path,default=SCHEMA_PATH,
                   help="JSON schema for categorical/numeric roles; omit if unknown.")
    p.add_argument("--exclude",action="append",default=["cardio"],
                   help="Column to exclude (target-task analyses deferred).")
    p.add_argument("--pair-rows",type=int,default=15000)
    p.add_argument("--output",type=Path,default=DEFAULT_REPORT)
    p.add_argument("--metrics-only",action="store_true",
                   help="Skip figure generation for quick metric tests.")
    return p


if __name__=="__main__":
    parser=make_parser()
    args=parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    reference=load_reference(args.reference if args.reference else REAL_PATHS)
    num,cat=infer_columns(reference,args.schema,args.exclude)
    files=discover(
        include_previews=args.include_previews or args.all,
        include_ad_hoc=args.include_ad_hoc,
        include_smoke=args.include_smoke,
        include_bootstrap=args.include_bootstrap,
        additional_paths=args.synthetic,
    )
    if args.campaign:
        files=[x for x in files
               if x.origin in ("research_campaign","research_variant")]
    if not files:
        parser.error("No eligible synthetic CSV files found.")
    print("REAL_REF",len(reference),"rows",len(num),"numerical",
          len(cat),"categorical","TARGET_EXCLUDED",args.exclude,flush=True)
    print("SYNTHETIC_DATASETS",len(files),flush=True)
    report=run_batch(files,reference,num,cat,args.output,args.pair_rows,
                     save_plots=not args.metrics_only)
    print("COMPARED",len(report),"ERRORS",len(files)-len(report),
          "REPORT",args.output.resolve(),flush=True)
