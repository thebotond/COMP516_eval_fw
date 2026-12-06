"""Dataset-agnostic exploratory data analysis engine for the associated Jupyter notebook.

No model is fitted and no variables are assumed to exist. All results are
descriptive; exploratory associations must not be interpreted causally.
Unless MAX_LOAD_ROWS is specified, descriptive tables use the full loaded
dataset; expensive association/visualisation operations use a stated sample.

This module is embedded into the standalone notebook for portability. The
separate .py version is kept solely for versioning and automated testing.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display, Markdown
from scipy import stats

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 170,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "font.size": 10,
})
SUPPORTED_TYPES = {"numeric", "categorical", "datetime", "text", "identifier"}
NAME_ID = re.compile(r"(^id$|(?:^|_)(?:id|uuid|guid|identifier|record_id|person_id|patient_id)$)",re.I)
NAME_DATE = re.compile(r"date|datetime|timestamp|(?:^|_)time(?:$|_)",re.I)


@dataclass
class EDAConfig:
    path: str
    target: str | None = None
    time_column: str | None = None
    subgroup_columns: list[str] = field(default_factory=list)
    type_overrides: dict[str,str] = field(default_factory=dict)
    delimiter: str | None = None
    sheet_name: str | int = 0
    max_load_rows: int | None = None
    plot_sample_rows: int = 10000
    association_sample_rows: int = 12000
    max_numeric_plots: int = 12
    max_categorical_plots: int = 10
    max_association_columns: int = 16
    min_group_n: int = 30
    top_categories: int = 12
    random_seed: int = 42
    report_root: str | None = None
    export_files: bool = True
    auto_datetime: bool = True

    def __post_init__(self):
        if not self.path or not str(self.path).strip():
            raise ValueError("DATASET_PATH must be a local file path string.")
        if self.max_load_rows is not None and self.max_load_rows < 1:
            raise ValueError("max_load_rows must be positive or None.")
        for k in ("plot_sample_rows","association_sample_rows",
                  "max_numeric_plots","max_categorical_plots",
                  "max_association_columns","min_group_n","top_categories"):
            if getattr(self,k)<1:
                raise ValueError(f"{k} must be positive.")
        for key, value in self.type_overrides.items():
            if value not in SUPPORTED_TYPES:
                raise ValueError(f"Unknown type override {value!r} for {key!r}.")


@dataclass
class EDAContext:
    config: EDAConfig
    path: Path
    data: pd.DataFrame
    original_dtypes: dict[str,str]
    column_types: dict[str,str]
    output_dir: Path
    profile: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    tables: dict[str,pd.DataFrame] = field(default_factory=dict)
    figures: list[dict[str,str]] = field(default_factory=list)
    sampled_load: bool = False

    def cols(self,kind:str)->list[str]:
        return [c for c,t in self.column_types.items() if t==kind]
    def sample(self,limit:int,columns:list[str]|None=None,seed_add:int=0):
        cols=columns if columns is not None else list(self.data.columns)
        view=self.data[cols]
        if len(view)>limit:
            return view.sample(n=limit,random_state=self.config.random_seed+seed_add).copy()
        return view.copy()
    def save(self,figure,stem:str,description:str):
        if self.config.export_files:
            destination=self.output_dir/"figures"/f"{stem}.png"
            destination.parent.mkdir(parents=True,exist_ok=True)
            figure.savefig(destination,dpi=170,bbox_inches="tight",facecolor="white")
            self.figures.append({"name":stem,"caption":description,
                                 "relative_path":str(destination.relative_to(self.output_dir))})
        display(figure)
        plt.close(figure)
    def table(self,key:str,frame:pd.DataFrame,rows:int=25):
        self.tables[key]=frame.copy()
        if self.config.export_files:
            self.output_dir.joinpath("tables").mkdir(exist_ok=True,parents=True)
            frame.to_csv(self.output_dir/"tables"/f"{key}.csv",index=False)
        display(frame.head(rows))
    def note(self,message:str):
        self.notes.append(str(message))
        display(Markdown("> "+str(message)))


def read_tabular(cfg:EDAConfig)->tuple[Path,pd.DataFrame,bool]:
    """Load common safe tabular formats without executing serialized objects.

    Files need to be on the Jupyter server machine, not a browser client's
    local disk. Refuses pickle for untrusted-code safety.
    """
    path=Path(cfg.path).expanduser()
    if not path.is_absolute():
        path=(Path.cwd()/path)
    path=path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Remember: paths refer to the Jupyter server machine."
        )
    suffix=path.suffix.lower()
    n=cfg.max_load_rows
    path_str=path.name.lower()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message=".*mixed types.*",category=pd.errors.DtypeWarning)
        if suffix in {".csv",".tsv",".txt",".gz",".bz2",".xz",".zip"}:
            if suffix in {".gz",".bz2",".xz",".zip"}:
                bare=Path(path.stem).suffix.lower()
                default_sep="\t" if bare==".tsv" else None
            else:
                default_sep="\t" if suffix==".tsv" else None
            if cfg.delimiter is not None:
                sep=cfg.delimiter
            elif default_sep is not None:
                # .tsv may be a mislabelled whitespace- or comma-separated
                # file (the downloaded AML dataset is space-delimited).
                sep=default_sep
                if suffix==".tsv":
                    with path.open("rt",encoding="utf-8-sig",errors="replace") as src:
                        header=src.readline()
                    if "\t" not in header:
                        if header.count('" "')>=2:
                            sep=" "
                        elif header.count(",")>=2:
                            sep=","
                        elif header.count(";")>=2:
                            sep=";"
            else:
                sep=default_sep
                try:
                    import gzip,bz2,lzma,zipfile
                    op=gzip.open if suffix==".gz" else (
                        bz2.open if suffix==".bz2" else lzma.open if suffix==".xz" else open)
                    if suffix==".zip":
                        with zipfile.ZipFile(path) as archive:
                            candidates=[z for z in archive.namelist()
                                        if z.lower().endswith((".csv",".tsv",".txt"))]
                            if len(candidates)!=1:
                                raise ValueError(
                                    "ZIP must contain exactly one supported CSV/TSV/TXT table."
                                )
                            with archive.open(candidates[0]) as src:
                                head=src.read(32768).decode("utf-8-sig",errors="replace")
                            sep="\t" if candidates[0].lower().endswith(".tsv") else None
                    else:
                        with op(path,"rt",encoding="utf-8-sig",errors="replace") as src:
                            head=src.read(32768)
                    if sep is None:
                        guess=csv.Sniffer().sniff(head,delimiters=",;\t|")
                        sep=guess.delimiter
                except (csv.Error,UnicodeError):
                    sep=","
            if sep is None:sep=","
            kwargs={"sep":sep,"low_memory":False,"skipinitialspace":True}
            if n is not None:kwargs["nrows"]=n
            try:
                table=pd.read_csv(path,**kwargs)
            except UnicodeDecodeError:
                table=pd.read_csv(path,encoding="latin-1",**kwargs)
        elif suffix in {".parquet",".pq"}:
            table=pd.read_parquet(path)
        elif suffix==".feather":
            table=pd.read_feather(path)
        elif suffix in {".xlsx",".xlsm",".xls"}:
            table=pd.read_excel(path,sheet_name=cfg.sheet_name,nrows=n)
            if isinstance(table,dict):
                raise ValueError("Choose one sheet_name rather than sheet_name=None.")
        elif suffix in {".jsonl",".ndjson"}:
            table=pd.read_json(path,lines=True,nrows=n)
        elif suffix==".json":
            table=pd.read_json(path)
        else:
            raise ValueError(
                f"Unsupported format {suffix!r}. Supported: CSV, TSV, TXT, "
                "CSV.GZ/TSV.GZ, CSV.ZIP, Parquet, Feather, Excel, JSON/JSONL."
            )
    if not isinstance(table,pd.DataFrame):
        raise TypeError("Loaded content is not a two-dimensional data table.")
    if n is not None and len(table)>n:
        table=table.head(n).copy()
    if not len(table):
        raise ValueError("The loaded table contains no observations.")
    if table.shape[1]==0:
        raise ValueError("The loaded table contains no columns.")
    if table.columns.duplicated().any():
        raise ValueError("Repeated column names found; please disambiguate them.")
    if isinstance(table.columns,pd.MultiIndex):
        raise ValueError("MultiIndex columns are not supported; flatten the columns first.")
    # Nested JSON/Parquet values are not scalar tabular columns.
    # Represent them as JSON strings, without claiming that their nested
    # structure has been analysed, to prevent unhashable-value exceptions.
    for col in table.columns:
        if pd.api.types.is_object_dtype(table[col]):
            trial=table[col].dropna().head(100)
            if any(isinstance(v,(dict,list,set,tuple)) for v in trial):
                table[col]=table[col].map(
                    lambda v: json.dumps(
                        sorted(v) if isinstance(v,set) else v,
                        ensure_ascii=False,default=str,sort_keys=True
                    ) if isinstance(v,(dict,list,set,tuple)) else v
                )
    # Standardise column labels to strings; preserve values and ordering.
    table.columns=[str(x) for x in table.columns]
    if len(set(table.columns))!=len(table.columns):
        raise ValueError("Column labels collide after conversion to strings.")
    # Avoid pandas string extension edge cases for downstream math.
    table=table.copy()
    is_limited=bool(n is not None and len(table)>=n)
    return path,table,is_limited


def classify_columns(df:pd.DataFrame,cfg:EDAConfig)->tuple[pd.DataFrame,dict[str,str],dict[str,str],pd.DataFrame]:
    types={}
    original={c:str(df[c].dtype) for c in df.columns}
    n=len(df)
    for col in df:
        series=df[col]
        nonnull=series.dropna()
        unique=int(nonnull.nunique(dropna=True))
        ratio=unique/max(1,len(nonnull))
        kind="categorical"
        if col in cfg.type_overrides:
            kind=cfg.type_overrides[col]
        elif col==cfg.time_column:
            kind="datetime"
        elif pd.api.types.is_datetime64_any_dtype(series):
            kind="datetime"
        elif pd.api.types.is_bool_dtype(series):
            kind="categorical"
        elif len(nonnull)==0:
            kind="categorical"
        elif NAME_ID.search(col) and ratio>=.85:
            kind="identifier"
        elif pd.api.types.is_numeric_dtype(series):
            if unique<=min(12,max(2,int(len(nonnull)*.02))) and (
                    pd.api.types.is_integer_dtype(series) or
                    np.all(np.isclose(nonnull.to_numpy(dtype=float)%1,0))):
                kind="categorical"
            else:
                kind="numeric"
        else:
            # On a small deterministic sample, parse date-like columns only
            # if their names strongly signal time and parsing mostly succeeds.
            inspected=nonnull.astype(str).head(800)
            if cfg.auto_datetime and NAME_DATE.search(col):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed=pd.to_datetime(inspected,errors="coerce",utc=True)
                if len(parsed) and parsed.notna().mean()>=.90:
                    kind="datetime"
            if kind!="datetime":
                # Numeric object strings (e.g. all quoted amounts) are
                # detectable; DO NOT turn leading-zero codes into numbers.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    numbers=pd.to_numeric(inspected,errors="coerce")
                leading_zeros=inspected.str.match(r"^0\d+$").mean()
                if len(inspected) and numbers.notna().mean()>=.98 and leading_zeros<.05:
                    if numbers.nunique()>min(12,max(2,int(len(inspected)*.02))):
                        kind="numeric"
                if kind!="numeric" and unique>=max(50,int(.80*len(nonnull))):
                    length=inspected.str.len().median()
                    spaces=inspected.str.contains(r"\s",regex=True).mean()
                    kind="text" if (length>40 or spaces>.25) else "identifier"
        types[col]=kind
        if kind=="datetime":
            if not pd.api.types.is_datetime64_any_dtype(series):
                df[col]=pd.to_datetime(series,errors="coerce",utc=True)
        elif kind=="numeric":
            if not pd.api.types.is_numeric_dtype(series):
                df[col]=pd.to_numeric(series,errors="coerce")
        elif kind=="categorical":
            # Keep original categorical values and missingness; convert only
            # in plots (string labels). Do not infer genuine order.
            pass

    profile=[]
    for col in df.columns:
        ser=df[col]
        nonnull=ser.dropna()
        count=len(nonnull)
        profile.append({
            "column":col,"inferred_type":types[col],
            "original_dtype":original[col],
            "working_dtype":str(ser.dtype),
            "non_missing_n":count,
            "missing_n":int(ser.isna().sum()),
            "missing_percent":round(100*ser.isna().mean(),2),
            "unique_nonmissing":int(ser.nunique(dropna=True)),
            "unique_ratio_nonmissing":round(
                ser.nunique(dropna=True)/max(1,count),4
            ),
        })
    return df,types,original,pd.DataFrame(profile)


def create_context(cfg:EDAConfig)->EDAContext:
    path,df,limited=read_tabular(cfg)
    for col in [cfg.target,cfg.time_column,*cfg.subgroup_columns,*cfg.type_overrides.keys()]:
        if col is not None and col not in df.columns:
            raise KeyError(f"Configured column {col!r} not present; columns: {list(df.columns)}")
    df,types,original,profile=classify_columns(df,cfg)
    target=cfg.target
    if target and types[target] in ("datetime","identifier","text"):
        raise ValueError(f"Target {target!r} inferred as {types[target]}; override its type explicitly.")
    if cfg.report_root:
        report_root=Path(cfg.report_root).expanduser().resolve()
    else:
        report_root=Path.cwd().resolve()/"eda_reports"
    safe_name=re.sub(r"[^A-Za-z0-9_.-]+","_",path.stem).strip("._")[:65] or "data"
    timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir=report_root/f"{safe_name}_{timestamp}"
    if cfg.export_files:
        output_dir.mkdir(parents=True,exist_ok=True)
    ctx=EDAContext(
        config=cfg,path=path,data=df,original_dtypes=original,
        column_types=types,output_dir=output_dir,
        profile=profile,sampled_load=limited,
    )
    ctx.tables["column_profile"]=profile
    total=df.memory_usage(deep=True).sum()/2**20
    msg=f"Loaded **{len(df):,} rows × {len(df.columns):,} columns** ({total:.1f} MiB in memory)."
    if limited:
        msg+=" **CAUTION:** MAX_LOAD_ROWS was set: results concern only the loaded subset."
    ctx.note(msg)
    print("Dataset:",path)
    print("Column roles:",pd.Series(types).value_counts().to_dict())
    print("Run directory:",output_dir if cfg.export_files else "Exports disabled")
    ctx.table("column_profile",profile,rows=60)
    return ctx


def overview(ctx:EDAContext)->pd.DataFrame:
    """Provide exact (loaded-data) descriptive structure and quality checks."""
    df=ctx.data
    target=ctx.config.target
    exact_duplicates=int(df.duplicated().sum())
    constants=[c for c in df if df[c].nunique(dropna=True)<=1]
    full_missing=[c for c in df if df[c].isna().all()]
    key_like=ctx.cols("identifier")
    total_cells=df.size
    summary=pd.DataFrame([
        ("Number of records",len(df)),
        ("Number of variables",df.shape[1]),
        ("Missing cells",int(df.isna().sum().sum())),
        ("Missing cells (%)",round(100*df.isna().sum().sum()/max(total_cells,1),2)),
        ("Rows with at least one missing value",int(df.isna().any(axis=1).sum())),
        ("Exact duplicate rows",exact_duplicates),
        ("Exact duplicates (%)",round(100*exact_duplicates/len(df),3)),
        ("Constant / all-missing variables",len(constants)),
        ("Potential identifiers",len(key_like)),
        ("Numerical variables",len(ctx.cols("numeric"))),
        ("Categorical variables",len(ctx.cols("categorical"))),
        ("Date/time variables",len(ctx.cols("datetime"))),
        ("Text variables",len(ctx.cols("text"))),
        ("Target",target if target else "Not specified"),
    ],columns=["measure","value"])
    ctx.table("dataset_overview",summary,rows=30)
    if constants:
        ctx.note(f"Constant or all-missing variables: {', '.join(map(str,constants[:30]))}. "
                 "These have no descriptive variability.")
    if key_like:
        ctx.note("Potential identifier columns were omitted from numerical association "
                 "and distribution plots: "+", ".join(map(str,key_like[:20]))+". "
                 "Classification is heuristic; review overrides.")
    if exact_duplicates:
        ctx.note(f"{exact_duplicates:,} exact duplicate records detected in the loaded data. "
                 "Some may be valid identical observations; investigate before deduplication.")
    if not target:
        ctx.note("No target selected. Outcome-specific analyses will be skipped, "
                 "but unconditional and subgroup EDA will still run.")
    return summary


def missingness(ctx:EDAContext):
    """Missing-value prevalence, row-level missingness and co-missingness."""
    df=ctx.data
    table=ctx.profile[["column","missing_n","missing_percent"]].sort_values(
        ["missing_percent","missing_n"],ascending=False
    )
    ctx.table("missingness_by_column",table,rows=40)
    fig,axs=plt.subplots(1,2,figsize=(13,4.6))
    top=table.head(20).sort_values("missing_percent")
    axs[0].barh(top["column"],top["missing_percent"])
    axs[0].set_xlabel("Missing observations (%)")
    axs[0].set_title("Missingness by column")
    row_n=df.isna().sum(axis=1)
    bins=np.arange(-.5,min(df.shape[1]+.5,21),1)
    if bins.size<=1:bins=8
    axs[1].hist(row_n.clip(upper=20),bins=bins,color="#5f8391",
                edgecolor="white")
    axs[1].set_xlabel("Missing values per row (20+ grouped at 20)")
    axs[1].set_ylabel("Number of records")
    axs[1].set_title("Missingness burden across records")
    fig.tight_layout()
    ctx.save(fig,"01_missingness_summary","Column-wise and row-wise missingness.")
    columns=list(table.loc[table["missing_n"]>0,"column"].head(12))
    if len(columns)>=2:
        mask=ctx.sample(ctx.config.plot_sample_rows,columns,seed_add=2).isna()
        # Correlation of binary missingness indicators: descriptive only.
        variable=[c for c in mask if mask[c].nunique()>1]
        if len(variable)>=2:
            corr=mask[variable].astype(int).corr()
            fig,ax=plt.subplots(figsize=(max(5,0.6*len(variable)+2),
                                         max(4,0.6*len(variable)+1)))
            img=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
            ax.set_xticks(range(len(variable)),variable,rotation=60,ha="right")
            ax.set_yticks(range(len(variable)),variable)
            ax.set_title("Co-missingness association (indicator correlation)")
            fig.colorbar(img,ax=ax,shrink=.75)
            fig.tight_layout()
            ctx.save(fig,"02_missingness_dependence",
                     "Correlations between missingness indicators in the plotting sample.")
    else:
        ctx.note("No substantive missingness co-occurrence to display. "
                 "This does not establish that any missing values are missing completely at random.")
    return table


def numerical_summary(ctx:EDAContext):
    """Exact loaded-data quantiles and robust outlier flags; selected plots sampled."""
    cols=ctx.cols("numeric")
    if not cols:
        ctx.note("No numerical columns detected. Numerical summaries and plots skipped.")
        return pd.DataFrame()
    numeric=ctx.data[cols].apply(pd.to_numeric,errors="coerce")
    nonfinite_counts=pd.Series(
        {col:int(np.isinf(numeric[col].to_numpy(dtype=float)).sum()) for col in cols}
    )
    # ±infinity is a data-quality anomaly, not a valid distributional value.
    numeric=numeric.replace([np.inf,-np.inf],np.nan)
    count=numeric.count()
    q=numeric.quantile([0,.01,.05,.25,.5,.75,.95,.99,1]).T
    output=pd.DataFrame({
        "column":cols,
        "finite_non_missing_n":count.to_numpy(),
        "infinite_n":nonfinite_counts.reindex(cols).to_numpy(),
        "mean":numeric.mean().to_numpy(),
        "std":numeric.std().to_numpy(),
        "variance":numeric.var().to_numpy(),
        "skewness":numeric.skew().to_numpy(),
        "zero_percent":(100*numeric.eq(0).sum()/count.clip(lower=1)).to_numpy(),
        "negative_percent":(100*numeric.lt(0).sum()/count.clip(lower=1)).to_numpy(),
        "n_unique":numeric.nunique().to_numpy(),
    })
    names={0:"min",.01:"p01",.05:"p05",.25:"q25",.5:"median",
           .75:"q75",.95:"p95",.99:"p99",1:"max"}
    for key,name in names.items():
        output[name]=q[key].to_numpy()
    output=output.round(5)
    ctx.table("numeric_descriptive_statistics",output,rows=60)
    to_plot=cols[:ctx.config.max_numeric_plots]
    plot=ctx.sample(ctx.config.plot_sample_rows,to_plot,seed_add=7)
    for start in range(0,len(to_plot),6):
        selected=to_plot[start:start+6]
        fig,axes=plt.subplots(2,3,figsize=(14,7.2))
        for ax,c in zip(axes.ravel(),selected):
            x=pd.to_numeric(plot[c],errors="coerce").dropna()
            x=x[np.isfinite(x)]
            if len(x):
                ax.hist(x,bins="auto" if x.nunique()<80 else 35,color="#427a88",
                        edgecolor="white",alpha=.90)
                ax.axvline(x.median(),color="#c56e57",ls="--",lw=1.5,
                           label="median")
            ax.set_title(f"{c}\n n={len(x):,}",fontsize=10)
            ax.tick_params(labelsize=8)
        for ax in axes.ravel()[len(selected):]:
            ax.axis("off")
        fig.suptitle("Univariate numerical distributions (sampled)",fontsize=14)
        fig.tight_layout()
        ctx.save(fig,f"03_numeric_hist_{start//6+1:02d}",
                 "Histograms reflect sampled observations, with median reference lines.")
    return output


def outlier_diagnostics(ctx:EDAContext):
    """Robust IQR and MAD-based flags. A flagged point is not a proven error."""
    nums=ctx.cols("numeric")
    if not nums:
        ctx.note("Outlier diagnostics skipped: no numerical variables.")
        return pd.DataFrame()
    rows=[]
    for col in nums:
        x=pd.to_numeric(ctx.data[col],errors="coerce")
        x=x.replace([np.inf,-np.inf],np.nan).dropna()
        if not len(x):
            rows.append({"column":col,"n":0,"IQR_flagged_n":0,"IQR_flagged_percent":0,
                         "MAD_flagged_n":0,"MAD_flagged_percent":0})
            continue
        q1,q3=np.quantile(x,[.25,.75])
        iqr=q3-q1
        iqr_flag=((x<q1-1.5*iqr)|(x>q3+1.5*iqr)) if iqr>0 else pd.Series(False,index=x.index)
        median_x=x.median()
        mad=(x-median_x).abs().median()
        # 0.6745 scales MAD for comparison with standard deviations
        z=(.6745*(x-median_x).abs()/mad) if mad>0 else pd.Series(0.,index=x.index)
        mad_flag=z>3.5
        rows.append({
            "column":col,"n":len(x),"IQR_flagged_n":int(iqr_flag.sum()),
            "IQR_flagged_percent":round(100*iqr_flag.mean(),3),
            "MAD_flagged_n":int(mad_flag.sum()),
            "MAD_flagged_percent":round(100*mad_flag.mean(),3),
            "q1":q1,"q3":q3,"median":median_x,"MAD":mad,
        })
    table=pd.DataFrame(rows)
    ctx.table("outlier_flags",table,rows=60)
    top=table.sort_values("IQR_flagged_percent",ascending=False).head(15)
    fig,ax=plt.subplots(figsize=(10,max(3.5,.32*len(top)+1.3)))
    ax.barh(top["column"][::-1],top["IQR_flagged_percent"][::-1])
    ax.set_xlabel("IQR-flagged observations (%)")
    ax.set_title("Exploratory outlier flags")
    fig.tight_layout()
    ctx.save(fig,"04_outlier_flag_rates","Univariate 1.5×IQR rule per numeric column.")
    ctx.note("IQR/MAD outlier flags identify unusual numerical values, **not** "
             "necessarily invalid records. Strongly skewed/multimodal distributions "
             "may generate many valid flags. No records were removed.")
    return table


def categorical_summary(ctx:EDAContext):
    cols=ctx.cols("categorical")
    if not cols:
        ctx.note("No categorical columns detected.")
        return pd.DataFrame()
    lines=[]
    maxcat=ctx.config.top_categories
    for col in cols:
        x=ctx.data[col].astype("string").fillna("<MISSING>")
        counts=x.value_counts(dropna=False)
        distribution=counts.head(maxcat)
        for value,n in distribution.items():
            lines.append({
                "column":col,"category":str(value),
                "count":int(n),"percentage":round(100*n/len(x),3),
                "is_other":False,
            })
        if len(counts)>maxcat:
            lines.append({
                "column":col,"category":f"<OTHER {len(counts)-maxcat} LEVELS>",
                "count":int(counts.iloc[maxcat:].sum()),
                "percentage":round(100*counts.iloc[maxcat:].sum()/len(x),3),
                "is_other":True,
            })
    table=pd.DataFrame(lines)
    ctx.table("categorical_frequencies",table,rows=45)
    for start in range(0,min(len(cols),ctx.config.max_categorical_plots),6):
        selected=cols[start:start+6]
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        for ax,c in zip(axes.ravel(),selected):
            frame=table.loc[table["column"]==c].head(maxcat)
            names=[str(k)[:25] for k in frame["category"].tolist()][::-1]
            rates=frame["percentage"].tolist()[::-1]
            ax.barh(names,rates,color="#678da3")
            ax.set_xlabel("% of rows")
            ax.set_title(c)
            ax.tick_params(labelsize=8)
        for ax in axes.ravel()[len(selected):]:
            ax.axis("off")
        fig.suptitle("Categorical frequencies (entire loaded dataset)",fontsize=14)
        fig.tight_layout()
        ctx.save(fig,f"05_categorical_freq_{start//6+1:02d}",
                 "Top categories shown; frequencies based on the complete loaded table.")
    return table


def date_and_text_summary(ctx:EDAContext):
    dates=ctx.cols("datetime")
    texts=ctx.cols("text")
    records=[]
    for c in dates:
        x=pd.to_datetime(ctx.data[c],errors="coerce",utc=True)
        records.append({"column":c,"role":"datetime","non_missing":int(x.notna().sum()),
                        "minimum":str(x.min()),"maximum":str(x.max()),"length_p50":np.nan})
    for c in texts:
        x=ctx.data[c].dropna().astype(str).str.len()
        records.append({"column":c,"role":"text","non_missing":len(x),
                        "minimum":str(x.min()) if len(x) else None,
                        "maximum":str(x.max()) if len(x) else None,
                        "length_p50":float(x.median()) if len(x) else np.nan})
    if not records:
        ctx.note("No datetime or free-text columns detected.")
        return pd.DataFrame()
    table=pd.DataFrame(records)
    ctx.table("date_text_summary",table,rows=50)
    for j,c in enumerate(dates[:4]):
        x=ctx.data[c].dropna()
        if x.empty:continue
        converted=pd.to_datetime(x,errors="coerce",utc=True).dt.tz_convert(None)
        months=converted.dt.to_period("M").value_counts().sort_index()
        if len(months)>180:
            frequency=converted.dt.year.value_counts().sort_index()
            axis_label="Year"
        else:
            frequency=months
            axis_label="Month"
        fig,ax=plt.subplots(figsize=(12,3.9))
        ax.plot(range(len(frequency)),frequency.to_numpy(),marker=".",lw=1.5)
        jump=max(1,len(frequency)//12)
        ticks=list(range(0,len(frequency),jump))
        ax.set_xticks(ticks,[str(frequency.index[k]) for k in ticks],rotation=45,ha="right")
        ax.set_xlabel(axis_label)
        ax.set_ylabel("Number of records")
        ax.set_title(f"Temporal record counts — {c}")
        fig.tight_layout()
        ctx.save(fig,f"06_temporal_{j+1}",
                 "Number of observations per calendar period; may reflect data collection design.")
    return table


def _cramers_v(x:pd.Series,y:pd.Series)->float:
    """Bias-corrected Cramer's V for nominal association (0 to 1).

    Small cell counts can make chi-squared approximations unstable. This is
    descriptive and not a p-value or variable-agnostic effect-size equivalence.
    """
    valid=pd.DataFrame({"a":x.astype("string"),"b":y.astype("string")}).dropna()
    if len(valid)<5:
        return np.nan
    mat=pd.crosstab(valid["a"],valid["b"],dropna=False)
    r,k=mat.shape
    if r<2 or k<2:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2=stats.chi2_contingency(mat,correction=False)[0]
    n=mat.to_numpy().sum()
    phi2=chi2/n
    phi2_corr=max(0,phi2-(k-1)*(r-1)/(n-1))
    r_corr=r-(r-1)**2/(n-1)
    k_corr=k-(k-1)**2/(n-1)
    denom=min(k_corr-1,r_corr-1)
    return float(np.sqrt(phi2_corr/denom)) if denom>0 else np.nan


def _correlation_ratio(categorical:pd.Series,values:pd.Series)->float:
    """Eta, the unsigned strength of association between groups and a number."""
    data=pd.DataFrame({
        "group":categorical.astype("string"),
        "value":pd.to_numeric(values,errors="coerce"),
    }).replace([np.inf,-np.inf],np.nan).dropna()
    if len(data)<5 or data["group"].nunique()<2 or data["value"].nunique()<2:
        return np.nan
    global_mean=data["value"].mean()
    grouped=data.groupby("group",observed=True)["value"]
    between=sum(len(x)*(x.mean()-global_mean)**2 for _,x in grouped)
    total=float(((data["value"]-global_mean)**2).sum())
    return float(np.sqrt(max(0,min(1,between/total)))) if total>0 else np.nan


def associations(ctx:EDAContext):
    """Mixed-type pairwise association exploration; each metric is explicit."""
    nums=ctx.cols("numeric")
    cats=ctx.cols("categorical")
    nmax=ctx.config.max_association_columns
    sampled=ctx.sample(ctx.config.association_sample_rows,seed_add=27)
    chosen_nums=nums[:min(len(nums),nmax)]
    if len(chosen_nums)>=2:
        numeric=sampled[chosen_nums].apply(pd.to_numeric,errors="coerce")
        numeric=numeric.replace([np.inf,-np.inf],np.nan)
        corr=numeric.corr(method="spearman",min_periods=10)
        pearson=numeric.corr(method="pearson",min_periods=10)
        ctx.table("spearman_matrix",corr.rename_axis(index="column").reset_index(),rows=35)
        ctx.table("pearson_matrix",pearson.rename_axis(index="column").reset_index(),rows=35)
        fig,ax=plt.subplots(figsize=(max(5,len(chosen_nums)*.68+1.8),
                                     max(4,len(chosen_nums)*.62+1.3)))
        im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
        ax.set_xticks(np.arange(len(corr.columns)),corr.columns,rotation=55,ha="right")
        ax.set_yticks(np.arange(len(corr.index)),corr.index)
        if len(chosen_nums)<=10:
            for i in range(len(chosen_nums)):
                for j in range(len(chosen_nums)):
                    v=corr.iloc[i,j]
                    if pd.notna(v):
                        ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,
                                color="white" if abs(v)>.7 else "black")
        fig.colorbar(im,ax=ax,shrink=.77,label="Spearman rank correlation")
        ax.set_title(f"Numerical dependencies (n ≤ {len(sampled):,}; pairwise complete)")
        fig.tight_layout()
        ctx.save(fig,"07_spearman_correlation","Signed Spearman correlation; not a causal relationship.")
        # Select strongest non-diagonal absolute Spearman pair for demonstration.
        pairs=[]
        for i,a in enumerate(chosen_nums):
            for b in chosen_nums[i+1:]:
                v=corr.loc[a,b]
                if np.isfinite(v):
                    pairs.append((abs(float(v)),a,b))
        if pairs:
            _,a,b=max(pairs)
            sub=sampled[[a,b]].apply(pd.to_numeric,errors="coerce").dropna()
            if len(sub)>2:
                fig,ax=plt.subplots(figsize=(8.2,5))
                ax.scatter(sub[a],sub[b],s=9,alpha=.27)
                ax.set(xlabel=a,ylabel=b,title=f"Strongest numerical rank association: {a} vs {b}")
                ax.grid(alpha=.12)
                fig.tight_layout()
                ctx.save(fig,"08_numeric_pair_scatter",
                         "The strongest absolute numeric Spearman pair within the selected variables.")
    else:
        ctx.note("Numerical correlation matrix skipped: fewer than two numerical columns.")

    # For each pair, use a type-compatible descriptive association statistic.
    eligible_cats=[
        c for c in cats if 2<=sampled[c].nunique(dropna=True)<=20
    ]
    selected=(chosen_nums[:max(1,nmax//2)]+eligible_cats[:max(0,nmax-len(chosen_nums[:max(1,nmax//2)]))])[:nmax]
    selected=list(dict.fromkeys(selected))
    if len(selected)<2:
        ctx.note("Mixed-type association heatmap skipped: fewer than two eligible columns.")
        return pd.DataFrame()
    scores=pd.DataFrame(np.eye(len(selected)),index=selected,columns=selected)
    metric_names=pd.DataFrame("",index=selected,columns=selected)
    nobs=pd.DataFrame(0,index=selected,columns=selected)
    records=[]
    for i,a in enumerate(selected):
        ta=ctx.column_types[a]
        for b in selected[i+1:]:
            tb=ctx.column_types[b]
            sub=sampled[[a,b]].replace([np.inf,-np.inf],np.nan).dropna()
            n=len(sub)
            if ta=="numeric" and tb=="numeric":
                name="abs(Spearman rho)"
                value=abs(float(sub[a].corr(sub[b],method="spearman"))) if n>=5 else np.nan
            elif ta=="categorical" and tb=="categorical":
                name="bias-corrected Cramers V"
                value=_cramers_v(sub[a],sub[b])
            else:
                name="eta (correlation ratio)"
                categorical=sub[a] if ta=="categorical" else sub[b]
                numerical=sub[b] if ta=="categorical" else sub[a]
                value=_correlation_ratio(categorical,numerical)
            scores.loc[a,b]=scores.loc[b,a]=value
            metric_names.loc[a,b]=metric_names.loc[b,a]=name
            nobs.loc[a,b]=nobs.loc[b,a]=n
            records.append({"variable_a":a,"variable_b":b,"types":f"{ta}/{tb}",
                            "metric":name,"strength_0_1":value,
                            "pairwise_complete_n":n})
    result=pd.DataFrame(records).sort_values(
        "strength_0_1",ascending=False,na_position="last"
    )
    ctx.table("mixed_pairwise_associations",result,rows=45)
    fig,ax=plt.subplots(figsize=(max(6,.65*len(selected)+2),max(5,.55*len(selected)+2)))
    im=ax.imshow(scores,cmap="viridis",vmin=0,vmax=1)
    ax.set_xticks(range(len(selected)),selected,rotation=60,ha="right",fontsize=9)
    ax.set_yticks(range(len(selected)),selected,fontsize=9)
    fig.colorbar(im,ax=ax,shrink=.76,label="Association strength (0–1)")
    ax.set_title(f"Mixed-type association overview (≤{len(sampled):,} sampled rows)")
    fig.tight_layout()
    ctx.save(fig,"09_mixed_type_associations",
             "Different cells use abs(Spearman), bias-corrected Cramer's V, or eta; "
             "these scores do NOT have identical interpretations.")
    ctx.note("**Important:** The mixed-type heatmap combines different statistical "
             "measures: |Spearman ρ|, bias-corrected Cramér's V and correlation "
             "ratio η. Although all are between 0 and 1, they are **not "
             "interchangeable measures of effect size**, and cannot reliably "
             "compare relationship strengths across all data-type pairs. "
             "Consult the pairwise table for the metric used in each cell.")
    return result


def conditional_relationships(ctx:EDAContext):
    """P(variable | group) for real observed groups, without causal claims."""
    cats=[
        c for c in ctx.cols("categorical")
        if 2<=ctx.data[c].nunique(dropna=True)<=min(10,ctx.config.top_categories)
        and c!=ctx.config.target
    ]
    nums=[c for c in ctx.cols("numeric") if c!=ctx.config.target]
    if cats and nums:
        group=cats[0]
        value=nums[0]
        plot=ctx.sample(ctx.config.plot_sample_rows,[group,value],seed_add=31)
        plot[value]=pd.to_numeric(plot[value],errors="coerce").replace(
            [np.inf,-np.inf],np.nan)
        plot=plot.dropna()
        groups=plot.groupby(group,observed=True)[value]
        keep=[k for k,values in groups if len(values)>=ctx.config.min_group_n]
        if len(keep)>=2:
            shown=plot.loc[plot[group].isin(keep)].copy()
            values=[
                pd.to_numeric(shown.loc[shown[group]==cat,value],
                              errors="coerce").dropna().to_numpy(dtype=float)
                for cat in keep
            ]
            fig,ax=plt.subplots(figsize=(max(8,len(keep)*.85+3),5))
            ax.boxplot(values,tick_labels=[str(k)[:30] for k in keep],
                       showfliers=False)
            ax.set(xlabel=f"Conditioning group: {group}",ylabel=value,
                   title=f"Conditional numerical distribution: {value} | {group}")
            ax.tick_params(axis="x",rotation=30)
            fig.tight_layout()
            ctx.save(fig,"10_conditional_numeric_given_cat",
                     "Conditional boxplots P(numerical feature | categorical group); "
                     "small groups excluded from display.")
            table=shown.groupby(group,observed=True)[value].agg(
                ["count","mean","std","median"]).reset_index()
            ctx.table("conditional_numeric_summary",table,rows=40)
        else:
            ctx.note(f"Conditional numerical plot skipped: no two groups of {group} "
                     f"contain at least {ctx.config.min_group_n} observations.")
    else:
        ctx.note("P(numerical | categorical) demonstration skipped: "
                 "no suitable numerical/categorical pair.")

    if len(cats)>=2:
        a,b=cats[:2]
        view=ctx.sample(ctx.config.plot_sample_rows,[a,b],seed_add=33).dropna()
        if view.empty:
            ctx.note("Conditional categorical chart skipped due to missing values.")
        else:
            cross=pd.crosstab(view[a].astype(str),view[b].astype(str))
            conditional=cross.div(cross.sum(axis=1).replace(0,np.nan),axis=0)
            conditional=conditional.iloc[:12,:12]
            report=conditional.rename_axis(index=a,columns=b).reset_index()
            ctx.table("conditional_categorical_probabilities",report,rows=40)
            fig,ax=plt.subplots(figsize=(max(6,conditional.shape[1]+2),
                                         max(4,.65*conditional.shape[0]+2)))
            im=ax.imshow(conditional,aspect="auto",cmap="Blues",vmin=0,vmax=1)
            ax.set_xticks(range(len(conditional.columns)),
                          [str(x)[:24] for x in conditional.columns],
                          rotation=40,ha="right")
            ax.set_yticks(range(len(conditional.index)),
                          [str(x)[:24] for x in conditional.index])
            fig.colorbar(im,ax=ax,shrink=.8,label=f"P({b} | {a})")
            ax.set(xlabel=b,ylabel=a,
                   title=f"Empirical conditional probability P({b} | {a})")
            fig.tight_layout()
            ctx.save(fig,"11_conditional_cat_given_cat",
                     "Row-normalised conditional table; sample-based. P(B|A) differs from P(A|B).")
    else:
        ctx.note("P(categorical | categorical) example skipped: "
                 "fewer than two suitable categorical predictors.")

    # Numeric-numeric conditional trend: median and IQR by X quantile bins.
    if len(nums)>=2:
        x,y=nums[:2]
        view=ctx.sample(ctx.config.plot_sample_rows,[x,y],seed_add=37)
        view=view.apply(pd.to_numeric,errors="coerce").replace(
            [np.inf,-np.inf],np.nan).dropna()
        if len(view)>=60 and view[x].nunique()>=5:
            try:
                binned=pd.qcut(view[x],q=8,duplicates="drop")
                table=view.groupby(binned,observed=True).agg(
                    x_mid=(x,"median"),y_mid=(y,"median"),
                    y_p25=(y,lambda s:s.quantile(.25)),
                    y_p75=(y,lambda s:s.quantile(.75)),
                    n=(y,"size"),
                ).reset_index(drop=True)
                if len(table)>=2:
                    fig,ax=plt.subplots(figsize=(8.7,4.8))
                    ax.plot(table["x_mid"],table["y_mid"],marker="o")
                    ax.fill_between(table["x_mid"],table["y_p25"],
                                    table["y_p75"],alpha=.2)
                    ax.set(xlabel=x,ylabel=y,
                           title=f"Conditional empirical median of {y} by {x} bins")
                    fig.tight_layout()
                    ctx.save(fig,"12_conditional_num_given_num",
                             "Grouped conditional medians and interquartile bands, not a regression fit.")
                    ctx.table("conditional_numeric_binned",table,rows=30)
            except ValueError:
                ctx.note("Insufficient unique numeric values for quantile-binned conditional trend.")
        else:
            ctx.note("Numerical conditional trend skipped: insufficient complete observations.")
    else:
        ctx.note("P(numeric | numeric) example skipped: fewer than two numerical features.")


def subgroup_eda(ctx:EDAContext):
    """Subgroup composition and optionally target-associated patterns."""
    cats=[c for c in ctx.cols("categorical")
          if c!=ctx.config.target and 2<=ctx.data[c].nunique(dropna=True)<=12]
    specified=[c for c in ctx.config.subgroup_columns if c!=ctx.config.target]
    groups=list(dict.fromkeys(specified+[c for c in cats if c not in specified]))[:4]
    if not groups:
        ctx.note("No suitable categorical subgroup columns available. "
                 "Set SUBGROUP_COLUMNS to explicit columns if necessary.")
        return pd.DataFrame()
    result=[]
    for col in groups:
        series=ctx.data[col].astype("string").fillna("<MISSING>")
        ct=series.value_counts(dropna=False).head(15)
        for label,n in ct.items():
            result.append({"variable":col,"group":str(label),
                           "n":int(n),"percentage":round(100*n/len(ctx.data),3)})
    table=pd.DataFrame(result)
    ctx.table("subgroup_sizes",table,rows=50)
    primary=groups[0]
    selected=table.loc[table["variable"]==primary]
    fig,ax=plt.subplots(figsize=(10,max(3.6,.40*len(selected)+1.3)))
    ax.barh(selected["group"].iloc[::-1],selected["percentage"].iloc[::-1])
    ax.set(xlabel="Percentage of loaded observations (%)",
           title=f"Population representation: {primary}")
    fig.tight_layout()
    ctx.save(fig,"13_subgroup_representation",
             "Group proportions in the loaded dataset; external representativeness is unknown.")
    return table


def _wilson(successes,totals,z=1.959963984540054):
    """Wilson score interval for independent Bernoulli observations."""
    n=np.asarray(totals,dtype=float)
    k=np.asarray(successes,dtype=float)
    p=np.divide(k,n,out=np.zeros_like(k),where=n>0)
    denom=1+z*z/np.maximum(n,1)
    centre=(p+z*z/(2*np.maximum(n,1)))/denom
    half=z*np.sqrt(p*(1-p)/np.maximum(n,1)+z*z/(4*np.maximum(n,1)**2))/denom
    return np.clip(centre-half,0,1),np.clip(centre+half,0,1)


def target_analysis(ctx:EDAContext):
    """Unadjusted binary/continuous outcome comparisons across subgroups."""
    target=ctx.config.target
    if not target:
        ctx.note("TARGET_COLUMN=None: target-dependent EDA intentionally skipped.")
        return pd.DataFrame()
    df=ctx.data
    kind=ctx.column_types[target]
    group_cols=[c for c in ctx.cols("categorical")
                if c!=target and 2<=df[c].nunique(dropna=True)<=12]
    group_cols=list(dict.fromkeys(
        [c for c in ctx.config.subgroup_columns if c in group_cols]+group_cols
    ))[:5]
    if kind=="categorical":
        classes=df[target].dropna().astype("string")
        counts=classes.value_counts()
        freq=pd.DataFrame({"class":counts.index.astype(str),
                           "n":counts.values,
                           "percent":100*counts.values/len(df)})
        ctx.table("target_class_distribution",freq.round(3),rows=40)
        if len(counts)!=2:
            ctx.note("Configured target is categorical with "+str(len(counts))+
                     " levels. Binary-outcome rate plots are not applicable.")
            return freq
        positive="1" if "1" in counts.index else sorted(counts.index)[-1]
        ctx.note(f"Binary target: class **{positive}** is the plotted "
                 "event label. This is a plotting convention, not an inferred "
                 "clinical interpretation.")
        if not group_cols:
            ctx.note("No categorical subgroup predictors for outcome-rate analysis.")
            return freq
        summary=[]
        for group in group_cols:
            observed=pd.DataFrame({
                "group":df[group].astype("string"),
                "target":df[target].astype("string"),
            }).dropna()
            agg=observed.groupby("group",observed=True)["target"].agg(
                n="size",events=lambda s:int((s==positive).sum()),
            ).reset_index()
            for _,record in agg.iterrows():
                low,high=_wilson(np.array([record["events"]]),
                                 np.array([record["n"]]))
                summary.append({
                    "variable":group,"group":str(record["group"]),
                    "n":int(record["n"]),"events":int(record["events"]),
                    "event_fraction":record["events"]/record["n"],
                    "wilson_lower_95":low[0],"wilson_upper_95":high[0],
                })
        summary=pd.DataFrame(summary).sort_values(
            ["variable","event_fraction"],ascending=[True,False]
        )
        ctx.table("binary_target_subgroups",summary.round(5),rows=60)
        primary=group_cols[0]
        view=summary.loc[
            (summary["variable"]==primary)&(summary["n"]>=ctx.config.min_group_n)
        ].head(15)
        if not view.empty:
            fig,ax=plt.subplots(figsize=(10,max(4,.45*len(view)+1)))
            yy=np.arange(len(view))
            prob=view["event_fraction"].to_numpy()
            low=view["wilson_lower_95"].to_numpy()
            high=view["wilson_upper_95"].to_numpy()
            ax.errorbar(
                prob,yy,xerr=[np.clip(prob-low,0,None),np.clip(high-prob,0,None)],
                fmt="o",capsize=3
            )
            ax.set_yticks(yy,[f"{g} (n={n:,})" for g,n in
                              zip(view["group"],view["n"])])
            ax.set(xlim=(-.02,1.02),xlabel=f"Observed proportion of target={positive}",
                   title=f"Outcome rate by {primary}, with Wilson 95% intervals")
            ax.invert_yaxis()
            fig.tight_layout()
            ctx.save(fig,"14_target_binary_subgroups",
                     "Unadjusted subgroup rates with nominal Wilson 95% intervals.")
        ctx.note("Wilson intervals presume independent Bernoulli observations; "
                 "survey weights, clustering and repeated measures require "
                 "another variance model. These are unadjusted associations.")
        return summary
    if kind=="numeric":
        finite_target=pd.to_numeric(df[target],errors="coerce").replace(
            [np.inf,-np.inf],np.nan)
        desc=finite_target.describe().to_frame(name=target).reset_index()
        ctx.table("target_numeric_summary",desc,rows=30)
        if not group_cols:
            ctx.note("No categorical subgroups for continuous target comparison.")
            return desc
        group=group_cols[0]
        sub=df[[group,target]].copy()
        sub[target]=finite_target
        sub=sub.dropna()
        agg=sub.groupby(group,observed=True)[target].agg(
            ["count","mean","std","median"]
        ).reset_index()
        agg["sem"]=agg["std"]/np.sqrt(agg["count"])
        agg["nominal_95_lower"]=agg["mean"]-1.96*agg["sem"]
        agg["nominal_95_upper"]=agg["mean"]+1.96*agg["sem"]
        ctx.table("numeric_target_subgroups",agg.round(4),rows=35)
        show=agg.loc[agg["count"]>=ctx.config.min_group_n].head(15)
        if len(show)>=2:
            fig,ax=plt.subplots(figsize=(9,max(3.8,.45*len(show)+1)))
            ax.errorbar(show["mean"],np.arange(len(show)),
                        xerr=1.96*show["sem"],fmt="o",capsize=3)
            ax.set_yticks(range(len(show)),[str(v) for v in show[group]])
            ax.set(xlabel=f"Mean {target}",title=f"Unadjusted mean {target} by {group}")
            fig.tight_layout()
            ctx.save(fig,"14_target_numeric_subgroups",
                     "Approximate 95% normal intervals for subgroup means.")
        ctx.note("Continuous-target intervals use an independent-observations "
                 "normal approximation; they are not adjusted regression effects.")
        return agg
    ctx.note(f"Target role {kind!r} is not supported by the default target analysis.")
    return pd.DataFrame()


def interaction_eda(ctx:EDAContext):
    """Describe two-way subgroup patterns; not a formal interaction test."""
    df=ctx.data
    target=ctx.config.target
    eligible=[c for c in ctx.cols("categorical")
              if c!=target and 2<=df[c].nunique(dropna=True)<=7]
    if len(eligible)<2:
        ctx.note("Two-way subgroup heatmap skipped: two low-cardinality "
                 "categorical predictors are required.")
        return pd.DataFrame()
    a,b=eligible[:2]
    if target and ctx.column_types[target]=="numeric":
        outcome=target
        outcome_kind="numeric"
    elif target and ctx.column_types[target]=="categorical" and df[target].nunique(dropna=True)==2:
        outcome=target
        outcome_kind="binary"
    else:
        nums=ctx.cols("numeric")
        if not nums:
            ctx.note("Two-way subgroup heatmap skipped: no numerical feature "
                     "or binary outcome available for cell summaries.")
            return pd.DataFrame()
        outcome=nums[0]
        outcome_kind="numeric"
    work=ctx.sample(ctx.config.association_sample_rows,[a,b,outcome],seed_add=47)
    if outcome_kind=="numeric":
        work[outcome]=pd.to_numeric(work[outcome],errors="coerce").replace(
            [np.inf,-np.inf],np.nan)
    work=work.dropna()
    if work.empty:
        ctx.note("Two-way subgroup heatmap skipped: no complete observations.")
        return pd.DataFrame()
    if outcome_kind=="binary":
        classes=sorted(work[outcome].astype(str).unique())
        positive="1" if "1" in classes else classes[-1]
        work=work.copy()
        work["_response_"]=(work[outcome].astype(str)==positive).astype(float)
        response="_response_"
        response_name=f"P({outcome}={positive})"
    else:
        response=outcome
        response_name=f"Mean {outcome}"
    cells=work.groupby([a,b],observed=True)[response].agg(
        ["mean","count"]
    ).reset_index()
    cells["small_cell"]=cells["count"]<ctx.config.min_group_n
    safe=cells.copy()
    safe.loc[safe["small_cell"],"mean"]=np.nan
    if safe["mean"].notna().sum()<2:
        ctx.note("Two-way subgroup heatmap skipped: insufficient cell sizes under "
                 f"MIN_GROUP_N={ctx.config.min_group_n}.")
        ctx.table("two_way_subgroup_cells",cells,rows=50)
        return cells
    values=safe.pivot(index=a,columns=b,values="mean")
    counts=cells.pivot(index=a,columns=b,values="count")
    fig,ax=plt.subplots(figsize=(max(6,len(values.columns)*1.2+2),
                                 max(4,len(values.index)*.75+2)))
    plot_values=np.ma.masked_invalid(values.to_numpy(dtype=float))
    im=ax.imshow(plot_values,cmap="viridis",aspect="auto")
    ax.set_xticks(range(len(values.columns)),
                  [str(v)[:30] for v in values.columns],rotation=35,ha="right")
    ax.set_yticks(range(len(values.index)),
                  [str(v)[:30] for v in values.index])
    threshold=float(np.nanmedian(values.to_numpy(dtype=float)))
    for i,row in enumerate(values.index):
        for j,col in enumerate(values.columns):
            size=counts.loc[row,col] if col in counts.columns and row in counts.index else np.nan
            value=values.loc[row,col]
            if np.isfinite(value):
                ax.text(j,i,f"{value:.2f}\nn={size:.0f}",ha="center",va="center",
                        color="white" if float(value)>threshold else "black",fontsize=8)
            else:
                ax.text(j,i,"small\ncell",ha="center",va="center",fontsize=7)
    fig.colorbar(im,ax=ax,shrink=.75,label=response_name)
    ax.set(xlabel=b,ylabel=a,title=f"Two-way subgroup means: {response_name}\n"
           f"Cells with n < {ctx.config.min_group_n} suppressed")
    fig.tight_layout()
    ctx.save(fig,"15_two_way_subgroup_interaction",
             "Exploratory two-way group summaries; not an interaction test or causal effect.")
    ctx.table("two_way_subgroup_cells",cells,rows=60)
    ctx.note("This plot is **descriptive cross-stratification**, not a fitted "
             "interaction coefficient. Formal interaction testing requires "
             "a specified model, study design and multiplicity-aware inference.")
    return cells


def write_report(ctx:EDAContext)->Path|None:
    """Export tables, figures and an HTML report; never raw participant-level rows."""
    if not ctx.config.export_files:
        ctx.note("File exports disabled; nothing was written.")
        return None
    folder=ctx.output_dir
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"tables").mkdir(exist_ok=True)
    for key,data in ctx.tables.items():
        data.to_csv(folder/"tables"/f"{key}.csv",index=False)
    meta={
        "source_path":str(ctx.path),
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "loaded_rows":int(len(ctx.data)),
        "loaded_columns":int(ctx.data.shape[1]),
        "original_dtypes":ctx.original_dtypes,
        "inferred_types":ctx.column_types,
        "load_limit_configured":ctx.config.max_load_rows,
        "sampled_or_truncated_load":ctx.sampled_load,
        "config":vars(ctx.config),
        "figures":ctx.figures,
        "tables":list(ctx.tables),
        "notes":ctx.notes,
    }
    if ctx.path.stat().st_size <= 150*2**20:
        sha=hashlib.sha256()
        with ctx.path.open("rb") as stream:
            for block in iter(lambda:stream.read(2**20),b""):
                sha.update(block)
        meta["source_sha256"]=sha.hexdigest()
    else:
        meta["source_sha256"]=None
        meta["source_hash_note"]="File >150 MiB, so full SHA-256 was not computed."
    (folder/"metadata.json").write_text(json.dumps(meta,indent=2,default=str)+"\n",
                                       encoding="utf-8")
    esc=lambda x:html.escape(str(x),quote=True)
    fig_cards="\n".join(
        '<article><h3>'+esc(x["caption"])+'</h3><img loading="lazy" src="'
        +esc(x["relative_path"])+'" alt="'+esc(x["caption"])+'"></article>'
        for x in ctx.figures
    )
    table_cards="\n".join(
        '<section><h3>'+esc(key.replace("_"," ").title())+'</h3>'
        +table.head(120).to_html(index=False,border=0,classes="data-table",escape=True)
        +'<p><a href="tables/'+esc(key)+'.csv">Complete CSV</a></p></section>'
        for key,table in ctx.tables.items()
    )
    caveats="".join("<li>"+esc(s)+"</li>" for s in ctx.notes)
    document=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EDA · {esc(ctx.path.name)}</title>
<style>
:root{{--navy:#1c3051;--line:#dce3e9}}
body{{font-family:system-ui,sans-serif;margin:0;color:#223344;background:#f5f7fa}}
header{{background:var(--navy);color:white;padding:2rem max(1rem,5vw)}}
header h1{{margin:0 0 .6rem}}header p{{opacity:.9;margin:0}}
main{{max-width:1200px;margin:auto;padding:1.2rem}}
section,article{{background:white;border:1px solid var(--line);border-radius:10px;
padding:1.2rem;margin:1rem 0;overflow-x:auto}}
nav a{{display:inline-block;margin:.5rem 1rem .5rem 0;color:#075a73}}
img{{max-width:100%;height:auto;display:block;margin:auto}}
.data-table{{border-collapse:collapse;font-size:.84rem;width:100%}}
.data-table td,.data-table th{{text-align:left;padding:.45rem;border-bottom:1px solid var(--line)}}
a{{color:#006b8a}}li{{margin:.5rem 0}}
</style></head><body>
<header><h1>Exploratory data analysis</h1>
<p>{esc(ctx.path.name)} · {len(ctx.data):,} rows ·
{len(ctx.data.columns)} columns · {esc(meta["generated_utc"])}</p></header>
<main><nav><a href="#figures">Figures</a><a href="#tables">Tables</a>
<a href="#notes">Notes</a><a href="metadata.json">Metadata</a></nav>
<section id="notes"><h2>Interpretation and limitations</h2><ul>{caveats}</ul>
<p>Charts may be sampled; consult captions and metadata. The associations are
exploratory, not causal effects. No raw participant-level data were exported.</p></section>
<div id="figures"><h2>EDA figures</h2>{fig_cards}</div>
<div id="tables"><h2>Summary tables</h2>{table_cards}</div>
</main></body></html>"""
    report=folder/"EDA_report.html"
    report.write_text(document,encoding="utf-8")
    display(Markdown("### EDA report written\n\n"
                     "**HTML report:** "+str(report)+"\n\n"
                     "**Figures:** "+str(len(ctx.figures))
                     +" · **Summary tables:** "+str(len(ctx.tables))
                     +"\n\nNo raw participant-level rows have been exported."))
    return report
