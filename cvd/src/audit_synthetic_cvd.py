#!/usr/bin/env python3
"""CVD v1 readiness audit — development data vs exported synthetic samples.

IMPORTANT:
- Audits only TRAIN+TUNE real development data and pre-generated synthetic CSVs.
- Never opens, evaluates, hashes, or inspects the independent real TEST.csv.
- Does NOT perform generator HPO or refitting.
- Reports diagnostic differences, not definitive clinical or privacy validity.
- Output files: results/quality_audit/cvd_v1_20261123/
"""
from __future__ import annotations

import json
import math
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance, spearmanr, chi2_contingency
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"data/processed/cvd_v1"
CAMPAIGN=ROOT/"results/generators/cvd_v1/publication_campaigns/cvd_v1_research_20261123"
TRAINED=CAMPAIGN/"training"
DEST=ROOT/"results/quality_audit/cvd_v1_20261123"
DEST.mkdir(parents=True,exist_ok=True)
SCHEMA=json.loads((SOURCE/"schema.json").read_text())
COLUMNS=SCHEMA["all_columns"]
NUM=SCHEMA["numerical_columns"]
CAT=SCHEMA["categorical_columns"]
TARGET=SCHEMA["target"]
ORDER=[
    "gaussian_copula","chow_liu","mixed_gmm","independent_marginals",
    "tvae","ctgan","tabddpm","ganblrpp",
]
SEED_RUNS=["tuning","replicate_02","replicate_03"]
# Smaller subgroup comparisons require at least these many records in BOTH data.
MIN_SUBGROUP_N=150
N_BOOTSTRAP_CAL=10000
CAL_REPETITIONS=5

def standardise(frame:pd.DataFrame)->pd.DataFrame:
    if list(frame.columns)!=COLUMNS:
        raise ValueError(f"Schema mismatch: {frame.columns.tolist()}")
    out=frame.copy()
    for c in NUM:
        out[c]=pd.to_numeric(out[c],errors="coerce").astype(float)
    for c in CAT:
        vals=pd.to_numeric(out[c],errors="coerce")
        out[c]=vals.map(
            lambda v:str(int(v)) if pd.notna(v) and float(v).is_integer()
            else str(v)
        )
    out[TARGET]=pd.to_numeric(out[TARGET],errors="coerce").astype(float)
    return out


def valid_mask(df:pd.DataFrame)->np.ndarray:
    mask=np.ones(len(df),dtype=bool)
    for c in NUM:
        mask &= np.isfinite(df[c].to_numpy(dtype=float))
    for c,allowed in SCHEMA["category_levels"].items():
        mask &= df[c].isin(allowed).to_numpy()
    mask &= df[TARGET].isin([0.,1.]).to_numpy()
    return mask


def bmi(df:pd.DataFrame)->np.ndarray:
    with np.errstate(invalid="ignore",divide="ignore"):
        return df["weight_kg"].to_numpy(dtype=float) /(
            df["height_cm"].to_numpy(dtype=float)/100
        )**2


def screening(df:pd.DataFrame)->dict:
    bounds=SCHEMA["screening_bounds"]
    flags={}
    for col in ["age_years","height_cm","weight_kg","sbp","dbp"]:
        flags[col+"_out_of_bounds"]=~df[col].between(*bounds[col]).to_numpy()
    bmi_values=bmi(df)
    flags["bmi_derived_out_of_bounds"]=~(
        (bmi_values>=bounds["bmi_derived"][0])&
        (bmi_values<=bounds["bmi_derived"][1])
    )
    flags["sbp_not_above_dbp"]=~(
        df["sbp"].to_numpy(dtype=float)>df["dbp"].to_numpy(dtype=float)
    )
    flags["any_screening_failure"]=np.logical_or.reduce(list(flags.values()))
    return {name:int(arr.sum()) for name,arr in flags.items()}


def full_row_hashes(df:pd.DataFrame)->pd.Series:
    # Canonicalise dtype across real/synthetic without rounding actual values.
    # Hash collisions are theoretically possible; treat as candidate matches.
    return pd.util.hash_pandas_object(
        df[COLUMNS].astype({c:"float64" for c in NUM+[TARGET]}),
        index=False,
    )


def marginal_metrics(reference:pd.DataFrame,candidate:pd.DataFrame):
    percol=[]
    for c in NUM:
        a=reference[c].to_numpy(dtype=float)
        b=candidate[c].to_numpy(dtype=float)
        a=a[np.isfinite(a)];b=b[np.isfinite(b)]
        if not len(a) or not len(b):
            percol.append({"column":c,"type":"numeric","normalized_w1":None,
                           "ks":None,"tail_q01_delta":None,
                           "tail_q99_delta":None,"cat_tv":None,"js_distance":None})
            continue
        iqr=np.subtract(*np.percentile(a,[75,25]))
        scale=max(float(iqr),1.)
        percol.append({
            "column":c,"type":"numeric",
            "normalized_w1":float(wasserstein_distance(a,b)/scale),
            "ks":float(ks_2samp(a,b,method="asymp").statistic),
            "tail_q01_delta":float((np.quantile(b,.01)-np.quantile(a,.01))/scale),
            "tail_q99_delta":float((np.quantile(b,.99)-np.quantile(a,.99))/scale),
            "cat_tv":None,"js_distance":None,
        })
    for c in CAT+[TARGET]:
        if c==TARGET:
            a=reference[c].astype("Int64").astype(str)
            b=candidate[c].astype("Int64").astype(str)
        else:
            a=reference[c]
            b=candidate[c]
        vals=sorted(set(a)|set(b))
        pa=a.value_counts(normalize=True).reindex(vals,fill_value=0).to_numpy()
        pb=b.value_counts(normalize=True).reindex(vals,fill_value=0).to_numpy()
        percol.append({
            "column":c,"type":"categorical",
            "normalized_w1":None,"ks":None,
            "tail_q01_delta":None,"tail_q99_delta":None,
            "cat_tv":float(np.abs(pa-pb).sum()*.5),
            "js_distance":float(jensenshannon(pa,pb,base=2)),
        })
    return percol


def cramers_v(frame:pd.DataFrame,c1:str,c2:str)->float:
    # Uncorrected Cramér V. Same formula used for dev and synthetic;
    # bias-corrected version would make absolute values less comparable
    # when cells are very small.
    ct=pd.crosstab(frame[c1],frame[c2])
    if min(ct.shape)<2:return 0.
    try:
        chi2=chi2_contingency(ct,correction=False)[0]
        return float(np.sqrt(chi2/(ct.values.sum()*(min(ct.shape)-1))))
    except ValueError:
        return float("nan")


def dependencies(ref:pd.DataFrame,syn:pd.DataFrame)->dict:
    numeric_cols=NUM+[TARGET]
    corr_ref=ref[numeric_cols].corr(method="spearman")
    corr_syn=syn[numeric_cols].corr(method="spearman")
    mask=np.triu(np.ones_like(corr_ref,dtype=bool),k=1)
    abs_err=np.abs(corr_ref.to_numpy()[mask]-corr_syn.to_numpy()[mask])
    cats=CAT+[TARGET]
    cv_errors=[]
    for i,c in enumerate(cats):
        for d in cats[i+1:]:
            cv_errors.append(abs(cramers_v(ref,c,d)-cramers_v(syn,c,d)))
    return {
        "mean_abs_spearman_diff":float(np.nanmean(abs_err)),
        "max_abs_spearman_diff":float(np.nanmax(abs_err)),
        "mean_abs_cramers_v_diff":float(np.nanmean(cv_errors)),
        "max_abs_cramers_v_diff":float(np.nanmax(cv_errors)),
        "rho_sbp_dbp_real":float(corr_ref.loc["sbp","dbp"]),
        "rho_sbp_dbp_synthetic":float(corr_syn.loc["sbp","dbp"]),
        "rho_age_cardio_real":float(corr_ref.loc["age_years",TARGET]),
        "rho_age_cardio_synthetic":float(corr_syn.loc["age_years",TARGET]),
    }


def joint_analysis(df:pd.DataFrame)->dict:
    """Predeclared simple joint risk-factor and outcome summaries.

    No causal or prospective CVD inference. Source outcome is observed
    cross-sectional CVD status; BMI is derived from height and weight.
    """
    data=df.copy(deep=False)
    age=data["age_years"].to_numpy(dtype=float)
    bp=data["sbp"].to_numpy(dtype=float)
    obese=bmi(data)>=30
    highbp=bp>=140
    highchol=data["cholesterol"].eq("3").to_numpy()
    older=age>=55
    current_smoker=data["smoking"].eq("1").to_numpy()
    y=data[TARGET].to_numpy(dtype=float)
    out={
        "obesity_share":float(np.mean(obese)),
        "high_sbp_share":float(np.mean(highbp)),
        "cholesterol_3_share":float(np.mean(highchol)),
        "joint_obese_and_high_sbp_share":float(np.mean(obese & highbp)),
        "triple_obese_sbp_chol3_share":float(np.mean(obese & highbp & highchol)),
        "cardio_prevalence":float(np.mean(y==1)),
        "cardio_if_high_sbp":float(np.mean(y[highbp])),
        "cardio_if_not_high_sbp":float(np.mean(y[~highbp])),
        "cardio_if_cholesterol3":float(np.mean(y[highchol])),
        "cardio_if_cholesterol1":float(np.mean(y[data["cholesterol"].eq("1").to_numpy()])),
        "cardio_if_older":float(np.mean(y[older])),
        "cardio_if_younger":float(np.mean(y[~older])),
        "older_share":float(np.mean(older)),
    }
    out["high_sbp_cardio_risk_difference"]=(
        out["cardio_if_high_sbp"]-out["cardio_if_not_high_sbp"]
    )
    out["chol3_vs_chol1_cardio_risk_difference"]=(
        out["cardio_if_cholesterol3"]-out["cardio_if_cholesterol1"]
    )
    for suffix,group in [
        ("older",older),("younger",~older),
        ("smoker",current_smoker),("non_smoker",~current_smoker),
    ]:
        out["n_"+suffix]=int(group.sum())
        out["joint_obese_high_sbp_given_"+suffix]=float(
            np.mean((obese & highbp)[group])
        ) if group.sum()>=MIN_SUBGROUP_N else float("nan")
        out["triple_given_"+suffix]=float(
            np.mean((obese & highbp & highchol)[group])
        ) if group.sum()>=MIN_SUBGROUP_N else float("nan")
    return out


def sample_discrimination(ref:pd.DataFrame,syn:pd.DataFrame,seed:int=42)->float:
    # Preliminary diagnostic ONLY, never use to select or claim privacy.
    rng=np.random.default_rng(seed)
    count=min(5000,len(ref),len(syn))
    r=ref.iloc[rng.choice(len(ref),size=count,replace=False)].copy()
    s=syn.iloc[rng.choice(len(syn),size=count,replace=False)].copy()
    full=pd.concat([r,s],ignore_index=True)
    numeric=full[NUM+[TARGET]].copy()
    cat=pd.get_dummies(full[CAT].astype(str),dtype=float)
    x=pd.concat([numeric,cat],axis=1)
    y=np.r_[np.zeros(count,dtype=int),np.ones(count,dtype=int)]
    train_idx,test_idx=train_test_split(np.arange(len(x)),
        test_size=.30,stratify=y,random_state=seed)
    model=HistGradientBoostingClassifier(max_iter=70,
        max_leaf_nodes=15,learning_rate=.10,l2_regularization=2.,
        random_state=seed)
    model.fit(x.iloc[train_idx],y[train_idx])
    pred=model.predict_proba(x.iloc[test_idx])[:,1]
    return float(roc_auc_score(y[test_idx],pred))


def one_run(reference,hashset,model,run,baseline_stats):
    manifest=TRAINED/model/run/"final_manifest.json"
    file=TRAINED/model/run/"final/synthetic.csv"
    if not manifest.is_file() or not file.is_file():
        return None,None,None
    meta=json.loads(manifest.read_text())
    actual=standardise(pd.read_csv(file))
    if len(actual)!=meta.get("synthetic_n",0):
        raise AssertionError("Unexpected sample count "+str(file))
    valid=valid_mask(actual)
    counts=screening(actual)
    percol=marginal_metrics(reference,actual)
    p=pd.DataFrame(percol)
    deps=dependencies(reference,actual)
    joint=joint_analysis(actual)
    overlap=full_row_hashes(actual).isin(hashset).mean()
    duplicate=actual.duplicated().mean()
    real_joint=baseline_stats["joint"]
    event_errors={
        "joint_obese_high_sbp_abs_error":abs(
            joint["joint_obese_and_high_sbp_share"]-
            real_joint["joint_obese_and_high_sbp_share"]
        ),
        "joint_triple_abs_error":abs(
            joint["triple_obese_sbp_chol3_share"]-
            real_joint["triple_obese_sbp_chol3_share"]
        ),
        "joint_older_conditional_abs_error":abs(
            joint["joint_obese_high_sbp_given_older"]-
            real_joint["joint_obese_high_sbp_given_older"]
        ),
        "cardio_given_high_sbp_abs_error":abs(
            joint["cardio_if_high_sbp"]-real_joint["cardio_if_high_sbp"]
        ),
    }
    precision={}
    for c in ["height_cm","weight_kg","sbp","dbp"]:
        vals=actual[c].to_numpy(dtype=float)
        precision[c+"_noninteger_share"]=float(
            (~np.isclose(vals,np.round(vals),atol=1e-8)).mean()
        )
    record={
        "model":model,"run":run,"is_negative_control":model=="independent_marginals",
        "rows":len(actual),"columns":len(actual.columns),
        "n_missing":int(actual.isna().sum().sum()),
        "schema_invalid_fraction":float(1-valid.mean()),
        "operational_rule_failure_fraction":counts["any_screening_failure"]/len(actual),
        "synthetic_internal_duplicate_fraction":float(duplicate),
        "exact_row_overlap_with_development_fraction":float(overlap),
        "mean_numeric_normalized_wasserstein":float(p["normalized_w1"].mean()),
        "max_numeric_normalized_wasserstein":float(p["normalized_w1"].max()),
        "mean_numeric_ks":float(p["ks"].mean()),
        "mean_categorical_TV":float(p["cat_tv"].mean()),
        "max_categorical_TV":float(p["cat_tv"].max()),
        "max_tv_categorical_column":p.set_index("column")["cat_tv"].idxmax(),
        "mean_abs_spearman_difference":deps["mean_abs_spearman_diff"],
        "max_abs_spearman_difference":deps["max_abs_spearman_diff"],
        "mean_abs_cramersV_difference":deps["mean_abs_cramers_v_diff"],
        "rho_sbp_dbp_real":deps["rho_sbp_dbp_real"],
        "rho_sbp_dbp_synthetic":deps["rho_sbp_dbp_synthetic"],
        "cardio_prevalence_real":baseline_stats["joint"]["cardio_prevalence"],
        "cardio_prevalence_synthetic":joint["cardio_prevalence"],
        "cardio_prevalence_error_pp":100*(
            joint["cardio_prevalence"]-real_joint["cardio_prevalence"]
        ),
        "tune_Brier_selection_objective":meta["best_tune_objective"],
        "training_failed_hpo_trials":None,
        "trained_checkpoint_exported":True,
        **event_errors,**precision,**{
            "violations_"+key:val for key,val in counts.items()
        },
    }
    for col in NUM:
        metrics=p[p["column"]==col].iloc[0]
        record[col+"_normalised_W1"]=metrics["normalized_w1"]
        record[col+"_KS"]=metrics["ks"]
    for col in CAT+[TARGET]:
        metrics=p[p["column"]==col].iloc[0]
        record[col+"_categorical_TV"]=metrics["cat_tv"]
    column_detail=p.assign(model=model,run=run)
    return record,column_detail,joint


def quick_summary(ref:pd.DataFrame,candidate:pd.DataFrame)->dict:
    # Fixed-size noise calibration only, NOT clinical diagnostic thresholds.
    p=pd.DataFrame(marginal_metrics(ref,candidate))
    corr_ref=ref[NUM+[TARGET]].corr(method="spearman").to_numpy()
    corr_can=candidate[NUM+[TARGET]].corr(method="spearman").to_numpy()
    upper=np.triu_indices(len(NUM)+1,1)
    return {
        "normalized_W1":float(p["normalized_w1"].mean()),
        "categorical_TV":float(p["cat_tv"].mean()),
        "numeric_spearman_diff":float(np.mean(np.abs(
            corr_ref[upper]-corr_can[upper]))),
    }


def reference_calibration(real_train,real_tune,synthetic_by_model):
    rng=np.random.default_rng(20261123)
    real_real=[]
    candidate_cal={}
    for iteration in range(CAL_REPETITIONS):
        ix=rng.choice(len(real_train),size=N_BOOTSTRAP_CAL,replace=False)
        iy=rng.choice(len(real_tune),size=N_BOOTSTRAP_CAL,replace=False)
        x=real_train.iloc[ix]
        y=real_tune.iloc[iy]
        real_real.append({"draw":iteration,
                          **quick_summary(x,y),"comparison":"real_real"})
        for model,syn in synthetic_by_model.items():
            iz=rng.choice(len(syn),size=N_BOOTSTRAP_CAL,replace=False)
            res=quick_summary(x,syn.iloc[iz])
            candidate_cal.setdefault(model,[]).append({
                "draw":iteration,**res,"comparison":model
            })
    frame=pd.DataFrame(real_real+[
        record for series in candidate_cal.values() for record in series
    ])
    frame.to_csv(DEST/"matched_n_reference_calibration.csv",index=False)
    return frame


def real_real_detection_baseline(real_train,real_tune):
    return sample_discrimination(real_train,real_tune,seed=2026)


def plot_audit(aggregates:pd.DataFrame,calibration:pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plot=aggregates.copy()
    names=[x.replace("_"," ").title() for x in plot["model"]]

    metrics=[
        ("mean_operational_failure","Screening-rule failure (development reference: 0%)",
         "Share of generated rows",True,"screening_rule_failure.png"),
        ("mean_categorical_TV","Categorical marginal total variation",
         "Mean TV over 7 categorical fields",False,"categorical_total_variation.png"),
        ("mean_numeric_normalized_W1","Numerical Wasserstein distance / IQR",
         "Mean over 5 numerical variables",False,"numerical_wasserstein.png"),
        ("mean_abs_spearman_difference","Pairwise numerical dependence error",
         "Mean absolute Spearman difference",False,"spearman_difference.png"),
        ("mean_joint_obese_high_sbp_abs_error","Joint obesity-and-hypertension prevalence error",
         "Absolute difference in proportion",False,"joint_outcome_error.png"),
        ("mean_discriminator_auc","Real–synthetic distinguishability",
         "Diagnostic AUROC (0.5 = chance)",False,"real_synthetic_discriminator.png"),
    ]
    for column,title,ylabel,is_percent,file in metrics:
        fig,ax=plt.subplots(figsize=(10,4.4))
        values=plot[column].astype(float).values
        ax.bar(np.arange(len(names)),values)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names,rotation=30,ha="right",fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",alpha=.2)
        if is_percent:ax.yaxis.set_major_formatter(PercentFormatter(1))
        if column=="mean_discriminator_auc":
            ax.axhline(.5,linestyle="--",linewidth=1)
        fig.tight_layout()
        fig.savefig(DEST/file,dpi=140,bbox_inches="tight")
        plt.close(fig)
    real_real=calibration[calibration.comparison=="real_real"]
    compare=calibration.groupby("comparison",as_index=False).agg(
        normalized_W1=("normalized_W1","mean"),
        categorical_TV=("categorical_TV","mean"),
        numeric_spearman_diff=("numeric_spearman_diff","mean"),
    )
    compare.to_csv(DEST/"matched_n_reference_summary.csv",index=False)


def evaluate_all():
    # Never open test.csv. Deliberate hardcoded development paths.
    train=standardise(pd.read_csv(SOURCE/"train.csv"))
    tune=standardise(pd.read_csv(SOURCE/"tune.csv"))
    real=pd.concat([train,tune],ignore_index=True)
    real_mask=valid_mask(real)
    assert real_mask.all(),("Unexpected invalid rows in development data")
    baseline={
        "schema":SCHEMA,"n_train":len(train),"n_tune":len(tune),
        "n_development":len(real),
        "joint":joint_analysis(real),
        "numerical_describe":real[NUM].describe().to_dict(),
        "screening_violations":screening(real),
    }
    (DEST/"real_development_reference.json").write_text(
        json.dumps(baseline,indent=2)+"\n"
    )
    hashes=set(full_row_hashes(real).to_numpy())
    rows=[]
    detail=[]
    jointrows=[{"model":"REAL_DEVELOPMENT","run":"train+tune",
                **baseline["joint"]}]
    synthfirst={}
    for model in ORDER:
        for run in SEED_RUNS:
            if run!="tuning" and model=="independent_marginals":
                continue
            print("AUDITING",model,run,flush=True)
            report,cols,joint=one_run(real,hashes,model,run,baseline)
            if report is None:
                continue
            rows.append(report)
            detail.append(cols)
            jointrows.append({"model":model,"run":run,**joint})
            if run=="tuning":
                synthfirst[model]=standardise(pd.read_csv(
                    TRAINED/model/run/"final/synthetic.csv"
                ))
    full=pd.DataFrame(rows)
    if len(full)!=22:
        print("WARNING: Expected 22 fitted sets; found",len(full),flush=True)
    for model in ORDER:
        tuning=TRAINED/model/"tuning"
        history=json.loads((tuning/"hpo_trials.json").read_text())
        failures=sum("FAIL" in x["state"] for x in history)
        complete=sum("COMPLETE" in x["state"] for x in history)
        full.loc[full.model==model,"training_failed_hpo_trials"]=failures
        full.loc[full.model==model,"training_successful_hpo_trials"]=complete
        full.loc[full.model==model,"training_total_hpo_trials"]=len(history)
        files=[TRAINED/model/r/"final/synthetic.csv"
               for r in SEED_RUNS
               if (TRAINED/model/r/"final/synthetic.csv").exists()]
        digest=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        full.loc[full.model==model,"identical_seed_exports"]=(
            len(digest)>1 and len(set(digest))==1
        )
    # Important: discriminate synthetic vs REAL only; never use held-out TEST.
    for model,frame in synthfirst.items():
        print("DISCRIMINATOR",model,flush=True)
        auc=sample_discrimination(real,frame,seed=20261123)
        full.loc[full.model==model,"diagnostic_real_synth_AUC"]=auc

    print("CALIBRATING_REFERENCE",flush=True)
    cal=reference_calibration(train,tune,synthfirst)
    baseline_discriminator=real_real_detection_baseline(train,tune)
    print("REAL_REAL_DISCRIMINATOR_AUC",baseline_discriminator,flush=True)

    full.to_csv(DEST/"per_run_quality_metrics.csv",index=False)
    pd.concat(detail,ignore_index=True).to_csv(
        DEST/"per_column_marginal_metrics.csv",index=False
    )
    pd.DataFrame(jointrows).to_csv(
        DEST/"prespecified_joint_risk_factor_metrics.csv",index=False
    )
    aggregated=[]
    for model,sub in full.groupby("model",sort=False):
        record={
            "model":model,"n_fitted_outputs":len(sub),
            "tuning_Brier_objective":float(sub.iloc[0]["tune_Brier_selection_objective"]),
            "HPO_failures":int(sub.iloc[0]["training_failed_hpo_trials"]),
            "HPO_completions":int(sub.iloc[0]["training_successful_hpo_trials"]),
            "identical_seed_exports":bool(sub.iloc[0]["identical_seed_exports"]),
            "mean_operational_failure":float(sub["operational_rule_failure_fraction"].mean()),
            "range_operational_failure":float(
                sub["operational_rule_failure_fraction"].max()-
                sub["operational_rule_failure_fraction"].min()
            ),
            "mean_numeric_normalized_W1":float(
                sub["mean_numeric_normalized_wasserstein"].mean()
            ),
            "mean_categorical_TV":float(sub["mean_categorical_TV"].mean()),
            "mean_abs_spearman_difference":float(
                sub["mean_abs_spearman_difference"].mean()
            ),
            "mean_abs_cramersV_difference":float(
                sub["mean_abs_cramersV_difference"].mean()
            ),
            "mean_joint_obese_high_sbp_abs_error":float(
                sub["joint_obese_high_sbp_abs_error"].mean()
            ),
            "mean_joint_older_conditional_abs_error":float(
                sub["joint_older_conditional_abs_error"].mean()
            ),
            "mean_cardio_prevalence_error_pp":float(
                sub["cardio_prevalence_error_pp"].mean()
            ),
            "min_cardio_prevalence_error_pp":float(
                sub["cardio_prevalence_error_pp"].min()
            ),
            "max_cardio_prevalence_error_pp":float(
                sub["cardio_prevalence_error_pp"].max()
            ),
            "mean_exact_overlap_fraction":float(
                sub["exact_row_overlap_with_development_fraction"].mean()
            ),
            "mean_duplicate_within_synth_fraction":float(
                sub["synthetic_internal_duplicate_fraction"].mean()
            ),
            "mean_discriminator_auc":float(
                sub.iloc[0]["diagnostic_real_synth_AUC"]
            ),
            "development_comparison_only":True,
        }
        aggregated.append(record)
    agg=pd.DataFrame(aggregated)
    agg.to_csv(DEST/"model_quality_summary.csv",index=False)
    plot_audit(agg,cal)

    runstats={
        "created_utc":pd.Timestamp.now(tz="UTC").isoformat(),
        "n_real_development":len(real),
        "n_generated_sets":len(full),
        "models":ORDER,
        "test_file_opened":False,
        "real_real_discriminator_AUC":baseline_discriminator,
        "model_auc_role":"Exploratory distinguishability only, not privacy or inferential testing",
        "reference_calibration":"Matched n=10k draws from TRAIN and TUNE, 5 repetitions; benchmarks are descriptive, not universal thresholds",
        "marginal_numeric_distance":"1D Wasserstein / max(real IQR,1) and 2-sample KS",
        "categorical_distance":"TV=0.5*sum absolute category probability difference",
        "spear_diagnostic":"Mean absolute numeric+outcome Spearman pair difference",
        "cramers_diagnostic":"Mean absolute uncorrected Cramer's V over 7 categorical variables",
        "privacy_diagnostic":"Exact-row overlap not membership-inference proof; nearest neighbour and adversarial risk require further analysis",
        "population_inference_warning":"Cross-sectional, near-balanced CVD-status label; not 10-year incidence or population prevalence",
        "hpo_selection_warning":"Real TUNE score is optimistically selected; not independent test",
    }
    (DEST/"audit_metadata.json").write_text(json.dumps(runstats,indent=2)+"\n")
    print("AGGREGATE_QUALITY")
    with pd.option_context("display.width",250,"display.max_columns",16):
        print(agg[[
            "model","HPO_completions","HPO_failures",
            "mean_operational_failure","mean_numeric_normalized_W1",
            "mean_categorical_TV","mean_abs_spearman_difference",
            "mean_joint_obese_high_sbp_abs_error","mean_discriminator_auc",
            "mean_cardio_prevalence_error_pp","identical_seed_exports",
        ]].round(4).to_string(index=False))
    print("REFERENCE_CALIBRATION")
    print(cal.groupby("comparison").agg(
        W1_mean=("normalized_W1","mean"),
        TV_mean=("categorical_TV","mean"),
        spearman_mean=("numeric_spearman_diff","mean"),
    ).round(5).to_string())
    print("AUDIT_OUTPUT",DEST)
    return agg,full,cal


if __name__=="__main__":
    evaluate_all()
