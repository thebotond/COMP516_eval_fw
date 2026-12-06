#!/usr/bin/env python3
"""Write a documented and reproducible CVD synthetic-data audit report.

Uses only the completed development-data audit CSVs, not the real TEST file.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_DEFLATED

import pandas as pd
import mistune

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/quality_audit/cvd_v1_20261123"
agg=pd.read_csv(OUT/"model_quality_summary.csv")
runs=pd.read_csv(OUT/"per_run_quality_metrics.csv")
cols=pd.read_csv(OUT/"per_column_marginal_metrics.csv")
block=pd.read_csv(OUT/"block_conditional_summary.csv")
joints=pd.read_csv(OUT/"prespecified_joint_risk_factor_metrics.csv")
cal=pd.read_csv(OUT/"matched_n_reference_summary.csv")
reference=json.loads((OUT/"real_development_reference.json").read_text())
metadata=json.loads((OUT/"audit_metadata.json").read_text())
index=agg.set_index("model")
cases=["tabddpm","chow_liu","ctgan","tvae","gaussian_copula","mixed_gmm",
       "independent_marginals","ganblrpp"]
names={
 "tabddpm":"TabDDPM","chow_liu":"Chow–Liu Tree",
 "ctgan":"CTGAN","tvae":"TVAE","gaussian_copula":"Gaussian Copula",
 "mixed_gmm":"Mixed Gaussian–Categorical Mixture",
 "independent_marginals":"Independent Marginals","ganblrpp":"GANBLR++",
}
decision={
 "tabddpm":"PRIMARY EVALUATION CANDIDATE; further independent verification needed",
 "chow_liu":"RESTRICTED STRUCTURAL BASELINE; strong marginals but conditional failures",
 "ctgan":"INCLUDE AS COMPARISON; notable categorical distortion",
 "tvae":"INCLUDE WITH INSTABILITY FLAG; large outcome-prevalence variability",
 "gaussian_copula":"MISSPECIFICATION BENCHMARK; broken independent-seed exports",
 "mixed_gmm":"MISSPECIFICATION BENCHMARK; strong numerical measurement artefacts",
 "independent_marginals":"DELIBERATE NEGATIVE CONTROL; not credible synthetic substitute",
 "ganblrpp":"REJECT AS CREDIBLE TRAINED GENERATOR; retain only labelled failure control",
}
lines=[]
def add(s=""):
    lines.append(s)

def markdown_table(frame):
    """Format simple report tables without requiring optional tabulate."""
    columns=[str(c) for c in frame.columns]
    rows=[
        [str(value).replace("|"," / ").replace("\\n"," ")
         for value in row]
        for row in frame.itertuples(index=False,name=None)
    ]
    return "\n".join(
        ["| "+" | ".join(columns)+" |",
         "| "+" | ".join("---" for _ in columns)+" |"]
        +["| "+" | ".join(row)+" |" for row in rows]
    )

add("# CVD synthetic-data quality and study-readiness audit")
add("")
add("Prepared: "+datetime.now(timezone.utc).strftime("%d %B %Y, %H:%M UTC"))
add("")
add("**Training campaign:** cvd_v1_research_20261123")
add("")
add("**Reference:** 54,723 real TRAIN+TUNE records; 12 fields.")
add("")
add("**Generated:** 22 synthetic datasets, each with 54,723 records, across eight methods/controls.")
add("")
add("**The real TEST set was not opened or used in this audit.**")
add("")
add("## Executive conclusion")
add("")
add("All eight scheduled methods completed their training campaign and exported their models.")
add("All 22 generated datasets have the correct columns, record counts, zero missing")
add("values and no invalid category codes. This proves basic ingestibility, not statistical validity.")
add("")
add("**They are ready to be examined by a synthetic-data evaluation framework,")
add("but they are not all high-quality synthetic data.** Several are useful")
add("specifically because they fail different evaluation dimensions.")
add("")
add("TabDDPM is the strongest provisional overall fidelity candidate.")
add("Chow–Liu has excellent marginals but important conditional errors.")
add("CTGAN and TVAE provide informative but distorted neural baselines.")
add("Gaussian Copula and Mixed GMM are useful parametric-misspecification cases.")
add("Independent Marginals intentionally destroys dependencies.")
add("GANBLR++ in its current fitted implementation is not acceptable as a")
add("credible high-quality generator; only five of 24 HPO candidates completed.")
add("")
add("## 1. Comparison of observed diagnostics")
add("")
summary=[]
for m in cases:
    r=index.loc[m]
    summary.append({
      "Model":names[m],
      "Screening failures":f"{r.mean_operational_failure*100:.1f}%",
      "Numeric W1/IQR":f"{r.mean_numeric_normalized_W1:.3f}",
      "Categorical TV":f"{r.mean_categorical_TV:.3f}",
      "Mean Spearman error":f"{r.mean_abs_spearman_difference:.3f}",
      "Classifier AUROC":f"{r.mean_discriminator_auc:.3f}",
    })
add(markdown_table(pd.DataFrame(summary)))
add("")
add("### Interpretation of these metrics")
add("")
add("- Screening failures: fraction violating any initial project screening")
add("  bound (age 30–65, height 135–210, weight 35–200, SBP 85–220,")
add("  DBP 45–130, BMI 15–60, SBP greater than DBP). These are NOT validated")
add("  clinical reference ranges.")
add("- Numeric W1/IQR: mean one-dimensional Wasserstein-1 distance divided")
add("  by the real IQR, using scale max(IQR, 1), over five numerical features.")
add("- Categorical TV: mean total-variation difference over six coded")
add("  categorical predictors and cross-sectional CVD status.")
add("- Mean Spearman error: mean absolute pairwise Spearman correlation")
add("  difference across numerical predictors plus binary status.")
add("- Classifier AUROC: gradient boosting classifier separating 5,000")
add("  real-development and 5,000 synthetic observations, using a random")
add("  70:30 train/test split (same predefined seed for every model).")
add("  Closer to 0.5 means this classifier finds them harder to distinguish.")
add("  It is NOT a proof of similarity, privacy, or deployability.")
add("")
rr=cal.loc[cal.comparison=="real_real"].iloc[0]
add("Real–real reference diagnostics (TRAIN vs TUNE, matched 10,000-row")
add("samples, five draws): mean W1/IQR = "+f"{rr.normalized_W1:.3f}"+",")
add("mean categorical TV = "+f"{rr.categorical_TV:.3f}"+", mean")
add("Spearman discrepancy = "+f"{rr.numeric_spearman_diff:.3f}"+".")
add("The real–real classifier AUROC is "+
    f"{metadata['real_real_discriminator_AUC']:.3f}"+".")
add("These are descriptive noise references, not statistical test cut-offs.")
add("")
for file,caption in [
 ("numerical_wasserstein.png","Normalized numerical marginal differences"),
 ("categorical_total_variation.png","Categorical distribution differences"),
 ("spearman_difference.png","Pairwise numerical dependency errors"),
 ("real_synthetic_discriminator.png","Real versus synthetic distinguishability"),
 ("screening_rule_failure.png","Operational screening-rule failures"),
 ("joint_outcome_error.png","Prespecified joint-outcome prevalence errors"),
]:
    add("### "+caption)
    add("")
    add("!["+caption+"]("+file+")")
    add("")
add("## 2. Model-specific readiness decisions")
add("")
for m in cases:
    r=index.loc[m]
    subset=runs[runs.model==m]
    add("### "+names[m]+" — "+decision[m])
    add("")
    add("Results across "+str(len(subset))+" fitted output(s): "+
        "operational failures "+f"{r.mean_operational_failure*100:.2f}%"+","+
        " numeric W1/IQR "+f"{r.mean_numeric_normalized_W1:.3f}"+","+
        " category TV "+f"{r.mean_categorical_TV:.3f}"+","+
        " Spearman error "+f"{r.mean_abs_spearman_difference:.3f}"+".")
    if m=="tabddpm":
        add("Categorical and pairwise relationships are comparatively well")
        add("preserved, with classifier AUROC close to chance (0.540).")
        add("Nevertheless, inverse-quantile reconstruction can create")
        add("heaping/boundary pileup. Within-synthetic duplicate records")
        add("occur in approximately "+f"{100*r.mean_duplicate_within_synth_fraction:.2f}%"+
            " of rows; this is NOT a membership-inference finding.")
        add("In its first sample, SBP=120 is about 46.4% versus 40.3%")
        add("in real development; DBP=80 is 58.2% versus 50.6%.")
    elif m=="chow_liu":
        q=joints[(joints.model==m)&(joints.run=="tuning")].iloc[0]
        add("Marginals are exceptionally close to development data.")
        add("But P(CVD=1 | cholesterol code 3) is "+
            f"{q.cardio_if_cholesterol3:.3f}"+
            " versus "+f"{reference['joint']['cardio_if_cholesterol3']:.3f}"+
            " real. Tree factorisation loses important conditional detail.")
    elif m=="ctgan":
        add("First-run cholesterol code-1 frequency is about 64.2%,")
        add("compared with real 74.96%. Smoking prevalence rises to")
        add("around 15.1% compared with 8.8% real. Source/synthetic")
        add("classification is still easy (AUROC around 0.923).")
    elif m=="tvae":
        add("The CVD-status prevalence ranges from "+
            f"{100*subset.cardio_prevalence_synthetic.min():.1f}%"+
            " to "+f"{100*subset.cardio_prevalence_synthetic.max():.1f}%"+
            " across final seeds, compared with real "+
            f"{reference['joint']['cardio_prevalence']*100:.1f}%"+".")
        add("One of 32 allocated Optuna trials was left RUNNING by an")
        add("earlier interruption; 31 completed. The final fitted exports")
        add("were successfully produced and should be treated as")
        add("independent seed draws with uncertain stability.")
    elif m=="gaussian_copula":
        add("Age support errors account for most screening failures.")
        add("The first synthetic sample puts about 2.6% of records at")
        add("SBP=120 vs 40.3% real, and 4.1% at DBP=80 vs 50.6% real.")
        add("The THREE synthetic CSV files are BYTE-IDENTICAL despite")
        add("different nominal seeds. They cannot count as independent")
        add("sampling replications. Correct the seeding and record a")
        add("separate amended campaign before publication.")
    elif m=="mixed_gmm":
        add("Gaussian measurement model smooths away integer heaping.")
        add("More than 99% of synthetic SBP/height values are non-integer")
        add("although the source variables are integer measurements.")
        add("A real-synthetic classifier separates them almost perfectly.")
    elif m=="independent_marginals":
        add("All columns are independently sampled from empirical marginals.")
        add("Good marginals coexist with a major loss of dependencies.")
        add("This is an intended negative control, not a candidate for use")
        add("as a substitute for real observations.")
    elif m=="ganblrpp":
        add("NINETEEN of 24 trials failed due to nonfinite adversarial")
        add("losses (5 completed). Across seeds 22–29% of generated rows")
        add("violate operational screening rules.")
        add("First-run smoking prevalence is ~42.9% vs ~8.8% in the source.")
        add("Categorical levels and many continuous measurements are")
        add("severely distorted, with classifier AUROC about 0.999.")
        add("Investigate the package version, discretisation and sampling")
        add("before considering this model a credible trained baseline.")
        add("For now use it only as a labelled catastrophic-failure example.")
    add("")
add("## 3. Selected multivariate/block-conditional diagnostics")
add("")
add("The preliminary joint-outcome diagnostics use derived BMI ≥30,")
add("SBP ≥140, and cholesterol source code 3; these are NOT")
add("validated ten-year incident cardiovascular risk measures.")
add("")
r=reference["joint"]
for key,label in [
 ("joint_obese_and_high_sbp_share","P(BMI≥30 and SBP≥140)"),
 ("triple_obese_sbp_chol3_share","P(BMI≥30, SBP≥140, cholesterol=3)"),
 ("cardio_if_high_sbp","P(CVD status=1 | SBP≥140)"),
 ("cardio_if_cholesterol3","P(CVD status=1 | cholesterol=3)"),
]:
    add("- Real development "+label+" = "+f"{r[key]:.4f}")
add("")
add("The audit also compares joint-outcome event rates within four")
add("age-group × gender-source-code strata. Gender code meanings were")
add("not inferred. These are useful conditional summaries, not an")
add("estimator of the entire multivariate conditional distribution.")
add("")
bc=block[block.run=="tuning"]
bcs=[]
for m in cases:
    x=bc[bc.model==m].iloc[0]
    bcs.append({
      "Model":names[m],
      "Worst group joint-event abs error":
          f"{x.worst_joint_absolute_error:.3f}",
      "Worst group CVD|high-BP abs error":
          f"{x.worst_cardio_high_bp_error:.3f}",
    })
add(markdown_table(pd.DataFrame(bcs)))
add("")
add("A proper Block-Conditional Fidelity analysis must also estimate")
add("multivariate conditional distributions or justified task-relevant")
add("scores, account for predictor support and calibrate errors against")
add("matched real–real sampling. This audit is a preliminary check only.")
add("")
add("## 4. Replication, privacy and training-stability checks")
add("")
stability=[]
for m in cases:
    x=index.loc[m]
    subset=runs[runs.model==m]
    count= int(x.HPO_completions+x.HPO_failures+(1 if m=="tvae" else 0))
    stability.append({
        "Model":names[m],
        "Complete/attempted Optuna":f"{int(x.HPO_completions)}/{count}",
        "Fitted output sets":int(x.n_fitted_outputs),
        "Generated CVD prevalence range":
          f"{subset.cardio_prevalence_synthetic.min()*100:.1f}–"+
          f"{subset.cardio_prevalence_synthetic.max()*100:.1f}%",
        "Identical seed files?":"YES" if x.identical_seed_exports else "No/NA",
        "Exact row overlap":f"{100*x.mean_exact_overlap_fraction:.3f}%",
    })
add(markdown_table(pd.DataFrame(stability)))
add("")
add("Exact full-record overlap with TRAIN+TUNE was rare or zero in all")
add("samples examined. THIS IS NOT A PROOF OF PRIVACY. A proper privacy")
add("assessment requires nearest-neighbour disclosure, membership/attribute")
add("inference, and an explicit threat model, including rare subgroups.")
add("")
add("Do not silently drop or repair pathological synthetic rows before")
add("fidelity evaluation; report the invalid fraction and consider a")
add("separate, clearly labelled postprocessing experiment if desired.")
add("")
add("## 5. Notebook and dataset audit")
add("")
add("- Notebook 02 is an interactive training/sampling interface for four")
add("  deep and hybrid generators; it is not a full evaluation framework.")
add("- Notebook 03 is a dataset-agnostic exploratory analysis notebook.")
add("  It profiles ONE dataset per execution, not real-versus-synthetic")
add("  multivariate fidelity by itself.")
add("- Notebook 04 is an interactive interface for statistical generators")
add("  and the explicit whole-row-bootstrap privacy-unsafe control.")
add("- Notebook 05 is a read-only optimisation campaign monitor.")
add("- The modelling UI has now been updated to discover saved full")
add("  campaign checkpoints in both modelling notebooks, rather than")
add("  only older preview notebooks. Kernel restart may be required")
add("  if helper modules were imported before the fix.")
add("- The CVD development source is cross-sectional and has near-50%")
add("  CVD status prevalence due to its design. It is NOT representative")
add("  general-population prevalence or prospective 10-year event risk.")
add("- The preprocessing excluded 1,598 of the 70,000 source records")
add("  using project-specific screening thresholds. Report possible")
add("  selection effects and measurement precision assumptions.")
add("- Additional downloaded diabetes, stroke and AML sources are present")
add("  on the PC but were NOT part of this generator training campaign.")
add("  Cross-domain evaluation remains to be performed.")
add("")
add("## 6. Study decision and necessary next steps")
add("")
add("**READY FOR THE EVALUATION-FRAMEWORK STUDY:** YES, as a stratified")
add("benchmark collection of successful, imperfect and deliberate")
add("failure controls, with the present exclusions and caveats.")
add("")
add("**READY AS UNIVERSALLY HIGH-QUALITY, PRIVACY-SAFE OR CLINICALLY")
add("ACCURATE SYNTHETIC DATA:** NO.")
add("")
add("Recommended prepublication steps:")
add("")
add("1. Freeze the completed generated CSVs, package/source versions,")
add("   Optuna trial history and this quality-audit record.")
add("2. Treat GANBLR++ as failed; if retained, label it as an unstable")
add("   fitted implementation, not a successful standard baseline.")
add("3. Fix Gaussian Copula seeding and obtain distinct synthetic sample")
add("   replicates in a documented amended run.")
add("4. Specify the evaluation metrics and testing plan BEFORE consulting")
add("   the final real TEST split. Include real–real references and")
add("   controlled known-truth dependency corruptions.")
add("5. Evaluate univariate, pairwise, LOO and multivariate outcome-block")
add("   conditional fidelity, subgroups, analytic utility, decision utility")
add("   and privacy. Account for multiple comparisons and uncertainty.")
add("6. Once the analysis plan is locked, run a final independent TEST")
add("   evaluation without using those findings for model retuning.")
add("7. Analyse at least one additional domain dataset before claiming")
add("   cross-domain usefulness of the evaluation framework.")
add("")
add("## 7. Reproducibility and outputs")
add("")
add("The audit implementation is in src/audit_synthetic_cvd.py.")
add("It reads real TRAIN+TUNE and the 22 exported synthetic datasets.")
add("It deliberately does not open the real TEST file.")
add("")
add("Run this audit again from the project root:")
add("")
add("    .venv/bin/python src/audit_synthetic_cvd.py")
add("    .venv/bin/python src/build_synthetic_quality_report.py")
add("")
add("Output tables: model_quality_summary.csv, per_run_quality_metrics.csv,")
add("per_column_marginal_metrics.csv, matched_n_reference_calibration.csv,")
add("prespecified_joint_risk_factor_metrics.csv,")
add("age_gender_block_conditional_diagnostics.csv,")
add("block_conditional_summary.csv, real_development_reference.json.")
add("")
add("The analysis makes **no statistical significance, causal,")
add("prospective-event, or privacy guarantees**. All development-comparison")
add("scores are in-sample with respect to final generator fitting.")
add("")
md="\n".join(lines)+"\n"
markdown_path=OUT/"SYNTHETIC_CVD_QUALITY_READINESS_REPORT.md"
markdown_path.write_text(md)
renderer=mistune.create_markdown(plugins=["table","strikethrough","url"])
html_body=renderer(md)
css="""<style>
body{font-family:Arial,Helvetica,sans-serif;max-width:1080px;margin:38px auto;
padding:0 20px;color:#263849;line-height:1.58;}
h1,h2,h3{color:#1b4965;} h2{border-bottom:1px solid #d4e1ea;padding-top:20px;}
table{border-collapse:collapse;display:block;overflow-x:auto;font-size:0.88rem;margin:16px 0;width:100%;}
td,th{border:1px solid #d6e1e9;padding:7px 10px;vertical-align:top;}
th{background:#edf3f8;text-align:left;}tr:nth-child(even){background:#f9fbfd;}
img{max-width:100%;height:auto;margin:12px 0;}
code{background:#ecf2f6;padding:2px 5px;}pre{padding:12px;background:#ecf2f6;}
</style>"""
html_file=OUT/"quality_report.html"
html_file.write_text("<!doctype html><html><head><meta charset='utf-8'><title>"
    "CVD Synthetic Quality Audit</title>"+css+"</head><body>"+
    html_body+"</body></html>")
# Avoid distributing original real rows, complete source train/tune, or raw
# model checkpoints in the audit ZIP.
items=[*OUT.glob("*.png"),*OUT.glob("*.csv"),
       *[f for f in OUT.glob("*.json") if f.name!="audit_package_checksums.json"],
       markdown_path,html_file,
       ROOT/"src/audit_synthetic_cvd.py",
       ROOT/"src/build_synthetic_quality_report.py",
       ROOT/"src/build_synthetic_audit_notebook.py",
       ROOT/"notebooks/06_cvd_synthetic_quality_audit.ipynb"]
manifest=[
    {"path":str(p.relative_to(ROOT)),
     "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
     "size_bytes":p.stat().st_size}
    for p in items if p.is_file()
]
(OUT/"audit_package_checksums.json").write_text(json.dumps(manifest,indent=2)+"\n")
items.append(OUT/"audit_package_checksums.json")
archive=OUT/"CVD_Synthetic_Quality_Audit.zip"
with ZipFile(archive,"w",ZIP_DEFLATED,compresslevel=7) as z:
    for p in items:
        if p.is_file():
            z.write(p,arcname=str(p.relative_to(ROOT)))
with ZipFile(archive) as z:
    assert z.testzip() is None
    count=len(z.namelist())
print("READINESS_REPORT",markdown_path,markdown_path.stat().st_size)
print("READINESS_HTML",html_file,html_file.stat().st_size)
print("AUDIT_PACKAGE",archive,archive.stat().st_size,"files",count)
