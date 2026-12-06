# Evaluation and simulation workflows

## Operational notebook

Execute 0_eval_fw.ipynb in a clean kernel. Configure DATASET (cvd, diabetes or custom), SOURCES and the decision parameters in the configuration cell.

| Setting | Current project configuration |
|---|---|
| Source selection | Generator, campaign and replicate; explicit path; file pattern; or campaign |
| MAX_ROWS | None; use every available observation |
| REQUIRE_MILLION_ROWS | True for project research outputs |
| B | 200 for exploratory runs; 1,000 recommended for the final comparisons |
| B_SCALE | 100 for exploratory runs; 200 recommended for final comparisons |
| ALPHA | 0.05 |
| DECISION_REFERENCE_METHOD | bootstrap; descriptive empirical reference |
| RUN_HELLINGER / RUN_OCCUPANCY | True; revised candidate panel |
| RUN_EXTENDED_PAIRWISE / RUN_EXTENDED_HIGHER / RUN_AD | False; optional comparative diagnostics |

The development sample determines fixed representations and the reference logistic learner. The held-out test sample is divided into calibration and audit subsets. Direct diagnostics use calibration resampling; decision reference models use development resamples. Observed comparisons use the audit subset. The diabetes preparation uses patient-grouped development/test splitting. The subsequent calibration/audit split and bootstrap assume independent rows; patient-group-aware calibration remains a methodological limitation.

Custom input uses CUSTOM_TRAIN (a list of development files), CUSTOM_TEST (an independent evaluation file), CUSTOM_NUMERIC, CUSTOM_CATEGORICAL and CUSTOM_TARGET. Provide synthetic source paths through SOURCES. CSV and TSV are supported; Parquet requires the optional dependency. Input tables must share the selected schema and contain finite numerical values and complete categories.

### Data preparation

Acquire the original datasets from the sources in the root README, verify their terms and place them at:

    cvd/data/raw/cvd/cardio_train.csv
    diabetes/data/raw/diabetes_1999_2008/diabetic_data.csv

From the repository root, execute:

    python cvd/src/prepare_cvd.py
    python cvd/src/prepare_cvd_v2_nodbp.py
    python diabetes/src/prepare_diabetes.py

The resulting train.csv, tune.csv, test.csv, schema.json and manifest.json are written to cvd/data/processed/cvd_v2_nodbp and diabetes/data/processed/diabetes_v1. CVD v2 preserves cohort screening inherited from v1, including the original DBP-based exclusions. Preparation scripts protect existing frozen outputs. The source and processed datasets remain local.

The project source selector expects synthetic.csv at:

    <dataset>/results/generators/<family>/<campaign>/<generator>/<replicate>/final/synthetic.csv

Here family is cvd_v2_fidelity or diabetes_fidelity. Existing research outputs contain one million observations. Alternatively, supply an explicit local synthetic file. The historical campaign scripts and generator environment document the original fitting procedure; they depend on earlier selection manifests, local external repositories and generator-specific dependencies. A clean evaluation installation supports the demonstration, custom evaluation and simulation without those training artefacts. Reproduction of the complete historical fitting campaigns requires the original campaign provenance and settings.

### Reporting

Each run writes diagnostic estimates, settings, source manifests, conditional and triplet details, decision quantities, distribution profiles and execution times under unified_million_outputs/. The final reporting cell generates publication/index.html, compact tables and figures. It can be executed independently using REPORT_RUN_DIR. CSV/LaTeX/PNG/SVG exports accompany the figure captions. Raw diagnostic files retain complete results. Older runs predate Hellinger and partition occupancy; re-execute the evaluation to obtain these estimates.

## Scientific validation

The validation notebook documents the initial pilot and independent follow-up. Its simulation engine uses the frozen pre-selection notebook in archive/08_validation_protocol_20261206.ipynb. The code-cell SHA-256 is recorded in the experiment settings. The frozen notebook contains the exact executed numerical cells; generated outputs have been removed. The archived confirmatory Python implementation preserves the historical simulation source.

Profiles include smoke, pilot, confirmatory, final and sample_size. The completed confirmatory study uses 3 calibration blocks, 1,000 reference replications and 40 distortion trials at each tested severity for each block. The extended final and sample-size profiles remain available. Select mechanisms and families in the configuration. For the confirmatory profile, the locked settings from confirmatory_validation.py take precedence.

Independent mechanism execution, using the original follow-up protocol, is available from the evaluation directory:

    python confirmatory_validation.py analytical validation_outputs/new_run/analytical
    python confirmatory_validation.py parity validation_outputs/new_run/parity
    python confirmatory_validation.py cvd validation_outputs/new_run/cvd
    python confirmatory_validation.py diabetes validation_outputs/new_run/diabetes
    python validation_followup_report.py merge validation_outputs/new_run
    python validation_report.py validation_outputs/new_run
    python validation_followup_report.py matched validation_outputs/new_run

For each completed mechanism directory, metric_selection.py runs the core deletion experiment. After all four complete, run metric_selection.py validation_outputs/new_run --summary. Decision calibration experiments use decision_calibration_validation.py; its command-line help describes the block and alternative options. Use new output directories for each experiment.

## Interpretation and provenance

The fixed candidate panel follows the independent addition and deletion study. The combined revised panel and full-scale sample-size sensitivity remain outstanding. The pooled-permutation reference assumes exchangeable training labels and an independent audit sample; fitted generators introduce dependence. The default development-bootstrap decision reference is descriptive. See VALIDATION_PROTOCOL_AND_FINDINGS.md for the complete protocol and interpretation.

Historical construct notebooks, superseded unified implementations and intermediate reports are retained in the local research archive. The current repository exposes the two active notebooks and the frozen validation source. Large results, records and checkpoints are intentionally excluded from Git.


### Reporting terminology

A detected discrepancy is a diagnostic above its empirical reference limit, or a detection under the configured permutation rule. Detection under an independent common-distribution null is termed a false alarm; detection under a known alternative characterises sensitivity. The reference-normalised discrepancy is the observed metric divided by its positive reference limit. Historical CSV column names and archived validation source remain stable for compatibility. Existing saved reports can be regenerated with the revised labels using the reporting functions.
