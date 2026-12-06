# Reference-calibrated evaluation of synthetic tabular data

A research implementation for evaluating the marginal, pairwise, conditional and third-order statistical fidelity of synthetic tabular data, together with downstream decision utility. The accompanying Monte Carlo study characterises reference calibration, detection sensitivity, localisation and metric selection.

## Repository structure

| Location | Purpose |
|---|---|
| [eval_fw/08_unified_million_evaluation.ipynb](eval_fw/08_unified_million_evaluation.ipynb) | Full-sample generator evaluation |
| [eval_fw/09_framework_validation.ipynb](eval_fw/09_framework_validation.ipynb) | Monte Carlo validation and methodological findings |
| [eval_fw/VALIDATION_PROTOCOL_AND_FINDINGS.md](eval_fw/VALIDATION_PROTOCOL_AND_FINDINGS.md) | Experimental design, results and limitations |
| [eval_fw/README.md](eval_fw/README.md) | Configuration, commands and reproducibility |
| cvd/src/, diabetes/src/ | Dataset preparation and historical generator-training implementations |
| tests/ | Data-independent smoke tests |

The repository contains source code and methodological documentation. Datasets, synthetic samples, fitted models, experimental output directories, local environments and third-party checkouts are excluded. Dataset access and redistribution remain subject to their original terms.

## Installation and first execution

Python 3.12 was used for the reported experiments.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r eval_fw/requirements.txt
    python -m pip check
    python tests/smoke.py
    python -m jupyter lab

Open notebook 08, set DEMO = True, B = 20 and B_SCALE = 20, and execute the cells sequentially. The demonstration generates artificial datasets and requires no clinical records or pretrained generator. Set DEMO = False for the project comparisons.

Notebook 09 defaults to reading saved results. For a data-independent simulation, select PROFILE = 'smoke', MECHANISMS = ['analytical', 'parity'] and RUN_EXPERIMENT = True. For a full simulation with the healthcare-derived mechanisms, provide the processed datasets described in the evaluation README.

Both notebooks resolve the project root from the working directory. EVAL_FW_PROJECT_ROOT can specify the repository location explicitly. The evaluation-only environment uses CPU implementations. Optional PhiK and Parquet support are available through eval_fw/requirements-optional.txt. The historical generator environment has separate dependencies in cvd/requirements.lock.txt.

## Study scope

The CVD outcome is recorded prevalent disease status. The diabetes outcome is recorded 30-day readmission. Decision examples use hypothetical classification costs and allocation constraints. Reference exceedances describe sampling-relative discrepancies; formal inference for fitted synthetic generators requires additional generator-aware validation. The independent simulation study uses four finite-support mechanisms and coarsened healthcare distributions. See the validation record for the revised metric panel, experimental findings and outstanding validation tasks.

## Sources and attribution

- Cardiovascular Disease dataset: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
- Diabetes 130-US hospitals (1999–2008): https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- Morris, White and Crowther (2019), Using simulation studies to evaluate statistical methods, *Statistics in Medicine*, doi:10.1002/sim.8086.
- Vickers and Elkin (2006), Decision curve analysis, *Medical Decision Making*, doi:10.1177/0272989X06295361.
- External model implementations are listed in repository_docs/external_sources.json. Obtain them separately under their respective licences.

A repository-wide software licence has yet to be selected by the author. Review institutional and third-party obligations before public release.
