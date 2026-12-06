# Repository maintenance and reproducibility

## Housekeeping — 6 December 2026

The active research interface comprises 0_eval_fw.ipynb and 1_eval_fw_validation.ipynb and their supporting Python modules. Superseded evaluation notebooks, intermediate unified reports and redundant snapshots were relocated to a local sibling archive, with a relocation manifest and copies of the edited files. The original data, trained checkpoints, synthetic samples, historical reference CSVs and completed evaluation and validation results remain local. The original training scripts retain their source hashes for compatibility with saved manifests.

The active evaluation code received explanatory function and calculation comments. Statically unused imports were removed from supporting modules. Notebook prose and report captions were reviewed for scientific language; damaged LaTeX in the validation notebook was repaired. The active notebooks use repository-relative paths, with an environment override for nonstandard launch locations. The saved notebook outputs were cleared to reduce size, remove embedded local paths and avoid publishing experimental record-level outputs. Existing local HTML reports remain available.

The validation notebook reads the frozen validation kernel in eval_fw/archive/08_validation_protocol_20261206.ipynb. The source-cell fingerprint remains:

    f717d55d3116cdea5d9acfd66f4a0d61d2ebd0131b373a024506e75326020a96

The frozen historical Python implementation is retained separately. Scientific calculations, selected metric settings, sample sizes and completed numerical findings were preserved. The reporting workflow now creates a missing report for a completed simulation and selects figures associated with that run.

## Git preparation

The root .gitignore uses a source allowlist. Data, generated results, model weights, local environment files, logs, caches, third-party checkouts and local compatibility symlinks are excluded. Historical generator source is retained where relevant to provenance and dependency chains. A machine-readable external repository URL and commit inventory is available in external_sources.json.

Before publication, review the candidate file list with:

    git add --dry-run .
    git status --short --untracked-files=all

Avoid force-adding ignored files. Review data licences, code authorship, institutional obligations and the intended software licence. The dependency list records the versions in the tested Python 3.12 environment; installation from a new environment requires independent verification. Full generator reconstruction additionally requires the historical selection manifests and original generator-specific software environments.

## Tests

From the project root, run:

    python tests/smoke.py

The tests execute the active evaluation and validation notebooks with reduced reference budgets and artificial data, generating temporary reports. They check numerical equivalence, the revised metrics, the archived validation kernel, and the end-to-end report workflows. The full-scale research outputs remain separate from these tests.
