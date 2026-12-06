# Generative model hyperparameter search specification

**Campaigns:** refined CVD v2 (DBP-free), and diabetes v1 (1999–2008).
**Recorded:** 25 November 2026 (UTC). This is a code-derived specification of the
configured research searches, not a declaration that the full studies have completed.
The prior CVD campaign remains a separate historical experiment.

## 1. Shared selection protocol

Optuna multivariate TPE minimises a weighted feature-fidelity objective.
The sampler seed is 42; startup threshold is min(12, base attempt budget).
Discrete choices below are categorical Optuna suggestions, not evenly spaced
continuous intervals. Learning rate and continuous regularisation searches
explicitly marked log scale are log-uniform float suggestions. Each candidate
fits all TRAIN records with a common fit seed of 481. Two synthetic draws
(use seeds 77481 and 78220 for the initial candidate seed) are compared against
TUNE; the candidate score is their arithmetic mean. Each draw contains 8,000
rows (6,000 for the independent control); pairwise statistics use at most
6,000 rows per dataset with fixed subsampling seed 8364.

The best three distinct configurations are re-evaluated with fit seeds 54363
and 65474; each confirmation again uses two independent draws (fit seed + 77000
and + 77739). In refined CVD, up to six ranked distinct configurations may be
attempted to obtain three successful confirmations. Diabetes attempts only
the top three. Selection minimises the mean of the original and two additional
fit-seed scores among successfully confirmed configurations. A single surviving
configuration can be selected if others fail; no successful confirmation causes
failure. The negative control bypasses multi-seed confirmation.

Final fit nominal seeds 42, 43 and 44 map to fit seeds 800045–800047 and
sample seeds 900047–900049. All final models fit TRAIN+TUNE. The independent
control uses one fit. Candidate training and confirmation are isolated processes.
Failures count towards the attempted trial budget; successful trials are
reported separately. Refined CVD may add up to 20 attempts per neural study
(CTGAN, TVAE, TabDDPM) when the best objective improves at least 1% over the
last 20 successful trials, and records remaining improvement and selected
upper-bound hits. Diabetes uses fixed budgets. These are practical search
criteria, not proof of optimality.

## 2. Objective and data

For a synthetic draw, minimise L = sum_j w_j E_j.

| Error component | Weight | Definition |
|---|---:|---|
| Numerical KS | 0.18 | Mean two-sample KS statistic across numerical features |
| Numerical W1 | 0.16 | Mean Wasserstein-1 / max(real IQR, 1) |
| Categorical TV | 0.15 | Mean half-L1 distance between category probability vectors |
| Numerical–numerical | 0.14 | Mean absolute difference in Spearman correlations |
| Categorical–categorical | 0.12 | Mean absolute difference in Cramér’s V |
| Numerical–categorical | 0.12 | Mean absolute difference in correlation ratio eta |
| Measurement spikes | 0.08 | Mean absolute probability discrepancy at up to 12 most frequent real values, for numerical columns at least 95% integer-like |
| Invalid / operational screening | 0.05 | Fraction of synthetic records with schema or operational-bound violations |

The binary outcome is generated but excluded from feature-fidelity scoring.
Outcome validity is included in schema checks; prevalence is logged during
candidate evaluation. More than 1% invalid schema or fewer than 200 valid
rows leads to candidate rejection by the worker. Refined CVD requires zero
schema violations for final exports; diabetes rejects final exports above
1%. Operational bound violations are recorded, not hidden by post-hoc
filtering. Native model range enforcement is explicitly searched where
listed below. Diabetes numerical count columns are rounded to nearest integer
during canonical decoding and raw fractional rates recorded. CVD preserves
its existing numerical representation. TRAIN/TUNE are used for selection;
the independent TEST is reserved. Development fidelity is not unbiased
independent evidence of performance.

| Dataset | TRAIN | TUNE | TEST | Rows per final fit |
|---|---:|---:|---:|---:|
| CVD | 41,040 | 13,679 | 13,679 | 54,719 |
| Diabetes | 59,735 | 19,806 | 19,802 | 79,541 |

## 3. Trial budgets

| Generator | CVD base | CVD maximum | Diabetes base | Device | Final fits per cohort |
|---|---:|---:|---:|---|---:|
| CTGAN | 80 | 100 | 80 | CUDA | 3 |
| TVAE | 64 | 84 | 64 | CUDA | 3 |
| TabDDPM | 60 | 80 | 60 | CUDA | 3 |
| Gaussian Copula | 50 | 50 | 60 | CPU | 3 |
| Chow–Liu | 40 | 40 | 50 | CPU | 3 |
| Mixed Gaussian–categorical mixture | 48 | 48 | 48 | CPU | 3 |
| GANBLR++ (original) | 32 | 32 | 32 | CPU | 3 |
| GANBLR++ (calibrated variant) | 40 | 40 | 40 | CPU | 3 |
| Independent marginals (negative control) | 1 | 1 | 1 | CPU | 1 |
| **Total** | **415** | **475** | **435** | — | **25** |

## 4. Model-specific search spaces

### 4.1 CTGAN

SDV CTGAN; generator and discriminator layer widths are repeated across their respective depth. Native SDV rounding is enabled. Refined CVD rejects missing/non-finite native loss histories.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `batch_size` | Observations per mini-batch. | 256, 512, 1024 | 256, 512, 1024 |
| `epochs` | Training epochs (adversarial epochs for GANBLR++). | 300, 600, 900, 1200, 1800, 2400 | 400, 800, 1200, 1800 |
| `embedding_dim` | Latent embedding dimension. | 64, 128, 256, 512 | 64, 128, 256, 512 |
| `g_width` | Width of each generator layer. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |
| `d_width` | Width of each discriminator layer. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |
| `g_layers` | Number of generator layers. | 2, 3 | 2, 3 |
| `d_layers` | Number of discriminator layers. | 2, 3 | 2, 3 |
| `generator_lr` | Generator learning rate. | 7e-05 to 0.0005 (log scale) | 7e-05 to 0.0005 (log scale) |
| `discriminator_lr` | Discriminator learning rate. | 7e-05 to 0.0005 (log scale) | 7e-05 to 0.0005 (log scale) |
| `generator_decay` | Generator optimizer weight decay. | 1e-06, 1e-05 | 1e-06, 1e-05 |
| `discriminator_decay` | Discriminator optimizer weight decay. | 1e-06, 1e-05 | 1e-06, 1e-05 |
| `discriminator_steps` | Discriminator updates per generator update. | 1, 2, 3, 5 | 1, 2 |
| `pac` | Number of samples packed together for discriminator input. | 4, 8, 16 | 8 (fixed) |
| `log_frequency` | Log-frequency weighting in conditional category sampling. | True, False | True, False |
| `enforce_bounds` | SDV native numerical training-range enforcement. | True, False | True, False |

### 4.2 TVAE

SDV TVAE; encoder and decoder have the same tuned layer count, but separate widths. Native SDV rounding is enabled. Refined CVD rejects missing/non-finite native loss histories.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `epochs` | Training epochs (adversarial epochs for GANBLR++). | 350, 700, 1100, 1500, 2200, 3000 | 500, 1000, 1500, 2200 |
| `batch_size` | Observations per mini-batch. | 256, 512, 1024 | 256, 512, 1024 |
| `embedding_dim` | Latent embedding dimension. | 64, 128, 256, 512 | 64, 128, 256, 512 |
| `compress_width` | Width of each encoder layer. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |
| `decompress_width` | Width of each decoder layer. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |
| `n_layers` | Number of layers in both encoder and decoder. | 2, 3 | 2, 3 |
| `l2scale` | L2 regularisation coefficient. | 1e-07 to 0.0001 (log scale) | 1e-07 to 0.0001 (log scale) |
| `loss_factor` | Weighting of reconstruction loss in the TVAE objective. | 1, 2, 4, 6 | 1, 2, 4, 6 |
| `enforce_bounds` | SDV native numerical training-range enforcement. | True, False | True, False |

### 4.3 TabDDPM

Fixed: two hidden layers of the chosen width; timestep embedding 128; cosine schedule; Gaussian MSE; label conditioning on the binary outcome; AdamW; EMA decay 0.999; gradient norm clipping 1.0. Numerical QuantileTransformer uses min(1000, n_train) quantiles and normal output; class frequencies come from fit data. Reverse sampling uses the non-DDIM sampler.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `steps` | Optimizer update count, not epochs. | 8000, 16000, 24000, 30000, 40000, 60000 | 12000, 24000, 40000, 60000 |
| `batch_size` | Observations per mini-batch. | 256, 512, 1024 | 256, 512, 1024 |
| `width` | Width of each of the two denoising MLP layers. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |
| `dropout` | Denoising MLP dropout probability. | 0, 0.1, 0.2 | 0, 0.1, 0.2 |
| `lr` | AdamW learning rate. | 0.0001 to 0.0015 (log scale) | 0.0001 to 0.0015 (log scale) |
| `weight_decay` | AdamW weight decay. | 1e-06 to 0.001 (log scale) | 1e-06 to 0.001 (log scale) |
| `num_timesteps` | Number of forward/reverse diffusion timesteps. | 500, 1000 | 500, 1000 |

### 4.4 Gaussian Copula

One independent categorical marginal-family choice per numerical feature, with a single bounds flag shared across the numerical columns. SDV default distribution norm; native rounding disabled. The categorical columns and binary outcome have categorical metadata. Dependence is Gaussian; the fitted dependence parameters are learned, not searched.

Each feature gets its own marginal parameter. CVD numerics: age_years, height_cm, weight_kg, sbp. Diabetes numerics: time_in_hospital, num_lab_procedures, num_procedures, num_medications, number_outpatient, number_emergency, number_inpatient, number_diagnoses.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `marginal_family_per_numeric` | Marginal distribution fitted to each numerical variable. | norm, truncnorm, beta, gamma, uniform | norm, truncnorm, beta, gamma |
| `enforce_bounds` | SDV native numerical training-range enforcement. | True, False | True, False |

### 4.5 Chow–Liu

Train-fitted quantile discretisation, mutual-information maximum spanning tree, Dirichlet-smoothed categorical tables, within-bin empirical quantile sampling. Root strategy changes the orientation; it does not introduce extra edges.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `n_bins` | Requested number of train-fitted quantile bins; duplicate edges may reduce actual bins. | 3, 5, 8, 12, 16 | 3, 5, 8, 12, 16 |
| `alpha` | Categorical smoothing / prior strength (model-specific). | 0.001, 0.01, 0.1, 1, 5 | 0.001, 0.01, 0.1, 1, 5 |
| `root_strategy` | Target-rooted tree or node with highest summed mutual information. | target, max_information | target, max_information |

### 4.6 Mixed Gaussian–categorical mixture

EM tolerance 1e-4 per observation; KMeans initialisation uses n_init=3 and max_iter=100. Normal quantile transform uses min(1000, n_train) quantiles. The mixture jointly models Gaussian numerics and component-specific categorical probabilities, including the target. Non-convergence is logged rather than automatically excluded.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `n_components` | Number of mixture components (or numeric discretizer components for calibrated GANBLR++). | 4, 8, 12, 16, 24, 32, 48 | 8, 16, 24, 32, 48 |
| `covariance_type` | Diagonal or full Gaussian component covariance. | diag, full | diag, full |
| `reg_covar` | Numerical covariance regularisation. | 1e-05, 0.0001, 0.001 | 1e-05, 0.0001, 0.001 |
| `alpha` | Categorical smoothing / prior strength (model-specific). | 0.05, 0.5, 2 | 0.05, 0.5, 2 |
| `max_iter` | Maximum EM iterations. | 120, 240, 360 | 120, 240, 360 |
| `numeric_transform` | StandardScaler or training-fitted normal quantile transform. | standard, quantile_normal | standard, quantile_normal |

### 4.7 GANBLR++ (original)

Upstream GANBLR++ with compatibility shims. TensorFlow CPU execution, native numerical discretisation, warm-up and adversarial training. Non-finite adversarial loss is rejected; refined CVD additionally requires complete parsed loss history. No guarantee that full-data fits are stable.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `k` | Maximum additional feature-parent count in the k-dependence Bayesian network. | 0, 1 | 0, 1 |
| `epochs` | Training epochs (adversarial epochs for GANBLR++). | 2, 5, 10 | 2, 5, 10 |
| `warmup_epochs` | Native classifier warm-up epochs. | 5, 10, 20, 40 | 5, 10, 20, 40 |
| `batch_size` | Observations per mini-batch. | 128, 256, 512, 768, 1024 | 128, 256, 512, 768 |

### 4.8 GANBLR++ (calibrated variant)

Separate modified empirical-CPT kDB variant, not the unmodified GANBLR++ algorithm. Fixed numeric covariance regularisation 1e-5, empirical decoder, measurement rounding enabled. Epochs=0 is an explicit non-adversarial ablation; native_blend=0 removes the native CPT contribution. Training-only quality gate rejects invalid/nonfinite data, mean categorical TV >0.20 or mean scaled numerical W1 >0.50.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `k` | Maximum additional feature-parent count in the k-dependence Bayesian network. | 0, 1, 2 | 0, 1 |
| `epochs` | Training epochs (adversarial epochs for GANBLR++). | 0, 2, 5 | 0, 2, 5 |
| `warmup_epochs` | Native classifier warm-up epochs. | 5, 15, 30 | 5, 15, 30 |
| `batch_size` | Observations per mini-batch. | 128, 256 | 128, 256 |
| `n_components` | Number of mixture components (or numeric discretizer components for calibrated GANBLR++). | 4, 6, 8 | 4, 6, 8 |
| `native_blend` | Weight of native probability tables in the calibrated mixture; zero uses empirical calibration. | 0, 0.05, 0.2, 0.5 | 0, 0.05, 0.2, 0.5 |
| `alpha` | Categorical smoothing / prior strength (model-specific). | 0.1, 1, 5 | 0.1, 1, 5 |

### 4.9 Independent marginals (negative control)

Negative control; no meaningful HPO. Every column is sampled independently from its empirical training distribution, including the outcome. One final fit per campaign.

| Parameter (code key) | Meaning | Refined CVD | Diabetes |
|---|---|---|---|
| `control` | Independent empirical resampling of each column. | independent_empirical | independent_empirical |

## 5. Initialisation of the searches

Refined CVD: up to three best distinct parameter configurations from the
original CVD study are queued and rescored from scratch under the refined
protocol. Original objective values are not transferred. Existing CTGAN PAC=8,
SDV bounds=False and GMM standard transformation are explicitly restored.
The calibrated GANBLR++ and GMM receive one additional prespecified
configuration (respectively k=0, epochs=0, warmup=5, batch=128, components=6,
blend=0, alpha=1; and components=24, full covariance, reg=0.001, alpha=0.5,
max_iter=240, normal quantile transform).

Diabetes: one prespecified warm-start configuration per substantive model:

| Model | Initial parameters |
|---|---|
| CTGAN | epochs=800; batch_size=512; embedding_dim=256; g_width=256; d_width=512; g_layers=2; d_layers=2; generator_lr=0.0002; discriminator_lr=0.0002; generator_decay=1e-06; discriminator_decay=1e-05; discriminator_steps=1; log_frequency=False; enforce_bounds=True |
| TVAE | epochs=1000; batch_size=1024; embedding_dim=256; compress_width=512; decompress_width=256; n_layers=2; l2scale=1e-06; loss_factor=2; enforce_bounds=True |
| TabDDPM | steps=24000; batch_size=512; width=256; dropout=0; lr=0.0002; weight_decay=0.0001; num_timesteps=500 |
| GANBLR++ (original) | k=0; epochs=2; warmup_epochs=5; batch_size=256 |
| GANBLR++ (calibrated variant) | k=0; epochs=0; warmup_epochs=5; batch_size=256; n_components=6; native_blend=0; alpha=1 |
| Chow–Liu | n_bins=12; alpha=1; root_strategy=max_information |
| Mixed Gaussian–categorical mixture | n_components=24; covariance_type=full; reg_covar=0.001; alpha=2; max_iter=240; numeric_transform=quantile_normal |
| Gaussian Copula | All numerical marginals gamma; enforce_bounds=True |

## 6. Source and actual trial records

The tables were extracted programmatically from the active `space(..., smoke=False)`
functions. Source fingerprints below identify the inspected code version.
The authoritative trial logs remain the SQLite studies and associated JSON files.
The companion CSV exports are read-only snapshots of attempted trials as at
documentation time, including failures/running trials and parameter values.
They are not live-updating. Each cohort's JSON records the machine-readable
search spaces, including every numerical marginal parameter by name.

| Cohort | Source | SHA-256 |
|---|---|---|
| cvd | `src/refined_v2/hpo_fidelity.py` | `5e4cd133cde3df47f288c32dd82618e7a895b5a8870700ce6a18743c91e462a3` |
| cvd | `src/refined_v2/run_fidelity_campaign.py` | `8e2a9652808d42a720fadefcb9e4cd50a89bf7bc4f701b38dc1c84eff723baf0` |
| diabetes | `src/hpo_fidelity.py` | `e7f7f9877d89719bedb4f93948a20f8e6cb48b203606ca1d9ecd1f56a8697578` |
| diabetes | `src/run_fidelity_campaign.py` | `b3178c718f968d8ddff573c6b5fc43123da09568fa6b06a0c7ac02b0930e2c5c` |

- CVD: `cvd/docs/HYPERPARAMETER_SEARCH_SPACE.json`; `cvd/docs/HYPERPARAMETER_TRIAL_HISTORY_20261125.csv` (original and refined).
- Diabetes: `diabetes/docs/HYPERPARAMETER_SEARCH_SPACE.json`; `diabetes/docs/HYPERPARAMETER_TRIAL_HISTORY_20261125.csv`.
- Run output directories: `cvd/results/generators/cvd_v2_fidelity/research_refined_20261125/` and `diabetes/results/generators/diabetes_fidelity/research_20261125/`.
- Per-model artifacts: `tuning/optuna.db`, `tuning/trials/trial_XXXX/params.json`, `fidelity_metrics.json` within each successful trial directory, `tuning/confirmation_summary.json`, `tuning/best_params.json`, `tuning/study_summary.json` and final manifests when available.

The specifications describe the research campaign (not the separate smoke-test
or standalone legacy trainer suggestion functions). Full-data convergence,
fidelity, seed robustness and independent evaluation are still to be assessed.
