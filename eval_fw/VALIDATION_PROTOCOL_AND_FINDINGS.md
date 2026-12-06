# Reference-calibrated synthetic tabular data evaluation: validation record

**Study:** COMP516 — evaluation framework for synthetic tabular data  
**Date:** 6 December 2026  
**Scope:** calibration, diagnostic sensitivity, localisation, metric selection and decision consequences.

## 1. Research aims and prespecified follow-up protocol

The initial pilot is documented in `1_eval_fw_validation.ipynb` and
`validation_outputs/pilot_20261206_180012/`. It motivated the present independent
follow-up. The follow-up evaluates the reliability of the existing framework
using four finite probability mechanisms: analytical, parity, CVD-derived and
diabetes-derived. The healthcare-derived distributions use selected development
variables on coarsened supports. The simulated training and audit sample sizes
are 54,719 and 6,839 for every mechanism. The synthetic comparison size is
1,000,000. This is a study of controlled independent sampling; generator-fitting
dependence, patient clustering and the full original healthcare schemas remain
separate generalisability questions.

### Protocol and replication

The exact configuration is recorded in `confirmatory_validation.py` and the
settings of each mechanism. The random seed is 20271206, with distinct offsets
for each mechanism and calibration block. Three independent calibration blocks
are used. Each block has 1,000 reference draws, 200 pilot scale draws,
500 independent population-null draws for matching panel thresholds, 100
independent null evaluation trials and 40 repetitions at every nonzero severity.
All 29 pilot family–mechanism combinations are retained. Six additional matched
predictor families (two in each of the analytical, CVD-derived and diabetes-derived
mechanisms) bring the total to 35 combinations. The protocol contains 164
nonzero scenario–severity combinations, 19,680 distortion trials and 1,200 null
evaluation trials, excluding reference and matching draws.

The earlier proposed five-block, 100-repetition profile remains available in
the validation notebook. The bounded follow-up uses three blocks and 40 repetitions to
permit all distortion families and finer detection grids within the available
computational resources. Within-block estimates have greater Monte Carlo
uncertainty at this replication count. Between-block intervals describe
variability across three independently realised calibration samples.

### Distortion grids and detection boundaries

Location, dependence attenuation and parity experiments use severity
0.005, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50 and 1.00. Tail and conditional-location
experiments use 0.025, 0.05, 0.10, 0.25, 0.50 and 1.00. Other families use the
specified coarse grids. Severity is the mixture weight or the tilt parameter;
population discrepancies are reported in their corresponding metric units.

Minimum detectable distortion is the smallest tested severity attaining 80%
detection. The grid estimate is conditional on the mechanism and sample sizes.
A result at the smallest tested severity provides an upper bound on the
grid-based detection boundary; a finer grid is required for further resolution.
Detection probabilities can fluctuate across severity levels and calibration
blocks. All underlying estimates and uncertainty are retained.

### Matched predictor distortion

Let (P) denote the baseline joint distribution, and let (Q_j) denote the
distribution obtained by replacing the outcome conditional probability with the
conditional probability given the remaining predictors. This transformation
preserves the predictor joint distribution and overall outcome prevalence.
For (j\in\{X,H\}), define (d_j=\mathrm{TV}(P,Q_j)) and
(d_*=\min(d_X,d_H)). At severity (s), the matched distribution is

`P_j(s) = (1 - s d*/d_j) P + (s d*/d_j) Q_j`.

Consequently, `TV(P, P_j(s)) = s d*` for both predictors. This controls the
overall joint-TV magnitude while allowing distinct changes to outcome
relationships. Individual conditional and joint discrepancies may differ at equal overall TVD. Predictor relevance in the fitted logistic model and the endpoint
effects of the transformations influence the result. Matched severities:
0.10, 0.25, 0.50, 0.75 and 1.00.

## 2. Decision reference investigation

The original reference samples both training datasets from the empirical
development distribution and evaluates their predictions on the calibration
sample. The observed comparison uses a separately sampled audit population.
Threshold discontinuities, rank changes near allocation boundaries and finite
development sample variation can influence the transfer of the reference limits.

The comparison includes:
1. Original development-bootstrap reference on the calibration sample.
2. The same reference training predictions evaluated on the current audit sample.
3. Conditional randomisation of pooled training observations, preserving the
   real and synthetic training sizes, with the current audit sample fixed.

All procedures fit the same frequency-weighted logistic learner and use the
same decision rules and stable audit-row ordering to resolve exact allocation
ties. Mean absolute prediction discrepancy, the proportions within 0.005 and
0.02 of the decision boundary and the fraction tied at an allocation boundary
are recorded. These are explanatory measures rather than additional core alarms.

For a pooled training frequency vector (W), the real-group count vector
follows a multivariate hypergeometric distribution with sample size (n_R).
The synthetic-group count vector is its complement. Conditional on exchangeable
training labels under the iid common-distribution null and an independent audit,
the observed allocation and random allocations have the same distribution.
The conservative Monte Carlo upper-tail probability is

`p = (1 + sum_b I(T_b >= T_obs - 1e-12)) / (B + 1)`.

Equality is included because discrete actions can generate many tied statistics.
This yields conservative inference under exchangeability. The permutation
reference is an independent-sampling benchmark for synthetic datasets fitted
to the real training data; exact null control in that dependent setting
requires a generator-aware resampling design. Audit-conditioned bootstrap also
remains dependent on the empirical development distribution.

The first calibration study uses 99 permutations and 40 independent null trials
for each mechanism. Follow-up blocks use fresh development and calibration
samples. An additional controlled alternative study assesses detection under
matched predictor distortions and parity reversal. Exact ties and small
probability differences are reported alongside decision disagreement.

## 3. Metric selection decision protocol

The existing core panel is the starting specification. The expanded candidates
include marginal Hellinger, JSD, KL, PSI and midrank Anderson–Darling, bivariate
TVD, Kendall tau-b and full-sample biased distance correlation, conditional
occupancy, ordinary interaction residual, interaction information and weighted
risk contrasts. PhiK and PPS are outside this comparative experiment.
The Anderson–Darling raw statistic is monotone in the standardized statistic
at fixed sample sizes. Distance correlation uses the full weighted finite
support rather than the original capped estimator.

For each construct, the reduced and expanded panels, reduced plus one optional
metric, and reduced minus one core metric are calibrated using independent
population-null matching draws. Pilot scales are held fixed; the maximum over
the candidate metric units defines the panel statistic. Independent null
evaluation draws estimate achieved false-alarm rates. Targeted detection
requires detection at a population-affected metric unit. Paired differences
are evaluated on the same distortion trials.

The following conservative operational criteria are fixed for the follow-up:
- A candidate addition warrants adoption when the mean targeted detection
  improvement is at least 10 percentage points in a relevant nonzero
  scenario, at least two of the three calibration blocks show an improvement
  of at least 10 percentage points, and the achieved mean false-alarm
  rates differ by at most 3 percentage points. Effects and intervals across
  the remaining mechanisms are considered before implementation.
- A core metric warrants removal only when its reduced-panel exclusion
  produces no loss exceeding five percentage points across the evaluated
  distortion scenarios with affected diagnostic units and the achieved mean
  null rates remain within three percentage points. Distinct estimands and
  interpretive value are considered alongside detection performance. With
  limited simulation precision, a lack of demonstrated improvement cannot
  establish redundancy.
- Support and coverage measures retain their descriptive roles. The decision
  panel retains action disagreement, signed excess loss and threshold-specific
  net benefit deterioration, accounting for the algebraic identity at the
  cost-optimal threshold.
- A panel chosen from this follow-up constitutes a locked candidate
  specification for these mechanisms. External validation and independent
  replication remain necessary before claiming general minimality.

The thresholds above define practical study criteria; formal equivalence requires a separate design. The scenario-level results, block-wise paired
differences, achieved null rates and numerical coverage are archived.

## 4. Software provenance and implementation checks

`0_eval_fw.ipynb` supplies the statistical kernels;
`framework_validation.py` executes selected cells in a separate namespace.
The original evaluation and pilot results are preserved. A versioned copy of
the validation implementation precedes the follow-up edits. The kernel and
implementation hashes accompany the independent study settings.
`decision_calibration_validation.py` implements the calibration comparison,
and `decision_permutation.py` implements the grouped pooled reference for
full-sample applications. `validation_report.py` generates the scientific
tables and figures. `metric_selection.py` evaluates the panel comparisons.

Frequency-weighted metrics are verified against explicitly expanded samples.
Decision probabilities are checked against the original fitted estimator.
A direct million-row parity test verified the grouped permutation reference,
with a maximum difference of approximately 1.3e-14 in fitted probabilities.
The exact group sizes and complementary counts are checked for every allocation.

## 5. References

Morris, T. P., White, I. R., and Crowther, M. J. (2019). Using simulation
studies to evaluate statistical methods. *Statistics in Medicine*, 38,
2074–2102. doi:10.1002/sim.8086.

Scholz, F. W., and Stephens, M. A. (1987). K-sample Anderson–Darling tests.
*Journal of the American Statistical Association*, 82, 918–924.

Vickers, A. J., and Elkin, E. B. (2006). Decision curve analysis: a novel
method for evaluating prediction models. *Medical Decision Making*, 26,
565–574.


## Independent follow-up: results and methodological decisions

The completed study comprises four mechanisms, three independently sampled calibration blocks, 1,000 reference draws, 200 pilot scaling draws, 500 null-matching draws, 100 evaluation null draws and 40 distortion trials at each of 164 scenario–severity combinations. In total, the study contains 19,680 distortion trials and 1,200 independent null trials, in addition to calibration and matching. The synthetic sample size is 1,000,000; the development and audit sample sizes are 54,719 and 6,839. The separate decision-calibration experiment uses 120 null trials in each mechanism (three blocks of 40) and 99 permutation replications. The three-block protocol is the completed bounded confirmatory study; the previously proposed five-block experiment remains an extended option.

### Reference calibration

Mean false-alarm rates across core diagnostics:

| mechanism | Marginal | Pairwise | Conditional | Higher order | Decision |
| --- | --- | --- | --- | --- | --- |
| analytical | 3.90% | 4.11% | 5.38% | 4.91% | 2.43% |
| cvd | 6.05% | 5.06% | 4.78% | 4.26% | 6.72% |
| diabetes | 4.43% | 6.01% | 4.62% | 5.12% | 9.83% |
| parity | 5.43% | 3.50% | 4.70% | 5.06% | 8.67% |

The statistical constructs have mean frequencies between 3.50% and 6.05%. These are descriptive averages across dependent diagnostics; the complete-null family false-alarm rates and block-level uncertainty are archived separately. The original decision reference continues to exhibit elevated null rates.

### Decision-boundary and estimation-variability study

| mechanism | Original bootstrap | Audit-conditioned bootstrap | Pooled permutation |
| --- | --- | --- | --- |
| analytical | 2.69% | 1.30% | 0.74% |
| cvd | 5.97% | 2.50% | 1.16% |
| diabetes | 13.33% | 7.31% | 1.34% |
| parity | 11.71% | 11.30% | 0.97% |

These rates average across core decision diagnostics. For parity, original threshold-0.5 disagreement exceeded its limit in 59.17% of the 120 null trials; audit-conditioned bootstrap yielded 58.33%, and pooled permutation yielded 3.33%. Parity's budget-0.2 disagreement exceeded its original limit in 44.17% of trials, compared with 0% under permutation. Diabetes-derived threshold-0.3 disagreement and excess loss each exceeded the original limit in 39.17% of null trials and yielded a permutation false-alarm rate of 0%. Decision boundary concentration and the fitted training model both contribute to the observed variability.

The permutation reference has conservative empirical rates under the iid common-distribution null. The separate alternative experiment shows a mean detection rate of 77.78% across decision diagnostics for maximum matched-X attenuation in the analytical mechanism, compared with 84.81% under original bootstrap; the mean permutation detection rate for matched-H attenuation is 5.56%. The alternative study uses 15 trials at each selected severity, so sensitivity estimates have substantial uncertainty. The additive logistic learner exhibits limited sensitivity to pure parity reversal because the outcome interaction is outside its additive representation.

The default real-generator reference remains the descriptive development bootstrap, with explicit interpretation metadata. The audit-conditioned and pooled-permutation options are available in the evaluation notebook. The latter uses exact multivariate hypergeometric group counts, a common audit set and a conservative Monte Carlo probability. Its conditional validity requires exchangeable training labels. Synthetic data generated by models trained on the real development sample generally violate exchangeability; a nested generator-aware calibration experiment is required for inferential claims in this setting. All three reference methods retain the original raw decision loss, action disagreement and net benefit estimands. The new decision-details export includes probability differences and boundary proximity/tie fractions.

### Minimum detectable distortion

The finer grid yields the following selected first tested severities attaining 80% detection:

| mechanism | family | metric | min_tested_severity | population_discrepancy | detection |
| --- | --- | --- | --- | --- | --- |
| analytical | dependency | Bivariate JSD | 0.1 | 0.00139 | 1.0 |
| analytical | dependency | Mutual information | 0.05 | 0.04073 | 0.925 |
| analytical | dependency | Spearman's rho | 0.1 | 0.055 | 1.0 |
| analytical | location | Hellinger | 0.1 | 0.03229 | 1.0 |
| analytical | location | KS statistic | 0.1 | 0.03268 | 1.0 |
| analytical | location | Wasserstein Distance | 0.05 | 0.04919 | 0.90833 |
| parity | parity_attenuation | common_margin_interaction_tvd | 0.05 | 0.01485 | 0.86667 |
| parity | parity_reversal | common_margin_interaction_tvd | 0.025 | 0.01485 | 0.85 |

The severity grid estimates are mechanism-specific. Their interpretation depends on the underlying mechanism and experimental configuration. The report retains every tested severity, coverage and achieved detection rate. The univariate location and parity results distinguish metrics with similar reference correlations. At complete parity reversal, higher-order localisation recall is 100%, precision is approximately 65.97%, and conditional-leaf recall is approximately 84.72%. Multiple correlated diagnostic detections reduce localisation precision.

### Matched predictor distortions

The outcome-conditional attenuation endpoints are rescaled to share a common joint population TVD. Stronger predictors X and weaker predictors H were verified by population logistic ablation. Increases in population log loss upon dropping X/H are 0.116813/0.001195 (analytical), 0.085730/0.000862 (CVD-derived), and 0.009173/0.000178 (diabetes-derived).

At the largest matched severity the mean excess loss is:

| Mechanism | Decision rule | Population TVD | Weak predictor H | Strong predictor X |
| --- | --- | --- | --- | --- |
| analytical | budget=0.2 | 0.033534 | -0.001045 | -0.002354 |
| analytical | threshold=0.166667 | 0.033534 | 0.0 | 0.025373 |
| cvd | budget=0.2 | 0.0163 | nan | -7e-06 |
| cvd | budget=0.2 | 0.0163 | 8e-05 | nan |
| cvd | threshold=0.166667 | 0.0163 | nan | 0.0 |
| cvd | threshold=0.166667 | 0.0163 | 0.0 | nan |
| diabetes | budget=0.2 | 0.00512 | -0.00125 | nan |
| diabetes | budget=0.2 | 0.00512 | nan | 0.001148 |
| diabetes | threshold=0.166667 | 0.00512 | -0.002104 | nan |
| diabetes | threshold=0.166667 | 0.00512 | nan | 1e-06 |

At identical population TVD, analytical X attenuation yields an excess loss of 0.025373 at the cost-optimal threshold, while H attenuation yields zero. Diabetes-derived X attenuation increases 20% allocation loss by 0.001148, while H attenuation reduces it by 0.001250. CVD-derived changes are negligible at the common maximum TVD of 0.016300. Predictor relevance is therefore associated with decision consequences in some settings, with effects depending on the policy, attainable distortion and learner. A universal monotonic relationship is unsupported. All block-level results and uncertainty intervals are retained in matched_predictor_utility.csv.

### Metric selection and locked project specification

The table summarises matched-null candidate comparisons over 164 scenarios. Largest gains and losses describe the extremes of paired scenario detection changes.

| construct | panel | largest_gain | largest_loss | criterion_hits | exclusion_screen_pass |
| --- | --- | --- | --- | --- | --- |
| Conditional | add:partition_occupancy_tvd | 54.17 pp | 10.00 pp | 11 | False |
| Conditional | drop:conditional_weighted | 2.50 pp | 89.17 pp | 0 | False |
| Conditional | drop:conditional_worst | 34.17 pp | 5.83 pp | 0 | False |
| Higher order | add:interaction_information_gap | 1.67 pp | 39.17 pp | 0 | False |
| Higher order | add:pairwise_tvd_max | 19.17 pp | 0.83 pp | 3 | False |
| Higher order | add:risk_interaction_weighted | 0.83 pp | 4.17 pp | 0 | False |
| Higher order | add:third_order_residual_l1 | 3.33 pp | 5.83 pp | 0 | False |
| Higher order | drop:common_margin_interaction_tvd | 15.00 pp | 1.67 pp | 0 | True |
| Higher order | drop:risk_interaction_max | 11.67 pp | 1.67 pp | 0 | True |
| Higher order | drop:triplet_joint_tvd | 2.50 pp | 100.00 pp | 0 | False |
| Marginal | add:AD midrank (raw) | 14.17 pp | 10.00 pp | 2 | False |
| Marginal | add:Hellinger | 83.33 pp | 2.50 pp | 4 | False |
| Marginal | add:JSD marginal | 83.33 pp | 20.83 pp | 4 | False |
| Marginal | add:KL marginal | 84.17 pp | 21.67 pp | 4 | False |
| Marginal | add:PSI marginal | 83.33 pp | 20.83 pp | 4 | False |
| Marginal | drop:KS statistic | 2.50 pp | 59.17 pp | 0 | False |
| Marginal | drop:TVD | 18.33 pp | 100.00 pp | 0 | False |
| Marginal | drop:Wasserstein Distance | 9.17 pp | 26.67 pp | 0 | False |
| Pairwise | add:Bivariate TVD | 0.83 pp | -0.00 pp | 0 | False |
| Pairwise | add:Distance correlation (full) | 2.50 pp | -0.00 pp | 0 | False |
| Pairwise | add:Kendall tau-b | 0.83 pp | -0.00 pp | 0 | False |
| Pairwise | drop:Bias-corrected Cramer's V | 5.00 pp | 0.83 pp | 0 | True |
| Pairwise | drop:Bivariate JSD | 7.50 pp | 97.50 pp | 0 | False |
| Pairwise | drop:Correlation ratio eta^2 | 15.00 pp | 0.83 pp | 0 | True |
| Pairwise | drop:Mutual information | 11.67 pp | 25.83 pp | 0 | False |
| Pairwise | drop:Spearman's rho | 1.67 pp | 8.33 pp | 0 | False |

Hellinger is selected as the additional marginal measure: for analytical tail severity 0.50, targeted detection increases from 15.83% to 99.17% across 120 trials, with equal 4.67% achieved null rates. Its largest observed loss across scenarios is 2.50 percentage points, substantially smaller than the losses for JSD, KL and PSI. Hellinger uses fixed development bins for numerical variables and shared categorical support. Anderson–Darling remains optional given its smaller incremental gain and computational cost.

Conditional partition occupancy TVD increases targeted detection from 45.00% to 99.17% for diabetes-derived tail severity 0.05, with equal 4.00% achieved null rates. It is included as a separate composition diagnostic because its estimand is the distribution of conditioning strata. Conditional weighted and worst supported distances are retained as within-stratum estimands. The higher-order maximum pairwise TVD remains optional because it repeats lower-order information evaluated by the pairwise construct. Common-margin interaction and maximum risk-interaction diagnostics are retained for interaction-specific interpretation; deletion based solely on a panel-wide detection criterion would obscure those estimands. Cramér's V and eta-squared passed individual deletion screens but retain type-specific interpretive roles; joint deletion and full-schema generalisation remain untested. No pairwise optional addition met the selection criterion.

| Construct | Locked project metrics |
|---|---|
| Marginal | Wasserstein, KS, categorical TVD, Hellinger |
| Pairwise | Bivariate JSD, MI difference, type-specific association difference (Spearman, Cramér's V or eta-squared) |
| Conditional | Weighted within-leaf distance, maximum supported distance; partition occupancy TVD as complementary composition diagnostic |
| Higher order | Common-margin interaction TVD, triplet joint TVD, maximum supported risk-interaction difference |
| Decision | Action disagreement, excess fixed-cost loss, threshold-specific net benefit deterioration; derived error rates and boundary diagnostics |

Support and coverage remain separate. This is a locked candidate specification for the next generator comparisons, with independent external validation of the revised combined panel still necessary. PhiK and PPS were outside the comparative follow-up. Prior generator runs remain archived and require re-execution to produce new Hellinger and composition results. A revised report alone cannot supply these quantities.

### Reproducibility and scope

The simulation uses finite coarsened probability mechanisms and independent population draws; the full healthcare schema and between-generator-fit uncertainty are outside the completed validation scope. The original proposed five-block experiment and sample-size sensitivity experiment remain outstanding at full scale. Numerical equivalence checks across the 12 calibration blocks passed, with maximum metric error 1.44e-15 and maximum probability error 7.67e-14. The original statistical kernels are archived in archive/08_validation_protocol_20261206.ipynb and identified by the recorded SHA-256 digest. The archived confirmatory simulation implementation and the locked settings preserve the executed protocol.

### Output locations

- Main validation report: validation_outputs/confirmatory_20261206/report/index.html
- Scenario-level candidate comparisons: validation_outputs/confirmatory_20261206/metric_selection_scenarios.csv
- Metric summary and block-level comparisons: metric_selection_summary.csv and metric_selection_by_block.csv in the same directory
- Matched predictor effects: matched_predictor_utility.csv and matched_predictor_utility.png
- Decision calibration: validation_outputs/decision_calibration_20261206/null_summary.csv, null_by_rule.csv, alternative_by_rule.csv, boundary_summary.csv and decision_null_comparison.png
- Full protocol and findings: VALIDATION_PROTOCOL_AND_FINDINGS.md
