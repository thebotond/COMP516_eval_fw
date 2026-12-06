# Fresh generator campaign — 29 November 2026

Previous campaign and frozen source files remain intact. New paths:
- cvd/results/generators/cvd_v2_fidelity/research_remediation_20261129
- diabetes/results/generators/diabetes_fidelity/research_remediation_20261129

TRAIN only for candidate fits; TUNE for selection; TRAIN+TUNE for final fits.
TEST rows never read. All previous configurations are fitted from scratch,
plus new candidates and two baseline implementations. Previous scores are not reused.
Selection: shortlist three candidates prioritising feasible configurations;
two additional fit seeds per shortlisted configuration; mean + 0.5 SD of
the development objective. Three final fits per model (one for negative control).
If no feasible confirmed configuration is found, a final sample is retained
as an explicitly flagged failed-fit diagnostic, not a successful model.
The final manifest also records final-fit development feasibility.

Objective: original predictor-only surrogate 55%, outcome TV 20%, maximum
categorical TV 10%, mean outcome-pair discrepancy 10%, undefined-pair rate 5%.
Gates: reference categories with >=1% prevalence and >=30 expected synthetic
observations cannot vanish; real nonconstant columns cannot collapse;
severe outcome prevalence deviations rejected. All schema-invalid rows rejected.
These are engineering safeguards, NOT formal evaluation-framework criteria.
HPO overlaps marginal/pairwise metrics; report this and keep final tests independent.

GANBLR++: original package 0.1.3 numerical mixture indexing bug corrected in
memory; occupied mixture IDs select their own means/variances, with a small
covariance regularisation floor (1e-6). Original package files unchanged.
This is a corrected/regularised implementation, not an identical replication.
Only the native GANBLR++ variant receives this patch; the calibrated hybrid
is a distinct existing implementation.

SMOTE-NC: imbalanced-learn 0.14.2, fitted scaling on numeric TRAIN features,
categorical neighbour treatment, class-conditional generation at training
class proportions, only newly generated rows retained. This is an adapted
full-synthesis baseline, not conventional minority-only augmentation, and
does not imply privacy. Integer counts rounded explicitly.
synthpop: actual R package 1.9.3, sequential CART, first variable sampled
empirically, target-first/target-last visit sequences, minbucket and proper
sampling varied. Each draw refits syn() with its draw seed; no stand-alone
checkpoint stored for these two baselines; reproducible from split+params+seed.

CPU jobs serial, one neural worker per GPU. Separate process per fit.
Global RAM and disk reserve, per-fit timeout (8h HPO, 12h final).
No automatic claim of convergence or adequacy. Smoke test is not evidence
of fidelity. Logs/worker specs/results retained. Existing notebooks keep
their previous campaign by default; change CAMPAIGN to the new name only
after relevant final samples exist.

Monitor:
  systemctl --user status eval-fw-remediation.service
  journalctl --user -u eval-fw-remediation.service -n 50 --no-pager
  python3 remediation_status.py
  nvidia-smi

Stop cleanly by touching remediation_STOP in project root.
Remove that flag before restarting the service. Completed result files
are reused only for resuming this new campaign; old campaign is not reused.
