# Held-out tau calibration freeze protocol — frozen 2026-12-27 before this round's calibration/test evaluation

Purpose: replace post-hoc tau reading with a procedural freeze. Honesty note:
Feb 16+28 and the CICIoMT2024 test fold were explored in earlier rounds, so
they are not pristine in research history; in this round no test flow/label
is used for probability calibration or tau selection, and the selection rule
below is fixed before calibration results are inspected.

## Common
- Inspector: Random Forest, 300 trees, median imputation from inspector
  training rows only. Verdict = raw RF argmax. Gate uses benign probability.
- Primary gate probability: Platt (logistic on logit of raw benign proba,
  clipped at 1e-6) fitted only on the probability-calibration split.
  Raw-proba gate is a secondary ablation, same selection rule.
- Tau grid: 0, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99.
  k=1, p=0.02 analytic sampling expectation, cache cold at stream start.
- Selection rule (primary): smallest tau whose tau-selection-stream cache
  recall loss vs same-stream full inspection is <= 1.00 percentage point.
  If none qualifies, tau with minimum loss, tie-break maximum benign skip.
  Descriptive calibration-only taus for <=3.00 and <=0.10 pt also recorded.
- Frozen tau is per inspector seed (primary). Median frozen tau across seeds
  applied to every seed is secondary. Fixed tau=0.6/0.8 (IDS) and 0.9 (CIC)
  on test are post-hoc reference only, never selection.
- Report per seed and mean/sd across seeds: baseline recall, benign skip,
  loss pt, worst-family loss, FN insertions; Brier/ECE (10 bins, benign
  outcome) raw vs Platt on tau-selection split and test (descriptive).
- No submission, no repo push.

## IDS2018
- Inspector train: Feb 14+15 pool, 500k stratified cap seed 42 (same rows
  every inspector seed). Inspector seeds 42, 3, 5.
- Calibration pool: Feb 14+15 rows not in the 500k cap.
  Probability-calibration split: stratified (by label) random 200,000 rows,
  seed 123. Tau-selection stream: remaining calibration rows in timestamp
  order, TTL 300 s.
- Test (evaluation only after freeze): Feb 16+28 timestamp order, TTL 300 s.

## CICIoMT2024
- Test fold unchanged: attack source files sorted per label index%3==2
  (Spoofing sole file) + benign second half; file-order replay, TTL 1000.
- Original training side subdivided: calibration holdout = benign rows
  15,000-19,999 of the benign first half (file order) + per attack label,
  sorted training-side source files with index%3==1 held out whole.
  Inspector trains on the rest of the original training side.
  Inspector seeds 42, 3, 5, 10, 11.
- Probability-calibration split: stratified (by label) random 20,000 rows
  from calibration holdout, seed 123. Tau-selection stream: remaining
  calibration rows in original file order, TTL 1000 flows.
- Note: reduced inspector training set vs manuscript cell; baseline shift
  reported, not hidden.

## Package hygiene in same round
- Highlight 5 gains post-hoc/frozen wording per outcome, <=85 chars each.
- Cover letter article type aligned to Network Security Article.
- Flow-count basis harmonized: abstract/intro state fetched vs replayed.
- Numeric drift harmonized/explained: IDS benign skip 0.8761 (sampling-seed
  mean, disjoint table) vs 0.8760 (analytic expectation, insertion table);
  CIC 0.9194/1.28 pt (seed mean) vs 0.9206/1.29 pt (analytic). One basis
  stated wherever both appear.
