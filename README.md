# Trusted Traffic Can Hide Attacks: Skip and Detection Loss in Metadata-Proxy Verdict Caching

Experiment code and results accompanying the manuscript of the same title (under review).

## Summary

A benign inspection verdict is cached by flow fingerprint and reused for a TTL window, with random re-validation of cache hits at rate *p*. Inspection is proxied by a Random Forest over flow features. The cache mechanism and sampled validation have prior art; the contribution is the joint security measurement: skip rate paired with detection loss against full inspection, per attack family, under stratified and disjoint splits, with insertion-rule mitigation.

## Headline results (p = 0.02 unless noted)

| Dataset / split | Benign skip | Recall loss |
|---|---|---|
| CSE-CIC-IDS2018 stratified, TTL 300 s | 84.8% | 3.47 pt |
| CSE-CIC-IDS2018 day-disjoint, TTL 300 s | 87.6% | 34.8 pt |
| IDS2018 day-disjoint + frozen confidence gate (3 seeds) | 76.5% | 0.02 pt (calibration missed its 1-pt budget; procedural freeze, test folds previously examined) |
| IDS2018 day-disjoint + eviction on malicious sampled hit | 87.6% | 4.46 pt |
| CICIoMT2024 attack-file-disjoint, TTL 1000 flows | 91.9% | 1.28 pt |
| IoT-23 capture-disjoint Mirai to Hide&Seek, TTL 86400 s | 50.6% | 3.19 pt |
| CICIDS2017 stratified, TTL 300 s (appendix failure case) | 75.4% | 55.9 pt (recall 0.9956 to 0.4369) |
| CESNET JA3+SNI reuse, 1 h / 24 h (no attack labels, p = 0) | 86.5% / 97.2% skip | — |

Origin attribution: stratified IDS2018 loss is 98.7% benign-origin fingerprint collision; day-disjoint loss is ~100% false-negative-origin (16 insertions, 238,066 victim hits). Causal flow-end insertion leaves day-disjoint loss at 34.73 pt while benign skip falls to 81.4%.

## Layout

- `code/` — stratified sweep runners, evasion, reviewer-fix accounting, figure scripts.
- `code/comnet2026/` — disjoint splits, per-family, corroboration, confidence gating, Platt calibration freeze, origin attribution, eviction, delayed insertion.
- `results/` — stratified sweep JSONs including `cicids2017_sweep.json`; `Experiment-results.md`, `Dataset-provenance.md`.
- `results/comnet2026/` — disjoint/per-family/corroboration/freeze/origin-eviction-delayed result JSONs and the calibration-freeze protocol.

## Reproducing

```bash
pip install -r requirements.txt
```

Stratified environment: Python 3.12.3, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5.
Disjoint/freeze environment: Python 3.12.3, scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5 (see `requirements-comnet2026.txt`).

Download datasets per `results/Dataset-provenance.md` into `data/` (paths overridable via `TBS_DATA_DIR`, `TBS_IOT23_DIR`, `TBS_CICIOMT`, `TBS_CICIDS`), then run the per-dataset runners in `code/`, followed by the disjoint/freeze scripts in `code/comnet2026/`. Raw data is not included.

## Changelog

- 2026-12-29: Added disjoint-split, per-family, corroboration, calibration-freeze, origin-attribution, eviction, and delayed-insertion code/results; CICIDS2017 sweep published and reported in the manuscript appendix; README/headlines updated to the current manuscript. CICIDS2017 was evaluated during development and set aside in favor of IoT-23 on 2026-12-04/05; its results are retained and reported, not hidden.
- 2026-12-13: Stratified sweep code/results (commit 590e3ab).

## Limitations

Random Forest proxy, not payload DPI. No dataset combines JA3/SNI with attack labels; handshake-keyed screening is untested end to end. CICIoMT2024 is author-sampled (prevalence is a sampling artifact), file-order replay. See manuscript Limitations.

## Citation

Muzzamil Mohammed, "Trusted Traffic Can Hide Attacks: Skip and Detection Loss in Metadata-Proxy Verdict Caching," manuscript under review.

## License

MIT — see `LICENSE`.
