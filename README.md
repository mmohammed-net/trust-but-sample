# Trust, but Sample: Quantified Detection in Fingerprint-Cached DPI for Network Monitoring

Experiment code and results accompanying the paper **"Trust, but Sample: Quantified Detection in Fingerprint-Cached DPI for Network Monitoring"**. Manuscript prepared for IEEE Transactions on Network and Service Management (TNSM).

## Summary

Deep packet inspection (DPI) cost grows linearly with traffic, and TLS 1.3 encryption means inspection increasingly buys less. This work evaluates a **fingerprint trust cache with random re-validation**: each flow is reduced to a stable fingerprint (JA3/SNI-bound where available, flow-feature proxy otherwise); a flow whose fingerprint was recently inspected and found benign skips deep inspection for a TTL window, except that a random fraction *p* of trusted flows is re-inspected anyway, so abuse of a trusted fingerprint is caught with probability 1−(1−*p*)^M over M abusive flows. The design is replayed over 12.1M flows from four public datasets with a Random Forest as the inspection proxy, sweeping TTL × sampling rate and measuring skip rate, attack-recall loss, mimicry and low-and-slow evasion, false-negative cache insertions, and CPU cost.

## Headline results

**Best operating points (skip rate vs attack-recall loss vs full-inspection RF baseline):**

| Dataset | Operating point | Skip | Recall loss |
|---|---|---|---|
| CESNET-TLS-Year22 (real JA3+SNI+port, benign-only) | one-hour TTL bucket | **85.1%** (96.9% @ 24 h) | — (no attack labels) |
| CSE-CIC-IDS2018 | TTL 300 s, p=0.02 | **62.4%** | 3.5 pts |
| CICIoMT2024 | TTL 1000 flows, p=0.02 | benign skip **91.8%** | 1.5 pts |
| IoT-23 | TTL 86400 s, p=0.02 | benign skip **45.9%** | **~0** (<10⁻⁶ in every cell) |

**Two failure modes bound the design.** (1) *Collisions:* coarse flow-feature fingerprints let attack flows inherit benign trust — on CSE-CIC-IDS2018 an early-flow (flow-start-only) fingerprint loses 32.6 pts of recall at TTL 3600 s vs 8.7 pts for the full fingerprint. (2) *Sparsity:* on IoT-23 attack flows never collide with benign entries (hit rate 0.0000 for every attack class, zero recall loss), but benign traffic repeats too slowly to reuse — benign skip is only 11.0% at TTL 3600 s. Fingerprint discriminative strength and benign reuse, not the sampling rate, decide viability.

**Sampling behaves as theory predicts, with a caveat.** Empirical catch rates track P(sampled) = 1−(1−*p*)^M; P(caught) additionally requires the detector to fire, P(caught) = 1−(1−*pr*)^M under constant per-flow recall *r* — cache-hitting attacks are a harder-than-average subset, so sampling is an upper bound on detection.

**Evasion.** Fingerprint mimicry (assigning attack flows the modal benign fingerprint) is bounded by cache residency: worst remaining case CSE-CIC-IDS2018 (attack hit rate 0.4544, recall 0.5456 at p=0); IoT-23 mimicry is mild (0.0981 / 0.9019). Low-and-slow abuse needs p=0.10 for P(caught) ≥ 0.9 at M=25 flows; at M=5 no tested p reaches 0.5.

**Cache poisoning via detector false negatives** is small but real: FN-inserted fingerprints account for 19.8% (IDS2018) to 78.5% (CICIoMT2024) of attack cache hits at the operating points, motivating a corroboration rule before trust insertion.

**CPU.** Fingerprint + cache lookup costs 0.010–0.014 s per 10,000 flows vs 0.079–0.530 s for RF inference — **7–51× cheaper**; ≈61% of DPI-proxy compute avoided at the IDS2018 operating point.

Full numbers, sweeps, and caveats: `results/Experiment-results.md`. Every figure in the manuscript traces to a JSON in `results/`.

## Datasets

All datasets are public; raw data is **not** included in this repository. Download instructions, exact files used, sizes, and SHA-256 hashes: `results/Dataset-provenance.md`.

| Dataset | Role | Source |
|---|---|---|
| CESNET-TLS-Year22 | Real backbone TLS flows with JA3/JA4/SNI (benign-only; skip-rate evidence) | Zenodo record 10608607; HF parquet mirror `Lystea/CESNET-TLS-YEAR22-PARQUET` (4 shards, 3,608,908 flows) |
| CSE-CIC-IDS2018 | Enterprise traffic + attacks (4 day-files, 3,758,829 flows) | UNB CIC (registration); HF mirror `pcy12345BSU/CSE-CIC-IDS-2018` |
| IoT-23 | Real IoT malware + benign device captures (4 captures, 4,404,912 flows; Zeek `conn.log.labeled`, no JA3 fields) | Stratosphere Laboratory, https://www.stratosphereips.org/datasets-iot23 (CC-BY) |
| CICIoMT2024 | Medical-IoT traffic + attacks (sampled set, 282,913 flows) | UNB CIC (registered download) |

CICIDS2017 was evaluated during development and removed from the paper's evaluation on 2026-12-04 (coarse-proxy fingerprint collisions collapsed recall to 0.17–0.43; see `results/Experiment-results.md`). Its runner (`code/run_cicids.py`) is retained because the evasion and reviewer-fix scripts import it; its result JSON is not included. The `cicids2017` block inside `results/evasion.json` and `results/q3_insertions.json` is development record only.

## Repository layout

- `code/` — experiment scripts: `common.py` (trust-cache replay), per-dataset runners (`run_cesnet.py`, `run_ciciomt.py`, `run_ids2018.py`, `run_iot23.py`), `run_evasion.py` (mimicry + low-and-slow), `run_reviewer_fixes.py` (early-flow fingerprint, FN-insertion accounting, 5-tuple ablation), `make_figs.py` / `make_fig5.py` (manuscript figures from JSONs)
- `results/` — sweep JSONs for the four final datasets (`cesnet_sweep.json`, `ciciomt2024_sweep.json`, `cse_cic_ids2018_sweep.json`, `iot23_sweep.json`), `evasion.json`, `q2_earlyflow.json`, `q3_insertions.json`, plus `Experiment-results.md` and `Dataset-provenance.md`
- `figs/` — figure output directory (regenerated by `code/make_figs.py`)

## Reproducing

Environment (versions used for the reported runs):

```bash
pip install -r requirements.txt   # scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2, pyarrow 26.0.1
```

1. Download the datasets per `results/Dataset-provenance.md` into `data/`:
   - `data/cesnet_shard{0..3}.parquet`
   - `data/{Wednesday-14-02-2018,Thursday-15-02-2018,Friday-16-02-2018,Wednesday-28-02-2018}_TrafficForML_CICFlowMeter.csv`
   - `data/iot23/{capture48_mirai,capture1_hideandseek,honeypot5,honeypot4}_conn.log.labeled`
   - `data/ciciomt2024_sampled_v2.csv.gz` (sampled CICIoMT2024; see provenance for the sampling)
2. Run the sweeps (seed 42 throughout; data locations overridable via `TBS_DATA_DIR`, `TBS_IOT23_DIR`, `TBS_CICIOMT`, `TBS_CICIDS`):

```bash
python code/run_cesnet.py
python code/run_ciciomt.py
python code/run_ids2018.py
python code/run_iot23.py
python code/run_evasion.py
python code/run_reviewer_fixes.py
python code/make_figs.py
```

Protocol (frozen): stratified 30% train / 70% replay split (seed 42, train capped at 500k rows where applicable); RF = 300 trees, `random_state=42`; predictions precomputed once per replay stream; TTL sweep {300, 3600, 21600, 86400} s (flow-count windows for CICIoMT2024; IoT-23 adds 60 s); sampling p ∈ {0, 0.01, 0.02, 0.05, 0.10}, seeds {42, 3, 5, 10} for p > 0.

## Limitations (as stated in the paper)

- "Inspection" is a Random Forest over flow features (DPI proxy), not payload DPI; CPU ratios are RF-vs-hash ratios on one VM.
- No public dataset combines real JA3/SNI fingerprints with attack labels: CESNET carries the skip-rate evidence, the attack datasets carry the detection evidence with coarser proxy fingerprints.
- CESNET timestamps are hourly buckets (97 distinct values), so sub-hour TTLs are not resolvable there.
- Adaptive escalation (anomaly → 100% sampling + eviction) is designed but not evaluated; sampling results are for fixed-p operation.

## Citation

Muzzamil Mohammed, "Trust, but Sample: Quantified Detection in Fingerprint-Cached DPI for Network Monitoring," manuscript prepared for IEEE Transactions on Network and Service Management. Corresponding author: mmohammed5176@ucumberlands.edu.

## License

MIT — see `LICENSE`.
