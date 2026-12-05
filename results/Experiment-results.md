# Experiment Results — "Trust, but Sample: Quantified Detection in Fingerprint-Cached DPI for Network Monitoring"

Run date: 2026-12-04/05 (IoT-23 runs 2026-12-05). All figures from actual
runs; JSON artifacts in `results/`. Neutral voice throughout.

> **Dataset change (2026-12-04/05):** CICIDS2017 was removed from the
> evaluation by user decision ("Lets remove 2017 and add iot23 data")
> and replaced by IoT-23. CICIDS2017 numbers below are retained for the
> record (JSONs kept on disk) but no longer appear in the manuscript.
> IoT-23 results are in the dedicated section before "Caveats".

## Protocol (frozen)

- **DPI proxy:** RandomForest, 300 trees, `random_state=42`, trained on a
  stratified 30% split (seed 42; capped at 500,000 rows for CICIDS2017 and
  CSE-CIC-IDS2018). Predictions precomputed once for the 70% replay stream;
  a flow counts as inspected exactly when the replay consults the stored
  prediction. Median imputation; inf → NaN.
- **Replay:** sequential pass in timestamp order (CICIDS2017,
  CSE-CIC-IDS2018, CESNET) or file order (CICIoMT2024 sampled set has no
  timestamps). Cache miss/expired → inspect; predicted-benign flows insert
  the fingerprint with TTL. Cache hit → skip, except with probability p the
  flow is sampled for re-validation inspection. Seeds {42, 3, 5, 10} for
  p > 0 cells; mean ± std reported in JSON.
- **Fingerprint:** SHA-256 (first 16 hex chars) of a tuple of stable,
  non-label-derived features. Per dataset:
  - *CICIoMT2024:* dominant protocol (≥0.5 among TCP/UDP/ICMP/ARP/IGMP/LLC/IPv,
    else "mixed"), dominant service (≥0.5 among HTTP/HTTPS/DNS/Telnet/SMTP/
    SSH/IRC/DHCP, else "mixed"), Duration bucket, AVG packet-size bucket,
    Number (packet-count) bucket. 199 unique fingerprints.
  - *CICIDS2017:* protocol, destination_port, Fwd Packet Length Mean bucket,
    Flow Duration bucket, Total Fwd Packets bucket. 168,567 unique.
  - *CSE-CIC-IDS2018:* Protocol, Dst Port, Fwd Pkt Len Mean bucket, Flow
    Duration bucket, Tot Fwd Pkts bucket (same bucket edges as CICIDS2017).
    97,857 unique.
  - *CESNET-TLS-Year22:* real TLS fingerprints — JA3+SNI+dst_port, JA3+SNI,
    JA3-only. 63,266 / 63,266 / 2,586 unique.
  - *IoT-23 (added 2026-12-05):* proto, id.resp_p, mean originator
    packet-size bucket (orig_ip_bytes/orig_pkts; edges = CIC FPLM edges),
    duration bucket in seconds (edges = CICIoMT2024 duration edges),
    orig_pkts bucket (edges = CIC TFP edges). 92,382 unique. Hash stored
    as first 8 bytes of SHA-256 (equivalent to the [:16] hex truncation
    above). conn.log.labeled has no JA3/SNI fields — proxy only.
- **TTL sweep:** {300 s, 3600 s, 21600 s, 86400 s} for timestamped datasets;
  flow-count windows {100, 1000, 10000, 50000} for CICIoMT2024.
  Sampling p ∈ {0, 0.01, 0.02, 0.05, 0.10}. IoT-23 TTLs are
  {60 s, 300 s, 3600 s, 86400 s} (60 s added, 21600 s omitted).
- **CPU timing:** wall-clock per 10,000 flows, fingerprint+lookup vs RF
  inference, same machine, single process timing loops.

## RQ1 — Skip rate and compute savings

### CESNET-TLS-Year22 (benign-only, real JA3; 3,608,908 flows, 2021-12-31 → 2022-01-04)

| Fingerprint | TTL 300 s | TTL 3600 s | TTL 21600 s | TTL 86400 s |
|---|---|---|---|---|
| JA3+SNI+port | 0.8512 | 0.8512 | 0.9420 | 0.9687 |
| JA3+SNI | 0.8512 | 0.8512 | 0.9420 | 0.9687 |
| JA3-only | 0.9821 | 0.9821 | 0.9952 | 0.9981 |

JA3+SNI and JA3+SNI+port produce identical fingerprint sets on this sample
(63,266 unique) — destination port adds no discrimination beyond SNI here.
JA3-only collapses to 2,586 fingerprints and skips 98.2% at TTL 300 s, at
the cost of far coarser trust classes.

### Attack datasets (skip rate over all replay flows)

**CICIoMT2024** (198,040 replay flows; 85% attack prevalence — overall skip
rate is bounded by the benign share; benign skip rate is the operative
figure):

| TTL (flows) | p=0 | p=0.02 | p=0.05 | benign skip @ p=0.02 |
|---|---|---|---|---|
| 100 | 0.1191 | 0.1166 | 0.1131 | 0.7834 |
| 1000 | 0.1481 | 0.1450 | 0.1406 | 0.9182 |
| 10000 | 0.1834 | 0.1796 | 0.1741 | 0.9661 |
| 50000 | 0.2699 | 0.2643 | 0.2562 | 0.9742 |

**CICIDS2017** (1,979,374 replay flows):

| TTL | p=0 | p=0.02 | p=0.05 | benign skip @ p=0.02 |
|---|---|---|---|---|
| 300 s | 0.7309 | 0.7163 | 0.6945 | 0.7544 |
| 3600 s | 0.8021 | 0.7861 | 0.7621 | 0.8037 |
| 21600 s | 0.8285 | 0.8119 | 0.7872 | 0.8243 |
| 86400 s | 0.8638 | 0.8466 | 0.8207 | 0.8546 |

**CSE-CIC-IDS2018** (2,631,157 replay flows):

| TTL | p=0 | p=0.02 | p=0.05 | benign skip @ p=0.02 |
|---|---|---|---|---|
| 300 s | 0.6370 | 0.6243 | 0.6053 | 0.8483 |
| 3600 s | 0.6908 | 0.6769 | 0.6563 | 0.9002 |
| 21600 s | 0.7029 | 0.6888 | 0.6679 | 0.9151 |
| 86400 s | 0.7097 | 0.6954 | 0.6743 | 0.9233 |


### CPU cost per 10,000 flows

| Dataset | Fingerprint+lookup (s) | RF inference (s) | Ratio |
|---|---|---|---|
| CICIoMT2024 | 0.0104 | 0.1181 | 11.3× |
| CICIDS2017 | 0.0136 | 0.2256 | 16.6× |
| CSE-CIC-IDS2018 | 0.0103 | 0.5297 | 51.3× |
| CESNET | 0.0112 | — (no DPI proxy) | — |

Effective inspection-cost reduction at an operating point ≈
skip_rate × (1 − t_fp/t_rf). At CSE-CIC-IDS2018 TTL 300 s, p=0.02
(skip 0.6243): ≈ 0.6243 × 0.9805 ≈ 61.2% of DPI-proxy compute avoided.

## RQ2 — Detection tradeoff (attack recall vs full-inspection RF baseline)

RF baselines on replay streams: CICIoMT2024 recall 0.9965 (acc 0.9942);
CICIDS2017 recall 0.9956 (acc 0.9986); CSE-CIC-IDS2018 recall 0.9402
(acc 0.9768).

**CICIoMT2024 — recall (loss vs baseline):**

| TTL (flows) | p=0 | p=0.02 | p=0.05 | p=0.10 |
|---|---|---|---|---|
| 100 | 0.9911 (0.0054) | 0.9912 | 0.9914 | 0.9917 |
| 1000 | 0.9810 (0.0154) | 0.9813 | 0.9818 | 0.9825 |
| 10000 | 0.9484 (0.0480) | 0.9494 | 0.9508 | 0.9533 |
| 50000 | 0.8492 (0.1473) | 0.8523 | 0.8566 | 0.8641 |

**CICIDS2017 — recall (loss):**

| TTL | p=0 | p=0.02 | p=0.05 | p=0.10 |
|---|---|---|---|---|
| 300 s | 0.4256 (0.5700) | 0.4369 | 0.4540 | 0.4827 |
| 3600 s | 0.2697 (0.7259) | 0.2842 | 0.3059 | 0.3425 |
| 21600 s | 0.2216 (0.7740) | 0.2370 | 0.2602 | 0.2991 |
| 86400 s | 0.1688 (0.8269) | 0.1852 | 0.2100 | 0.2517 |

**CSE-CIC-IDS2018 — recall (loss):**

| TTL | p=0 | p=0.02 | p=0.05 | p=0.10 |
|---|---|---|---|---|
| 300 s | 0.9048 (0.0354) | 0.9055 | 0.9065 | 0.9083 |
| 3600 s | 0.8515 (0.0887) | 0.8533 | 0.8559 | 0.8604 |
| 21600 s | 0.8479 (0.0923) | 0.8498 | 0.8525 | 0.8571 |
| 86400 s | 0.8465 (0.0938) | 0.8483 | 0.8511 | 0.8558 |

**Reading of RQ2.** The tradeoff is fingerprint-quality-bound, not
sampling-bound. On CICIDS2017 the flow-feature fingerprint proxy collides
heavily across benign and attack flows: at TTL 3600 s, p=0, per-label cache
hit rates reach 0.98 (DDoS), 0.96 (DoS GoldenEye), 0.93 (DoS slowloris),
0.88 (DoS Hulk), and 1.00 (Web Attack – Sql Injection), so most attack
flows inherit trust from benign flows with identical coarse fingerprints
and recall collapses to 0.17–0.43. Sampling at p=0.10 recovers only
0.05–0.08 of recall because the missed volume is enormous (per-class M up
to 72,916 attack hits). On CSE-CIC-IDS2018 the same fingerprint family
separates far better (DoS Hulk and SlowHTTPTest hit rates 0.00;
SSH-Bruteforce 0.0008; GoldenEye 0.90 and Infiltration 0.91 remain the
collision-prone classes), giving a usable operating region. On CICIoMT2024
the 199-fingerprint space separates volumetric attacks almost perfectly
(DDoS hit rate 0.0006, DoS 0.0) while Spoofing (0.298) and MQTT (0.390)
collide most.

**Best operating points (skip vs recall loss):**
- CSE-CIC-IDS2018, TTL 300 s, p=0.02: skip 0.6243, recall loss 0.0347.
  TTL 3600 s, p=0.02: skip 0.6769, loss 0.0869.
- CICIoMT2024, TTL 1000 flows, p=0.02: benign skip 0.9182, recall loss
  0.0151. TTL 100, p=0.02: benign skip 0.7834, loss 0.0052.
- CICIDS2017: no acceptable operating point with the proxy fingerprint;
  least-bad cell is TTL 300 s, p=0.10 (skip 0.6579, recall 0.4827).

### Detection-probability check (empirical vs 1−(1−p)^M)

Per fingerprint class, M = number of attack flows hitting the cache;
empirical class catch rate = fraction of such classes with ≥1 sampled and
RF-detected attack. At p=0.02:

| Dataset / TTL | Classes | M median | M max | Empirical | Theory (mean) |
|---|---|---|---|---|---|
| CICIoMT2024 / 1000 | 30 | 8.5 | 1,529 | 0.400 | 0.364 |
| CICIDS2017 / 3600 s | 559 | 89 | 63,456 | 0.626 | 0.630 |
| CSE-CIC-IDS2018 / 3600 s | 4,161 | 1 | 34,899 | 0.010 | 0.058 |

CICIoMT2024 and CICIDS2017 track theory closely. CSE-CIC-IDS2018 falls
below theory: the median class has M=1, and the empirical catch rate
(0.010) is roughly half of p × RF-recall (0.019), consistent with
cache-hitting attack flows being a harder-than-average subset for the RF
(their fingerprints were inserted by flows the RF called benign).

## RQ3 — Evasion

### (a) Mimicry (all attack flows assigned the modal benign fingerprint)

Modal benign fingerprint share of benign replay flows: CICIoMT2024 0.2835,
CICIDS2017 0.1431, CSE-CIC-IDS2018 0.1041. TTL: 1000 flows (CICIoMT2024),
3600 s (others).

| Dataset | p | Attack cache-hit rate | Attack recall |
|---|---|---|---|
| CICIoMT2024 | 0 | 0.1062 | 0.8937 |
| CICIoMT2024 | 0.02 | 0.1062 | 0.8957 |
| CICIDS2017 | 0 | 0.9998 | 0.0002 |
| CICIDS2017 | 0.02 | 0.9998 | 0.0201 |
| CSE-CIC-IDS2018 | 0 | 0.4544 | 0.5456 |
| CSE-CIC-IDS2018 | 0.02 | 0.4544 | 0.5535 |

Mimicry success is bounded by how often the target fingerprint is actually
in the cache during attack bursts. On CICIDS2017 the modal benign
fingerprint is effectively always resident, so mimicry is near-total
(recall 0.0002 at p=0; sampling at p=0.02 lifts recall only to 0.0201,
matching the sampling rate). On CICIoMT2024 the modal fingerprint covers
only 10.6% of attack-flow moments (file-order replay interleaves captures,
so TTL expiry bites), limiting mimicry damage.

### (b) Low-and-slow (M injected attack flows in a trusted class; 100 trials/cell)

Empirical P(≥1 caught) tracks 1−(1−p)^M closely on all three datasets
(slightly below theory at small M, consistent with RF recall < 1 on drawn
attack rows). Representative cells (empirical / theory):

| p | M=5 | M=25 | M=100 |
|---|---|---|---|
| 0.01 | 0.05 / 0.049 | 0.24–0.26 / 0.222 | 0.63–0.65 / 0.634 |
| 0.02 | 0.08 / 0.096 | 0.43–0.47 / 0.397 | 0.85–0.88 / 0.867 |
| 0.05 | 0.21–0.22 / 0.226 | 0.71–0.73 / 0.723 | 0.99 / 0.994 |
| 0.10 | 0.35–0.37 / 0.410 | 0.91–0.93 / 0.928 | 1.00 / 1.000 |

Minimum p for P(caught) ≥ 0.9 at M=25 is p=0.10 (empirical 0.91–0.93);
at M=100, p=0.05 suffices (0.99). At M=5 no tested p reaches 0.5
(p=0.10 gives 0.35–0.37) — very-low-volume abuse remains the residual risk,
as theory predicts.

## RQ4 — Fingerprint stability

**CESNET (JA3+SNI+port, infinite-TTL hit rate = share of a service's flows
whose fingerprint appeared earlier):** top services are extremely stable —
facebook-graph 0.9983 (202 fingerprints / 120,667 flows),
microsoft-diagnostic 0.9993 (72 / 108,373), microsoft-update 0.9965,
outlook 0.9905, teams 0.9892. The least stable top-10 service is office365
at 0.9544 (4,883 fingerprints). Weekly fingerprint-set overlap (Jaccard,
only ~4 days of data spanning week labels 2021-52/2022-00/2022-01):
consecutive-week Jaccard ranges 0.06–0.75 across top services, depressed
by the partial first/last weeks; full per-service tables are in
`cesnet_sweep.json`.

**CICIoMT2024 by label (TTL 10000 flows, p=0):** Benign hit rate 0.9867;
attack classes: MQTT 0.3904, Spoofing 0.2983, Recon 0.0822, DDoS 0.0006,
DoS 0.0. By dominant protocol/service the same pattern holds (full tables
in JSON). The dataset has no device identifiers; protocol/service classes
serve as the device-class proxy, as stated in the scope.

**CICIDS2017 / CSE-CIC-IDS2018 by label:** see RQ2 discussion; full tables
in JSON (`hit_rate_by_label_TTL3600_p0`).

## IoT-23 (added 2026-12-05; replaces CICIDS2017)

Subset: Capture-48-1 (Mirai, 3,394,338 flows), Capture-1-1 (Hide and
Seek, 1,008,748), Honeypot-5-1 (Amazon Echo, 1,374), Honeypot-4-1
(Philips HUE, 452). Total 4,404,912 flows, 89.2% Malicious. Concatenated,
replayed in timestamp order (capture blocks chronological: May 2018 →
Mar 2019). Train 499,999 (capped), replay 3,083,439. Code:
`code/run_iot23.py`; JSON: `iot23_sweep.json`. Runtime
421 s (after one service-restart-killed attempt; protocol identical).

**RF baseline on replay:** accuracy 0.9999, attack recall 1.0000
(16 FN among 2,751,054 replay attacks), FPR 0.0011. Port-scan-dominated
traffic is trivially separable by the RF.

**Sweep (skip / benign skip; recall loss < 10⁻⁶ in every cell):**

| TTL | p=0 | p=0.02 | p=0.05 | benign skip @ p=0.02 |
|---|---|---|---|---|
| 60 s | 0.0041 | 0.0041 | 0.0039 | 0.0377 |
| 300 s | 0.0070 | 0.0068 | 0.0066 | 0.0635 |
| 3600 s | 0.0121 | 0.0119 | 0.0115 | 0.1104 |
| 86400 s | 0.0505 | 0.0495 | 0.0480 | 0.4589 |

**Best operating point** (rule: p=0.02 cell with max skip s.t. loss
≤ 0.05; all cells qualify): TTL 86400 s, p=0.02 — skip 0.0495, benign
skip 0.4589, recall loss 6.4×10⁻⁷. TTL choice on IoT-23 is a staleness
decision, not a detection tradeoff.

**Why zero loss:** per-detailed-label hit rates at TTL 3600 s, p=0 —
Benign 0.1127; PartOfAHorizontalPortScan (n=2,747,918) 0.0000; Attack
0.0000; C&C-HeartBeat-Attack 0.0000; C&C-PartOfAHorizontalPortScan
0.0000; C&C 0.0000; C&C-HeartBeat-FileDownload 0.0000. Attack flows
never hit benign-inserted entries. Detection-probability check is
degenerate: ≤4 classes ever record an attack hit (M ≤ 3).

**Q3 insertion accounting:** TTL 3600 s — 294,580 insertions, 14 FN
(4.8×10⁻⁵), 2 attack hits, 100% FN-origin, 7 distinct FN-inserted
fingerprints. TTL 86400 s — 176,415 insertions, 10 FN (5.7×10⁻⁵),
8 attack hits, 100% FN-origin. Insertion poisoning is the *only*
channel by which attacks ever hit the cache on IoT-23.

**Mimicry (TTL 3600 s):** modal benign fingerprint share 0.0126;
attack hit rate 0.0981; recall 0.9019 (p=0), 0.9038 (p=0.02). Benign
sparsity caps mimicry residency.

**Low-and-slow:** tracks theory like the other datasets (RF recall ≈ 1):
p=0.10, M=25 → 0.93; M=5 → 0.37; p=0.05, M=100 → 0.99.

**5-tuple ablation (Q4 replacement; conn.log carries a true 5-tuple,
2,312,218 unique):** TTL 300 s p=0.02 skip 0.0066 (benign 0.0614);
TTL 3600 s p=0.02 skip 0.0076 (benign 0.0702); zero recall loss at all
cells. Fingerprint cache at matched cells: 0.0068 / 0.0119 — 1.0–1.6×
the 5-tuple skip, also zero loss. Both mechanisms are bounded by
benign sparsity on IoT-23.

**CPU per 10k flows:** fingerprint+lookup 0.0112 s, RF 0.0794 s →
ratio 7.1×. (The manuscript CPU range becomes 7–51×.)

**Reading.** IoT-23 is the mirror failure mode of collision-driven
loss: perfect separation (zero collisions on benign entries) with
sparse benign reuse. Benign skip reaches only 0.1127 at TTL 3600 s
(vs 0.9002 IDS2018, 0.9182 CICIoMT2024 at their operating points)
because benign flows (332,385 in replay, concentrated in Capture-1-1)
repeat too slowly. Section VI of the manuscript is reframed around
the two properties: discriminative strength (IDS2018 full vs
early-flow fingerprint) and benign reuse (IoT-23).

## Caveats and limitations (stated plainly)

1. **Proxy fingerprints on attack datasets.** CICIDS2017 (removed),
   CSE-CIC-IDS2018, IoT-23, and CICIoMT2024 lack JA3/SNI/certificate
   fields. The flow-feature fingerprint used here is far coarser than a
   JA4-style TLS fingerprint. The CICIDS2017 recall collapse (removed
   from the manuscript) and the IDS2018 early-flow losses are properties
   of these proxy fingerprints, and bound what flow-metadata fingerprints
   can achieve; they do not bound JA3/SNI-bound fingerprints, whose skip
   behavior on real traffic (CESNET) is measured separately. No dataset
   combines real JA3 with attack labels, so the two halves of the claim
   rest on different data. IoT-23's zero-loss result is likewise a
   property of its traffic (port-scan-dominated, trivially separable);
   it does not imply proxy fingerprints separate attacks generally.
2. **DPI proxy.** "Inspection" is an RF classifier over flow features, not
   payload DPI. CPU ratios (11–51×) are RF-vs-hash ratios on one VM
   (1.5 shared CPUs); absolute times will differ elsewhere, ratios are the
   portable quantity.
3. **CICIoMT2024 replay order.** No timestamps exist in the sampled set;
   file order groups flows by capture file, which inflates short-window
   cache locality relative to true interleaved traffic. TTL is expressed
   in flow-count windows for this dataset.
4. **CESNET sample span.** Fetched shards cover 2021-12-31 → 2022-01-04
   (~4 days), not a full year. Weekly-overlap figures rest on partial
   weeks and are indicative only.
5. **CSE-CIC-IDS2018 quirks.** Three of four day-files contain exactly
   1,048,575 rows (release packaging artifact). 34 embedded header rows
   were dropped (unparseable timestamps). A small number of timestamps
   parse to 1970 (mixed-format artifact); those rows sort first and do not
   affect aggregate rates materially, but exact replay order for those
   rows is uncertain.
6. **Mimicry model.** The mimicry test assigns the modal benign fingerprint
   directly (perfect fingerprint forgery). Real JA4 mimicry additionally
   requires matching SNI/certificate bindings, which this test does not
   model; results are an upper bound on attacker success against
   metadata-only fingerprints and say nothing about cert-bound variants.
7. **Adaptive escalation not evaluated.** The scope's escalation rule
   (anomaly → 100% sampling + eviction) was not part of the frozen sweep;
   sampling results are for fixed-p operation.
8. **Train/replay split.** Stratified random split (seed 42) mixes captures
   across train and replay; a capture-disjoint split would lower RF
   baseline recall (as measured for the IEEE paper) and shift all recall
   figures down together. Relative comparisons across (TTL, p) cells are
   unaffected in structure.
9. **IoT-23 subset composition.** Four captures from different periods
   (2018–2019) concatenated; benign traffic concentrated in
   Capture-1-1's background flows (469,275 of 474,835 benign) plus two
   small honeypot captures (1,826 flows). Benign-reuse figures
   characterize this subset, not IoT traffic generally. The third benign
   capture (Somfy, 139 flows) returned 404 and was not fetched.
10. **IoT-23 RF features.** Numeric conn fields + one-hot
    proto/service/conn_state (34 features). Identifiers excluded (uid,
    IPs); history and tunnel_parents excluded (free-text/set fields).

## Artifacts

- `results/ciciomt2024_sweep.json`
- `results/cicids2017_sweep.json` (retained; dataset removed
  from evaluation 2026-12-04)
- `results/cse_cic_ids2018_sweep.json`
- `results/cesnet_sweep.json`
- `results/iot23_sweep.json` (sweep + detection check +
  hit rates + Q3 insertions + evasion + 5-tuple ablation)
- `results/iot23_sweep_partial.json` (checkpoint of the
  sweep phase; superseded by iot23_sweep.json)
- `results/evasion.json` (CICIoMT2024/CICIDS2017/IDS2018;
  IoT-23 evasion lives in iot23_sweep.json)
- Code: `code/{common,run_ciciomt,run_cicids,run_ids2018,run_cesnet,run_evasion,run_iot23}.py`
  (paths via env vars `TBS_CICIOMT`, `TBS_CICIDS`, `TBS_DATA_DIR`,
  `TBS_IOT23_DIR` or repo-relative defaults; no secrets, no absolute
  home paths).
- Figures regenerated 2026-12-05 by `code/make_figs.py`
  (fig1–fig4, all values from JSONs; fig3 style follows make_fig5.py).
- Provenance: `files/Dataset-provenance.md`.
