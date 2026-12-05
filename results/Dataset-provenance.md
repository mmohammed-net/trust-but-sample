# Dataset Provenance — Trust, but Sample

All datasets are public. No dissertation data used. Fetch date: 2026-12-04/05 (UTC).

## 1. CICIoMT2024 (sampled v2, already on disk)

- Source: sampled v2 CSV.gz from the IEEE Networking Letters paper's
  reproducibility package (original UNB CICIoMT2024 release, registered
  download via the author's UCSF Box share, 2026-11-28).
- File: `ciciomt2024_sampled_v2.csv.gz` in
  the sampled file described below
- Rows: 282,913; 45 numeric flow-feature columns + label + source_file.
- Original source zip SHA-256 (recorded 2026-11-28):
  `233d1e9e8266f8acc18fa7e7f614babca9ca8bb5f9c5f767cab2bee9fef19636`
- No timestamp, device, IP, or MAC columns. Protocol/service values are
  fractional proportions (0–1). Replay uses file order; TTL in flow-count
  windows.

## 2. CICIDS2017 (GeneratedLabelledFlows) — REMOVED from evaluation 2026-12-04

> Removed from the paper's evaluation by user decision (2026-12-04:
> "Lets remove 2017 and add iot23 data"), replaced by IoT-23 (Section 5).
> The data file and all CICIDS2017 result JSONs are retained on disk for
> the record; no CICIDS2017 numbers appear in the manuscript.

- Original: UNB Canadian Institute for Cybersecurity, CIC-IDS2017
  (https://www.unb.ca/cic/datasets/ids-2017.html). The raw CSVs from the
  Array paper were not retained on disk; a public mirror was fetched.
- Mirror used: Hugging Face `veera33/CIC-IDS2017`, file
  `Network-Flows/CICIDS_Flow.parquet` (GeneratedLabelledFlows content:
  flow_id, source/destination IP+port, protocol, Timestamp, 78 CICFlowMeter
  features, attack_label).
- Fetched: 2026-12-04. Size: 369,814,810 bytes.
- SHA-256: `e64f6adfbcb7f96b018cf36c731be64ef4de3353ccd7340b190590734a0dda35`
- Rows: 2,827,677. Timestamp range after parse (d/m/yyyy, mixed padding):
  2017-07-03 01:00:01 → 2017-07-07 12:59:00. All timestamps parsed.

## 3. CESNET-TLS-Year22 (bounded sample)

- Original: CESNET-TLS-Year22, Zenodo record 10608607 (full release 30.5 GB;
  not downloaded in full).
- Mirror used: Hugging Face `Lystea/CESNET-TLS-YEAR22-PARQUET`,
  auto-converted parquet shards `default/train/0.parquet` … `3.parquet`
  (fetched via the HF parquet API).
- Fetched: 2026-12-04. Rows: shard 0 = 487,081; shard 1 = 588,023;
  shard 2 = 1,220,581; shard 3 = 1,313,223. Total 3,608,908 rows.
- Timestamp range (ts_start, UTC): 2021-12-31 22:00 → 2022-01-04 22:00
  (first ~4 days of the capture year; shards are time-ordered chunks).
- Columns used: ts_start, tls_sni, tls_ja3, tls_ja4, dst_port,
  label_service, tls_present, bytes, packets. 180 service labels; benign
  only (no attack labels). tls_present and tls_ja3 non-null for 100% of
  fetched rows.
- SHA-256:
  - shard0: `36129e4fe53466940bf3ac70b8743e7b084da5badfa221560e3b0605b6731fa2`
  - shard1: `518e02c1fbd884318bf89952903bdc1df8b4d503382c50c1e20c7aea432a72cf`
  - shard2: `dc4b4fb265f9a1220b65426fdecb02a6385fa08410a715711520892f09cf49bd`
  - shard3: `56f67712e993090d45eb9cc850bbb1ec176400a44a1fc1e0923cf24bae3f5160`

## 4. CSE-CIC-IDS2018 (4 day-files)

- Original: UNB CIC, CSE-CIC-IDS2018 "Processed Traffic Data for ML
  Algorithms" (https://www.unb.ca/cic/datasets/ids-2018.html). UNB download
  requires registration; a public mirror of the same release files was used.
- Mirror used: Hugging Face `pcy12345BSU/CSE-CIC-IDS-2018`, folder `data/`,
  original `*_TrafficForML_CICFlowMeter.csv` filenames (80 columns incl.
  Timestamp, Dst Port, Protocol, Label — unaltered feature set).
- Files fetched (2026-12-04):
  - `Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv` (FTP/SSH brute
    force day): 1,048,575 rows, 358,223,333 bytes,
    SHA-256 `acff8bc61376ee031d80878ee6099e0b1a87a1bd711d8068298421418c9f8147`
  - `Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv` (DoS day):
    1,048,575 rows, 375,945,899 bytes,
    SHA-256 `fa2947a8256d81ee9103ae16139d62d0e17aa23e696ee80d9e76fb51c01c9c4b`
  - `Friday-16-02-2018_TrafficForML_CICFlowMeter.csv` (DDoS day):
    1,048,575 rows, 333,723,605 bytes,
    SHA-256 `1a4919faa0c49c7af97230b0c2d076eba23ee6dd81103a3801d51ac316355d8b`
  - `Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv` (Infiltration day):
    613,104 rows, 209,249,758 bytes,
    SHA-256 `f15e2a12304446058a0186c8ad67de2bd15735a9ba5c70c9a1f4c4242ab06771`
- Total: 3,758,829 flows. Note: three files contain exactly 1,048,575 rows
  (2^20 − 1), an artifact of the original release packaging.
- A second mirror (`ddosdub/CSECICIDS2018`, `csecicids2018.parquet`,
  6,659,532 rows, SHA-256
  `bd38138fecc685814b067bc12047d0b5d940e1724b3ba3d808f8f943ad5f3bf6`) was
  downloaded first but NOT used: it lacks Timestamp and Dst Port columns
  and renames several features, so it cannot support time-ordered replay.

## 5. IoT-23 (bounded subset, added 2026-12-05)

- Original: Stratosphere Laboratory, IoT-23 (Aposemat):
  https://www.stratosphereips.org/datasets-iot23. Licence CC-BY.
  20 malware captures (malware executed on a Raspberry Pi) + 3 benign
  captures (real IoT devices), 2018–2019, >325M labeled flows total.
- Form used: the LIGHT release files only — per-scenario
  `bro/conn.log.labeled` (Zeek connection logs with expert labels).
  No pcaps downloaded; no JA3 extraction attempted. **conn.log.labeled
  contains no JA3/SNI/certificate fields** — fingerprints for IoT-23 are
  flow-feature proxies (see Experiment-results.md).
- Source: official public datasets area,
  `https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/<capture>/bro/conn.log.labeled`.
  Fetched 2026-12-05 (UTC). Local copies in
  `data/iot23/`.
- Subset selection (bounded to the 1–5M-flow range; ≥2 malware families
  + benign device captures; captures concatenated and replayed in
  timestamp order, as with the four CSE-CIC-IDS2018 day-files):

  | Capture | Type | Flows (data rows) | Bytes | SHA-256 |
  |---|---|---|---|---|
  | CTU-IoT-Malware-Capture-48-1 (Mirai) | malware | 3,394,338 | 531,738,215 | `9f69946243df93c199876c0783cb4b5fb188e6d2325c593858f2db8fb5fa847f` |
  | CTU-IoT-Malware-Capture-1-1 (Hide and Seek) | malware | 1,008,748 | 148,305,428 | `953e8c27a9b2fcfc2776aa136baf9249e6dde4cf752b9192ac7ca0e63b86e232` |
  | CTU-Honeypot-Capture-5-1 (Amazon Echo) | benign | 1,374 | 182,147 | `f36db06e7d6ba7364e932a5b003f75835e004b320d70019e8a2f0ba8685d9262` |
  | CTU-Honeypot-Capture-4-1 (Philips HUE) | benign | 452 | 61,653 | `aebe40ea0e03b120265a5c7bc140dd9b0d3fe2fce65559e84776b7dd5360e71e` |

  Total: 4,404,912 flows; 3,930,077 Malicious (89.2%), 474,835 Benign
  (10.8%). Label case differs by capture (`Malicious`/`Benign` in
  malware captures, `benign` in honeypot captures); normalized
  case-insensitively. Detailed labels: PartOfAHorizontalPortScan
  (dominant), C&C, C&C-HeartBeat-Attack, C&C-HeartBeat-FileDownload,
  C&C-PartOfAHorizontalPortScan, Attack; benign detailed label `-`.
- Timestamp ranges (epoch s): Capture-1-1 1525879831 → 1526282683
  (2018-05-09 → 2018-05-14); Honeypot-5-1 1537522822 → 1537542573;
  Honeypot-4-1 1540469197 → 1540547904; Capture-48-1 1551377733 →
  1551412914 (2019-03-01 → 2019-03-02). Concatenation + sort therefore
  replays capture blocks in chronological order.
- Deviations/notes: (a) The third benign capture
  (CTU-Honeypot-Capture-7-1, Somfy doorlock, 139 flows per the scenario
  table) returned HTTP 404 at the individual-scenario path and was not
  fetched; 139 flows are immaterial at this scale. (b) Capture-48-1
  download was interrupted once (curl error 18, 4.36 MB short) and
  completed by resume; final size matches the server Content-Length
  exactly. (c) Row counts above are parsed data rows (header/`#close`
  lines excluded); the scenario table's "Total Flows" for Capture-48-1
  (3,394,347) exceeds the parsed count by 9, i.e., it appears to count
  non-data lines. (d) Benign flows are concentrated in Capture-1-1
  (469,275 of 474,835); Capture-48-1 contains only 3,734 benign flows.
  (e) Format: 21 tab-separated Zeek fields per row; `label` and
  `detailed-label` are appended space-separated in the last field.
  0 malformed lines skipped in parsing.
