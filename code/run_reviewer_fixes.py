"""Reviewer-fix Phase 1 runs (2026-12-04 review: Q2, Q3/M8, Q4).

Q3/M8: insertion accounting — fraction of trust-cache insertions caused by
RF false negatives (attack flows predicted benign), per attack dataset, at
recommended TTLs. Insertions are p-invariant in this implementation
(sampled hits never write the cache), so p=0 accounting suffices.

Q2: early-flow fingerprint on CSE-CIC-IDS2018 — fields computable at or
near flow start only:
  - Protocol, Dst Port (first packet)
  - Init Fwd Win Byts bucket (TCP window from the initial SYN packet)
  - Fwd Pkt Len Min bucket (whole-flow minimum used as a first-packet-size
    proxy; approximation, stated as such)
Excludes Flow Duration, Tot Fwd Pkts, Fwd Pkt Len Mean (end-of-flow
aggregates used by the full fingerprint).
Sweep TTL {300, 3600} x p {0, 0.02, 0.05}, seeds as in the main sweep.

Q4: per-connection (5-tuple) caching ablation. CSE-CIC-IDS2018 ML CSVs
carry no Src/Dst IP or Src Port columns, and CICIoMT2024 has no IP/MAC
columns, so a true 5-tuple key exists only in CICIDS2017 (parquet has
source_ip, source_port, destination_ip, destination_port, protocol).
Q4 therefore runs on CICIDS2017 with the same replay protocol.

RF protocol identical to run_cicids.py / run_ids2018.py / run_ciciomt.py:
stratified 30% train (seed 42, capped at 500k), RF 300 trees seed 42,
predictions precomputed on the 70% replay stream.

Usage: python run_reviewer_fixes.py <ciciomt|ids2018|cicids>
Outputs JSONs in ../results/ (q3_insertions.json merged across datasets,
q2_earlyflow.json, q4_fivetuple.json).
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import replay, sha256_fp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TBS_DATA_DIR", os.path.join(HERE, "..", "data"))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

FPLM_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES = [1000, 10000, 100000, 1000000, 10000000, 100000000]
TFP_EDGES = [1, 2, 5, 10, 50, 100, 1000]
WIN_EDGES = [0, 1024, 4096, 8192, 16384, 32768, 65535]


def replay_insertions(fp_codes, basis, ttl, rf_pred, y_true):
    """p=0 replay with insertion accounting.

    cache[fp] = (expiry, origin); origin 0 = inserted by a truly benign
    flow, 1 = inserted by an RF false negative (attack predicted benign).
    Counts insertion events (every inspected-benign miss writes the cache),
    distinct fingerprints ever FN-inserted, and attack cache hits split by
    the origin of the live entry.
    """
    cache = {}
    n_ins = 0
    n_ins_fn = 0
    n_ins_benign = 0
    fn_fps = set()
    attack_hits = 0
    attack_hits_fn_origin = 0
    attack_hits_benign_origin = 0
    benign_hits = 0
    n = len(fp_codes)
    for i in range(n):
        fp = int(fp_codes[i])
        ent = cache.get(fp)
        now = basis[i]
        if ent is not None and ent[0] > now:
            if y_true[i] == 1:
                attack_hits += 1
                if ent[1] == 1:
                    attack_hits_fn_origin += 1
                else:
                    attack_hits_benign_origin += 1
            else:
                benign_hits += 1
        else:
            if rf_pred[i] == 0:
                origin = 1 if y_true[i] == 1 else 0
                cache[fp] = (now + ttl, origin)
                n_ins += 1
                if origin == 1:
                    n_ins_fn += 1
                    fn_fps.add(fp)
                else:
                    n_ins_benign += 1
    return {
        "ttl": ttl,
        "insertion_events": n_ins,
        "insertions_from_benign": n_ins_benign,
        "insertions_from_false_negatives": n_ins_fn,
        "fn_insertion_fraction": (n_ins_fn / n_ins) if n_ins else None,
        "distinct_fps_ever_fn_inserted": len(fn_fps),
        "attack_cache_hits": attack_hits,
        "attack_hits_fn_origin": attack_hits_fn_origin,
        "attack_hits_benign_origin": attack_hits_benign_origin,
        "attack_hit_fn_origin_fraction": (
            attack_hits_fn_origin / attack_hits) if attack_hits else None,
        "benign_cache_hits": benign_hits,
    }


def sweep_cells(fp_codes, basis, y_rp, rf_pred, ttls, ps, baseline_recall,
                ttl_key):
    seeds = [42, 3, 5, 10]
    cells = []
    for ttl in ttls:
        for p in ps:
            run_seeds = [42] if p == 0 else seeds
            runs = [replay(fp_codes, basis, float(ttl), rf_pred, y_rp, p, s)
                    for s in run_seeds]
            cell = {ttl_key: ttl, "p": p, "n_seeds": len(runs)}
            for k in ["skip_rate", "inspected_fraction", "attack_recall",
                      "benign_skip_rate"]:
                vals = [r[k] for r in runs]
                cell[k] = float(np.mean(vals))
                cell[k + "_std"] = float(np.std(vals))
            cell["recall_loss_vs_baseline"] = baseline_recall - cell["attack_recall"]
            cells.append(cell)
            print(f"TTL={ttl} p={p}: skip={cell['skip_rate']:.4f} "
                  f"recall={cell['attack_recall']:.4f} "
                  f"loss={cell['recall_loss_vs_baseline']:.4f}", flush=True)
    return cells


def load_q3():
    p = os.path.join(OUT, "q3_insertions.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"note": "Insertions are p-invariant (sampled hits never write "
                    "the cache); accounting at p=0."}


def save_q3(d):
    with open(os.path.join(OUT, "q3_insertions.json"), "w") as f:
        json.dump(d, f, indent=2)


# ---------------------------------------------------------------- CICIoMT
PROTOCOLS = ["TCP", "UDP", "ICMP", "ARP", "IGMP", "LLC", "IPv"]
SERVICES = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "DHCP"]
IOMT_DUR = [0.001, 0.01, 0.1, 1, 10, 100]
IOMT_AVG = [60, 100, 200, 500, 1000, 1400]
IOMT_NUM = [2, 5, 10, 50, 100, 1000]


def dominant(df, cols, thresh=0.5):
    sub = df[cols].fillna(0)
    idx = sub.values.argmax(axis=1)
    mx = sub.values.max(axis=1)
    names = np.array(cols)
    return np.where(mx >= thresh, names[idx], "mixed")


def run_ciciomt():
    data = os.environ.get(
        "TBS_CICIOMT",
        os.path.join(HERE, "..", "data",
                     "ciciomt2024_sampled_v2.csv.gz"))
    df = pd.read_csv(data)
    y = (df["label"] != "Benign").astype(int).values
    feature_cols = [c for c in df.columns if c not in ("label", "source_file")]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    proto = dominant(df, PROTOCOLS)
    svc = dominant(df, SERVICES)
    dur_b = np.digitize(df["Duration"].fillna(0).values, IOMT_DUR)
    avg_b = np.digitize(df["AVG"].fillna(0).values, IOMT_AVG)
    num_b = np.digitize(df["Number"].fillna(0).values, IOMT_NUM)
    fps = [sha256_fp((p, s, int(d), int(a), int(n)))
           for p, s, d, a, n in zip(proto, svc, dur_b, avg_b, num_b)]
    idx = np.arange(len(df))
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    rp = np.sort(rp)
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X.iloc[tr], y[tr])
    pred = rf.predict(X.iloc[rp]).astype(np.int8)
    del rf
    gc.collect()
    fp_codes = pd.factorize(pd.Series(fps))[0][rp].astype(np.int64)
    basis = np.arange(len(rp), dtype=float)
    y_rp = y[rp]
    res = {}
    for ttl in (1000, 10000):
        res[str(ttl)] = replay_insertions(fp_codes, basis, float(ttl),
                                          pred, y_rp)
        print("CICIoMT TTL", ttl, res[str(ttl)], flush=True)
    q3 = load_q3()
    q3["CICIoMT2024"] = {"ttl_unit": "flows", "by_ttl": res,
                        "rf_replay_fn_total": int(((pred == 0) & (y_rp == 1)).sum()),
                        "rf_replay_attacks": int(y_rp.sum())}
    save_q3(q3)
    print("Q3 CICIoMT done", flush=True)


# ---------------------------------------------------------------- IDS2018
DAY_FILES = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
             "Friday-16-02-2018", "Wednesday-28-02-2018"]


def load_ids2018():
    ts_parts, y_parts = [], []
    fields = {k: [] for k in ("proto", "dport", "fplm", "dur", "tfp",
                              "fplmin", "win")}
    X_parts = []
    feature_cols = None
    for day in DAY_FILES:
        p = os.path.join(DATA_DIR, f"{day}_TrafficForML_CICFlowMeter.csv")
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        print(day, len(d), flush=True)
        if feature_cols is None:
            feature_cols = [c for c in d.columns
                            if c not in ("Timestamp", "Label")]
        ts_parts.append(pd.to_datetime(d["Timestamp"], format="mixed",
                                       errors="coerce").values)
        y_parts.append((d["Label"] != "Benign").astype(np.int8).values)
        fields["proto"].append(pd.to_numeric(
            d["Protocol"], errors="coerce").fillna(-1).astype(int).values)
        fields["dport"].append(pd.to_numeric(
            d["Dst Port"], errors="coerce").fillna(-1).astype(int).values)
        fields["fplm"].append(pd.to_numeric(
            d["Fwd Pkt Len Mean"], errors="coerce").fillna(0).values)
        fields["dur"].append(pd.to_numeric(
            d["Flow Duration"], errors="coerce").fillna(0).values)
        fields["tfp"].append(pd.to_numeric(
            d["Tot Fwd Pkts"], errors="coerce").fillna(0).values)
        fields["fplmin"].append(pd.to_numeric(
            d["Fwd Pkt Len Min"], errors="coerce").fillna(0).values)
        fields["win"].append(pd.to_numeric(
            d["Init Fwd Win Byts"], errors="coerce").fillna(-1).values)
        Xp = np.empty((len(d), len(feature_cols)), dtype=np.float32)
        for j, c in enumerate(feature_cols):
            Xp[:, j] = pd.to_numeric(d[c], errors="coerce").values.astype(np.float32)
        X_parts.append(Xp)
        del d
        gc.collect()
    ts = pd.Series(np.concatenate(ts_parts))
    y = np.concatenate(y_parts)
    fields = {k: np.concatenate(v) for k, v in fields.items()}
    X = np.concatenate(X_parts)
    del X_parts
    gc.collect()
    ok = ts.notna().values
    ts = ts[ok].reset_index(drop=True)
    y = y[ok]
    fields = {k: v[ok] for k, v in fields.items()}
    X = X[ok]
    order = np.argsort(ts.values)
    ts = ts.iloc[order].reset_index(drop=True)
    y = y[order]
    fields = {k: v[order] for k, v in fields.items()}
    X = X[order]
    return ts, y, fields, X


def train_rf(X, y):
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    idx = np.arange(len(y))
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    if len(tr) > 500000:
        rng = np.random.default_rng(42)
        keep = []
        for cls in (0, 1):
            pool = tr[y[tr] == cls]
            frac = 500000 / len(tr)
            keep.append(rng.choice(pool, size=int(len(pool) * frac),
                                   replace=False))
        tr = np.sort(np.concatenate(keep))
    rp = np.sort(rp)
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr])
    pred = rf.predict(X[rp]).astype(np.int8)
    baseline = float(((pred == 1) & (y[rp] == 1)).sum()
                     / max((y[rp] == 1).sum(), 1))
    print(f"RF baseline recall={baseline:.4f} train={len(tr)} replay={len(rp)}",
          flush=True)
    del rf
    gc.collect()
    return rp, pred, baseline


def run_ids2018():
    ts, y, f, X = load_ids2018()
    print("rows:", len(y), flush=True)
    # full fingerprint (as in run_ids2018.py)
    fplm_b = np.digitize(f["fplm"], FPLM_EDGES)
    dur_b = np.digitize(f["dur"], DUR_EDGES)
    tfp_b = np.digitize(f["tfp"], TFP_EDGES)
    fps_full = [sha256_fp((int(p), int(dp), int(a), int(b), int(c)))
                for p, dp, a, b, c in zip(f["proto"], f["dport"],
                                          fplm_b, dur_b, tfp_b)]
    # early-flow fingerprint (Q2)
    fplmin_b = np.digitize(f["fplmin"], FPLM_EDGES)
    win_b = np.digitize(f["win"], WIN_EDGES)
    fps_early = [sha256_fp((int(p), int(dp), int(w), int(m)))
                 for p, dp, w, m in zip(f["proto"], f["dport"],
                                        win_b, fplmin_b)]
    n_unique_early = int(pd.Series(fps_early).nunique())
    print("unique early fingerprints:", n_unique_early, flush=True)
    del f
    gc.collect()

    rp, pred, baseline = train_rf(X, y)
    del X
    gc.collect()
    basis = ts.values.astype("datetime64[s]").astype(float)[rp]
    y_rp = y[rp]

    # Q3 on full fingerprint
    fp_codes_full = pd.factorize(pd.Series(fps_full))[0][rp].astype(np.int64)
    res = {}
    for ttl in (300, 3600):
        res[str(ttl)] = replay_insertions(fp_codes_full, basis, float(ttl),
                                          pred, y_rp)
        print("IDS2018 Q3 TTL", ttl, res[str(ttl)], flush=True)
    q3 = load_q3()
    q3["CSE-CIC-IDS2018"] = {"ttl_unit": "seconds", "by_ttl": res,
                            "rf_replay_fn_total": int(((pred == 0) & (y_rp == 1)).sum()),
                            "rf_replay_attacks": int(y_rp.sum()),
                            "rf_baseline_recall": baseline}
    save_q3(q3)
    del fps_full, fp_codes_full
    gc.collect()

    # Q2 sweep on early fingerprint
    fp_codes_early = pd.factorize(pd.Series(fps_early))[0][rp].astype(np.int64)
    cells = sweep_cells(fp_codes_early, basis, y_rp, pred,
                        [300, 3600], [0.0, 0.02, 0.05], baseline,
                        "ttl_seconds")
    out = {
        "dataset": "CSE-CIC-IDS2018 (same load/split/RF as run_ids2018.py)",
        "early_fingerprint": {
            "fields": ["Protocol", "Dst Port",
                       "Init Fwd Win Byts bucket",
                       "Fwd Pkt Len Min bucket"],
            "win_edges": WIN_EDGES, "fplmin_edges": FPLM_EDGES,
            "hash": "SHA-256[:16] of tuple",
            "unique_fingerprints_total": n_unique_early,
            "flow_start_justification": (
                "Protocol and Dst Port are in the first packet; Init Fwd "
                "Win Byts is the TCP window advertised in the initial SYN. "
                "Fwd Pkt Len Min is a whole-flow minimum used as a "
                "first-packet-size proxy (approximation: the minimum is "
                "not knowable at flow start, but it is dominated by small "
                "early packets in practice). Excluded vs full fingerprint: "
                "Flow Duration, Tot Fwd Pkts, Fwd Pkt Len Mean (all "
                "end-of-flow aggregates)."),
        },
        "rf_baseline_recall": baseline,
        "sweep": cells,
    }
    with open(os.path.join(OUT, "q2_earlyflow.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("Q2 done", flush=True)


# ---------------------------------------------------------------- CICIDS2017
DROP_COLS = ["flow_id", "source_ip", "source_port", "destination_ip",
             "Timestamp", "attack_label"]


def run_cicids():
    import pyarrow.parquet as pq
    data = os.environ.get("TBS_CICIDS",
                          os.path.join(DATA_DIR, "CICIDS_Flow.parquet"))
    names = pq.ParquetFile(data).schema_arrow.names
    feat_cols = [c for c in names if c not in DROP_COLS]
    cols = feat_cols + ["Timestamp", "attack_label", "source_ip",
                        "source_port", "destination_ip", "destination_port",
                        "protocol"]
    cols = list(dict.fromkeys(cols))
    df = pd.read_parquet(data, columns=cols)
    print("rows:", len(df), flush=True)
    ts = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True,
                        errors="coerce")
    ok = ts.notna().values
    df = df[ok].reset_index(drop=True)
    ts = ts[ok].reset_index(drop=True)
    order = np.argsort(ts.values)
    df = df.iloc[order].reset_index(drop=True)
    ts = ts.iloc[order].reset_index(drop=True)
    y = (df["attack_label"] != "BENIGN").astype(np.int8).values

    fplm_b = np.digitize(pd.to_numeric(df["Fwd Packet Length Mean"],
                                       errors="coerce").fillna(0).values,
                         FPLM_EDGES)
    dur_b = np.digitize(pd.to_numeric(df["Flow Duration"],
                                      errors="coerce").fillna(0).values,
                        DUR_EDGES)
    tfp_b = np.digitize(pd.to_numeric(df["Total Fwd Packets"],
                                      errors="coerce").fillna(0).values,
                        TFP_EDGES)
    proto = df["protocol"].astype(str).values
    dport = pd.to_numeric(df["destination_port"], errors="coerce").fillna(-1).astype(int).values
    fps = [sha256_fp((p, int(dp), int(a), int(b), int(c)))
           for p, dp, a, b, c in zip(proto, dport, fplm_b, dur_b, tfp_b)]

    # 5-tuple key (Q4)
    five = (df["source_ip"].astype(str) + "|" +
            df["source_port"].astype(str) + "|" +
            df["destination_ip"].astype(str) + "|" +
            df["destination_port"].astype(str) + "|" +
            df["protocol"].astype(str))
    five_codes_all = pd.factorize(five)[0].astype(np.int64)
    n_unique_five = int(five.nunique())
    print("unique 5-tuples:", n_unique_five, flush=True)

    X = np.empty((len(df), len(feat_cols)), dtype=np.float32)
    for j, c in enumerate(feat_cols):
        X[:, j] = pd.to_numeric(df[c], errors="coerce").values.astype(np.float32)
    del df
    gc.collect()

    rp, pred, baseline = train_rf(X, y)
    del X
    gc.collect()
    basis = ts.values.astype("datetime64[s]").astype(float)[rp]
    y_rp = y[rp]

    # Q3 on fingerprint
    fp_codes = pd.factorize(pd.Series(fps))[0][rp].astype(np.int64)
    res = {}
    for ttl in (300, 3600):
        res[str(ttl)] = replay_insertions(fp_codes, basis, float(ttl),
                                          pred, y_rp)
        print("CICIDS2017 Q3 TTL", ttl, res[str(ttl)], flush=True)
    q3 = load_q3()
    q3["CICIDS2017"] = {"ttl_unit": "seconds", "by_ttl": res,
                        "rf_replay_fn_total": int(((pred == 0) & (y_rp == 1)).sum()),
                        "rf_replay_attacks": int(y_rp.sum()),
                        "rf_baseline_recall": baseline}
    save_q3(q3)
    del fps, fp_codes
    gc.collect()

    # Q4 sweep on 5-tuple key
    five_codes = five_codes_all[rp]
    cells = sweep_cells(five_codes, basis, y_rp, pred,
                        [300, 3600], [0.0, 0.02, 0.05], baseline,
                        "ttl_seconds")
    out = {
        "dataset": "CICIDS2017 (same load/split/RF as run_cicids.py)",
        "note": ("CSE-CIC-IDS2018 ML CSVs contain no Src/Dst IP or Src "
                 "Port columns and CICIoMT2024 has no IP/MAC columns, so "
                 "a true 5-tuple key is available only here. CICFlowMeter "
                 "rows are per-connection aggregates, so this measures "
                 "cross-connection 5-tuple reuse (repeated connections "
                 "with identical 5-tuple), not within-connection packet "
                 "fast-pathing, which flow aggregates cannot express."),
        "key": ["source_ip", "source_port", "destination_ip",
                "destination_port", "protocol"],
        "unique_5tuples_total": n_unique_five,
        "rf_baseline_recall": baseline,
        "sweep": cells,
    }
    with open(os.path.join(OUT, "q4_fivetuple.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("Q4 done", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    which = sys.argv[1]
    {"ciciomt": run_ciciomt, "ids2018": run_ids2018,
     "cicids": run_cicids}[which]()
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
