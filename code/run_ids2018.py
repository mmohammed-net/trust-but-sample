"""CSE-CIC-IDS2018 trust-cache experiments (original processed day CSVs,
mirror: HF pcy12345BSU/CSE-CIC-IDS-2018; original UNB CIC release).

Days used: Wednesday-14-02-2018 (FTP/SSH brute force), Thursday-15-02-2018
(DoS), Friday-16-02-2018 (DDoS), Wednesday-28-02-2018 (Infiltration).
Same protocol as CICIDS2017: replay sorted by Timestamp, TTL seconds
{300, 3600, 21600, 86400}, fingerprint = Protocol + Dst Port + Fwd Pkt Len
Mean bucket + Flow Duration bucket + Tot Fwd Pkts bucket (SHA-256).
DPI proxy: RandomForest (300 trees), stratified train split seed 42 capped
at 500k rows; predictions precomputed for 70% replay stream.
Memory-lean: per-file read, float32, numpy indexing.
"""
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import replay, sha256_fp, time_fingerprint_lookup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TBS_DATA_DIR", os.path.join(HERE, "..", "data"))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

FPLM_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES = [1000, 10000, 100000, 1000000, 10000000, 100000000]
TFP_EDGES = [1, 2, 5, 10, 50, 100, 1000]
DAY_FILES = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
             "Friday-16-02-2018", "Wednesday-28-02-2018"]


def load_arrays():
    """Per-file read -> numpy arrays (memory-lean; no full DataFrame concat)."""
    ts_parts, y_parts, label_parts = [], [], []
    fp_field_parts = {k: [] for k in ("proto", "dport", "fplm", "dur", "tfp")}
    X_parts = []
    file_rows = {}
    feature_cols = None
    for day in DAY_FILES:
        p = os.path.join(DATA_DIR, f"{day}_TrafficForML_CICFlowMeter.csv")
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        file_rows[day] = int(len(d))
        print(day, len(d), "cols:", len(d.columns), flush=True)
        if feature_cols is None:
            feature_cols = [c for c in d.columns
                            if c not in ("Timestamp", "Label")]
        ts_parts.append(pd.to_datetime(d["Timestamp"], format="mixed",
                                       errors="coerce").values)
        y_parts.append((d["Label"] != "Benign").astype(np.int8).values)
        label_parts.append(d["Label"].astype(str).values)
        fp_field_parts["proto"].append(
            pd.to_numeric(d["Protocol"], errors="coerce").fillna(-1).astype(int).values)
        fp_field_parts["dport"].append(
            pd.to_numeric(d["Dst Port"], errors="coerce").fillna(-1).astype(int).values)
        fp_field_parts["fplm"].append(
            pd.to_numeric(d["Fwd Pkt Len Mean"], errors="coerce").fillna(0).values)
        fp_field_parts["dur"].append(
            pd.to_numeric(d["Flow Duration"], errors="coerce").fillna(0).values)
        fp_field_parts["tfp"].append(
            pd.to_numeric(d["Tot Fwd Pkts"], errors="coerce").fillna(0).values)
        Xp = np.empty((len(d), len(feature_cols)), dtype=np.float32)
        for j, c in enumerate(feature_cols):
            Xp[:, j] = pd.to_numeric(d[c], errors="coerce").values.astype(np.float32)
        X_parts.append(Xp)
        del d
        gc.collect()
    ts = pd.Series(np.concatenate(ts_parts))
    y = np.concatenate(y_parts)
    labels = np.concatenate(label_parts)
    fp_fields = {k: np.concatenate(v) for k, v in fp_field_parts.items()}
    X = np.concatenate(X_parts)
    del X_parts
    gc.collect()
    return ts, y, labels, fp_fields, X, feature_cols, file_rows


def main():
    t_start = time.time()
    ts, y, labels, fpf, X, feature_cols, file_rows = load_arrays()
    print("total rows:", len(y), flush=True)
    print(pd.Series(labels).value_counts().to_string(), flush=True)

    ok = ts.notna().values
    print("unparseable timestamps:", int((~ok).sum()), flush=True)
    ts = ts[ok].reset_index(drop=True)
    y = y[ok]
    labels = labels[ok]
    fpf = {k: v[ok] for k, v in fpf.items()}
    X = X[ok]
    order = np.argsort(ts.values)
    ts = ts.iloc[order].reset_index(drop=True)
    y = y[order]
    labels = labels[order]
    fpf = {k: v[order] for k, v in fpf.items()}
    X = X[order]
    print("rows after ts sort:", len(y), "range:", ts.min(), "->", ts.max(),
          flush=True)

    fplm_b = np.digitize(fpf["fplm"], FPLM_EDGES)
    dur_b = np.digitize(fpf["dur"], DUR_EDGES)
    tfp_b = np.digitize(fpf["tfp"], TFP_EDGES)
    fps = [sha256_fp((int(p), int(dp), int(a), int(b), int(c)))
           for p, dp, a, b, c in zip(fpf["proto"], fpf["dport"],
                                     fplm_b, dur_b, tfp_b)]
    fp_series = pd.Series(fps)
    n_unique_fp = int(fp_series.nunique())
    print("unique fingerprints:", n_unique_fp, flush=True)
    del fpf
    gc.collect()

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
    print("train:", len(tr), "replay:", len(rp), flush=True)

    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr])
    rf_pred_replay = rf.predict(X[rp]).astype(np.int8)
    baseline_recall = float(((rf_pred_replay == 1) & (y[rp] == 1)).sum()
                            / max((y[rp] == 1).sum(), 1))
    baseline_acc = float((rf_pred_replay == y[rp]).mean())
    print(f"RF baseline on replay: acc={baseline_acc:.4f} "
          f"attack_recall={baseline_recall:.4f}", flush=True)

    rng = np.random.default_rng(42)
    sidx = rng.choice(len(rp), size=10000, replace=False)
    t0 = time.perf_counter()
    rf.predict(X[rp[sidx]])
    t_rf = time.perf_counter() - t0
    del rf
    gc.collect()

    fp_codes_all, uniques = pd.factorize(fp_series)
    fp_codes = fp_codes_all[rp].astype(np.int64)
    basis = ts.values.astype("datetime64[s]").astype(float)[rp]
    y_rp = y[rp]

    ttls = [300, 3600, 21600, 86400]
    ps = [0.0, 0.01, 0.02, 0.05, 0.10]
    seeds = [42, 3, 5, 10]
    cells = []
    class_hits_store = {}
    for ttl in ttls:
        for p in ps:
            run_seeds = [42] if p == 0 else seeds
            runs = []
            for s in run_seeds:
                r = replay(fp_codes, basis, float(ttl), rf_pred_replay,
                           y_rp, p, s)
                runs.append(r)
                if s == 42:
                    class_hits_store[f"ttl{ttl}_p{p}"] = {
                        "M_per_class": {str(k): v for k, v in
                                        r["class_attack_hits"].items()},
                        "caught_per_class": {str(k): v for k, v in
                                             r["class_attack_caught"].items()},
                    }
            def agg(key):
                vals = [r[key] for r in runs]
                return float(np.mean(vals)), float(np.std(vals))
            cell = {"ttl_seconds": ttl, "p": p, "n_seeds": len(runs)}
            for k in ["skip_rate", "inspected_fraction", "attack_recall",
                      "benign_skip_rate", "n_skip", "n_inspect", "n_sampled",
                      "attacks_detected", "attacks_missed_cache"]:
                m, sd = agg(k)
                cell[k] = m
                cell[k + "_std"] = sd
            cell["attacks_total"] = runs[0]["attacks_total"]
            cell["recall_loss_vs_baseline"] = baseline_recall - cell["attack_recall"]
            cells.append(cell)
            print(f"TTL={ttl} p={p}: skip={cell['skip_rate']:.4f} "
                  f"recall={cell['attack_recall']:.4f} "
                  f"benign_skip={cell['benign_skip_rate']:.4f}", flush=True)

    fp_strings_rp = [fps[i] for i in rp]
    t_fp = time_fingerprint_lookup(fp_strings_rp)
    print(f"CPU per 10k flows: fingerprint+lookup={t_fp:.4f}s RF={t_rf:.4f}s",
          flush=True)

    det_check = {}
    for key, d in class_hits_store.items():
        p = float(key.split("_p")[1])
        Ms = np.array(list(d["M_per_class"].values()), dtype=float)
        caught_classes = len([k for k in d["caught_per_class"]
                              if d["caught_per_class"][k] > 0])
        theory = float(np.mean(1 - (1 - p) ** Ms)) if len(Ms) else None
        det_check[key] = {
            "p": p,
            "n_classes_with_attack_hits": int(len(Ms)),
            "M_mean": float(Ms.mean()) if len(Ms) else None,
            "M_median": float(np.median(Ms)) if len(Ms) else None,
            "M_max": int(Ms.max()) if len(Ms) else None,
            "empirical_class_catch_rate": (caught_classes / len(Ms)
                                           if len(Ms) else None),
            "theoretical_mean_1_minus_1mp_M": theory,
        }

    def skip_mask(ttl):
        cache = {}
        mask = np.zeros(len(rp), dtype=bool)
        for i in range(len(rp)):
            fp = int(fp_codes[i])
            exp = cache.get(fp)
            if exp is not None and exp > basis[i]:
                mask[i] = True
            elif rf_pred_replay[i] == 0:
                cache[fp] = basis[i] + ttl
        return mask

    mask = skip_mask(3600.0)
    labels_rp = labels[rp]
    by_label = {str(k): {"n": int((labels_rp == k).sum()),
                         "hit_rate": float(mask[labels_rp == k].mean())}
                for k in pd.unique(labels_rp)}

    out = {
        "dataset": "CSE-CIC-IDS2018 processed day CSVs (mirror HF pcy12345BSU/CSE-CIC-IDS-2018; original UNB CIC)",
        "day_files": file_rows,
        "rows_total": int(len(y)),
        "ts_range": [str(ts.min()), str(ts.max())],
        "fingerprint": {
            "fields": ["Protocol", "Dst Port", "Fwd Pkt Len Mean bucket",
                       "Flow Duration bucket", "Tot Fwd Pkts bucket"],
            "fplm_edges": FPLM_EDGES, "duration_edges_us": DUR_EDGES,
            "tfp_edges": TFP_EDGES, "hash": "SHA-256[:16] of tuple",
            "unique_fingerprints_total": n_unique_fp,
        },
        "rf_baseline_replay": {"accuracy": baseline_acc,
                               "attack_recall": baseline_recall,
                               "n_train": int(len(tr)), "n_replay": int(len(rp))},
        "cpu_seconds_per_10k_flows": {"fingerprint_lookup": t_fp, "rf_inference": t_rf},
        "sweep": cells,
        "detection_probability_check": det_check,
        "hit_rate_by_label_TTL3600_p0": by_label,
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(OUT, "cse_cic_ids2018_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote cse_cic_ids2018_sweep.json", flush=True)


if __name__ == "__main__":
    main()
