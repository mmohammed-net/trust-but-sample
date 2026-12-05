"""CICIDS2017 trust-cache experiments (GeneratedLabelledFlows via HF mirror
veera33/CIC-IDS2017, Network-Flows/CICIDS_Flow.parquet, 2,827,677 rows).

Replay sorted by Timestamp (d/m/yyyy, mixed padding); TTL seconds
{300, 3600, 21600, 86400}. Fingerprint: protocol, destination_port,
Fwd Packet Length Mean bucket, Flow Duration bucket, Total Fwd Packets
bucket. SHA-256 of tuple. DPI proxy: RandomForest (300 trees) on stratified
train split (seed 42, capped at 500k rows); predictions precomputed for the
70% replay stream. Memory-lean: float32 features, numpy indexing.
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
from common import replay, sha256_fp, time_fingerprint_lookup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TBS_CICIDS",
                      os.path.join(HERE, "..", "data", "CICIDS_Flow.parquet"))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

FPLM_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES = [1000, 10000, 100000, 1000000, 10000000, 100000000]  # microseconds
TFP_EDGES = [1, 2, 5, 10, 50, 100, 1000]
DROP_COLS = ["flow_id", "source_ip", "source_port", "destination_ip",
             "Timestamp", "attack_label"]


def load():
    import pyarrow.parquet as pq
    names = pq.ParquetFile(DATA).schema_arrow.names
    feat_cols = [c for c in names if c not in DROP_COLS]
    cols = feat_cols + ["Timestamp", "attack_label"]
    df = pd.read_parquet(DATA, columns=cols)
    return df, feat_cols


def main():
    t_start = time.time()
    df, feature_cols = load()
    print("rows:", len(df), flush=True)
    ts = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True,
                        errors="coerce")
    print("unparseable timestamps:", int(ts.isna().sum()), flush=True)
    ok = ts.notna().values
    df = df[ok].reset_index(drop=True)
    ts = ts[ok].reset_index(drop=True)
    order = np.argsort(ts.values)
    df = df.iloc[order].reset_index(drop=True)
    ts = ts.iloc[order].reset_index(drop=True)
    print("rows after ts sort:", len(df), "range:", ts.min(), "->", ts.max(),
          flush=True)

    y = (df["attack_label"] != "BENIGN").astype(np.int8).values
    labels = df["attack_label"].values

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
    fp_series = pd.Series(fps)
    n_unique_fp = int(fp_series.nunique())
    print("unique fingerprints:", n_unique_fp, flush=True)

    X = np.empty((len(df), len(feature_cols)), dtype=np.float32)
    for j, c in enumerate(feature_cols):
        X[:, j] = pd.to_numeric(df[c], errors="coerce").values.astype(np.float32)
    del df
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

    # CPU timing for RF inference (numpy path)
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
        "dataset": "CICIDS2017 GeneratedLabelledFlows (HF veera33/CIC-IDS2017 Network-Flows/CICIDS_Flow.parquet)",
        "rows_total": int(len(y)),
        "ts_range": [str(ts.min()), str(ts.max())],
        "fingerprint": {
            "fields": ["protocol", "destination_port",
                       "Fwd Packet Length Mean bucket",
                       "Flow Duration bucket", "Total Fwd Packets bucket"],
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
    with open(os.path.join(OUT, "cicids2017_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote cicids2017_sweep.json", flush=True)


if __name__ == "__main__":
    main()
