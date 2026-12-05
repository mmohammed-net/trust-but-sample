"""CICIoMT2024 trust-cache experiments (sampled v2, 282,913 rows).

No timestamp column in the sampled set -> replay in file order; TTL expressed
in flow-count windows {100, 1000, 10000, 50000}.
Fingerprint: dominant protocol (>=0.5 among TCP/UDP/ICMP/ARP/IGMP/LLC/IPv,
else "mixed"), dominant service (>=0.5 among HTTP/HTTPS/DNS/Telnet/SMTP/SSH/
IRC/DHCP, else "none"), Duration bucket, AVG packet-size bucket, Number
(packet-count) bucket. SHA-256 of the tuple. No label-derived features.
DPI proxy: RandomForest (300 trees) trained on stratified 30% split, seed 42;
predictions precomputed for the 70% replay stream.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import replay, sha256_fp, time_fingerprint_lookup, time_rf_inference

DATA = os.environ.get(
    "TBS_CICIOMT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "data", "ciciomt2024_sampled_v2.csv.gz"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

PROTOCOLS = ["TCP", "UDP", "ICMP", "ARP", "IGMP", "LLC", "IPv"]
SERVICES = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "DHCP"]
DUR_EDGES = [0.001, 0.01, 0.1, 1, 10, 100]
AVG_EDGES = [60, 100, 200, 500, 1000, 1400]
NUM_EDGES = [2, 5, 10, 50, 100, 1000]


def dominant(df, cols, thresh=0.5):
    sub = df[cols].fillna(0)
    idx = sub.values.argmax(axis=1)
    mx = sub.values.max(axis=1)
    names = np.array(cols)
    return np.where(mx >= thresh, names[idx], "mixed")


def build_fingerprints(df):
    proto = dominant(df, PROTOCOLS)
    svc = dominant(df, SERVICES)
    dur_b = np.digitize(df["Duration"].fillna(0).values, DUR_EDGES)
    avg_b = np.digitize(df["AVG"].fillna(0).values, AVG_EDGES)
    num_b = np.digitize(df["Number"].fillna(0).values, NUM_EDGES)
    fps = [sha256_fp((p, s, int(d), int(a), int(n)))
           for p, s, d, a, n in zip(proto, svc, dur_b, avg_b, num_b)]
    return fps, proto, svc


def main():
    t_start = time.time()
    df = pd.read_csv(DATA)
    print("rows:", len(df), "cols:", len(df.columns))
    print("label counts:\n", df["label"].value_counts().to_string())
    y = (df["label"] != "Benign").astype(int).values
    feature_cols = [c for c in df.columns if c not in ("label", "source_file")]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    fps, proto, svc = build_fingerprints(df)
    fp_series = pd.Series(fps)
    print("unique fingerprints:", fp_series.nunique())

    idx = np.arange(len(df))
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    rp = np.sort(rp)  # file order preserved in replay stream
    print("train:", len(tr), "replay:", len(rp))

    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X.iloc[tr], y[tr])
    rf_pred_replay = rf.predict(X.iloc[rp])
    baseline_recall = float(((rf_pred_replay == 1) & (y[rp] == 1)).sum()
                            / max((y[rp] == 1).sum(), 1))
    baseline_acc = float((rf_pred_replay == y[rp]).mean())
    print(f"RF baseline on replay: acc={baseline_acc:.4f} "
          f"attack_recall={baseline_recall:.4f}")

    fp_codes_all, uniques = pd.factorize(fp_series)
    fp_codes = fp_codes_all[rp]
    basis = np.arange(len(rp), dtype=float)  # flow-count windows
    y_rp = y[rp]

    ttls = [100, 1000, 10000, 50000]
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
            cell = {"ttl_flows": ttl, "p": p, "n_seeds": len(runs)}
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
                  f"benign_skip={cell['benign_skip_rate']:.4f}")

    # CPU timing
    fp_strings_rp = [fps[i] for i in rp]
    t_fp = time_fingerprint_lookup(fp_strings_rp)
    t_rf = time_rf_inference(rf, X.iloc[rp])
    print(f"CPU per 10k flows: fingerprint+lookup={t_fp:.4f}s RF={t_rf:.4f}s")

    # Detection-probability check (exp 4): class-level empirical vs theory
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

    # Exp 6: hit rate by label class and by dominant protocol/service.
    # Use p=0, TTL=10000 run bookkeeping: recompute skip mask via replay trace
    # (lightweight: rerun replay capturing per-flow skip via n_skip accounting
    # is not per-flow; do a dedicated pass here).
    def skip_mask(ttl):
        cache = {}
        mask = np.zeros(len(rp), dtype=bool)
        for i in range(len(rp)):
            fp = int(fp_codes[i])
            exp = cache.get(fp)
            if exp is not None and exp > i:
                mask[i] = True
            elif rf_pred_replay[i] == 0:
                cache[fp] = i + ttl
        return mask

    mask = skip_mask(10000)
    labels_rp = df["label"].values[rp]
    proto_rp = proto[rp]
    svc_rp = svc[rp]
    by_label = {str(k): {"n": int((labels_rp == k).sum()),
                         "hit_rate": float(mask[labels_rp == k].mean())}
                for k in pd.unique(labels_rp)}
    by_proto = {str(k): {"n": int((proto_rp == k).sum()),
                         "hit_rate": float(mask[proto_rp == k].mean())}
                for k in pd.unique(proto_rp)}
    by_svc = {str(k): {"n": int((svc_rp == k).sum()),
                       "hit_rate": float(mask[svc_rp == k].mean())}
              for k in pd.unique(svc_rp)}

    out = {
        "dataset": "CICIoMT2024 sampled v2 (282,913 rows, file order; no timestamps)",
        "fingerprint": {
            "dominant_protocol_cols": PROTOCOLS,
            "dominant_service_cols": SERVICES,
            "dominance_threshold": 0.5,
            "duration_edges": DUR_EDGES,
            "avg_packet_size_edges": AVG_EDGES,
            "packet_count_edges": NUM_EDGES,
            "hash": "SHA-256[:16] of tuple",
            "unique_fingerprints_total": int(fp_series.nunique()),
        },
        "rf_baseline_replay": {"accuracy": baseline_acc,
                               "attack_recall": baseline_recall,
                               "n_train": int(len(tr)), "n_replay": int(len(rp))},
        "cpu_seconds_per_10k_flows": {"fingerprint_lookup": t_fp, "rf_inference": t_rf},
        "sweep": cells,
        "detection_probability_check": det_check,
        "hit_rate_by_label_TTL10000_p0": by_label,
        "hit_rate_by_dominant_protocol_TTL10000_p0": by_proto,
        "hit_rate_by_dominant_service_TTL10000_p0": by_svc,
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(OUT, "ciciomt2024_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", os.path.join(OUT, "ciciomt2024_sweep.json"))


if __name__ == "__main__":
    main()
