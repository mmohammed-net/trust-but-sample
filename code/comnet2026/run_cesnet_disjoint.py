import os, json, time, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/workspace/goals/trust-but-sample-paper/hidden_files/data")

def main():
    t0 = time.time()
    frames = []
    for i in range(4):
        frames.append(pd.read_parquet(f"{DATA}/cesnet_shard{i}.parquet",
                      columns=["ts_start", "tls_sni", "tls_ja3", "dst_port", "label_service", "tls_present"]))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["tls_present"] & df["tls_ja3"].notna()].copy()
    df = df.sort_values("ts_start", kind="stable").reset_index(drop=True)
    ts = df["ts_start"].values.astype(float)
    # exact tuple codes (partition identical to SHA-256[:16] barring 64-bit collisions)
    codes_main, _ = pd.factorize(pd.MultiIndex.from_frame(
        pd.DataFrame({"j": df["tls_ja3"].values, "s": df["tls_sni"].fillna("").values,
                      "p": df["dst_port"].values})))
    codes_ja3, _ = pd.factorize(df["tls_ja3"])
    pred0 = np.zeros(len(df), dtype=np.int8)  # benign-only: every miss inserts
    out = {"dataset": "CESNET-TLS-Year22 sample shards0-3, benign-only",
           "n": int(len(df)), "distinct_ts_buckets": int(len(np.unique(ts))),
           "ts_min_utc": str(pd.to_datetime(ts.min(), unit="s", utc=True)),
           "ts_max_utc": str(pd.to_datetime(ts.max(), unit="s", utc=True)),
           "unique_fp_ja3_sni_port": int(len(np.unique(codes_main))),
           "unique_fp_ja3_only": int(len(np.unique(codes_ja3))),
           "validation_full_period_cold": {}, "disjoint": {}}
    # validation vs manuscript/prior JSON
    for name, codes in [("ja3_sni_port", codes_main), ("ja3_only", codes_ja3)]:
        for ttl in (3600, 86400):
            hit, _ = hit_mask(codes, ts, float(ttl), pred0)
            out["validation_full_period_cold"][f"{name}_ttl{ttl}"] = {
                "skip_rate": float(hit.mean()), "n_skip": int(hit.sum())}
            print(name, ttl, float(hit.mean()), flush=True)
    # disjoint: warmup first 48h, eval remainder; also last-24h eval sensitivity
    start = ts.min()
    for split_name, split_ts in [("warmup48h_eval_rest", start + 48 * 3600),
                                 ("warmup_until_last24h_eval_last24h", ts.max() - 23 * 3600)]:
        warm = ts < split_ts; ev = ~warm
        entry = {"split_ts_utc": str(pd.to_datetime(split_ts, unit="s", utc=True)),
                 "n_warmup": int(warm.sum()), "n_eval": int(ev.sum()),
                 "eval_buckets": int(len(np.unique(ts[ev]))),
                 "warmup_buckets": int(len(np.unique(ts[warm]))), "cells": {}}
        for name, codes in [("ja3_sni_port", codes_main), ("ja3_only", codes_ja3)]:
            for ttl in (3600, 86400):
                # warm cache on warmup window (misses insert, benign-only)
                _, cache = hit_mask(codes[warm], ts[warm], float(ttl), pred0[warm])
                hit_warm, _ = hit_mask(codes[ev], ts[ev], float(ttl), pred0[ev], cache_init=cache)
                hit_cold, _ = hit_mask(codes[ev], ts[ev], float(ttl), pred0[ev])
                entry["cells"][f"{name}_ttl{ttl}_p0"] = {
                    "skip_rate_warmed": float(hit_warm.mean()),
                    "skip_rate_cold_same_eval_window": float(hit_cold.mean()),
                    "n_skip_warmed": int(hit_warm.sum()),
                    "cache_entries_after_warmup": int(len(cache)),
                    "cache_entries_unexpired_at_eval_start": int(sum(1 for e in cache.values() if e > ts[ev][0])),
                }
                print(split_name, name, ttl, entry["cells"][f"{name}_ttl{ttl}_p0"], flush=True)
        out["disjoint"][split_name] = entry
    # per-service skip, primary split, ja3_sni_port, warmed
    split_ts = start + 48 * 3600; warm = ts < split_ts; ev = ~warm
    svc = df["label_service"].values
    per_svc = {}
    for ttl in (3600, 86400):
        _, cache = hit_mask(codes_main[warm], ts[warm], float(ttl), pred0[warm])
        hit_warm, _ = hit_mask(codes_main[ev], ts[ev], float(ttl), pred0[ev], cache_init=cache)
        d = {}
        for s in sorted(set(svc[ev].tolist())):
            m = svc[ev] == s
            if m.sum() >= 1000:
                d[str(s)] = {"n_eval": int(m.sum()), "skip_rate_warmed": float(hit_warm[m].mean())}
        per_svc[f"ttl{ttl}"] = dict(sorted(d.items(), key=lambda kv: -kv[1]["n_eval"]))
    out["per_service_eval_warmup48h_ja3_sni_port_n>=1000"] = per_svc
    out["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "cesnet_disjoint.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote cesnet_disjoint.json", out["runtime_seconds"])

if __name__ == "__main__":
    main()
