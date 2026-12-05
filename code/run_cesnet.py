"""CESNET-TLS-Year22 trust-cache behavior experiments (benign-only dataset).

Source: Hugging Face parquet mirror Lystea/CESNET-TLS-YEAR22-PARQUET,
shards 0-3 of the auto-converted parquet (original: Zenodo 10608607).
Fingerprint variants: JA3+SNI+dst_port, JA3+SNI, JA3-only (SHA-256 of tuple).
Replay in ts_start order; TTL in seconds {300, 3600, 21600, 86400}.
All flows benign -> cache miss inserts immediately (first-seen inspection
cost), hit skips. No RF/DPI proxy (no attack labels in CESNET).
RQ4: per-service fingerprint stability + weekly fingerprint-set overlap.
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TBS_DATA_DIR", os.path.join(HERE, "..", "data"))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

COLS = ["ts_start", "tls_sni", "tls_ja3", "tls_ja4", "dst_port",
        "label_service", "tls_present", "bytes", "packets"]


def sha(vals):
    return hashlib.sha256("|".join(str(v) for v in vals).encode()).hexdigest()[:16]


def replay_benign(fp_codes, ts, ttl):
    cache = {}
    n_skip = 0
    for i in range(len(fp_codes)):
        fp = int(fp_codes[i])
        exp = cache.get(fp)
        if exp is not None and exp > ts[i]:
            n_skip += 1
        else:
            cache[fp] = ts[i] + ttl
    return n_skip / len(fp_codes), n_skip


def main():
    t_start = time.time()
    frames = []
    for i in range(4):
        p = os.path.join(DATA_DIR, f"cesnet_shard{i}.parquet")
        d = pd.read_parquet(p, columns=COLS)
        print(f"shard{i}: {len(d)} rows")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    print("total rows:", len(df))
    ts_min = pd.to_datetime(df["ts_start"].min(), unit="s", utc=True)
    ts_max = pd.to_datetime(df["ts_start"].max(), unit="s", utc=True)
    print("ts range:", ts_min, "->", ts_max)
    print("tls_present frac:", float(df["tls_present"].mean()))
    print("ja3 non-null frac:", float(df["tls_ja3"].notna().mean()))
    print("services:", df["label_service"].nunique())

    tls = df[df["tls_present"] & df["tls_ja3"].notna()].copy()
    tls = tls.sort_values("ts_start").reset_index(drop=True)
    print("TLS+JA3 flows used:", len(tls))
    ts = tls["ts_start"].values.astype(float)

    variants = {
        "ja3_sni_port": [sha((j, s, int(p))) for j, s, p in
                         zip(tls["tls_ja3"], tls["tls_sni"].fillna(""),
                             tls["dst_port"])],
        "ja3_sni": [sha((j, s)) for j, s in
                    zip(tls["tls_ja3"], tls["tls_sni"].fillna(""))],
        "ja3_only": [sha((j,)) for j in tls["tls_ja3"]],
    }

    ttls = [300, 3600, 21600, 86400]
    sweep = {}
    for name, fps in variants.items():
        codes, uniques = pd.factorize(pd.Series(fps))
        sweep[name] = {"unique_fingerprints": int(len(uniques)), "cells": []}
        for ttl in ttls:
            sr, ns = replay_benign(codes, ts, float(ttl))
            sweep[name]["cells"].append(
                {"ttl_seconds": ttl, "skip_rate": sr, "n_skip": int(ns)})
            print(f"{name} TTL={ttl}: skip={sr:.4f} (unique={len(uniques)})")

    # CPU timing: fingerprint+lookup per 10k flows (JA3+SNI+port strings)
    raw_strings = [f"{j}|{s}|{p}" for j, s, p in
                   zip(tls["tls_ja3"].head(200000),
                       tls["tls_sni"].fillna("").head(200000),
                       tls["dst_port"].head(200000))]
    rng = np.random.default_rng(42)
    sample = [raw_strings[i] for i in rng.choice(len(raw_strings), 10000,
                                                 replace=False)]
    cache = {}
    t0 = time.perf_counter()
    for s in sample:
        h = hashlib.sha256(s.encode()).hexdigest()[:16]
        _ = cache.get(h)
        cache[h] = 1
    t_fp = time.perf_counter() - t0
    print(f"CPU fingerprint+lookup per 10k flows: {t_fp:.4f}s")

    # RQ4: per-service stability (JA3+SNI+port). Hit rate at infinite TTL =
    # fraction of a service's flows whose fingerprint appeared earlier.
    fps_main = variants["ja3_sni_port"]
    codes_main, _ = pd.factorize(pd.Series(fps_main))
    seen = set()
    hit = np.zeros(len(tls), dtype=bool)
    for i, c in enumerate(codes_main):
        if c in seen:
            hit[i] = True
        else:
            seen.add(c)
    tls["hit_inf"] = hit
    tls["fp"] = fps_main
    per_service = {}
    for svc, g in tls.groupby("label_service"):
        if len(g) < 100:
            continue
        per_service[str(svc)] = {
            "n_flows": int(len(g)),
            "unique_fingerprints": int(g["fp"].nunique()),
            "hit_rate_infinite_ttl": float(g["hit_inf"].mean()),
            "top_fp_share": float(g["fp"].value_counts(normalize=True).iloc[0]),
        }
    per_service = dict(sorted(per_service.items(),
                              key=lambda kv: -kv[1]["n_flows"]))

    # Weekly fingerprint-set overlap (Jaccard) for top-10 services by volume
    tls["week"] = pd.to_datetime(tls["ts_start"], unit="s", utc=True).dt.strftime("%Y-%W")
    weeks = sorted(tls["week"].unique())
    weekly = {}
    top10 = list(per_service.keys())[:10]
    for svc in top10:
        g = tls[tls["label_service"] == svc]
        sets = {w: set(g[g["week"] == w]["fp"]) for w in weeks
                if (g["week"] == w).any()}
        jac = []
        ws = sorted(sets)
        for a, b in zip(ws[:-1], ws[1:]):
            u = len(sets[a] | sets[b])
            jac.append(float(len(sets[a] & sets[b]) / u) if u else None)
        weekly[svc] = {"weeks": ws,
                       "fp_counts": [len(sets[w]) for w in ws],
                       "consecutive_jaccard": jac}

    out = {
        "dataset": "CESNET-TLS-Year22 (HF mirror Lystea/CESNET-TLS-YEAR22-PARQUET shards 0-3; original Zenodo 10608607)",
        "rows_total": int(len(df)),
        "ts_range_utc": [str(ts_min), str(ts_max)],
        "tls_ja3_flows_used": int(len(tls)),
        "n_services": int(df["label_service"].nunique()),
        "fingerprint_variants": sweep,
        "cpu_seconds_per_10k_flows_fingerprint_lookup": t_fp,
        "per_service_stability_ja3_sni_port": per_service,
        "weekly_fp_overlap_top10_services": weekly,
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(OUT, "cesnet_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote cesnet_sweep.json")


if __name__ == "__main__":
    main()
