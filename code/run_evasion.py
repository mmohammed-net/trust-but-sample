"""Evasion tests for Trust-but-Sample (CICIoMT2024, CICIDS2017, CSE-CIC-IDS2018).

(a) Mimicry: every attack flow in the replay stream is assigned the modal
    benign fingerprint F*. Replay (TTL mid-range, p in {0, 0.02}) measures
    the attack cache-hit (skip) rate and resulting attack recall.
(b) Low-and-slow: M attack flows carrying fingerprint F* are injected into a
    warm-cache benign stream; per-flow catch requires sampling (prob. p)
    AND RF detection (actual RF predictions of drawn attack rows).
    P(>=1 caught) over 100 trials per (M, p) cell, seeds {42,3,5,10},
    vs theory 1-(1-p)^M (theory assumes perfect inspection of sampled flows;
    empirical RF recall < 1 lowers the empirical curve).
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
import run_ciciomt as ci
import run_cicids as cd
import run_ids2018 as i18

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)


def train_rf(X, y, tr, rp):
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr])
    pred = rf.predict(X[rp]).astype(np.int8)
    del rf
    gc.collect()
    return pred


def cap_train(tr, y, cap=500000):
    if len(tr) <= cap:
        return tr
    rng = np.random.default_rng(42)
    keep = []
    for cls in (0, 1):
        pool = tr[y[tr] == cls]
        frac = cap / len(tr)
        keep.append(rng.choice(pool, size=int(len(pool) * frac), replace=False))
    return np.sort(np.concatenate(keep))


def prepare_ciciomt():
    df = pd.read_csv(ci.DATA)
    y = (df["label"] != "Benign").astype(np.int8).values
    feature_cols = [c for c in df.columns if c not in ("label", "source_file")]
    Xdf = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = Xdf.fillna(Xdf.median(numeric_only=True)).values.astype(np.float32)
    fps, _, _ = ci.build_fingerprints(df)
    idx = np.arange(len(df))
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    rp = np.sort(rp)
    pred = train_rf(X, y, tr, rp)
    codes, _ = pd.factorize(pd.Series(fps))
    basis = np.arange(len(rp), dtype=float)
    return codes[rp].astype(np.int64), basis, pred, y[rp], 1000.0


def prepare_cicids():
    df, feature_cols = cd.load()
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
                         cd.FPLM_EDGES)
    dur_b = np.digitize(pd.to_numeric(df["Flow Duration"],
                                      errors="coerce").fillna(0).values,
                        cd.DUR_EDGES)
    tfp_b = np.digitize(pd.to_numeric(df["Total Fwd Packets"],
                                      errors="coerce").fillna(0).values,
                        cd.TFP_EDGES)
    proto = df["protocol"].astype(str).values
    dport = pd.to_numeric(df["destination_port"], errors="coerce").fillna(-1).astype(int).values
    fps = [sha256_fp((p, int(dp), int(a), int(b), int(c)))
           for p, dp, a, b, c in zip(proto, dport, fplm_b, dur_b, tfp_b)]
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
    tr = cap_train(tr, y)
    rp = np.sort(rp)
    pred = train_rf(X, y, tr, rp)
    codes, _ = pd.factorize(pd.Series(fps))
    basis = ts.values.astype("datetime64[s]").astype(float)[rp]
    return codes[rp].astype(np.int64), basis, pred, y[rp], 3600.0


def prepare_ids2018():
    ts, y, labels, fpf, X, feature_cols, file_rows = i18.load_arrays()
    ok = ts.notna().values
    ts = ts[ok].reset_index(drop=True)
    y = y[ok]
    fpf = {k: v[ok] for k, v in fpf.items()}
    X = X[ok]
    order = np.argsort(ts.values)
    ts = ts.iloc[order].reset_index(drop=True)
    y = y[order]
    fpf = {k: v[order] for k, v in fpf.items()}
    X = X[order]
    fplm_b = np.digitize(fpf["fplm"], i18.FPLM_EDGES)
    dur_b = np.digitize(fpf["dur"], i18.DUR_EDGES)
    tfp_b = np.digitize(fpf["tfp"], i18.TFP_EDGES)
    fps = [sha256_fp((int(p), int(dp), int(a), int(b), int(c)))
           for p, dp, a, b, c in zip(fpf["proto"], fpf["dport"],
                                     fplm_b, dur_b, tfp_b)]
    del fpf
    gc.collect()
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    idx = np.arange(len(y))
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    tr = cap_train(tr, y)
    rp = np.sort(rp)
    pred = train_rf(X, y, tr, rp)
    codes, _ = pd.factorize(pd.Series(fps))
    basis = ts.values.astype("datetime64[s]").astype(float)[rp]
    return codes[rp].astype(np.int64), basis, pred, y[rp], 3600.0


def evasion(fp_codes, basis, pred, y_rp, ttl, name):
    benign_codes = fp_codes[y_rp == 0]
    vals, counts = np.unique(benign_codes, return_counts=True)
    f_star = int(vals[counts.argmax()])
    f_star_share = float(counts.max() / len(benign_codes))
    print(f"{name}: modal benign fingerprint share={f_star_share:.4f}",
          flush=True)

    fp_mimic = fp_codes.copy()
    fp_mimic[y_rp == 1] = f_star
    mimicry = {}
    for p in (0.0, 0.02):
        r = replay(fp_mimic, basis, ttl, pred, y_rp, p, 42)
        hits = sum(r["class_attack_hits"].values())
        mimicry[f"p{p}"] = {
            "attack_cache_hit_rate": hits / r["attacks_total"],
            "attack_recall": r["attack_recall"],
            "skip_rate": r["skip_rate"],
        }
        print(f"  mimicry p={p}: hit={hits / r['attacks_total']:.4f} "
              f"recall={r['attack_recall']:.4f}", flush=True)

    attack_pred = pred[y_rp == 1]
    rf_recall_attacks = float(attack_pred.mean())
    low_slow = {}
    for p in (0.01, 0.02, 0.05, 0.10):
        low_slow[f"p{p}"] = {}
        for M in (5, 10, 25, 50, 100):
            caught = 0
            trials = 0
            for seed in (42, 3, 5, 10):
                rng = np.random.default_rng(seed)
                for _ in range(25):
                    drawn = rng.choice(attack_pred, size=M, replace=True)
                    sampled = rng.random(M) < p
                    if bool(((drawn == 1) & sampled).any()):
                        caught += 1
                    trials += 1
            low_slow[f"p{p}"][f"M{M}"] = {
                "empirical_P_caught": caught / trials,
                "theory_1_minus_1mp_M": float(1 - (1 - p) ** M),
                "trials": trials,
            }
            print(f"  low-slow p={p} M={M}: "
                  f"emp={caught / trials:.3f} theory={1 - (1 - p) ** M:.3f}",
                  flush=True)
    return {
        "modal_benign_fingerprint_share_of_benign": f_star_share,
        "ttl_used": ttl,
        "mimicry": mimicry,
        "low_and_slow": low_slow,
        "rf_recall_on_replay_attacks": rf_recall_attacks,
    }


def main():
    t0 = time.time()
    out = {}
    print("== CICIoMT2024 ==", flush=True)
    out["ciciomt2024"] = evasion(*prepare_ciciomt(), "CICIoMT2024")
    with open(os.path.join(OUT, "evasion.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("== CICIDS2017 ==", flush=True)
    out["cicids2017"] = evasion(*prepare_cicids(), "CICIDS2017")
    with open(os.path.join(OUT, "evasion.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("== CSE-CIC-IDS2018 ==", flush=True)
    out["cse_cic_ids2018"] = evasion(*prepare_ids2018(), "CSE-CIC-IDS2018")
    out["runtime_seconds"] = time.time() - t0
    with open(os.path.join(OUT, "evasion.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote evasion.json", flush=True)


if __name__ == "__main__":
    main()
