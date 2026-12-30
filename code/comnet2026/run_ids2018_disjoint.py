import os, json, time, sys, gc
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask, metrics_for_hit, per_family, train_rf_predict, label_counts, cap_stratified
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/workspace/goals/trust-but-sample-paper/hidden_files/data")
DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018", "Wednesday-28-02-2018"]
FPLM_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES = [1000, 10000, 100000, 1000000, 10000000, 100000000]
TFP_EDGES = [1, 2, 5, 10, 50, 100, 1000]
TTLS = [300, 3600]

def load():
    ts_parts, y_parts, lab_parts, day_parts, X_parts = [], [], [], [], []
    fp_parts = {k: [] for k in ("proto", "dport", "fplm", "dur", "tfp")}
    feature_cols = None; file_rows = {}
    for di, day in enumerate(DAYS):
        d = pd.read_csv(os.path.join(DATA, f"{day}_TrafficForML_CICFlowMeter.csv"), low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        file_rows[day] = int(len(d))
        if feature_cols is None:
            feature_cols = [c for c in d.columns if c not in ("Timestamp", "Label")]
        ts_parts.append(pd.to_datetime(d["Timestamp"], format="mixed", errors="coerce").values)
        y_parts.append((d["Label"] != "Benign").astype(np.int8).values)
        lab_parts.append(d["Label"].astype(str).values)
        day_parts.append(np.full(len(d), di, dtype=np.int8))
        fp_parts["proto"].append(pd.to_numeric(d["Protocol"], errors="coerce").fillna(-1).astype(int).values)
        fp_parts["dport"].append(pd.to_numeric(d["Dst Port"], errors="coerce").fillna(-1).astype(int).values)
        fp_parts["fplm"].append(pd.to_numeric(d["Fwd Pkt Len Mean"], errors="coerce").fillna(0).values)
        fp_parts["dur"].append(pd.to_numeric(d["Flow Duration"], errors="coerce").fillna(0).values)
        fp_parts["tfp"].append(pd.to_numeric(d["Tot Fwd Pkts"], errors="coerce").fillna(0).values)
        Xp = np.empty((len(d), len(feature_cols)), dtype=np.float32)
        for j, c in enumerate(feature_cols):
            Xp[:, j] = pd.to_numeric(d[c], errors="coerce").values.astype(np.float32)
        X_parts.append(Xp); del d; gc.collect()
        print(day, file_rows[day], flush=True)
    ts = pd.Series(np.concatenate(ts_parts)); y = np.concatenate(y_parts)
    labels = np.concatenate(lab_parts); day = np.concatenate(day_parts)
    fpf = {k: np.concatenate(v) for k, v in fp_parts.items()}
    X = np.concatenate(X_parts); del X_parts; gc.collect()
    ok = ts.notna().values
    print("dropped unparseable ts:", int((~ok).sum()), flush=True)
    ts = ts[ok].reset_index(drop=True); y = y[ok]; labels = labels[ok]; day = day[ok]
    fpf = {k: v[ok] for k, v in fpf.items()}; X = X[ok]
    fp_df = pd.DataFrame({"proto": fpf["proto"], "dport": fpf["dport"],
                          "a": np.digitize(fpf["fplm"], FPLM_EDGES),
                          "b": np.digitize(fpf["dur"], DUR_EDGES),
                          "c": np.digitize(fpf["tfp"], TFP_EDGES)})
    fp_codes, _ = pd.factorize(pd.MultiIndex.from_frame(fp_df))
    return ts, y, labels, day, X, feature_cols, fp_codes.astype(np.int64), file_rows

def main():
    t0 = time.time()
    ts, y, labels, day, X, feature_cols, fp_codes, file_rows = load()
    ts_sec = ts.values.astype("datetime64[s]").astype(float)
    print("rows", len(y), "unique fp", len(np.unique(fp_codes)), "features", len(feature_cols), flush=True)
    out = {"dataset": "CSE-CIC-IDS2018 4 day-files", "n_after_ts_drop": int(len(y)),
           "day_files": file_rows, "unique_fingerprints": int(len(np.unique(fp_codes))),
           "label_counts_by_day": {DAYS[d]: label_counts(labels[day == d]) for d in range(4)},
           "folds": {}}

    def run_fold(name, tr_pool, te_idx, median_scope, description, cap=True):
        if cap:
            tr_idx, capped = cap_stratified(tr_pool, y, 500000, 42)
        else:
            tr_idx, capped = np.sort(tr_pool), False
        # test replay in timestamp order (stable)
        te_idx = te_idx[np.argsort(ts_sec[te_idx], kind="stable")]
        pred, info = train_rf_predict(X, y, tr_idx, te_idx, median_scope=median_scope)
        info["train_pool_n"] = int(len(tr_pool)); info["capped_at_500k"] = bool(capped)
        fold = {"description": description, "n_train_pool": int(len(tr_pool)),
                "n_train_used": int(len(tr_idx)), "n_test": int(len(te_idx)),
                "train_label_counts_pool": label_counts(labels[tr_pool]),
                "test_label_counts": label_counts(labels[te_idx]),
                "rf": info, "cells": {}}
        for ttl in TTLS:
            hit, _ = hit_mask(fp_codes[te_idx], ts_sec[te_idx], float(ttl), pred)
            cell = metrics_for_hit(hit, y[te_idx], pred, 0.02)
            cell["per_family"] = per_family(hit, y[te_idx], pred, labels[te_idx], 0.02)
            fold["cells"][f"ttl{ttl}_p0.02"] = cell
            print(name, ttl, "skip", round(cell["mean"]["skip_rate"], 4),
                  "bskip", round(cell["mean"]["benign_skip_rate"], 4),
                  "recall", round(cell["mean"]["attack_recall"], 4),
                  "base", round(cell["baseline_attack_recall"], 4),
                  "loss", round(cell["mean"]["recall_loss_vs_baseline"], 4), flush=True)
        out["folds"][name] = fold
        with open(os.path.join(HERE, "ids2018_disjoint.json"), "w") as f:
            json.dump(out, f, indent=2)
        gc.collect()

    idx = np.arange(len(y))
    # Forward-chaining day-disjoint folds (primary first; checkpoint after each)
    run_fold("train_feb14_15_test_feb16_28", idx[day <= 1], idx[day >= 2], "train",
             "PRIMARY: train Feb14+15, test Feb16+28 (Hulk/SlowHTTPTest/Infilteration unseen). Cap 500k stratified.")
    run_fold("train_feb14_test_feb15", idx[day == 0], idx[day == 1], "train",
             "Train Feb14 (FTP/SSH brute force), test Feb15 (DoS GoldenEye/Slowloris unseen). Cap 500k stratified.")
    run_fold("train_feb14_15_16_test_feb28", idx[day <= 2], idx[day == 3], "train",
             "Train Feb14+15+16, test Feb28 (Infilteration unseen). Cap 500k stratified.")
    if os.environ.get("RUN_REFERENCE") == "1":
        tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
        tr_cap, _ = cap_stratified(tr, y, 500000, 42)
        run_fold("original_stratified30_70_reference", tr_cap, rp, "all",
                 "Replication of manuscript protocol: stratified 30% train seed42 capped 500k, 70% replay ts order, median over all rows.",
                 cap=False)
    out["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "ids2018_disjoint.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote ids2018_disjoint.json", out["runtime_seconds"])

if __name__ == "__main__":
    main()
