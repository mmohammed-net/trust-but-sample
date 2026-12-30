"""Sensitivity + original-reference folds, merged into existing JSONs.
IDS: (a) within-day time split (first half of each day-file by timestamp
train, second half test; families seen, time-disjoint per day),
(b) original stratified reference.
IoT: (a) within-capture time split, (b) original stratified reference.
"""
import os, json, time, sys, gc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask, metrics_for_hit, per_family, train_rf_predict, label_counts, cap_stratified
from sklearn.model_selection import train_test_split
import run_ids2018_disjoint as ids_mod
import run_iot23_disjoint as iot_mod

HERE = os.path.dirname(os.path.abspath(__file__))

def merge(fname, fold_name, fold):
    path = os.path.join(HERE, fname)
    d = json.load(open(path)) if os.path.exists(path) else {"folds": {}}
    d.setdefault("folds", {})[fold_name] = fold
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    print("merged", fname, fold_name, flush=True)

def generic_fold(name, X, y, labels, fp, basis_all, tr_pool, te_idx, ttls, median_scope, description, cap_train=True, extra=None):
    if cap_train:
        tr_idx, capped = cap_stratified(tr_pool, y, 500000, 42)
    else:
        tr_idx, capped = np.sort(tr_pool), False
    te_idx = te_idx[np.argsort(basis_all[te_idx], kind="stable")]
    pred, info = train_rf_predict(X, y, tr_idx, te_idx, median_scope=median_scope)
    info["train_pool_n"] = int(len(tr_pool)); info["capped_at_500k"] = bool(capped)
    fold = {"description": description, "n_train_pool": int(len(tr_pool)),
            "n_train_used": int(len(tr_idx)), "n_test": int(len(te_idx)),
            "train_label_counts_pool": label_counts(labels[tr_pool]),
            "test_label_counts": label_counts(labels[te_idx]),
            "rf": info, "cells": {}}
    if extra:
        fold.update(extra(te_idx, pred))
    for ttl in ttls:
        hit, _ = hit_mask(fp[te_idx], basis_all[te_idx], float(ttl), pred)
        cell = metrics_for_hit(hit, y[te_idx], pred, 0.02)
        cell["per_family"] = per_family(hit, y[te_idx], pred, labels[te_idx], 0.02)
        fold["cells"][f"ttl{ttl}_p0.02"] = cell
        print(name, ttl, "skip", round(cell["mean"]["skip_rate"], 4),
              "bskip", round(cell["mean"]["benign_skip_rate"], 4),
              "recall", round(cell["mean"]["attack_recall"], 4),
              "base", round(cell["baseline_attack_recall"], 4),
              "loss", round(cell["mean"]["recall_loss_vs_baseline"], 6), flush=True)
    gc.collect()
    return fold

def ids_part():
    ts, y, labels, day, X, feature_cols, fp_codes, file_rows = ids_mod.load()
    ts_sec = ts.values.astype("datetime64[s]").astype(float)
    idx = np.arange(len(y))
    # within-day first/second half by timestamp
    tr_parts, te_parts = [], []
    for d in range(4):
        di = idx[day == d]
        di = di[np.argsort(ts_sec[di], kind="stable")]
        tr_parts.append(di[:len(di)//2]); te_parts.append(di[len(di)//2:])
    tr_pool = np.concatenate(tr_parts); te = np.concatenate(te_parts)
    fold = generic_fold("within_day_first_half_train_second_half_test", X, y, labels, fp_codes, ts_sec,
                        tr_pool, te, [300, 3600], "train",
                        "Sensitivity: time-disjoint within each day-file (first half by timestamp train, "
                        "second half test; attack families seen in train). Cap 500k stratified. "
                        "Test replay timestamp order across days.")
    merge("ids2018_disjoint.json", "within_day_first_half_train_second_half_test", fold)
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    tr_cap, _ = cap_stratified(tr, y, 500000, 42)
    fold = generic_fold("original_stratified30_70_reference", X, y, labels, fp_codes, ts_sec,
                        tr_cap, rp, [300, 3600], "all",
                        "Replication of manuscript protocol: stratified 30% train seed42 capped 500k, "
                        "70% replay ts order, median over all rows. Per-family reference.",
                        cap_train=False)
    merge("ids2018_disjoint.json", "original_stratified30_70_reference", fold)
    del X; gc.collect()

def iot_part():
    arr, num, cat, stats = iot_mod.parse()
    y = arr["y"].astype(np.int8); ts = arr["ts"]; cap = arr["cap"]
    det_names = {v: k for k, v in cat["det"].items()}
    labels = np.array([det_names[int(c)] for c in arr["det"]])
    n = len(y)
    blocks = [np.column_stack([num[nm] for nm in iot_mod.NUM_NAMES] + [arr["lo"], arr["lr"]]).astype(np.float32)]
    for kind in ("proto", "svc", "state"):
        codes = arr[kind]; k = int(codes.max()) + 1
        oh = np.zeros((n, k), dtype=np.float32); oh[np.arange(n), codes] = 1.0
        blocks.append(oh)
    X = np.concatenate(blocks, axis=1); del blocks; gc.collect()
    idx = np.arange(n)
    tr_parts, te_parts = [], []
    for c in range(4):
        ci = idx[cap == c]
        ci = ci[np.argsort(ts[ci], kind="stable")]
        tr_parts.append(ci[:len(ci)//2]); te_parts.append(ci[len(ci)//2:])
    tr_pool = np.concatenate(tr_parts); te = np.concatenate(te_parts)
    fold = generic_fold("within_capture_first_half_train_second_half_test", X, y, labels, arr["fp"], ts,
                        tr_pool, te, [3600, 86400], "train",
                        "Sensitivity: time-disjoint within each capture (first half by timestamp train, "
                        "second half test; families/captures seen). Cap 500k stratified.")
    merge("iot23_disjoint.json", "within_capture_first_half_train_second_half_test", fold)
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    tr_cap, _ = cap_stratified(tr, y, 500000, 42)
    fold = generic_fold("original_stratified30_70_reference", X, y, labels, arr["fp"], ts,
                        tr_cap, rp, [3600, 86400], "all",
                        "Replication of manuscript protocol: stratified 30% train capped 500k, "
                        "70% replay ts order, median all rows. Per-family reference.",
                        cap_train=False)
    merge("iot23_disjoint.json", "original_stratified30_70_reference", fold)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    t0 = time.time()
    if which in ("ids", "both"):
        ids_part()
    if which in ("iot", "both"):
        iot_part()
    print("sensitivity done", time.time() - t0)
