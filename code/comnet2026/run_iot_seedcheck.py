"""IoT-23 original-split RF-seed sensitivity (loss fragility check)."""
import os, json, sys, gc, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask, metrics_for_hit, cap_stratified, label_counts, per_family
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import run_iot23_disjoint as iot_mod

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    arr, num, cat, stats = iot_mod.parse()
    y = arr["y"].astype(np.int8); ts = arr["ts"]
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
    tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    tr_cap, _ = cap_stratified(tr, y, 500000, 42)
    # original protocol sorted all rows by timestamp before split: replicate
    # row order for both train (RF bootstrap order) and replay (tie order)
    tr_cap = tr_cap[np.lexsort((tr_cap, ts[tr_cap]))]
    rp = rp[np.lexsort((rp, ts[rp]))]
    med = np.nanmedian(X, axis=0); med = np.where(np.isfinite(med), med, 0).astype(np.float32)
    def prep(ii):
        A = X[ii].copy(); bad = ~np.isfinite(A); r, c = np.where(bad); A[r, c] = med[c]; return A
    Xtr, Xte = prep(tr_cap), prep(rp)
    out = {"note": "Original stratified split seed42; RF seed varied; median all rows",
           "sklearn_version": __import__("sklearn").__version__, "by_rf_seed": {}}
    for seed in (42, 43, 7):
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        rf.fit(Xtr, y[tr_cap]); pred = rf.predict(Xte).astype(np.int8); del rf; gc.collect()
        entry = {"rf_seconds": time.time() - t0, "cells": {}}
        for ttl in (3600, 86400):
            hit, _ = hit_mask(arr["fp"][rp], ts[rp], float(ttl), pred)
            cell = metrics_for_hit(hit, y[rp], pred, 0.02)
            entry["cells"][f"ttl{ttl}_p0.02"] = {
                "baseline_attack_recall": cell["baseline_attack_recall"],
                "baseline_fn_attacks": int(((pred == 0) & (y[rp] == 1)).sum()),
                "skip_rate": cell["mean"]["skip_rate"],
                "benign_skip_rate": cell["mean"]["benign_skip_rate"],
                "attack_recall": cell["mean"]["attack_recall"],
                "recall_loss": cell["mean"]["recall_loss_vs_baseline"],
                "attack_hit_rate": cell["mean"]["attack_hit_rate"],
                "attack_hits": int(hit[y[rp] == 1].sum()),
                "per_family": per_family(hit, y[rp], pred, labels[rp], 0.02)}
            print(seed, ttl, entry["cells"][f"ttl{ttl}_p0.02"], flush=True)
        out["by_rf_seed"][str(seed)] = entry
    with open(os.path.join(HERE, "iot23_seedcheck.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote iot23_seedcheck.json")

if __name__ == "__main__":
    main()
