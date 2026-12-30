import os, json, time, sys, gc
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask, metrics_for_hit, per_family, train_rf_predict, label_counts, SEEDS
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/workspace/goals/zero-trust-segmentation-paper-for-medical-devices/files/reproducibility-package/data/ciciomt2024_sampled_v2.csv.gz")
PROTOCOLS = ["TCP", "UDP", "ICMP", "ARP", "IGMP", "LLC", "IPv"]
SERVICES = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "DHCP"]
DUR_EDGES = [0.001, 0.01, 0.1, 1, 10, 100]
AVG_EDGES = [60, 100, 200, 500, 1000, 1400]
NUM_EDGES = [2, 5, 10, 50, 100, 1000]
TTLS = [100, 1000]

def dominant_codes(df, cols):
    sub = df[cols].fillna(0).values
    idx = sub.argmax(axis=1); mx = sub.max(axis=1)
    return np.where(mx >= 0.5, idx, len(cols))  # len = "mixed"

def main():
    t0 = time.time()
    df = pd.read_csv(DATA, low_memory=False)
    y = (df["label"] != "Benign").astype(np.int8).values
    labels = df["label"].astype(str).values
    source = df["source_file"].astype(str).values
    feat_cols = [c for c in df.columns if c not in ("label", "source_file")]
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
    proto_c = dominant_codes(df, PROTOCOLS); svc_c = dominant_codes(df, SERVICES)
    dur_b = np.digitize(df["Duration"].fillna(0).values, DUR_EDGES)
    avg_b = np.digitize(df["AVG"].fillna(0).values, AVG_EDGES)
    num_b = np.digitize(df["Number"].fillna(0).values, NUM_EDGES)
    fp_tuple = pd.DataFrame({"a": proto_c, "b": svc_c, "c": dur_b, "d": avg_b, "e": num_b})
    fp_codes, _ = pd.factorize(pd.MultiIndex.from_frame(fp_tuple))
    fp_codes = fp_codes.astype(np.int64)
    print("rows", len(df), "unique fp", len(np.unique(fp_codes)), flush=True)

    # feasibility evidence
    src_label = {}
    for s in sorted(set(source.tolist())):
        src_label[s] = label_counts(labels[source == s])
    benign_sources = [s for s, d in src_label.items() if set(d) == {"Benign"}]
    out = {"dataset": "CICIoMT2024 sampled v2 (282,913 rows, no timestamps)",
           "n": int(len(df)), "unique_fingerprints": int(len(np.unique(fp_codes))),
           "label_counts": label_counts(labels),
           "source_file_count": int(len(src_label)),
           "source_files_single_label": int(sum(1 for d in src_label.values() if len(d) == 1)),
           "benign_source_files": benign_sources,
           "strict_file_disjoint_feasible": False,
           "infeasibility_reason": ("Exactly one benign source file (Benign_train.pcap.csv, 40,000 rows) "
                                    "and every one of 51 source files is single-label, so no split can put "
                                    "benign flows from disjoint captures in both train and test."),
           "folds": {}}

    def run_fold(name, tr_idx, te_idx, median_scope, description):
        tr_idx = np.sort(np.asarray(tr_idx)); te_idx = np.sort(np.asarray(te_idx))  # file order replay
        pred, info = train_rf_predict(X, y, tr_idx, te_idx, median_scope=median_scope)
        basis = np.arange(len(te_idx), dtype=float)
        fold = {"description": description, "n_train_pool": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "train_label_counts": label_counts(labels[tr_idx]),
                "test_label_counts": label_counts(labels[te_idx]),
                "train_source_files": sorted(set(source[tr_idx].tolist())),
                "test_source_files": sorted(set(source[te_idx].tolist())),
                "rf": info, "cells": {}}
        for ttl in TTLS:
            hit, _ = hit_mask(fp_codes[te_idx], basis, float(ttl), pred)
            cell = metrics_for_hit(hit, y[te_idx], pred, 0.02)
            cell["per_family"] = per_family(hit, y[te_idx], pred, labels[te_idx], 0.02)
            fold["cells"][f"ttl{ttl}_flows_p0.02"] = cell
            print(name, ttl, "skip", cell["mean"]["skip_rate"], "bskip", cell["mean"]["benign_skip_rate"],
                  "recall", cell["mean"]["attack_recall"], "base", cell["baseline_attack_recall"],
                  "loss", cell["mean"]["recall_loss_vs_baseline"], flush=True)
        out["folds"][name] = fold
        gc.collect()

    # Fold 1: partial grouped - attack source-file disjoint, benign file-order half split
    test_sources = set()
    for lab in sorted(set(labels.tolist())):
        if lab == "Benign":
            continue
        files = sorted(set(source[labels == lab].tolist()))
        if len(files) == 1:
            test_sources.add(files[0])  # Spoofing: unseen family in test
        else:
            for i, f in enumerate(files):
                if i % 3 == 2:
                    test_sources.add(f)
    benign_idx = np.where(labels == "Benign")[0]  # file order within benign block
    benign_test = set(benign_idx[len(benign_idx)//2:].tolist())
    te = np.array([i for i in range(len(df)) if source[i] in test_sources or i in benign_test])
    te_set = set(te.tolist())
    tr = np.array([i for i in range(len(df)) if i not in te_set])
    run_fold("attack_file_disjoint_benign_second_half", tr, te, "train",
             "Attack flows: whole source files held out (per label, sorted files index%3==2; "
             "Spoofing sole file held out = unseen family). Benign: second half of the single "
             "benign file in file order (NOT capture-disjoint). Replay in original file order "
             "(label-blocked). Median imputation from train only.")
    # Fold 2: original stratified protocol replication for per-family reference
    idx = np.arange(len(df))
    tr2, rp2 = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
    run_fold("original_stratified30_70_reference", tr2, rp2, "all",
             "Replication of manuscript protocol: stratified 30% train seed 42, 70% replay file order, "
             "median imputation over all rows (as original). Per-family reference only.")
    out["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "ciciomt_disjoint.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote ciciomt_disjoint.json", out["runtime_seconds"])

if __name__ == "__main__":
    main()
