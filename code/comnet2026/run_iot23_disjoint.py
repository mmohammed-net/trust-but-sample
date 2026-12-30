import os, json, time, sys, gc, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import hit_mask, metrics_for_hit, per_family, train_rf_predict, label_counts, cap_stratified
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/workspace/goals/trust-but-sample-paper/hidden_files/data/iot23")
FILES = [("capture48_mirai_conn.log.labeled", "Mirai"),
         ("capture1_hideandseek_conn.log.labeled", "HideAndSeek"),
         ("honeypot5_conn.log.labeled", "Honeypot5_Echo"),
         ("honeypot4_conn.log.labeled", "Honeypot4_HUE")]
SIZE_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES = [0.001, 0.01, 0.1, 1, 10, 100]
PKT_EDGES = [1, 2, 5, 10, 50, 100, 1000]
TTLS = [3600, 86400]
NUM_IDX = [3, 5, 8, 9, 10, 14, 16, 17, 18, 19]  # orig_p, resp_p, dur, orig_bytes, resp_bytes, missed, orig_pkts, orig_ip_bytes, resp_pkts, resp_ip_bytes
NUM_NAMES = ["id.orig_p", "id.resp_p", "duration", "orig_bytes", "resp_bytes",
             "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]

def parse():
    cat = {"proto": {}, "svc": {}, "state": {}, "det": {}}
    def code(kind, v):
        m = cat[kind]
        if v not in m:
            m[v] = len(m)
        return m[v]
    chunks = {k: [] for k in ("ts", "y", "fp", "cap", "proto", "svc", "state", "det", "lo", "lr")}
    nums = {n: [] for n in NUM_NAMES}
    stats = []
    for cap_idx, (fname, cap_name) in enumerate(FILES):
        buf = {k: [] for k in chunks}; nbuf = {n: [] for n in NUM_NAMES}
        lab_counts = {}; malformed = 0
        with open(os.path.join(DATA, fname), errors="replace") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 21:
                    malformed += 1; continue
                tail = parts[20].split()
                if len(tail) < 3:
                    malformed += 1; continue
                label, detailed = tail[1], tail[2]
                lab_counts[label] = lab_counts.get(label, 0) + 1
                y = 0 if label.lower() == "benign" else 1
                try:
                    ts = float(parts[0])
                except ValueError:
                    malformed += 1; continue
                vals = []
                for i in NUM_IDX:
                    v = parts[i]
                    try:
                        vals.append(float(v) if v not in ("-", "") else np.nan)
                    except ValueError:
                        vals.append(np.nan)
                for n, v in zip(NUM_NAMES, vals):
                    nbuf[n].append(v)
                proto = parts[6]; resp_p = vals[1]; duration = vals[2]
                orig_pkts = vals[6]; orig_ip_bytes = vals[7]
                mean_pkt = (orig_ip_bytes / orig_pkts) if (orig_pkts and not np.isnan(orig_pkts) and orig_pkts > 0) else 0.0
                sb = int(np.digitize(mean_pkt, SIZE_EDGES))
                db = int(np.digitize(0.0 if np.isnan(duration) else duration, DUR_EDGES))
                pb = int(np.digitize(0.0 if np.isnan(orig_pkts) else orig_pkts, PKT_EDGES))
                rp_int = -1 if np.isnan(resp_p) else int(resp_p)
                # exact tuple code via combined integer key (proto code small)
                pc = code("proto", proto)
                fp_key = (((pc * 100000 + (rp_int + 1)) * 10 + sb) * 10 + db) * 10 + pb
                buf["ts"].append(ts); buf["y"].append(y); buf["fp"].append(fp_key)
                buf["cap"].append(cap_idx); buf["proto"].append(pc)
                buf["svc"].append(code("svc", parts[7])); buf["state"].append(code("state", parts[11]))
                buf["det"].append(code("det", "Benign" if detailed == "-" else detailed))
                buf["lo"].append(1.0 if parts[12] == "T" else (0.0 if parts[12] == "F" else np.nan))
                buf["lr"].append(1.0 if parts[13] == "T" else (0.0 if parts[13] == "F" else np.nan))
        for k in chunks:
            chunks[k].append(np.array(buf[k], dtype=np.float64 if k in ("ts", "lo", "lr") else np.int64))
        for n in NUM_NAMES:
            nums[n].append(np.array(nbuf[n], dtype=np.float64))
        stats.append({"file": fname, "capture": cap_name, "rows": int(len(buf["y"])),
                      "label_counts": lab_counts, "malformed": malformed})
        print(cap_name, len(buf["y"]), lab_counts, flush=True)
        del buf, nbuf; gc.collect()
    arr = {k: np.concatenate(v) for k, v in chunks.items()}
    num = {n: np.concatenate(v) for n, v in nums.items()}
    return arr, num, cat, stats

def main():
    t0 = time.time()
    arr, num, cat, stats = parse()
    y = arr["y"].astype(np.int8); ts = arr["ts"]; cap = arr["cap"]
    det_names = {v: k for k, v in cat["det"].items()}
    labels = np.array([det_names[int(c)] for c in arr["det"]])
    n = len(y)
    # RF features: numerics + local flags + one-hot proto/svc/state (as original)
    blocks = [np.column_stack([num[nm] for nm in NUM_NAMES] + [arr["lo"], arr["lr"]]).astype(np.float32)]
    feat_names = NUM_NAMES + ["local_orig", "local_resp"]
    for kind in ("proto", "svc", "state"):
        codes = arr[kind]; k = int(codes.max()) + 1
        oh = np.zeros((n, k), dtype=np.float32); oh[np.arange(n), codes] = 1.0
        blocks.append(oh)
        inv = {v: kk for kk, v in cat[kind].items()}
        feat_names += [f"{kind}={inv[i]}" for i in range(k)]
    X = np.concatenate(blocks, axis=1); del blocks; gc.collect()
    print("X", X.shape, "unique fp", len(np.unique(arr["fp"])), flush=True)
    out = {"dataset": "IoT-23 4 captures", "n": int(n), "files": stats,
           "unique_fingerprints": int(len(np.unique(arr["fp"]))),
           "rf_features": feat_names,
           "detailed_label_counts_by_capture": {
               FILES[c][1]: label_counts(labels[cap == c]) for c in range(4)},
           "folds": {}}

    def run_fold(name, tr_pool, te_idx, median_scope, description, cap_train=True):
        if cap_train:
            tr_idx, capped = cap_stratified(tr_pool, y, 500000, 42)
        else:
            tr_idx, capped = np.sort(tr_pool), False
        te_idx = te_idx[np.argsort(ts[te_idx], kind="stable")]
        pred, info = train_rf_predict(X, y, tr_idx, te_idx, median_scope=median_scope)
        info["train_pool_n"] = int(len(tr_pool)); info["capped_at_500k"] = bool(capped)
        fold = {"description": description, "n_train_pool": int(len(tr_pool)),
                "n_train_used": int(len(tr_idx)), "n_test": int(len(te_idx)),
                "train_label_counts_pool": label_counts(labels[tr_pool]),
                "test_label_counts": label_counts(labels[te_idx]),
                "test_binary_counts": {"attack": int(y[te_idx].sum()), "benign": int((1 - y[te_idx]).sum())},
                "train_binary_counts_pool": {"attack": int(y[tr_pool].sum()), "benign": int((1 - y[tr_pool]).sum())},
                "rf": info, "cells": {}}
        for ttl in TTLS:
            hit, _ = hit_mask(arr["fp"][te_idx], ts[te_idx], float(ttl), pred)
            cell = metrics_for_hit(hit, y[te_idx], pred, 0.02)
            cell["per_family"] = per_family(hit, y[te_idx], pred, labels[te_idx], 0.02)
            # also per-capture benign skip
            cell["per_capture"] = {}
            for c in sorted(set(cap[te_idx].tolist())):
                m = cap[te_idx] == c
                cell["per_capture"][FILES[c][1]] = {
                    "n": int(m.sum()), "n_benign": int((y[te_idx][m] == 0).sum()),
                    "hit_rate": float(hit[m].mean()),
                    "benign_hit_rate": float(hit[m][y[te_idx][m] == 0].mean()) if (y[te_idx][m] == 0).any() else None}
            fold["cells"][f"ttl{ttl}_p0.02"] = cell
            print(name, ttl, "skip", round(cell["mean"]["skip_rate"], 4),
                  "bskip", round(cell["mean"]["benign_skip_rate"], 4) if cell["mean"]["benign_skip_rate"] is not None else None,
                  "recall", round(cell["mean"]["attack_recall"], 6),
                  "base", round(cell["baseline_attack_recall"], 6),
                  "loss", cell["mean"]["recall_loss_vs_baseline"], flush=True)
        out["folds"][name] = fold
        with open(os.path.join(HERE, "iot23_disjoint.json"), "w") as f:
            json.dump(out, f, indent=2)
        gc.collect()

    idx = np.arange(n)
    # cap codes: 0 Mirai, 1 HideAndSeek, 2 Honeypot5, 3 Honeypot4
    run_fold("train_hideandseek_hp5_test_mirai_hp4",
             idx[np.isin(cap, [1, 2])], idx[np.isin(cap, [0, 3])], "train",
             "Capture-disjoint: train Hide&Seek+honeypot5, test Mirai+honeypot4 (Mirai family unseen). Cap 500k stratified.")
    run_fold("train_mirai_hp4_test_hideandseek_hp5",
             idx[np.isin(cap, [0, 3])], idx[np.isin(cap, [1, 2])], "train",
             "Capture-disjoint reverse: train Mirai+honeypot4 (benign pool tiny), test Hide&Seek+honeypot5. Cap 500k stratified proportional (benign train rows therefore few).")
    if os.environ.get("RUN_REFERENCE") == "1":
        tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
        tr_cap, _ = cap_stratified(tr, y, 500000, 42)
        run_fold("original_stratified30_70_reference", tr_cap, rp, "all",
                 "Replication of manuscript protocol: stratified 30% train capped 500k, 70% replay ts order, median all rows.",
                 cap_train=False)
    out["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "iot23_disjoint.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote iot23_disjoint.json", out["runtime_seconds"])

if __name__ == "__main__":
    main()
