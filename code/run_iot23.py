"""IoT-23 trust-cache experiments (Stratosphere Laboratory IoT-23, light
conn.log.labeled files from the official mcfp.felk.cvut.cz public datasets
area; see files/Dataset-provenance.md for URLs, sizes, SHA-256).

Subset (bounded, 4,404,912 flows): two malware captures
(CTU-IoT-Malware-Capture-48-1 Mirai, CTU-IoT-Malware-Capture-1-1 Hide and
Seek) + the two benign honeypot captures published as individual
scenarios (CTU-Honeypot-Capture-5-1 Amazon Echo, CTU-Honeypot-Capture-4-1
Philips HUE). Captures are concatenated and replayed in timestamp order
(same treatment as the four CSE-CIC-IDS2018 day-files).

conn.log.labeled carries Zeek conn fields only: NO JA3/SNI/certificate
fields exist in this release. The fingerprint is therefore a flow-feature
proxy analogous to the CSE-CIC-IDS2018 construction (protocol,
destination port, three bucketed size/duration/count statistics):
  proto, id.resp_p, mean originator packet size bucket
  (orig_ip_bytes / orig_pkts), duration bucket (seconds),
  orig_pkts bucket. Hash = SHA-256 of the tuple, first 8 bytes as int64
  (equivalent to the SHA-256[:16] hex truncation used by the other
  dataset scripts).

DPI proxy: RandomForest (300 trees, seed 42), stratified 30% train split
(seed 42, capped at 500k rows), predictions precomputed on the 70%
replay stream. RF features: numeric conn fields + one-hot proto/service/
conn_state. Identifiers excluded: uid, id.orig_h, id.resp_h, history,
tunnel_parents (IPs/uid are identifiers; history/tunnel_parents are
free-text/set fields without a CIC analog).

Sweep: TTL {60, 300, 3600, 86400} s x p {0, 0.01, 0.02, 0.05, 0.10},
seeds {42, 3, 5, 10} for p > 0. Also: detection-probability check,
per-detailed-label hit rates at TTL 3600 s p=0, CPU timing, mimicry +
low-and-slow evasion (TTL 3600 s), Q3-style false-negative insertion
accounting, and a per-connection 5-tuple ablation (conn.log carries a
true 5-tuple: id.orig_h, id.orig_p, id.resp_h, id.resp_p, proto).

Output: results/iot23_sweep.json
"""
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import replay, time_fingerprint_lookup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TBS_IOT23_DIR", os.path.join(HERE, "..", "data", "iot23"))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

# Bucket edges: packet-size edges identical to CIC FPLM_EDGES; duration
# edges identical to CICIoMT2024 IOMT_DUR (seconds); packet-count edges
# identical to CIC TFP_EDGES.
SIZE_EDGES = [0, 60, 100, 200, 500, 1000, 1400]
DUR_EDGES_S = [0.001, 0.01, 0.1, 1, 10, 100]
PKT_EDGES = [1, 2, 5, 10, 50, 100, 1000]

FILES = [
    ("capture48_mirai_conn.log.labeled", "CTU-IoT-Malware-Capture-48-1",
     "Mirai (malware)"),
    ("capture1_hideandseek_conn.log.labeled", "CTU-IoT-Malware-Capture-1-1",
     "Hide and Seek (malware)"),
    ("honeypot5_conn.log.labeled", "CTU-Honeypot-Capture-5-1",
     "Amazon Echo (benign)"),
    ("honeypot4_conn.log.labeled", "CTU-Honeypot-Capture-4-1",
     "Philips HUE (benign)"),
]

# Zeek conn.log field indices (0-based), per the #fields header.
F_TS, F_UID, F_OH, F_OP, F_RH, F_RP, F_PROTO, F_SVC, F_DUR, F_OB, F_RB, \
    F_STATE, F_LO, F_LR, F_MB, F_HIST, F_OPK, F_OIB, F_RPK, F_RIB, F_TUN = range(21)

NUM_FIELDS = [F_OP, F_RP, F_DUR, F_OB, F_RB, F_MB, F_OPK, F_OIB, F_RPK, F_RIB]
NUM_NAMES = ["id.orig_p", "id.resp_p", "duration", "orig_bytes",
             "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes",
             "resp_pkts", "resp_ip_bytes"]


def hash64(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],
                          "little", signed=True)


def parse_files():
    """Parse conn.log.labeled files into numpy arrays (memory-lean).

    Returns dict of arrays + category maps + per-file stats.
    """
    cat_maps = {"proto": {}, "service": {}, "conn_state": {},
                "detailed": {}}

    def code(kind, val):
        m = cat_maps[kind]
        c = m.get(val)
        if c is None:
            c = len(m)
            m[val] = c
        return c

    chunks = {k: [] for k in
              ("ts", "y", "fp", "five", "cap", "proto", "svc", "state",
               "det", "lo", "lr")}
    num_chunks = {n: [] for n in NUM_NAMES}
    file_stats = []
    malformed = 0

    for cap_idx, (fname, cap_name, cap_desc) in enumerate(FILES):
        path = os.path.join(DATA_DIR, fname)
        n_rows = 0
        n_mal = 0
        ts_min = None
        ts_max = None
        lab_counts = {}
        # per-file buffers (converted to numpy per file)
        buf = {k: [] for k in chunks}
        nbuf = {n: [] for n in NUM_NAMES}
        with open(path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 21:
                    malformed += 1
                    continue
                tail = parts[F_TUN].split()
                if len(tail) < 3:
                    malformed += 1
                    continue
                label = tail[1]
                detailed = tail[2]
                lab_counts[label] = lab_counts.get(label, 0) + 1
                y = 0 if label.lower() == "benign" else 1
                if y:
                    n_mal += 1
                try:
                    ts = float(parts[F_TS])
                except ValueError:
                    malformed += 1
                    continue
                if ts_min is None or ts < ts_min:
                    ts_min = ts
                if ts_max is None or ts > ts_max:
                    ts_max = ts

                def num(idx):
                    v = parts[idx]
                    if v == "-" or v == "":
                        return np.nan
                    try:
                        return float(v)
                    except ValueError:
                        return np.nan

                vals = [num(i) for i in NUM_FIELDS]
                for n, v in zip(NUM_NAMES, vals):
                    nbuf[n].append(v)
                proto = parts[F_PROTO]
                resp_p = vals[1]
                duration = vals[2]
                orig_pkts = vals[6]
                orig_ip_bytes = vals[7]
                mean_pkt = (orig_ip_bytes / orig_pkts
                            if orig_pkts and not np.isnan(orig_pkts)
                            and orig_pkts > 0 else 0.0)
                sb = int(np.digitize(mean_pkt, SIZE_EDGES))
                db = int(np.digitize(0.0 if np.isnan(duration) else duration,
                                     DUR_EDGES_S))
                pb = int(np.digitize(0.0 if np.isnan(orig_pkts) else orig_pkts,
                                     PKT_EDGES))
                rp_int = -1 if np.isnan(resp_p) else int(resp_p)
                fp = hash64(f"{proto}|{rp_int}|{sb}|{db}|{pb}")
                five = hash64(f"{parts[F_OH]}|{parts[F_OP]}|{parts[F_RH]}|"
                              f"{parts[F_RP]}|{proto}")
                buf["ts"].append(ts)
                buf["y"].append(y)
                buf["fp"].append(fp)
                buf["five"].append(five)
                buf["cap"].append(cap_idx)
                buf["proto"].append(code("proto", proto))
                buf["svc"].append(code("service", parts[F_SVC]))
                buf["state"].append(code("conn_state", parts[F_STATE]))
                buf["det"].append(code("detailed",
                                       "Benign" if detailed == "-" else detailed))
                buf["lo"].append(1.0 if parts[F_LO] == "T" else
                                 (0.0 if parts[F_LO] == "F" else np.nan))
                buf["lr"].append(1.0 if parts[F_LR] == "T" else
                                 (0.0 if parts[F_LR] == "F" else np.nan))
                n_rows += 1
        for k in chunks:
            chunks[k].append(np.array(buf[k], dtype=np.int64 if k not in
                                      ("ts", "lo", "lr") else np.float64))
        for n in NUM_NAMES:
            num_chunks[n].append(np.array(nbuf[n], dtype=np.float64))
        file_stats.append({
            "file": fname, "capture": cap_name, "description": cap_desc,
            "rows": n_rows, "malicious_rows": n_mal,
            "label_counts": lab_counts,
            "ts_min": ts_min, "ts_max": ts_max,
        })
        print(f"{cap_name}: rows={n_rows} malicious={n_mal} "
              f"labels={lab_counts}", flush=True)
        del buf, nbuf
        gc.collect()

    arr = {k: np.concatenate(v) for k, v in chunks.items()}
    nums = {n: np.concatenate(v) for n, v in num_chunks.items()}
    print(f"total rows={len(arr['y'])} malformed_skipped={malformed}",
          flush=True)
    return arr, nums, cat_maps, file_stats, malformed


def replay_insertions(fp_codes, basis, ttl, rf_pred, y_true):
    """p=0 replay with insertion accounting (same as run_reviewer_fixes.py).

    cache[fp] = (expiry, origin); origin 0 = inserted by a truly benign
    flow, 1 = inserted by an RF false negative (attack predicted benign).
    """
    cache = {}
    n_ins = 0
    n_ins_fn = 0
    n_ins_benign = 0
    fn_fps = set()
    attack_hits = 0
    attack_hits_fn_origin = 0
    attack_hits_benign_origin = 0
    benign_hits = 0
    n = len(fp_codes)
    for i in range(n):
        fp = int(fp_codes[i])
        ent = cache.get(fp)
        now = basis[i]
        if ent is not None and ent[0] > now:
            if y_true[i] == 1:
                attack_hits += 1
                if ent[1] == 1:
                    attack_hits_fn_origin += 1
                else:
                    attack_hits_benign_origin += 1
            else:
                benign_hits += 1
        else:
            if rf_pred[i] == 0:
                origin = 1 if y_true[i] == 1 else 0
                cache[fp] = (now + ttl, origin)
                n_ins += 1
                if origin == 1:
                    n_ins_fn += 1
                    fn_fps.add(fp)
                else:
                    n_ins_benign += 1
    return {
        "ttl": ttl,
        "insertion_events": n_ins,
        "insertions_from_benign": n_ins_benign,
        "insertions_from_false_negatives": n_ins_fn,
        "fn_insertion_fraction": (n_ins_fn / n_ins) if n_ins else None,
        "distinct_fps_ever_fn_inserted": len(fn_fps),
        "attack_cache_hits": attack_hits,
        "attack_hits_fn_origin": attack_hits_fn_origin,
        "attack_hits_benign_origin": attack_hits_benign_origin,
        "attack_hit_fn_origin_fraction": (
            attack_hits_fn_origin / attack_hits) if attack_hits else None,
        "benign_cache_hits": benign_hits,
    }


def sweep(fp_codes, basis, y_rp, rf_pred, ttls, ps, baseline_recall, label):
    seeds = [42, 3, 5, 10]
    cells = []
    class_hits_store = {}
    for ttl in ttls:
        for p in ps:
            run_seeds = [42] if p == 0 else seeds
            runs = []
            for s in run_seeds:
                r = replay(fp_codes, basis, float(ttl), rf_pred, y_rp, p, s)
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
            print(f"[{label}] TTL={ttl} p={p}: skip={cell['skip_rate']:.4f} "
                  f"recall={cell['attack_recall']:.4f} "
                  f"benign_skip={cell['benign_skip_rate']:.4f}", flush=True)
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
    return cells, det_check


def evasion(fp_codes, basis, pred, y_rp, ttl):
    """Mimicry + low-and-slow (same protocol as run_evasion.py)."""
    benign_codes = fp_codes[y_rp == 0]
    vals, counts = np.unique(benign_codes, return_counts=True)
    f_star = int(vals[counts.argmax()])
    f_star_share = float(counts.max() / len(benign_codes))
    print(f"modal benign fingerprint share={f_star_share:.4f}", flush=True)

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
    t_start = time.time()
    arr, nums, cat_maps, file_stats, malformed = parse_files()
    y = arr["y"].astype(np.int8)
    n_total = len(y)
    print(f"rows total: {n_total}, attack share: {y.mean():.4f}", flush=True)

    order = np.argsort(arr["ts"], kind="stable")
    for k in arr:
        arr[k] = arr[k][order]
    for n in nums:
        nums[n] = nums[n][order]
    y = y[order]
    ts = arr["ts"]
    print(f"ts range: {ts.min()} -> {ts.max()}", flush=True)

    n_unique_fp = int(len(np.unique(arr["fp"])))
    n_unique_five = int(len(np.unique(arr["five"])))
    print(f"unique fingerprints: {n_unique_fp}; unique 5-tuples: "
          f"{n_unique_five}", flush=True)

    # Build RF feature matrix: numerics + local_orig/resp + one-hots.
    num_cols = [nums[n] for n in NUM_NAMES] + [arr["lo"], arr["lr"]]
    feat_names = NUM_NAMES + ["local_orig", "local_resp"]
    blocks = [np.column_stack(num_cols).astype(np.float32)]
    for kind in ("proto", "svc", "state"):
        codes = arr[kind]
        k = int(codes.max()) + 1
        oh = np.zeros((n_total, k), dtype=np.float32)
        oh[np.arange(n_total), codes] = 1.0
        blocks.append(oh)
        inv = {v: kk for kk, v in cat_maps[
            {"proto": "proto", "svc": "service", "state": "conn_state"}[kind]].items()}
        feat_names += [f"{kind}={inv[i]}" for i in range(k)]
    X = np.concatenate(blocks, axis=1)
    del blocks, num_cols
    gc.collect()
    print(f"X shape: {X.shape}", flush=True)

    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])

    idx = np.arange(n_total)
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
    print(f"train: {len(tr)} replay: {len(rp)}", flush=True)

    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr])
    rf_pred_replay = rf.predict(X[rp]).astype(np.int8)
    baseline_recall = float(((rf_pred_replay == 1) & (y[rp] == 1)).sum()
                            / max((y[rp] == 1).sum(), 1))
    baseline_acc = float((rf_pred_replay == y[rp]).mean())
    baseline_fpr = float(((rf_pred_replay == 1) & (y[rp] == 0)).sum()
                         / max((y[rp] == 0).sum(), 1))
    print(f"RF baseline on replay: acc={baseline_acc:.4f} "
          f"attack_recall={baseline_recall:.4f} fpr={baseline_fpr:.4f}",
          flush=True)

    rng = np.random.default_rng(42)
    sidx = rng.choice(len(rp), size=10000, replace=False)
    t0 = time.perf_counter()
    rf.predict(X[rp[sidx]])
    t_rf = time.perf_counter() - t0
    del rf
    gc.collect()

    fp_codes = arr["fp"][rp].astype(np.int64)
    five_codes = arr["five"][rp].astype(np.int64)
    basis = ts[rp].astype(float)
    y_rp = y[rp]
    det_rp = arr["det"][rp]
    det_names = {v: k for k, v in cat_maps["detailed"].items()}

    # CPU timing for fingerprint+lookup on reconstructed tuple strings.
    proto_names = {v: k for k, v in cat_maps["proto"].items()}
    rng2 = np.random.default_rng(42)
    sample_idx = rng2.choice(len(rp), size=10000, replace=False)
    fp_strings = []
    for i in rp[sample_idx]:
        opk = nums["orig_pkts"][i]
        oib = nums["orig_ip_bytes"][i]
        mean_pkt = (oib / opk) if opk and not np.isnan(opk) and opk > 0 else 0.0
        sb = int(np.digitize(mean_pkt, SIZE_EDGES))
        dur = nums["duration"][i]
        db = int(np.digitize(0.0 if np.isnan(dur) else dur, DUR_EDGES_S))
        pb = int(np.digitize(0.0 if np.isnan(opk) else opk, PKT_EDGES))
        rp_v = nums["id.resp_p"][i]
        rp_int = -1 if np.isnan(rp_v) else int(rp_v)
        fp_strings.append(f"{proto_names[int(arr['proto'][i])]}|{rp_int}|"
                          f"{sb}|{db}|{pb}")
    t_fp = time_fingerprint_lookup(fp_strings)
    print(f"CPU per 10k flows: fingerprint+lookup={t_fp:.4f}s RF={t_rf:.4f}s",
          flush=True)

    del X, nums
    gc.collect()

    ttls = [60, 300, 3600, 86400]
    ps = [0.0, 0.01, 0.02, 0.05, 0.10]
    cells, det_check = sweep(fp_codes, basis, y_rp, rf_pred_replay,
                             ttls, ps, baseline_recall, "IoT-23 fingerprint")

    # Best operating point: at p=0.02, max skip s.t. recall loss <= 0.05;
    # else minimum recall loss (tie-break: higher skip).
    cand = [c for c in cells if c["p"] == 0.02]
    ok = [c for c in cand if c["recall_loss_vs_baseline"] <= 0.05]
    if ok:
        best = max(ok, key=lambda c: c["skip_rate"])
        best_rule = ("p=0.02 cell with maximum skip rate subject to "
                     "recall loss <= 0.05")
    else:
        best = min(cand, key=lambda c: (c["recall_loss_vs_baseline"],
                                        -c["skip_rate"]))
        best_rule = ("no p=0.02 cell within 0.05 recall loss; minimum-loss "
                     "p=0.02 cell")
    best_ttl = best["ttl_seconds"]
    print(f"best operating point: TTL={best_ttl} p=0.02 "
          f"skip={best['skip_rate']:.4f} loss={best['recall_loss_vs_baseline']:.4f}",
          flush=True)

    # Checkpoint: persist sweep results before the slower evasion phases,
    # so a service restart cannot lose them.
    partial = {
        "dataset": "IoT-23 subset (partial checkpoint: sweep complete)",
        "files": file_stats,
        "malformed_lines_skipped": malformed,
        "rows_total": int(n_total),
        "attack_share_total": float(y.mean()),
        "ts_range_epoch": [float(ts.min()), float(ts.max())],
        "fingerprint_unique_total": n_unique_fp,
        "unique_5tuples_total": n_unique_five,
        "rf_features": feat_names,
        "rf_baseline_replay": {"accuracy": baseline_acc,
                               "attack_recall": baseline_recall,
                               "fpr": baseline_fpr,
                               "n_train": int(len(tr)),
                               "n_replay": int(len(rp))},
        "cpu_seconds_per_10k_flows": {"fingerprint_lookup": t_fp,
                                      "rf_inference": t_rf},
        "sweep": cells,
        "detection_probability_check": det_check,
        "best_operating_point": {
            "rule": best_rule, "ttl_seconds": best_ttl, "p": 0.02,
            "skip_rate": best["skip_rate"],
            "benign_skip_rate": best["benign_skip_rate"],
            "attack_recall": best["attack_recall"],
            "recall_loss_vs_baseline": best["recall_loss_vs_baseline"],
        },
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(OUT, "iot23_sweep_partial.json"), "w") as f:
        json.dump(partial, f, indent=2)
    print("checkpoint wrote iot23_sweep_partial.json", flush=True)

    # Per-detailed-label hit rates at TTL 3600, p=0 (skip-mask replay).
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
    by_label = {}
    for code_val in sorted(set(det_rp.tolist())):
        m = det_rp == code_val
        by_label[det_names[code_val]] = {
            "n": int(m.sum()), "hit_rate": float(mask[m].mean())}
    print("hit rates by detailed label:", by_label, flush=True)

    # Q3-style insertion accounting at best TTL and 3600 s.
    q3 = {}
    for ttl in sorted({best_ttl, 3600}):
        q3[str(ttl)] = replay_insertions(fp_codes, basis, float(ttl),
                                         rf_pred_replay, y_rp)
        print(f"Q3 TTL {ttl}: {q3[str(ttl)]}", flush=True)

    # Evasion: mimicry + low-and-slow at TTL 3600 s.
    ev = evasion(fp_codes, basis, rf_pred_replay, y_rp, 3600.0)

    # Per-connection 5-tuple ablation (same cells as Q4 on CICIDS2017).
    five_cells, _ = sweep(five_codes, basis, y_rp, rf_pred_replay,
                          [300, 3600], [0.0, 0.02, 0.05], baseline_recall,
                          "IoT-23 5-tuple")

    out = {
        "dataset": ("IoT-23 (Stratosphere Laboratory) conn.log.labeled "
                    "subset: CTU-IoT-Malware-Capture-48-1 (Mirai), "
                    "CTU-IoT-Malware-Capture-1-1 (Hide and Seek), "
                    "CTU-Honeypot-Capture-5-1 (Amazon Echo, benign), "
                    "CTU-Honeypot-Capture-4-1 (Philips HUE, benign); "
                    "concatenated, replayed in timestamp order"),
        "files": file_stats,
        "malformed_lines_skipped": malformed,
        "rows_total": int(n_total),
        "attack_share_total": float(y.mean()),
        "ts_range_epoch": [float(ts.min()), float(ts.max())],
        "fingerprint": {
            "fields": ["proto", "id.resp_p",
                       "mean originator packet size bucket "
                       "(orig_ip_bytes/orig_pkts)",
                       "duration bucket (seconds)",
                       "orig_pkts bucket"],
            "size_edges_bytes": SIZE_EDGES,
            "duration_edges_s": DUR_EDGES_S,
            "pkt_edges": PKT_EDGES,
            "hash": "SHA-256 of tuple, first 8 bytes as int64 "
                    "(equivalent to SHA-256[:16] hex truncation)",
            "unique_fingerprints_total": n_unique_fp,
            "note": ("conn.log.labeled has no JA3/SNI/certificate fields; "
                     "this is a flow-feature proxy fingerprint analogous "
                     "to the CSE-CIC-IDS2018 construction."),
        },
        "rf_features": feat_names,
        "rf_baseline_replay": {"accuracy": baseline_acc,
                               "attack_recall": baseline_recall,
                               "fpr": baseline_fpr,
                               "n_train": int(len(tr)),
                               "n_replay": int(len(rp))},
        "cpu_seconds_per_10k_flows": {"fingerprint_lookup": t_fp,
                                      "rf_inference": t_rf},
        "sweep": cells,
        "detection_probability_check": det_check,
        "best_operating_point": {
            "rule": best_rule, "ttl_seconds": best_ttl, "p": 0.02,
            "skip_rate": best["skip_rate"],
            "benign_skip_rate": best["benign_skip_rate"],
            "attack_recall": best["attack_recall"],
            "recall_loss_vs_baseline": best["recall_loss_vs_baseline"],
        },
        "hit_rate_by_detailed_label_TTL3600_p0": by_label,
        "q3_insertion_accounting": {
            "note": ("Insertions are p-invariant (sampled hits never "
                     "write the cache); accounting at p=0."),
            "ttl_unit": "seconds", "by_ttl": q3,
            "rf_replay_fn_total": int(((rf_pred_replay == 0) & (y_rp == 1)).sum()),
            "rf_replay_attacks": int(y_rp.sum()),
        },
        "evasion": ev,
        "fivetuple_ablation": {
            "key": ["id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
                    "proto"],
            "unique_5tuples_total": n_unique_five,
            "note": ("Zeek conn rows are per-connection aggregates, so "
                     "this measures cross-connection 5-tuple reuse "
                     "(repeated connections with identical 5-tuple), not "
                     "within-connection packet fast-pathing."),
            "sweep": five_cells,
        },
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(OUT, "iot23_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote iot23_sweep.json", flush=True)


if __name__ == "__main__":
    main()
