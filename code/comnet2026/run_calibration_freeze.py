"""Held-out tau calibration freeze, 2026-12-27. Protocol:
CALIBRATION-FREEZE-PROTOCOL-2026-12-27.md (frozen before evaluation).
Usage: run_calibration_freeze.py ids|cic
Checkpoints JSON after each seed; prediction caches allow median-tau phase.
"""
import os, sys, json, time, gc
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAUS = [0.0,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.99]
P = 0.02

def replay_metrics(fp, basis, ttl, pred, bp, y, lab_codes, lab_names, tau):
    expiry = {}
    hit = np.zeros(len(fp), dtype=bool)
    ins_fn = ins_tot = 0
    for i, (f, now, pr, b) in enumerate(zip(fp.tolist(), basis.tolist(),
                                            pred.tolist(), bp.tolist())):
        exp = expiry.get(f)
        if exp is not None and exp > now:
            hit[i] = True
        elif pr == 0 and b >= tau:
            expiry[f] = now + ttl
            ins_tot += 1
            if y[i] == 1: ins_fn += 1
    atk = y == 1; ben = ~atk
    base = float(pred[atk].mean()) if atk.any() else 0.0
    det = float(((pred == 1) & atk & ~hit).sum() + P * ((pred == 1) & atk & hit).sum())
    recall = det / atk.sum() if atk.any() else 0.0
    worst = None
    for ci, name in enumerate(lab_names):
        m = lab_codes == ci
        if m.any() and (y[m] == 1).all():
            br = float(pred[m].mean())
            cr = float(((pred[m] == 1) & ~hit[m]).sum() + P * ((pred[m] == 1) & hit[m]).sum()) / m.sum()
            loss = 100 * (br - cr)
            if worst is None or loss > worst["loss_pt"]:
                worst = {"family": str(name), "n": int(m.sum()), "loss_pt": float(loss),
                         "baseline_recall": br, "cache_recall": float(cr)}
    return {"tau": float(tau), "benign_skip": float((1-P)*hit[ben].mean()),
            "skip": float((1-P)*hit.mean()), "baseline_recall": base,
            "cache_recall": float(recall), "loss_pt": float(100*(base-recall)),
            "worst_family": worst, "fn_insertions": int(ins_fn),
            "insertions": int(ins_tot), "n": int(len(y)),
            "n_attack": int(atk.sum()), "n_benign": int(ben.sum())}

def select_tau(grid, budget=1.00):
    for cell in grid:  # taus ascending
        if cell["loss_pt"] <= budget:
            return cell["tau"]
    best = min(grid, key=lambda c: (c["loss_pt"], -c["benign_skip"]))
    return best["tau"]

def platt_fit(bp, y_benign):
    from sklearn.linear_model import LogisticRegression
    p = np.clip(bp, 1e-6, 1-1e-6)
    z = np.log(p/(1-p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(z, y_benign)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])

def platt_apply(bp, a, b):
    p = np.clip(bp, 1e-6, 1-1e-6)
    z = a*np.log(p/(1-p)) + b
    return 1/(1+np.exp(-z))

def prob_scores(bp, y_benign):
    bp = np.clip(bp, 0, 1)
    brier = float(np.mean((bp - y_benign)**2))
    bins = np.minimum((bp*10).astype(int), 9)
    ece = 0.0
    for k in range(10):
        m = bins == k
        if m.any():
            ece += m.mean() * abs(bp[m].mean() - y_benign[m].mean())
    return {"brier": brier, "ece10": float(ece)}

def train_predict(X, y, tr_idx, splits, seed):
    """splits: dict name->idx array. Returns dict name->(pred, raw benign proba)."""
    from sklearn.ensemble import RandomForestClassifier
    med = np.nanmedian(X[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    def prep(A):
        A = A.copy(); bad = ~np.isfinite(A)
        if bad.any():
            r, c = np.where(bad); A[r, c] = med[c]
        return A
    rf = RandomForestClassifier(n_estimators=300, n_jobs=4, random_state=seed)
    rf.fit(prep(X[tr_idx]), y[tr_idx])
    classes = list(rf.classes_); bi = classes.index(0)
    out = {}
    for name, idx in splits.items():
        pred = np.empty(len(idx), np.int8); bp = np.empty(len(idx), np.float64)
        for s in range(0, len(idx), 250000):
            chunk = idx[s:s+250000]
            proba = rf.predict_proba(prep(X[chunk]))
            bp[s:s+len(chunk)] = proba[:, bi]
            pred[s:s+len(chunk)] = rf.classes_[np.argmax(proba, axis=1)].astype(np.int8)
        out[name] = (pred, bp)
    del rf; gc.collect()
    return out

def stratified_sample(idx, labels, n, seed):
    rng = np.random.default_rng(seed); keep = []
    for lab in sorted(set(labels[idx].tolist())):
        pool = idx[labels[idx] == lab]
        k = int(round(n * len(pool)/len(idx)))
        keep.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return np.sort(np.concatenate(keep))

def label_counts(labels):
    v, c = np.unique(labels, return_counts=True)
    return {str(a): int(b) for a, b in zip(v, c)}

def run_dataset(name, X, y, labels, fp, splits_idx, basis, ttl, seeds, fixed_taus, meta):
    """splits_idx: train/prob/tau/test index arrays (tau/test in replay order).
    basis: full-length replay basis array aligned to original rows."""
    lab_names = sorted(set(labels.tolist()))
    lab_codes_all = np.searchsorted(np.array(lab_names), labels)
    out = {"dataset": name, "protocol": "CALIBRATION-FREEZE-PROTOCOL-2026-12-27.md",
           "meta": meta, "ttl": ttl, "p": P, "tau_grid": TAUS, "seeds": {}}
    ckpt = os.path.join(HERE, f"calibration_freeze_{name}.json")
    # save test stream arrays for median phase
    te = splits_idx["test"]
    np.savez_compressed(os.path.join(HERE, f"calib_{name}_test_stream.npz"),
                        fp=fp[te], basis=basis[te], y=y[te],
                        lab_codes=lab_codes_all[te], lab_names=np.array(lab_names))
    for seed in seeds:
        t0 = time.time()
        preds = train_predict(X, y, splits_idx["train"],
                              {k: splits_idx[k] for k in ("prob", "tau", "test")}, seed)
        cache = {}
        for k, (pred, bp) in preds.items():
            cache[f"{k}_pred"] = pred; cache[f"{k}_bp"] = bp.astype(np.float32)
        np.savez_compressed(os.path.join(HERE, f"calib_{name}_seed{seed}_preds.npz"), **cache)
        # Platt on prob split only
        a, b = platt_fit(preds["prob"][1], (y[splits_idx["prob"]] == 0).astype(float))
        entry = {"platt_coef_logit": a, "platt_intercept": b}
        for prob_kind in ("calibrated", "raw"):
            def bp_of(split):
                raw = preds[split][1]
                return platt_apply(raw, a, b) if prob_kind == "calibrated" else raw
            # tau selection stream grid
            ti = splits_idx["tau"]
            grid = []
            for tau in TAUS:
                cell = replay_metrics(fp[ti], basis[ti], ttl, preds["tau"][0],
                                      bp_of("tau"), y[ti], lab_codes_all[ti], lab_names, tau)
                grid.append(cell)
                print(name, seed, prob_kind, "cal tau", tau, "loss", round(cell["loss_pt"],3),
                      "bskip", round(cell["benign_skip"],4), flush=True)
            frozen = select_tau(grid, 1.00)
            entry[prob_kind] = {
                "calibration_grid": grid, "frozen_tau": frozen,
                "calibration_tau_le3pt": select_tau(grid, 3.00),
                "calibration_tau_le0p1pt": select_tau(grid, 0.10),
                "prob_scores_tau_stream": prob_scores(bp_of("tau"), (y[ti] == 0).astype(float)),
                "prob_scores_test": prob_scores(bp_of("test"), (y[te] == 0).astype(float)),
            }
            # test evaluation after freeze: baseline, frozen, fixed posthoc refs
            tests = {}
            for tname, tau in [("baseline_tau0", 0.0), ("frozen", frozen)] + \
                              [(f"fixed_tau{t}", t) for t in fixed_taus]:
                tests[tname] = replay_metrics(fp[te], basis[te], ttl, preds["test"][0],
                                              bp_of("test"), y[te], lab_codes_all[te],
                                              lab_names, tau)
                c = tests[tname]
                print(name, seed, prob_kind, "TEST", tname, "tau", tau, "loss",
                      round(c["loss_pt"],3), "bskip", round(c["benign_skip"],4),
                      "worst", c["worst_family"], flush=True)
            entry[prob_kind]["test"] = tests
        entry["runtime_seconds"] = time.time() - t0
        out["seeds"][str(seed)] = entry
        with open(ckpt, "w") as f: json.dump(out, f, indent=2)
        print(name, seed, "done", round(entry["runtime_seconds"],1), "s", flush=True)
        del preds; gc.collect()
    # median frozen tau phase (calibrated primary + raw)
    for prob_kind in ("calibrated", "raw"):
        taus = [out["seeds"][str(s)][prob_kind]["frozen_tau"] for s in seeds]
        med_tau = float(np.median(taus))
        out.setdefault("median_frozen_tau", {})[prob_kind] = {"tau": med_tau, "per_seed": {}}
        for seed in seeds:
            z = np.load(os.path.join(HERE, f"calib_{name}_seed{seed}_preds.npz"))
            raw = z["test_bp"].astype(np.float64)
            if prob_kind == "calibrated":
                e = out["seeds"][str(seed)]
                bp = platt_apply(raw, e["platt_coef_logit"], e["platt_intercept"])
            else:
                bp = raw
            out["median_frozen_tau"][prob_kind]["per_seed"][str(seed)] = replay_metrics(
                fp[te], basis[te], ttl, z["test_pred"], bp, y[te],
                lab_codes_all[te], lab_names, med_tau)
    with open(ckpt, "w") as f: json.dump(out, f, indent=2)
    print("wrote", ckpt, flush=True)
    return out

# ---------------- IDS2018 ----------------
def load_ids():
    DATA = os.path.expanduser("~/workspace/goals/trust-but-sample-paper/hidden_files/data")
    DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
            "Friday-16-02-2018", "Wednesday-28-02-2018"]
    ts_parts, y_parts, lab_parts, day_parts, X_parts = [], [], [], [], []
    fp_raw = {k: [] for k in ("proto", "dport", "fplm", "dur", "tfp")}
    for di, day in enumerate(DAYS):
        d = pd.read_csv(os.path.join(DATA, f"{day}_TrafficForML_CICFlowMeter.csv"),
                        low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        feat = [c for c in d.columns if c not in ("Timestamp", "Label")]
        ts_parts.append(pd.to_datetime(d["Timestamp"], format="mixed", errors="coerce").values)
        y_parts.append((d["Label"] != "Benign").astype(np.int8).values)
        lab_parts.append(d["Label"].astype(str).values)
        day_parts.append(np.full(len(d), di, np.int8))
        fp_raw["proto"].append(pd.to_numeric(d["Protocol"], errors="coerce").fillna(-1).astype(int).values)
        fp_raw["dport"].append(pd.to_numeric(d["Dst Port"], errors="coerce").fillna(-1).astype(int).values)
        fp_raw["fplm"].append(pd.to_numeric(d["Fwd Pkt Len Mean"], errors="coerce").fillna(0).values)
        fp_raw["dur"].append(pd.to_numeric(d["Flow Duration"], errors="coerce").fillna(0).values)
        fp_raw["tfp"].append(pd.to_numeric(d["Tot Fwd Pkts"], errors="coerce").fillna(0).values)
        Xp = np.empty((len(d), len(feat)), np.float32)
        for j, c in enumerate(feat):
            Xp[:, j] = pd.to_numeric(d[c], errors="coerce").values.astype(np.float32)
        X_parts.append(Xp); del d; gc.collect()
        print("loaded", day, flush=True)
    ts = pd.Series(np.concatenate(ts_parts)); y = np.concatenate(y_parts)
    labels = np.concatenate(lab_parts); day = np.concatenate(day_parts)
    fpf = {k: np.concatenate(v) for k, v in fp_raw.items()}
    X = np.concatenate(X_parts); del X_parts; gc.collect()
    ok = ts.notna().values
    ts = ts[ok].reset_index(drop=True); y, labels, day, X = y[ok], labels[ok], day[ok], X[ok]
    fpf = {k: v[ok] for k, v in fpf.items()}
    fp_df = pd.DataFrame({"proto": fpf["proto"], "dport": fpf["dport"],
        "a": np.digitize(fpf["fplm"], [0,60,100,200,500,1000,1400]),
        "b": np.digitize(fpf["dur"], [1000,10000,100000,1000000,10000000,100000000]),
        "c": np.digitize(fpf["tfp"], [1,2,5,10,50,100,1000])})
    fp, _ = pd.factorize(pd.MultiIndex.from_frame(fp_df))
    basis = ts.values.astype("datetime64[s]").astype(float)
    return X, y, labels, day, fp.astype(np.int64), basis

def cap_stratified(idx, y, cap=500000, seed=42):
    rng = np.random.default_rng(seed); keep = []
    for cls in (0, 1):
        pool = idx[y[idx] == cls]
        keep.append(rng.choice(pool, size=int(len(pool)*cap/len(idx)), replace=False))
    return np.sort(np.concatenate(keep))

def run_ids():
    X, y, labels, day, fp, basis = load_ids()
    idx = np.arange(len(y))
    pool = idx[day <= 1]
    train = cap_stratified(pool, y)
    calib_pool = np.setdiff1d(pool, train)
    prob = stratified_sample(calib_pool, labels, 200000, 123)
    tau_idx = np.setdiff1d(calib_pool, prob)
    tau_idx = tau_idx[np.argsort(basis[tau_idx], kind="stable")]
    test = idx[day >= 2]; test = test[np.argsort(basis[test], kind="stable")]
    meta = {"train_n": int(len(train)), "calib_pool_n": int(len(calib_pool)),
            "prob_n": int(len(prob)), "tau_stream_n": int(len(tau_idx)),
            "test_n": int(len(test)),
            "train_labels": label_counts(labels[train]),
            "prob_labels": label_counts(labels[prob]),
            "tau_labels": label_counts(labels[tau_idx]),
            "test_labels": label_counts(labels[test])}
    print(meta, flush=True)
    run_dataset("ids2018", X, y, labels, fp,
                {"train": train, "prob": prob, "tau": tau_idx, "test": test},
                basis, 300.0, [42, 3, 5], [0.6, 0.8], meta)

# ---------------- CICIoMT2024 ----------------
def run_cic():
    import run_ciciomt_disjoint as cic
    df = pd.read_csv(cic.DATA, low_memory=False)
    y = (df["label"] != "Benign").astype(np.int8).values
    labels = df["label"].astype(str).values
    source = df["source_file"].astype(str).values
    feat = [c for c in df.columns if c not in ("label", "source_file")]
    X = df[feat].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
    proto_c = cic.dominant_codes(df, cic.PROTOCOLS); svc_c = cic.dominant_codes(df, cic.SERVICES)
    fp_tuple = pd.DataFrame({"a": proto_c, "b": svc_c,
        "c": np.digitize(df["Duration"].fillna(0).values, cic.DUR_EDGES),
        "d": np.digitize(df["AVG"].fillna(0).values, cic.AVG_EDGES),
        "e": np.digitize(df["Number"].fillna(0).values, cic.NUM_EDGES)})
    fp, _ = pd.factorize(pd.MultiIndex.from_frame(fp_tuple)); fp = fp.astype(np.int64)
    # original test fold
    test_sources = set()
    for lab in sorted(set(labels.tolist())):
        if lab == "Benign": continue
        files = sorted(set(source[labels == lab].tolist()))
        if len(files) == 1: test_sources.add(files[0])
        else:
            for i, f in enumerate(files):
                if i % 3 == 2: test_sources.add(f)
    benign_idx = np.where(labels == "Benign")[0]
    benign_test = set(benign_idx[len(benign_idx)//2:].tolist())
    test = np.array([i for i in range(len(df)) if source[i] in test_sources or i in benign_test])
    orig_train = np.setdiff1d(np.arange(len(df)), test)
    # calibration holdout from original training side
    calib_sources = set()
    for lab in sorted(set(labels.tolist())):
        if lab == "Benign": continue
        train_files = sorted(set(source[(labels == lab)].tolist()) - test_sources)
        for i, f in enumerate(train_files):
            if i % 3 == 1: calib_sources.add(f)
    benign_train_block = benign_idx[:len(benign_idx)//2]
    calib_benign = set(benign_train_block[15000:20000].tolist())
    calib_pool = np.array([i for i in orig_train
                           if source[i] in calib_sources or i in calib_benign])
    train = np.setdiff1d(orig_train, calib_pool)
    prob = stratified_sample(calib_pool, labels, 20000, 123)
    tau_idx = np.sort(np.setdiff1d(calib_pool, prob))  # file order
    test = np.sort(test); train = np.sort(train)
    basis = np.arange(len(df), dtype=float)
    # replay basis must be position within stream; handled by caller offset:
    # use stream-local basis via basis array redefined per split in run_dataset?
    # Instead pass basis=arange and note tau/test indices sorted ascending, so
    # basis differences equal original file-order gaps, TTL in flow units
    # approximated on original positions. To match manuscript (stream-local),
    # remap: build basis2 where tau/test positions are local ranks.
    basis2 = basis.copy()
    basis2[tau_idx] = np.arange(len(tau_idx), dtype=float)
    basis2[test] = np.arange(len(test), dtype=float)
    meta = {"orig_train_n": int(len(orig_train)), "train_n": int(len(train)),
            "calib_pool_n": int(len(calib_pool)), "prob_n": int(len(prob)),
            "tau_stream_n": int(len(tau_idx)), "test_n": int(len(test)),
            "calib_sources": sorted(calib_sources),
            "train_labels": label_counts(labels[train]),
            "prob_labels": label_counts(labels[prob]),
            "tau_labels": label_counts(labels[tau_idx]),
            "test_labels": label_counts(labels[test])}
    print(meta, flush=True)
    run_dataset("ciciomt2024", X, y, labels, fp,
                {"train": train, "prob": prob, "tau": tau_idx, "test": test},
                basis2, 1000.0, [42, 3, 5, 10, 11], [0.9], meta)

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "ids": run_ids()
    elif which == "cic": run_cic()
    else: raise SystemExit("ids|cic")
