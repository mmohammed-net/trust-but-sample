"""Corroboration / FN-resistant insertion experiment, 2026-12-19.
Same folds/protocol as reserve round: IDS2018 train Feb14+15 -> test Feb16+28
TTL300s p=0.02; CICIoMT2024 attack-file-disjoint TTL1000 flows p=0.02.
Variants: cumulative-k, consecutive-k (attack verdict resets count),
high-confidence-only (RF benign proba >= tau), combos.
Insert when qualifying benign observations reach k; count resets on
insertion/expiry so trust must be re-earned after TTL.
"""
import os, json, time, sys, gc
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fresh import metrics_for_hit, per_family, cap_stratified, label_counts
import run_ids2018_disjoint as ids
import run_ciciomt_disjoint as cic

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = [
    ("baseline_k1", 1, "cum", 0.0),
    ("cum_k2", 2, "cum", 0.0), ("cum_k3", 3, "cum", 0.0),
    ("cum_k5", 5, "cum", 0.0), ("cum_k10", 10, "cum", 0.0),
    ("consec_k2", 2, "consec", 0.0), ("consec_k3", 3, "consec", 0.0),
    ("consec_k5", 5, "consec", 0.0), ("consec_k10", 10, "consec", 0.0),
    ("conf90_k1", 1, "cum", 0.90), ("conf99_k1", 1, "cum", 0.99),
    ("consec_k3_conf90", 3, "consec", 0.90),
    ("consec_k5_conf90", 5, "consec", 0.90),
]

def variant_hit(fp_codes, basis, ttl, pred, benign_proba, y, k, mode, tau):
    expiry = {}; count = {}
    hit = np.zeros(len(fp_codes), dtype=bool)
    ins_total = ins_fn = ins_benign = 0
    fps = fp_codes.tolist(); bas = basis.tolist(); pr = pred.tolist()
    bp = benign_proba.tolist(); yy = y.tolist()
    for i in range(len(fps)):
        fp = fps[i]; now = bas[i]; exp = expiry.get(fp)
        if exp is not None and exp > now:
            hit[i] = True
            continue
        if exp is not None:  # expired: re-earn
            del expiry[fp]; count[fp] = 0
        if pr[i] == 1:
            if mode == "consec":
                count[fp] = 0
        elif bp[i] >= tau:
            c = count.get(fp, 0) + 1
            if c >= k:
                expiry[fp] = now + ttl; count[fp] = 0
                ins_total += 1
                if yy[i] == 1: ins_fn += 1
                else: ins_benign += 1
            else:
                count[fp] = c
        # benign below tau: no count, no reset
    return hit, {"insertions_total": ins_total, "insertions_fn_attack": ins_fn,
                 "insertions_benign": ins_benign,
                 "distinct_trusted_fingerprints_at_end": len(expiry)}

def train_proba(X, y, tr_idx, te_idx):
    from sklearn.ensemble import RandomForestClassifier
    med = np.nanmedian(X[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    def prep(idx):
        A = X[idx].copy(); bad = ~np.isfinite(A)
        if bad.any():
            r, c = np.where(bad); A[r, c] = med[c]
        return A
    Xtr = prep(tr_idx); Xte = prep(te_idx)
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(Xtr, y[tr_idx]); del Xtr; gc.collect()
    proba = rf.predict_proba(Xte)
    classes = list(rf.classes_)
    benign_proba = proba[:, classes.index(0)].astype(np.float64)
    pred = (proba[:, classes.index(1)] >= 0.5).astype(np.int8) if 1 in classes else np.zeros(len(te_idx), np.int8)
    # match sklearn predict tie behavior approx: argmax
    pred = rf.classes_[np.argmax(proba, axis=1)].astype(np.int8)
    del Xte, rf; gc.collect()
    return pred, benign_proba

def metrics_analytic(hit, y, pred, labels, p=0.02):
    atk=y==1; ben=~atk
    base=float(pred[atk].mean())
    # expected over sampling draw: hit flows inspected w.p. p
    detected_exp = float((atk & (pred==1) & ~hit).sum() + p*(atk & (pred==1) & hit).sum())
    recall = detected_exp/atk.sum()
    fam={}
    for lab in sorted(set(labels.tolist())):
        m=labels==lab; is_atk=bool((y[m]==1).all())
        if is_atk:
            br=float(pred[m].mean())
            cr=float(((pred[m]==1)&~hit[m]).sum()+p*((pred[m]==1)&hit[m]).sum())/m.sum()
        else:
            br=None; cr=None
        fam[str(lab)]={"n":int(m.sum()),"baseline_recall":br,"cache_recall_expected":cr,
            "recall_loss_points":(100*(br-cr) if is_atk else None),
            "hit_rate":float(hit[m].mean()),"skip_rate_expected":float((1-p)*hit[m].mean())}
    return {"baseline_attack_recall":base,"mean":{
        "skip_rate":float((1-p)*hit.mean()),"benign_skip_rate":float((1-p)*hit[ben].mean()),
        "attack_skip_rate":float((1-p)*hit[atk].mean()),"hit_rate":float(hit.mean()),
        "attack_recall":float(recall),"recall_loss_vs_baseline":float(base-recall)},
        "per_family":fam,"sampling":"analytic expectation over p (seed SD in reserve <=1.6e-4)"}

def run_variants(name, fp, basis, ttl, pred, bp, y, labels):
    out = {}
    base_fn = None
    for vname, k, mode, tau in VARIANTS:
        hit, ins = variant_hit(fp, basis, ttl, pred, bp, y, k, mode, tau)
        cell = metrics_analytic(hit, y, pred, labels, 0.02)
        cell["insertions"] = ins
        cell["variant"] = {"k": k, "mode": mode, "tau_benign_proba": tau, "ttl": ttl, "p": 0.02}
        if base_fn is None: base_fn = ins["insertions_fn_attack"]
        cell["fn_insertions_prevented_vs_baseline"] = base_fn - ins["insertions_fn_attack"]
        out[vname] = cell
        m = cell["mean"]
        print(name, vname, "skip", round(m["skip_rate"],4), "bskip", round(m["benign_skip_rate"],4),
              "recall", round(m["attack_recall"],4), "loss_pt", round(100*m["recall_loss_vs_baseline"],2),
              "ins", ins["insertions_total"], "fn_ins", ins["insertions_fn_attack"], flush=True)
    return out

def main():
    t0 = time.time(); results = {"generated": "2026-12-19 corroboration experiment",
        "protocol": "Same folds/TTL/p/seeds as reserve round; RF 300 trees seed42 train-only median; benign proba from same RF.",
        "datasets": {}}
    # IDS2018 primary fold
    ts, y, labels, day, X, feat, fp_codes, file_rows = ids.load()
    ts_sec = ts.values.astype("datetime64[s]").astype(float)
    idx = np.arange(len(y))
    tr_pool, te = idx[day <= 1], idx[day >= 2]
    tr_idx, capped = cap_stratified(tr_pool, y, 500000, 42)
    te = te[np.argsort(ts_sec[te], kind="stable")]
    cachef=os.path.join(HERE,"corrob_ids_pred_cache.npz")
    if os.path.exists(cachef):
        z=np.load(cachef); pred, bp = z["pred"], z["bp"]
        assert len(pred)==len(te)
    else:
        pred, bp = train_proba(X, y, tr_idx, te)
        np.savez_compressed(cachef, pred=pred, bp=bp)
    del X; gc.collect()
    results["datasets"]["ids2018_day_disjoint_ttl300"] = {
        "fold": "train Feb14+15 cap500k -> test Feb16+28 ts order", "n_test": int(len(te)),
        "test_label_counts": label_counts(labels[te]),
        "variants": run_variants("IDS2018", fp_codes[te], ts_sec[te], 300.0, pred, bp, y[te], labels[te])}
    # also TTL3600 sensitivity, variants subset via full set (cheap replay)
    results["datasets"]["ids2018_day_disjoint_ttl3600"] = {
        "fold": "same, TTL3600 sensitivity", "n_test": int(len(te)),
        "variants": run_variants("IDS2018-3600", fp_codes[te], ts_sec[te], 3600.0, pred, bp, y[te], labels[te])}
    del ts, y, labels, day, fp_codes, pred, bp; gc.collect()
    # CICIoMT2024 attack-file-disjoint fold (replicate construction)
    df = pd.read_csv(cic.DATA, low_memory=False)
    y2 = (df["label"] != "Benign").astype(np.int8).values
    labels2 = df["label"].astype(str).values; source = df["source_file"].astype(str).values
    feat_cols = [c for c in df.columns if c not in ("label", "source_file")]
    X2 = df[feat_cols].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
    proto_c = cic.dominant_codes(df, cic.PROTOCOLS); svc_c = cic.dominant_codes(df, cic.SERVICES)
    fp_tuple = pd.DataFrame({"a": proto_c, "b": svc_c,
        "c": np.digitize(df["Duration"].fillna(0).values, cic.DUR_EDGES),
        "d": np.digitize(df["AVG"].fillna(0).values, cic.AVG_EDGES),
        "e": np.digitize(df["Number"].fillna(0).values, cic.NUM_EDGES)})
    fp2, _ = pd.factorize(pd.MultiIndex.from_frame(fp_tuple)); fp2 = fp2.astype(np.int64)
    test_sources = set()
    for lab in sorted(set(labels2.tolist())):
        if lab == "Benign": continue
        files = sorted(set(source[labels2 == lab].tolist()))
        if len(files) == 1: test_sources.add(files[0])
        else:
            for i, f in enumerate(files):
                if i % 3 == 2: test_sources.add(f)
    benign_idx = np.where(labels2 == "Benign")[0]
    benign_test = set(benign_idx[len(benign_idx)//2:].tolist())
    te2 = np.array([i for i in range(len(df)) if source[i] in test_sources or i in benign_test])
    te2_set = set(te2.tolist())
    tr2 = np.array([i for i in range(len(df)) if i not in te2_set])
    tr2 = np.sort(tr2); te2 = np.sort(te2)
    cachef2=os.path.join(HERE,"corrob_cic_pred_cache.npz")
    if os.path.exists(cachef2):
        z=np.load(cachef2); pred2, bp2 = z["pred"], z["bp"]
        assert len(pred2)==len(te2)
    else:
        pred2, bp2 = train_proba(X2, y2, tr2, te2)
        np.savez_compressed(cachef2, pred=pred2, bp=bp2)
    basis2 = np.arange(len(te2), dtype=float)
    results["datasets"]["ciciomt_attack_file_disjoint_ttl1000"] = {
        "fold": "attack source-file disjoint, benign second half, file order", "n_test": int(len(te2)),
        "test_label_counts": label_counts(labels2[te2]),
        "variants": run_variants("CICIoMT", fp2[te2], basis2, 1000.0, pred2, bp2, y2[te2], labels2[te2])}
    results["datasets"]["ciciomt_attack_file_disjoint_ttl100"] = {
        "fold": "same, TTL100 sensitivity", "n_test": int(len(te2)),
        "variants": run_variants("CICIoMT-100", fp2[te2], basis2, 100.0, pred2, bp2, y2[te2], labels2[te2])}
    results["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "corroboration_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("wrote corroboration_results.json", results["runtime_seconds"])

if __name__ == "__main__":
    main()
