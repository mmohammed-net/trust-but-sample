"""Fresh implementation for Computer Networks reserve experiments.

Replay semantics matched to manuscript protocol (read as plain text from
prior code): miss/expired -> inspect; predicted-benign miss inserts with
expiry basis+TTL; hit (expiry > basis) -> skip unless sampled at rate p;
sampled hits do not refresh/insert. Cache evolution is therefore
independent of p and seed, so hit mask is computed once per TTL and
sampling applied per seed. This is mathematically identical to the
sequential per-seed replay.
"""
import numpy as np

SEEDS = [42, 3, 5, 10]

def hit_mask(fp_codes, basis, ttl, pred, cache_init=None):
    """Return (hit bool array, final cache dict). pred: 1=attack verdict."""
    cache = dict(cache_init) if cache_init else {}
    hit = np.zeros(len(fp_codes), dtype=bool)
    fps = fp_codes.tolist(); bas = basis.tolist(); pr = pred.tolist()
    for i in range(len(fps)):
        fp = fps[i]; exp = cache.get(fp); now = bas[i]
        if exp is not None and exp > now:
            hit[i] = True
        elif pr[i] == 0:
            cache[fp] = now + ttl
    return hit, cache

def metrics_for_hit(hit, y, pred, p, seeds=SEEDS):
    """Aggregate + per-seed metrics given deterministic hit mask."""
    y = np.asarray(y); pred = np.asarray(pred)
    atk = y == 1; ben = ~atk
    base_recall = float(pred[atk].mean()) if atk.any() else None
    base_fpr = float(pred[ben].mean()) if ben.any() else None
    per_seed = []
    for s in seeds:
        if p > 0:
            rng = np.random.default_rng(s)
            rand = rng.random(len(y))
            sampled = hit & (rand < p)
        else:
            sampled = np.zeros(len(y), dtype=bool)
        skip = hit & ~sampled
        inspected = ~skip
        detected = atk & inspected & (pred == 1)
        recall = float(detected.sum() / atk.sum()) if atk.any() else None
        per_seed.append({
            "seed": s,
            "skip_rate": float(skip.mean()),
            "benign_skip_rate": float(skip[ben].mean()) if ben.any() else None,
            "attack_skip_rate": float(skip[atk].mean()) if atk.any() else None,
            "hit_rate": float(hit.mean()),
            "benign_hit_rate": float(hit[ben].mean()) if ben.any() else None,
            "attack_hit_rate": float(hit[atk].mean()) if atk.any() else None,
            "attack_recall": recall,
            "recall_loss_vs_baseline": (base_recall - recall) if recall is not None else None,
            "n_skip": int(skip.sum()), "n_sampled_hits": int(sampled.sum()),
            "attacks_detected": int(detected.sum()),
            "cache_fpr_inspected_benign_flagged_rate": float((inspected & ben & (pred == 1)).sum() / ben.sum()) if ben.any() else None,
        })
    agg = {}
    for k in per_seed[0]:
        if k == "seed":
            continue
        vals = [r[k] for r in per_seed if r[k] is not None]
        agg[k] = float(np.mean(vals)) if vals else None
        agg[k + "_std"] = float(np.std(vals)) if vals else None
    return {"baseline_attack_recall": base_recall, "baseline_fpr": base_fpr,
            "baseline_accuracy": float((pred == y).mean()),
            "n": int(len(y)), "n_attack": int(atk.sum()), "n_benign": int(ben.sum()),
            "attack_prevalence": float(atk.mean()),
            "mean": agg, "per_seed": per_seed}

def per_family(hit, y, pred, labels, p, seeds=SEEDS):
    """labels: array of str. Per label n, baseline recall, cache recall, loss, hit."""
    y = np.asarray(y); pred = np.asarray(pred); labels = np.asarray(labels)
    # sampled masks per seed
    sampled_list = []
    for s in seeds:
        if p > 0:
            rng = np.random.default_rng(s)
            sampled_list.append(hit & (rng.random(len(y)) < p))
        else:
            sampled_list.append(np.zeros(len(y), dtype=bool))
    out = {}
    for lab in sorted(set(labels.tolist())):
        m = labels == lab
        is_atk = bool((y[m] == 1).all()) if m.any() else False
        is_ben = bool((y[m] == 0).all()) if m.any() else False
        base_recall = float(pred[m].mean()) if is_atk else None
        cache_recalls, skip_rates = [], []
        for sampled in sampled_list:
            skip = hit & ~sampled
            skip_rates.append(float(skip[m].mean()))
            if is_atk:
                cache_recalls.append(float((~skip[m] & (pred[m] == 1)).mean()))
        out[str(lab)] = {
            "n": int(m.sum()),
            "kind": "attack" if is_atk else ("benign" if is_ben else "mixed"),
            "baseline_recall": base_recall,
            "baseline_pred_attack_rate": float(pred[m].mean()),
            "cache_recall_mean": float(np.mean(cache_recalls)) if cache_recalls else None,
            "cache_recall_std": float(np.std(cache_recalls)) if cache_recalls else None,
            "recall_loss_points_mean": (100 * (base_recall - float(np.mean(cache_recalls)))) if cache_recalls else None,
            "hit_rate": float(hit[m].mean()),
            "skip_rate_mean": float(np.mean(skip_rates)),
            "attacks_missed_by_cache_mean": float(np.mean([float((hit[m] & ~s[m] & (pred[m] == 1)).sum()) for s in sampled_list])) if is_atk else None,
        }
    return out

def cap_stratified(idx, y, cap=500000, seed=42):
    """Original cap rule: proportional per binary class, rng seed 42."""
    idx = np.asarray(idx)
    if len(idx) <= cap:
        return np.sort(idx), False
    rng = np.random.default_rng(seed)
    keep = []
    for cls in (0, 1):
        pool = idx[y[idx] == cls]
        frac = cap / len(idx)
        keep.append(rng.choice(pool, size=int(len(pool) * frac), replace=False))
    return np.sort(np.concatenate(keep)), True

def train_rf_predict(X, y, tr_idx, te_idx, median_scope="train"):
    """RF 300 trees seed 42; median imputation. X float32 ndarray (modified copy slices)."""
    from sklearn.ensemble import RandomForestClassifier
    import gc, time
    t0 = time.time()
    if median_scope == "train":
        med = np.nanmedian(X[tr_idx], axis=0)
    elif median_scope == "all":
        med = np.nanmedian(X, axis=0)
    else:
        raise ValueError(median_scope)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    def prep(idx):
        A = X[idx].copy()
        bad = ~np.isfinite(A)
        if bad.any():
            rows, cols = np.where(bad)
            A[rows, cols] = med[cols]
        return A
    Xtr = prep(tr_idx); Xte = prep(te_idx)
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(Xtr, y[tr_idx])
    del Xtr; gc.collect()
    pred = rf.predict(Xte).astype(np.int8)
    del Xte, rf; gc.collect()
    return pred, {"rf_seconds_fit_predict": time.time() - t0, "median_scope": median_scope,
                  "n_train_used": int(len(tr_idx)), "n_test": int(len(te_idx))}

def label_counts(labels):
    vals, counts = np.unique(np.asarray(labels), return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, counts)}
