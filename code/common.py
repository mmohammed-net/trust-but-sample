"""Shared framework for Trust-but-Sample experiments.

Fingerprint = SHA-256 of a tuple of stable flow features (no label-derived
features). Replay = sequential pass over flows with a trust cache:
  miss/expired -> inspect (precomputed RF prediction as DPI proxy);
                  predicted-benign flows insert fingerprint with TTL.
  hit          -> skip, except with probability p (seeded RNG) the flow is
                  sampled for re-validation inspection.
Attack flows that hit the cache and are not sampled (or are sampled but the
RF misses them) count as missed detections.
"""
import hashlib
import time

import numpy as np
import pandas as pd


def sha256_fp(values) -> str:
    s = "|".join(str(v) for v in values)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def bucket(x, edges):
    """Discretize numeric value into bucket index by edges (np.digitize)."""
    return int(np.digitize(x, edges))


def replay(fp_codes, expiry_basis, ttl, rf_pred, y_true, p, seed,
           warmup_end=None):
    """Sequential trust-cache replay.

    fp_codes: int array of fingerprint codes (factorized).
    expiry_basis: float array; flow i expires entries with expiry <= basis[i].
                  For timestamped data basis = epoch seconds; for
                  flow-count windows basis = flow index.
    ttl: expiry increment in basis units.
    rf_pred: 0/1 RF prediction per flow (1 = attack) used when inspected.
    y_true: 0/1 ground truth (1 = attack).
    p: sampling probability on cache hits.
    Returns dict of counters + per-class attack-hit counts.
    """
    rng = np.random.default_rng(seed)
    n = len(fp_codes)
    rand = rng.random(n) if p > 0 else None
    cache = {}  # fp_code -> expiry
    n_skip = 0
    n_inspect = 0
    n_sampled = 0
    attacks_total = int(y_true.sum())
    attacks_detected = 0
    attacks_missed_cache = 0
    benign_total = n - attacks_total
    benign_skipped = 0
    class_attack_hits = {}   # fp_code -> M (attack flows hitting cache)
    class_attack_caught = {}  # fp_code -> sampled & RF-detected attacks
    for i in range(n):
        fp = int(fp_codes[i])
        exp = cache.get(fp)
        now = expiry_basis[i]
        if exp is not None and exp > now:
            # cache hit
            if p > 0 and rand[i] < p:
                n_sampled += 1
                n_inspect += 1
                if y_true[i] == 1:
                    class_attack_hits[fp] = class_attack_hits.get(fp, 0) + 1
                    if rf_pred[i] == 1:
                        attacks_detected += 1
                        class_attack_caught[fp] = \
                            class_attack_caught.get(fp, 0) + 1
                    else:
                        attacks_missed_cache += 1
                # sampled benign: no insert change (already trusted)
            else:
                n_skip += 1
                if y_true[i] == 1:
                    class_attack_hits[fp] = class_attack_hits.get(fp, 0) + 1
                    attacks_missed_cache += 1
                else:
                    benign_skipped += 1
        else:
            # miss or expired -> inspect
            n_inspect += 1
            if rf_pred[i] == 0:
                cache[fp] = now + ttl
                if y_true[i] == 1:
                    attacks_missed_cache += 0  # RF miss, not a cache miss
            else:
                if y_true[i] == 1:
                    attacks_detected += 1
    return {
        "n_flows": n,
        "n_skip": n_skip,
        "n_inspect": n_inspect,
        "n_sampled": n_sampled,
        "skip_rate": n_skip / n,
        "inspected_fraction": n_inspect / n,
        "attacks_total": attacks_total,
        "attacks_detected": attacks_detected,
        "attack_recall": attacks_detected / attacks_total if attacks_total else None,
        "attacks_missed_cache": attacks_missed_cache,
        "benign_total": benign_total,
        "benign_skip_rate": benign_skipped / benign_total if benign_total else None,
        "class_attack_hits": class_attack_hits,
        "class_attack_caught": class_attack_caught,
    }


def time_fingerprint_lookup(fp_strings, n_sample=10000, seed=42):
    """Wall-clock seconds per 10k flows for SHA-256 fingerprint + dict lookup."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(fp_strings), size=min(n_sample, len(fp_strings)),
                     replace=False)
    sample = [fp_strings[i] for i in idx]
    cache = {}
    t0 = time.perf_counter()
    for s in sample:
        h = hashlib.sha256(s.encode()).hexdigest()[:16]
        _ = cache.get(h)
        cache[h] = 1
    dt = time.perf_counter() - t0
    return dt * (10000 / len(sample))


def time_rf_inference(model, X, n_sample=10000, seed=42):
    """Wall-clock seconds per 10k flows for RF inference."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
    t0 = time.perf_counter()
    model.predict(Xs)
    dt = time.perf_counter() - t0
    return dt * (10000 / len(Xs))
