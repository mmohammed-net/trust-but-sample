"""Referee-fix experiments, 2026-12-29. No retraining in this script.

Cells (all p=0.02 audit sampling unless noted):
  A. IDS2018 day-disjoint (train Feb14+15 -> test Feb16+28), TTL 300 s.
     Preds: comnet2026/corrob_ids_pred_cache.npz (RF300 seed42);
     stream: comnet2026/calib_ids2018_test_stream.npz.
  B. IDS2018 original stratified 30/70, TTL 300 s and 3600 s.
     Preds/stream/durations: ids2018_stratified_stream_pred_dur.npz built by
     build_stratified_cache.py (the only retrain; no cache existed).
  C. CICIoMT2024 attack-file-disjoint, TTL 1000 flows (100 sensitivity).
     Preds: comnet2026/corrob_cic_pred_cache.npz; stream arrays from
     comnet2026/calib_ciciomt2024_test_stream.npz (same test fold/order;
     verified by reproducing the known baseline cell).

Experiments:
  1. Origin attribution of incremental loss: every cache entry remembers
     whether the inserting flow was truly benign (y=0, predicted benign:
     "benign entry" / collision) or a false negative (y=1, predicted benign:
     "FN entry" / self-poisoning). Incremental loss = attack flows the
     full-inspection baseline detects (y=1, pred=1) that the cache skips;
     expected count over the sampling draw is (1-p) x victim hits, split by
     entry origin. Accounting attribution under the realized cache evolution
     (not a counterfactual); oracle insertion-blocking ablations are reported
     separately as counterfactuals.
  2. Eviction-on-malicious-sampled-hit: a sampled cache hit whose inspector
     verdict is malicious (pred=1) evicts the entry immediately; sampled
     benign verdicts do not refresh (baseline semantics otherwise). Sampling
     now affects cache evolution, so this is Monte Carlo over 20 sampling
     seeds (first four = prior protocol seeds 42/3/5/10), common random
     numbers with the realized baseline. Eviction is verdict-based: a benign
     flow falsely flagged on a sampled hit also evicts.
  3. Delayed insertion (IDS2018 A+B): a predicted-benign miss inserts only at
     flow end + delay, delay in {0,1,10,60} s, flow end = start timestamp +
     Flow Duration (microseconds). Primary: TTL runs from insertion
     (expiry = visible + TTL). Sensitivity: TTL anchored at flow start
     (expiry = start + TTL; writes already expired at visibility are dropped,
     other writes overwrite at visibility time). Compared against the current
     instant-at-flow-start insertion. Sampling analytic (no eviction here, so
     sampling does not affect evolution). Pending insertions are applied in
     visibility-time order before each flow; a flow hits iff a visible entry
     has expiry > flow start. Sensitivity: coalesce_pending suppresses duplicate pending insertions for
     a fingerprint already awaiting visibility (primary model lets every
     predicted-benign miss schedule a write). The fingerprint itself is still assumed known
     at flow start (optimistic; see report caveats).

Baseline replay semantics match common_fresh.hit_mask: miss/expired ->
inspect; predicted-benign miss inserts expiry basis+TTL; hit (expiry > basis)
skips unless sampled; sampled hits do not refresh/insert.
"""
import os, json, time, heapq
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMNET = os.path.join(os.path.dirname(HERE), "comnet2026")
P = 0.02
SEEDS = [42, 3, 5, 10] + list(range(100, 116))   # 20 seeds; first 4 = prior protocol
DELAYS = [0.0, 1.0, 10.0, 60.0]


# ---------------------------------------------------------------- replay core
def origin_replay(fp, basis, ttl, pred, y, lab_codes, block_origin=None):
    """Baseline replay tracking entry origin. block_origin: 0/1 oracle ablation
    (never insert entries whose inserting flow has that true label)."""
    cache = {}
    hit = np.zeros(len(fp), dtype=bool)
    org = np.full(len(fp), -1, dtype=np.int8)       # entry origin y for hits
    org_lab = np.full(len(fp), -1, dtype=np.int16)  # entry origin family code
    ins = [0, 0]
    for i, (f, now, pr, yy, lc) in enumerate(
            zip(fp.tolist(), basis.tolist(), pred.tolist(), y.tolist(),
                lab_codes.tolist())):
        e = cache.get(f)
        if e is not None and e[0] > now:
            hit[i] = True; org[i] = e[1]; org_lab[i] = e[2]
        elif pr == 0 and yy != block_origin:
            cache[f] = (now + ttl, yy, lc); ins[yy] += 1
    return hit, org, org_lab, {"insertions_benign_origin": ins[0],
                               "insertions_fn_origin": ins[1],
                               "insertions_total": ins[0] + ins[1]}


def analytic_metrics(hit, org, org_lab, pred, y, lab_codes, lab_names, p=P):
    atk, ben = y == 1, y == 0
    base = float(pred[atk].mean())
    det = float(((pred == 1) & atk & ~hit).sum() + p * ((pred == 1) & atk & hit).sum())
    recall = det / atk.sum()
    vic = atk & (pred == 1) & hit                    # victim hits (pre-sampling)
    vic_ben, vic_fn = int((vic & (org == 0)).sum()), int((vic & (org == 1)).sum())
    loss_pt = 100 * (base - recall)
    out = {
        "n": int(len(y)), "n_attack": int(atk.sum()), "n_benign": int(ben.sum()),
        "baseline_recall": base, "cache_recall_expected": float(recall),
        "loss_pt_expected": float(loss_pt),
        "skip_rate_expected": float((1 - p) * hit.mean()),
        "benign_skip_rate_expected": float((1 - p) * hit[ben].mean()),
        "attack_skip_rate_expected": float((1 - p) * hit[atk].mean()),
        "hit_rate": float(hit.mean()),
        "origin_attribution": {
            "victim_hits_total": int(vic.sum()),
            "victim_hits_benign_entry": vic_ben,
            "victim_hits_fn_entry": vic_fn,
            "expected_missed_detections_total": float((1 - p) * vic.sum()),
            "expected_missed_benign_entry": float((1 - p) * vic_ben),
            "expected_missed_fn_entry": float((1 - p) * vic_fn),
            "loss_pt_benign_entry": float(100 * (1 - p) * vic_ben / atk.sum()),
            "loss_pt_fn_entry": float(100 * (1 - p) * vic_fn / atk.sum()),
            "share_benign_entry": float(vic_ben / vic.sum()) if vic.sum() else None,
            "share_fn_entry": float(vic_fn / vic.sum()) if vic.sum() else None,
            "attack_hits_benign_entry": int((atk & hit & (org == 0)).sum()),
            "attack_hits_fn_entry": int((atk & hit & (org == 1)).sum()),
            "benign_hits_benign_entry": int((ben & hit & (org == 0)).sum()),
            "benign_hits_fn_entry": int((ben & hit & (org == 1)).sum()),
            "victim_loss_by_origin_family": {
                str(lab_names[c]): int((vic & (org_lab == c)).sum())
                for c in sorted(set(org_lab[vic].tolist())) if c >= 0},
        },
        "per_family": {},
    }
    for c, name in enumerate(lab_names):
        m = lab_codes == c
        if not m.any():
            continue
        fam = {"n": int(m.sum()), "hit_rate": float(hit[m].mean()),
               "skip_rate_expected": float((1 - p) * hit[m].mean())}
        if (y[m] == 1).all():
            br = float(pred[m].mean())
            cr = float(((pred[m] == 1) & ~hit[m]).sum()
                       + p * ((pred[m] == 1) & hit[m]).sum()) / m.sum()
            v = vic & m
            fam.update({"baseline_recall": br, "cache_recall_expected": cr,
                        "loss_pt_expected": float(100 * (br - cr)),
                        "loss_pt_benign_entry": float(100 * (1 - p) * (v & (org == 0)).sum() / m.sum()),
                        "loss_pt_fn_entry": float(100 * (1 - p) * (v & (org == 1)).sum() / m.sum()),
                        "victim_hits": int(v.sum())})
        out["per_family"][str(name)] = fam
    return out


def eviction_replay(fp, basis, ttl, pred, y, lab_codes, n_lab, rand, p=P):
    """One Monte Carlo seed. rand: per-flow U[0,1) draws (common random numbers)."""
    cache = {}
    n = len(fp)
    skip = benign_skip = detected = sampled_hits = 0
    evictions = evict_attack_tp = evict_benign_fp = 0
    evict_benign_entry = evict_fn_entry = 0
    ins = [0, 0]
    vic_skip_benign_entry = vic_skip_fn_entry = 0
    det_by_lab = [0] * n_lab
    for f, now, pr, yy, lc, r in zip(fp.tolist(), basis.tolist(), pred.tolist(),
                                     y.tolist(), lab_codes.tolist(), rand):
        e = cache.get(f)
        if e is not None and e[0] > now:             # hit
            if r < p:                                # sampled -> inspect
                sampled_hits += 1
                if pr == 1:                          # malicious verdict -> evict
                    evictions += 1
                    if yy == 1: evict_attack_tp += 1
                    else: evict_benign_fp += 1
                    if e[1] == 0: evict_benign_entry += 1
                    else: evict_fn_entry += 1
                    del cache[f]
                if yy == 1 and pr == 1:
                    detected += 1; det_by_lab[lc] += 1
            else:                                    # skip
                skip += 1
                if yy == 0:
                    benign_skip += 1
                elif pr == 1:
                    if e[1] == 0: vic_skip_benign_entry += 1
                    else: vic_skip_fn_entry += 1
        else:                                        # miss / expired -> inspect
            if pr == 0:
                cache[f] = (now + ttl, yy); ins[yy] += 1
            if yy == 1 and pr == 1:
                detected += 1; det_by_lab[lc] += 1
    atk, ben = int((y == 1).sum()), int((y == 0).sum())
    base = float(pred[y == 1].mean())
    recall = detected / atk
    return {"skip_rate": skip / n, "benign_skip_rate": benign_skip / ben,
            "attack_recall": recall, "loss_pt": 100 * (base - recall),
            "baseline_recall": base, "detected": detected,
            "sampled_hits": sampled_hits, "evictions": evictions,
            "evictions_on_attack_tp": evict_attack_tp,
            "evictions_on_benign_fp": evict_benign_fp,
            "evictions_benign_entry": evict_benign_entry,
            "evictions_fn_entry": evict_fn_entry,
            "insertions_benign_origin": ins[0], "insertions_fn_origin": ins[1],
            "victim_skips_benign_entry": vic_skip_benign_entry,
            "victim_skips_fn_entry": vic_skip_fn_entry,
            "detected_by_lab": det_by_lab}


def baseline_realized(hit, org, pred, y, lab_codes, n_lab, rand_arr, p=P):
    sampled = hit & (rand_arr < p)
    skip = hit & ~sampled
    atk, ben = y == 1, y == 0
    det_mask = atk & ~skip & (pred == 1)
    base = float(pred[atk].mean()); recall = float(det_mask.sum() / atk.sum())
    vic_skip = atk & (pred == 1) & skip
    return {"skip_rate": float(skip.mean()),
            "benign_skip_rate": float(skip[ben].mean()),
            "attack_recall": recall, "loss_pt": 100 * (base - recall),
            "baseline_recall": base, "detected": int(det_mask.sum()),
            "sampled_hits": int(sampled.sum()),
            "victim_skips_benign_entry": int((vic_skip & (org == 0)).sum()),
            "victim_skips_fn_entry": int((vic_skip & (org == 1)).sum()),
            "detected_by_lab": [int((det_mask & (lab_codes == c)).sum())
                                for c in range(n_lab)]}


def summarize_seeds(per_seed, lab_names, y, lab_codes):
    keys = [k for k in per_seed[0] if k not in ("seed", "detected_by_lab")]
    agg = {}
    for k in keys:
        vals = np.array([r[k] for r in per_seed], dtype=float)
        agg[k] = {"mean": float(vals.mean()),
                  "sd_sample": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                  "min": float(vals.min()), "max": float(vals.max()),
                  "mean_first4_prior_seeds": float(vals[:4].mean())}
    fam = {}
    for c, name in enumerate(lab_names):
        m = lab_codes == c
        if m.any() and (y[m] == 1).all():
            rec = np.array([r["detected_by_lab"][c] / m.sum() for r in per_seed])
            fam[str(name)] = {"n": int(m.sum()),
                              "cache_recall_mean": float(rec.mean()),
                              "cache_recall_sd_sample": float(rec.std(ddof=1))}
    return {"aggregate": agg, "per_family_recall": fam,
            "per_seed": [{k: v for k, v in r.items() if k != "detected_by_lab"}
                         for r in per_seed]}


def delayed_replay(fp, start, dur_s, delay, ttl, pred, y, lab_codes,
                   anchor="insertion", coalesce_pending=False):
    """Insert at flow end + delay. anchor insertion: expiry=visible+TTL;
    anchor start: expiry=start+TTL (dropped if already expired at visibility)."""
    cache = {}
    pending = []          # heap (visible, seq, fp, expiry, origin_y, origin_lab)
    seq = 0
    hit = np.zeros(len(fp), dtype=bool)
    org = np.full(len(fp), -1, dtype=np.int8)
    org_lab = np.full(len(fp), -1, dtype=np.int16)
    ins = [0, 0]; scheduled = applied = dropped_expired = suppressed = 0
    pending_fps = set()
    for i, (f, now, dur, pr, yy, lc) in enumerate(
            zip(fp.tolist(), start.tolist(), dur_s.tolist(), pred.tolist(),
                y.tolist(), lab_codes.tolist())):
        while pending and pending[0][0] <= now:
            vis, _, pf, expiry, oy, ol = heapq.heappop(pending)
            pending_fps.discard(pf)
            if expiry > vis:
                cache[pf] = (expiry, oy, ol); applied += 1
            else:
                dropped_expired += 1
        e = cache.get(f)
        if e is not None and e[0] > now:
            hit[i] = True; org[i] = e[1]; org_lab[i] = e[2]
        elif pr == 0 and coalesce_pending and f in pending_fps:
            suppressed += 1
        elif pr == 0:
            visible = now + dur + delay
            expiry = visible + ttl if anchor == "insertion" else now + ttl
            heapq.heappush(pending, (visible, seq, f, expiry, yy, lc)); seq += 1
            pending_fps.add(f)
            scheduled += 1; ins[yy] += 1
    return hit, org, org_lab, {
        "insertions_scheduled_benign_origin": ins[0],
        "insertions_scheduled_fn_origin": ins[1],
        "insertions_scheduled_total": scheduled,
        "insertions_applied_before_stream_end": applied,
        "insertions_dropped_expired_at_visibility": dropped_expired,
        "insertions_pending_at_stream_end": len(pending),
        "insertions_suppressed_coalesce_pending": suppressed}


def duration_stats(dur_us, y, lab_codes, lab_names):
    dur_s = np.clip(dur_us, 0, None) / 1e6
    def stats(m):
        d = dur_s[m]
        return {"n": int(m.sum()), "median_s": float(np.median(d)),
                "mean_s": float(d.mean()), "p90_s": float(np.quantile(d, .9)),
                "p99_s": float(np.quantile(d, .99)), "max_s": float(d.max()),
                "frac_zero": float((d == 0).mean()),
                "frac_gt_1s": float((d > 1).mean()), "frac_gt_10s": float((d > 10).mean()),
                "frac_gt_60s": float((d > 60).mean()),
                "frac_gt_300s": float((d > 300).mean())}
    return {"all": stats(np.ones(len(y), bool)),
            "benign": stats(y == 0), "attack": stats(y == 1),
            "per_family": {str(lab_names[c]): stats(lab_codes == c)
                           for c in range(len(lab_names)) if (lab_codes == c).any()},
            "negative_duration_rows_clipped_to_0": int((dur_us < 0).sum())}


# ------------------------------------------------------------------- loading
def load_cells():
    cells = {}
    s = np.load(os.path.join(COMNET, "calib_ids2018_test_stream.npz"))
    c = np.load(os.path.join(COMNET, "corrob_ids_pred_cache.npz"))
    d = np.load(os.path.join(HERE, "ids2018_disjoint_stream_dur.npz"))
    assert np.array_equal(s["fp"], d["fp"]) and np.array_equal(s["y"], d["y"])
    cells["ids2018_day_disjoint_ttl300"] = {
        "dataset": "CSE-CIC-IDS2018 day-disjoint Feb14+15 -> Feb16+28",
        "ttl": 300.0, "ttl_unit": "seconds", "fp": s["fp"], "basis": s["basis"],
        "y": s["y"], "lab_codes": s["lab_codes"],
        "lab_names": [str(x) for x in s["lab_names"]], "pred": c["pred"],
        "dur_us": d["dur_us"],
        "pred_source": "comnet2026/corrob_ids_pred_cache.npz (RF300 seed42)",
        "stream_source": "comnet2026/calib_ids2018_test_stream.npz; durations from "
                         "ids2018_disjoint_stream_dur.npz (alignment asserted)"}
    z = np.load(os.path.join(HERE, "ids2018_stratified_stream_pred_dur.npz"))
    for ttl in (300, 3600):
        cells[f"ids2018_stratified_ttl{ttl}"] = {
            "dataset": "CSE-CIC-IDS2018 original stratified 30/70 (seed42)",
            "ttl": float(ttl), "ttl_unit": "seconds", "fp": z["fp"],
            "basis": z["basis"], "y": z["y"], "lab_codes": z["lab_codes"],
            "lab_names": [str(x) for x in z["lab_names"]], "pred": z["pred"],
            "dur_us": z["dur_us"],
            "pred_source": "ids2018_stratified_stream_pred_dur.npz (single retrain, "
                           "see build_stratified_cache.py / build_meta.json)",
            "stream_source": "same npz"}
    cs = np.load(os.path.join(COMNET, "calib_ciciomt2024_test_stream.npz"))
    cc = np.load(os.path.join(COMNET, "corrob_cic_pred_cache.npz"))
    for ttl in (1000, 100):
        cells[f"ciciomt2024_disjoint_ttl{ttl}"] = {
            "dataset": "CICIoMT2024 attack-file-disjoint (benign second half)",
            "ttl": float(ttl), "ttl_unit": "flows", "fp": cs["fp"],
            "basis": cs["basis"], "y": cs["y"], "lab_codes": cs["lab_codes"],
            "lab_names": [str(x) for x in cs["lab_names"]], "pred": cc["pred"],
            "dur_us": None,
            "pred_source": "comnet2026/corrob_cic_pred_cache.npz (RF300 seed42)",
            "stream_source": "comnet2026/calib_ciciomt2024_test_stream.npz "
                             "(same test fold/order; baseline cell reproduced)"}
    return cells


def main():
    t0 = time.time()
    cells = load_cells()
    results = {"generated": "2026-12-29 origin-eviction-delayed experiments",
               "p": P, "eviction_seeds": SEEDS,
               "methods": __doc__.strip().split("Experiments:")[1].strip(),
               "cells": {}}
    for name, cell in cells.items():
        fp, basis, ttl = cell["fp"], cell["basis"], cell["ttl"]
        pred, y = cell["pred"], cell["y"]
        lab_codes, lab_names = cell["lab_codes"], cell["lab_names"]
        entry = {k: cell[k] for k in ("dataset", "ttl", "ttl_unit",
                                      "pred_source", "stream_source")}
        print(f"\n== {name} n={len(y)} atk={int((y==1).sum())} ttl={ttl:g} ==",
              flush=True)

        # ---- 1. origin attribution (+ oracle counterfactual ablations) ----
        hit, org, org_lab, ins = origin_replay(fp, basis, ttl, pred, y, lab_codes)
        base_m = analytic_metrics(hit, org, org_lab, pred, y, lab_codes, lab_names)
        base_m["insertions"] = ins
        entry["baseline_origin_attribution"] = base_m
        oa = base_m["origin_attribution"]
        print(f"baseline skip {base_m['skip_rate_expected']:.4f} "
              f"bskip {base_m['benign_skip_rate_expected']:.4f} "
              f"base_rec {base_m['baseline_recall']:.4f} "
              f"cache_rec {base_m['cache_recall_expected']:.4f} "
              f"loss {base_m['loss_pt_expected']:.3f}pt "
              f"[benign-entry {oa['loss_pt_benign_entry']:.3f}pt "
              f"({oa['victim_hits_benign_entry']} victim hits) | "
              f"FN-entry {oa['loss_pt_fn_entry']:.3f}pt "
              f"({oa['victim_hits_fn_entry']})] ins ben/fn "
              f"{ins['insertions_benign_origin']}/{ins['insertions_fn_origin']}",
              flush=True)
        entry["oracle_ablations_counterfactual"] = {}
        for block, label in ((1, "oracle_block_fn_insertions"),
                             (0, "oracle_block_benign_insertions")):
            h2, o2, ol2, ins2 = origin_replay(fp, basis, ttl, pred, y, lab_codes,
                                              block_origin=block)
            m2 = analytic_metrics(h2, o2, ol2, pred, y, lab_codes, lab_names)
            m2["insertions"] = ins2
            entry["oracle_ablations_counterfactual"][label] = m2
            print(f"  {label}: skip {m2['skip_rate_expected']:.4f} "
                  f"bskip {m2['benign_skip_rate_expected']:.4f} "
                  f"loss {m2['loss_pt_expected']:.3f}pt", flush=True)

        # ---- 2. eviction on malicious sampled hit (Monte Carlo) ----
        ev_seed, bl_seed = [], []
        for seed in SEEDS:
            rand_arr = np.random.default_rng(seed).random(len(y))
            ev = eviction_replay(fp, basis, ttl, pred, y, lab_codes,
                                 len(lab_names), rand_arr.tolist())
            ev["seed"] = seed; ev_seed.append(ev)
            bl = baseline_realized(hit, org, pred, y, lab_codes,
                                   len(lab_names), rand_arr)
            bl["seed"] = seed; bl_seed.append(bl)
        entry["eviction_on_malicious_sampled_hit"] = summarize_seeds(
            ev_seed, lab_names, y, lab_codes)
        entry["baseline_realized_same_seeds"] = summarize_seeds(
            bl_seed, lab_names, y, lab_codes)
        paired = {}
        for k in ("loss_pt", "skip_rate", "benign_skip_rate", "attack_recall"):
            diffs = np.array([e[k] - b[k] for e, b in zip(ev_seed, bl_seed)])
            paired[k] = {"mean_diff_eviction_minus_baseline": float(diffs.mean()),
                         "sd_sample": float(diffs.std(ddof=1)),
                         "min": float(diffs.min()), "max": float(diffs.max()),
                         "n_seeds_eviction_better_loss": int((diffs < 0).sum())
                         if k == "loss_pt" else None}
        entry["eviction_paired_difference_same_seeds"] = paired
        ea = entry["eviction_on_malicious_sampled_hit"]["aggregate"]
        ba = entry["baseline_realized_same_seeds"]["aggregate"]
        print(f"eviction ({len(SEEDS)} seeds): skip {ea['skip_rate']['mean']:.4f}"
              f"+/-{ea['skip_rate']['sd_sample']:.4f} "
              f"bskip {ea['benign_skip_rate']['mean']:.4f} "
              f"recall {ea['attack_recall']['mean']:.4f} "
              f"loss {ea['loss_pt']['mean']:.3f}+/-{ea['loss_pt']['sd_sample']:.3f}pt "
              f"evictions {ea['evictions']['mean']:.1f} "
              f"(TP {ea['evictions_on_attack_tp']['mean']:.1f} / "
              f"FP {ea['evictions_on_benign_fp']['mean']:.1f}) | "
              f"baseline realized loss {ba['loss_pt']['mean']:.3f}pt "
              f"skip {ba['skip_rate']['mean']:.4f}", flush=True)

        # ---- 3. delayed insertion (IDS2018 only; needs durations) ----
        if cell["dur_us"] is not None:
            dur_s = np.clip(cell["dur_us"], 0, None) / 1e6
            entry["duration_stats"] = duration_stats(cell["dur_us"], y,
                                                     lab_codes, lab_names)
            delayed = {"instant_at_flow_start_baseline": base_m}
            for anchor in ("insertion", "start"):
                delayed[f"expiry_anchor_{anchor}"] = {}
                for delay in DELAYS:
                    h3, o3, ol3, ins3 = delayed_replay(
                        fp, basis, dur_s, delay, ttl, pred, y, lab_codes,
                        anchor=anchor)
                    m3 = analytic_metrics(h3, o3, ol3, pred, y, lab_codes,
                                          lab_names)
                    m3["insertions"] = ins3
                    m3["delay_s_after_flow_end"] = delay
                    delayed[f"expiry_anchor_{anchor}"][f"delay_{delay:g}s"] = m3
                    oa3 = m3["origin_attribution"]
                    print(f"  delayed anchor={anchor} delay={delay:g}s: "
                          f"skip {m3['skip_rate_expected']:.4f} "
                          f"bskip {m3['benign_skip_rate_expected']:.4f} "
                          f"loss {m3['loss_pt_expected']:.3f}pt "
                          f"[ben {oa3['loss_pt_benign_entry']:.3f} | "
                          f"FN {oa3['loss_pt_fn_entry']:.3f}]", flush=True)
            delayed["expiry_anchor_insertion_coalesce_pending_sensitivity"] = {}
            for delay in DELAYS:
                h4, o4, ol4, ins4 = delayed_replay(
                    fp, basis, dur_s, delay, ttl, pred, y, lab_codes,
                    anchor="insertion", coalesce_pending=True)
                m4 = analytic_metrics(h4, o4, ol4, pred, y, lab_codes, lab_names)
                m4["insertions"] = ins4
                m4["delay_s_after_flow_end"] = delay
                delayed["expiry_anchor_insertion_coalesce_pending_sensitivity"][
                    f"delay_{delay:g}s"] = m4
                print(f"  delayed anchor=insertion coalesce delay={delay:g}s: "
                      f"skip {m4['skip_rate_expected']:.4f} "
                      f"bskip {m4['benign_skip_rate_expected']:.4f} "
                      f"loss {m4['loss_pt_expected']:.3f}pt", flush=True)
            entry["delayed_insertion"] = delayed
            ds = entry["duration_stats"]
            print(f"  durations s: median {ds['all']['median_s']:.4f} "
                  f"p90 {ds['all']['p90_s']:.3f} p99 {ds['all']['p99_s']:.2f} "
                  f"max {ds['all']['max_s']:.1f} frac>60s {ds['all']['frac_gt_60s']:.4f} "
                  f"frac>300s {ds['all']['frac_gt_300s']:.4f}", flush=True)
        results["cells"][name] = entry
        with open(os.path.join(HERE, "origin_eviction_delayed_results.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "origin_eviction_delayed_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote origin_eviction_delayed_results.json in", round(results["runtime_seconds"], 1), "s")


if __name__ == "__main__":
    main()
