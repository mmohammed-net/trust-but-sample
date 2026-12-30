"""Build the one missing prediction cache: IDS2018 original stratified fold.

Why a retrain at all: hidden_files/comnet2026 caches cover the day-disjoint
IDS2018 test stream (corrob_ids_pred_cache.npz / calib_ids2018_*) and the
CICIoMT2024 attack-file-disjoint stream (corrob_cic_pred_cache.npz), but no
cached predictions exist for the original stratified 30/70 IDS2018 fold, which
tasks (1)-(3) require. This script therefore retrains exactly that one fold,
replicating run_ids2018_disjoint.py's reference-fold protocol verbatim:
stratified 30% train (seed 42) capped at 500k proportionally per binary class
(seed 42), median imputation over ALL rows, RandomForest 300 trees seed 42,
70% replay stream in timestamp order. Predictions are cached here so the
origin-eviction-delayed experiments themselves never retrain.

It also extracts Flow Duration (microseconds, as stored in the feature matrix)
aligned to (a) the day-disjoint test stream, verifying fp/y/labels/basis
against calib_ids2018_test_stream.npz element-for-element, and (b) the
stratified replay stream, for the delayed-insertion replay.

Run with the comnet2026 venv python (sklearn 1.10.0, same as the disjoint
recomputation): ../comnet2026/.venv/bin/python build_stratified_cache.py
"""
import os, sys, json, time, gc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMNET = os.path.join(os.path.dirname(HERE), "comnet2026")
sys.path.insert(0, COMNET)
import run_ids2018_disjoint as ids          # load() only; no training on import
from common_fresh import cap_stratified, hit_mask
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import sklearn, pandas as pd

t_start = time.time()
meta = {"purpose": "stratified IDS2018 prediction cache (only retrain; no cache existed)",
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}

ts, y, labels, day, X, feat, fp_codes, file_rows = ids.load()
ts_sec = ts.values.astype("datetime64[s]").astype(float)
lab_names = sorted(set(labels.tolist()))
lab_codes_all = np.searchsorted(np.array(lab_names), labels)
dur_us_all = X[:, feat.index("Flow Duration")].astype(np.float64)
meta.update({"n_rows": int(len(y)), "feature_cols": feat,
             "duration_column": "Flow Duration (microseconds, CICFlowMeter)",
             "lab_names": lab_names, "file_rows": file_rows})
print("loaded", len(y), "rows; duration us quantiles",
      np.quantile(dur_us_all, [0, .5, .9, .99, 1.0]), flush=True)

idx = np.arange(len(y))

# ---- (a) day-disjoint stream: verify alignment with existing caches ----
te_d = idx[day >= 2]
te_d = te_d[np.argsort(ts_sec[te_d], kind="stable")]
stream = np.load(os.path.join(COMNET, "calib_ids2018_test_stream.npz"))
corrob = np.load(os.path.join(COMNET, "corrob_ids_pred_cache.npz"))
checks = {
    "fp_equal": bool(np.array_equal(fp_codes[te_d], stream["fp"])),
    "y_equal": bool(np.array_equal(y[te_d], stream["y"])),
    "basis_equal": bool(np.array_equal(ts_sec[te_d], stream["basis"])),
    "lab_codes_equal": bool(np.array_equal(lab_codes_all[te_d], stream["lab_codes"])),
    "lab_names_equal": bool(list(stream["lab_names"]) == lab_names),
    "n_equal_pred_cache": bool(len(te_d) == len(corrob["pred"])),
}
meta["disjoint_alignment_checks_vs_calib_stream"] = checks
print("disjoint alignment", checks, flush=True)
assert all(checks.values()), "disjoint stream reconstruction does not match cache"
np.savez_compressed(os.path.join(HERE, "ids2018_disjoint_stream_dur.npz"),
                    fp=fp_codes[te_d], basis=ts_sec[te_d], y=y[te_d],
                    lab_codes=lab_codes_all[te_d], lab_names=np.array(lab_names),
                    dur_us=dur_us_all[te_d], te_idx=te_d)
meta["disjoint_n_test"] = int(len(te_d))

# ---- (b) original stratified fold: the single retrain ----
tr, rp = train_test_split(idx, test_size=0.7, random_state=42, stratify=y)
tr_cap, capped = cap_stratified(tr, y, 500000, 42)
te = rp[np.argsort(ts_sec[rp], kind="stable")]
meta["stratified"] = {"train_pool_n": int(len(tr)), "train_used_n": int(len(tr_cap)),
                      "capped": bool(capped), "n_test": int(len(te)),
                      "protocol": "stratified 30/70 seed42, cap500k seed42, "
                                  "median over all rows, RF300 seed42, ts-order replay"}
print("stratified train", len(tr_cap), "test", len(te), flush=True)

med = np.nanmedian(X, axis=0)
med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
def prep(A):
    A = A.copy()
    bad = ~np.isfinite(A)
    if bad.any():
        r, c = np.where(bad)
        A[r, c] = med[c]
    return A

t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
rf.fit(prep(X[tr_cap]), y[tr_cap])
meta["stratified"]["rf_fit_seconds"] = time.time() - t0
print("rf fit", round(meta["stratified"]["rf_fit_seconds"], 1), "s", flush=True)

t0 = time.time()
pred = np.empty(len(te), dtype=np.int8)
for s in range(0, len(te), 250000):
    chunk = te[s:s + 250000]
    pred[s:s + len(chunk)] = rf.predict(prep(X[chunk])).astype(np.int8)
    print("predicted", s + len(chunk), "/", len(te), flush=True)
meta["stratified"]["rf_predict_seconds"] = time.time() - t0
del rf, X
gc.collect()

np.savez_compressed(os.path.join(HERE, "ids2018_stratified_stream_pred_dur.npz"),
                    fp=fp_codes[te], basis=ts_sec[te], y=y[te],
                    lab_codes=lab_codes_all[te], lab_names=np.array(lab_names),
                    dur_us=dur_us_all[te], pred=pred, te_idx=te, tr_idx=tr_cap)

# ---- replication check vs ids2018_disjoint.json reference fold ----
ref = json.load(open(os.path.join(COMNET, "ids2018_disjoint.json")))[
    "folds"]["original_stratified30_70_reference"]
rep = {}
for ttl in (300, 3600):
    hit, _ = hit_mask(fp_codes[te], ts_sec[te], float(ttl), pred)
    atk, ben = y[te] == 1, y[te] == 0
    base = float(pred[atk].mean())
    det = float(((pred == 1) & atk & ~hit).sum() + 0.02 * ((pred == 1) & atk & hit).sum())
    cell = {"skip_rate_exp": float(0.98 * hit.mean()),
            "benign_skip_rate_exp": float(0.98 * hit[ben].mean()),
            "baseline_recall": base, "cache_recall_exp": det / atk.sum(),
            "loss_pt_exp": float(100 * (base - det / atk.sum()))}
    rcell = ref["cells"][f"ttl{ttl}_p0.02"]
    cell["reference_json"] = {
        "skip_rate_mean_seeds": rcell["mean"]["skip_rate"],
        "benign_skip_rate_mean_seeds": rcell["mean"]["benign_skip_rate"],
        "baseline_recall": rcell["baseline_attack_recall"],
        "loss_pt_mean_seeds": 100 * rcell["mean"]["recall_loss_vs_baseline"]}
    rep[f"ttl{ttl}"] = cell
    print("replication ttl", ttl, cell, flush=True)
meta["stratified_replication_vs_ids2018_disjoint_json"] = rep
meta["total_seconds"] = time.time() - t_start
with open(os.path.join(HERE, "build_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("done", round(meta["total_seconds"], 1), "s")
