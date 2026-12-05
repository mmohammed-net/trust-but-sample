"""Regenerate manuscript figures after the CICIDS2017 -> IoT-23 dataset
swap (user decision 2026-12-04). All values read from result JSONs:
  fig1_skip_vs_ttl.pdf    CESNET + IDS2018 + IoT-23 (panel a),
                          CICIoMT2024 (panel b)
  fig2_recall_loss_vs_p.pdf  IDS2018 / CICIoMT2024 / IoT-23 at best TTLs
  fig3_detection_prob.pdf    low-and-slow Monte Carlo (evasion.json +
                          iot23_sweep.json evasion section); style and
                          labeling follow make_fig5.py (reviewer fix M5)
  fig4_cpu.pdf               fingerprint+lookup vs RF per 10k flows
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


cesnet = load("cesnet_sweep.json")
ids2018 = load("cse_cic_ids2018_sweep.json")
ciciomt = load("ciciomt2024_sweep.json")
iot23 = load("iot23_sweep.json")
evasion = load("evasion.json")

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5})


def cell(sweep, ttl_key, ttl, p):
    for c in sweep:
        if c[ttl_key] == ttl and c["p"] == p:
            return c
    raise KeyError((ttl_key, ttl, p))


# ---------------------------------------------------------------- fig1
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6),
                         gridspec_kw={"width_ratios": [2, 1]},
                         constrained_layout=True)
ax = axes[0]
for variant, label, marker, color in [
        ("ja3_sni_port", "CESNET JA3+SNI+port", "o", "tab:blue"),
        ("ja3_only", "CESNET JA3-only", "s", "tab:orange")]:
    cells = cesnet["fingerprint_variants"][variant]["cells"]
    xs = [c["ttl_seconds"] for c in cells]
    ys = [c["skip_rate"] for c in cells]
    ax.plot(xs, ys, marker=marker, color=color, label=label)
for sweep, label, marker, color, ttls in [
        (ids2018["sweep"], "CSE-CIC-IDS2018 (p=0.02)", "^", "tab:green",
         [300, 3600, 21600, 86400]),
        (iot23["sweep"], "IoT-23 (p=0.02)", "v", "tab:red",
         [60, 300, 3600, 86400])]:
    ys = [cell(sweep, "ttl_seconds", t, 0.02)["skip_rate"] for t in ttls]
    ax.plot(ttls, ys, marker=marker, color=color, label=label)
ax.set_xscale("log")
ax.set_xlabel("TTL (s)")
ax.set_ylabel("Skip rate (all flows)")
ax.set_title("(a) Timestamped datasets")
ax.grid(True, lw=0.4, alpha=0.5)
ax.legend(loc="lower right", framealpha=0.9)

ax = axes[1]
ttls_f = [100, 1000, 10000, 50000]
ben = [cell(ciciomt["sweep"], "ttl_flows", t, 0.02)["benign_skip_rate"]
       for t in ttls_f]
ovr = [cell(ciciomt["sweep"], "ttl_flows", t, 0.02)["skip_rate"]
       for t in ttls_f]
ax.plot(ttls_f, ben, marker="o", color="tab:purple", label="benign skip")
ax.plot(ttls_f, ovr, marker="s", color="gray", label="overall skip")
ax.set_xscale("log")
ax.set_xlabel("TTL (flows)")
ax.set_ylabel("Skip rate")
ax.set_title("(b) CICIoMT2024 (p=0.02)")
ax.grid(True, lw=0.4, alpha=0.5)
ax.legend(loc="lower right", framealpha=0.9)
fig.savefig(os.path.join(FIGS, "fig1_skip_vs_ttl.pdf"),
            bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("wrote fig1_skip_vs_ttl.pdf")

# ---------------------------------------------------------------- fig2
fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
ps = [0.0, 0.01, 0.02, 0.05, 0.10]
best_iot_ttl = iot23["best_operating_point"]["ttl_seconds"]
series = [
    (ids2018["sweep"], "ttl_seconds", 300, "IDS2018, TTL 300 s", "^", "tab:blue"),
    (ciciomt["sweep"], "ttl_flows", 1000, "CICIoMT2024, TTL 1000 flows", "o",
     "tab:orange"),
    (iot23["sweep"], "ttl_seconds", best_iot_ttl,
     f"IoT-23, TTL {best_iot_ttl} s", "v", "tab:green"),
]
for sweep, key, ttl, label, marker, color in series:
    ys = [cell(sweep, key, ttl, p)["recall_loss_vs_baseline"] for p in ps]
    ax.plot(ps, ys, marker=marker, color=color, label=label)
ax.set_xlabel("Sampling rate p")
ax.set_ylabel("Attack-recall loss vs full inspection")
ax.grid(True, lw=0.4, alpha=0.5)
ax.legend(loc="best", framealpha=0.9)
fig.savefig(os.path.join(FIGS, "fig2_recall_loss_vs_p.pdf"),
            bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("wrote fig2_recall_loss_vs_p.pdf")

# ---------------------------------------------------------------- fig3
datasets = [("ciciomt2024", "CICIoMT2024", "o", evasion),
            ("iot23", "IoT-23", "s", {"iot23": iot23["evasion"]}),
            ("cse_cic_ids2018", "CSE-CIC-IDS2018", "^", evasion)]
ps3 = [0.01, 0.02, 0.05, 0.10]
Ms = [5, 10, 25, 50, 100]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True,
                         constrained_layout=True)
for ax, p in zip(axes, ps3):
    mgrid = np.linspace(1, 110, 200)
    ax.plot(mgrid, 1 - (1 - p) ** mgrid, color="black", lw=1.2,
            label="Sampling bound\n$1-(1-p)^M$")
    for key, label, marker, src in datasets:
        emp = [src[key]["low_and_slow"][f"p{p}"][f"M{m}"]["empirical_P_caught"]
               for m in Ms]
        ax.plot(Ms, emp, marker, ms=4, label=f"{label} (empirical catch)")
    ax.set_title(f"$p = {p}$")
    ax.set_xlabel("$M$ malicious flows")
    ax.set_xlim(0, 110)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, lw=0.4, alpha=0.5)
axes[0].set_ylabel("P(sampled / caught)")
axes[0].legend(loc="lower right", framealpha=0.9)
fig.savefig(os.path.join(FIGS, "fig3_detection_prob.pdf"),
            bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("wrote fig3_detection_prob.pdf")

# ---------------------------------------------------------------- fig4
fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
names = ["CICIoMT2024", "IoT-23", "CSE-CIC-IDS2018"]
fps_t = [ciciomt["cpu_seconds_per_10k_flows"]["fingerprint_lookup"],
         iot23["cpu_seconds_per_10k_flows"]["fingerprint_lookup"],
         ids2018["cpu_seconds_per_10k_flows"]["fingerprint_lookup"]]
rf_t = [ciciomt["cpu_seconds_per_10k_flows"]["rf_inference"],
        iot23["cpu_seconds_per_10k_flows"]["rf_inference"],
        ids2018["cpu_seconds_per_10k_flows"]["rf_inference"]]
x = np.arange(len(names))
w = 0.38
ax.bar(x - w / 2, fps_t, w, label="Fingerprint + lookup", color="tab:blue")
ax.bar(x + w / 2, rf_t, w, label="RF inspection (DPI proxy)", color="tab:orange")
for i, (a, b) in enumerate(zip(fps_t, rf_t)):
    ax.text(i, b * 1.15, f"{b / a:.1f}×", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_yscale("log")
ax.set_ylabel("Wall-clock s per 10k flows (log)")
ax.grid(True, axis="y", lw=0.4, alpha=0.5)
ax.legend(loc="upper left", framealpha=0.9)
fig.savefig(os.path.join(FIGS, "fig4_cpu.pdf"),
            bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("wrote fig4_cpu.pdf")
