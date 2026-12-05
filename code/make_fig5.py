"""Regenerate Figure 5 (fig3_detection_prob.pdf) with corrected labeling
(reviewer fix M5): curves are the sampling bound 1-(1-p)^M = P(at least one
sampled); markers are empirical P(at least one caught) from evasion.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "evasion.json")
OUT = os.path.join(HERE, "..", "figs", "fig3_detection_prob.pdf")

with open(RES) as f:
    ev = json.load(f)

datasets = [("ciciomt2024", "CICIoMT2024", "o"),
            ("cicids2017", "CICIDS2017", "s"),
            ("cse_cic_ids2018", "CSE-CIC-IDS2018", "^")]
ps = [0.01, 0.02, 0.05, 0.10]
Ms = [5, 10, 25, 50, 100]

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5})
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True,
                         constrained_layout=True)
for ax, p in zip(axes, ps):
    mgrid = np.linspace(1, 110, 200)
    ax.plot(mgrid, 1 - (1 - p) ** mgrid, color="black", lw=1.2,
            label="Sampling bound\n$1-(1-p)^M$")
    for key, label, marker in datasets:
        emp = [ev[key]["low_and_slow"][f"p{p}"][f"M{m}"]["empirical_P_caught"]
               for m in Ms]
        ax.plot(Ms, emp, marker, ms=4, label=f"{label} (empirical catch)")
    ax.set_title(f"$p = {p}$")
    ax.set_xlabel("$M$ malicious flows")
    ax.set_xlim(0, 110)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, lw=0.4, alpha=0.5)
axes[0].set_ylabel("P(sampled / caught)")
axes[0].legend(loc="lower right", framealpha=0.9)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.1)
print("wrote", OUT)
