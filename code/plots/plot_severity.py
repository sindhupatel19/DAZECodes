"""Fig. severity: mAP50 vs DarkSim level, from the CSV written by eval_enh.py (splits L1..L5).
  python plots/plot_severity.py ../results/severity.csv ../manuscript/figures/severity.pdf
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = {"none": "No enhancement", "Zero-DCE++dagger(0.4)": "Zero-DCE++$^\\dagger$ ($e$=0.4)"}
STYLE = {"none": dict(color="black", marker="o", lw=1.6), "DAZE": dict(color="#d62728", marker="s", lw=2.0),
         "Zero-DCE++dagger(0.4)": dict(color="#2ca02c", marker="^", lw=1.1, ls="--"),
         "Zero-DCE++": dict(color="#1f77b4", marker="v", lw=1.1, ls="--"),
         "CLAHE": dict(color="#9467bd", marker="D", lw=1.1, ls=":"),
         "Retinexformer": dict(color="#ff7f0e", marker="P", lw=1.1, ls="-.")}

data = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["split"].startswith("L"):
        data[r["tag"]][int(r["split"][1:])] = float(r["mAP50"])

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for tag, lv in data.items():
    xs = sorted(lv)
    ax.plot(xs, [lv[x] for x in xs], ms=4, label=LABEL.get(tag, tag), **STYLE.get(tag, {}))
ax.set_xlabel("Darkness severity level (VD-Dark-Syn)")
ax.set_ylabel("mAP$_{50}$ (%)")
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels([f"L{i}" for i in range(1, 6)])
ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=200)
print("saved", sys.argv[2])
