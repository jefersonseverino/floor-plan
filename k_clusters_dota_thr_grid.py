"""Grade 2x3: linhas = top-1 / top-2, colunas = limiar 10% / 30% / 50%. Lê results/k_clusters_dota/thr.json.
    python k_clusters_dota_thr_grid.py
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/k_clusters_dota")
R = json.load(open(OUT / "thr.json"))
KS = sorted({r["k"] for r in R}); CL = sorted({r["cls"] for r in R}); THRS = [0.1, 0.3, 0.5]
c, n = defaultdict(int), defaultdict(int)
for r in R:
    key = (r["sel"], r["top"], r["thr"], r["k"], r["cls"]); c[key] += r["cov"]; n[key] += r["n"]
cov = lambda s, top, t, k: np.mean([100 * c[s, top, t, k, cl] / n[s, top, t, k, cl] for cl in CL])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LINES = [("gt_mean", "GT mask, same rule (perfect attention)", "#f47230", 8),
         ("attn_tad", "attention, HiDe TAD (sink removed)", "#00b894", 8),
         ("attn", "attention (mean, as the pipeline)", "#257de0", -13)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True, sharex=True)
for i, top in enumerate((1, 2)):
    for j, t in enumerate(THRS):
        ax = axs[i, j]
        Y = {s: [cov(s, top, t, k) for k in KS] for s, *_ in LINES}
        for s, lbl, col, _ in LINES:
            ax.plot(KS, Y[s], color=col, lw=2.2, marker="o", ms=5, mec="white", label=lbl)
        for x, k in enumerate(KS):          # rótulos sem colisão: maior em cima, menor embaixo, meio onde couber
            vs = sorted(((Y[s][x], s) for s, *_ in LINES), reverse=True)
            for r, (v, s) in enumerate(vs):
                if r == 0: off = (0, 7)
                elif r == len(vs) - 1: off = (0, -12)
                elif vs[r - 1][0] - v > 8: off = (0, 7)
                elif v - vs[r + 1][0] > 8: off = (0, -12)
                else: off = (13, -3)
                ax.annotate(f"{v:.0f}", (k, v), textcoords="offset points", xytext=off, ha="center",
                            fontsize=7, color=INK)
        ax.set_xscale("log", base=2); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
        ax.minorticks_off(); ax.set_ylim(0, 108); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        ax.set_title(f"top-{top} group{'s' if top > 1 else ''}, found if >= {int(100 * t)}% of the box",
                     fontsize=9, color=INK)
        if i == 1: ax.set_xlabel("k (number of DINO groups)")
    axs[i, 0].set_ylabel("objects found (%)")
axs[1, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle("DOTA, 15 classes: objects found by the top-1 / top-2 whole DINO groups (no size limit)",
             fontsize=10.5, color=INK, x=0.01, ha="left")
fig.text(0.01, 0.01, "Mean over classes; per class, objects pooled over its first 4 images. "
         "DINOv2-reg-base, 14 px patches. Attention: Qwen3.8-27B, mid layers.", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig(OUT / "thr_grid.png", dpi=150)
print("salvo", OUT / "thr_grid.png")
