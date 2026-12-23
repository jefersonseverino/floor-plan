"""Gráficos de results/k_clusters_dota/thr.json: cobertura x k, um painel por limiar; top-1 e top-2.
    python k_clusters_dota_thr_plot.py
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
KS = sorted({r["k"] for r in R}); THRS = sorted({r["thr"] for r in R}); CL = sorted({r["cls"] for r in R})
c, n = defaultdict(int), defaultdict(int)
for r in R:
    key = (r["sel"], r["top"], r["thr"], r["k"], r["cls"]); c[key] += r["cov"]; n[key] += r["n"]
cov = lambda s, top, t, k: np.mean([100 * c[s, top, t, k, cl] / n[s, top, t, k, cl] for cl in CL])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LINES = [("attn", "attention (mean, as the pipeline)", "#257de0", "-", 2.5),
         ("attn_tad", "attention, HiDe TAD (sink removed)", "#00b894", "-", 2.5),
         ("gt_mean", "GT mask, same rule (perfect attention)", "#f47230", "-", 2),
         ("gt_cov", "group covering most objects (old GT)", "#9c9c9c", "--", 1.5)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
for top in (1, 2):
    fig, axs = plt.subplots(1, len(THRS), figsize=(3.2 * len(THRS), 3.8), sharey=True)
    for ax, t in zip(axs, THRS):
        for s, lbl, col, ls, lw in LINES:
            y = [cov(s, top, t, k) for k in KS]
            ax.plot(KS, y, color=col, ls=ls, lw=lw, marker="o", ms=5, mec="white", label=lbl)
            if s not in ("gt_cov",):
                for k, v in zip(KS, y):
                    ax.annotate(f"{v:.0f}", (k, v), textcoords="offset points", xytext=(0, 6), ha="center",
                                fontsize=7, color=INK)
        ax.set_xscale("log", base=2); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
        ax.set_ylim(0, 105); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        ax.set_title(f"found if >= {int(100 * t)}% of the box in the group", fontsize=9, color=INK)
        ax.set_xlabel("k")
    axs[0].set_ylabel("objects found (%)")
    axs[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(f"DOTA, 15 classes: objects found by the top-{top} DINO group{'s' if top > 1 else ''} "
                 f"(whole groups, no size limit)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Mean over classes; per class, objects pooled over its first 4 images. "
             "DINOv2-reg-base, 14 px patches. Attention: Qwen3.8-27B, mid layers.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / f"thr_top{top}.png", dpi=150)
    print("salvo", OUT / f"thr_top{top}.png")
