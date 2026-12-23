"""Gráficos de results/k_clusters_dota/attn.json: cobertura (% de objetos) x k.
    python k_clusters_dota_plot.py
"""
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/k_clusters_dota")
R = json.load(open(OUT / "attn.json"))
KS = sorted({r["k"] for r in R})
CLASSES = sorted({r["cls"] for r in R})


def cov(sel):
    """% de objetos cobertos por classe e k (somando objetos de todas as imagens da classe)."""
    c, n = defaultdict(int), defaultdict(int)
    for r in R:
        c[r["cls"], r["k"]] += r[sel]; n[r["cls"], r["k"]] += r["n"]
    return {cl: [100 * c[cl, k] / n[cl, k] for k in KS] for cl in CLASSES}


def mean(d):
    return [sum(v[i] for v in d.values()) / len(d) for i in range(len(KS))]


INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
panels = [("gt_top1", "Top-1 group (chosen by GT)", None),
          ("attn_top1", "Top-1 group by attention overlap", "gt_top1"),
          ("attn_top2", "Top-2 groups by attention overlap", "gt_top2")]
csv = ["selection,class," + ",".join(f"k{k}" for k in KS)]
for sel, title, ref in panels:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    d = cov(sel)
    m = mean(d)
    ys, last = {}, -10
    for cl, v in sorted(d.items(), key=lambda t: t[1][-1]):   # rótulos no fim das linhas, sem sobrepor
        ys[cl] = last = max(v[-1], last + 3.6)
    for cl, v in d.items():
        ax.plot(KS, v, color="#b8b8b8", lw=1, zorder=1)
        ax.text(KS[-1] * 1.08, ys[cl], cl, fontsize=7, color=INK2, va="center")
        csv.append(f"{sel},{cl}," + ",".join(f"{x:.1f}" for x in v))
    ax.plot(KS, m, color=BLUE, lw=2.5, marker="o", ms=8, mec="white", mew=2, zorder=3, label="mean over classes")
    for k, y in zip(KS, m):
        ax.annotate(f"{y:.0f}%", (k, y), textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=9)
    csv.append(f"{sel},MEAN," + ",".join(f"{x:.1f}" for x in m))
    if ref:
        mr = mean(cov(ref))
        ax.plot(KS, mr, color=ORANGE, lw=2, ls="--", marker="o", ms=6, mec="white", zorder=2,
                label=("best group" if sel.endswith("1") else "best pair") + " chosen by GT (ceiling)")
        csv.append(f"{ref},MEAN," + ",".join(f"{x:.1f}" for x in mr))
    ax.plot([], [], color="#b8b8b8", lw=1, label="one class")
    ax.set_xscale("log", base=2); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlim(KS[0] / 1.15, KS[-1] * 1.9); ax.set_ylim(-2, max(105, last + 3))
    ax.set_xlabel("k (number of DINO k-means groups)"); ax.set_ylabel("objects covered (%)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_title(f"DOTA: objects covered by the {title[0].lower() + title[1:]}", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.text(0.01, 0.01, "Covered = >= 50% of the object's patches inside the group(s). DINOv2-reg-base, 14 px patches.\n"
             "First 4 images per class (2-4 for rare classes); per class, objects pooled over its images.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / f"coverage_{sel}.png", dpi=160)
    print("salvo", OUT / f"coverage_{sel}.png")
(OUT / "coverage.csv").write_text("\n".join(csv) + "\n")
