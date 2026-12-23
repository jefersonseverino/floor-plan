"""Exemplos: imagem + GT, mapa de atenção, grupo escolhido pela atenção média e melhor grupo (teto). Sem VLM.

    python problem_vis.py results/problem/dump_ge20/groups data/dota_v10_full/val/images --min-n 100 --k 6
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(); ap.add_argument("groups"); ap.add_argument("images")
ap.add_argument("--min-n", type=int, default=100); ap.add_argument("--k", type=int, default=6)
ap.add_argument("--out", default="results/problem/exemplos"); ap.add_argument("--frac", type=float, default=0.5)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def cov(mask, gt):
    gh, gw = mask.shape; c = []
    for x1, y1, x2, y2 in gt:
        c0, r0 = min(int(x1), gw - 1), min(int(y1), gh - 1)
        c.append(mask[r0:max(int(np.ceil(y2)), r0 + 1), c0:max(int(np.ceil(x2)), c0 + 1)].mean() >= a.frac)
    return np.array(c)

units = []
for p in sorted(Path(a.groups).glob("*.npz")):
    z = np.load(p)
    if len(z["gt"]) >= a.min_n:
        units.append((p, z))
units = sorted(units, key=lambda u: -len(u[1]["gt"]))
step = max(1, len(units) // a.k)
for p, z in units[::step][:a.k]:
    lab, g, score, gt = z["lab"], z["g"], z["score"], z["gt"]
    cls, stem = p.stem.split("__", 1)
    img = Image.open(Path(a.images) / (stem.split("_", 1)[1] + ".jpg")).convert("RGB")
    W, H = img.size; gh, gw = lab.shape; sx, sy = W / gw, H / gh
    s = 1600 / max(W, H); img = img.resize((int(W * s), int(H * s)))
    K = int(lab.max()) + 1
    jm = int(np.argmax(score)); cg = [cov(lab == j, gt).mean() for j in range(K)]; jt = int(np.argmax(cg))
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6), dpi=110)
    panels = [("imagem + GT (%d %s)" % (len(gt), cls), None),
              ("atenção TAD da classe", g),
              ("grupo escolhido pela atenção média: cobre %.0f%%" % (100 * cg[jm]), lab == jm),
              ("melhor grupo (teto): cobre %.0f%%" % (100 * cg[jt]), lab == jt)]
    for i, (t, m) in enumerate(panels):
        ax[i].imshow(img); ax[i].set_title(t, fontsize=11); ax[i].axis("off")
        ext = (0, img.size[0], img.size[1], 0)
        if i == 1:
            ax[i].imshow(m, cmap="inferno", alpha=0.6, extent=ext, interpolation="bilinear")
        elif m is not None:
            ov = np.zeros((*m.shape, 4)); ov[m] = (0.1, 0.8, 0.3, 0.45) if i == 3 else (0.95, 0.45, 0.1, 0.45)
            ax[i].imshow(ov, extent=ext, interpolation="nearest")
        if i in (0, 2, 3):
            c = cov(np.ones_like(lab, bool), gt) if i == 0 else cov(m, gt)
            for (x1, y1, x2, y2), ok in zip(gt, c):
                ax[i].add_patch(Rectangle((x1 * sx * s, y1 * sy * s), (x2 - x1) * sx * s, (y2 - y1) * sy * s, fill=False,
                                          lw=0.8, ec=("cyan" if i == 0 else ("lime" if ok else "red"))))
    fig.suptitle(f"{cls} em {stem.split('_', 1)[1]}  (verde = objeto coberto, vermelho = fora)", fontsize=12)
    fig.tight_layout(); fig.savefig(out / f"{p.stem}.jpg"); plt.close(fig); print(out / f"{p.stem}.jpg", len(gt), f"média {100*cg[jm]:.0f}% teto {100*cg[jt]:.0f}%")
