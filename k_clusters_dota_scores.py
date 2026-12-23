"""Como pontuar os grupos do DINO com o mapa de atenção? Mesmas imagens, grupos e mapas (em cache) do
k_clusters_dota_attn.py; só muda a nota de cada grupo. Grupos > CMAX da imagem continuam proibidos (como no pipeline).

  mean     : atenção média no grupo (o pipeline)
  max      : pico de atenção no grupo
  p90      : percentil 90 da atenção no grupo
  mass     : atenção total no grupo (favorece grupos grandes)
  hot_frac : fração dos patches do grupo entre os HOT % de maior atenção da imagem
  hot_cc   : tamanho do maior componente conexo de patches quentes dentro do grupo
  countQ   : quantos patches da região quente (top Q% da atenção) caem no grupo (o grupo que mais contém a atenção)
  iouQ     : IoU entre o grupo e a região quente

Saída: results/k_clusters_dota/scores.json (uma linha por classe, imagem, k, nota) e scores.log.
    CUDA_VISIBLE_DEVICES=1 python k_clusters_dota_scores.py
"""
import json, itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from scipy import ndimage
import eval_fewshot_pid as E, recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
import os
SCALE, KS, N, HOT = 1.0, [4, 8, 16, 32], 4, 0.10
CMAX = float(os.environ.get("CMAX", 0.3))   # grupos maiores que isso (fração da imagem) não podem ser escolhidos
HOTS = [0.05, 0.10, 0.20]
OV = [f"{t}{int(100 * q)}" for t in ("count", "iou") for q in HOTS]
OUT = Path("results/k_clusters_dota")
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=SCALE,
                                          bg_score="attn", bg_clusters=8), 1.0, OUT)
P = dino.P


def scores(g, lab, k, area):
    hot = g >= np.quantile(g, 1 - HOT)
    cc, n = ndimage.label(hot)
    out = {s: np.full(k, -np.inf) for s in ["mean", "max", "p90", "mass", "hot_frac", "hot_cc"] + OV}
    for j in range(k):
        m = lab == j
        if not m.any() or area[j] > CMAX:
            continue
        v = g[m]
        out["mean"][j], out["max"][j], out["p90"][j], out["mass"][j] = v.mean(), v.max(), np.quantile(v, 0.9), v.sum()
        out["hot_frac"][j] = hot[m].mean()
        c = cc[m & hot]
        out["hot_cc"][j] = np.bincount(c).max() if c.size else 0
        for q in HOTS:   # sobreposição com a região quente (top q% da atenção da imagem)
            h = g >= np.quantile(g, 1 - q)
            out[f"count{int(100 * q)}"][j] = (h & m).sum()                     # fração da região quente no grupo
            out[f"iou{int(100 * q)}"][j] = (h & m).sum() / (h | m).sum()
    return out


res = []
for cls in sorted(set(cat.values())):
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        plan = Image.open(ANN.parent / im["file_name"]).convert("RGB"); W, H = plan.size
        gt = [g["bbox"] for g in E.load_coco(coco, im["id"]) if E.norm_label(g["label"]) == cls]
        F = dino._feats(plan); gh, gw, D = F.shape
        X = F.reshape(-1, D).to(dino.dev).float()
        cell = P / SCALE
        objs = []
        for b in gt:
            x1, y1, x2, y2 = b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H
            c0, r0 = min(int(x1 // cell), gw - 1), min(int(y1 // cell), gh - 1)
            c1, r1 = min(max(int(np.ceil(x2 / cell)), c0 + 1), gw), min(max(int(np.ceil(y2 / cell)), r0 + 1), gh)
            objs.append((slice(r0, r1), slice(c0, c1)))
        amap = np.load(OUT / "cache" / f"{stem}_{cls}_Lmid.npy")
        g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
        for k in KS:
            lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
            area = np.bincount(lab.ravel(), minlength=k) / lab.size
            fr = np.array([np.bincount(lab[s].ravel(), minlength=k) / lab[s].size for s in objs])

            def cov(gr):
                return int((fr[:, list(gr)].sum(1) >= 0.5).sum()), float(area[list(gr)].sum())
            key = lambda gr: (cov(gr)[0], -cov(gr)[1])
            sel = {"gt": {1: max(((j,) for j in range(k)), key=key),
                          2: max(itertools.combinations(range(k), 2), key=key)}}
            for s, sc in scores(g, lab, k, area).items():
                rank = [int(j) for j in np.argsort(-sc, kind="stable") if np.isfinite(sc[j])]
                sel[s] = {1: tuple(rank[:1]), 2: tuple(rank[:2])}
            for s, d in sel.items():
                for top, gr in d.items():
                    c, a = cov(gr)
                    res.append({"cls": cls, "img": stem, "k": k, "n": len(objs), "score": s, "top": top,
                                "cov": c, "area": a})
        print(f"{cls:<20}{stem}", flush=True)
json.dump(res, open(OUT / f"scores_cmax{CMAX:g}.json", "w"), indent=0)

# resumo: % de objetos (somados por classe) e área média, média das classes
from collections import defaultdict
c, n, ar = defaultdict(int), defaultdict(int), defaultdict(list)
for r in res:
    key = (r["score"], r["top"], r["k"], r["cls"])
    c[key] += r["cov"]; n[key] += r["n"]; ar[key].append(r["area"])
CL = sorted({r["cls"] for r in res})
for top in (1, 2):
    print(f"\ntop-{top}: cobre% (área% média)")
    print(f"{'nota':<10}" + "".join(f"{'k=' + str(k):>16}" for k in KS))
    for s in ["gt", "mean", "max", "p90", "mass", "hot_frac", "hot_cc"] + OV:
        row = ""
        for k in KS:
            cv = np.mean([100 * c[s, top, k, cl] / n[s, top, k, cl] for cl in CL])
            a = np.mean([100 * np.mean(ar[s, top, k, cl]) for cl in CL])
            row += f"{cv:>9.1f} ({a:>4.1f})"
        print(f"{s:<10}{row}")
