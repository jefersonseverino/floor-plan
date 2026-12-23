"""k_clusters_dota.py + seleção pela atenção do VLM (como --bg-score attn --bg-attn-top 2).

Para cada classe do DOTA, nas mesmas imagens do k_clusters_dota.py (as N primeiras com a classe), e cada k:
  - gt_top1  : o grupo do k-means que mais cobre os objetos, escolhido pelo GT (o máximo possível)
  - gt_top2  : o melhor par, escolhido pelo GT
  - attn_top1/attn_top2: os 1/2 grupos de maior atenção média (mapa do Qwen, camadas 'mid'), sem grupos > --cluster-max
cobre = objeto com >= 50% dos patches no(s) grupo(s). Salva results/k_clusters_dota/attn.json (contagens por imagem).

    CUDA_VISIBLE_DEVICES=0,1 HA_GPU_GIB=14 python k_clusters_dota_attn.py
"""
import json, itertools, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import eval_fewshot_pid as E, recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
SCALE, KS, N, CMAX = 1.0, [4, 8, 16, 32], 4, 0.3
MAP_MODEL = "Qwen/Qwen3.8-27B-FP8"
OUT = Path("results/k_clusters_dota"); (OUT / "cache").mkdir(parents=True, exist_ok=True)
DESCS = {E.norm_label(k): v for k, v in json.load(open("dota_descriptions.json")).items()}
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
CLASSES = sys.argv[1].split(",") if len(sys.argv) > 1 else sorted(cat.values())
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=SCALE,
                                          bg_score="attn", bg_clusters=8), 1.0, OUT)
P = dino.P
reader = None


def attn_map(img, cls, stem):
    """Mesmo mapa do --bg-score attn com --map-layers mid --map-side 0 (imagem inteira), em cache."""
    global reader
    p = OUT / "cache" / f"{stem}_{cls}_Lmid.npy"
    if p.exists():
        return np.load(p)
    if reader is None:
        import head_analysis as HA
        reader = HA.HeadReader(MAP_MODEL)
    q = f'Is there at least one "{cls}" object in this image? Answer Yes or No.'
    att = reader(img, q, cross=f'\nWhat a "{cls}" object looks like: {DESCS[cls]}\n')
    n = att.shape[0]
    sel = att[list(range(n // 3, (2 * n) // 3))].reshape(-1, att.shape[2], att.shape[3])
    sel = sel[np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)]
    m = (sel / sel.sum((1, 2), keepdims=True)).mean(0).astype(np.float32)
    np.save(p, m)
    return m


res = []
for cls in CLASSES:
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
        amap = attn_map(plan, cls, stem)
        g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
        for k in KS:
            lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
            area = np.bincount(lab.ravel(), minlength=k) / lab.size
            fr = np.array([np.bincount(lab[s].ravel(), minlength=k) / lab[s].size for s in objs])

            def cov(gr):
                return int((fr[:, list(gr)].sum(1) >= 0.5).sum()), float(area[list(gr)].sum())
            key = lambda gr: (cov(gr)[0], -cov(gr)[1])
            score = np.array([g[lab == j].mean() if (lab == j).any() and area[j] <= CMAX else -1.0 for j in range(k)])
            rank = [int(j) for j in np.argsort(-score) if score[j] >= 0]
            sel = {"gt_top1": max(((j,) for j in range(k)), key=key),
                   "gt_top2": max(itertools.combinations(range(k), 2), key=key),
                   "attn_top1": tuple(rank[:1]), "attn_top2": tuple(rank[:2])}
            row = {"cls": cls, "img": stem, "k": k, "n": len(objs)}
            for name, gr in sel.items():
                row[name], row[name + "_area"] = cov(gr)
            res.append(row)
            print(f"{cls:<20}{stem:<20}k={k:<3} n={len(objs):<4}" + "  ".join(
                f"{nm}={row[nm]}/{100 * row[nm + '_area']:.0f}%" for nm in sel), flush=True)
json.dump(res, open(OUT / "attn.json", "w"), indent=1)
