"""Cobertura dos objetos por grupo do DINO, para vários limiares e várias formas de escolher o grupo.

Objeto encontrado = pelo menos THR dos patches da caixa dele dentro do(s) grupo(s) escolhido(s) (10%, 30%, 50%, 70%, 100%).
Escolha do grupo (sempre o grupo INTEIRO; grupos > CMAX da imagem nunca podem ser escolhidos, em todas as escolhas):
  attn     : maior atenção média no grupo (o pipeline; mapa do Qwen em cache)
  attn_tad : idem, com o mapa do TAD do HiDe (por palavra, suavizado, menos o fundo/sink; k_clusters_dota_tad.py)
  vlm_ov   : maior P(Yes) do VLM perguntando sobre o grupo (imagem com o grupo em vermelho; k_clusters_dota_vlm.py)
  vlm_both : idem, imagem levemente avermelhada + folha de closes do grupo
  attn4_vlm: a atenção pré-seleciona os 4 grupos de maior atenção; entre eles, ordena pelo P(Yes) de vlm_ov
  gt_mean  : a mesma regra, com a máscara das caixas do GT no lugar da atenção = fração do grupo dentro das caixas
             ("atenção perfeita")
  gt_iou   : maior IoU entre o grupo e a máscara das caixas
  gt_cov   : o(s) grupo(s) que mais cobre(m) objetos naquele limiar (a escolha antiga; referência)
top-1 = melhor grupo; top-2 = os 2 melhores do ranking (gt_cov: o melhor par).
Saída: results/k_clusters_dota/thr.json e thr.log
    CUDA_VISIBLE_DEVICES=1 python k_clusters_dota_thr.py
"""
import json, itertools, os
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from PIL import Image
import eval_fewshot_pid as E, recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
KS, N = [4, 8, 16, 32], 4
CMAX = float(os.environ.get("CMAX", 1.0))   # 1.0 = sem limite de tamanho
THRS = [0.1, 0.3, 0.5, 0.7, 1.0]
SELS = ["attn", "attn_tad", "attn_s1024", "tad_s1024", "vlm_ov", "attn4_vlm", "gt_mean", "gt_iou", "gt_cov"]
VLM = json.load(open(Path("results/k_clusters_dota/vlm_p1024.json")))   # só k=4 e k=8
OUT = Path("results/k_clusters_dota")
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=1.0,
                                          bg_score="attn", bg_clusters=8), 1.0, OUT)
P = dino.P

res = []
for cls in sorted(set(cat.values())):
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        plan = Image.open(ANN.parent / im["file_name"]).convert("RGB"); W, H = plan.size
        F = dino._feats(plan); gh, gw, D = F.shape
        X = F.reshape(-1, D).to(dino.dev).float()
        objs = []
        for b in (g["bbox"] for g in E.load_coco(coco, im["id"]) if E.norm_label(g["label"]) == cls):
            x1, y1, x2, y2 = b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H
            c0, r0 = min(int(x1 // P), gw - 1), min(int(y1 // P), gh - 1)
            c1, r1 = min(max(int(np.ceil(x2 / P)), c0 + 1), gw), min(max(int(np.ceil(y2 / P)), r0 + 1), gh)
            objs.append((slice(r0, r1), slice(c0, c1)))
        box = np.zeros((gh, gw), bool)
        for s in objs:
            box[s] = True
        amap = np.load(OUT / "cache" / f"{stem}_{cls}_Lmid.npy")
        g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
        tmap = np.load(OUT / "cache" / f"{stem}_{cls}_Lmid_tad3.npy")   # TAD do HiDe (k_clusters_dota_tad.py)
        gt_ = np.asarray(Image.fromarray(tmap, mode="F").resize((gw, gh), Image.BILINEAR))
        # mapas mais baratos do mesmo 27B (k_clusters_dota_map27.py): imagem a 1024 px, atenção média e TAD
        cheap = {v: np.asarray(Image.fromarray(np.load(OUT / "cache" / f"{stem}_{cls}_27_{v}.npy"), mode="F")
                               .resize((gw, gh), Image.BILINEAR)) for v in ("s1024", "tad_s1024")}
        for k in KS:
            lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
            area = np.bincount(lab.ravel(), minlength=k) / lab.size
            ok = [j for j in range(k) if (lab == j).any() and area[j] <= CMAX]
            fr = np.array([np.bincount(lab[s].ravel(), minlength=k) / lab[s].size for s in objs])
            score = {"attn": {j: g[lab == j].mean() for j in ok},
                     "attn_tad": {j: gt_[lab == j].mean() for j in ok},
                     "attn_s1024": {j: cheap["s1024"][lab == j].mean() for j in ok},
                     "tad_s1024": {j: cheap["tad_s1024"][lab == j].mean() for j in ok},
                     "vlm_ov": {j: VLM.get(f"{stem}|{cls}|{k}|{j}|ov", -1.0) for j in ok},
                     "gt_mean": {j: box[lab == j].mean() for j in ok},
                     "gt_iou": {j: (box & (lab == j)).sum() / (box | (lab == j)).sum() for j in ok}}
            rank = {s: sorted(ok, key=lambda j: (-v[j], area[j])) for s, v in score.items()}
            short = rank["attn"][:4]   # atenção pré-seleciona, o VLM decide entre os 4
            rank["attn4_vlm"] = sorted(short, key=lambda j: (-score["vlm_ov"][j], area[j])) + rank["attn"][4:]
            prec = lambda gr: float(box[np.isin(lab, gr)].mean())
            for t in THRS:
                def cov(gr):
                    return int((fr[:, list(gr)].sum(1) >= t - 1e-9).sum())
                sel = {s: {1: tuple(rank[s][:1]), 2: tuple(rank[s][:2])} for s in rank}
                sel["gt_cov"] = {top: max(itertools.combinations(ok, top), key=lambda gr: (cov(gr), -area[list(gr)].sum()))
                                 for top in (1, 2)}
                for s, d in sel.items():
                    for top, gr in d.items():
                        res.append({"cls": cls, "img": stem, "k": k, "thr": t, "sel": s, "top": top, "n": len(objs),
                                    "cov": cov(gr), "area": float(area[list(gr)].sum()), "prec": prec(list(gr)),
                                    "groups": [int(j) for j in gr]})
        print(f"{cls:<20}{stem}", flush=True)
json.dump(res, open(OUT / "thr.json", "w"))

# resumo: % de objetos (somados por classe; média das classes), área% e precisão% médias
c, n, ar, pr = defaultdict(int), defaultdict(int), defaultdict(list), defaultdict(list)
for r in res:
    key = (r["sel"], r["top"], r["thr"], r["k"], r["cls"])
    c[key] += r["cov"]; n[key] += r["n"]; ar[key].append(r["area"]); pr[key].append(r["prec"])
CL = sorted({r["cls"] for r in res})
for top in (1, 2):
    for t in THRS:
        print(f"\ntop-{top}, limiar {int(100 * t)}%: cobre% (área%, precisão%)")
        print(f"{'escolha':<9}" + "".join(f"{'k=' + str(k):>22}" for k in KS))
        for s in SELS:
            row = ""
            for k in KS:
                cv = np.mean([100 * c[s, top, t, k, cl] / n[s, top, t, k, cl] for cl in CL])
                a = np.mean([100 * np.mean(ar[s, top, t, k, cl]) for cl in CL])
                p = np.mean([100 * np.mean(pr[s, top, t, k, cl]) for cl in CL])
                row += f"{cv:>8.1f} ({a:>4.1f}, {p:>4.1f})"
            print(f"{s:<9}{row}")
