"""Mostra o grupo do DINO escolhido pelo GT e o escolhido pela atenção (top-1, média da atenção, como o pipeline),
lado a lado, para cada classe e imagem do k_clusters_dota_attn.py. Usa os mapas em cache (não carrega o Qwen).

Uma figura por (classe, imagem): linhas = k; colunas = mapa de atenção | grupo do GT (vermelho) | grupo da atenção (azul).
Caixas do GT em verde. Saída: results/k_clusters_dota/vis/<classe>_<imagem>.png
    CUDA_VISIBLE_DEVICES=1 python k_clusters_dota_vis.py [classe1,classe2,...]
"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eval_fewshot_pid as E, recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
KS, N, CMAX = [4, 8, 16, 32], 4, 1.0   # sem limite de tamanho
OUT = Path("results/k_clusters_dota"); VIS = OUT / "vis"; VIS.mkdir(parents=True, exist_ok=True)
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
CLASSES = sys.argv[1].split(",") if len(sys.argv) > 1 else sorted(set(cat.values()))
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=1.0,
                                          bg_score="attn", bg_clusters=8), 1.0, OUT)
P = dino.P


def overlay(plan, mask, color, px):
    W, H = plan.size
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
    img = Image.composite(Image.blend(plan, Image.new("RGB", (W, H), color), 0.55), plan, m)
    d = ImageDraw.Draw(img)
    for b in px:
        d.rectangle(b, outline=(0, 255, 0), width=max(2, W // 400))
    return img


for cls in CLASSES:
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        plan = Image.open(ANN.parent / im["file_name"]).convert("RGB"); W, H = plan.size
        px = [[b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H]
              for b in (g["bbox"] for g in E.load_coco(coco, im["id"]) if E.norm_label(g["label"]) == cls)]
        F = dino._feats(plan); gh, gw, D = F.shape
        X = F.reshape(-1, D).to(dino.dev).float()
        objs = []
        for x1, y1, x2, y2 in px:
            c0, r0 = min(int(x1 // P), gw - 1), min(int(y1 // P), gh - 1)
            c1, r1 = min(max(int(np.ceil(x2 / P)), c0 + 1), gw), min(max(int(np.ceil(y2 / P)), r0 + 1), gh)
            objs.append((slice(r0, r1), slice(c0, c1)))
        amap = np.load(OUT / "cache" / f"{stem}_{cls}_Lmid.npy")
        g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
        heat = (plt.cm.inferno((g - g.min()) / (np.ptp(g) + 1e-12))[..., :3] * 255).astype(np.uint8)
        heat = Image.blend(plan, Image.fromarray(heat).resize((W, H), Image.BILINEAR), 0.7)
        tmap = np.load(OUT / "cache" / f"{stem}_{cls}_Lmid_tad3.npy")
        t = np.asarray(Image.fromarray(tmap, mode="F").resize((gw, gh), Image.BILINEAR))
        box = np.zeros((gh, gw), bool)
        for s_ in objs: box[s_] = True
        dh = ImageDraw.Draw(heat)
        for b in px:
            dh.rectangle(b, outline=(0, 255, 0), width=max(2, W // 400))

        fig, axs = plt.subplots(len(KS), 4, figsize=(20, 5 * len(KS) * H / W + 0.6))
        for r, k in enumerate(KS):
            lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
            area = np.bincount(lab.ravel(), minlength=k) / lab.size
            fr = np.array([np.bincount(lab[s].ravel(), minlength=k) / lab[s].size for s in objs])
            cov = (fr >= 0.5).sum(0)
            pick = lambda m: sorted((j for j in range(k) if (lab == j).any()), key=lambda j: (-m[lab == j].mean(), area[j]))
            r_gt, r_at, r_td = pick(box.astype(float)), pick(g), pick(t)
            j_gt, j_at, j_td = r_gt[0], r_at[0], r_td[0]
            ma = lambda m, j: m[lab == j].mean() / m.mean()      # atenção média do grupo / média da imagem
            def tit(name, j, m):
                return (f"{name}: covers {cov[j]}/{len(objs)}, area {100 * area[j]:.1f}%\n"
                        f"group attn = {ma(m, j):.2f}x image mean (2nd best group: {ma(m, pick(m)[1]):.2f}x)"
                        + ("  [= GT]" if j == j_gt and name != "GT" else ""))
            panels = [(heat, f"k={k}  attention map ({cls})"),
                      (overlay(plan, lab == j_gt, (255, 0, 0), px), tit("GT", j_gt, box.astype(float))),
                      (overlay(plan, lab == j_at, (0, 90, 255), px), tit("attention", j_at, g)),
                      (overlay(plan, lab == j_td, (0, 184, 148), px), tit("attention TAD", j_td, t))]
            for c, (img, tt) in enumerate(panels):
                axs[r, c].imshow(img); axs[r, c].set_title(tt, fontsize=10); axs[r, c].axis("off")
        fig.suptitle(f"{cls} | {stem} | green = GT boxes; covered = >= 50% of the box's patches in the group; "
                     f"each column picks the WHOLE DINO group with the highest mean of its map (GT = box mask), no size limit", fontsize=10, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(VIS / f"{cls}_{stem}.png", dpi=90)
        plt.close(fig)
        print("salvo", VIS / f"{cls}_{stem}.png", flush=True)
