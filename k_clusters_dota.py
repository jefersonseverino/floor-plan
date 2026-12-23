import json, itertools, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, ".")
import eval_fewshot_pid as E, recursive_zoom as RZ
Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
CLS = sys.argv[1] if len(sys.argv) > 1 else "small-vehicle"
SCALE, KS, N = 1.0, [4, 8, 16, 32], 4
OUT = Path("results/k_clusters_dota"); OUT.mkdir(parents=True, exist_ok=True)
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == CLS}
imgs = sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]
a = SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=SCALE, bg_score="attn", bg_clusters=8)
dino = RZ.BackgroundCrops(a, 1.0, OUT)
P = dino.P
pal = np.random.RandomState(0).randint(40, 255, (64, 3)).astype(np.uint8)
print(f"classe={CLS}  bg_scale={SCALE}  patch={P / SCALE:.0f}px na imagem original")
print(f"{'imagem':<26}{'k':>4} | {'melhor grupo: cobre':>20}{'área':>7} | {'melhor par: cobre':>18}{'área':>7}")
for im in imgs:
    stem = E.out_stem(im["file_name"])
    plan = Image.open(ANN.parent / im["file_name"]).convert("RGB"); W, H = plan.size
    gt = [g["bbox"] for g in E.load_coco(coco, im["id"]) if E.norm_label(g["label"]) == CLS]
    px = [[b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H] for b in gt]
    F = dino._feats(plan); gh, gw, D = F.shape
    X = F.reshape(-1, D).to(dino.dev).float()
    cell = P / SCALE   # lado de um patch em px da imagem original
    objs = []          # índices (y, x) dos patches de cada objeto
    for x1, y1, x2, y2 in px:
        c0, c1 = int(x1 // cell), int(np.ceil(x2 / cell))
        r0, r1 = int(y1 // cell), int(np.ceil(y2 / cell))
        c0, r0 = min(c0, gw - 1), min(r0, gh - 1)
        c1, r1 = min(max(c1, c0 + 1), gw), min(max(r1, r0 + 1), gh)
        if c0 < gw and r0 < gh:
            objs.append((slice(r0, r1), slice(c0, c1)))
    panels = []
    for k in KS:
        lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
        area = np.bincount(lab.ravel(), minlength=k) / lab.size
        fr = np.array([np.bincount(lab[s].ravel(), minlength=k) / lab[s].size for s in objs]) if objs else np.zeros((0, k))
        def score(g):
            return (100 * (fr[:, list(g)].sum(1) >= 0.5).mean() if len(fr) else 0.0), 100 * area[list(g)].sum()
        best1 = max(((j,) for j in range(k)), key=lambda g: (score(g)[0], -score(g)[1]))
        best2 = max(itertools.combinations(range(k), 2), key=lambda g: (score(g)[0], -score(g)[1]))
        (c1_, a1), (c2_, a2) = score(best1), score(best2)
        print(f"{stem:<26}{k:>4} | {c1_:>19.1f}%{a1:>6.1f}% | {c2_:>17.1f}%{a2:>6.1f}%")
        pic = Image.fromarray(pal[lab % len(pal)]).resize((W, H), Image.NEAREST)
        pic = Image.blend(plan, pic, 0.55)
        hl = np.isin(lab, best2)   # contorno do melhor par
        m = Image.fromarray((hl * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
        pic.paste((255, 0, 0), mask=Image.fromarray(((np.asarray(m.filter(__import__("PIL.ImageFilter").ImageFilter.FIND_EDGES)) > 0) * 255).astype(np.uint8)))
        d = ImageDraw.Draw(pic)
        for b in px:
            d.rectangle(b, outline=(255, 255, 255), width=max(1, W // 600))
        d.rectangle([0, 0, 520, 34], fill=(0, 0, 0))
        d.text((6, 8), f"k={k}  grupo {c1_:.0f}%/{a1:.0f}%  par {c2_:.0f}%/{a2:.0f}%", fill=(255, 255, 255))
        panels.append(pic)
    sheet = Image.new("RGB", (W * len(panels), H))
    for i, p in enumerate(panels):
        sheet.paste(p, (i * W, 0))
    sheet.thumbnail((6000, 6000)); sheet.save(OUT / f"{stem}_{CLS}.png")
    print(f"{'':<26}({len(objs)} objetos)")
print("cobre = % dos objetos com >= 50% dos patches no(s) grupo(s); melhor = escolhido pelo GT (o máximo possível)")
