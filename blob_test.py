"""As manchas do DINO correspondem a objetos? (Para decidir o zoom guiado pelas manchas.) Não chama o VLM.

Para cada imagem e classe: os grupos do DINO escolhidos viram uma máscara; cada MANCHA é um pedaço conectado dessa
máscara (patches que se tocam, inclusive na diagonal). Para cada mancha, contamos quantos objetos da classe têm o
centro dentro dela, e comparamos o tamanho da mancha com o tamanho do objeto.

Duas máscaras:
  atenção : os --top grupos de maior atenção média (o pipeline; mapas do cache do run em --out)
  ideal   : os --top grupos que contêm mais objetos, escolhidos pelo GT (o melhor que o DINO consegue)

Saída por classe:
  manchas com 0 / 1 / 2+ objetos (%)
  objetos sozinhos na sua mancha (%)       = objetos cuja mancha só tem ele
  objetos fora de qualquer mancha (%)
  tamanho mancha/objeto (mediana)          = área da mancha / área da caixa do objeto, nas manchas com 1 objeto
Imagens em --vis: manchas verdes (1 objeto), laranja (2+), cinza (0), caixas do GT em azul.

    CUDA_VISIBLE_DEVICES=1 python blob_test.py
    CUDA_VISIBLE_DEVICES=1 python blob_test.py --domain aerial --ann data/dota_v10/dota_val_coco.json \\
        --out results/dota15_attn --map-side 0 --desc dota_descriptions.json --classes small-vehicle,plane,ship \\
        --kw 1.0 --scale 1.0 --k 24 --vis results/blob_test_dota
"""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--out", default="results/pid_attn_s2048", help="pasta do run (cache/ com os mapas e cropped/)")
ap.add_argument("--map-side", type=int, default=2048, help="o --map-side do run")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
ap.add_argument("--domain", choices=["pid", "aerial"], default="pid")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--cluster-max", type=float, default=0.3)
ap.add_argument("--top", type=int, default=2)
ap.add_argument("--vis", default="results/blob_test")
ap.add_argument("--max-vis", type=int, default=20, help="quantas imagens salvar")
a = ap.parse_args()

OUT, kw = Path(a.out), a.kw
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k), kw, OUT)
coco = json.load(open(a.ann))
vis = Path(a.vis)
vis.mkdir(parents=True, exist_ok=True)


def amap(c, stem):
    key = ["mapgrid", a.map_model, heads, a.map_side, descs.get(c, ""), c, stem, kw]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = OUT / "cache" / h[:2] / f"{h}.json"
    return np.array(json.load(open(p)), dtype=np.float32) if p.exists() else None


def blobs(mask, centres, boxes, ph, pw):
    """Manchas da máscara e, para cada uma, os objetos com o centro dentro. Devolve as estatísticas."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    inside = defaultdict(list)
    out_ = 0
    for i, (y, x) in enumerate(centres):
        if lab[y, x]:
            inside[lab[y, x]].append(i)
        else:
            out_ += 1
    st = {"n0": 0, "n1": 0, "n2": 0, "alone": 0, "out": out_, "ratio": [], "lab": lab, "inside": inside, "n": n}
    for j in range(1, n + 1):
        objs = inside.get(j, [])
        st["n0" if not objs else "n1" if len(objs) == 1 else "n2"] += 1
        if len(objs) == 1:
            st["alone"] += 1
            b = boxes[objs[0]]
            st["ratio"].append(float((lab == j).sum() * ph * pw) / max((b[2] - b[0]) * (b[3] - b[1]), 1.0))
    return st


tot = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # classe -> máscara -> medida -> valores
n_vis = 0
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    plan_p = OUT / "cropped" / f"{stem}_w{int(round(kw * 100))}.png"
    if not plan_p.exists() and kw >= 1.0:
        plan_p = Path(a.ann).parent / im["file_name"]
    maps = {c: amap(c, stem) for c in classes}
    maps = {c: m for c, m in maps.items() if m is not None}
    if not maps or not plan_p.exists():
        continue
    plan = Image.open(plan_p).convert("RGB")
    W, H = plan.size
    lab = dino.labels(plan)
    gh, gw = lab.shape
    ph, pw = H / gh, W / gw
    size = np.bincount(lab.ravel(), minlength=a.k) / lab.size
    ok = [j for j in range(a.k) if size[j] <= a.cluster_max]
    gts = E.load_coco(coco, im["id"])
    for c, m in maps.items():
        boxes = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H]
                 for x in gts if E.norm_label(x["label"]) == c for b in [x["bbox"]] if (b[0] + b[2]) / 2 <= kw * 1000]
        if not boxes:
            continue
        centres = [(min(gh - 1, int((b[1] + b[3]) / 2 / ph)), min(gw - 1, int((b[0] + b[2]) / 2 / pw))) for b in boxes]
        g = np.asarray(Image.fromarray(m, mode="F").resize((gw, gh), Image.BILINEAR))
        score = [float(g[lab == j].mean()) if j in ok else -1.0 for j in range(a.k)]
        chosen = [int(j) for j in np.argsort(score)[::-1][:a.top] if score[j] >= 0]
        best = []
        for _ in range(a.top):   # ideal: os grupos com mais centros de objeto, escolhidos um a um
            rest = [j for j in ok if j not in best]
            if not rest:
                break
            best.append(max(rest, key=lambda j: (sum(np.isin(lab, best + [j])[y, x] for y, x in centres), -size[j])))
        for nome, M in (("atenção", np.isin(lab, chosen)), ("ideal", np.isin(lab, best))):
            st = blobs(M, centres, boxes, ph, pw)
            T = tot[c][nome]
            T["manchas"].append(st["n"])
            T["n0"].append(st["n0"]); T["n1"].append(st["n1"]); T["n2"].append(st["n2"])
            T["objs"].append(len(boxes)); T["alone"].append(st["alone"]); T["out"].append(st["out"])
            T["ratio"] += st["ratio"]
            if nome == "atenção" and n_vis < a.max_vis:
                base = plan.convert("L").convert("RGB")
                base.thumbnail((1600, 1600))
                sx, sy = base.size[0] / W, base.size[1] / H
                colmap = np.zeros((gh, gw, 3), np.uint8)
                alpha = np.zeros((gh, gw), np.uint8)
                for j in range(1, st["n"] + 1):
                    k_ = len(st["inside"].get(j, []))
                    colmap[st["lab"] == j] = (0, 190, 0) if k_ == 1 else (255, 140, 0) if k_ > 1 else (120, 120, 120)
                    alpha[st["lab"] == j] = 130
                ov = Image.fromarray(colmap).resize(base.size, Image.NEAREST)
                mk = Image.fromarray(alpha).resize(base.size, Image.NEAREST)
                t = Image.composite(ov, base, mk)
                d = ImageDraw.Draw(t)
                for b in boxes:
                    d.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(0, 90, 255), width=2)
                d.rectangle([0, 0, t.size[0], 20], fill=(255, 255, 255))
                d.text((5, 4), f"{stem} | {c} | {st['n']} manchas: verde = 1 objeto ({st['n1']}), laranja = 2+ ({st['n2']}), "
                               f"cinza = nenhum ({st['n0']}) | {st['out']} de {len(boxes)} objetos fora | GT azul",
                       fill=(0, 0, 0))
                t.save(vis / f"{E.slug(c)}_{stem}.png")
                n_vis += 1
    print(f"{stem}: {len(maps)} classes", flush=True)

print(f"\n{'classe':<20}{'máscara':<9}{'imgs':>5}{'manchas':>9}{'0 obj':>7}{'1 obj':>7}{'2+ obj':>8}"
      f"{'obj sozinho':>13}{'obj fora':>10}{'mancha/obj':>12}")
for c in classes:
    for nome in ("atenção", "ideal"):
        T = tot[c][nome]
        if not T["manchas"]:
            continue
        nb = max(sum(T["manchas"]), 1)
        no = max(sum(T["objs"]), 1)
        r = f"{np.median(T['ratio']):.1f}x" if T["ratio"] else "-"
        print(f"{c:<20}{nome:<9}{len(T['manchas']):>5}{sum(T['manchas']):>9}{100 * sum(T['n0']) / nb:>6.0f}%"
              f"{100 * sum(T['n1']) / nb:>6.0f}%{100 * sum(T['n2']) / nb:>7.0f}%{100 * sum(T['alone']) / no:>12.0f}%"
              f"{100 * sum(T['out']) / no:>9.0f}%{r:>12}")
print("\n0/1/2+ obj = % das manchas; obj sozinho / obj fora = % dos objetos; mancha/obj = mediana da área da mancha "
      "dividida pela área da caixa do objeto, nas manchas com 1 objeto (1x = do tamanho do objeto)")
print(f"imagens: {vis}/")