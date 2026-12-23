"""Três imagens lado a lado, por (imagem, classe), com o GT da classe em verde nas três:
  1) DINO: grupos escolhidos pela atenção (vermelho claro), crops do run (azul = passou no Yes/No, cinza = recusado,
     com o P(Yes)), predições finais (vermelho), tamanho da imagem e uma barra de 768 px (magenta);
  2) atenção do VLM: o mapa das cabeças (amarelo = mais atenção);
  3) todos os grupos do DINO coloridos; embaixo, a legenda: nota de atenção de cada grupo (média da atenção nos
     patches dele), tamanho, % dos GT da classe que ele toca, e * nos escolhidos. Mostra se a atenção escolheu o
     grupo certo.
Só lê os mapas do cache (mesma chave do recursive_zoom); não chama o VLM.

Salva em <--out>/vis_attn_dino/<classe>_<imagem>.png

    CUDA_VISIBLE_DEVICES=1 python attn_dino_vis.py --out results/pid_attn_s2048 --map-side 2048
"""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--out", default="results/pid_attn_s2048", help="pasta do run (cache/ e cropped/)")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--map-side", type=int, default=2048, help="o mesmo --map-side do run")
ap.add_argument("--map-layers", default=None, help="o mesmo --map-layers do run (ex.: mid); sem isso, as --heads")
ap.add_argument("--kw", type=float, default=0.8, help="0.8 no P&ID, 1.0 no DOTA")
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--cluster-max", type=float, default=0.3)
ap.add_argument("--top", type=int, default=2, help="grupos escolhidos (como --bg-attn-top)")
ap.add_argument("--side", type=int, default=1400, help="lado maior de cada painel (px)")
ap.add_argument("--tau", type=float, default=0.5, help="o mesmo --tau do run (crop aceito se P(Yes) >= tau)")
ap.add_argument("--crops", choices=["hull", "box", "adaptive", "grid", "run", "det"], default="grid",
                help="crops desenhados no painel 1: hull/box = calculados aqui (sem rodar o pipeline), com as opções "
                     "abaixo; run = os do run (bg_pyes.jsonl, com P(Yes))")
ap.add_argument("--hull-gap", type=int, default=2, help="como --bg-hull-gap")
ap.add_argument("--ad-max", type=int, default=768, help="como --bg-ad-max")
ap.add_argument("--ad-min", type=int, default=256, help="como --bg-ad-min")
ap.add_argument("--ad-fill", type=float, default=0.5, help="como --bg-ad-fill")
ap.add_argument("--overlap", type=float, default=0.2, help="como --overlap")
ap.add_argument("--grid-cell", type=int, default=768, help="como --bg-grid-cell")
ap.add_argument("--grid-margin", type=int, default=32, help="como --bg-grid-margin")
ap.add_argument("--grid-min", type=int, default=1, help="como --bg-grid-min")
ap.add_argument("--hull-min", type=int, default=3, help="como --bg-hull-min")
ap.add_argument("--pad", type=int, default=1, help="como --bg-pad")
ap.add_argument("--min", type=int, default=0, help="como --bg-min (box: use 768)")
ap.add_argument("--max", type=int, default=0, help="como --bg-max (box: use 768)")
ap.add_argument("--max-images", type=int, default=0, help="0 = todas")
a = ap.parse_args()

OUT, kw = Path(a.out), a.kw
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
cfg = SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k,
                      bg_hull_gap=a.hull_gap, bg_hull_min=a.hull_min, bg_pad=a.pad, bg_min=a.min, bg_max=a.max,
                      bg_ad_max=a.ad_max, bg_ad_min=a.ad_min, bg_ad_fill=a.ad_fill, overlap=a.overlap,
                      bg_grid_cell=a.grid_cell, bg_grid_margin=a.grid_margin, bg_grid_min=a.grid_min)
dino = RZ.BackgroundCrops(cfg, kw, OUT)
coco = json.load(open(a.ann))
vis = OUT / "vis_attn_dino"
PAL = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40],
                [128, 0, 0], [170, 255, 195], [128, 128, 0], [0, 0, 128], [255, 215, 180], [128, 128, 128], [0, 0, 0],
                [255, 255, 255], [100, 50, 0], [0, 100, 0], [255, 100, 100], [100, 100, 255]], np.uint8)
vis.mkdir(exist_ok=True)


def amap(c, stem):
    key = ["mapgrid", a.map_model, ["layers", a.map_layers] if a.map_layers else heads, a.map_side,
           descs.get(c, ""), c, stem, kw]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = OUT / "cache" / h[:2] / f"{h}.json"
    return np.array(json.load(open(p)), dtype=np.float32) if p.exists() else None


def tint(base, mask01, rgb, alpha):
    m = Image.fromarray(np.uint8(255 * alpha * mask01)).resize(base.size, Image.NEAREST)
    return Image.composite(Image.new("RGB", base.size, rgb), base, m)


def gt_and_title(img, boxes, sx, sy, title):
    d = ImageDraw.Draw(img)
    lw = max(2, img.size[0] // 500)
    for b in boxes:
        d.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(0, 200, 0), width=lw)
    d.rectangle([0, 0, img.size[0], 22], fill=(255, 255, 255))
    d.text((6, 5), title, fill=(0, 0, 0))
    return img


# crops com P(Yes) (bg_pyes.jsonl) e predições finais (preds.jsonl) gravados pelo recursive_zoom nesta pasta
CROPS, PREDS, DETR = {}, {}, {}
if (OUT / "bg_pyes.jsonl").exists():
    for ln in open(OUT / "bg_pyes.jsonl"):
        x = json.loads(ln)
        CROPS.setdefault((x["cls"], x["stem"]), {})[tuple(x["crop"])] = x["p"]
if (OUT / "preds.jsonl").exists():
    for ln in open(OUT / "preds.jsonl"):
        x = json.loads(ln)
        PREDS[(x["cls"], x["stem"])] = x["preds"]   # o último run vale
        DETR[(x["cls"], x["stem"])] = x.get("regions", [])


def draw_run(img, c, stem, sx, sy, W, H, own=None):
    """Crops (azul = passou no Yes/No, cinza = recusado, com o P(Yes)), predições (vermelho), escala de 768 px.
    own: crops calculados aqui (azul, sem P(Yes)) no lugar dos do run."""
    d = ImageDraw.Draw(img)
    lw = max(2, img.size[0] // 500)
    for r in own or []:
        d.rectangle([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy], outline=(0, 90, 255), width=lw * 2)
        d.text((r[0] * sx + 4, r[3] * sy - 14), f"{r[2] - r[0]}x{r[3] - r[1]}", fill=(0, 90, 255))
    for r, pv in ({} if own is not None else CROPS.get((c, stem), {})).items():
        ok = pv >= a.tau
        d.rectangle([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy], outline=(0, 90, 255) if ok else (150, 150, 150),
                    width=lw * (2 if ok else 1))
        d.text((r[0] * sx + 4, r[3] * sy - 14), f"P={pv:.2f}", fill=(0, 90, 255) if ok else (120, 120, 120))
    if a.crops == "det":   # só as regiões em que a detecção rodou (laranja), com o nível
        for r, dpt in DETR.get((c, stem), []):
            d.rectangle([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy], outline=(255, 140, 0), width=lw * 2)
            d.text((r[0] * sx + 4, r[1] * sy + 2), f"nível {dpt}", fill=(255, 140, 0))
    for q in PREDS.get((c, stem), []):
        b = q["bbox"]
        d.rectangle([b[0] / kw / 1000 * W * sx, b[1] / 1000 * H * sy, b[2] / kw / 1000 * W * sx, b[3] / 1000 * H * sy],
                    outline=(230, 0, 0), width=lw)
    y = img.size[1] - 14   # barra de escala: 768 px da imagem original
    d.rectangle([6, y - 4, 6 + 768 * sx, y], fill=(255, 0, 255))
    d.text((10, y - 18), "768 px", fill=(255, 0, 255))
    return img


n_img, found = 0, 0
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    plan_p = OUT / "cropped" / f"{stem}_w{int(round(kw * 100))}.png"
    if not plan_p.exists() and kw >= 1.0:   # sem recorte (DOTA): o run não grava cropped/, usa a imagem original
        plan_p = Path(a.ann).parent / im["file_name"]
    maps = {c: amap(c, stem) for c in classes}
    maps = {c: m for c, m in maps.items() if m is not None}
    if not maps or not plan_p.exists():
        continue
    if a.max_images and n_img >= a.max_images:
        break
    n_img += 1
    plan = Image.open(plan_p).convert("RGB")
    W, H = plan.size
    lab = dino.labels(plan)
    gh, gw = lab.shape
    size = np.bincount(lab.ravel(), minlength=a.k) / lab.size
    gray = plan.convert("L").convert("RGB")
    gray.thumbnail((a.side, a.side))
    sx, sy = gray.size[0] / W, gray.size[1] / H
    gts = E.load_coco(coco, im["id"])
    for c, m in maps.items():
        g = np.asarray(Image.fromarray(m, mode="F").resize((gw, gh), Image.BILINEAR))
        score = [float(g[lab == j].mean()) if (lab == j).any() and size[j] <= a.cluster_max else -1.0
                 for j in range(a.k)]
        chosen = [int(j) for j in np.argsort(score)[::-1][:a.top] if score[j] >= 0]
        D = np.isin(lab, chosen)
        n = max(1, int(D.sum()))
        A = g >= np.sort(g.ravel())[::-1][n - 1]   # só para o título do painel 2
        boxes = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H]
                 for x in gts if E.norm_label(x["label"]) == c
                 for b in [x["bbox"]] if (b[0] + b[2]) / 2 <= kw * 1000]

        def rec(M):   # % dos objetos com algum patch marcado
            cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
            hit = [M[(cy[:, None] >= b[1]) & (cy[:, None] <= b[3]) & (cx[None, :] >= b[0]) & (cx[None, :] <= b[2])].any()
                   for b in boxes]
            return f"{100 * np.mean(hit):.0f}%" if hit else "-"

        p1 = gt_and_title(tint(gray, D.astype(np.float32), (255, 0, 0), 0.55), boxes, sx, sy,
                          f"1) {W}x{H} px | DINO: grupos {chosen} ({100 * D.mean():.1f}%) | GT verde, pred vermelho, "
                          + ("regiões detectadas laranja" if a.crops == "det" else
                             f"crops ({a.crops}) azul" + ("" if a.crops != "run" else " Yes / cinza No")))
        own = None if a.crops == "run" else [] if a.crops == "det" else \
            (dino.crops_hull(plan, D.astype(np.float32)) if a.crops == "hull"
             else dino.crops_adaptive(plan, D.astype(np.float32)) if a.crops == "adaptive"
             else dino.crops_grid(plan, D.astype(np.float32)) if a.crops == "grid"
             else dino.crops(plan, D.astype(np.float32)))
        p1 = draw_run(p1, c, stem, sx, sy, W, H, own)
        hm = np.clip((m - np.percentile(m, 50)) / max(float(m.max() - np.percentile(m, 50)), 1e-12), 0, 1)
        hm_ = Image.fromarray(np.uint8(255 * hm)).resize(gray.size, Image.BILINEAR)
        p2 = Image.composite(Image.new("RGB", gray.size, (255, 220, 0)), gray, hm_.point(lambda v: v * 0.8))
        p2 = gt_and_title(p2, boxes, sx, sy, f"2) atenção do VLM ({c}) | top {100 * A.mean():.1f}% tocam GT {rec(A)}")
        # 3) todos os grupos do DINO, cada um com a nota de atenção; legenda embaixo
        col = PAL[lab % len(PAL)]
        p3 = Image.blend(gray, Image.fromarray(col).resize(gray.size, Image.NEAREST), 0.6)
        p3 = gt_and_title(p3, boxes, sx, sy, f"3) os {a.k} grupos do DINO (legenda embaixo: nota de atenção, "
                                             f"* = escolhido)")
        order = list(np.argsort(score)[::-1])
        rc = {j: rec(lab == j) for j in range(a.k)}
        val = {j: float(rc[j][:-1]) if rc[j] != "-" else -1 for j in range(a.k)}
        best = max(range(a.k), key=lambda j: val[j])
        ok_ = any(val[j] == val[best] for j in chosen)   # empate conta como acerto
        rows_ = [(j, f"grupo {j}{'*' if j in chosen else ''}: atenção {score[j]:.2e}"
                     f"{' (grande demais)' if score[j] < 0 else ''} | {100 * size[j]:.1f}% da imagem | GT tocados {rc[j]}")
                 for j in order]
        LH, per_col = 16, max(1, (a.k + 2) // 3)
        canvas = Image.new("RGB", (3 * gray.size[0] + 20, gray.size[1] + 10 + LH * per_col + 10), (255, 255, 255))
        for i, p in enumerate((p1, p2, p3)):
            canvas.paste(p, (i * (gray.size[0] + 10), 0))
        d = ImageDraw.Draw(canvas)
        cw = canvas.size[0] // 3
        for i, (j, t) in enumerate(rows_):
            x, y = 6 + (i // per_col) * cw, gray.size[1] + 10 + (i % per_col) * LH
            d.rectangle([x, y + 2, x + 12, y + 12], fill=tuple(int(v) for v in PAL[j % len(PAL)]))
            d.text((x + 18, y + 1), t, fill=(200, 0, 0) if j in chosen else (0, 0, 0))
        out_p = vis / f"{E.slug(c)}_{stem}.png"
        canvas.save(out_p)
        found += 1
        print(f"{out_p}  {len(own or [])} crops ({a.crops}) | escolhidos {chosen} (GT {rec(D)}) | grupo com mais GT: {best} ({rc[best]})"
              f"{'' if ok_ else '  <- atenção escolheu outro'}", flush=True)
if not found:
    print("nada salvo: nenhuma imagem com mapa no cache e imagem encontrada; confira --out, --map-side, --desc, --kw e --ann")