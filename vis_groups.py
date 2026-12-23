"""Visualização das decisões da configuração comum + agrupamento (sem VLM: tudo lido de arquivos já salvos).

Uma figura por unidade (imagem, classe), 4 painéis:
  1. Atenção TAD da classe (o mapa que escolhe o grupo).
  2. Os 8 grupos do DINO, cada um com uma cor; o escolhido em destaque. Legenda: área do grupo e nota de atenção
     (média do mapa no grupo / média da imagem), em ordem de nota; * = escolhido.
  3. O grupo escolhido (vermelho), as manchas (amarelo fino) e as janelas depois do agrupamento: verde = passou na
     pergunta Sim/Não, cinza = descartada, azul = grande demais para perguntar (zoom direto).
  4. Resultado: regiões onde o VLM detectou (azul fino), GT (verde), predições finais (vermelho).

  5. (opcional, VIS_FULL=<rodada full>) o resultado da busca na imagem inteira, para comparar.

Uso: python vis_groups.py <dump dos grupos> <rodada> <saída> [classe ...]
  ex.: python vis_groups.py results/large/dota_pack_dump/groups results/large/dota_comum_pack results/large/vis_pack
Variáveis: VIS_ANN (anotações), VIS_KW (--keep-width), VIS_TAU (limiar da pergunta da janela), VIS_FULL,
VIS_UNITS (lista "classe__stem" separada por vírgula, para só alguns exemplos).
"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import eval_fewshot_pid as E

Image.MAX_IMAGE_PIXELS = None
DUMP, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ONLY = set(sys.argv[4:])
ANN = os.environ.get("VIS_ANN", "data/dota_v10/dota_val_no0304sv_coco.json")
TAU = float(os.environ.get("VIS_TAU", 0.5))
FULL = Path(os.environ["VIS_FULL"]) if os.environ.get("VIS_FULL") else None
UNITS = set(filter(None, os.environ.get("VIS_UNITS", "").split(",")))
KW = float(os.environ.get("VIS_KW", 1.0))
_, PAD, BGMIN, GAP, HMIN, PACK, ASK = 1.0, 1, 256, 2, 3, 1536, 2.0 * 768   # mesmos parâmetros da rodada
SIDE = 720                                                                  # lado de cada painel
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
PAL = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
                (70, 240, 240), (240, 50, 230)], np.uint8)
OUT.mkdir(parents=True, exist_ok=True)

coco = json.load(open(ANN)); byname = {E.out_stem(i["file_name"]): i for i in coco["images"]}
roots = [None, Path(ANN).parent]
preds = {(d["cls"], d["stem"]): d for d in map(json.loads, open(RUN / "preds.jsonl"))}
preds_full = {(d["cls"], d["stem"]): d for d in map(json.loads, open(FULL / "preds.jsonl"))} if FULL else {}
asked = defaultdict(list)
for d in map(json.loads, open(RUN / "bg_pyes.jsonl")):
    asked[(d["cls"], d["stem"])].append(d)


def blobs(S, W, H):
    """Igual ao crops_hull do recursive_zoom.py (modo areas)."""
    sel = S >= 0.5
    near = ndimage.binary_dilation(sel, structure=np.ones((3, 3)), iterations=GAP)
    lab, nl = ndimage.label(near, structure=np.ones((3, 3)))
    fx, fy = W / S.shape[1], H / S.shape[0]; res = []
    for k in range(1, nl + 1):
        ys, xs = np.nonzero(sel & (lab == k))
        if len(ys) < HMIN:
            continue
        x0, x1 = (xs.min() - PAD) * fx, (xs.max() + 1 + PAD) * fx
        y0, y1 = (ys.min() - PAD) * fy, (ys.max() + 1 + PAD) * fy
        if x1 - x0 < BGMIN: x0, x1 = (x0 + x1 - BGMIN) / 2, (x0 + x1 + BGMIN) / 2
        if y1 - y0 < BGMIN: y0, y1 = (y0 + y1 - BGMIN) / 2, (y0 + y1 + BGMIN) / 2
        res.append([int(max(0, x0)), int(max(0, y0)), int(np.ceil(min(W, x1))), int(np.ceil(min(H, y1)))])
    return res


def pack(crops):
    """Igual ao --bg-pack do recursive_zoom.py."""
    cur = [list(c) for c in crops]; merged = True
    while merged:
        merged = False; cur.sort(key=lambda c: (c[1], c[0]))
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                u = [min(cur[i][0], cur[j][0]), min(cur[i][1], cur[j][1]), max(cur[i][2], cur[j][2]), max(cur[i][3], cur[j][3])]
                if max(u[2] - u[0], u[3] - u[1]) <= PACK:
                    cur[i] = u; del cur[j]; merged = True; break
            if merged: break
    return cur


def heat(v):
    """0..1 -> preto-vermelho-amarelo-branco."""
    v = np.clip(v, 0, 1)[..., None]
    return (255 * np.concatenate([np.clip(3 * v, 0, 1), np.clip(3 * v - 1, 0, 1), np.clip(3 * v - 2, 0, 1)], -1)).astype(np.uint8)


def up(a, w, h, nearest=True):
    return np.asarray(Image.fromarray(a).resize((w, h), Image.NEAREST if nearest else Image.BILINEAR))


def caption(img, lines, title):
    pad = 26 + 20 * 4   # cabeçalho de altura fixa: as imagens dos 4 painéis ficam alinhadas
    c = Image.new("RGB", (img.width, img.height + pad), (255, 255, 255)); c.paste(img, (0, pad))
    d = ImageDraw.Draw(c); d.text((8, 4), title, fill=(0, 0, 0), font=BOLD)
    for i, (t, col) in enumerate(lines):
        d.text((8, 26 + 20 * i), t, fill=col, font=FONT)
    return c


done = 0
for f in sorted(DUMP.glob("*.npz")):
    cls_slug, stem = f.stem.split("__")
    z = np.load(f); lab, g, size, score = z["lab"], z["g"], z["size"], z["score"]
    im = byname[stem]; cls = next(c for c in {k[0] for k in preds} if E.slug(c) == cls_slug)
    if (ONLY and cls not in ONLY) or (UNITS and f.stem not in UNITS):
        continue
    with Image.open(RUN / "cropped" / f"{stem}_w{int(round(KW * 100))}.png" if KW < 1
                    else E.resolve_img(im["file_name"], roots)) as src:
        plan = src.convert("RGB")
    W, H = plan.size; s = SIDE / max(W, H); w, h = max(1, round(W * s)), max(1, round(H * s))
    base = np.asarray(plan.resize((w, h), Image.LANCZOS)).astype(np.float32)
    gh, gw = lab.shape; order = np.argsort(score)[::-1]; ch = int(order[0])
    rel = score / max(float(g.mean()), 1e-30)
    gt =[[b[0] / gw * W, b[1] / gh * H, b[2] / gw * W, b[3] / gh * H] for b in z["gt"]]
    sc = lambda r: [r[0] * s, r[1] * s, r[2] * s, r[3] * s]

    # 1. atenção
    gn = g / max(float(np.percentile(g, 99.5)), 1e-30)
    p1 = Image.fromarray((0.35 * base + 0.65 * up(heat(gn), w, h, False)).astype(np.uint8))
    d1 = ImageDraw.Draw(p1)
    for b in gt: d1.rectangle(sc(b), outline=(0, 255, 0), width=1)
    p1 = caption(p1, [("brilho = atenção TAD da classe; verde = GT", (60, 60, 60))], "1. Atenção")

    # 2. grupos do DINO
    col = up(PAL[lab], w, h)
    chm = up((lab == ch).astype(np.uint8) * 255, w, h) > 0
    mix = np.where(chm[..., None], 0.25 * base + 0.75 * col, 0.65 * base + 0.35 * col)
    p2 = Image.fromarray(mix.astype(np.uint8)); d2 = ImageDraw.Draw(p2)
    edge = chm ^ ndimage.binary_erosion(chm, iterations=2)
    arr = np.asarray(p2).copy(); arr[edge] = (255, 255, 255); p2 = Image.fromarray(arr); d2 = ImageDraw.Draw(p2)
    for b in gt: d2.rectangle(sc(b), outline=(0, 0, 0), width=1)
    leg = [(("* " if j == ch else "  ") + f"grupo {j}: área {100 * size[j]:4.1f}%  nota {rel[j]:4.2f}x média"
            + ("   <- escolhido" if j == ch else ""), tuple(int(x * 0.8) for x in PAL[j])) for j in order[:4]]
    p2 = caption(p2, leg, "2. Grupos do DINO (k=8), em ordem de atenção")

    # 3. manchas, janelas e pergunta Sim/Não
    S = (lab == ch).astype(np.float32)
    bl = blobs(S, W, H); win = pack(bl)
    tint = np.where(chm[..., None], 0.5 * base + 0.5 * np.array([255, 40, 40]), 0.55 * base + 0.45 * 255)
    p3 = Image.fromarray(tint.astype(np.uint8)); d3 = ImageDraw.Draw(p3)
    for b in bl: d3.rectangle(sc(b), outline=(240, 200, 0), width=1)
    q = {tuple(x["crop"]): x["p"] for x in asked.get((cls, stem), [])}
    npass = nfail = nbig = 0
    for r in win:
        p = q.get(tuple(r))
        if p is None:
            colr, nbig = (0, 90, 255), nbig + 1
        elif p >= TAU:
            colr, npass = (0, 170, 0), npass + 1
        else:
            colr, nfail = (40, 40, 40), nfail + 1
        d3.rectangle(sc(r), outline=colr, width=3)
        r0, c0 = int(r[1] / H * gh), int(r[0] / W * gw)
        am = g[r0:max(int(np.ceil(r[3] / H * gh)), r0 + 1), c0:max(int(np.ceil(r[2] / W * gw)), c0 + 1)].sum() / max(float(g.sum()), 1e-30)
        d3.text((r[0] * s + 4, r[1] * s + 3), (f"P={p:.2f} " if p is not None else "") + f"at={100 * am:.0f}%",
                fill=colr, font=FONT, stroke_width=2, stroke_fill=(255, 255, 255))
    p3 = caption(p3, [(f"{len(bl)} manchas (amarelo) -> {len(win)} janelas: {npass} passaram (verde), "
                       f"{nfail} descartadas (preto), {nbig} zoom direto (azul)", (60, 60, 60)),
                      ("P = P(Yes) da janela; at = % da atenção da imagem dentro da janela", (60, 60, 60))],
                 f"3. Manchas e pergunta Sim/Não (descarta se P(Yes) < {TAU:g})")

    # 4. resultado (e 5. o da imagem inteira)
    def result(pr, title):
        p4 = Image.fromarray(base.astype(np.uint8)); d4 = ImageDraw.Draw(p4)
        for rg, _ in pr["regions"]: d4.rectangle(sc(rg), outline=(0, 120, 255), width=1)
        pb = [[q_["bbox"][0] / 1000 * W / KW, q_["bbox"][1] / 1000 * H, q_["bbox"][2] / 1000 * W / KW,
               q_["bbox"][3] / 1000 * H] for q_ in pr["preds"]]
        for b in gt: d4.rectangle(sc(b), outline=(0, 230, 0), width=2)
        for b in pb: d4.rectangle(sc(b), outline=(255, 0, 0), width=1)
        used, tp = set(), 0
        for b in gt:
            best = max(((E.iou(b, x), i) for i, x in enumerate(pb) if i not in used), default=(0, -1))
            if best[0] >= 0.5: used.add(best[1]); tp += 1
        return caption(p4, [(f"GT {len(gt)} (verde), predições {len(pb)} (vermelho), acertos {tp}",  (60, 60, 60)),
                            (f"{len(pr['regions'])} regiões de detecção (azul)", (60, 60, 60))], title), tp
    p4, tp = result(preds.get((cls, stem), {"preds": [], "regions": []}), "4. Resultado (DINO + atenção)")
    ps = [p1, p2, p3, p4]
    if FULL:
        p5, tpf = result(preds_full.get((cls, stem), {"preds": [], "regions": []}), "5. Resultado da imagem inteira (full)")
        ps.append(p5)
    Hh = max(p.height for p in ps)
    fig = Image.new("RGB", (sum(p.width for p in ps) + 30, Hh + 40), (255, 255, 255))
    ImageDraw.Draw(fig).text((10, 8), f"{cls}  |  {stem}  ({W}x{H})  |  recall {tp}/{len(gt)}" + (f"  (full: {tpf}/{len(gt)})" if FULL else ""), fill=(0, 0, 0), font=BOLD)
    x = 0
    for p in ps:
        fig.paste(p, (x, 40)); x += p.width + 10
    fig.save(OUT / f"{cls_slug}__{stem}.jpg", quality=88)
    done += 1
print(f"{done} figuras em {OUT}")
