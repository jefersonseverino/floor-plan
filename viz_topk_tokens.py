"""Desenha o mapa de atenção da descrição usando só as top-k palavras (cabeças de --heads).

Mesmo desenho e mesmo cálculo do viz_attention.py; a diferença é que o mapa usa só as top-k palavras.
Por planta e classe, UMA passada (Hugging Face), prompt [imagem][descrição][pergunta]. Cada token da descrição é uma
query; os pedaços de token são juntados em palavras inteiras ("vari" + "ants" = "variants"), cada palavra com o seu
mapa (média das cabeças, normalizado para somar 1). As top-k palavras são as que mais atenção colocam na imagem
(soma da atenção nos tokens de imagem), entre as de conteúdo (alfabéticas, >= 3 letras, fora das listas STOP e
SKIP). O mapa é a média dos mapas dessas palavras. Não usa GT para escolher e não proíbe nenhuma palavra.

Salva <out>/<classe>/<planta>.png: a planta clareada, com ZOOM na janela com mais objetos da classe (--zoom full
mostra a planta inteira), os 20% mais fortes da atenção em amarelo/vermelho e as caixas GT em verde. O título traz a %
da atenção dentro das caixas e o attention ratio, e as palavras escolhidas. --compare acrescenta o painel com TODAS
as palavras (o mapa do viz_attention.py). --weight mass pondera cada palavra pela sua massa de atenção, que é o que
o recursive_zoom faz com --map-heads (padrão: peso igual, como no viz_attention.py).

    python viz_topk_tokens.py --ann PID2Graph/Complete/pid_val_coco.json --desc learned_prompts/descriptions.json \
        --heads results/heads_sel/top_heads.json --image "Dataset PID/337.png" --topk 10
"""
import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import dilution_test as BD
import eval_fewshot_pid as E
import head_analysis as HA
from learn_grounded_prompts import QUESTION, SKIP, Model, merge_pieces

try:
    from eval_iou import load_coco
except ImportError:
    load_coco = E.load_coco

Image.MAX_IMAGE_PIXELS = None


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def ascii_(t):
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()


def sample_map(m, region, W, H, outw, outh):
    """Amostra o mapa [gh, gw] (que cobre a planta inteira W x H) na região (x0, y0, x1, y1), bilinear."""
    gh, gw = m.shape
    x0, y0, x1, y1 = region
    gx = np.clip((x0 + (np.arange(outw) + 0.5) / outw * (x1 - x0)) / W * gw - 0.5, 0, gw - 1)
    gy = np.clip((y0 + (np.arange(outh) + 0.5) / outh * (y1 - y0)) / H * gh - 0.5, 0, gh - 1)
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    ix1, iy1 = np.minimum(ix + 1, gw - 1), np.minimum(iy + 1, gh - 1)
    wx, wy = (gx - ix)[None, :], (gy - iy)[:, None]
    top = m[iy][:, ix] * (1 - wx) + m[iy][:, ix1] * wx
    bot = m[iy1][:, ix] * (1 - wx) + m[iy1][:, ix1] * wx
    return top * (1 - wy) + bot * wy


def render(plan, m, boxes, region, outw, top_pct):
    """Região da planta clareada + atenção acima do percentil top_pct + caixas GT em verde."""
    W, H = plan.size
    x0, y0, x1, y1 = region
    outh = max(1, int(round(outw * (y1 - y0) / (x1 - x0))))
    base = np.asarray(plan.crop(tuple(int(v) for v in region)).resize((outw, outh), Image.LANCZOS).convert("L"),
                      dtype=np.float32)
    img = np.repeat((255 - 0.55 * (255 - base))[..., None], 3, axis=-1)
    mn = np.asarray(m, dtype=np.float32)
    mn = mn / max(float(mn.max()), 1e-30)
    t = float(np.percentile(mn, top_pct))
    s = np.clip((sample_map(mn, region, W, H, outw, outh) - t) / max(1 - t, 1e-6), 0, 1)
    col = np.stack([np.full_like(s, 255), 255 * (1 - s), np.zeros_like(s)], axis=-1)   # amarelo -> vermelho
    al = 0.85 * s[..., None]
    out = Image.fromarray((img * (1 - al) + col * al).astype(np.uint8))
    d = ImageDraw.Draw(out)
    sx, sy = outw / (x1 - x0), outh / (y1 - y0)
    for bx1, by1, bx2, by2 in boxes:
        if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
            continue
        d.rectangle([(bx1 - x0) * sx, (by1 - y0) * sy, (bx2 - x0) * sx, (by2 - y0) * sy], outline=(0, 160, 0), width=2)
    return out


def panel(img, lines):
    f = font(15)
    head = 8 + 20 * len(lines)
    out = Image.new("RGB", (img.width, img.height + head), "white")
    out.paste(img, (0, head))
    d = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        d.text((6, 4 + 20 * i), ascii_(ln), fill="black", font=f)
    return out


def row(panels, gap=8):
    W = sum(p.width for p in panels) + gap * (len(panels) - 1)
    out = Image.new("RGB", (W, max(p.height for p in panels)), "white")
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + gap
    return out


def box_cells(boxes, W, H, gh, gw):
    cells = []
    for x1, y1, x2, y2 in boxes:
        r0, c0 = int(y1 // (H / gh)), int(x1 // (W / gw))
        cells.append((r0, c0, max(r0 + 1, min(gh, int(np.ceil(y2 / (H / gh))))),
                      max(c0 + 1, min(gw, int(np.ceil(x2 / (W / gw)))))))
    return cells


def inside_stats(m, cells):
    """(% da atenção dentro das caixas, % da grade coberta pelas caixas)."""
    mask = np.zeros(m.shape, dtype=bool)
    for r0, c0, r1, c1 in cells:
        mask[r0:r1, c0:c1] = True
    return float(m[mask].sum() / max(float(m.sum()), 1e-30)), float(mask.mean())


def auto_region(boxes, W, H, frac):
    """Janela (frac da largura e da altura) com mais centros de caixa; sem caixas, a planta inteira."""
    if not boxes or frac >= 1:
        return (0, 0, W, H)
    c = np.array([((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes])
    rw, rh = W * frac, H * frac
    best, reg = -1, (0, 0, rw, rh)
    for x0 in np.linspace(0, W - rw, 11):
        for y0 in np.linspace(0, H - rh, 11):
            n = int(((c[:, 0] >= x0) & (c[:, 0] <= x0 + rw) & (c[:, 1] >= y0) & (c[:, 1] <= y0 + rh)).sum())
            if n > best:
                best, reg = n, (x0, y0, x0 + rw, y0 + rh)
    return reg


def word_data(M, heads, plan, cls, desc):
    """Uma passada do modelo -> [(palavra inteira, mapa [gh, gw], massa)], gh, gw.
    O mapa de cada palavra é a média das cabeças, cada uma normalizada para somar 1 (como em Model.word_maps); a massa
    é a atenção total que a palavra coloca na imagem (média das cabeças); pedaços de token são juntados na palavra."""
    gh, gw = M.diag(plan, QUESTION.replace("{cls}", cls), f'\nWhat a "{cls}" symbol looks like: {desc}\n')
    raw = [np.asarray(BD._ATTQ[hd].numpy(), dtype=np.float64) for hd in heads]   # cada [n_tokens, n_img]
    mass = np.mean([r.sum(1) for r in raw], axis=0)
    maps = np.mean([r / np.maximum(r.sum(1, keepdims=True), 1e-30) for r in raw], axis=0)
    items = [(w, np.concatenate([maps[i], [mass[i]]])) for i, w in enumerate(M.diag.words)]   # massa: último valor
    merged = merge_pieces(desc, items)
    return [(w, v[:-1].reshape(gh, gw), float(v[-1])) for w, v in merged], gh, gw


def combine(sel, weight):
    maps = np.stack([m for _, m, _ in sel])
    if weight == "mass":
        w = np.array([ms for _, _, ms in sel])
        return (maps * w[:, None, None]).sum(0) / max(float(w.sum()), 1e-30)
    return maps.mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO das plantas")
    ap.add_argument("--desc", required=True, help="descriptions.json")
    ap.add_argument("--heads", required=True, help="top_heads.json do head_analysis.py")
    ap.add_argument("--n-heads", type=int, default=3)
    ap.add_argument("--image", default=None, help="Plantas (file_name do COCO ou o final dele), separadas por vírgula")
    ap.add_argument("--plants", default=None, help="Ou um json com a lista de plantas")
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--topk", default="10", help="Quantas palavras (um número; vários, separados por vírgula, dão um painel cada)")
    ap.add_argument("--compare", action="store_true", help="Acrescenta o painel com TODAS as palavras")
    ap.add_argument("--weight", choices=["equal", "mass"], default="equal",
                    help="equal = cada palavra pesa igual (como no viz_attention.py); mass = pesa pela massa de atenção")
    ap.add_argument("--zoom", default="auto", help='"auto", "full" ou x0,y0,x1,y1 em frações da planta (0 a 1)')
    ap.add_argument("--zoom-frac", type=float, default=0.25, help="auto: tamanho da janela (fração da planta)")
    ap.add_argument("--no-gt", action="store_true", help="Não desenha as caixas GT")
    ap.add_argument("--keep-width", type=float, default=0.8)
    ap.add_argument("--panel-w", type=int, default=720, help="Largura de cada painel em px")
    ap.add_argument("--top-pct", type=float, default=80, help="Mostra só a atenção acima deste percentil do mapa")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", default="results/viz_topk")
    a = ap.parse_args()
    if not a.image and not a.plants:
        sys.exit("passe --image (nomes separados por vírgula) ou --plants (json com a lista)")

    out, kw = Path(a.out), a.keep_width
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
    heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
    topks = sorted({int(k) for k in a.topk.split(",") if k.strip()})
    stopw = set(BD.STOP) | set(SKIP)

    coco = json.load(open(a.ann))
    roots = [None, Path(a.ann).parent]
    names = [n.strip() for n in a.image.split(",")] if a.image else json.load(open(a.plants))
    imgs = []
    for nm in names:
        m = [im for im in coco["images"] if im["file_name"] == nm] or \
            [im for im in coco["images"] if im["file_name"].endswith(nm)]
        if len(m) != 1:
            sys.exit(f"planta '{nm}' corresponde a {len(m)} imagem(ns) do COCO")
        imgs.append(m[0])

    M = Model(a.model, heads)
    print(f"cabeças {['L%dH%d' % hd for hd in heads]}; top-{','.join(map(str, topks))} palavras da descrição "
          f"(as que mais atenção colocam na imagem), pesos: {a.weight}", flush=True)

    summary, chosen = defaultdict(list), {}
    for im in imgs:
        name, stem = im["file_name"], E.out_stem(im["file_name"])
        path = E.resolve_img(name, roots)
        if kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        boxes = defaultdict(list)
        for x in load_coco(coco, image_id=im["id"]):
            b = x["bbox"]
            if (b[0] + b[2]) / 2 <= kw * 1000:
                boxes[E.norm_label(x["label"])].append((b[0] / kw / 1000 * W, b[1] / 1000 * H,
                                                        min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H))
        for cls in classes:
            if cls not in descs or not (boxes.get(cls) or a.no_gt):
                continue
            words, gh, gw = word_data(M, heads, plan, cls, descs[cls])
            cand = sorted([t for t in words if t[0].isalpha() and len(t[0]) >= 3 and t[0] not in stopw],
                          key=lambda t: -t[2])
            chosen[f"{name}|{cls}"] = {"ranked_words": [(w, ms) for w, _, ms in cand[:max(topks)]],
                                       "n_words": len(words)}
            bx = boxes.get(cls, [])
            cells = box_cells(bx, W, H, gh, gw) if bx else []
            if a.zoom == "full":
                region = (0, 0, W, H)
            elif a.zoom == "auto":
                region = auto_region(bx, W, H, a.zoom_frac)
            else:
                f0, f1, f2, f3 = [float(v) for v in a.zoom.split(",")]
                region = (f0 * W, f1 * H, f2 * W, f3 * H)
            variants = ([("todas as palavras", combine(words, a.weight), f"{len(words)} palavras")] if a.compare else []) + \
                       [(f"top-{k} palavras", combine(cand[:k], a.weight), ", ".join(w for w, _, _ in cand[:k]))
                        for k in topks]
            tag = f"zoom {int(region[0])},{int(region[1])}-{int(region[2])},{int(region[3])} px"
            pans, meas = [], []
            for label, m, extra in variants:
                if cells:
                    ratio = float(HA.attention_ratio(m[None], cells)[0])
                    pin, cov = inside_stats(m, cells)
                    summary[label].append(ratio)
                    title = f"{cls} - {label}: {100 * pin:.0f}% da atencao nas caixas, ratio {ratio:.1f}"
                    meas.append(f"{label}: {100 * pin:.0f}% nas caixas, ratio {ratio:.1f}")
                else:
                    title = f"{cls} - {label}"
                pans.append(panel(render(plan, m, [] if a.no_gt else bx, region, a.panel_w, a.top_pct),
                                  [title, extra[:95], f"{name} | {tag}"]))
            dest = out / cls
            dest.mkdir(parents=True, exist_ok=True)
            row(pans).save(dest / f"{stem}.png")
            print(f"[{cls}] {name}: grade {gw}x{gh}; " + ("; ".join(meas) if meas else ""), flush=True)
            print("      palavras escolhidas: " + ", ".join(f"{w} {ms:.2f}" for w, _, ms in cand[:max(topks)]), flush=True)
            print(f"      salvo: {dest / (stem + '.png')}", flush=True)

    if summary:
        print("\nattention ratio médio (1 = acaso):")
        for label, v in summary.items():
            print(f"  {label:<20} {np.mean(v):.2f}  ({len(v)} medidas)")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(chosen, open(out / "tokens.json", "w"), indent=1)


if __name__ == "__main__":
    main()