"""Mosaico para escolher o grupo do DINO com UMA pergunta ao VLM (zero-shot). Mesma construção do mosaic_select.py:
cada grupo vira uma linha numerada com --per recortes da própria imagem (lado `crop` px da imagem original, reduzidos
para `tile`), o que não é do grupo em cinza. sample = attn: os patches de maior atenção do grupo, separados entre si."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

FONT = ImageFont.load_default(size=28) if hasattr(ImageFont, "load_default") else None


def _spread(pts, n, rng, pick=None):
    pick = list(pick or [])
    if not pick:
        pick = [pts[rng.randint(len(pts))]]
    while len(pick) < min(n, len(pts)):
        d = np.min([np.abs(pts - q).sum(1) for q in pick], axis=0)
        pick.append(pts[int(np.argmax(d))])
    return pick


def _hottest(pts, g, n, sep):
    order = np.argsort(-g[pts[:, 0], pts[:, 1]])
    pick = []
    for i in order:
        q = pts[i]
        if all(np.abs(q - p_).max() >= sep for p_ in pick):
            pick.append(q)
            if len(pick) == n:
                break
    return pick


def _centers(mask, rng, g, sep, per, sample):
    inner = ndimage.binary_erosion(mask)
    pts = np.argwhere(inner if inner.sum() >= per else mask)
    if len(pts) == 0:
        return []
    if sample == "attn":
        return _hottest(pts, g, per, sep)
    if sample == "mix":
        return _spread(pts, per, rng, _hottest(pts, g, per // 2, sep))
    return _spread(pts, per, rng)


def build(img, lab, g, per=4, tile=160, crop=224, sample="attn", seed=0):
    """-> (imagem do mosaico, lista de grupos na ordem das linhas 1..n)"""
    W, H = img.size; gh, gw = lab.shape; sx, sy = W / gw, H / gh
    rng = np.random.RandomState(seed)
    groups = [j for j in range(int(lab.max()) + 1) if (lab == j).any()]
    T, L, side = tile, 56, crop
    M = Image.new("RGB", (L + per * (T + 6), len(groups) * (T + 6)), (255, 255, 255))
    d = ImageDraw.Draw(M)
    gray = Image.new("RGB", (T, T), (128, 128, 128))
    for row, j in enumerate(groups):
        y = row * (T + 6)
        d.text((10, y + T // 2 - 16), str(row + 1), fill=(0, 0, 0), font=FONT)
        m = lab == j
        for k, (r, c) in enumerate(_centers(m, rng, g, max(1, int(side / sx / 2)), per, sample)):
            cx, cy = (c + 0.5) * sx, (r + 0.5) * sy
            box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
            t = img.crop(box).resize((T, T), Image.BICUBIC)
            mk = Image.fromarray(np.uint8(255 * m)).transform(
                (T, T), Image.EXTENT, (box[0] / sx, box[1] / sy, box[2] / sx, box[3] / sy), Image.NEAREST)
            M.paste(Image.composite(t, gray, mk), (L + k * (T + 6), y))
    return M, groups


def prompt(n, domain, cls, desc):
    return (f"The image shows {n} numbered rows. Each row shows sample patches cut from one {domain}, all from the "
            f"same kind of region (gray = other regions, ignore it). Which row shows {cls} ({desc})? "
            f"Answer with the row number only.")


def row_probs(top_logprobs, n):
    """logprobs do 1º token -> {linha: prob}"""
    import math
    pr = {i: 0.0 for i in range(1, n + 1)}
    for t in top_logprobs:
        s = t["token"].strip()
        if s.isdigit() and 1 <= int(s) <= n:
            pr[int(s)] += math.exp(t["logprob"])
    return pr
