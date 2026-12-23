"""Escolha zero-shot do grupo do DINO por UMA pergunta ao VLM: um mosaico com amostras de cada grupo, numeradas.

Para cada unidade (imagem, classe) gravada com BG_DUMP: cada grupo do DINO vira uma linha do mosaico com até --per
amostras (componentes conexos do grupo, recortados da imagem original com margem). O VLM recebe o mosaico, o nome e a
descrição da classe, e responde o número da linha. A probabilidade de cada número vem dos logprobs do 1º token.
Nenhum exemplo anotado: só o nome e a descrição da classe (zero-shot).

Saída: <out>/mosaic_choice.json  {"<classe>__<stem>": [grupo escolhido]}  (para BG_FORCE_GROUPS) e mosaic_probs.jsonl.

    python mosaic_select.py results/problem/dump_ge20/groups data/dota_v10_full/val/images --desc dota_descriptions.json
"""
import argparse, base64, io, json, math, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("groups"); ap.add_argument("images")
ap.add_argument("--desc", required=True)
ap.add_argument("--domain", default="aerial image")
ap.add_argument("--img-fmt", default=None, help="nome da imagem a partir do stem, ex.: {stem}_w80.png (padrão: estilo DOTA)")
ap.add_argument("--out", default="results/problem/mosaic")
ap.add_argument("--per", type=int, default=4, help="amostras por grupo")
ap.add_argument("--tile", type=int, default=160)
ap.add_argument("--crop", type=int, default=224, help="lado (px da imagem original) de cada recorte")
ap.add_argument("--server-url", default="http://localhost:8000")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sample", default="spread", choices=["spread", "attn", "mix"], help="como escolher os recortes de cada grupo")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "mosaics").mkdir(exist_ok=True)
DESC = json.load(open(a.desc))
FONT = ImageFont.load_default(size=28) if hasattr(ImageFont, "load_default") else None


def samples(mask, sx, sy, rng):
    """até --per recortes (x1, y1, x2, y2 em px) de componentes do grupo, espalhados por tamanho"""
    cc, n = ndimage.label(mask)
    if n == 0:
        return []
    sl = ndimage.find_objects(cc)
    size = np.bincount(cc.ravel())[1:]
    idx = [i for i in np.argsort(size)[::-1] if size[i] >= 2] or list(np.argsort(size)[::-1])
    if len(idx) > a.per:   # espalhados: do maior ao menor, sem repetir
        pick = sorted(set(np.linspace(0, len(idx) - 1, a.per).round().astype(int)))
        idx = [idx[i] for i in pick]
    out_ = []
    for i in idx[:a.per]:
        r, c = sl[i]
        x1, x2, y1, y2 = c.start * sx, c.stop * sx, r.start * sy, r.stop * sy
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = min(max(1.5 * max(x2 - x1, y2 - y1), a.min_side), a.max_side)
        out_.append((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    return out_


def spread(pts, n, rng, pick=None):
    """n pontos espalhados (o mais longe dos já escolhidos)"""
    pick = list(pick or [])
    if not pick:
        pick = [pts[rng.randint(len(pts))]]
    while len(pick) < min(n, len(pts)):
        d = np.min([np.abs(pts - q).sum(1) for q in pick], axis=0)
        pick.append(pts[int(np.argmax(d))])
    return pick


def hottest(pts, g, n, sep):
    """n pontos de maior atenção, sem dois a menos de sep patches um do outro"""
    order = np.argsort(-g[pts[:, 0], pts[:, 1]])
    pick = []
    for i in order:
        q = pts[i]
        if all(np.abs(q - p_).max() >= sep for p_ in pick):
            pick.append(q)
            if len(pick) == n:
                break
    return pick


def centers(mask, rng, g, sep):
    """até --per centros (linha, coluna da grade) do grupo: --sample spread | attn | mix"""
    inner = ndimage.binary_erosion(mask)
    pts = np.argwhere(inner if inner.sum() >= a.per else mask)
    if len(pts) == 0:
        return []
    if a.sample == "attn":
        return hottest(pts, g, a.per, sep)
    if a.sample == "mix":
        return spread(pts, a.per, rng, hottest(pts, g, a.per // 2, sep))
    return spread(pts, a.per, rng)


def mosaic(img, lab, g):
    W, H = img.size; gh, gw = lab.shape; sx, sy = W / gw, H / gh
    rng = np.random.RandomState(a.seed)
    groups = [j for j in range(int(lab.max()) + 1) if (lab == j).any()]
    T, L, side = a.tile, 56, a.crop
    M = Image.new("RGB", (L + a.per * (T + 6), len(groups) * (T + 6)), (255, 255, 255))
    d = ImageDraw.Draw(M)
    gray = Image.new("RGB", (T, T), (128, 128, 128))
    for row, j in enumerate(groups):
        y = row * (T + 6)
        d.text((10, y + T // 2 - 16), str(row + 1), fill=(0, 0, 0), font=FONT)
        m = lab == j
        for k, (r, c) in enumerate(centers(m, rng, g, max(1, int(side / sx / 2)))):
            cx, cy = (c + 0.5) * sx, (r + 0.5) * sy
            box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
            t = img.crop(box).resize((T, T), Image.BICUBIC)
            # só o grupo visível: o resto em cinza (máscara da grade recortada na mesma janela)
            g0, g1 = box[0] / sx, box[2] / sx
            h0, h1 = box[1] / sy, box[3] / sy
            mk = Image.fromarray(np.uint8(255 * m)).transform((T, T), Image.EXTENT, (g0, h0, g1, h1), Image.NEAREST)
            M.paste(Image.composite(t, gray, mk), (L + k * (T + 6), y))
    return M, groups


def ask(M, cls, n):
    buf = io.BytesIO(); M.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    d = DESC.get(cls, cls)
    text = (f"The image shows {n} numbered rows. Each row shows sample patches cut from one {a.domain}, all from the "
            f"same kind of region (gray = other regions, ignore it). Which row shows {cls} ({d})? Answer with the row number only.")
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                      {"type": "text", "text": text}]}],
            "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False}}
    for k in range(5):
        try:
            req = urllib.request.Request(a.server_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            ch = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]
            top = ch["logprobs"]["content"][0]["top_logprobs"]
            pr = {i: 0.0 for i in range(1, n + 1)}
            for t in top:
                s = t["token"].strip()
                if s.isdigit() and 1 <= int(s) <= n:
                    pr[int(s)] += math.exp(t["logprob"])
            return pr
        except Exception as e:   # noqa: BLE001
            print("  erro no servidor, tentando de novo:", str(e)[:120], flush=True)
            time.sleep(5 * (k + 1))
    return None


def one(p):
    z = np.load(p)
    cls_slug, stem = p.stem.split("__", 1)
    cls = next((c for c in DESC if re.sub(r"[^A-Za-z0-9]+", "_", c).strip("_") == cls_slug), cls_slug.replace("_", "-"))
    name = a.img_fmt.format(stem=stem) if a.img_fmt else stem.split("_", 1)[1] + ".jpg"
    img = Image.open(Path(a.images) / name).convert("RGB")
    M, groups = mosaic(img, z["lab"], z["g"])
    M.save(out / "mosaics" / f"{p.stem}.jpg", quality=85)
    t0 = time.perf_counter(); pr = ask(M, cls, len(groups)); dt = time.perf_counter() - t0
    if pr is None:
        return p.stem, None, None, dt
    best = max(pr, key=pr.get)
    return p.stem, groups[best - 1], {str(groups[i - 1]): v for i, v in pr.items()}, dt


files = sorted(Path(a.groups).glob("*.npz"))
t0 = time.perf_counter(); choice, n_ok = {}, 0
with ThreadPoolExecutor(a.workers) as ex, open(out / "mosaic_probs.jsonl", "w") as fh:
    for i, (unit, j, pr, dt) in enumerate(ex.map(one, files), 1):
        if j is not None:
            choice[unit] = [int(j)]; n_ok += 1
        fh.write(json.dumps({"unit": unit, "group": j, "p": pr, "sec": dt}) + "\n")
        if i % 20 == 0 or i == len(files):
            print(f"{i}/{len(files)} ({time.perf_counter() - t0:.0f} s)", flush=True)
json.dump(choice, open(out / "mosaic_choice.json", "w"))
print(f"{n_ok} de {len(files)} unidades com escolha; {time.perf_counter() - t0:.0f} s; {len(files)} chamadas ao VLM")
