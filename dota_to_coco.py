"""Converte os rótulos do DOTA (caixas horizontais, pasta hbb/) para COCO, só para as imagens baixadas em images/.

Formato do DOTA: linhas 'x1 y1 x2 y2 x3 y3 x4 y4 classe dificuldade' (pode haver cabeçalho 'imagesource:...' e
'gsd:...', que é ignorado). A caixa COCO é o retângulo que envolve os 4 cantos. Objetos com dificuldade 1 ficam de
fora, como na avaliação oficial do DOTA (use --keep-difficult para mantê-los).

    python dota_to_coco.py --root data/dota_val
"""
import argparse, json
from collections import Counter
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="data/dota_val", help="pasta com images/ e hbb/")
ap.add_argument("--labels", default="hbb", help="subpasta dos rótulos (procura os .txt em qualquer nível)")
ap.add_argument("--out", default=None, help="padrão: <root>/dota_val_coco.json")
ap.add_argument("--keep-difficult", action="store_true")
a = ap.parse_args()
root = Path(a.root)
txt = {p.stem: p for p in (root / a.labels).rglob("*.txt")}
imgs = sorted((root / "images").glob("*.png"))
if not imgs:
    raise SystemExit(f"nenhuma imagem em {root / 'images'}")

cats, images, anns, count, skipped, missing = {}, [], [], Counter(), 0, []
for i, ip in enumerate(imgs, 1):
    with Image.open(ip) as im:
        W, H = im.size
    images.append({"id": i, "file_name": f"images/{ip.name}", "width": W, "height": H})
    lp = txt.get(ip.stem)
    if lp is None:
        missing.append(ip.name)
        continue
    for line in open(lp, errors="ignore"):
        t = line.split()
        if len(t) < 9:
            continue   # cabeçalho
        try:
            xy = [float(v) for v in t[:8]]
        except ValueError:
            continue
        name, diff = t[8], (int(t[9]) if len(t) > 9 and t[9].isdigit() else 0)
        if diff and not a.keep_difficult:
            skipped += 1
            continue
        xs, ys = xy[0::2], xy[1::2]
        x0, y0, x1, y1 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(W), max(xs)), min(float(H), max(ys))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        cid = cats.setdefault(name, len(cats) + 1)
        anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cid, "bbox": [x0, y0, x1 - x0, y1 - y0],
                     "area": (x1 - x0) * (y1 - y0), "iscrowd": 0})
        count[name] += 1

out = Path(a.out) if a.out else root / "dota_val_coco.json"
json.dump({"images": images, "annotations": anns,
           "categories": [{"id": c, "name": n} for n, c in sorted(cats.items(), key=lambda x: x[1])]}, open(out, "w"))
sizes = sorted(max(im["width"], im["height"]) for im in images)
print(f"{len(images)} imagens (lado maior: mín {sizes[0]}, mediana {sizes[len(sizes) // 2]}, máx {sizes[-1]} px), "
      f"{len(anns)} objetos, {skipped} difíceis ignorados -> {out}")
if missing:
    print(f"sem rótulo: {len(missing)} imagens (ex.: {missing[:3]})")
img_per = Counter()
for x in anns:
    img_per[(x["category_id"], x["image_id"])] = 1
per_cls_imgs = Counter(c for c, _ in img_per)
print(f"{'classe':<22}{'objetos':>9}{'imagens':>9}")
for n, c in sorted(cats.items(), key=lambda x: -count[x[0]]):
    print(f"{n:<22}{count[n]:>9}{per_cls_imgs[c]:>9}")