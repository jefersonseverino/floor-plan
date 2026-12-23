"""Baixa a validação do DOTA (finedet/dota no Hugging Face), sorteia N imagens e grava imagens + COCO.

As caixas já vêm em COCO ([x, y, w, h] em pixels), tiradas dos polígonos oficiais. Objetos com difficult=1 ficam de fora,
como na avaliação oficial (use --keep-difficult para mantê-los). Imagens na resolução original (JPEG).

    python dota_hf_to_coco.py --n 40 --out data/dota_v10
"""
import argparse, json, random
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", default="finedet/dota")
ap.add_argument("--config", default="v1.0")
ap.add_argument("--split", default="validation")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/dota_v10")
ap.add_argument("--keep-difficult", action="store_true")
a = ap.parse_args()

from datasets import load_dataset
ds = load_dataset(a.repo, a.config, split=a.split)
print(ds)
print("colunas:", ds.features)

# nomes das classes: ClassLabel dentro de objects
names = None
obj_f = ds.features.get("objects")
try:
    cat_f = obj_f["category"] if isinstance(obj_f, dict) else obj_f.feature["category"]
    names = getattr(cat_f, "names", None) or getattr(getattr(cat_f, "feature", None), "names", None)
except (KeyError, TypeError, AttributeError):
    pass
if not names:
    raise SystemExit("não achei os nomes das classes em ds.features['objects']['category']; me mande o print acima")


def objects_of(row):
    """objects pode vir como dict de listas ou lista de dicts."""
    o = row["objects"]
    if isinstance(o, dict):
        keys = list(o.keys())
        return [dict(zip(keys, vals)) for vals in zip(*[o[k] for k in keys])]
    return o


out = Path(a.out)
(out / "images").mkdir(parents=True, exist_ok=True)
idx = list(range(len(ds)))
random.Random(a.seed).shuffle(idx)
images, anns, count, imgs_per, skipped = [], [], Counter(), Counter(), 0
for i, k in enumerate(idx[:a.n], 1):
    row = ds[k]
    img = row["image"].convert("RGB")
    W, H = img.size
    fn = f"images/dota_{k:04d}.jpg"
    img.save(out / fn, quality=95)
    images.append({"id": i, "file_name": fn, "width": W, "height": H})
    seen = set()
    for o in objects_of(row):
        if int(o.get("difficult", 0) or 0) and not a.keep_difficult:
            skipped += 1
            continue
        x, y, w, h = [float(v) for v in o["bbox"]]
        if w < 1 or h < 1:
            continue
        c = int(o["category"])
        anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1, "bbox": [x, y, w, h],
                     "area": w * h, "iscrowd": 0})
        count[names[c]] += 1
        seen.add(names[c])
    for n in seen:
        imgs_per[n] += 1
    print(f"[{i}/{a.n}] {fn} {W}x{H}", flush=True)

json.dump({"images": images, "annotations": anns,
           "categories": [{"id": c + 1, "name": n} for c, n in enumerate(names)]},
          open(out / "dota_val_coco.json", "w"))
sizes = sorted(max(im["width"], im["height"]) for im in images)
print(f"\n{len(images)} imagens (lado maior: mín {sizes[0]}, mediana {sizes[len(sizes) // 2]}, máx {sizes[-1]} px), "
      f"{len(anns)} objetos, {skipped} difíceis ignorados -> {out / 'dota_val_coco.json'}")
print(f"{'classe':<22}{'objetos':>9}{'imagens':>9}")
for n, v in count.most_common():
    print(f"{n:<22}{v:>9}{imgs_per[n]:>9}")