"""DOTA v1.0 completo (treino e validação, finedet/dota no Hugging Face) -> imagens + COCO, sem sortear.

As imagens são gravadas com os bytes originais do parquet (JPEG, sem recompressão) como
<out>/<split>/images/dota_<k>.jpg, com k = índice da linha no split do Hugging Face. É o mesmo nome que o
dota_hf_to_coco.py usava, então as 40 imagens de data/dota_v10 mantêm o nome. As caixas são as horizontais
([x, y, w, h], envoltório do polígono oficial). Objetos difficult ficam de fora, como na avaliação oficial (use
--keep-difficult para mantê-los). O polígono original vai no campo "poly" de cada anotação.

    python dota_full_to_coco.py --out data/dota_v10_full
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default=str(Path.home() / ".cache/huggingface/hub/datasets--finedet--dota/snapshots"))
ap.add_argument("--splits", default="validation,train")
ap.add_argument("--out", default="data/dota_v10_full")
ap.add_argument("--keep-difficult", action="store_true")
a = ap.parse_args()

for split in a.splits.split(","):
    files = sorted(glob.glob(f"{a.src}/*/v1.0/{split}-*.parquet"))
    meta = json.loads(pq.ParquetFile(files[0]).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["objects"]["feature"]["category"]["names"] \
        if "feature" in meta["info"]["features"]["objects"] else meta["info"]["features"]["objects"]["category"]["feature"]["names"]
    short = "val" if split == "validation" else split
    out = Path(a.out) / short
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, anns, count, imgs_per, skipped, k = [], [], Counter(), Counter(), 0, 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16):
            for r in batch.to_pylist():
                fn = f"images/dota_{k:04d}.jpg"
                p = out / fn
                if not p.exists():
                    p.write_bytes(r["image"]["bytes"])
                iid = k + 1
                images.append({"id": iid, "file_name": fn, "width": r["width"], "height": r["height"],
                               "orig_name": r["image"].get("path")})
                o, seen = r["objects"], set()
                for bb, c, poly, dif in zip(o["bbox"], o["category"], o["polygon"], o["difficult"]):
                    if dif and not a.keep_difficult:
                        skipped += 1
                        continue
                    x, y, w, h = [float(v) for v in bb]
                    if w < 1 or h < 1:
                        continue
                    anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": c + 1, "bbox": [x, y, w, h],
                                 "area": w * h, "iscrowd": 0, "poly": [float(v) for v in poly]})
                    count[names[c]] += 1
                    seen.add(names[c])
                for n in seen:
                    imgs_per[n] += 1
                k += 1
    js = out / f"dota_{short}_coco.json"
    json.dump({"images": images, "annotations": anns,
               "categories": [{"id": c + 1, "name": n} for c, n in enumerate(names)]}, open(js, "w"))
    sizes = sorted(max(im["width"], im["height"]) for im in images)
    print(f"\n[{split}] {len(images)} imagens (lado maior: mín {sizes[0]}, mediana {sizes[len(sizes) // 2]}, "
          f"máx {sizes[-1]} px), {len(anns)} objetos, {skipped} difíceis ignorados -> {js}")
    print(f"{'classe':<22}{'objetos':>9}{'imagens':>9}")
    for n, v in count.most_common():
        print(f"{n:<22}{v:>9}{imgs_per[n]:>9}")
