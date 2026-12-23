"""RF20-VL (Hugging Face probicheaux/rf20-vl-fsod, split test) -> um COCO por dataset em data/rf20vl/<nome>/,
com as imagens em data/rf20vl/<nome>/images/. Também imprime o perfil de cada dataset."""
import json, io
from collections import defaultdict
from pathlib import Path
import numpy as np, pyarrow.parquet as pq

R = Path("data/rf20vl"); H = R / "hf"
meta = json.load(open(H / "dataset_metadata.json"))
cats = {k: v["test"]["categories"] for k, v in meta["categories"].items() if "test" in v}
coco = defaultdict(lambda: {"images": [], "annotations": [], "categories": []})
names = {}
for f in sorted((H / "data").glob("test-*.parquet")):
    for b in pq.ParquetFile(f).iter_batches(batch_size=64):
        for r in b.to_pylist():
            ds = r["dataset_name"]; names[ds] = r["dataset_id"]
            d = R / ds / "images"; d.mkdir(parents=True, exist_ok=True)
            (d / r["file_name"]).write_bytes(r["image"]["bytes"])
            C = coco[ds]; iid = len(C["images"])
            C["images"].append({"id": iid, "file_name": f"images/{r['file_name']}", "width": r["width"], "height": r["height"]})
            a = r["annotations"]
            for j in range(len(a["id"])):
                x, y, w, h = a["bbox"][j]
                C["annotations"].append({"id": len(C["annotations"]) + 1, "image_id": iid, "category_id": a["category_id"][j],
                                         "bbox": [x, y, w, h], "area": w * h, "iscrowd": a["iscrowd"][j]})
print(f"{'dataset':<28}{'img':>5}{'cls':>4}{'obj':>7}{'obj/img':>8}{'lado med':>9}{'lado max':>9}{'MP med':>7}{'obj/cls/img':>12}{'obj área med %':>15}")
prof = {}
for ds, C in sorted(coco.items(), key=lambda kv: kv[0]):
    C["categories"] = cats[names[ds]]
    json.dump(C, open(R / ds / "test_coco.json", "w"))
    side = np.array([max(i["width"], i["height"]) for i in C["images"]]); mp = np.array([i["width"] * i["height"] for i in C["images"]]) / 1e6
    used = {a["category_id"] for a in C["annotations"]}
    per = defaultdict(int)
    for a in C["annotations"]:
        per[(a["image_id"], a["category_id"])] += 1
    im_area = {i["id"]: i["width"] * i["height"] for i in C["images"]}
    rel = [100 * a["area"] / im_area[a["image_id"]] for a in C["annotations"]]
    p = dict(img=len(C["images"]), cls=len(used), obj=len(C["annotations"]), opi=len(C["annotations"]) / len(C["images"]),
             side=float(np.median(side)), side_max=int(side.max()), mp=float(np.median(mp)),
             opu=float(np.mean(list(per.values()))), rel=float(np.median(rel)), names=[c["name"] for c in C["categories"] if c["id"] in used])
    prof[ds] = p
    print(f"{ds:<28}{p['img']:>5}{p['cls']:>4}{p['obj']:>7}{p['opi']:>8.1f}{p['side']:>9.0f}{p['side_max']:>9}{p['mp']:>7.2f}{p['opu']:>12.1f}{p['rel']:>15.2f}")
json.dump(prof, open(R / "profile.json", "w"), indent=1)
