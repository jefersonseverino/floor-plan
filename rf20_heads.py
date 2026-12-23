"""Escolha das 3 cabeças de localização num conjunto FORA do benchmark (RF20-VL), para congelar e usar em todo domínio.

Unidades (imagem, classe) do RF20-VL com >= --min-obj objetos da classe; até --per-ds por conjunto (as mais cheias
primeiro); sem o aerial-airport (aéreo, com aviões: mesmo domínio e classe do DOTA).
Para cada unidade, uma passada do Qwen com o MESMO prompt do mapa do método ([imagem][descrição][pergunta], query =
média das palavras de conteúdo da descrição; descrição = desc.json do conjunto) e o mapa de cada cabeça das camadas de
atenção completa. Cada cabeça recebe o AUROC do seu mapa contra a máscara das caixas do GT; a nota de uma cabeça é a
média entre as unidades. Saída: heads_rf20.json no formato do --map-heads ({"xdesc": [[camada, cabeça], ...]}).

    CUDA_VISIBLE_DEVICES=2 python rf20_heads.py --out results/heads/rf20
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import heads_probe as HP

Image.MAX_IMAGE_PIXELS = None

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="data/rf20vl")
ap.add_argument("--exclude", default="aerial-airport")
ap.add_argument("--min-obj", type=int, default=5)
ap.add_argument("--per-ds", type=int, default=12)
ap.add_argument("--side", type=int, default=2048)
ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--out", default="results/heads/rf20")
a = ap.parse_args()
out = Path(a.out); (out / "maps").mkdir(parents=True, exist_ok=True)
excl = set(a.exclude.split(","))

# ---------- unidades ----------
units = []
for ds in sorted(p for p in Path(a.root).iterdir() if (p / "test_coco.json").exists() and p.name not in excl):
    coco = json.load(open(ds / "test_coco.json"))
    desc = json.load(open(ds / "desc.json"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = defaultdict(list)
    for an in coco["annotations"]:
        boxes[(an["image_id"], an["category_id"])].append(an["bbox"])
    ims = {i["id"]: i for i in coco["images"]}
    cand = [(len(b), iid, cid) for (iid, cid), b in boxes.items() if len(b) >= a.min_obj and desc.get(cat[cid])]
    random.Random(0).shuffle(cand)
    cand.sort(key=lambda t: -t[0])   # as mais cheias primeiro; empates em ordem sorteada
    for n, iid, cid in cand[:a.per_ds]:
        units.append({"ds": ds.name, "img": str(ds / ims[iid]["file_name"]), "cls": cat[cid], "desc": desc[cat[cid]],
                      "W": ims[iid]["width"], "H": ims[iid]["height"], "boxes": boxes[(iid, cid)],
                      "key": f"{ds.name}__{iid}__{cid}"})
by_ds = defaultdict(int)
for u in units:
    by_ds[u["ds"]] += 1
print(f"{len(units)} unidades em {len(by_ds)} conjuntos: {dict(by_ds)}", flush=True)
json.dump([{k: v for k, v in u.items() if k != "desc"} for u in units], open(out / "units.json", "w"))

# ---------- mapas por cabeça (uma passada por unidade) ----------
rd = None
for n, u in enumerate(units):
    dst = out / "maps" / f"{u['key']}.npz"
    if dst.exists():
        continue
    if rd is None:
        import head_analysis as HA
        rd = HA.HeadReader(a.model)
    with Image.open(u["img"]) as src:
        img = src.convert("RGB")
    img.thumbnail((a.side, a.side), Image.LANCZOS)
    t0 = time.time()
    q = f'Is there at least one "{u["cls"]}" object in this image? Answer Yes or No.'
    att = rd(img, q, cross=f'\nWhat a "{u["cls"]}" object looks like: {u["desc"]}\n')
    np.savez_compressed(dst, att=att.astype(np.float16))
    print(f"{n + 1}/{len(units)} {u['key']} ({u['cls']}, {len(u['boxes'])} obj): {att.shape} {time.time() - t0:.1f}s", flush=True)

# ---------- AUROC de cada cabeça contra o GT ----------
A, cnt, per_ds = None, 0, defaultdict(list)
for u in units:
    att = np.load(out / "maps" / f"{u['key']}.npz")["att"].astype(np.float32)
    L, H, gh, gw = att.shape
    m = np.zeros((gh, gw), bool)
    for x, y, w, h in u["boxes"]:   # xywh em px -> células da grade
        c0, r0 = int(x / u["W"] * gw), int(y / u["H"] * gh)
        c1, r1 = max(int(np.ceil((x + w) / u["W"] * gw)), c0 + 1), max(int(np.ceil((y + h) / u["H"] * gh)), r0 + 1)
        m[r0:r1, c0:c1] = True
    if m.all() or not m.any():
        continue
    S = np.nan_to_num(np.array([[HP.auroc(att[l, h], m) for h in range(H)] for l in range(L)]), nan=0.5)
    A = S if A is None else A + S
    cnt += 1
    per_ds[u["ds"]].append(S)
A /= cnt
order = [tuple(int(i) for i in x) for x in np.dstack(np.unravel_index(np.argsort(-A, axis=None), A.shape))[0]]
print(f"\n{cnt} unidades usadas. Melhores cabeças (camada entre as de atenção completa, cabeça): AUROC médio")
for lh in order[:10]:
    ds_rank = [int((np.mean(v, 0) > np.mean(v, 0)[lh]).sum()) + 1 for v in per_ds.values()]
    print(f"  {lh}: {A[lh]:.3f}   posição mediana entre os conjuntos: {int(np.median(ds_rank))}")
json.dump({"xdesc": [list(x) for x in order[:20]], "auroc": [float(A[x]) for x in order[:20]], "n_units": cnt,
           "datasets": dict(by_ds)}, open(out / "heads_rf20.json", "w"), indent=1)
print(f"\ncongeladas: {order[:3]} -> {out / 'heads_rf20.json'}")
