"""Mapas de atenção mais baratos com o MESMO modelo (Qwen3.8-27B-FP8), para escolher grupos do DINO:
  s1024     : atenção média das cabeças das camadas 'mid' (como --bg-map mean), imagem reduzida a 1024 px de lado maior
  tad_s1024 : TAD do HiDe (como --bg-map tad) na imagem a 1024 px
  s0        : atenção média na imagem inteira (o mapa de antes), refeito aqui só para medir o tempo nesta GPU
Modelo inteiro numa GPU (sem pesos na RAM). Mesmos 55 pares (classe, imagem) do k_clusters_dota_thr.py.
Saída: results/k_clusters_dota/cache/<imagem>_<classe>_27_<variante>.npy e results/k_clusters_dota/map27_time.json
    CUDA_VISIBLE_DEVICES=1 python k_clusters_dota_map27.py
"""
import json, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import eval_fewshot_pid as E
import head_analysis as HA

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
MODEL, N, SIGMA = "Qwen/Qwen3.8-27B-FP8", 4, 3.0
SEARCH = "Write a general description of the image."
OUT = Path("results/k_clusters_dota")
DESCS = {E.norm_label(k): v for k, v in json.load(open("dota_descriptions.json")).items()}
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
reader = HA.HeadReader(MODEL)
mid = lambda n: list(range(n // 3, (2 * n) // 3))
nrm = lambda x: (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
sm = lambda A: np.stack([nrm(ndimage.gaussian_filter(np.nan_to_num(x), SIGMA)) for x in A])
T = {"s0": [], "s1024": [], "tad_s1024": [], "tad_bg_s1024": []}
bg = {}


def mean_map(att):
    sel = att[mid(att.shape[0])].reshape(-1, att.shape[2], att.shape[3])
    sel = sel[np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)]
    return (sel / sel.sum((1, 2), keepdims=True)).mean(0).astype(np.float32)


def timed(key, fn):
    t0 = time.perf_counter(); r = fn(); T[key].append(time.perf_counter() - t0); return r


for cls in sorted(set(cat.values())):
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    q = f'Is there at least one "{cls}" object in this image? Answer Yes or No.'
    cross = f'\nWhat a "{cls}" object looks like: {DESCS[cls]}\n'
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        full = Image.open(ANN.parent / im["file_name"]).convert("RGB")
        small = full.copy(); small.thumbnail((1024, 1024), Image.LANCZOS)
        p = lambda v: OUT / "cache" / f"{stem}_{cls}_27_{v}.npy"
        try:   # imagem inteira numa GPU só: pode não caber nas maiores
            np.save(p("s0"), timed("s0", lambda: mean_map(reader(full, q, cross=cross))))
        except Exception as exc:
            print("  s0 falhou:", str(exc)[:120], flush=True)
            import torch; torch.cuda.empty_cache()
        np.save(p("s1024"), timed("s1024", lambda: mean_map(reader(small, q, cross=cross))))

        def tad():
            attc, _ = reader(small, q, cross=cross, per_token=True)
            A = sm(attc[mid(attc.shape[0])].mean(0))
            m = np.clip(A - bg[stem][None], 0, None).mean(0)
            return (m / max(float(m.sum()), 1e-30)).astype(np.float32)
        if stem not in bg:   # fundo do TAD: uma vez por imagem
            def bgf():
                atts, _ = reader(small, "Describe the image.", cross="\n" + SEARCH + "\n", per_token=True)
                return sm(atts[mid(atts.shape[0])].mean(0)).mean(0)
            bg[stem] = timed("tad_bg_s1024", bgf)
        np.save(p("tad_s1024"), timed("tad_s1024", tad))
        print(f"{cls:<20}{stem:<20}" + "  ".join(f"{k}: {v[-1]:.1f}s" for k, v in T.items() if v), flush=True)
json.dump({k: {"mean_s": float(np.mean(v)) if v else None, "n": len(v)} for k, v in T.items()},
          open(OUT / "map27_time.json", "w"), indent=1)
print("FIM", {k: round(float(np.mean(v)), 2) for k, v in T.items() if v})
