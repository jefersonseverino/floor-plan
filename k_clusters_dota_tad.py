"""Mapas de atenção com o TAD do HiDe (mesma implementação do mask_test.py --tad), para as imagens do k_clusters_dota:
  - um mapa por palavra da descrição da classe (média das cabeças das camadas 'mid' = terço do meio);
  - cada mapa suavizado (gaussiana, sigma em tokens) e normalizado (min-max);
  - menos o 'fundo' (sink): a média dos mapas das palavras de um prompt genérico ("Write a general description of the
    image."), calculada do mesmo jeito na mesma imagem;
  - mapa da classe = média das partes positivas, somando 1.
Salva results/k_clusters_dota/cache/<imagem>_<classe>_Lmid_tad<sigma>.npy (+ .npz com os mapas por palavra).
    CUDA_VISIBLE_DEVICES=0,1 python k_clusters_dota_tad.py
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import eval_fewshot_pid as E

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
MAP_MODEL, SIGMA, ALPHA, N = "Qwen/Qwen3.8-27B-FP8", 3.0, 0.7, 4
SEARCH = "Write a general description of the image."
OUT = Path("results/k_clusters_dota"); (OUT / "cache").mkdir(parents=True, exist_ok=True)
DESCS = {E.norm_label(k): v for k, v in json.load(open("dota_descriptions.json")).items()}
coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
CLASSES = sys.argv[1].split(",") if len(sys.argv) > 1 else sorted(set(cat.values()))
reader = None
mid = lambda n: list(range(n // 3, (2 * n) // 3))
nrm = lambda x: (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
sm = lambda A: np.stack([nrm(ndimage.gaussian_filter(np.nan_to_num(x), SIGMA)) for x in A])
bg_cache = {}

for cls in CLASSES:
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        p = OUT / "cache" / f"{stem}_{cls}_Lmid_tad{SIGMA:g}.npy"
        if p.exists():
            continue
        if reader is None:
            import head_analysis as HA
            reader = HA.HeadReader(MAP_MODEL)
        img = Image.open(ANN.parent / im["file_name"]).convert("RGB")
        q = f'Is there at least one "{cls}" object in this image? Answer Yes or No.'
        attc, words = reader(img, q, cross=f'\nWhat a "{cls}" object looks like: {DESCS[cls]}\n', per_token=True)
        A = sm(attc[mid(attc.shape[0])].mean(0))                     # [palavras, h, w]
        if stem not in bg_cache:                                     # o fundo não depende da classe: uma vez por imagem
            atts, _ = reader(img, "Describe the image.", cross="\n" + SEARCH + "\n", per_token=True)
            bg_cache[stem] = sm(atts[mid(atts.shape[0])].mean(0)).mean(0)
        Pw = A - bg_cache[stem][None]                                # mapa purificado de cada palavra
        hide = np.zeros(Pw.shape[1:], bool)
        for x in Pw:                                                 # regiões do HiDe (só guardadas)
            lab, _ = ndimage.label(nrm(x) > ALPHA)
            for sl in ndimage.find_objects(lab):
                if sl is not None:
                    hide[sl] = True
        m = np.clip(Pw, 0, None).mean(0)
        m = (m / max(float(m.sum()), 1e-30)).astype(np.float32)
        np.savez_compressed(str(p)[:-4] + ".npz", tok=Pw.astype(np.float16), words=np.array(words), hide=hide, cls=m)
        np.save(p, m)
        print(f"{cls:<20}{stem:<20}{len(words)} palavras: {', '.join(words[:6])}...", flush=True)
