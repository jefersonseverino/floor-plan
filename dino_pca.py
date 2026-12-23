"""Pinta a planta com as cores dos embeddings do DINOv2: os vetores dos patches (768 números cada) são reduzidos a 3
componentes principais (PCA) desta imagem, e cada componente vira um canal de cor (R, G, B). Patches com
embeddings parecidos ganham cores parecidas. Sem treino, sem anotação.

    CUDA_VISIBLE_DEVICES=1 python dino_pca.py --n 5
    CUDA_VISIBLE_DEVICES=1 python dino_pca.py --images results/t20_bg/cropped/Dataset_PID_221_w80.png
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from recursive_zoom import BackgroundCrops

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--plans", default="results/t20_bg/cropped", help="pasta com as plantas recortadas")
ap.add_argument("--images", nargs="*", help="imagens específicas (em vez de --plans)")
ap.add_argument("--n", type=int, default=5, help="quantas plantas de --plans")
ap.add_argument("--model", default="facebook/dinov2-base")
ap.add_argument("--scale", type=float, default=0.5, help="escala da planta antes do DINOv2")
ap.add_argument("--out", default="results/dino_pca")
a = ap.parse_args()

cfg = SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="rarity")   # rarity: sem banco
dino = BackgroundCrops(cfg, 1.0, Path(a.out))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
files = [Path(f) for f in a.images] if a.images else sorted(Path(a.plans).glob("*.png"))[:a.n]
for f in files:
    img = Image.open(f).convert("RGB")
    feats = dino._feats(img)                     # [linhas, colunas, 768], normalizado
    gh, gw, D = feats.shape
    X = feats.reshape(-1, D).numpy().astype(np.float64)
    X -= X.mean(0)
    _, _, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), min(len(X), 20000), replace=False)],
                             full_matrices=False)
    P = X @ Vt[:3].T                             # 3 componentes principais por patch
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    rgb = np.clip((P - lo) / np.maximum(hi - lo, 1e-9), 0, 1).reshape(gh, gw, 3)
    pic = Image.fromarray(np.uint8(255 * rgb)).resize(img.size, Image.NEAREST)
    pic.thumbnail((4000, 4000))
    pic.save(out / f"{f.stem}_pca.png")
    print(out / f"{f.stem}_pca.png", flush=True)