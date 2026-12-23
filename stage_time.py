"""Tempo da etapa antes do VLM no --bg-score attn: mapas de atenção (Qwen pelo Hugging Face) + DINO (features e
k-means). Não usa o vLLM. Usa as mesmas (planta, classe) de um run já feito (lidas do preds.jsonl dele) e gera tudo
de novo, sem cache, medindo cada parte.

    CUDA_VISIBLE_DEVICES=1 HA_GPU_GIB=30 python stage_time.py --run results/t_pyramid
"""
import argparse, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", default="results/t_pyramid", help="run de onde vêm as (planta, classe) e as plantas recortadas")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--domain", choices=["pid", "aerial"], default="pid")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--map-layers", default="mid")
ap.add_argument("--map-side", type=int, default=2048)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()

run = Path(a.run)
pairs = []
for ln in open(run / "preds.jsonl"):
    x = json.loads(ln)
    if (x["cls"], x["stem"]) not in pairs:
        pairs.append((x["cls"], x["stem"]))
stems = sorted({s for _, s in pairs})
descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
w_ = "object" if a.domain == "aerial" else "symbol"
print(f"{len(pairs)} (planta, classe) em {len(stems)} plantas: {pairs}", flush=True)


def plan_of(stem):
    p = run / "cropped" / f"{stem}_w{int(round(a.kw * 100))}.png"
    return Image.open(p).convert("RGB")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# 1) DINO: carregar o modelo, e features + k-means uma vez por planta (os grupos servem a todas as classes)
t = time.perf_counter()
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k),
                          a.kw, run)
sync()
t_dino_load = time.perf_counter() - t
t_dino = []
for stem in stems:
    img = plan_of(stem)
    sync()
    t = time.perf_counter()
    dino.labels(img)
    sync()
    t_dino.append(time.perf_counter() - t)
    print(f"DINO {stem}: {t_dino[-1]:.1f} s", flush=True)

# 2) mapas de atenção: carregar o Qwen pelo Hugging Face e gerar um mapa por (planta, classe)
import head_analysis as HA
t = time.perf_counter()
reader = HA.HeadReader(a.map_model)
sync()
t_map_load = time.perf_counter() - t
print(f"Qwen carregado em {t_map_load:.1f} s", flush=True)
t_map = []
for cls, stem in pairs:
    im = plan_of(stem)
    if a.map_side > 0:
        im.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
    q = f'Is there at least one "{cls}" {w_} in this image? Answer Yes or No.'
    cross = f'\nWhat a "{cls}" {w_} looks like: {descs.get(cls, "")}\n'
    sync()
    t = time.perf_counter()
    att = reader(im, q, cross=cross)
    n = att.shape[0]
    L = list(range(n // 3, (2 * n) // 3)) if a.map_layers == "mid" else list(range(n))
    sel = att[L].reshape(-1, att.shape[2], att.shape[3])
    ok = np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)
    (sel[ok] / sel[ok].sum((1, 2), keepdims=True)).mean(0)
    sync()
    t_map.append(time.perf_counter() - t)
    print(f"mapa {cls} {stem}: {t_map[-1]:.1f} s", flush=True)

print("\nTEMPO DA ETAPA ANTES DO VLM")
print(f"  carregar o DINO:          {t_dino_load:7.1f} s (uma vez)")
print(f"  DINO (features + k-means): {sum(t_dino):7.1f} s  ({np.mean(t_dino):.1f} s por planta, {len(stems)} plantas)")
print(f"  carregar o Qwen (HF):      {t_map_load:7.1f} s (uma vez)")
print(f"  mapas de atenção:          {sum(t_map):7.1f} s  ({np.mean(t_map):.1f} s por mapa, {len(t_map)} mapas)")
tot = t_dino_load + sum(t_dino) + t_map_load + sum(t_map)
print(f"  TOTAL:                     {tot:7.1f} s  (sem carregar modelos: {sum(t_dino) + sum(t_map):.1f} s)")