"""A atenção fica mais difusa com mais objetos? Entropia do mapa de atenção de valve pelo número de valves.

Cada mapa é tratado como uma distribuição (normalizado para somar 1) sobre os patches da imagem que o VLM vê.
  entropia normalizada = H / log(número de patches): 0 = toda a atenção num patch só, 1 = espalhada igual em tudo
  área efetiva         = exp(H) / número de patches: a fração da imagem sobre a qual a atenção está "espalhada"
                         (ex.: 5% = equivale a atenção uniforme em 5% da imagem)

Duas fontes, sem chamar o VLM (só lê mapas já gerados):
  controlado : os mapas do mask_test.py (--mask-cache): mesma planta, N valves visíveis, as outras apagadas
  natural    : os mapas do run (--out), plantas originais, cada uma com o seu número de valves

    python entropy_test.py
"""
import argparse, hashlib, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import eval_fewshot_pid as E

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mask-cache", default="results/mask_test/cache", help="mapas do mask_test.py (<planta>_valve_<N>_s<seed>.npy)")
ap.add_argument("--map-layers", default=None, help="o mesmo --map-layers do mask_test.py (mapas por média de camadas)")
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--out", default="results/pid_attn_s2048", help="run com os mapas das plantas originais")
ap.add_argument("--map-side", type=int, default=2048)
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--cls", default="valve")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--save", default="results/entropy_test.png")
a = ap.parse_args()
cls = E.norm_label(a.cls)


def ent(m):
    p = np.clip(np.asarray(m, dtype=np.float64).ravel(), 0, None)
    p = p / max(p.sum(), 1e-30)
    nz = p[p > 0]
    h = float(-(nz * np.log(nz)).sum())
    return h / np.log(p.size), 100 * np.exp(h) / p.size


# controlado: mesma planta, N valves visíveis
ctrl = defaultdict(list)   # N -> [(planta, entropia, área efetiva)]
mc = Path(a.mask_cache)
if mc.exists():
    tag = f"_L{a.map_layers.replace(',', '_')}" if a.map_layers else ""
    for f in sorted(mc.glob(f"*_{cls}_*_s*{tag}.npy")):
        mt = re.match(rf"(.+)_{re.escape(cls)}_(\d+)_s(\d+){re.escape(tag)}$", f.stem)
        if mt:
            e, ar = ent(np.load(f))
            ctrl[int(mt.group(2))].append((mt.group(1), e, ar))

# natural: plantas originais
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
desc = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}.get(cls, "")
coco = json.load(open(a.ann))
nat = []
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    key = ["mapgrid", a.map_model, heads, a.map_side, desc, cls, stem, a.kw]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = Path(a.out) / "cache" / h[:2] / f"{h}.json"
    if not p.exists():
        continue
    n = sum(1 for x in E.load_coco(coco, im["id"]) if E.norm_label(x["label"]) == cls
            and (x["bbox"][0] + x["bbox"][2]) / 2 <= a.kw * 1000)
    if n:
        e, ar = ent(json.load(open(p)))
        nat.append((stem, n, e, ar))

if ctrl:
    print(f"CONTROLADO (mesma planta, as outras valves apagadas): {len({x[0] for v in ctrl.values() for x in v})} plantas")
    print(f"{'valves visíveis':>16}{'mapas':>7}{'entropia norm.':>16}{'área efetiva':>14}")
    for N in sorted(ctrl):
        v = ctrl[N]
        print(f"{N:>16}{len(v):>7}{np.mean([x[1] for x in v]):>16.3f}{np.mean([x[2] for x in v]):>13.1f}%")
    print("(o último N de cada planta é o total dela, então as linhas altas têm menos plantas)")
if nat:
    nat.sort(key=lambda r: r[1])
    print(f"\nNATURAL (plantas originais): {len(nat)} plantas")
    print(f"{'planta':<28}{'valves':>7}{'entropia norm.':>16}{'área efetiva':>14}")
    for r in nat:
        print(f"{r[0]:<28}{r[1]:>7}{r[2]:>16.3f}{r[3]:>13.1f}%")
    x, y = np.array([r[1] for r in nat], float), np.array([r[2] for r in nat])
    if len(nat) > 2:
        print(f"correlação (valves x entropia): {np.corrcoef(x, y)[0, 1]:+.2f}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
if ctrl:
    by_plant = defaultdict(list)
    for N, v in ctrl.items():
        for pl, e, _ in v:
            by_plant[pl].append((N, e))
    for pl, v in by_plant.items():
        v.sort()
        axs[0].plot([t[0] for t in v], [t[1] for t in v], marker="o", alpha=0.5)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("valves visíveis (mesma planta)")
    axs[0].set_ylabel("entropia normalizada da atenção")
    axs[0].set_title("controlado: uma linha por planta")
if nat:
    axs[1].scatter([r[1] for r in nat], [r[2] for r in nat])
    axs[1].set_xlabel("valves na planta")
    axs[1].set_ylabel("entropia normalizada da atenção")
    axs[1].set_title("natural: uma planta por ponto")
fig.tight_layout()
fig.savefig(a.save, dpi=150)
print(f"\ngráfico: {a.save}")