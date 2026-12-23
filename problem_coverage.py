"""O problema, de forma explícita: com muitos objetos, a atenção sozinha cobre poucos; o grupo do DINO cobre a maioria.

Nenhuma chamada ao VLM: usa os dados por unidade gravados com BG_DUMP (rótulos do DINO na grade de patches, mapa de
atenção TAD da classe redimensionado para a mesma grade e caixas do GT na grade).

Para cada unidade (imagem, classe), com a MESMA área da imagem para todas as estratégias (a área do grupo do DINO
escolhido pela atenção):
  attn_janela  1 janela quadrada centrada no pico da atenção (zoom de 1 região, estilo ViCrop/ZoomEye)
  attn_top     os patches de maior atenção, onde quer que estejam (estilo HiDe/TAD: tokens mais quentes)
  dino_attn    o grupo do DINO com maior atenção média (o método)
  aleatorio    patches sorteados (piso: cobertura esperada = área)
Um objeto conta como coberto se >= --frac da sua caixa estiver dentro da seleção.

    python problem_coverage.py results/large/dota_pack_dump/groups --out results/problem
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("groups")
ap.add_argument("--out", default="results/problem")
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--bins", default="1,2,6,16,41")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(0)


def covered(mask, gt, frac):
    c = []
    gh, gw = mask.shape
    for x1, y1, x2, y2 in gt:
        c0, r0 = min(int(x1), gw - 1), min(int(y1), gh - 1)
        c1, r1 = max(int(np.ceil(x2)), c0 + 1), max(int(np.ceil(y2)), r0 + 1)
        c.append(mask[r0:r1, c0:c1].mean() >= frac)
    return np.array(c, bool)


def window(g, area_cells):
    """janela quadrada (cortada pela imagem) com area_cells patches, centrada no pico da atenção suavizada"""
    gh, gw = g.shape
    gs = ndimage.uniform_filter(g, size=3)
    r, c = np.unravel_index(np.argmax(gs), gs.shape)
    s = int(round(np.sqrt(area_cells)))
    hs, ws = min(s, gh), min(max(int(round(area_cells / max(min(s, gh), 1))), 1), gw)
    r0, c0 = int(np.clip(r - hs // 2, 0, gh - hs)), int(np.clip(c - ws // 2, 0, gw - ws))
    m = np.zeros_like(g, bool)
    m[r0:r0 + hs, c0:c0 + ws] = True
    return m


rows = []
for p in sorted(Path(a.groups).glob("*.npz")):
    z = np.load(p)
    lab, g, score, gt = z["lab"], z["g"], z["score"], z["gt"]
    if len(gt) == 0:
        continue
    j = int(np.argmax(score))
    sel = {"dino_attn": lab == j}
    k = int(sel["dino_attn"].sum())
    order = np.argsort(g.ravel())[::-1]
    m = np.zeros(g.size, bool); m[order[:k]] = True
    sel["attn_top"] = m.reshape(g.shape)
    sel["attn_janela"] = window(g, k)
    m = np.zeros(g.size, bool); m[rng.choice(g.size, k, replace=False)] = True
    sel["aleatorio"] = m.reshape(g.shape)
    cls, stem = p.stem.split("__", 1)
    r = {"unit": p.stem, "cls": cls, "n": len(gt), "area": k / g.size}
    for s, msk in sel.items():
        c = covered(msk, gt, a.frac)
        r[s] = float(c.mean())
        r[s + "_any"] = bool(c.any())
    rows.append(r)

S = ["attn_janela", "attn_top", "dino_attn", "aleatorio"]
edges = [int(x) for x in a.bins.split(",")] + [10 ** 9]
lab_bin = lambda lo, hi: f"{lo}" if hi == lo + 1 else (f"{lo}–{hi - 1}" if hi < 10 ** 9 else f">={lo}")
summary = []
print(f"{len(rows)} unidades; cobertura = % dos objetos com >= {int(100 * a.frac)}% da caixa dentro da seleção "
      f"(mesma área para todas as estratégias)\n")
print(f"{'objetos/unidade':<16}{'unid.':>6}{'área':>7} | " + "".join(f"{s:>13}" for s in S) + " | achou >=1: " +
      "  ".join(s.split('_')[-1] for s in S))
for lo, hi in zip(edges[:-1], edges[1:]):
    R = [r for r in rows if lo <= r["n"] < hi]
    if not R:
        continue
    ins = sum(r["n"] for r in R)
    cov = {s: 100 * sum(r[s] * r["n"] for r in R) / ins for s in S}   # micro: % das instâncias do bin
    anyh = {s: 100 * np.mean([r[s + "_any"] for r in R]) for s in S}
    area = 100 * np.mean([r["area"] for r in R])
    summary.append({"bin": lab_bin(lo, hi), "units": len(R), "instances": ins, "area": area, "cov": cov, "any": anyh})
    print(f"{lab_bin(lo, hi):<16}{len(R):>6}{area:>6.0f}% | " + "".join(f"{cov[s]:>12.1f}%" for s in S) +
          " | " + "  ".join(f"{anyh[s]:.0f}%" for s in S))
ins = sum(r["n"] for r in rows)
print(f"{'todas':<16}{len(rows):>6}{100 * np.mean([r['area'] for r in rows]):>6.0f}% | " +
      "".join(f"{100 * sum(r[s] * r['n'] for r in rows) / ins:>12.1f}%" for s in S))
json.dump({"frac": a.frac, "rows": rows, "summary": summary}, open(out / f"coverage_f{int(100 * a.frac)}.json", "w"))
