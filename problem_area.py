"""Atenção sozinha x grupos do DINO em unidades com muitos objetos: cobertura e área necessária. Sem chamadas ao VLM.

Entrada: os .npz gravados com BG_DUMP (rótulos do DINO na grade, mapa TAD da classe na mesma grade, GT na grade).
Um objeto conta como coberto se >= --frac da sua caixa estiver dentro da seleção.

  attn          patches em ordem decrescente de atenção (estilo HiDe/TAD): curva cobertura x área
  attn_janela   1 janela quadrada no pico da atenção (zoom de uma região), com a mesma área do grupo escolhido
  dino_media    grupo do DINO com maior atenção média (método atual)
  dino_voto     grupo do DINO com mais patches entre os 1% de maior atenção
  dino_teto     melhor grupo do DINO escolhido pelo GT (teto)

    python problem_area.py results/problem/dump_ge20/groups --out results/problem
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("groups", nargs="+")
ap.add_argument("--out", default="results/problem")
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--bins", default="20,41,100")
ap.add_argument("--tag", default="ge20")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
AREAS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def boxes(gt, shape):
    gh, gw = shape
    for x1, y1, x2, y2 in gt:
        c0, r0 = min(int(x1), gw - 1), min(int(y1), gh - 1)
        yield r0, max(int(np.ceil(y2)), r0 + 1), c0, max(int(np.ceil(x2)), c0 + 1)


def cov(mask, gt):
    return float(np.mean([mask[r0:r1, c0:c1].mean() >= a.frac for r0, r1, c0, c1 in boxes(gt, mask.shape)]))


def need_area(g, gt):
    """para cada objeto, a menor fração da imagem (patches em ordem de atenção) que cobre --frac da sua caixa"""
    N = g.size
    rank = np.empty(N, int); rank[np.argsort(g.ravel())[::-1]] = np.arange(N)
    rank = rank.reshape(g.shape)
    out_ = []
    for r0, r1, c0, c1 in boxes(gt, g.shape):
        rr = np.sort(rank[r0:r1, c0:c1].ravel())
        out_.append((rr[int(np.ceil(a.frac * rr.size)) - 1] + 1) / N)
    return np.array(out_)


def window(g, k):
    gh, gw = g.shape
    gs = ndimage.uniform_filter(g, size=3)
    r, c = np.unravel_index(np.argmax(gs), gs.shape)
    hs = min(int(round(np.sqrt(k))), gh); ws = min(max(int(round(k / max(hs, 1))), 1), gw)
    r0, c0 = int(np.clip(r - hs // 2, 0, gh - hs)), int(np.clip(c - ws // 2, 0, gw - ws))
    m = np.zeros_like(g, bool); m[r0:r0 + hs, c0:c0 + ws] = True
    return m


rows = []
for d in a.groups:
    for p in sorted(Path(d).glob("*.npz")):
        z = np.load(p)
        lab, g, score, gt = z["lab"], z["g"], z["score"], z["gt"]
        if len(gt) == 0:
            continue
        K = int(lab.max()) + 1
        size = np.bincount(lab.ravel(), minlength=K) / lab.size
        top = np.argsort(g.ravel())[::-1][:max(1, int(0.01 * g.size))]
        j_media = int(np.argmax(score))
        j_voto = int(np.bincount(lab.ravel()[top], minlength=K).argmax())
        cg = {j: cov(lab == j, gt) for j in range(K) if size[j] > 0}
        j_teto = max(cg, key=cg.get)
        need = need_area(g, gt)
        k = int((lab == j_media).sum())
        rows.append({"unit": p.stem, "n": len(gt),
                     "attn_curve": [float((need <= x).mean()) for x in AREAS], "need": need.tolist(),
                     "dino_media": cg[j_media], "a_media": float(size[j_media]),
                     "dino_voto": cg[j_voto], "a_voto": float(size[j_voto]),
                     "dino_teto": cg[j_teto], "a_teto": float(size[j_teto]),
                     "attn_mesma_area": float((need <= size[j_media]).mean()),
                     "attn_janela": cov(window(g, k), gt), "teto_rank_media": int(np.argsort(score)[::-1].tolist().index(j_teto))})

edges = [int(x) for x in a.bins.split(",")] + [10 ** 9]
bins = [(lo, hi, f"{lo}–{hi - 1}" if hi < 10 ** 9 else f"{lo}+") for lo, hi in zip(edges[:-1], edges[1:])]
bins.append((edges[0], 10 ** 9, "todas"))
summ = []
w = lambda R, k: 100 * sum(r[k] * r["n"] for r in R) / sum(r["n"] for r in R)   # % das instâncias
print(f"{len(rows)} unidades; coberto = >= {int(100 * a.frac)}% da caixa dentro da seleção\n")
print("COM A MESMA ÁREA (a do grupo escolhido pela atenção média):")
print(f"{'objetos':<9}{'unid':>5}{'área':>6} | {'atenção 1 janela':>17}{'atenção patches':>16}{'DINO média':>11}"
      f"{'DINO voto':>10}{'DINO teto':>10}")
for lo, hi, l in bins:
    R = [r for r in rows if lo <= r["n"] < hi]
    if not R:
        continue
    s = {"bin": l, "units": len(R), "inst": sum(r["n"] for r in R), "area": 100 * np.mean([r["a_media"] for r in R])}
    for k in ("attn_janela", "attn_mesma_area", "dino_media", "dino_voto", "dino_teto"):
        s[k] = w(R, k)
    s["a_voto"], s["a_teto"] = 100 * np.mean([r["a_voto"] for r in R]), 100 * np.mean([r["a_teto"] for r in R])
    need = np.concatenate([r["need"] for r in R])
    s["attn_curve"] = [w([dict(r, c=r["attn_curve"][i]) for r in R], "c") for i in range(len(AREAS))]
    s["need50"], s["need80"] = 100 * float(np.quantile(need, 0.5)), 100 * float(np.quantile(need, 0.8))
    summ.append(s)
    print(f"{l:<9}{len(R):>5}{s['area']:>5.0f}% | {s['attn_janela']:>16.1f}%{s['attn_mesma_area']:>15.1f}%"
          f"{s['dino_media']:>10.1f}%{s['dino_voto']:>9.1f}%{s['dino_teto']:>9.1f}%")
print("\nATENÇÃO SOZINHA: % dos objetos cobertos selecionando os patches mais quentes até X% da imagem")
print(f"{'objetos':<9}{'unid':>5} | " + "".join(f"{int(100 * x):>6}%" for x in AREAS) + " | área p/ cobrir 50% / 80%")
for s in summ:
    print(f"{s['bin']:<9}{s['units']:>5} | " + "".join(f"{v:>6.0f}%" for v in s["attn_curve"]) +
          f" | {s['need50']:>5.0f}% / {s['need80']:>4.0f}%")
print(f"\nescolha do grupo: média acerta o teto em {sum(r['teto_rank_media'] == 0 for r in rows)} de {len(rows)}; "
      f"teto entre os 2 primeiros pela média em {sum(r['teto_rank_media'] <= 1 for r in rows)}")
json.dump({"frac": a.frac, "areas": AREAS, "rows": rows, "summary": summ}, open(out / f"area_{a.tag}.json", "w"))
