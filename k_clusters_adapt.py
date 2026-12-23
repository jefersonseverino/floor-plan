"""Segundo cluster adaptativo, calibração offline (sem VLM). Para cada unidade (imagem, classe), lê os grupos do DINO,
a nota de atenção TAD de cada grupo e o GT salvos pelo recursive_zoom.py (BG_DUMP). Regra: entram todos os grupos com
nota >= r * nota do 1º (até 3). Mede cobertura do GT (>= 50% e >= 10% dos patches da caixa nos grupos escolhidos),
área escolhida e quantas unidades recebem mais de 1 grupo.  Uso: python k_clusters_adapt.py <pasta groups> [...]"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

RS = [1.01, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.0]   # 1.01 = só o top-1; 0.0 = sempre top-2 (com MAXG=2)
MAXG = int(__import__("os").environ.get("MAXG", 2))

def load(d):
    U = []
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f); cls = f.name.split("__")[0]
        lab, sc, gt = z["lab"], z["score"], z["gt"]
        gh, gw = lab.shape
        objs = []
        for b in gt:
            r0 = min(int(b[1]), gh - 1); r1 = max(int(np.ceil(b[3])), r0 + 1)
            c0 = min(int(b[0]), gw - 1); c1 = max(int(np.ceil(b[2])), c0 + 1)
            objs.append(lab[r0:r1, c0:c1].ravel())
        U.append(dict(cls=cls, stem=f.stem.split("__")[1], lab=lab, size=z["size"], score=sc, objs=objs))
    return U

def chosen(u, r):
    o = np.argsort(u["score"])[::-1]; s1 = u["score"][o[0]]
    return [int(j) for j in o[:MAXG] if u["score"][j] >= r * s1 and u["score"][j] >= 0] or [int(o[0])]

def evaluate(U, r):
    per = defaultdict(lambda: [0, 0, 0]); area = []; multi = 0
    for u in U:
        ch = chosen(u, r); multi += len(ch) > 1; area.append(u["size"][ch].sum())
        for ob in u["objs"]:
            f = np.isin(ob, ch).mean()
            per[u["cls"]][0] += f >= 0.5; per[u["cls"]][1] += f >= 0.1; per[u["cls"]][2] += 1
    n = sum(v[2] for v in per.values())
    return dict(c50=sum(v[0] for v in per.values()) / n, c10=sum(v[1] for v in per.values()) / n,
                c50m=np.mean([v[0] / v[2] for v in per.values() if v[2]]), area=float(np.mean(area)),
                multi=multi / len(U), per={k: v[0] / v[2] for k, v in per.items() if v[2]})

for d in sys.argv[1:]:
    U = load(d)
    print(f"\n== {d}: {len(U)} unidades, {sum(len(u['objs']) for u in U)} objetos  (até {MAXG} grupos)")
    gap = [np.sort(u['score'])[::-1] for u in U]
    print("razão nota 2º/1º: mediana %.2f, p25 %.2f, p75 %.2f" % tuple(np.percentile([g[1] / g[0] for g in gap], [50, 25, 75])))
    print(f"{'r':>5} | {'cobre>=50%':>10} {'(média classes)':>15} {'cobre>=10%':>10} | {'área':>5} | {'unid. c/ 2+ grupos':>18}")
    res = {}
    for r in RS:
        e = evaluate(U, r); res[r] = e
        lab = "top-1" if r > 1 else ("sempre" if r == 0 else f"{r:.2f}")
        print(f"{lab:>5} | {100*e['c50']:9.1f}% {100*e['c50m']:14.1f}% {100*e['c10']:9.1f}% | {100*e['area']:4.1f}% | {100*e['multi']:17.0f}%")
    cls = sorted(res[1.01]["per"])
    print("\ncobertura >=50% por classe: top-1 | r=0.9 | r=0.8 | r=0.7 | sempre")
    for c in cls:
        print(f"  {c:<20}" + " | ".join(f"{100*res[r]['per'][c]:5.0f}" for r in [1.01, 0.9, 0.8, 0.7, 0.0]))
