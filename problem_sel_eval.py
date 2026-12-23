"""Cobertura dos objetos pelas JANELAS que restam depois da seleção (BG_STOP_AFTER_ASK), área e chamadas.

    python problem_sel_eval.py results/problem/sel_atual results/problem/sel_top4_sn results/problem/sel_mosaico
"""
import json, sys
import numpy as np
bins = [(20, 41, "20–40"), (41, 100, "41–99"), (100, 10 ** 9, "100+"), (0, 10 ** 9, "todas")]
KEY = "leaves" if "--leaves" in sys.argv else "accepted"
sys.argv = [x for x in sys.argv if x != "--leaves"]
extra = {"sel_mosaico": 245, "leaf_mosaico": 245}   # perguntas do mosaico (1 por unidade), feitas fora do pipeline
print(f"{'seleção':<16}" + "".join(f"{l:>9}" for *_, l in bins) + f"   área  {'folhas' if KEY == 'leaves' else 'janelas'}/unid  perguntas")
for d in sys.argv[1:]:
    rows = []
    for l in open(f"{d}/selection.jsonl"):
        u = json.loads(l); W, H = u["W"], u["H"]
        s = 8; m = np.zeros((H // s + 1, W // s + 1), bool)   # união das janelas aceitas, em grade de 8 px
        for x1, y1, x2, y2 in u[KEY]:
            m[int(max(y1, 0)) // s:int(np.ceil(min(y2, H) / s)), int(max(x1, 0)) // s:int(np.ceil(min(x2, W) / s))] = True
        c = [m[int(y1) // s:max(int(np.ceil(y2 / s)), int(y1) // s + 1), int(x1) // s:max(int(np.ceil(x2 / s)), int(x1) // s + 1)].mean() >= 0.5
             for x1, y1, x2, y2 in u["gt"]]
        rows.append({"n": len(u["gt"]), "cov": float(np.mean(c)), "area": float(m[:H // s, :W // s].mean()), "win": len(u[KEY])})
    calls = json.load(open(f"{d}/calls.json")) if __import__("os").path.exists(f"{d}/calls.json") else {}
    q = calls.get("yesno", 0) + extra.get(d.rstrip("/").split("/")[-1], 0)
    log = open(f"{d.rstrip('/')}.log").read() if False else ""
    line = f"{d.rstrip('/').split('/')[-1]:<16}"
    for lo, hi, _ in bins:
        R = [r for r in rows if lo <= r["n"] < hi]
        line += f"{100 * sum(r['cov'] * r['n'] for r in R) / sum(r['n'] for r in R):>8.0f}%"
    print(line + f"{100 * np.mean([r['area'] for r in rows]):>6.0f}%{np.mean([r['win'] for r in rows]):>9.1f}{q:>11}"
          f"   ({len(rows)} unid.)  calls={ {k: v for k, v in calls.items() if v} }")
