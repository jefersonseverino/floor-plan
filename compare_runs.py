"""Compara vários runs do recursive_zoom.py lado a lado: uma tabela por métrica, uma linha por classe.

Lê <pasta do run>/metrics.json de cada run. Tabelas: AP50, AP75, precisão, recall, regiões por planta e o número de
objetos GT (o mesmo em todos os runs do mesmo teste). A última linha é a média das classes (mAP50 na tabela de AP50).
Um * marca o melhor run de cada classe em AP50 e AP75. Os nomes das colunas são os nomes das pastas.

    python compare_runs.py results/split_desc results/split_desc_rounds results/split_fewshot results/split_fewshot_desc
    python compare_runs.py results/split_* --csv results/comparacao.csv
"""
import argparse
import csv
import json
from pathlib import Path

METRICS = [("AP50", "AP50", True), ("AP75", "AP75", True), ("precision", "precisão", False),
           ("recall", "recall", False), ("regions_per_plan", "regiões detectadas por planta", False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="pastas dos runs (cada uma com metrics.json)")
    ap.add_argument("--csv", default=None, help="Salva também todas as tabelas neste CSV")
    a = ap.parse_args()

    R = {}
    for d in a.runs:
        p = Path(d) / "metrics.json"
        if not p.exists():
            print(f"aviso: {p} não existe (o run não terminou?); pulando")
            continue
        R[Path(d).name] = json.load(open(p))
    if not R:
        raise SystemExit("nenhum metrics.json encontrado")
    names = list(R)
    classes = []
    for r in R.values():
        for c, v in r.items():
            if isinstance(v, dict) and "AP50" in v and c not in classes:
                classes.append(c)

    def cell(run, c, key):
        v = R[run].get(c)
        return v.get(key) if isinstance(v, dict) else None

    w = max(12, max(len(n) for n in names) + 2)
    rows_csv = []

    # objetos GT (o mesmo teste: deve ser igual em todos os runs)
    print("\nobjetos GT por classe")
    print(f"{'':<16}" + "".join(f"{n:>{w}}" for n in names))
    for c in classes:
        vals = [cell(n, c, "gt") for n in names]
        print(f"{c:<16}" + "".join(f"{'-' if v is None else v:>{w}}" for v in vals))
        rows_csv.append(["gt", c] + ["" if v is None else v for v in vals])
    if len({tuple(cell(n, c, "gt") for c in classes) for n in names}) > 1:
        print("  AVISO: os runs têm GT diferentes: não foram avaliados nas mesmas plantas")

    for key, title, mark in METRICS:
        print(f"\n{title}")
        print(f"{'':<16}" + "".join(f"{n:>{w}}" for n in names))
        means = {n: [] for n in names}
        for c in classes:
            vals = [cell(n, c, key) for n in names]
            best = max([v for v in vals if v is not None], default=None) if mark else None
            line = f"{c:<16}"
            for n, v in zip(names, vals):
                if v is None:
                    line += f"{'-':>{w}}"
                    continue
                means[n].append(v)
                star = "*" if mark and best is not None and v == best and len(names) > 1 else " "
                line += f"{v:>{w - 1}.3f}{star}" if key != "regions_per_plan" else f"{v:>{w - 1}.1f} "
            print(line)
            rows_csv.append([key, c] + ["" if v is None else round(v, 4) for v in vals])
        label = "mAP50" if key == "AP50" else "média"
        mrow = [sum(means[n]) / len(means[n]) if means[n] else None for n in names]
        print(f"{label:<16}" + "".join(f"{'-':>{w}}" if m is None else
                                       (f"{m:>{w - 1}.3f} " if key != "regions_per_plan" else f"{m:>{w - 1}.1f} ")
                                       for m in mrow))
        rows_csv.append([key, label] + ["" if m is None else round(m, 4) for m in mrow])

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["metrica", "classe"] + names)
            wr.writerows(rows_csv)
        print(f"\nsalvo em {a.csv}")


if __name__ == "__main__":
    main()