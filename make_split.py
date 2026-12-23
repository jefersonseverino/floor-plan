"""Divide as plantas em TREINO e TESTE, por planta, com as classes raras nos dois lados.

Os pid_train/val/test_coco.json dos seus dados têm as mesmas 762 plantas e as mesmas anotações; este script cria um
teste de verdade. Escolhe ~--test-frac das plantas para o teste, começando pelas classes mais raras: para cada classe
(da mais rara à mais comum) vai sorteando plantas que a contêm até o teste ter ~--test-frac dos objetos dela; depois
completa com plantas sorteadas até a fração pedida. Sorteio com semente fixa.

Escreve, em --out-dir (padrão: a pasta do --ann, onde estão as imagens):
  split_train_coco.json  split_test_coco.json   (mesmo formato do original; os file_name não mudam)
  split_train_plants.json  split_test_plants.json   (listas de nomes, para --exclude)
e mostra, por classe, quantos objetos e plantas ficam em cada lado.

Depois, TUDO o que aprende usa só o treino (--example-ann e --loc-ann = split_train; escolha das cabeças, descrições,
crops do few-shot) e a avaliação usa só o teste (--ann = split_test).

    python make_split.py --ann PID2Graph/Complete/pid_train_coco.json --test-frac 0.2 --seed 0
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["valve", "instrumentation", "general", "arrow", "inlet/outlet", "pump", "tank"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO de origem (as 762 plantas)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="Fração das plantas que vai para o teste")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default=",".join(CLASSES), help="Classes que precisam aparecer no teste")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    coco = json.load(open(a.ann))
    out = Path(a.out_dir) if a.out_dir else Path(a.ann).parent
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    count, total = defaultdict(Counter), Counter()
    for x in coco["annotations"]:
        n = cat[x["category_id"]]
        count[x["image_id"]][n] += 1
        total[n] += 1

    ids = [im["id"] for im in coco["images"]]
    random.Random(a.seed).shuffle(ids)
    n_test = round(a.test_frac * len(ids))
    test, test_cnt = set(), Counter()
    for c in sorted(classes, key=lambda c: total[c]):   # das mais raras para as mais comuns
        target = a.test_frac * total[c]
        for i in ids:
            if test_cnt[c] >= target:
                break
            if i in test or not count[i][c]:
                continue
            test.add(i)
            test_cnt.update(count[i])
    for i in ids:   # completa até a fração pedida
        if len(test) >= n_test:
            break
        test.add(i)

    name = {im["id"]: im["file_name"] for im in coco["images"]}
    for tag, sel in (("train", set(ids) - test), ("test", test)):
        sub = dict(coco)
        sub["images"] = [im for im in coco["images"] if im["id"] in sel]
        sub["annotations"] = [x for x in coco["annotations"] if x["image_id"] in sel]
        json.dump(sub, open(out / f"split_{tag}_coco.json", "w"))
        json.dump(sorted(name[i] for i in sel), open(out / f"split_{tag}_plants.json", "w"), indent=1)

    print(f"{len(ids)} plantas: {len(ids) - len(test)} no treino, {len(test)} no teste "
          f"({100 * len(test) / len(ids):.0f}%)\n")
    print(f"{'classe':<16}{'objetos treino':>16}{'objetos teste':>15}{'plantas treino':>16}{'plantas teste':>15}")
    for c in classes + [c for c in total if c not in classes]:
        tr_o = sum(count[i][c] for i in ids if i not in test)
        te_o = sum(count[i][c] for i in test)
        tr_p = sum(1 for i in ids if i not in test and count[i][c])
        te_p = sum(1 for i in test if count[i][c])
        flag = "   <- poucos no treino" if c in classes and tr_o < 30 else ""
        print(f"{c:<16}{tr_o:>16}{te_o:>15}{tr_p:>16}{te_p:>15}{flag}")
    dom = lambda s: Counter(name[i].split("/")[0] for i in s)
    print(f"\nde onde vêm as plantas (pasta): treino {dict(dom(set(ids) - test))}, teste {dict(dom(test))}")
    print(f"\nescritos em {out}: split_train_coco.json, split_test_coco.json, split_*_plants.json")


if __name__ == "__main__":
    main()