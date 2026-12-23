"""O mapa de atenção da descrição distingue a classe pedida das outras classes?

Para cada planta: o mapa (modo xdesc, só as cabeças escolhidas no head_analysis.py) da descrição de CADA classe.
Duas versões do mapa de cada classe:
  sem contraste  o mapa da classe (normalizado para somar 1)
  com contraste  a parte positiva de (mapa da classe - média dos mapas de todas as classes na mesma planta):
                 o que é comum a todas as descrições ("aqui tem um símbolo") se cancela
Medidas (attention ratio, como no head_analysis.py: soma dentro da caixa / média em caixas do mesmo tamanho):
  próprio        ratio nos objetos da própria classe
  outras         ratio nos objetos das OUTRAS classes
  especificidade próprio / outras  (1 = não distingue; > 1 = olha mais para a própria classe)

    python class_specificity.py --ann PID2Graph/Complete/pid_val_coco.json --desc learned_prompts/descriptions.json \
        --heads results/heads_sel/top_heads.json --exclude results/heads_sel/plants.json --out results/specificity
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import eval_fewshot_pid as E
import head_analysis as HA

try:
    from eval_iou import load_coco
except ImportError:
    load_coco = E.load_coco

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--valid", default=None)
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--per-class", type=int, default=5, help="Plantas por classe (as plantas são a união)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-width", type=float, default=0.8)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--heads", required=True, help="top_heads.json do head_analysis.py")
    ap.add_argument("--n-heads", type=int, default=3)
    ap.add_argument("--exclude", default=None, help="plants.json das plantas usadas para escolher as cabeças")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", default="results/specificity")
    ap.add_argument("--vis", action="store_true", help="Salva o mapa sem e com contraste de cada classe e planta")
    a = ap.parse_args()

    out, kw = Path(a.out), a.keep_width
    out.mkdir(parents=True, exist_ok=True)
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
    heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]

    coco = json.load(open(a.ann))
    roots = [Path(a.valid) if a.valid else None, Path(a.ann).parent]
    cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
    cls_of_img = defaultdict(set)
    for x in coco["annotations"]:
        cls_of_img[x["image_id"]].add(cat[x["category_id"]])
    pool = list(coco["images"])
    random.Random(a.seed).shuffle(pool)
    if a.exclude:
        skip = set(json.load(open(a.exclude)))
        pool = [im for im in pool if im["file_name"] not in skip]
    plants = []
    for c in classes:
        for im in [im for im in pool if c in cls_of_img[im["id"]]][:a.per_class]:
            if im not in plants:
                plants.append(im)
    print(f"{len(plants)} planta(s), {len(classes)} classes, cabeças {heads}: {len(plants) * len(classes)} passadas", flush=True)

    reader = HA.HeadReader(a.model)
    rows = defaultdict(lambda: defaultdict(list))   # classe -> medida -> valores por planta
    t0, done, total = time.perf_counter(), 0, len(plants) * len(classes)
    for im in plants:
        name, stem = im["file_name"], E.out_stem(im["file_name"])
        path = E.resolve_img(name, roots)
        if kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        ann = load_coco(coco, image_id=im["id"])

        maps = {}
        for c in classes:
            q = HA.QUESTION.replace("{cls}", c)
            att = reader(plan, q, cross=f'\nWhat a "{c}" symbol looks like: {descs[c]}\n')
            sel = np.stack([att[l, h] for l, h in heads])
            maps[c] = (sel / np.maximum(sel.sum((1, 2), keepdims=True), 1e-30)).mean(0)
            done += 1
        el = time.perf_counter() - t0
        gh, gw = next(iter(maps.values())).shape
        mean_all = np.mean([maps[c] for c in classes], axis=0)

        def boxes_of(cs):   # caixas GT (em células da grade) das classes cs
            out_b = []
            for x in ann:
                if E.norm_label(x["label"]) not in cs or (x["bbox"][0] + x["bbox"][2]) / 2 > kw * 1000:
                    continue
                b = x["bbox"]
                x1, y1 = b[0] / kw / 1000 * W, b[1] / 1000 * H
                x2, y2 = min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H
                r0, c0 = int(y1 // (H / gh)), int(x1 // (W / gw))
                out_b.append((r0, c0, max(r0 + 1, min(gh, int(np.ceil(y2 / (H / gh))))),
                              max(c0 + 1, min(gw, int(np.ceil(x2 / (W / gw)))))))
            return out_b

        line = []
        for c in classes:
            own, other = boxes_of({c}), boxes_of(set(classes) - {c})
            if not own or not other:
                continue
            for tag, m in (("sem", maps[c]), ("com", np.maximum(maps[c] - mean_all, 0.0))):
                r_own = float(HA.attention_ratio(m[None], own)[0])
                r_oth = float(HA.attention_ratio(m[None], other)[0])
                rows[c][f"proprio_{tag}"].append(r_own)
                rows[c][f"outras_{tag}"].append(r_oth)
                rows[c][f"espec_{tag}"].append(r_own / max(r_oth, 0.01))   # piso: evita dividir por ~0
            line.append(f"{c}: espec. {rows[c]['espec_sem'][-1]:.2f} -> {rows[c]['espec_com'][-1]:.2f}")
            if a.vis:
                for tag, m in (("sem", maps[c]), ("com", np.maximum(maps[c] - mean_all, 0.0))):
                    vis = plan.copy()
                    vis.thumbnail((2000, 2000))
                    hm = Image.fromarray(np.uint8(255 * np.clip(m / max(np.percentile(m, 99), 1e-30), 0, 1)))
                    vis = Image.composite(Image.new("RGB", vis.size, (255, 0, 0)), vis,
                                          hm.resize(vis.size, Image.BILINEAR).point(lambda v: v * 0.6))
                    vis.save(out / f"{E.slug(c)}_{stem}_{tag}_contraste.png")
        print(f"[{done}/{total}] {name}: " + "; ".join(line)
              + f"; falta ~{el / done * (total - done) / 60:.1f} min", flush=True)

    print("\nMediana entre as plantas (attention ratio: 1 = acaso; especificidade: 1 = não distingue a classe)")
    print(f"{'classe':<16}{'plantas':>8}{'próprio sem/com':>18}{'outras sem/com':>18}{'especificidade sem/com':>26}")
    report = {}
    for c in classes:
        r = rows[c]
        if not r:
            continue
        med = {k: float(np.median(v)) for k, v in r.items()}
        report[c] = {**med, "n_plants": len(r["espec_sem"])}
        print(f"{c:<16}{len(r['espec_sem']):>8}{med['proprio_sem']:>9.2f} /{med['proprio_com']:>6.2f}"
              f"{med['outras_sem']:>11.2f} /{med['outras_com']:>6.2f}"
              f"{med['espec_sem']:>17.2f} /{med['espec_com']:>6.2f}")
    json.dump({"per_plant": {c: dict(v) for c, v in rows.items()}, "median": report},
              open(out / "specificity.json", "w"), indent=1)
    print(f"\nsalvo em {out / 'specificity.json'}")


if __name__ == "__main__":
    main()