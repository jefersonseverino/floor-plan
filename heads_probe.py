"""Cabeças de localização: algumas poucas cabeças dão um mapa melhor que a média das camadas do meio (TAD)?

Mesmas unidades e mesmos grupos do DINO das análises de cobertura (dumps BG_DUMP: DOTA denso, 245 unidades; P&ID, 40).
Muda só o mapa de atenção usado para pontuar os grupos.

  compute  uma passada do Qwen (Hugging Face) por unidade, com o mesmo prompt do mapa do método
           ([imagem][descrição][pergunta], query = média das palavras de conteúdo da descrição), guardando o mapa de
           CADA cabeça das camadas de atenção completa: heads/<unidade>.npz com att [camadas, cabeças, gh, gw] (float16)
           e a massa de atenção na imagem de cada cabeça.
  eval     compara os mapas (sem nenhuma chamada nova):
             tad_mid      o mapa atual do método (TAD, camadas do meio), lido do dump
             mid_plain    média de todas as cabeças das camadas do meio, sem TAD
             kang_k       k cabeças escolhidas SEM rótulos, como em Kang et al. (CVPR 2025, "Your LVLM only needs a few
                          attention heads for visual grounding"): entre as cabeças com muita atenção na imagem, as de
                          menor entropia espacial; conta-se quantas vezes cada cabeça fica entre as 10 melhores e
                          ficam as k mais frequentes. A escolha usa as imagens do outro conjunto (DOTA -> P&ID e
                          P&ID -> DOTA), para não escolher no próprio teste.
             oracle_k     k cabeças com maior AUROC contra o GT no PRÓPRIO conjunto (teto, usa rótulos)
           métricas por unidade: AUROC do mapa contra a máscara do GT (token a token), cobertura do grupo top-1 pela
           atenção e cobertura da escolha mosaico x atenção (com as probabilidades do mosaico já gravadas).

    CUDA_VISIBLE_DEVICES=1 python heads_probe.py compute --dump results/problem/dump_ge20/groups \
        --ann data/dota_v10_full/val/dota_val_coco.json --desc dota_descriptions.json --domain aerial --kw 1.0 \
        --out results/heads/dota
    python heads_probe.py eval --sets dota:results/heads/dota:results/problem/dump_ge20/groups:results/problem/mosaic_attn/mosaic_probs.jsonl \
        pid:results/heads/pid:results/pid_rec/comum_dump/groups:results/problem/pid_mosaic_attn/mosaic_probs.jsonl
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import eval_fewshot_pid as E

Image.MAX_IMAGE_PIXELS = None


def compute(a):
    import head_analysis as HA
    coco = json.load(open(a.ann))
    by_stem = {E.out_stem(i["file_name"]): i for i in coco["images"]}
    classes = {E.slug(c["name"]): c["name"] for c in coco["categories"]}
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    roots = [Path(a.ann).parent]
    w_ = "symbol" if a.domain == "pid" else "object"
    units = sorted(Path(a.dump).glob("*.npz"))
    rd = None
    for n, p in enumerate(units):
        cs, stem = p.stem.split("__", 1)
        dst = out / f"{p.stem}.npz"
        if dst.exists():
            continue
        cls = E.norm_label(classes[cs])
        im = by_stem[stem]
        path = E.resolve_img(im["file_name"], roots)
        if a.kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(a.kw * 100))}.png", a.kw)
        with Image.open(path) as src:
            img = src.convert("RGB")
        img.thumbnail((a.side, a.side), Image.LANCZOS)
        if rd is None:
            rd = HA.HeadReader(a.model)
        t0 = time.time()
        q = f'Is there at least one "{cls}" {w_} in this image? Answer Yes or No.'
        att = rd(img, q, cross=f'\nWhat a "{cls}" {w_} looks like: {descs[cls]}\n')   # [camadas, cabeças, gh, gw]
        mass = np.nan_to_num(att).sum((2, 3))
        np.savez_compressed(dst, att=att.astype(np.float16), mass=mass.astype(np.float32))
        print(f"{n + 1}/{len(units)} {p.stem}: {att.shape} {time.time() - t0:.1f}s", flush=True)


def spatial_entropy(m):
    """Kang et al.: binariza o mapa na média, componentes conexos (8 vizinhos), entropia dos tamanhos."""
    lab, k = ndimage.label(m > m.mean(), structure=np.ones((3, 3)))
    if k == 0:
        return np.inf
    s = np.bincount(lab.ravel())[1:].astype(float)
    pr = s / s.sum()
    return float(-(pr * np.log(pr)).sum())


def kang_rank(units, top=10, mass_q=0.5):
    """Frequência com que cada cabeça fica entre as `top` de menor entropia, entre as cabeças com massa na imagem
    acima do quantil mass_q daquela unidade. Sem rótulos."""
    cnt = Counter()
    for u in units:
        att, mass = u["att"], u["mass"]
        L, H = mass.shape
        thr = np.quantile(mass, mass_q)
        cand = [(spatial_entropy(att[l, h].astype(np.float32)), l, h) for l in range(L) for h in range(H)
                if mass[l, h] >= thr and np.isfinite(att[l, h]).all() and att[l, h].sum() > 0]
        for _, l, h in sorted(cand)[:top]:
            cnt[(l, h)] += 1
    return [lh for lh, _ in cnt.most_common()]


def gt_mask(gt, shape, dino_shape):
    """caixas do GT (na grade do DINO) -> máscara na grade do mapa"""
    gh, gw = shape
    dh, dw = dino_shape
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2 in gt:
        c0, r0 = int(x1 / dw * gw), int(y1 / dh * gh)
        c1, r1 = max(int(np.ceil(x2 / dw * gw)), c0 + 1), max(int(np.ceil(y2 / dh * gh)), r0 + 1)
        m[r0:r1, c0:c1] = True
    return m


def auroc(score, lab):
    lab = lab.ravel(); score = score.ravel()
    n1 = int(lab.sum()); n0 = lab.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = np.empty(score.size); r[np.argsort(score, kind="mergesort")] = np.arange(1, score.size + 1)
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def covered(mask, gt, frac=0.5):
    gh, gw = mask.shape
    c = []
    for x1, y1, x2, y2 in gt:
        c0, r0 = min(int(x1), gw - 1), min(int(y1), gh - 1)
        c1, r1 = max(int(np.ceil(x2)), c0 + 1), max(int(np.ceil(y2)), r0 + 1)
        c.append(mask[r0:r1, c0:c1].mean() >= frac)
    return np.array(c, bool)


def heads_map(att, heads):
    sel = np.stack([att[l, h].astype(np.float32) for l, h in heads])
    ok = np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)
    sel = sel[ok]
    return (sel / sel.sum((1, 2), keepdims=True)).mean(0)


def load_set(spec):
    name, hdir, ddir, mos = spec.split(":")
    probs = {}
    for l in open(mos):
        d = json.loads(l)
        probs[d["unit"]] = {int(k): v for k, v in d["p"].items()}
    units = []
    for p in sorted(Path(hdir).glob("*.npz")):
        z, d = np.load(p), np.load(Path(ddir) / p.name)
        units.append({"unit": p.stem, "att": z["att"], "mass": z["mass"], "lab": d["lab"], "g": d["g"],
                      "size": d["size"], "gt": d["gt"], "p": probs.get(p.stem)})
    return name, units


def evaluate(units, maps, alpha=0.1):
    """maps: unidade -> mapa (grade do VLM) ou None = usar o g do dump (TAD). Devolve médias."""
    au, n_obj, cov1, covc = [], 0, 0, 0
    for u in units:
        lab, gt = u["lab"], u["gt"]
        if len(gt) == 0:
            continue
        m = maps(u)
        if m is None:
            g = u["g"]
        else:
            g = np.asarray(Image.fromarray(np.ascontiguousarray(m, dtype=np.float32), mode="F").resize(
                (lab.shape[1], lab.shape[0]), Image.BILINEAR))
        au.append(auroc(g, gt_mask(gt, g.shape, lab.shape)))
        K = int(lab.max()) + 1
        score = np.array([g[lab == j].mean() if (lab == j).any() else -1 for j in range(K)])
        j1 = int(np.argmax(score))
        n_obj += len(gt)
        cov1 += covered(lab == j1, gt).sum()
        if u["p"]:
            rows = [j for j in range(K) if (lab == j).any()]
            att_ = np.array([score[j] for j in rows])
            an = (att_ - att_.min()) / (att_.max() - att_.min() + 1e-12)
            sc = [u["p"].get(j, 0.0) * (alpha + an[i]) for i, j in enumerate(rows)]
            covc += covered(lab == rows[int(np.argmax(sc))], gt).sum()
    return np.nanmean(au), cov1 / max(n_obj, 1), covc / max(n_obj, 1)


def run_eval(a):
    sets = dict(load_set(s) for s in a.sets)
    L, H = next(iter(sets.values()))[0]["mass"].shape
    mid = [(l, h) for l in range(L // 3, 2 * L // 3) for h in range(H)]
    # oráculo: AUROC de cada cabeça contra o GT, por conjunto
    oracle = {}
    for name, units in sets.items():
        A = np.zeros((L, H)); n = 0
        for u in units:
            if len(u["gt"]) == 0:
                continue
            att = u["att"].astype(np.float32)
            gm = gt_mask(u["gt"], att.shape[2:], u["lab"].shape)
            A += np.nan_to_num(np.array([[auroc(att[l, h], gm) for h in range(H)] for l in range(L)]), nan=0.5)
            n += 1
        oracle[name] = [tuple(x) for x in np.dstack(np.unravel_index(np.argsort(-(A / n), axis=None), (L, H)))[0]]
    kang = {name: kang_rank(units) for name, units in sets.items()}
    res = {}
    for name, units in sets.items():
        other = [o for o in sets if o != name]
        kang_src = kang[other[0]] if other else kang[name]
        rows = [("tad_mid (atual)", lambda u: None),
                ("mid_plain", lambda u: heads_map(u["att"], mid))]
        for k in a.ks:
            rows.append((f"kang_{k} (sem rótulos, do outro conjunto)", lambda u, k=k: heads_map(u["att"], kang_src[:k])))
            rows.append((f"kang_{k} (sem rótulos, do próprio)", lambda u, k=k: heads_map(u["att"], kang[name][:k])))
            rows.append((f"oracle_{k} (GT, teto)", lambda u, k=k: heads_map(u["att"], oracle[name][:k])))
        print(f"\n== {name}: {len(units)} unidades, {sum(len(u['gt']) for u in units)} objetos")
        print(f"{'mapa':<44}{'AUROC':>7}{'top-1 atenção':>15}{'mosaico×atenção':>17}")
        res[name] = {}
        for lbl, f in rows:
            au, c1, cc = evaluate(units, f)
            res[name][lbl] = {"auroc": au, "cov_top1": c1, "cov_combo": cc}
            print(f"{lbl:<44}{au:>7.3f}{100 * c1:>14.0f}%{100 * cc:>16.0f}%")
        print("cabeças kang (próprio):", kang[name][:max(a.ks)], "| oracle:", oracle[name][:max(a.ks)])
    json.dump({"res": res, "kang": {k: v[:20] for k, v in kang.items()}, "oracle": {k: v[:20] for k, v in oracle.items()}},
              open(Path(a.out) / "heads_eval.json", "w"), default=lambda x: [int(i) for i in x] if isinstance(x, tuple) else float(x),
              indent=1)
    for name in sets:   # formato do --map-heads do recursive_zoom.py ({"xdesc": [[camada, cabeça], ...]})
        json.dump({"xdesc": [list(map(int, x)) for x in kang[name][:20]]}, open(Path(a.out) / f"kang_heads_{name}.json", "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("compute")
    c.add_argument("--dump", required=True); c.add_argument("--ann", required=True); c.add_argument("--desc", required=True)
    c.add_argument("--domain", default="aerial"); c.add_argument("--kw", type=float, default=1.0)
    c.add_argument("--side", type=int, default=2048); c.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    c.add_argument("--out", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--sets", nargs="+", required=True, help="nome:pasta_heads:pasta_dump:mosaic_probs.jsonl")
    e.add_argument("--ks", type=lambda s: [int(x) for x in s.split(",")], default=[3, 8, 16])
    e.add_argument("--out", default="results/heads")
    a = ap.parse_args()
    compute(a) if a.cmd == "compute" else run_eval(a)


if __name__ == "__main__":
    main()
