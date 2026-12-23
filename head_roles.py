"""Papéis das cabeças de atenção: "onde" (objectness) x "o quê" (seletividade à classe).

Para TODAS as cabeças candidatas (--n-cand), com o mapa de cada cabeça normalizado para somar 1:
  objectness   = densidade da atenção dentro das caixas de QUALQUER classe (fração da atenção / fração da área),
                 sob a consulta de cada classe (log, média)
  seletividade = densidade nas caixas da própria classe / densidade nas caixas das outras (log, média);
                 também por PAR de classes (matriz salva em head_roles.json)
  sensibilidade = 1 - correlação média entre os mapas da MESMA cabeça para classes diferentes na mesma planta
                  (0 = ignora a classe, alto = depende dela). Não usa GT.
Os grupos (k-means no plano objectness x seletividade x sensibilidade) são definidos só nas plantas de TREINO.
Testes:
  1. as cabeças formam grupos? silhouette contra um nulo gaussiano (mesma média e covariância, sem grupos)
  2. trocar texto por recortes muda mais as cabeças "o quê"? (--example-ann; 1 - correlação entre mapa da descrição e
     mapa dos recortes, por cabeça; teste de permutação entre "onde" e "o quê")
  3. mapa fatorado (média geométrica de "onde" e "o quê") x média das top-N cabeças x média de todas x contraste,
     em % da atenção nas caixas, ratio, especificidade e precisão dos tiles do zoom. Avaliado em train e em val.

    python head_roles.py --run-dir learned_grounded_split --heads results/heads_split5_geo/top_heads.json \\
        --train-ann PID2Graph/Complete/split_train_coco.json --train-plants results/roles_train.json \\
        --val-ann PID2Graph/Complete/split_test_coco.json --val-plants results/roles_val.json \\
        --example-ann PID2Graph/Complete/split_train_coco.json --classes valve,instrumentation,general,arrow
"""
import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from viz_attention import box_cells, cells_mask, split_image_tokens, tile_regions, tile_scores

Image.MAX_IMAGE_PIXELS = None
EPS = 1e-12


# ---------------------------------------------------------------- utilidades numéricas
def norm1(m):
    return m / np.maximum(m.sum(-1, keepdims=True), EPS)


def zscore(m):
    return (m - m.mean(-1, keepdims=True)) / (m.std(-1, keepdims=True) + EPS)


def dens(m, mask):
    """Densidade: % da atenção dentro da máscara / % da área da máscara. m: [H, N] (cada linha soma 1) -> [H]."""
    return (m[:, mask].sum(1) / np.maximum(m.sum(1), EPS)) / max(float(mask.mean()), EPS)


def kmeans(X, k, rng, n_init=20, it=100):
    best = None
    for _ in range(n_init):
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(it):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
            C2 = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(C, C2):
                break
            C = C2
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        inertia = float(((X - C[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def silhouette(X, lab):
    if len(set(lab.tolist())) < 2:
        return 0.0
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        same[i] = False
        if not same.any():
            s.append(0.0)
            continue
        a_ = D[i, same].mean()
        b_ = min(D[i, lab == j].mean() for j in set(lab.tolist()) if j != lab[i])
        s.append((b_ - a_) / max(a_, b_, EPS))
    return float(np.mean(s))


def gaussian_sampler(cov, n, rng):
    """Sorteia n pontos de uma gaussiana com esta covariância pela decomposição espectral (eigh). É estável mesmo com
    covariância singular ou mal condicionada; o multivariate_normal usa SVD e falha ("SVD did not converge")."""
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    L = vecs * np.sqrt(np.clip(vals, 0.0, None))
    return lambda: rng.standard_normal((n, cov.shape[0])) @ L.T


def warn_nonfinite(m, what, heads_names):
    """Avisa (uma linha) se o mapa de alguma cabeça tem NaN/inf; é a origem mais provável de medidas não finitas."""
    bad = ~np.isfinite(m).all(1)
    if bad.any():
        print(f"  AVISO: mapa com NaN/inf em {what}: cabeças {[heads_names[i] for i in np.where(bad)[0]]}", flush=True)


# ---------------------------------------------------------------- dados
def load_plants(E, load_coco, ann, plants_json, kw, run):
    coco = json.load(open(ann))
    roots = [None, Path(ann).parent]
    names = set(json.load(open(plants_json)))
    out = []
    for im in [im for im in coco["images"] if im["file_name"] in names]:
        path = E.resolve_img(im["file_name"], roots)
        if kw < 1.0:
            path = E.cropped_plan(path, run / "cropped" / f"{E.out_stem(im['file_name'])}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        boxes = defaultdict(list)
        for x in load_coco(coco, image_id=im["id"]):
            b = x["bbox"]
            if (b[0] + b[2]) / 2 <= kw * 1000:
                boxes[E.norm_label(x["label"])].append((b[0] / kw / 1000 * W, b[1] / 1000 * H,
                                                        min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H))
        out.append((im["file_name"], plan, dict(boxes)))
    return out


def head_maps(BD, heads):
    """Mapa de CADA cabeça da última passada: cada query (palavra) normalizada para somar 1, média das queries,
    cada cabeça normalizada para somar 1. -> [n_heads, n_tokens_planta]"""
    rows = []
    for hd in heads:
        r = np.asarray(BD._ATTQ[hd].numpy(), dtype=np.float64)
        rows.append((r / np.maximum(r.sum(1, keepdims=True), 1e-30)).mean(0))
    return norm1(np.stack(rows)).astype(np.float32)


def crop_pass(M, BD, heads, plan, cls, crops):
    """Prompt [planta][recortes][pergunta]; query = tokens dos recortes (o modo 'crops' do viz_attention.py)."""
    import torch
    D = M.diag
    content = [{"type": "text", "text": "Here is a P&ID drawing: "}, {"type": "image"},
               {"type": "text", "text": f'\nHere are {len(crops)} examples of the "{cls}" symbol: '}] + \
              [{"type": "image"} for _ in crops] + [{"type": "text", "text": f'\nWhere are the "{cls}" symbols in the drawing?'}]
    text = D.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = D.proc(text=[text], images=[plan] + crops, return_tensors="pt").to(D.model.device)
    ids = inputs["input_ids"][0].cpu()
    pos = (ids == D.image_token).nonzero().flatten()
    plan_pos, crop_pos, gh, gw = split_image_tokens(pos, inputs["image_grid_thw"].tolist(), D.merge)
    for dct in (BD._ATT, BD._VAL, BD._PHI, BD._DIMS, BD._ATTQ):
        dct.clear()
    BD._CFG["q"], BD._CFG["img"] = crop_pos, plan_pos
    with torch.no_grad():
        D.model(**inputs, use_cache=False)
    BD._CFG["q"] = None
    return head_maps(BD, heads), gh, gw


def collect(split, plants, classes, best, M, BD, heads, cache, cache_file, crop_fn, shots, heads_names):
    """Mapas por cabeça de cada (planta, classe): 'desc' (descrição escolhida) e, com crop_fn, 'crops' (só nas classes com GT)."""
    store = {}
    for name, plan, boxes in plants:
        ent = {"shape": None, "desc": {}, "crops": {}}
        dirty = False
        for cls in classes:
            key = f"{name}|{cls}|{hashlib.md5(best[cls].encode()).hexdigest()[:8]}|desc"
            if key not in cache:
                _, gh, gw = M.word_maps(plan, cls, best[cls], "mean")
                cache[key] = {"shape": (gh, gw), "map": head_maps(BD, heads)}
                dirty = True
            ent["desc"][cls], ent["shape"] = cache[key]["map"], cache[key]["shape"]
            warn_nonfinite(ent["desc"][cls], f"{name} / {cls} (descrição)", heads_names)
        if crop_fn:
            for cls in classes:
                if not boxes.get(cls):
                    continue
                key = f"{name}|{cls}|crops{shots}"
                if key not in cache:
                    mp, gh, gw = crop_pass(M, BD, heads, plan, cls, crop_fn(cls))
                    cache[key] = {"shape": (gh, gw), "map": mp}
                    dirty = True
                if cache[key]["shape"] == ent["shape"]:
                    ent["crops"][cls] = cache[key]["map"]
                    warn_nonfinite(ent["crops"][cls], f"{name} / {cls} (recortes)", heads_names)
        if dirty:
            pickle.dump(cache, open(cache_file, "wb"))
        store[name] = ent
        print(f"[{split}] {name}: {len(classes)} classes ok" + (" (+ recortes)" if crop_fn else ""), flush=True)
    return store


def plant_masks(boxes, W, H, gh, gw):
    return {k: cells_mask(box_cells(v, W, H, gh, gw), gh, gw).ravel() for k, v in boxes.items() if v}


# ---------------------------------------------------------------- estatísticas por cabeça
def head_stats(store, plants, classes, nH):
    ci = {c: i for i, c in enumerate(classes)}
    obj, sel, sens = [], [], []
    pair_sum, pair_n = np.zeros((nH, len(classes), len(classes))), np.zeros((len(classes), len(classes)))
    for name, plan, boxes in plants:
        d = store[name]
        gh, gw = d["shape"]
        W, H = plan.size
        masks = plant_masks(boxes, W, H, gh, gw)
        maps = d["desc"]
        cs = [c for c in classes if c in maps]
        if len(cs) >= 2:
            Z = {c: zscore(maps[c]) for c in cs}
            cors = [(Z[c] * Z[e]).mean(1) for i, c in enumerate(cs) for e in cs[i + 1:]]
            sens.append(1 - np.mean(cors, axis=0))
        if not masks:
            continue
        anym = np.any(list(masks.values()), axis=0)
        for c in cs:
            own = masks.get(c)
            if own is None or not own.any():
                continue
            m = maps[c]
            d_own = np.maximum(dens(m, own), EPS)
            obj.append(np.log(np.maximum(dens(m, anym), EPS)))
            oth = np.any([v for k, v in masks.items() if k != c] or [np.zeros_like(own)], axis=0) & ~own
            if oth.any():
                sel.append(np.log(d_own / np.maximum(dens(m, oth), EPS)))
            for e in classes:
                if e != c and e in masks:
                    me = masks[e] & ~own
                    if me.any():
                        pair_sum[:, ci[c], ci[e]] += np.log(d_own / np.maximum(dens(m, me), EPS))
                        pair_n[ci[c], ci[e]] += 1
    if not obj or not sel or not sens:
        raise SystemExit("poucas plantas/classes com GT para medir as cabeças")
    pair = np.where(pair_n[None] > 0, pair_sum / np.maximum(pair_n[None], 1), np.nan)
    return np.mean(obj, 0), np.mean(sel, 0), np.mean(sens, 0), pair


def find_groups(F, k, seed):
    rng = np.random.default_rng(seed)
    X = (F - F.mean(0)) / (F.std(0) + EPS)
    lab, C = kmeans(X, k, rng)
    print("\nSEPARAÇÃO EM GRUPOS (silhouette no plano objectness x seletividade x sensibilidade; nulo = gaussiana com a mesma"
          " média e covariância, ou seja, um contínuo sem grupos)")
    sample = gaussian_sampler(np.cov(X.T), len(X), rng)
    res = {}
    for kk in (2, 3, 4):
        if kk >= len(X):
            continue
        s_obs = silhouette(X, kmeans(X, kk, rng)[0])
        null = [silhouette(Xn, kmeans(Xn, kk, rng, n_init=5)[0]) for Xn in (sample() for _ in range(200))]
        p = (1 + sum(n_ >= s_obs for n_ in null)) / (1 + len(null))
        res[kk] = {"silhouette": s_obs, "nulo_medio": float(np.mean(null)), "p": p}
        print(f"  k={kk}: silhouette {s_obs:.2f} | nulo {np.mean(null):.2f} | p = {p:.3f}"
              f"{'  <- grupos além do acaso' if p < 0.05 else ''}")
    zc = C
    where_s, what_s = zc[:, 0] - zc[:, 1] - zc[:, 2], zc[:, 1] + zc[:, 2] - zc[:, 0]
    w, q = int(np.argmax(where_s)), int(np.argmax(what_s))
    return lab, C, (w if w != q else None), (q if w != q else None), res


# ---------------------------------------------------------------- métricas do mapa
def map_metrics(m, shape, own, oth, centres_has, order_fn, ks):
    m = np.asarray(m, dtype=np.float64)
    m = m / max(m.sum(), EPS)
    d_own = dens(m[None], own)[0]
    r = {"pin": float(m[own].sum()), "ratio": float(d_own),
         "spec": float(d_own / max(dens(m[None], oth)[0], EPS)) if oth.any() else float("nan")}
    order = order_fn(m.reshape(shape))
    for k in ks:
        r[f"p@{k}"] = float(centres_has[order[:k]].mean())
    return r


def evaluate(store, plants, classes, top, W_idx, Q_idx, tile_ks, split):
    rows = []
    for name, plan, boxes in plants:
        d = store[name]
        gh, gw = d["shape"]
        W, H = plan.size
        masks = plant_masks(boxes, W, H, gh, gw)
        tiles = tile_regions(W, H, 3, 0.2)
        maps = d["desc"]
        cs = [c for c in classes if c in maps]
        base = {k: norm1(maps[k][top].mean(0)) for k in cs}
        mean_base = np.mean([base[k] for k in cs], axis=0)
        order_fn = lambda m2: np.argsort(-tile_scores(m2, tiles, W, H, "mean"))
        for c in cs:
            own = masks.get(c)
            if own is None or not own.any():
                continue
            oth = np.any([v for k, v in masks.items() if k != c] or [np.zeros_like(own)], axis=0) & ~own
            centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes[c]]
            has = np.array([any(t[0] <= cx <= t[2] and t[1] <= cy <= t[3] for cx, cy in centres) for t in tiles])
            where_m = norm1(maps[c][W_idx].mean(0)) if W_idx is not None else None
            what_m = norm1(maps[c][Q_idx].mean(0)) if Q_idx is not None else None
            cand = {f"média top-{len(top)} cabeças": base[c],
                    "média de todas as candidatas": norm1(maps[c].mean(0))}
            con = np.maximum(base[c] - mean_base, 0.0)
            cand["contraste (top-N)"] = norm1(con) if con.sum() > 0 else base[c]
            if where_m is not None and what_m is not None:
                cand["só 'onde'"], cand["só 'o quê'"] = where_m, what_m
                cand["FATORADO onde x o quê"] = norm1(np.sqrt(where_m * what_m))
            for label, m in cand.items():
                r = map_metrics(m, (gh, gw), own, oth, has, order_fn, tile_ks)
                r.update({"split": split, "plant": name, "cls": c, "map": label})
                rows.append(r)
    return rows


def summarize(rows, tile_ks, title):
    maps = list(dict.fromkeys(r["map"] for r in rows))
    print(f"\n{title}")
    print(f"  {'mapa':<32}{'n':>5}{'% nas caixas':>14}{'ratio':>8}{'espec.':>8}" + "".join(f"{'p@' + str(k):>8}" for k in tile_ks))
    gm = lambda v: float(np.exp(np.nanmean(np.log(np.maximum(v, EPS))))) if len(v) else float("nan")
    for mp in maps:
        rs = [r for r in rows if r["map"] == mp]
        sp = [r["spec"] for r in rs if r["spec"] == r["spec"]]
        print(f"  {mp:<32}{len(rs):>5}{100 * np.mean([r['pin'] for r in rs]):>13.0f}%{gm([r['ratio'] for r in rs]):>8.1f}"
              f"{gm(sp):>8.1f}" + "".join(f"{100 * np.mean([r[f'p@{k}'] for r in rs]):>7.0f}%" for k in tile_ks))
    f = "FATORADO onde x o quê"
    if f in maps:
        key = lambda r: (r["plant"], r["cls"])
        by = {mp: {key(r): r for r in rows if r["map"] == mp} for mp in maps}
        for other in (m for m in maps if m != f and not m.startswith("só")):
            common = set(by[f]) & set(by[other])
            wins = np.mean([by[f][k]["pin"] > by[other][k]["pin"] for k in common]) if common else float("nan")
            print(f"    fatorado ganha de '{other}' em % nas caixas em {100 * wins:.0f}% dos {len(common)} pares (planta, classe)")
    print("  por classe (% nas caixas / espec.):")
    for c in dict.fromkeys(r["cls"] for r in rows):
        parts = []
        for mp in maps:
            rs = [r for r in rows if r["map"] == mp and r["cls"] == c]
            sp = [r["spec"] for r in rs if r["spec"] == r["spec"]]
            parts.append(f"{mp.split(' ')[0]} {100 * np.mean([r['pin'] for r in rs]):.0f}%/{gm(sp):.1f}")
        print(f"    {c:<18}" + " | ".join(parts))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="saída do learn_grounded_prompts.py (descriptions.json)")
    ap.add_argument("--heads", required=True, help="top_heads.json")
    ap.add_argument("--train-ann", required=True)
    ap.add_argument("--train-plants", required=True)
    ap.add_argument("--val-ann", default=None, help="padrão: o mesmo COCO do treino")
    ap.add_argument("--val-plants", default=None, help="sem isto, o mapa fatorado só é avaliado no treino (em amostra)")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--n-cand", type=int, default=40, help="quantas cabeças candidatas medir (as primeiras de top_heads['xdesc'])")
    ap.add_argument("--n-heads", type=int, default=3, help="quantas cabeças entram na linha de base 'média top-N' e no contraste")
    ap.add_argument("--k", type=int, default=2, help="número de grupos")
    ap.add_argument("--keep-width", type=float, default=0.8)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--example-ann", default=None, help="teste 2 (texto x recortes): COCO de onde vêm os recortes")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--crop-pad", type=float, default=0.3)
    ap.add_argument("--crop-size", type=int, default=336)
    ap.add_argument("--tile-k", default="8,16")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import dilution_test as BD
    import eval_fewshot_pid as E
    from learn_grounded_prompts import Model
    try:
        from eval_iou import load_coco
    except ImportError:
        load_coco = E.load_coco

    run = Path(a.run_dir)
    out = run / "head_roles"
    out.mkdir(parents=True, exist_ok=True)
    best = json.load(open(run / "descriptions.json"))
    classes = [E.norm_label(c) for c in a.classes.split(",")] if a.classes else list(best)
    classes = [c for c in classes if c in best]
    cand = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_cand]]
    nH = len(cand)
    top = list(range(min(a.n_heads, nH)))
    tile_ks = [int(k) for k in a.tile_k.split(",") if k.strip()]
    hname = [f"L{l}H{h}" for l, h in cand]

    splits = {"train": load_plants(E, load_coco, a.train_ann, a.train_plants, a.keep_width, run)}
    if a.val_plants:
        splits["val"] = load_plants(E, load_coco, a.val_ann or a.train_ann, a.val_plants, a.keep_width, run)
    print({s: [p[0] for p in v] for s, v in splits.items()}, flush=True)
    if "val" in splits:   # o teste 3 em "val" só vale se as plantas forem outras
        shared = {p[0] for p in splits["train"]} & {p[0] for p in splits["val"]}
        if shared:
            print(f"AVISO: {len(shared)} planta(s) de val também estão no treino ({sorted(shared)}): o resultado em val fica "
                  f"em parte EM AMOSTRA", flush=True)

    M = Model(a.model, cand)
    crop_fn = None
    if a.example_ann:
        ex_coco = json.load(open(a.example_ann))
        cc = {}

        def crop_fn(cls):
            if cls not in cc:
                d = run / "viz" / "exemplos"
                d.mkdir(parents=True, exist_ok=True)
                paths = []
                for i, (im, box) in enumerate(E.pick_crop_examples(ex_coco, cls, a.shots), 1):
                    p = d / f"{E.slug(cls)}_{i}.png"
                    if not p.exists():
                        E.make_crop(str(E.resolve_img(im["file_name"], [None, Path(a.example_ann).parent])), box, str(p),
                                    a.crop_pad, a.crop_size)
                    paths.append(p)
                cc[cls] = [Image.open(p).convert("RGB") for p in paths]
            return cc[cls]

    tag = hashlib.md5(json.dumps([cand, a.keep_width, a.model]).encode()).hexdigest()[:8]
    stores = {}
    for s, pl in splits.items():
        cf = out / f"maps_{s}_{tag}.pkl"
        cache = pickle.load(open(cf, "rb")) if cf.exists() else {}
        stores[s] = collect(s, pl, classes, best, M, BD, cand, cache, cf, crop_fn, a.shots, hname)

    # ---- 1. estatísticas por cabeça (treino) e grupos
    obj, sel, sens, pair = head_stats(stores["train"], splits["train"], classes, nH)
    F = np.stack([obj, sel, sens], 1)
    bad = ~np.isfinite(F)
    if bad.any():   # NaN/inf quebram o k-means e o nulo: troca pela mediana da coluna e avisa de onde veio
        names = ["objectness", "seletividade", "sensibilidade"]
        print("AVISO: medidas não finitas (NaN/inf), trocadas pela mediana da coluna: "
              + ", ".join(f"{hname[i]} {names[j]}" for i, j in zip(*np.where(bad))), flush=True)
        for j in range(F.shape[1]):
            ok = np.isfinite(F[:, j])
            F[~ok, j] = np.median(F[ok, j]) if ok.any() else 0.0
        obj, sel, sens = F[:, 0], F[:, 1], F[:, 2]
    lab, C, w, q, sil = find_groups(F, a.k, a.seed)
    role = {}
    for j in range(a.k):
        role[j] = "onde" if j == w else "o quê" if j == q else f"grupo {j}"
    print(f"\nCABEÇAS (treino). objectness = exp(log densidade em qualquer classe); seletividade = exp(log própria/outras); "
          f"sensibilidade = 1 - corr entre classes\n  {'cabeça':<9}{'objectness':>11}{'seletiv.':>10}{'sensib.':>9}  grupo")
    for i in np.argsort(lab, kind="stable"):
        print(f"  {hname[i]:<9}{np.exp(obj[i]):>11.2f}{np.exp(sel[i]):>10.2f}{sens[i]:>9.2f}  {role[lab[i]]}"
              f"{'   <- top-' + str(a.n_heads) if i in top else ''}")
    for j in range(a.k):
        idx = np.where(lab == j)[0]
        print(f"  [{role[j]}] n={len(idx)}: objectness {np.exp(obj[idx]).mean():.2f}, seletividade {np.exp(sel[idx]).mean():.2f},"
              f" sensibilidade {sens[idx].mean():.2f}; top-{a.n_heads} neste grupo: {sum(1 for i in top if lab[i] == j)}")
    print("\nPIOR PAR de classes por cabeça top-N (seletividade própria/outra; < 1 = a cabeça prefere a classe errada):")
    for i in top:
        pm = pair[i]
        if np.isnan(pm).all():
            continue
        ci_, ei_ = np.unravel_index(np.nanargmin(pm), pm.shape)
        print(f"  {hname[i]}: {classes[ci_]} consultada, atenção vai mais para {classes[ei_]} (x{np.exp(pm[ci_, ei_]):.2f})")

    W_idx = np.where(lab == w)[0] if w is not None else None
    Q_idx = np.where(lab == q)[0] if q is not None else None
    if W_idx is None:
        print("\n'onde' e 'o quê' caíram no mesmo grupo: o mapa fatorado não é definido com estes grupos.")

    # ---- 2. texto x recortes por cabeça
    change = None
    if crop_fn:
        change = {}
        for s, pl in splits.items():
            ch = []
            for name, plan, boxes in pl:
                d = stores[s][name]
                for c, mc in d["crops"].items():
                    ch.append(1 - (zscore(d["desc"][c]) * zscore(mc)).mean(1))
            if ch:
                change[s] = np.mean(ch, axis=0)
        for s, chg in change.items():
            print(f"\nTESTE 2 ({s}): quanto o mapa de cada cabeça muda ao trocar a descrição pelos recortes (1 - correlação)")
            if W_idx is not None and Q_idx is not None:
                diff = chg[Q_idx].mean() - chg[W_idx].mean()
                rng = np.random.default_rng(a.seed)
                pool, nq = np.concatenate([W_idx, Q_idx]), len(Q_idx)
                null = []
                for _ in range(5000):
                    pp = rng.permutation(pool)
                    null.append(chg[pp[:nq]].mean() - chg[pp[nq:]].mean())
                p = float(np.mean(np.abs(null) >= abs(diff)))
                print(f"  'onde': {chg[W_idx].mean():.3f} | 'o quê': {chg[Q_idx].mean():.3f} | diferença {diff:+.3f} "
                      f"(permutação, p = {p:.3f}); a hipótese prevê 'o quê' > 'onde'")
            print(f"  correlação entre a mudança e a sensibilidade das cabeças: {np.corrcoef(chg, sens)[0, 1]:+.2f}")

    # ---- 3. mapa fatorado x linhas de base
    allrows = []
    for s, pl in splits.items():
        rows = evaluate(stores[s], pl, classes, top, W_idx, Q_idx, tile_ks, s)
        allrows += rows
        note = "" if s == "val" or "val" in splits else "  [EM AMOSTRA: os grupos vieram destas plantas]"
        summarize(rows, tile_ks, f"TESTE 3 ({s}): mapas por (planta, classe){note}")

    # ---- salvar
    js = lambda x: None if x is None else float(x)
    json.dump({"cabecas": [{"cabeca": hname[i], "objectness": js(np.exp(obj[i])), "seletividade": js(np.exp(sel[i])),
                            "sensibilidade": js(sens[i]), "grupo": role[lab[i]], "top_n": bool(i in top),
                            "mudanca_texto_recortes": {s: js(c[i]) for s, c in (change or {}).items()}}
                           for i in range(nH)],
               "classes": classes, "par_seletividade_log": np.nan_to_num(pair, nan=0.0).tolist(),
               "silhouette": {str(k): v for k, v in sil.items()},
               "grupos": {"onde": W_idx.tolist() if W_idx is not None else None,
                          "o_que": Q_idx.tolist() if Q_idx is not None else None},
               "linhas": allrows}, open(out / "head_roles.json", "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.scatter(np.exp(obj), np.exp(sel), c=lab, s=40 + 260 * sens / max(sens.max(), EPS), cmap="coolwarm", alpha=0.8)
        for i in range(nH):
            ax.annotate(hname[i], (np.exp(obj[i]), np.exp(sel[i])), fontsize=6, xytext=(3, 3), textcoords="offset points",
                        weight="bold" if i in top else None)
        ax.axhline(1, color="gray", lw=0.5)
        ax.axvline(1, color="gray", lw=0.5)
        ax.set_xlabel("objectness (densidade em qualquer classe; 1 = acaso)")
        ax.set_ylabel("seletividade (própria / outras; 1 = indiferente)")
        ax.set_title("cabeças no plano objectness x seletividade (tamanho = sensibilidade; negrito = top-N)")
        ax.title.set_fontsize(8)
        fig.tight_layout()
        fig.savefig(out / "plano.png", dpi=150)
        print(f"\nsalvo: {out / 'plano.png'}, {out / 'head_roles.json'}")
    except ImportError:
        print(f"\nsalvo: {out / 'head_roles.json'} (sem matplotlib, sem o gráfico)")


if __name__ == "__main__":
    main()