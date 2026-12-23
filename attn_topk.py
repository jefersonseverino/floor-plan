"""Quantas valves do GT cada método alcança, nas plantas originais (nada é apagado nem modificado).

Uma valve é ALCANÇADA se ela está INTEIRA marcada pelo método (todos os patches dela).
  DINO          : o melhor que o DINO consegue sozinho = os --top grupos do k-means que alcançam mais valves (pelo GT)
  atenção       : os patches com atenção > --att-thr x o máximo do mapa (0.8, como você binarizou antes)
  DINO+atenção  : os --top grupos de maior atenção média (o pipeline)
  2 passos      : dentro da região do DINO+atenção, k-means de novo (--k2 grupos, com os MESMOS embeddings do DINO) e
                  ficam os --top2 subgrupos de maior atenção média (o mesmo mapa; nenhuma chamada nova ao VLM)
Só lê o cache dos mapas (não chama o VLM).

Saída: uma linha por planta (ordenadas pelo número de valves), a média, um gráfico (--save) e uma imagem por planta em
--vis com quatro painéis lado a lado (DINO | atenção | DINO+atenção | 2 passos): a região marcada pelo método em azul e as valves
em verde (alcançada) ou vermelho (perdida).

    CUDA_VISIBLE_DEVICES=1 python valve_cover.py
"""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--out", default="results/pid_attn_s2048", help="pasta do run (cache/ com os mapas e cropped/)")
ap.add_argument("--map-side", type=int, default=2048, help="o --map-side do run")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--cls", default="valve")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--cluster-max", type=float, default=0.3)
ap.add_argument("--top", type=int, default=2, help="grupos do DINO (como --bg-attn-top)")
ap.add_argument("--k2", type=int, default=8, help="2ª redução: grupos do k-means DENTRO da região do 1º passo")
ap.add_argument("--top2", type=int, default=2, help="2ª redução: subgrupos de maior atenção média que ficam")
ap.add_argument("--att-thr", type=float, default=0.8, help="atenção: marca os patches com valor > isto x o máximo do mapa")
ap.add_argument("--vis", default="results/valve_cover")
ap.add_argument("--save", default="results/valve_cover.png")
a = ap.parse_args()

OUT, kw, cls = Path(a.out), a.kw, E.norm_label(a.cls)
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
desc = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}.get(cls, "")
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k), kw, OUT)
coco = json.load(open(a.ann))
vis = Path(a.vis)
vis.mkdir(parents=True, exist_ok=True)


def amap(stem):
    key = ["mapgrid", a.map_model, heads, a.map_side, desc, cls, stem, kw]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = OUT / "cache" / h[:2] / f"{h}.json"
    return np.array(json.load(open(p)), dtype=np.float32) if p.exists() else None


def otsu(v):
    """Limiar de Otsu (separa os valores em dois grupos com a menor variância interna)."""
    v = v.ravel()
    hist, edges = np.histogram(v, bins=256)
    c = (edges[:-1] + edges[1:]) / 2
    w0, w1 = np.cumsum(hist), np.cumsum(hist[::-1])[::-1]
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.cumsum((hist * c)[::-1]) / np.maximum(np.cumsum(hist[::-1]), 1))[::-1]
    between = w0[:-1] * w1[1:] * (m0[:-1] - m1[1:]) ** 2
    return c[int(np.argmax(between))]


rows = []
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    plan_p = OUT / "cropped" / f"{stem}_w{int(round(kw * 100))}.png"
    m = amap(stem)
    if m is None or not plan_p.exists():
        continue
    plan = Image.open(plan_p).convert("RGB")
    W, H = plan.size
    boxes = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H]
             for x in E.load_coco(coco, im["id"]) if E.norm_label(x["label"]) == cls
             for b in [x["bbox"]] if (b[0] + b[2]) / 2 <= kw * 1000]
    if not boxes:
        continue
    F = dino._feats(plan)   # embeddings dos patches: calculados uma vez, usados nos dois passos
    gh, gw, Dd = F.shape
    lab = dino._kmeans(F.reshape(-1, Dd).to(dino.dev).float(), a.k, seed=0).reshape(gh, gw)
    size = np.bincount(lab.ravel(), minlength=a.k) / lab.size
    g = np.asarray(Image.fromarray(m, mode="F").resize((gw, gh), Image.BILINEAR))
    cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
    obs = []
    for b in boxes:   # patches da valve: os que têm o centro dentro da caixa (no mínimo o patch do centro dela)
        ins = (cy[:, None] >= b[1]) & (cy[:, None] <= b[3]) & (cx[None, :] >= b[0]) & (cx[None, :] <= b[2])
        if not ins.any():
            ins = np.zeros((gh, gw), bool)
            ins[min(gh - 1, int((b[1] + b[3]) / 2 / H * gh)), min(gw - 1, int((b[0] + b[2]) / 2 / W * gw))] = True
        obs.append(ins)
    hit = lambda M: [bool(M[o].all()) for o in obs]   # alcançada = a valve INTEIRA está marcada
    ok = [j for j in range(a.k) if size[j] <= a.cluster_max]
    # DINO: os --top grupos que alcançam mais valves (escolhidos um a um, pelo GT)
    best = []
    for _ in range(a.top):
        rest = [j for j in ok if j not in best]
        if not rest:
            break
        best.append(max(rest, key=lambda j: (sum(hit(np.isin(lab, best + [j]))), -size[j])))
    Dn = np.isin(lab, best)
    At = g > a.att_thr * g.max()
    score = [float(g[lab == j].mean()) if j in ok else -1.0 for j in range(a.k)]
    chosen = [int(j) for j in np.argsort(score)[::-1][:a.top] if score[j] >= 0]
    Da = np.isin(lab, chosen)
    # 2ª redução: k-means de novo, só nos patches de Da (mesmos embeddings, sem rodar o DINO de novo), e os --top2
    # subgrupos de maior atenção média ficam
    idx = np.flatnonzero(Da.ravel())
    k2 = min(a.k2, len(idx))
    sub = dino._kmeans(F.reshape(-1, Dd)[idx].to(dino.dev).float(), k2, seed=0) if k2 > 1 else np.zeros(len(idx), int)
    gs = g.ravel()[idx]
    sc2 = [float(gs[sub == j].mean()) if (sub == j).any() else -1.0 for j in range(k2)]
    keep2 = [int(j) for j in np.argsort(sc2)[::-1][:a.top2] if sc2[j] >= 0]
    D2 = np.zeros(gh * gw, bool)
    D2[idx[np.isin(sub, keep2)]] = True
    D2 = D2.reshape(gh, gw)
    res = {"DINO": hit(Dn), "atenção": hit(At), "DINO+atenção": hit(Da), "2 passos": hit(D2)}
    rec = {k: 100 * np.mean(v) for k, v in res.items()}
    occ = {"DINO": 100 * Dn.mean(), "atenção": 100 * At.mean(), "DINO+atenção": 100 * Da.mean(),
           "2 passos": 100 * D2.mean()}   # % da planta marcada
    rows.append((stem, len(boxes), rec["DINO"], rec["atenção"], rec["DINO+atenção"], rec["2 passos"],
                 occ["DINO"], occ["atenção"], occ["DINO+atenção"], occ["2 passos"]))

    # imagem: três painéis, cada um só com a região do seu método (azul) e as valves (verde = alcançada, vermelho = perdida)
    base = plan.convert("L").convert("RGB")
    base.thumbnail((1400, 1400))
    sx, sy = base.size[0] / W, base.size[1] / H
    panels = []
    for nome, M in (("DINO", Dn), ("atenção", At), ("DINO+atenção", Da), ("2 passos", D2)):
        mk = Image.fromarray(np.uint8(255 * 0.45 * M)).resize(base.size, Image.NEAREST)
        p = Image.composite(Image.new("RGB", base.size, (0, 90, 255)), base, mk)
        d = ImageDraw.Draw(p)
        for b, h in zip(boxes, res[nome]):
            d.rectangle([b[0] * sx - 2, b[1] * sy - 2, b[2] * sx + 2, b[3] * sy + 2],
                        outline=(0, 200, 0) if h else (230, 0, 0), width=3)
        d.rectangle([0, 0, base.size[0], 34], fill=(255, 255, 255))
        d.text((8, 4), f"{nome}: alcança {sum(res[nome])} de {len(boxes)} valves ({rec[nome]:.0f}%) | "
                       f"ocupa {occ[nome]:.1f}% da planta", fill=(0, 0, 0))
        d.text((8, 18), "azul = região do método | verde = valve alcançada | vermelho = perdida", fill=(90, 90, 90))
        panels.append(p)
    canvas = Image.new("RGB", (4 * base.size[0] + 30, base.size[1]), (255, 255, 255))
    for i, p in enumerate(panels):
        canvas.paste(p, (i * (base.size[0] + 10), 0))
    canvas.save(vis / f"{stem}.png")

rows.sort(key=lambda r: r[1])
print(f"\n% das valves alcançadas (a valve inteira marcada), atenção > {a.att_thr} x máximo, {len(rows)} plantas")
print("cada método: % das valves alcançadas | % da planta que ele marca")
NOMES = ("DINO", "atenção", "DINO+atenção", "2 passos")
print(f"{'planta':<28}{'valves':>7}" + "".join(f"{n_:>16}" for n_ in NOMES))
cell = lambda r_, o_: f"{r_:.0f}% | {o_:.1f}%"
for r in rows:
    print(f"{r[0]:<28}{r[1]:>7}" + "".join(f"{cell(r[2 + i], r[6 + i]):>16}" for i in range(4)))
R = np.array([r[1:] for r in rows], dtype=float)
print(f"{'média':<28}{R[:, 0].mean():>7.0f}" + "".join(f"{cell(R[:, 1 + i].mean(), R[:, 5 + i].mean()):>16}"
                                                     for i in range(4)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
for i, nome in enumerate(NOMES):
    ax.plot(R[:, 0], R[:, i + 1], marker="o", linestyle="-", label=nome)
ax.set_xlabel("valves na planta")
ax.set_ylabel("% das valves alcançadas")
ax.set_ylim(0, 105)
ax.legend()
ax.set_title(f"{cls}: {len(rows)} plantas")
fig.tight_layout()
fig.savefig(a.save, dpi=150)
print(f"\ngráfico: {a.save}\nimagens: {vis}/<planta>.png")