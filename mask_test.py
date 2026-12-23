"""Experimento controlado: só valve, variando quantas valves aparecem na MESMA planta.

Para cada planta (as --n-plants com mais valves): as valves são embaralhadas (semente fixa) e, para cada N em --counts,
as N primeiras ficam visíveis e as outras são apagadas (caixa pintada de branco, a cor do fundo). Os N crescem
progressivamente: as visíveis de um N continuam visíveis no N seguinte. Para cada imagem mascarada:
  - o mapa de atenção de valve é gerado de novo (mesma pergunta, descrição e cabeças do --bg-score attn);
  - o DINO + k-means é refeito;
  - só DINO (ideal)  : o grupo do k-means que MAIS cobre as valves, escolhido pelo GT (o melhor que o DINO consegue)
  - só atenção       : os patches de maior atenção, com a MESMA área desse grupo ideal
  - DINO + atenção   : os --top grupos de maior atenção média (o pipeline)
  - recall dos objetos VISÍVEIS, para cada limiar de --covers: um objeto conta se >= essa fração dele está marcada
Saída: tabela por N, gráfico (--save) e imagens em --vis (grupo ideal do DINO em vermelho, atenção sozinha em azul,
valves visíveis em verde). Os mapas ficam em cache em --vis/cache.

Precisa do Qwen do Hugging Face na GPU (como o --bg-score attn):
    CUDA_VISIBLE_DEVICES=0,1 HA_GPU_GIB=18 python mask_test.py
"""
import argparse, json, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--plans", default="results/pid_attn_s2048/cropped", help="plantas recortadas (_w80.png)")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--cls", default="valve", help="uma classe ou várias separadas por vírgula ('all' = todas do --ann); "
                "com várias, a tabela e o gráfico são a média das classes")
ap.add_argument("--n-plants", type=int, default=5)
ap.add_argument("--counts", default="1,2,5,10,20,40,80", help="quantos objetos visíveis; imagens com menos objetos que N ficam fora desse N")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--domain", choices=["pid", "aerial"], default="pid",
                help="aerial: pergunta com 'object' em vez de 'symbol' e imagem original (sem recorte)")
ap.add_argument("--fill", choices=["white", "local"], default=None,
                help="como apagar: white (P&ID) ou local = cor mediana em volta da caixa (aérea); padrão pelo --domain")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--map-layers", default=None,
                help="sem escolher cabeças: média de TODAS as cabeças destas camadas ('all' = todas, 'mid' = o terço do meio); "
                     "substitui --heads")
ap.add_argument("--map-side", type=int, default=2048)
ap.add_argument("--tad", action="store_true",
                help="mapa como no TAD do HiDe: um mapa por palavra da descrição, suavizado (gaussiana), normalizado "
                     "(min-max) e menos o 'fundo' (média dos mapas das palavras de um prompt genérico de busca); "
                     "salva também as regiões do HiDe (N(mapa) > --tad-alpha, componentes conexos -> caixas)")
ap.add_argument("--tad-sigma", type=float, default=3.0, help="sigma da gaussiana, em tokens do mapa (HiDe: 3)")
ap.add_argument("--tad-alpha", type=float, default=0.7, help="limiar das regiões do HiDe (HiDe: 0.7)")
ap.add_argument("--search-prompt", default="Write a general description of the image.",
                help="prompt genérico cujas palavras dão o 'fundo' (sink) a subtrair")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--cluster-max", type=float, default=0.3)
ap.add_argument("--top", type=int, default=1, help="grupos do DINO escolhidos (1 deixa a área pequena e o teste discrimina)")
ap.add_argument("--covers", default="0.1,0.3,0.5,0.7,1.0",
                help="limiares: fração do objeto que precisa estar marcada para contar como alcançado (1.0 = inteiro)")
ap.add_argument("--vis", default="results/mask_test")
ap.add_argument("--save", default="results/mask_test.png")
a = ap.parse_args()

kw = a.kw
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]] if not a.map_layers else []
DESCS = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()}
counts = [int(c) for c in a.counts.split(",")]
covers = [float(c) for c in a.covers.split(",")]
cv_img = 0.5 if 0.5 in covers else covers[0]   # limiar usado nas imagens e no print por imagem
TAG = f"_L{a.map_layers.replace(',', '_')}" if a.map_layers else ""   # mapas por camadas ficam em arquivos separados
if a.tad:
    TAG += f"_tad{a.tad_sigma:g}"
vis = Path(a.vis)
(vis / "cache").mkdir(parents=True, exist_ok=True)
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k),
                          kw, vis)
coco = json.load(open(a.ann))
CLASSES = sorted({E.norm_label(c["name"]) for c in coco["categories"]}) if a.cls == "all" else \
    [E.norm_label(c) for c in a.cls.split(",")]
ANNS = {im["id"]: E.load_coco(coco, im["id"]) for im in coco["images"]}   # uma vez, para todas as classes
reader = None
FILL = a.fill or ("local" if a.domain == "aerial" else "white")


def erase(base, boxes, idx_keep, fill):
    """Apaga as caixas fora de idx_keep. white: pinta de branco (fundo do P&ID). local: pinta com a cor mediana de um
    anel em volta da caixa, tirada da imagem original (fundo de imagem aérea: asfalto, grama, água)."""
    img = base.copy()
    d = ImageDraw.Draw(img)
    arr = np.asarray(base) if fill == "local" else None
    for i, b in enumerate(boxes):
        if i in idx_keep:
            continue
        x0, y0, x1, y1 = b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2
        col = (255, 255, 255)
        if fill == "local":
            r = max(4, int(0.25 * max(x1 - x0, y1 - y0)))
            X0, Y0 = max(0, int(x0 - r)), max(0, int(y0 - r))
            X1, Y1 = min(arr.shape[1], int(x1 + r)), min(arr.shape[0], int(y1 + r))
            win = arr[Y0:Y1, X0:X1].reshape(-1, 3)
            yy, xx = np.mgrid[Y0:Y1, X0:X1]
            ring = ~((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)).ravel()
            if ring.any():
                col = tuple(int(v) for v in np.median(win[ring], axis=0))
        d.rectangle([x0, y0, x1, y1], fill=col)
    return img


def attn_map(img, key):
    """Mesmo mapa do --bg-score attn (pergunta, descrição, cabeças, normalização), com cache em disco."""
    global reader
    p = vis / "cache" / f"{key}{TAG}.npy"
    if p.exists():
        return np.load(p)
    if reader is None:
        import head_analysis as HA
        reader = HA.HeadReader(a.map_model)
    im = img.copy()
    if a.map_side > 0:
        im.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
    w_ = "object" if a.domain == "aerial" else "symbol"
    q = f'Is there at least one "{cls}" {w_} in this image? Answer Yes or No.'
    if a.tad:
        return tad_map(im, q, f'\nWhat a "{cls}" {w_} looks like: {desc}\n', p)
    att = reader(im, q, cross=f'\nWhat a "{cls}" {w_} looks like: {desc}\n')
    if a.map_layers:
        n = att.shape[0]
        Ls = list(range(n)) if a.map_layers == "all" else list(range(n // 3, (2 * n) // 3)) \
            if a.map_layers == "mid" else sorted(
            i for part in a.map_layers.split(",")
            for i in range(int(part.partition("-")[0]), int(part.partition("-")[2] or part.partition("-")[0]) + 1) if i < n)
        if not getattr(attn_map, "shown", False):
            print(f"--map-layers {a.map_layers}: camadas de atenção {Ls[0]}-{Ls[-1]} de {n}", flush=True)
            attn_map.shown = True
        sel = att[Ls].reshape(-1, att.shape[2], att.shape[3])
    else:
        sel = np.stack([att[l, h] for l, h in heads])
    ok = np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)   # cabeças com NaN/inf ou vazias ficam de fora
    if not getattr(attn_map, "warned", False) and (~ok).any():
        print(f"aviso: {(~ok).sum()} de {len(ok)} mapas de cabeça com NaN/inf ou vazios, ignorados na média", flush=True)
        attn_map.warned = True
    if not ok.any():
        raise SystemExit("todas as cabeças vieram com NaN/inf: mapa inválido")
    sel = sel[ok]
    m = (sel / sel.sum((1, 2), keepdims=True)).mean(0).astype(np.float32)
    np.save(p, m)
    return m


def layer_idx(n):
    spec = a.map_layers or "mid"
    if spec == "all":
        return list(range(n))
    if spec == "mid":
        return list(range(n // 3, (2 * n) // 3))
    return sorted(i for part in spec.split(",")
                  for i in range(int(part.partition("-")[0]), int(part.partition("-")[2] or part.partition("-")[0]) + 1)
                  if i < n)


def tad_map(im, q, cross, p):
    """TAD do HiDe: um mapa por palavra (média das cabeças e das camadas --map-layers, 'mid' se não der), suavizado,
    min-max, menos a média dos mapas das palavras do --search-prompt. Salva em <p>.npz: tok (um mapa purificado por
    palavra), words, hide (regiões do HiDe: caixas dos componentes de N(tok) > alpha, unidas). Devolve o mapa da
    classe = média das palavras (só a parte positiva), somando 1."""
    from scipy import ndimage
    attc, words = reader(im, q, cross=cross, per_token=True)
    atts, _ = reader(im, "Describe the image.", cross="\n" + a.search_prompt + "\n", per_token=True)
    nrm = lambda x: (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
    sm = lambda A: np.stack([nrm(ndimage.gaussian_filter(np.nan_to_num(x), a.tad_sigma)) for x in A])
    A = sm(attc[layer_idx(attc.shape[0])].mean(0))
    Sb = sm(atts[layer_idx(atts.shape[0])].mean(0)).mean(0)
    P = A - Sb[None]                                    # mapa purificado de cada palavra
    hide = np.zeros(P.shape[1:], bool)
    for x in P:                                         # regiões do HiDe: N(P) > alpha -> componentes -> caixas
        lab, n = ndimage.label(nrm(x) > a.tad_alpha)
        for sl in ndimage.find_objects(lab):
            if sl is not None:
                hide[sl] = True
    m = np.clip(P, 0, None).mean(0)
    m = (m / max(float(m.sum()), 1e-30)).astype(np.float32)
    np.savez_compressed(str(p)[:-4] + ".npz", tok=P.astype(np.float16), words=np.array(words), hide=hide, cls=m)
    np.save(p, m)
    if not getattr(tad_map, "shown", False):
        print(f"TAD: {len(words)} palavras da descrição ({', '.join(words[:8])}...), camadas {layer_idx(attc.shape[0])[0]}-"
              f"{layer_idx(attc.shape[0])[-1]} de {attc.shape[0]}, sigma {a.tad_sigma}, alpha {a.tad_alpha}", flush=True)
        tad_map.shown = True
    return m


res = {}   # (classe, limiar, N) -> lista de (recall DINO ideal, recall atenção, recall DINO+at, área ideal %, área DINO+at %, escolheu o ideal)
n_imgs = {}
for cls in CLASSES:
    desc = DESCS[cls]
    # plantas com mais valves (dentro dos 80% da largura)
    cands = []
    for im in coco["images"]:
        stem = E.out_stem(im["file_name"])
        pp = Path(a.plans) / f"{stem}_w{int(round(kw * 100))}.png"
        if not pp.exists() and kw >= 1.0:   # sem recorte (DOTA): a imagem original
            pp = Path(a.ann).parent / im["file_name"]
        if not pp.exists():
            continue
        vs = [x["bbox"] for x in ANNS[im["id"]]
              if E.norm_label(x["label"]) == cls and (x["bbox"][0] + x["bbox"][2]) / 2 <= kw * 1000]
        if vs:
            cands.append((len(vs), stem, pp, vs))
    cands.sort(key=lambda t: -t[0])
    plants = cands[:a.n_plants]
    print("imagens:", ", ".join(f"{s} ({n} {cls})" for n, s, _, _ in plants), flush=True)

    for n_tot, stem, pp, vs in plants:
        base = Image.open(pp).convert("RGB")
        W, H = base.size
        boxes = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H] for b in vs]
        order = list(range(len(boxes)))
        random.Random(a.seed).shuffle(order)
        for N in [c for c in counts if c <= len(boxes)]:   # só os N da lista (sem o "todas" de cada imagem)
            vis_idx = set(order[:N])
            img = erase(base, boxes, vis_idx, FILL)
            m = attn_map(img, f"{stem}_{cls}_{N}_s{a.seed}")
            lab = dino.labels(img)
            gh, gw = lab.shape
            size = np.bincount(lab.ravel(), minlength=a.k) / lab.size
            g = np.asarray(Image.fromarray(m, mode="F").resize((gw, gh), Image.BILINEAR))
            score = [float(g[lab == j].mean()) if (lab == j).any() and size[j] <= a.cluster_max else -1.0
                     for j in range(a.k)]
            cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
            obs = []
            for i in vis_idx:
                b = boxes[i]
                ins = (cy[:, None] >= b[1]) & (cy[:, None] <= b[3]) & (cx[None, :] >= b[0]) & (cx[None, :] <= b[2])
                if not ins.any():
                    ins = np.zeros((gh, gw), bool)
                    ins[min(gh - 1, int((b[1] + b[3]) / 2 / H * gh)), min(gw - 1, int((b[0] + b[2]) / 2 / W * gw))] = True
                obs.append(ins)
            ok = [j for j in range(a.k) if size[j] <= a.cluster_max]
            chosen = [int(j) for j in np.argsort(score)[::-1][:a.top] if score[j] >= 0]
            D = np.isin(lab, chosen)   # 3) DINO + atenção: o grupo de maior atenção média (como no pipeline)
            key_n = N
            for cv in covers:
                rec = lambda M: float(np.mean([(M & o).sum() / o.sum() >= cv - 1e-9 for o in obs]))
                # 1) só o DINO, no ideal: o grupo que mais cobre os objetos pelo GT (empate: o menor)
                best = max(ok, key=lambda j: (rec(lab == j), -size[j]))
                O_ = lab == best
                # 2) só a atenção: os patches de maior atenção, com a MESMA área do grupo ideal do DINO
                A_ = g >= np.sort(g.ravel())[::-1][max(1, int(O_.sum())) - 1]
                res.setdefault((cls, cv, key_n), []).append((rec(O_), rec(A_), rec(D), 100 * O_.mean(), 100 * D.mean(),
                                                        best in chosen))
                if cv == cv_img:
                    O, A, r = O_, A_, res[(cls, cv, key_n)][-1]
            print(f"[{cls}] {stem} N={N:>3} (>= {100 * cv_img:.0f}% marcado): DINO ideal {100 * r[0]:.0f}% (área {r[3]:.1f}%) | "
                  f"atenção {100 * r[1]:.0f}% | DINO+at {100 * r[2]:.0f}% (área {r[4]:.1f}%) | atenção escolheu o grupo "
                  f"ideal: {'sim' if r[5] else 'não'}", flush=True)
            # imagem: DINO + atenção (vermelho), atenção sozinha (azul), valves visíveis (verde)
            t = img.copy()
            t.thumbnail((1600, 1600))
            sx, sy = t.size[0] / W, t.size[1] / H
            for M, col in ((O, (255, 0, 0)), (A, (0, 90, 255))):
                mk = Image.fromarray(np.uint8(255 * 0.4 * M)).resize(t.size, Image.NEAREST)
                t = Image.composite(Image.new("RGB", t.size, col), t, mk)
            dt = ImageDraw.Draw(t)
            for i in vis_idx:
                b = boxes[i]
                dt.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(0, 200, 0), width=2)
            dt.rectangle([0, 0, t.size[0], 20], fill=(255, 255, 255))
            dt.text((5, 4), f"{stem} | {N} {cls} visíveis | vermelho = DINO ideal ({100 * r[0]:.0f}%), "
                            f"azul = atenção sozinha ({100 * r[1]:.0f}%), roxo = os dois | DINO+atenção {100 * r[2]:.0f}%",
                    fill=(0, 0, 0))
            t.save(vis / f"{E.slug(cls)}_{stem}_N{N:03d}.png")
    n_imgs[cls] = len(plants)

Ns = sorted({k for (_, _, k) in res})
print("\nDINO ideal = o grupo que mais cobre os objetos (pelo GT); atenção = mesma área do DINO ideal; "
      "DINO+at = o grupo de maior atenção")
if len(CLASSES) > 1:
    print(f"média das classes ({len(CLASSES)}): primeiro a média das imagens de cada classe, depois a média entre as "
          f"classes que têm imagens com N objetos visíveis")
curves = {}
for cv in covers:
    print(f"\nrecall dos objetos visíveis: conta se >= {100 * cv:.0f}% dele está marcado")
    print(f"{'visíveis':>10}{'classes':>9}{'imagens':>9}{'DINO ideal':>12}{'área':>7}{'atenção':>9}{'DINO+at':>9}{'área':>7}"
          f"{'escolheu o ideal':>18}")
    for k in Ns:
        per = [np.array(res[(c, cv, k)], dtype=float) for c in CLASSES if (c, cv, k) in res]
        M = np.array([R.mean(0) for R in per])   # uma linha por classe
        mu = M.mean(0)
        print(f"{str(k):>10}{len(per):>9}{sum(len(R) for R in per):>9}{100 * mu[0]:>11.0f}%{mu[3]:>6.1f}%"
              f"{100 * mu[1]:>8.0f}%{100 * mu[2]:>8.0f}%{mu[4]:>6.1f}%{100 * mu[5]:>17.0f}%")
        curves.setdefault(cv, []).append(100 * mu[:3])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
xs = [str(k) for k in Ns]
fig, axs = plt.subplots(1, len(covers), figsize=(4.2 * len(covers), 4), squeeze=False)
for ax, cv in zip(axs[0], covers):
    Y = np.array(curves[cv])
    ax.plot(xs, Y[:, 0], marker="o", label="DINO only (ideal group, from GT)")
    ax.plot(xs, Y[:, 1], marker="o", label="attention only (same area)")
    ax.plot(xs, Y[:, 2], marker="o", label="DINO + attention")
    ax.set_ylim(0, 100)
    ax.set_xlabel("visible objects of the class (others erased)")
    ax.set_title(f">= {100 * cv:.0f}% of the object marked")
axs[0][0].set_ylabel("recall (%)")
axs[0][-1].legend(fontsize=7)
fig.suptitle(f"{CLASSES[0]}: {n_imgs[CLASSES[0]]} images" if len(CLASSES) == 1 else
             f"mean of {len(CLASSES)} classes ({', '.join(CLASSES)})", fontsize=9)
fig.tight_layout()
fig.savefig(a.save, dpi=150)
print(f"\ngráfico: {a.save}\nimagens: {vis}/")