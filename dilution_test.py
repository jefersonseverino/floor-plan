"""A atenção se dilui entre os objetos? Mesmo cenário do mask_test.py (mesma planta, N valves visíveis, as outras
apagadas), com os mapas que ele salvou em --mask-cache (não chama o VLM).

Para cada planta e N:
  atenção nas valves  = % da atenção total (mapa somando 1) que cai dentro das caixas das valves visíveis
  atenção por valve   = a anterior / N
  concentração        = (% da atenção nas valves) / (% da área da planta ocupada por elas): quantas vezes a atenção
                        prefere uma valve a um pedaço qualquer da planta (1 = nenhuma preferência)
  recall, para cada --covers c: % das valves visíveis com pelo menos c dela marcada (1.0 = inteira), por método:
    atenção > --att-thr·máx : a atenção sozinha, por limiar
    HiDe (com --tad)        : as regiões do HiDe (caixas dos componentes de N(mapa purificado da palavra) > alpha)
    DINO+at topK            : os K grupos do DINO de maior atenção média (--tops)
    DINO ideal top2         : os 2 grupos que mais cobrem as valves, escolhidos pelo GT (o teto do DINO)
Saída: tabelas por N e gráfico (--save): atenção por valve e um painel de recall por cobertura.

    CUDA_VISIBLE_DEVICES=1 python dilution_test.py
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--plans", default="results/pid_attn_s2048/cropped")
ap.add_argument("--mask-cache", default="results/mask_test/cache")
ap.add_argument("--cls", default="valve")
ap.add_argument("--n-plants", type=int, default=15, help="as mesmas do mask_test.py")
ap.add_argument("--counts", default="1,2,5,10,20,40,80", help="os mesmos do mask_test.py")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--domain", choices=["pid", "aerial"], default="pid",
                help="aerial: pergunta com 'object' em vez de 'symbol' e imagem original (sem recorte)")
ap.add_argument("--fill", choices=["white", "local"], default=None,
                help="como apagar: white (P&ID) ou local = cor mediana em volta da caixa (aérea); padrão pelo --domain")
ap.add_argument("--map-layers", default=None, help="o mesmo --map-layers do mask_test.py (mapas por média de camadas)")
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--cluster-max", type=float, default=0.3)
ap.add_argument("--top", type=int, default=2)
ap.add_argument("--att-thr", type=float, default=0.1, help="atenção sozinha: patches > isto x o máximo")
ap.add_argument("--tad", action="store_true", help="mapas do mask_test.py --tad (HiDe); acrescenta as regiões do HiDe")
ap.add_argument("--tad-sigma", type=float, default=3.0, help="o mesmo --tad-sigma do mask_test.py")
ap.add_argument("--covers", default="0.1,0.3,0.5,0.7,1.0",
                help="fração da valve que precisa estar marcada para contar como alcançada (1.0 = inteira)")
ap.add_argument("--tops", default="1,2,3", help="quantos grupos do DINO a atenção escolhe (top-k)")
ap.add_argument("--save", default="results/dilution_test.png")
a = ap.parse_args()

kw, cls = a.kw, E.norm_label(a.cls)
counts = [int(c) for c in a.counts.split(",")]
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="attn", bg_clusters=a.k),
                          kw, Path(a.mask_cache))
coco = json.load(open(a.ann))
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

# as mesmas plantas e a mesma ordem de valves do mask_test.py
cands = []
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    pp = Path(a.plans) / f"{stem}_w{int(round(kw * 100))}.png"
    if not pp.exists() and kw >= 1.0:   # sem recorte (DOTA): a imagem original
        pp = Path(a.ann).parent / im["file_name"]
    if not pp.exists():
        continue
    vs = [x["bbox"] for x in E.load_coco(coco, im["id"])
          if E.norm_label(x["label"]) == cls and (x["bbox"][0] + x["bbox"][2]) / 2 <= kw * 1000]
    if vs:
        cands.append((len(vs), stem, pp, vs))
cands.sort(key=lambda t: -t[0])

res = defaultdict(list)   # N -> [(massa %, massa por valve %, concentração)]
rec_ = defaultdict(list)  # (N, método, cobertura) -> [recall % por planta]
area_rec = defaultdict(list)  # (N, método) -> [% da planta marcada]
covers = [float(c) for c in a.covers.split(",")]
tops = [int(t) for t in a.tops.split(",")]
F_ = 8                    # subdivisão de cada célula do mapa para somar a atenção dentro das caixas
for n_tot, stem, pp, vs in cands[:a.n_plants]:
    base = Image.open(pp).convert("RGB")
    W, H = base.size
    boxes = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H] for b in vs]
    order = list(range(len(boxes)))
    random.Random(a.seed).shuffle(order)
    for N in [c for c in counts if c <= len(boxes)]:   # só os N da lista (sem o "todas" de cada imagem)
        tag = (f"_L{a.map_layers.replace(',', '_')}" if a.map_layers else "") + (f"_tad{a.tad_sigma:g}" if a.tad else "")
        f = Path(a.mask_cache) / f"{stem}_{cls}_{N}_s{a.seed}{tag}.npy"
        if not f.exists():
            print(f"falta {f.name}: rode o mask_test.py com as mesmas opções")
            continue
        m = np.clip(np.load(f).astype(np.float64), 0, None)
        m /= max(m.sum(), 1e-30)
        vis_idx = [order[i] for i in range(N)]
        # massa dentro das caixas: o mapa subdividido (massa de cada célula repartida igualmente)
        fine = np.kron(m, np.ones((F_, F_))) / F_ ** 2
        fh, fw = fine.shape
        inside = np.zeros((fh, fw), bool)
        for i in vis_idx:
            b = boxes[i]
            inside[int(b[1] / H * fh):int(np.ceil(b[3] / H * fh)), int(b[0] / W * fw):int(np.ceil(b[2] / W * fw))] = True
        mass = 100 * fine[inside].sum()
        conc = (mass / 100) / max(inside.mean(), 1e-12)
        # recalls (valve inteira marcada), na imagem com as outras valves apagadas, como no mask_test.py
        img = erase(base, boxes, set(vis_idx), FILL)
        lab = dino.labels(img)
        gh, gw = lab.shape
        size = np.bincount(lab.ravel(), minlength=a.k) / lab.size
        g = np.asarray(Image.fromarray(m.astype(np.float32), mode="F").resize((gw, gh), Image.BILINEAR))
        cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
        obs = []
        for i in vis_idx:
            b = boxes[i]
            ins = (cy[:, None] >= b[1]) & (cy[:, None] <= b[3]) & (cx[None, :] >= b[0]) & (cx[None, :] <= b[2])
            if not ins.any():
                ins = np.zeros((gh, gw), bool)
                ins[min(gh - 1, int((b[1] + b[3]) / 2 / H * gh)), min(gw - 1, int((b[0] + b[2]) / 2 / W * gw))] = True
            obs.append(ins)
        area_ = {}
        def frac(M, name=None):   # fração de cada valve marcada (e guarda a % da planta marcada pelo método)
            if name:
                area_[name] = 100 * float(M.mean())
            return np.array([(M & o).sum() / o.sum() for o in obs])
        At = g > a.att_thr * g.max()
        score = [float(g[lab == j].mean()) if (lab == j).any() and size[j] <= a.cluster_max else -1.0 for j in range(a.k)]
        order_g = [int(j) for j in np.argsort(score)[::-1] if score[j] >= 0]
        methods = {f"atenção > {a.att_thr:g}·máx": frac(At, f"atenção > {a.att_thr:g}·máx")}
        if a.tad:   # regiões do HiDe (caixas dos componentes de N(mapa da palavra) > alpha), levadas à grade do DINO
            hide = np.load(str(f)[:-4] + ".npz")["hide"]
            Hm = np.asarray(Image.fromarray(np.uint8(255 * hide)).resize((gw, gh), Image.NEAREST)) > 0
            methods["HiDe"] = frac(Hm, "HiDe")
        for t in tops:
            methods[f"DINO+at top{t}"] = frac(np.isin(lab, order_g[:t]), f"DINO+at top{t}")
        ok = [j for j in range(a.k) if size[j] <= a.cluster_max]   # DINO ideal: os 2 grupos com mais valve marcada
        best = sorted(ok, key=lambda j: -frac(lab == j).sum())[:2]
        methods["DINO ideal top2"] = frac(np.isin(lab, best), "DINO ideal top2")
        for name, v in area_.items():
            area_rec[(key_n_ := (N if N in counts else "todas"), name)].append(v)
        key_n = N if N in counts else "todas"
        for name, fr in methods.items():
            for c in covers:
                rec_[(key_n, name, c)].append(100 * float(np.mean(fr >= c - 1e-9)))
        res[key_n].append((mass, mass / N, conc))
        print(f"{stem} N={N:>3}: atenção nas valves {mass:.2f}% ({mass / N:.3f}% por valve, concentração {conc:.1f}x) | "
              + " | ".join(f"{k} {100 * np.mean(v >= 0.999):.0f}%" for k, v in methods.items()) + " (inteira)", flush=True)

if not res:
    raise SystemExit("nenhum mapa encontrado em --mask-cache: rode antes o mask_test.py com as mesmas opções")
keys = sorted(k for k in res if k != "todas") + (["todas"] if "todas" in res else [])
print("\nmédia por N: quanto da atenção cai nas valves")
print(f"{'valves':>8}{'plantas':>9}{'atenção nas valves':>20}{'por valve':>11}{'concentração':>14}")
X, Y = [], []
for k in keys:
    mu = np.array(res[k]).mean(0)
    print(f"{str(k):>8}{len(res[k]):>9}{mu[0]:>19.2f}%{mu[1]:>10.3f}%{mu[2]:>13.1f}x")
    X.append(str(k)); Y.append(mu)
names = list(dict.fromkeys(m for (_, m, _) in rec_))
print("\n% da planta marcada por cada método")
print(f"{'valves':>8}" + "".join(f"{n_:>18}" for n_ in names))
for k in keys:
    print(f"{str(k):>8}" + "".join(f"{np.mean(area_rec[(k, n_)]):>17.1f}%" for n_ in names))
for c in covers:
    print(f"\nrecall: valve conta como alcançada se >= {100 * c:.0f}% dela está marcada")
    print(f"{'valves':>8}" + "".join(f"{n_:>18}" for n_ in names))
    for k in keys:
        print(f"{str(k):>8}" + "".join(f"{np.mean(rec_[(k, n_, c)]):>17.0f}%" for n_ in names))
print("('todas' = cada planta com todas as suas valves; o número varia de planta para planta)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
Y = np.array(Y)
fig, axs = plt.subplots(1, 1 + len(covers), figsize=(4 * (1 + len(covers)), 4))
axs[0].plot(X, Y[:, 1], marker="o", color="tab:purple")
axs[0].set_yscale("log")
axs[0].set_xlabel("objetos visíveis")
axs[0].set_ylabel("% da atenção por objeto (log)")
axs[0].set_title("atenção que cada objeto recebe")
for ax, c in zip(axs[1:], covers):
    for n_ in names:
        ax.plot(X, [np.mean(rec_[(k, n_, c)]) for k in keys], marker="o", label=n_)
    ax.set_ylim(0, 105)
    ax.set_xlabel("objetos visíveis")
    ax.set_title(f"recall (>= {100 * c:.0f}% do objeto marcado)")
axs[1].set_ylabel("% dos objetos alcançados")
axs[-1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(a.save, dpi=150)
print(f"\ngráfico: {a.save}")