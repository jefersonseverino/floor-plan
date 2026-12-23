"""Confere a escolha dos grupos do --bg-score cluster ANTES do pipeline: agrupa os patches pelos embeddings do DINO
(o mesmo k-means do recursive_zoom), mostra ao VLM a mesma folha de exemplos de cada grupo, com a mesma pergunta, e
compara o P(Yes) de cada grupo com a pureza real (o GT só é usado para essa conferência).

Salva, em --out: <planta>_clusters.png (planta pintada por grupo) e <planta>_grupo<k>.png (a folha que o VLM vê).

    CUDA_VISIBLE_DEVICES=1 python dino_clusters.py --n 5
"""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--plans", default="results/t20_bg/cropped", help="pasta com as plantas recortadas")
ap.add_argument("--images", nargs="*", help="imagens específicas (em vez de --plans)")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--k", type=int, default=8, help="número de grupos")
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--max-frac", type=float, default=0.3, help="grupos maiores que isso nunca são aceitos")
ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--rar-tops", default="1,2,3", help="%% de patches mais raros somados aos grupos aceitos ('' desliga)")
ap.add_argument("--rar-k", type=int, default=5, help="vizinhos da raridade (como --bg-k)")
ap.add_argument("--floor", type=float, default=0.15, help="P(Yes) mínimo para entrar pelo ranking")
ap.add_argument("--top", type=int, default=3, help="quantos grupos de maior P(Yes) (acima do piso) entram")
ap.add_argument("--ask", choices=["generic", "classes"], default="generic",
                help="pergunta genérica ('objetos ou símbolos?') ou listando as --classes ('objetos destes tipos?')")
ap.add_argument("--view", choices=["overlay", "sheet", "both"], default="overlay",
                help="o que o VLM vê: a imagem inteira com o grupo em vermelho, ou uma folha de exemplos")
ap.add_argument("--server-url", default="http://localhost:8000", help="vLLM; '' para não perguntar ao VLM")
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json", help="só para conferir")
ap.add_argument("--out", default="results/dino_clusters")
ap.add_argument("--classes", default="valve,instrumentation,general,arrow", help="classes mostradas na tabela")
ap.add_argument("--objects", choices=["pid", "all"], default="pid",
                help="o que conta como objeto na pureza: pid = símbolos de P&ID; all = só as --classes")
a = ap.parse_args()

cfg = SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="cluster", bg_clusters=a.k, bg_cluster_view=a.view, bg_cluster_ask=a.ask, classes=a.classes,
                      backend="llama", server_url=a.server_url, timeout=600, structured="off")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dino = RZ.BackgroundCrops(cfg, 1.0, out)
PAL = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40],
                [128, 0, 0], [170, 255, 195], [128, 128, 0], [0, 0, 128]], np.uint8)
CLS = [c.strip() for c in a.classes.split(",")]
SYMBOLS = set(CLS) | ({"pump", "tank", "inlet/outlet"} if a.objects == "pid" else set())
coco = json.load(open(a.ann)) if a.ann and Path(a.ann).exists() else None
by_key = {}
if coco:
    for im in coco["images"]:
        by_key[E.out_stem(im["file_name"]) + "_w80"] = (im, 0.8)
        p_ = Path(a.ann).parent / im["file_name"]
        if p_.exists():   # imagem original (ex.: DOTA, sem recorte)
            by_key[str(p_.resolve())] = (im, 1.0)

files = [Path(f) for f in a.images] if a.images else sorted(Path(a.plans).glob("*.png"))[:a.n]
hits = 0
from collections import defaultdict
tot = defaultdict(lambda: [0.0, 0])   # (seleção, classe) -> [achados, total] somados em todas as imagens
for f in files:
    img = Image.open(f).convert("RGB")
    W, H = img.size
    F = dino._feats(img)
    gh, gw, D = F.shape
    lab = dino._kmeans(F.reshape(-1, D).to(dino.dev).float(), a.k, seed=0).reshape(gh, gw)
    size = np.bincount(lab.ravel(), minlength=a.k) / lab.size

    pic = Image.fromarray(PAL[lab % len(PAL)]).resize((W, H), Image.NEAREST)
    pic.thumbnail((4000, 4000))
    pic.save(out / f"{f.stem}_clusters.png")

    ps = []
    for j in range(a.k):
        sheet, prompt = dino._cluster_image(img, lab, j, gh, gw)
        ims = (sheet if isinstance(sheet, list) else [sheet]) if sheet is not None else []
        for t, im_ in enumerate(ims):
            im_.save(out / f"{f.stem}_grupo{j}_{a.view}{'_' + str(t + 1) if len(ims) > 1 else ''}.png")
        p = None
        if a.server_url and sheet is not None:
            sheet = ims
            p = RZ.yes_prob(RZ.chat(cfg, ims, prompt, 1, logprobs=True) or {})
        ps.append(p if p is not None else 0.0)
    ok = [j for j in range(a.k) if size[j] <= a.max_frac]
    keep = RZ.select_clusters(ps, size, a.max_frac, a.tau, a.floor, a.top)

    print(f"\n{f.name}: {gh}x{gw} patches")
    pur = None
    key = f.stem if f.stem in by_key else str(f.resolve())
    if key in by_key:
        im, kw = by_key[key]
        cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
        ph, pw = H / gh, W / gw
        sym = np.zeros((gh, gw), bool)
        objs = []
        for x in E.load_coco(coco, im["id"]):
            b, c = x["bbox"], E.norm_label(x["label"])
            if c not in SYMBOLS or (b[0] + b[2]) / 2 > kw * 1000:
                continue
            bb = [b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H]
            ins = ((cy[:, None] >= bb[1] - ph / 2) & (cy[:, None] <= bb[3] + ph / 2) &
                   (cx[None, :] >= bb[0] - pw / 2) & (cx[None, :] <= bb[2] + pw / 2))
            sym |= ins
            objs.append((c, ins))
        pur = [100 * (sym & (lab == j)).sum() / max(1, (lab == j).sum()) for j in range(a.k)]
        frac = 100 * sym.mean()   # % da imagem coberta por objetos: o teto natural da pureza é baixo quando isso é pequeno
        print(f"  objetos ocupam {frac:.2f}% dos patches da imagem; 'x' = pureza / essa fração (1x = igual ao acaso)")
    print(f"  {'grupo':>6}{'tamanho':>9}{'P(Yes)':>8}{'pureza':>8}{'x':>7}" + "".join(f"{c[:12]:>14}" for c in CLS)
          + "  escolhido")
    for j in range(a.k):
        row = f"  {j:>6}{100 * size[j]:>8.1f}%{ps[j]:>8.2f}" + (
            f"{pur[j]:>7.0f}%{(pur[j] / frac if frac > 0 else 0):>6.0f}x" if pur else f"{'-':>8}{'-':>7}")
        if pur:
            m = lab == j
            for c in CLS:
                obs = [ins for cc, ins in objs if cc == c]
                row += f"{(f'{100 * np.mean([(ins & m).any() for ins in obs]):.0f}%' if obs else '-'):>14}"
        print(row + ("  <-" if j in keep else ""))
    if pur:
        best = int(np.argmax(pur))
        hits += best in keep
        print(f"  grupo mais puro: {best} ({pur[best]:.0f}%) -> {'ESCOLHIDO' if best in keep else 'NÃO escolhido'}")
        # o que a raridade (zero-shot, só esta imagem) acrescenta aos grupos aceitos
        tops = [float(t) for t in a.rar_tops.split(",") if t.strip()]
        if tops:
            R = dino._rarity(F, a.rar_k, 2)
            gsel = np.isin(lab, keep)
            sels = [("grupos aceitos", gsel)]
            for q in tops:
                rsel = R >= np.percentile(R, 100 - q)
                sels += [(f"raridade {q:g}%", rsel), (f"grupos + rar. {q:g}%", gsel | rsel)]
            print(f"  {'seleção':<20}{'%patches':>9}{'novos':>7}{'x':>6}" + "".join(f"{c[:12]:>14}" for c in CLS))
            for nome, m in sels:
                novos = 100 * (m & ~gsel).mean()
                xx = (100 * (sym & m).sum() / max(1, m.sum())) / frac if frac > 0 else 0
                row = f"  {nome:<20}{100 * m.mean():>8.1f}%{novos:>6.1f}%{xx:>5.0f}x"
                for c in CLS:
                    obs = [ins for cc, ins in objs if cc == c]
                    row += f"{(f'{100 * np.mean([(ins & m).any() for ins in obs]):.0f}%' if obs else '-'):>14}"
                    if obs:
                        tot[(nome, c)][0] += sum((ins & m).any() for ins in obs)
                        tot[(nome, c)][1] += len(obs)
                tot[(nome, "%")][0] += 100 * m.mean()
                tot[(nome, "%")][1] += 1
                print(row)
if coco:
    print(f"\nO grupo mais puro foi escolhido em {hits} de {len(files)} plantas.")
    names = list(dict.fromkeys(k[0] for k in tot))
    if names:
        print("\nTODAS AS IMAGENS: % dos objetos com algum patch marcado (achados/total) e % médio de patches marcados")
        print(f"  {'seleção':<20}{'%patches':>9}" + "".join(f"{c[:12]:>14}" for c in CLS))
        for nome in names:
            row = f"  {nome:<20}{tot[(nome, '%')][0] / max(1, tot[(nome, '%')][1]):>8.1f}%"
            for c in CLS:
                h_, n_ = tot[(nome, c)]
                row += f"{(f'{100 * h_ / n_:.0f}% ({int(h_)}/{n_})' if n_ else '-'):>14}"
            print(row)