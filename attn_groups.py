"""Escolher o grupo do DINO pela atenção do VLM (sem pergunta, sem imagem pintada). Só leitura do cache, sem VLM.

Para cada (planta, classe) que tem mapa de atenção no cache (os mapas do --gate map, mesma chave do recursive_zoom):
  1. DINO + k-means separam a planta em --k grupos (como no --bg-score cluster);
  2. o mapa de atenção da classe é levado para a grade do DINO;
  3. nota de cada grupo = atenção MÉDIA por patch do grupo (média, para grupos grandes não ganharem só pelo tamanho);
  4. o grupo de maior nota é o escolhido.
O GT só confere: recall da classe no(s) grupo(s) escolhido(s), enriquecimento (x) e se o escolhido é o grupo mais
puro daquela classe.

    CUDA_VISIBLE_DEVICES=1 python attn_groups.py --k 8
"""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import eval_fewshot_pid as E
import recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ann", default="PID2Graph/Complete/split_test_coco.json")
ap.add_argument("--out", default="results/q38g", help="pasta com cache/ (mapas) e cropped/ (plantas)")
ap.add_argument("--desc", default="learned_grounded_split/descriptions.json")
ap.add_argument("--heads", default="results/heads_q38/top_heads.json")
ap.add_argument("--n-heads", type=int, default=3)
ap.add_argument("--map-model", default="Qwen/Qwen3.8-27B-FP8")
ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
ap.add_argument("--scale", type=float, default=0.5)
ap.add_argument("--kw", type=float, default=0.8)
ap.add_argument("--max-plants", type=int, default=0, help="0 = todas as plantas com mapa")
a = ap.parse_args()
OUT, kw = Path(a.out), a.kw
heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()} if Path(a.desc).exists() else {}
classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
NEU = ("There are several symbols of different kinds in this drawing, such as shapes "
       "connected to lines.")
SYMBOLS = {"valve", "instrumentation", "general", "arrow", "pump", "tank", "inlet/outlet"}


def grid(c, d, stem):
    key = ["mapgrid", a.map_model, heads, 0, d, c, stem, kw]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = OUT / "cache" / h[:2] / f"{h}.json"
    return np.array(json.load(open(p)), dtype=np.float32) if p.exists() else None


def to_grid(m, gh, gw):
    """Leva o mapa de atenção para a grade do DINO (interpolação bilinear)."""
    return np.asarray(Image.fromarray(m.astype(np.float32), mode="F").resize((gw, gh), Image.BILINEAR))


cfg = SimpleNamespace(bg_model=a.model, bg_scale=a.scale, bg_score="cluster")
dino = RZ.BackgroundCrops(cfg, kw, OUT)
coco = json.load(open(a.ann))
cat_of = defaultdict(set)
cats = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
for x in coco["annotations"]:
    cat_of[x["image_id"]].add(cats[x["category_id"]])

VARS = ["plain", "contrast", "neutral"]
res = defaultdict(list)   # variante -> [(classe, recall top1, recall top2, x top1, top1 é o mais puro?)]
n_pl = 0
for im in coco["images"]:
    stem = E.out_stem(im["file_name"])
    plan_p = OUT / "cropped" / f"{stem}_w{int(round(kw * 100))}.png"
    have = [c for c in classes if c in cat_of[im["id"]] and grid(c, descs.get(c, ""), stem) is not None]
    if not have or not plan_p.exists():
        continue
    if a.max_plants and n_pl >= a.max_plants:
        break
    n_pl += 1
    plan = Image.open(plan_p).convert("RGB")
    W, H = plan.size
    F = dino._feats(plan)
    gh, gw, D = F.shape
    lab = dino._kmeans(F.reshape(-1, D).to(dino.dev).float(), a.k, seed=0).reshape(gh, gw)
    cy, cx = (np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw
    ph, pw = H / gh, W / gw
    objs = []
    sym = np.zeros((gh, gw), bool)
    for x in E.load_coco(coco, im["id"]):
        b, c = x["bbox"], E.norm_label(x["label"])
        if (b[0] + b[2]) / 2 > kw * 1000:
            continue
        bb = [b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H]
        ins = ((cy[:, None] >= bb[1] - ph / 2) & (cy[:, None] <= bb[3] + ph / 2) &
               (cx[None, :] >= bb[0] - pw / 2) & (cx[None, :] <= bb[2] + pw / 2))
        objs.append((c, ins))
        if c in SYMBOLS:
            sym |= ins
    allm = {k: grid(k, descs.get(k, ""), stem) for k in classes}
    neu = grid("symbol", NEU, stem)
    print(f"\n{stem}: {gh}x{gw} patches, {a.k} grupos")
    for c in have:
        m = allm[c]
        maps = {"plain": m}
        if all(v is not None for v in allm.values()):
            maps["contrast"] = np.maximum(m - np.mean(list(allm.values()), 0), 0)
        if neu is not None:
            maps["neutral"] = np.maximum(m - neu, 0)
        cls_mask = np.zeros((gh, gw), bool)
        obs = [ins for cc, ins in objs if cc == c]
        for ins in obs:
            cls_mask |= ins
        frac = cls_mask.mean()
        pur = [(cls_mask & (lab == j)).sum() / max(1, (lab == j).sum()) for j in range(a.k)]
        purest = int(np.argmax(pur))
        line = f"  {c:<16} {len(obs):>3} obj | grupo mais puro: {purest} ({100 * pur[purest]:.0f}%, " \
               f"{pur[purest] / frac if frac else 0:.0f}x)"
        for v, mv in maps.items():
            g = to_grid(mv, gh, gw)
            score = [float(g[lab == j].mean()) if (lab == j).any() else -1 for j in range(a.k)]
            order = list(np.argsort(score)[::-1])
            r1 = np.mean([(ins & (lab == order[0])).any() for ins in obs])
            r2 = np.mean([(ins & np.isin(lab, order[:2])).any() for ins in obs])
            x1 = pur[order[0]] / frac if frac else 0
            res[v].append((c, r1, r2, x1, order[0] == purest))
            line += f" | {v}: grupo {order[0]} (recall {100 * r1:.0f}%, {x1:.0f}x{', o mais puro' if order[0] == purest else ''})"
        print(line)

print(f"\n{n_pl} plantas. Por variante do mapa: recall médio da classe no grupo de maior atenção (top-1) e nos 2 de maior"
      " atenção (top-2), enriquecimento médio do top-1 e % em que o top-1 é o grupo mais puro da classe")
print(f"{'mapa':<10}{'classe':<16}{'n':>4}{'recall top1':>13}{'recall top2':>13}{'x top1':>8}{'top1=mais puro':>16}")
for v in VARS:
    for c in classes + ["todas"]:
        R = [r for r in res[v] if c == "todas" or r[0] == c]
        if R:
            print(f"{v:<10}{c:<16}{len(R):>4}{100 * np.mean([r[1] for r in R]):>12.0f}%"
                  f"{100 * np.mean([r[2] for r in R]):>12.0f}%{np.mean([r[3] for r in R]):>7.1f}x"
                  f"{100 * np.mean([r[4] for r in R]):>15.0f}%")