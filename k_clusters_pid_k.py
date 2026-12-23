"""P&ID: aumentar k (grupos do DINO) ajuda? Para cada planta/classe e k: melhor grupo pelo GT (cobertura, área,
precisão), grupo escolhido pela atenção TAD (cobertura, posição do melhor grupo no ranking da atenção), e se classes
diferentes escolhem grupos diferentes. Mapas TAD lidos do cache de results/pid_areas/areas_top2 (sem VLM)."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import eval_fewshot_pid as E, recursive_zoom as RZ
Image.MAX_IMAGE_PIXELS = None
ANN, KW, KS = "PID2Graph/Complete/split_test_coco.json", 0.8, [8, 16, 32, 64]
CLASSES = ["valve", "instrumentation", "general", "arrow"]
RUN = Path("results/pid_areas/areas_top2")
descs = {E.norm_label(k): v for k, v in json.load(open("learned_grounded_split/descriptions.json")).items()}
coco = json.load(open(ANN)); imgs = {E.out_stem(i["file_name"]): i for i in coco["images"]}
a = SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=0.5, bg_score="attn", bg_clusters=8)
bgc = RZ.BackgroundCrops(a, KW, Path("/tmp/claude-8651/s/568478372195/scratchpad"))
res = []
for stem in ["Dataset_PID_154", "Dataset_PID_221"]:
    plan = Image.open(RUN / "cropped" / f"{stem}_w80.png").convert("RGB"); W, H = plan.size
    labs = {}
    for k in KS:
        a.bg_clusters = k; labs[k] = bgc.labels(plan)
    for cls in CLASSES:
        gt = [g["bbox"] for g in E.load_coco(coco, imgs[stem]["id"]) if E.norm_label(g["label"]) == cls
              and (g["bbox"][0] + g["bbox"][2]) / 2 <= KW * 1000]
        mkey = ["mapgrid", "Qwen/Qwen3.8-27B-FP8", ["layers", "mid"], 2048, descs.get(cls), cls, stem, KW,
                "tad", 3.0, "Write a general description of the image."]
        amap = RZ.cached(RUN, mkey, lambda: None)
        if amap is None:
            print("sem mapa", stem, cls); continue
        amap = np.array(amap, np.float32)
        for k in KS:
            lab = labs[k]; gh, gw = lab.shape
            g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
            inbox = np.zeros((gh, gw), bool); objs = []
            for b in gt:
                r0, r1 = int(b[1] / 1000 * gh), max(int(np.ceil(b[3] / 1000 * gh)), int(b[1] / 1000 * gh) + 1)
                c0 = int(b[0] / 1000 / KW * gw); c1 = max(int(np.ceil(b[2] / 1000 / KW * gw)), c0 + 1)
                objs.append(lab[r0:r1, c0:c1].ravel()); inbox[r0:r1, c0:c1] = True
            cov = lambda S: np.mean([np.isin(o, list(S)).mean() >= 0.5 for o in objs]) if objs else np.nan
            size = np.bincount(lab.ravel(), minlength=k) / lab.size
            prec = [inbox[lab == j].mean() if (lab == j).any() else 0 for j in range(k)]
            covs = [cov({j}) for j in range(k)]
            best = int(np.argmax(covs))
            att = [g[lab == j].mean() if (lab == j).any() else -1 for j in range(k)]
            order = list(np.argsort(att)[::-1]); ch = order[0]
            # quantos grupos (na ordem da atenção) até cobrir 90% dos objetos; e a área disso
            acc, r = set(), 0
            for j in order:
                acc.add(j); r += 1
                if cov(acc) >= 0.9: break
            res.append(dict(stem=stem, cls=cls, k=k, n=len(objs), best_cov=covs[best], best_area=size[best],
                            best_prec=prec[best], att_cov=covs[ch], att_area=size[ch], att_choice=int(ch),
                            rank_best=order.index(best) + 1, r90=r, area90=float(size[list(acc)].sum())))
json.dump(res, open("results/k_clusters_pid_k.json", "w"), indent=1)
print(f"{'k':>3} | {'GT: cobre':>9} {'área':>5} {'precisão':>8} | {'atenção: cobre':>14} {'área':>5} {'posição do melhor':>17} | "
      f"{'grupos p/ 90% (ordem atenção)':>29} {'área':>5} | classes c/ grupo distinto")
for k in KS:
    R = [x for x in res if x["k"] == k]
    m = lambda f: 100 * np.nanmean([x[f] for x in R])
    dist = np.mean([len({x["att_choice"] for x in R if x["stem"] == s}) for s in {x["stem"] for x in R}])
    print(f"{k:>3} | {m('best_cov'):8.0f}% {m('best_area'):4.0f}% {m('best_prec'):7.0f}% | {m('att_cov'):13.0f}% "
          f"{m('att_area'):4.0f}% {np.mean([x['rank_best'] for x in R]):17.1f} | {np.mean([x['r90'] for x in R]):29.1f} "
          f"{m('area90'):4.0f}% | {dist:.1f} de 4")
print("\npor classe (k=8 -> 64): cobertura do grupo da atenção / do melhor grupo")
for cls in CLASSES:
    print(f"{cls:<16}" + "  ".join(f"k{k}: {100*np.mean([x['att_cov'] for x in res if x['cls']==cls and x['k']==k]):3.0f}/"
                                    f"{100*np.mean([x['best_cov'] for x in res if x['cls']==cls and x['k']==k]):3.0f}" for k in KS))
