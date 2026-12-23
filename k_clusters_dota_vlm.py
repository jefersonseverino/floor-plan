"""Escolher o grupo do DINO perguntando ao VLM (em vez da atenção): para cada grupo, P(Yes) de
"os destaques em vermelho incluem objetos <classe>?". Mesmos 55 pares (classe, imagem) e k de k_clusters_dota_thr.py.

Duas visões do grupo:
  ov   : a imagem inteira (lado 1536), em cinza claro, com o grupo pintado de vermelho
  both : a imagem inteira em cores com o grupo levemente avermelhado + folha de closes de patches do grupo
A pergunta é só desta classe e traz a descrição (a mesma usada no mapa de atenção).
Saída: results/k_clusters_dota/vlm_p.json  {"stem|cls|k|j|view": P(Yes)} (retomável: o que já existe não é refeito)
    python k_clusters_dota_vlm.py            (servidor vLLM em http://localhost:8000)
"""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import eval_fewshot_pid as E, recursive_zoom as RZ

Image.MAX_IMAGE_PIXELS = None
ANN = Path("data/dota_v10/dota_val_coco.json")
KS, N, SIDE = [4, 8], 4, 1024   # só k=4/8, imagem em 1024 px e só a visão ov: ~660 perguntas
OUT = Path("results/k_clusters_dota")
DST = OUT / "vlm_p1024.json"
M = E.MEDIA
DESC = json.load(open("dota_descriptions.json"))
Q_OV = ('Here is an aerial image in which some regions are highlighted in red: ' + M + '\n'
        'What a "{cls}" object looks like: {desc}\n'
        'Do the red highlights include any "{cls}" objects (or parts of them)? Answer Yes or No.')
Q_BOTH = ('Image 1 is an aerial image in which some regions are lightly highlighted in red: ' + M + '\n'
          'Image 2 shows close-ups of some of those highlighted regions; in each close-up, the highlighted spot is at '
          'the centre, inside a small red square: ' + M + '\n'
          'What a "{cls}" object looks like: {desc}\n'
          'Do the highlighted regions include any "{cls}" objects (or parts of them)? Answer Yes or No.')
srv = SimpleNamespace(backend="vllm", structured="off", server_url="http://localhost:8000", timeout=600)

coco = json.load(open(ANN))
cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
dino = RZ.BackgroundCrops(SimpleNamespace(bg_model="facebook/dinov2-with-registers-base", bg_scale=1.0,
                                          bg_score="attn", bg_clusters=8), 1.0, OUT)
done = json.load(open(DST)) if DST.exists() else {}
lock = threading.Lock()


def ask(key, ims, prompt):
    ch = RZ.chat(srv, ims, prompt, 1, logprobs=True)
    p = RZ.yes_prob(ch or {})
    if p is None:
        print("  sem resposta:", key, file=sys.stderr, flush=True)
        return
    with lock:
        done[key] = p


pool = ThreadPoolExecutor(16)
for cls in sorted(set(cat.values())):
    has = {x["image_id"] for x in coco["annotations"] if cat[x["category_id"]] == cls}
    q_ov = Q_OV.replace("{cls}", cls).replace("{desc}", DESC[cls])
    q_both = Q_BOTH.replace("{cls}", cls).replace("{desc}", DESC[cls])
    for im in sorted((i for i in coco["images"] if i["id"] in has), key=lambda i: i["file_name"])[:N]:
        stem = E.out_stem(im["file_name"])
        plan = Image.open(ANN.parent / im["file_name"]).convert("RGB")
        F = dino._feats(plan); gh, gw, D = F.shape
        X = F.reshape(-1, D).to(dino.dev).float()
        futs = []
        for k in KS:
            lab = dino._kmeans(X, k, seed=0).reshape(gh, gw)
            for j in range(k):
                if not (lab == j).any():
                    continue
                kov = f"{stem}|{cls}|{k}|{j}|ov"
                if kov not in done:
                    futs.append(pool.submit(ask, kov, [dino._cluster_overlay(plan, lab, j, side=SIDE)], q_ov))
        for f in futs:
            f.result()
        with lock:
            json.dump(done, open(DST, "w"))
        print(f"{cls:<20}{stem}  {len(futs)} perguntas", flush=True)
pool.shutdown()
print("FIM")
