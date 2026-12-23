"""V*Bench com o pipeline de busca (recursive_zoom.py), zero-shot.

Etapas:
  prep    O Qwen lê só o TEXTO da pergunta e diz quais objetos procurar, com uma descrição visual curta de cada um
          (os nomes anotados no V* NÃO são usados para a busca). Gera:
            results/vstar/targets.jsonl  (por pergunta: objetos extraídos)
            results/vstar/vstar_coco.json (uma "classe" por nome extraído; as caixas do GT só servem para medir a
                                           localização, atribuídas na ordem quando o número de objetos bate)
            results/vstar/desc.json      (nome -> descrição, para o --desc do recursive_zoom)
            results/vstar/classes.txt    (lista para o --classes)
  answer  Responde a múltipla escolha. Fonte das caixas:
            none          só a imagem inteira (o Qwen sozinho)
            gt            recorte pelas caixas anotadas (teto)
            <pasta>       recorte pela caixa de maior nota de cada objeto no preds.jsonl de uma rodada do recursive_zoom
          Com recorte, o Qwen recebe a imagem inteira e o recorte (união das caixas dos objetos, com margem).

Uso:
  python vstar_eval.py prep
  python vstar_eval.py answer none|gt|<pasta da rodada> <nome>
"""
import base64, io, json, os, re, sys, time, urllib.request
from pathlib import Path
from PIL import Image
import eval_fewshot_pid as E

Image.MAX_IMAGE_PIXELS = None
ROOT = Path("/projets/TGay/Pruning_doc")          # cópia local do V*Bench (pages.jsonl + img/), só leitura
PAGES = ROOT / "data/vstar/pages.jsonl"
OUT = Path(os.environ.get("VSTAR_OUT", "results/vstar"))   # another model: its own targets, classes and answers
URL = os.environ.get("VSTAR_URL", "http://localhost:8000") + "/v1/chat/completions"
FULL_SIDE, CROP_SIDE, CROP_MIN, MARGIN = 2048, 1344, 512, 0.5
# VSTAR_PROTOCOL=hide: the answer protocol of the HiDe code (Tennine2077/HiDe, Hide/Qwen2.5/inference.py and
# Vstar_Metric.py): images at their own resolution (the server's processor applies the pixel limits), content = original
# image + crop image + question with options + the V* instruction (no extra text), answer correct only if it is
# exactly the letter (strip, upper). Our own protocol stays the default.
PROTOCOL = os.environ.get("VSTAR_PROTOCOL", "ours")
# VSTAR_CROP=lpd: instead of one crop around the union of the objects' boxes, one region per object (crop_box of that
# box alone) compacted into one image with HiDe's Layout-Preserving Decoupling: overlapping regions merged, every band
# of rows/columns crossed by no region removed, regions pasted in their relative order on a white canvas
# (Tennine2077/HiDe, Get_box.py compact_and_center_with_relative_pos). With one object it is the same crop as before.
CROP = os.environ.get("VSTAR_CROP", "union")

EXTRACT = """Here is a question about a photo (you cannot see the photo):
{q}

Which object(s) must be located in the photo to answer it? For each one give a short name (a noun phrase, as in
the question, e.g. "glove" or "person in orange") and a one-sentence description of what it looks like.
Answer with JSON only, exactly in this format, without ```json``` marks:
[{{"name": "...", "description": "..."}}]"""


def img_url(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(images, text, max_tokens):
    content = [{"type": "image_url", "image_url": {"url": img_url(im)}} for im in images] + [{"type": "text", "text": text}]
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    for k in range(5):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            return r["choices"][0]["message"]["content"] or "", r.get("usage", {})
        except Exception as e:   # noqa: BLE001
            print("  erro no servidor, tentando de novo:", e, flush=True)
            time.sleep(5 * (k + 1))
    return "", {}


def pages():
    return [json.loads(l) for l in open(PAGES)]


def img_path(p):
    return ROOT / p["image"]


def clean(name):
    return re.sub(r"\s+", " ", name.replace(",", " ").replace('"', "").strip().lower())


def prep():
    OUT.mkdir(parents=True, exist_ok=True)
    tg, coco, desc = [], {"images": [], "annotations": [], "categories": []}, {}
    cats, mism = {}, 0
    for i, p in enumerate(pages()):
        q = p["question"].split("\n(A)")[0].strip()
        txt, _ = chat([], EXTRACT.format(q=q), 300)
        try:
            objs = [o for o in json.loads(txt[txt.index("["): txt.rindex("]") + 1]) if o.get("name")]
        except (ValueError, json.JSONDecodeError):
            objs = []
        objs = [{"name": clean(o["name"]), "description": str(o.get("description", "")).strip()} for o in objs]
        objs = [o for j, o in enumerate(objs) if o["name"] and o["name"] not in [x["name"] for x in objs[:j]]]
        tg.append({"qid": p["question_id"], "objects": objs, "annotated": p["objets"]})
        W, H = p["W"], p["H"]
        coco["images"].append({"id": i, "file_name": str(img_path(p)), "width": W, "height": H})
        if len(objs) != len(p["boites"]):
            mism += 1
        for o, b in zip(objs, p["boites"]):   # GT só para medir a localização
            cid = cats.setdefault(o["name"], len(cats) + 1)
            desc.setdefault(o["name"], o["description"])
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": i, "category_id": cid,
                                        "bbox": [b[0] * W, b[1] * H, (b[2] - b[0]) * W, (b[3] - b[1]) * H],
                                        "area": (b[2] - b[0]) * W * (b[3] - b[1]) * H, "iscrowd": 0})
        print(f"[{i + 1}/191] {q[:60]!r} -> {[o['name'] for o in objs]} (anotado: {p['objets']})", flush=True)
    coco["categories"] = [{"id": c, "name": n} for n, c in cats.items()]
    json.dump(coco, open(OUT / "vstar_coco.json", "w"))
    json.dump(desc, open(OUT / "desc.json", "w"), indent=1)
    (OUT / "classes.txt").write_text(",".join(cats))
    with open(OUT / "targets.jsonl", "w") as fh:
        for t in tg:
            fh.write(json.dumps(t) + "\n")
    same = sum(sorted(o["name"] for o in t["objects"]) == sorted(clean(x) for x in t["annotated"]) for t in tg)
    print(f"\n{len(cats)} nomes; nº de objetos diferente do anotado em {mism} pergunta(s); "
          f"nomes idênticos aos anotados em {same} de {len(tg)}")


def crop_box(boxes, W, H):
    """União das caixas (pixels), com margem e lado mínimo."""
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = x1 - x0, y1 - y0
    w2, h2 = max(w * (1 + 2 * MARGIN), CROP_MIN) / 2, max(h * (1 + 2 * MARGIN), CROP_MIN) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [int(max(0, cx - w2)), int(max(0, cy - h2)), int(min(W, cx + w2)), int(min(H, cy + h2))]


def _merge(rs):
    """Overlapping regions -> their union, until none overlap."""
    rs = [list(r) for r in rs]
    merged = True
    while merged:
        merged = False
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    rs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del rs[j]; merged = True
                    break
            if merged:
                break
    return rs


def lpd_image(im, boxes):
    """HiDe LPD on our boxes: one region per object, empty row/column bands removed, relative layout kept."""
    W, H = im.size
    rs = _merge([crop_box([b], W, H) for b in boxes])

    def axis(lo, hi):
        edges = sorted({e for r in rs for e in (r[lo], r[hi])})
        m, new = {}, 0
        for a_, b_ in zip(edges, edges[1:]):
            m[a_] = new
            if any(r[lo] < b_ and r[hi] > a_ for r in rs):   # band crossed by some region: kept
                new += b_ - a_
        m[edges[-1]] = new
        return m, new
    xm, nw = axis(0, 2)
    ym, nh = axis(1, 3)
    canvas = Image.new("RGB", (nw, nh), (255, 255, 255))
    for r in rs:
        canvas.paste(im.crop(tuple(r)), (xm[r[0]], ym[r[1]]))
    return canvas


def parse_letter(out):
    """Letra da resposta, sem confundir com letras de palavras ("Based" não é B, o artigo "A" não é A)."""
    t = out.strip()
    for pat in (r"^\(?([A-D])\)?[.):]?$", r"^\(?([A-D])\)?[.):\n]", r"\(([A-D])\)",
                r"(?i:answer(?: is)?)\s*[:\-]?\s*\(?([A-D])\b"):
        m = re.search(pat, t)
        if m:
            return m.group(1)
    return ""


def answer(src, name):
    tg = {json.loads(l)["qid"]: json.loads(l) for l in open(OUT / "targets.jsonl")}
    preds = {}
    if src not in ("none", "gt"):
        for l in open(Path(src) / "preds.jsonl"):
            x = json.loads(l)
            ps = sorted(x["preds"], key=lambda d: -(d.get("score") if d.get("score") is not None else 0))
            if ps:
                preds[(x["stem"], x["cls"])] = ps[0]["bbox"]   # 0..1000
    rows, tot = [], {"prompt_tokens": 0}
    for p in pages():
        im = Image.open(img_path(p)).convert("RGB")
        W, H = im.size
        full = im.copy()
        if PROTOCOL != "hide":
            full.thumbnail((FULL_SIDE, FULL_SIDE), Image.LANCZOS)
        if src == "gt":
            boxes = [[b[0] * W, b[1] * H, b[2] * W, b[3] * H] for b in p["boites"]]
        elif src == "none":
            boxes = []
        else:
            stem = E.out_stem(str(img_path(p)))
            bb = [preds.get((stem, o["name"])) for o in tg[p["question_id"]]["objects"]]
            boxes = [[b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H] for b in bb if b]
        q = p["question"] + p.get("consigne", "\nAnswer with the option's letter from the given choices directly.") + \
            ("" if PROTOCOL == "hide" else "\nReply with a single letter (A, B, C or D) and nothing else.")
        if boxes:
            c = lpd_image(im, boxes) if CROP == "lpd" else im.crop(tuple(crop_box(boxes, W, H)))
            if PROTOCOL != "hide":
                c.thumbnail((CROP_SIDE, CROP_SIDE), Image.LANCZOS)
            txt = q if PROTOCOL == "hide" else \
                ("Image 1 is the whole photo. Image 2 is a zoomed-in crop of the region of the photo where the "
                 "objects of the question are.\n" + q)
            out, us = chat([full, c], txt, 32)
        else:
            out, us = chat([full], q, 32)
        pred = parse_letter(out)
        if PROTOCOL == "hide":   # Vstar_Metric.py: exact match of the whole answer
            pred = out.strip().upper() if out.strip().upper() in ("A", "B", "C", "D") else ""
        tot["prompt_tokens"] += us.get("prompt_tokens", 0)
        rows.append({"qid": p["question_id"], "type": p["type"], "pred": pred, "gold": p["answers"][0],
                     "ok": pred == p["answers"][0], "crop": bool(boxes), "raw": out})
    with open(OUT / f"answers_{name}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    acc = lambda rs: 100 * sum(r["ok"] for r in rs) / max(len(rs), 1)
    da = [r for r in rows if r["type"] == "direct_attributes"]
    rp = [r for r in rows if r["type"] == "relative_position"]
    print(f"{name}: atributos {acc(da):.1f}% ({len(da)}) | posição {acc(rp):.1f}% ({len(rp)}) | geral {acc(rows):.1f}% "
          f"| com recorte {sum(r['crop'] for r in rows)}/{len(rows)} | sem letra {sum(not r['pred'] for r in rows)} "
          f"| tokens do prompt {tot['prompt_tokens']}")
    json.dump({"name": name, "attr": acc(da), "pos": acc(rp), "overall": acc(rows),
               "prompt_tokens": tot["prompt_tokens"]}, open(OUT / f"answers_{name}.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        answer(sys.argv[2], sys.argv[3])
