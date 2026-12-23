"""Detecção simples com o VLM: uma imagem, uma chamada por classe, sem zoom, sem tiles, sem gate.

A imagem inteira é enviada (reduzida para que o lado maior tenha no máximo --view-side px), o VLM devolve
as caixas em coordenadas 0..1000, que são convertidas para pixels e desenhadas sobre a imagem enviada.

Few-shot (padrão, --shots 3): antes da imagem, o VLM recebe N crops de referência de cada classe, tirados do
conjunto de treino (--example-ann), com as MESMAS funções do recursive_zoom.py (eval_fewshot_pid.py, que deve
estar na mesma pasta). --shots 0 = zero-shot (só o nome da classe).

Com --ann (anotações COCO), calcula também o desempenho por classe: TP/FP/FN, precisão, recall, F1,
IoU médio dos acertos, AP50, AP75 e AP50:95 (interpolação COCO de 101 pontos), e o mAP.

Exemplo:
    python simple_detect.py --image "PID2Graph/Complete/Dataset PID/53.png" \
        --ann PID2Graph/Complete/pid_val_coco.json --example-ann PID2Graph/Complete/pid_train_coco.json \
        --classes valve,instrumentation --schema
"""
import argparse
import base64
import io
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:   # helpers do recursive_zoom.py (crops de referência); só obrigatório com --shots > 0
    import eval_fewshot_pid as E
except ImportError as _exc:
    E, E_ERR = None, _exc

MEDIA = E.MEDIA if E else "<__media__>"

Image.MAX_IMAGE_PIXELS = None

# zero-shot: só a imagem e o nome da classe
PROMPT_ZERO = """<__media__>
Task: find ALL the objects of class "{cls}" in this image.
Answer with a JSON list with one bounding box per object, exactly in this format: [[x1, y1, x2, y2], [x1, y1, x2, y2]]
Coordinates are integers from 0 to 1000 relative to the image, where (0,0) is its top-left corner and (1000,1000) its bottom-right corner.
If no object of this class is present, answer exactly [].
Return JSON only, without ```json ``` marks."""

# few-shot: precedido pelo bloco de crops de referência (mesmo texto do recursive_zoom.py)
PROMPT_FEW = """Now look at this image. It is the whole plan: <__media__>
Task: find ALL the objects of class "{cls}" that look like the reference symbol.
Answer with a JSON list with one bounding box per object, exactly in this format: [[x1, y1, x2, y2], [x1, y1, x2, y2]]
Coordinates are integers from 0 to 1000 relative to THIS image, where (0,0) is its top-left corner and (1000,1000) its bottom-right corner. Do not return boxes for the reference crops.
Only report an object if it matches the reference symbol.
If no object of this class is present, answer exactly [].
Return JSON only, without ```json ``` marks."""

# --schema: força (gramática GBNF do llama-server) uma lista de caixas válida com inteiros 0..1000
GRAMMAR_BOXES = r"""root ::= "[" ( box ( "," box )* )? "]"
box ::= "[" n "," n "," n "," n "]"
n ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]
"""

# cores das predições (sem verde: verde = ground truth)
COLORS = [(220, 0, 0), (0, 120, 255), (255, 140, 0), (160, 0, 200), (0, 170, 170), (200, 0, 120), (120, 80, 0)]
GT_COLOR = (0, 170, 0)


def norm(s):
    return E.norm_label(s) if E else s.strip().lower()


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(server_url, timeout, images, prompt, max_tokens, think=False, grammar=None):
    """Uma chamada ao llama-server (/v1/chat/completions). Cada marcador <__media__> do prompt é
    substituído pela próxima imagem de `images` (PIL), na ordem. Devolve (texto, erro)."""
    parts = prompt.split(MEDIA)
    assert len(parts) - 1 == len(images), f"{len(parts) - 1} marcadores, {len(images)} imagens"
    content = []
    for k, text in enumerate(parts):
        if text:
            content.append({"type": "text", "text": text})
        if k < len(images):
            content.append({"type": "image_url", "image_url": {"url": data_url(images[k])}})
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if grammar:
        body["grammar"] = grammar
    req = urllib.request.Request(server_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        msg = data["choices"][0].get("message") or {}
        return msg.get("content") or "", None
    except Exception as exc:
        return None, str(exc)


def parse_boxes(text):
    """Texto da resposta -> lista de [x1, y1, x2, y2] em 0..1000. Tolera colchetes finais faltando."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"```(?:json)?", "", text).strip()
    s = text.find("[")
    if s == -1:
        return []
    t = text[s:].rstrip()
    v = None
    for cand in (t, t + "]", t + "]]"):
        try:
            v = json.loads(cand)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(v, list):
        return []
    boxes = []
    for b in v:
        if isinstance(b, dict):   # caso o modelo responda {"bbox": [...]}
            b = b.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b)):
            continue
        x1, y1, x2, y2 = (min(1000.0, max(0.0, float(x))) for x in b)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


# ---------------- ground truth e métricas ----------------

def load_gt(ann_path, image_path, gt_name=None):
    """Caixas GT (pixels, x1y1x2y2) por classe normalizada, da imagem correspondente no COCO."""
    coco = json.load(open(ann_path))
    img_str = str(image_path).replace("\\", "/")
    if gt_name:
        match = [im for im in coco["images"] if im["file_name"] == gt_name or im["file_name"].endswith(gt_name)]
    else:
        match = [im for im in coco["images"] if img_str.endswith(im["file_name"].replace("\\", "/"))]
        if not match:
            match = [im for im in coco["images"] if Path(im["file_name"]).name == Path(image_path).name]
    if len(match) != 1:
        sys.exit(f"A imagem correspondeu a {len(match)} entrada(s) em {ann_path}"
                 + (f": {[m['file_name'] for m in match[:5]]}" if match else "")
                 + ". Use --gt-name com o file_name exato do COCO.")
    im = match[0]
    cat = {c["id"]: norm(c["name"]) for c in coco["categories"]}
    gt = {}
    for x in coco["annotations"]:
        if x["image_id"] != im["id"]:
            continue
        bx, by, bw, bh = x["bbox"]   # formato COCO: [x, y, largura, altura] em pixels
        gt.setdefault(cat[x["category_id"]], []).append([bx, by, bx + bw, by + bh])
    return im["file_name"], (im.get("width"), im.get("height")), gt


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr):
    """Casamento guloso: cada predição (na ordem dada) pega o GT livre de maior IoU, se IoU >= thr.
    Devolve uma lista de (é_TP, IoU) na ordem das predições."""
    used, out = set(), []
    for p in preds:
        best, bj = 0.0, None
        for j, g in enumerate(gts):
            if j not in used:
                v = iou(p, g)
                if v > best:
                    best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj)
            out.append((True, best))
        else:
            out.append((False, best))
    return out


def average_precision(preds, gts, thr):
    """AP com interpolação COCO de 101 pontos. preds já ordenadas por confiança (decrescente)."""
    if not gts:
        return float("nan")
    tp = fp = 0
    prec, rec = [], []
    for ok, _ in match(preds, gts, thr):
        tp += ok
        fp += not ok
        prec.append(tp / (tp + fp))
        rec.append(tp / len(gts))
    for i in range(len(prec) - 2, -1, -1):   # envelope de precisão
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for r in (k / 100 for k in range(101)):
        ap += next((prec[k] for k in range(len(rec)) if rec[k] >= r), 0.0)
    return ap / 101


def evaluate(dets, gt, classes, iou_thr):
    report, rows = {}, []
    for cls in classes:
        g = gt.get(norm(cls), [])
        p = [d["bbox_orig_px"] for d in dets if d["label"] == cls]   # sem confiança: ordem da resposta
        m = match(p, g, iou_thr)
        tp = sum(ok for ok, _ in m)
        fp, fn = len(p) - tp, len(g) - tp
        prec = tp / len(p) if p else 0.0
        rec = tp / len(g) if g else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if g and prec + rec > 0 else (0.0 if g else float("nan"))
        miou = sum(v for ok, v in m if ok) / tp if tp else float("nan")
        ap50 = average_precision(p, g, 0.5)
        ap75 = average_precision(p, g, 0.75)
        ap5095 = (sum(average_precision(p, g, t / 100) for t in range(50, 100, 5)) / 10) if g else float("nan")
        report[cls] = {"gt": len(g), "pred": len(p), "tp": tp, "fp": fp, "fn": fn, "precision": prec,
                       "recall": rec, "f1": f1, "mean_iou_tp": miou, "AP50": ap50, "AP75": ap75,
                       "AP50_95": ap5095}
        rows.append((cls, report[cls]))
    valid = [r for r in report.values() if r["gt"] > 0]   # classes sem GT ficam fora do mAP
    if valid:
        for k in ("AP50", "AP75", "AP50_95"):
            report["m" + k] = sum(r[k] for r in valid) / len(valid)
        tp = sum(r["tp"] for r in report.values() if isinstance(r, dict))
        npred = sum(r["pred"] for r in report.values() if isinstance(r, dict))
        ngt = sum(r["gt"] for r in report.values() if isinstance(r, dict))
        report["micro"] = {"precision": tp / npred if npred else 0.0, "recall": tp / ngt if ngt else float("nan")}

    f = lambda v, w, d: f"{v:>{w}.{d}f}" if not (isinstance(v, float) and math.isnan(v)) else f"{'-':>{w}}"
    print(f"\nIoU para TP: {iou_thr}")
    print(f"{'classe':<16}{'GT':>5}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>7}{'R':>7}{'F1':>7}"
          f"{'IoU':>7}{'AP50':>7}{'AP75':>7}{'AP50:95':>9}")
    for cls, r in rows:
        print(f"{cls:<16}{r['gt']:>5}{r['pred']:>6}{r['tp']:>5}{r['fp']:>5}{r['fn']:>5}"
              f"{f(r['precision'], 7, 2)}{f(r['recall'], 7, 2)}{f(r['f1'], 7, 2)}{f(r['mean_iou_tp'], 7, 2)}"
              f"{f(r['AP50'], 7, 3)}{f(r['AP75'], 7, 3)}{f(r['AP50_95'], 9, 3)}")
    if valid:
        print(f"{'média (mAP)':<77}{report['mAP50']:>7.3f}{report['mAP75']:>7.3f}{report['mAP50_95']:>9.3f}")
        print(f"micro: precisão {report['micro']['precision']:.2f}, recall {report['micro']['recall']:.2f}")
    print("IoU = IoU médio dos acertos (TP). Classes sem GT nesta imagem ficam fora do mAP.\n"
          "Obs.: o modelo não dá confiança, então o AP usa a ordem da resposta e fica próximo de P x R.")
    return report


# ---------------- desenho ----------------

def get_font(size):
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw(img, dets, classes, gt_boxes=()):
    W, H = img.size
    out = img.copy()
    dr = ImageDraw.Draw(out)
    lw = max(2, round(max(W, H) / 800))
    font = get_font(max(12, round(max(W, H) / 120)))
    for g in gt_boxes:   # GT em verde, por baixo das predições
        dr.rectangle(g, outline=GT_COLOR, width=lw)
    for d in dets:
        color = COLORS[classes.index(d["label"]) % len(COLORS)]
        x1, y1, x2, y2 = d["bbox_px"]
        dr.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        tb = dr.textbbox((0, 0), d["label"], font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 2 * lw if y1 - th - 2 * lw >= 0 else y2 + lw
        dr.rectangle([x1, ty, x1 + tw + 2 * lw, ty + th + 2 * lw], fill=color)
        dr.text((x1 + lw - tb[0], ty + lw - tb[1]), d["label"], fill=(255, 255, 255), font=font)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="Caminho da imagem")
    ap.add_argument("--classes", default="arrow,general,instrumentation,valve,inlet/outlet,pump,tank",
                    help="Classes separadas por vírgula (uma chamada por classe)")
    ap.add_argument("--shots", type=int, default=3,
                    help="Crops de referência por classe (few-shot); 0 = zero-shot (padrão 3)")
    ap.add_argument("--example-ann", default=None,
                    help="COCO de onde vêm os crops de referência (ex.: pid_train_coco.json); obrigatório com --shots > 0")
    ap.add_argument("--crop-pad", type=float, default=0.3)
    ap.add_argument("--crop-size", type=int, default=336)
    ap.add_argument("--desc", default=None,
                    help="descriptions.json do learn_class_prompts.py: a descrição de cada classe entra no prompt")
    ap.add_argument("--ann", default=None, help="Anotações COCO (json) para calcular o desempenho")
    ap.add_argument("--gt-name", default=None,
                    help="file_name da imagem no COCO, se não for encontrado automaticamente")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU mínimo para contar um TP (padrão 0.5)")
    ap.add_argument("--only-gt-classes", action="store_true",
                    help="Com --ann: roda só as classes de --classes que existem nesta imagem")
    ap.add_argument("--view-side", type=int, default=1536,
                    help="A imagem é enviada com o lado maior de no máximo este tamanho (px); 0 = sem redução")
    ap.add_argument("--schema", action="store_true",
                    help="Força a resposta com a gramática GBNF (só caixas válidas); não usar com --think")
    ap.add_argument("--think", action="store_true", help="Ativa o thinking (padrão: desligado)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--server-url", default="http://localhost:8080")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default=None, help="Imagem de saída (padrão: <pasta do script>/<imagem>_bbs.png)")
    a = ap.parse_args()
    if a.schema and a.think:
        sys.exit("--schema não pode ser usado com --think (a gramática impediria o raciocínio)")

    if a.shots > 0:
        if E is None:
            sys.exit(f"--shots > 0 precisa do eval_fewshot_pid.py, mas a importação falhou: {E_ERR!r} (ou use --shots 0)")
        if not a.example_ann:
            sys.exit("--shots > 0 precisa de --example-ann (ex.: PID2Graph/Complete/pid_train_coco.json)")
    classes = [norm(c) for c in a.classes.split(",") if c.strip()]
    src = Path(a.image)
    with Image.open(src) as im:
        img = im.convert("RGB")
    W, H = img.size

    gt = None
    if a.ann:
        gt_file, (gw, gh), gt = load_gt(a.ann, src, a.gt_name)
        print(f"GT: '{gt_file}' no COCO, {sum(len(v) for v in gt.values())} objeto(s): "
              + ", ".join(f"{k}={len(v)}" for k, v in sorted(gt.items())))
        if gw and gh and (gw, gh) != (W, H):
            print(f"  aviso: o COCO diz {gw}x{gh} px, mas a imagem tem {W}x{H} px", file=sys.stderr)
        if a.only_gt_classes:
            skipped = [c for c in classes if norm(c) not in gt]
            classes = [c for c in classes if norm(c) in gt]
            if skipped:
                print(f"  classes sem GT nesta imagem (puladas): {skipped}")
            if not classes:
                sys.exit("nenhuma das classes existe nesta imagem")

    sent = img.copy()
    if a.view_side > 0:
        sent.thumbnail((a.view_side, a.view_side), Image.LANCZOS)
    w, h = sent.size
    print(f"{src.name}: {W}x{H} px, enviada como {w}x{h}")

    # crops de referência (mesmo procedimento do recursive_zoom.py), salvos em <pasta do script>/examples
    refs = {}
    if a.shots > 0:
        ex_coco = json.load(open(a.example_ann))
        ex_roots = [None, Path(a.example_ann).parent]
        ex_dir = Path(__file__).resolve().parent / "examples"
        ex_dir.mkdir(exist_ok=True)
        for cls in classes:
            paths = []
            for i, (im, box) in enumerate(E.pick_crop_examples(ex_coco, cls, a.shots), 1):
                cp = ex_dir / f"{E.slug(cls)}_{i}_p{a.crop_pad}_s{a.crop_size}.png"
                if not cp.exists():
                    E.make_crop(str(E.resolve_img(im["file_name"], ex_roots)), box, str(cp), a.crop_pad, a.crop_size)
                paths.append(cp)
            head = (f'Here are reference crops showing objects of class "{cls}". They are only close-ups '
                    f'of the symbol and are NOT part of the plan.\n\n'
                    + E.build_crop_examples_block(len(paths)) + "\n\n")
            refs[cls] = (head, [Image.open(cp).convert("RGB") for cp in paths])
            print(f"  [{cls}] {len(paths)} crop(s) de referência" + ("" if paths else ": NENHUM (fica zero-shot)"))
    print(f"modo: {'few-shot, ' + str(a.shots) + ' crop(s) por classe' if a.shots > 0 else 'zero-shot'}")

    descs = json.load(open(a.desc)) if a.desc else {}
    if a.desc:
        print(f"descrições de {a.desc}: {sorted(descs)}"
              + (f"; sem descrição: {[c for c in classes if c not in descs]}" if any(c not in descs for c in classes) else ""))

    dets = []
    for cls in classes:
        t0 = time.perf_counter()
        head, ref_imgs = refs.get(cls, ("", []))
        if ref_imgs:
            prompt, images = head + PROMPT_FEW.replace("{cls}", cls), ref_imgs + [sent]
        else:
            prompt, images = PROMPT_ZERO.replace("{cls}", cls), [sent]
        if descs.get(cls):   # descrição aprendida: entra antes do formato da resposta
            prompt = prompt.replace("\nAnswer with", f'\nWhat a "{cls}" symbol looks like: {descs[cls]}\nAnswer with', 1)
        text, err = chat(a.server_url, a.timeout, images, prompt, a.max_tokens,
                         think=a.think, grammar=GRAMMAR_BOXES if a.schema else None)
        if err:
            print(f"  [{cls}] erro: {err[:150]}", file=sys.stderr)
            continue
        boxes = parse_boxes(text)
        print(f"  [{cls}] {len(boxes)} caixa(s) em {time.perf_counter() - t0:.1f}s")
        for b in boxes:
            dets.append({"label": cls, "bbox": b,
                         "bbox_orig_px": [b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H],
                         "bbox_px": [b[0] / 1000 * w, b[1] / 1000 * h, b[2] / 1000 * w, b[3] / 1000 * h]})

    out = Path(a.out) if a.out else Path(__file__).resolve().parent / (src.stem + "_bbs.png")

    gt_draw = []
    if gt is not None:
        report = evaluate(dets, gt, classes, a.iou)
        json.dump(report, open(out.with_name(out.stem + "_metrics.json"), "w"), indent=2)
        sx, sy = w / W, h / H
        gt_draw = [[g[0] * sx, g[1] * sy, g[2] * sx, g[3] * sy]
                   for c in classes for g in gt.get(norm(c), [])]

    # desenha sobre a imagem reduzida (a que o VLM viu); GT em verde
    draw(sent, dets, classes, gt_draw).save(out)
    json.dump(dets, open(out.with_suffix(".json"), "w"), indent=1)
    print(f"\nTotal: {len(dets)} caixa(s). Imagem salva em {out}"
          + (" (verde = GT)" if gt is not None else ""))


if __name__ == "__main__":
    main()