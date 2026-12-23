"""Helpers usados por recursive_zoom.py e simple_detect.py (versão reconstruída).

Reescrito a partir do uso no recursive_zoom.py, depois que o original foi apagado. As assinaturas são as mesmas;
alguns detalhes internos foram inferidos e podem diferir do original:
  - pick_crop_examples: escolhe exemplos de tamanho mediano, um por planta, em ordem fixa (determinístico);
  - average_precision: área sob a curva precisão-recall com envelope (VOC "all points").

Convenções: caixas de detecção e de GT em 0..1000, formato [x1, y1, x2, y2], relativas à imagem (ou ao tile).
"""
import base64
import io
import json
import math
import re
import threading
from collections import defaultdict
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MEDIA = "<__media__>"
_tls = threading.local()   # recursive_zoom guarda aqui o slot do llama-server de cada thread


# ---------------- nomes e caminhos ----------------

def norm_label(s):
    return str(s).strip().lower()


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")


def out_stem(file_name):
    """'Dataset PID/53.png' -> 'Dataset_PID_53'."""
    return slug(str(Path(file_name).with_suffix("")))


def resolve_img(file_name, roots):
    """Primeiro caminho existente entre: file_name como está e file_name relativo a cada root."""
    cands = []
    for r in roots:
        cands.append(Path(r) / file_name if r else Path(file_name))
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"imagem não encontrada: '{file_name}' (tentei {[str(c) for c in cands]})")


_CROP_OK = set()   # caminhos já conferidos neste processo


def cropped_plan(path, out_path, keep_width):
    """Mantém só a fração keep_width da largura (lado esquerdo) da planta; salva uma vez e reaproveita.
    A gravação é atômica (arquivo temporário + rename) e um arquivo já existente é conferido: se estiver
    corrompido (run interrompido no meio da gravação, disco cheio), é refeito."""
    import os
    out_path = Path(out_path)
    key = str(out_path)
    if key not in _CROP_OK and out_path.exists():
        try:
            with Image.open(out_path) as t:
                t.verify()
        except Exception:
            print(f"  aviso: {out_path} está corrompido; refazendo", flush=True)
            out_path.unlink()
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as src:
            im = src.convert("RGB")
        import threading   # nome do temporário por processo E por thread: duas threads da mesma planta não colidem
        tmp = out_path.with_name(f"{out_path.stem}.tmp{os.getpid()}_{threading.get_ident()}{out_path.suffix}")
        im.crop((0, 0, int(round(im.size[0] * keep_width)), im.size[1])).save(tmp)
        os.replace(tmp, out_path)
    _CROP_OK.add(key)
    return out_path


def _data_url(path):
    p = Path(path)
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(p.suffix.lower(), "image/png")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


# ---------------- COCO ----------------

def _img_size(im):
    if im.get("width") and im.get("height"):
        return im["width"], im["height"]
    raise ValueError(f"o COCO não tem width/height para '{im.get('file_name')}'")


def load_coco(coco, image_id):
    """Anotações de uma imagem: [{"label", "bbox": [x1, y1, x2, y2] em 0..1000}] (mesmo formato do eval_iou)."""
    im = next(i for i in coco["images"] if i["id"] == image_id)
    W, H = _img_size(im)
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    out = []
    for x in coco["annotations"]:
        if x["image_id"] == image_id:
            bx, by, bw, bh = x["bbox"]
            out.append({"label": cat[x["category_id"]],
                        "bbox": [bx / W * 1000, by / H * 1000, (bx + bw) / W * 1000, (by + bh) / H * 1000]})
    return out


def pick_crop_examples(coco, cls, n):
    """n exemplos da classe para os crops de referência: [(image_dict, bbox 0..1000)].
    Um por planta, os de tamanho mais próximo da mediana (nem minúsculos nem gigantes), em ordem fixa."""
    cat = {c["id"]: norm_label(c["name"]) for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    cands = [x for x in coco["annotations"] if cat[x["category_id"]] == norm_label(cls)
             and x["bbox"][2] >= 2 and x["bbox"][3] >= 2]
    if not cands:
        return []
    areas = sorted(x["bbox"][2] * x["bbox"][3] for x in cands)
    med = areas[len(areas) // 2]
    cands.sort(key=lambda x: (abs(math.log(x["bbox"][2] * x["bbox"][3] / med)), x["image_id"], x["id"]))
    out, seen = [], set()
    for x in cands:
        if x["image_id"] in seen:
            continue
        seen.add(x["image_id"])
        im = imgs[x["image_id"]]
        W, H = _img_size(im)
        bx, by, bw, bh = x["bbox"]
        out.append((im, [bx / W * 1000, by / H * 1000, (bx + bw) / W * 1000, (by + bh) / H * 1000]))
        if len(out) == n:
            break
    return out


def make_crop(img_path, box, out_path, pad, size):
    """Recorta box (0..1000) com margem pad, centraliza num quadrado branco e salva com size x size px."""
    with Image.open(img_path) as src:
        im = src.convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = box[0] / 1000 * W, box[1] / 1000 * H, box[2] / 1000 * W, box[3] / 1000 * H
    m = max(8.0, pad * max(x2 - x1, y2 - y1))
    crop = im.crop((max(0, int(x1 - m)), max(0, int(y1 - m)), min(W, int(x2 + m)), min(H, int(y2 + m))))
    s = max(crop.size)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(crop, ((s - crop.size[0]) // 2, (s - crop.size[1]) // 2))
    canvas.resize((size, size), Image.LANCZOS).save(out_path)
    return out_path


def build_crop_examples_block(n):
    return "\n".join(f"Reference crop {i}: {MEDIA}" for i in range(1, n + 1))


# ---------------- caixas ----------------

def _valid_box(b):
    return (isinstance(b, (list, tuple)) and len(b) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b))


def clean_detections(objs, classes, aliases=None, min_conf=None):
    """Respostas do VLM -> [{"label", "bbox" 0..1000 ordenada e cortada, "confidence"}]; descarta o inválido."""
    aliases = aliases or {}
    allowed = {norm_label(c) for c in classes}
    out = []
    for o in objs or []:
        if not isinstance(o, dict) or not _valid_box(o.get("bbox")):
            continue
        lab = norm_label(aliases.get(o.get("label"), o.get("label", "")))
        if allowed and lab not in allowed:
            continue
        x1, y1, x2, y2 = (min(1000.0, max(0.0, float(v))) for v in o["bbox"])
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        conf = o.get("confidence")
        conf = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else 1.0
        if min_conf is not None and conf < min_conf:
            continue
        out.append({"label": lab, "bbox": [x1, y1, x2, y2], "confidence": conf})
    return out


def cut_by_tile_edge(bbox, tile, W, H, margin):
    """True se a caixa (0..1000 do tile) encosta numa borda do tile que NÃO é borda da planta (objeto cortado)."""
    if not margin:
        return False
    x0, y0, x1, y1 = tile[:4]
    return ((bbox[0] <= margin and x0 > 0) or (bbox[2] >= 1000 - margin and x1 < W)
            or (bbox[1] <= margin and y0 > 0) or (bbox[3] >= 1000 - margin and y1 < H))


def tile_to_global(bbox, tile, W, H):
    """Caixa 0..1000 do tile -> caixa 0..1000 da planta inteira."""
    x0, y0, x1, y1 = tile[:4]
    tw, th = x1 - x0, y1 - y0
    return [(x0 + bbox[0] / 1000 * tw) / W * 1000, (y0 + bbox[1] / 1000 * th) / H * 1000,
            (x0 + bbox[2] / 1000 * tw) / W * 1000, (y0 + bbox[3] / 1000 * th) / H * 1000]


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets, thr, cross_class=False):
    """Mantém as caixas de maior confiança; remove as que têm IoU > thr com uma já mantida (mesma classe)."""
    order = sorted(dets, key=lambda d: -(d.get("confidence") or 0.0))
    keep = []
    for d in order:
        if all(iou(d["bbox"], k["bbox"]) <= thr for k in keep
               if cross_class or k.get("label") == d.get("label")):
            keep.append(d)
    return keep


# ---------------- métricas ----------------

def _match_all(preds, gts, cls, thr):
    """Casa as predições de cls com o GT de cada imagem (maior confiança primeiro).
    Devolve ([(confiança, é_TP)], número de GT)."""
    rows, n_gt = [], 0
    for name in set(preds) | set(gts):
        g = [x["bbox"] for x in gts.get(name, []) if norm_label(x["label"]) == norm_label(cls)]
        n_gt += len(g)
        p = sorted((d for d in preds.get(name, []) if norm_label(d.get("label", cls)) == norm_label(cls)),
                   key=lambda d: -(d.get("confidence") or 0.0))
        used = set()
        for d in p:
            best, bj = 0.0, None
            for j, gb in enumerate(g):
                if j not in used:
                    v = iou(d["bbox"], gb)
                    if v > best:
                        best, bj = v, j
            ok = bj is not None and best >= thr
            if ok:
                used.add(bj)
            rows.append((d.get("confidence") or 0.0, ok))
    return rows, n_gt


def class_counts(preds, gts, cls, thr):
    """(TP, FP, FN, precisão, recall, F1) de uma classe, somando todas as imagens."""
    rows, n_gt = _match_all(preds, gts, cls, thr)
    tp = sum(ok for _, ok in rows)
    fp = len(rows) - tp
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return tp, fp, fn, p, r, f1


def average_precision(preds, gts, cls, thr):
    """AP: área sob a curva precisão-recall com envelope (VOC 'all points')."""
    rows, n_gt = _match_all(preds, gts, cls, thr)
    if not n_gt:
        return 0.0
    rows.sort(key=lambda t: -t[0])   # sort estável: empates mantêm a ordem
    tp = fp = 0
    rec, prec = [0.0], [1.0]
    for _, ok in rows:
        tp += ok
        fp += not ok
        rec.append(tp / n_gt)
        prec.append(tp / (tp + fp))
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)))