import argparse
import csv
import difflib
import json
import random
import re
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from eval_iou import evaluate, iou, load_coco

ROOT = "/export/livia/home/vision/Jaraujo/projects/floor-plan"

MEDIA = "<__media__>"

DEFAULT_TEMPLATE = """Now analyze this plan: <__media__>
Find the objects in this plan that belong to the following classes, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner.
Only report an object if you are sure it matches one of the classes. Do not report similar-looking symbols. A missed object is better than a wrong one.
If no object of these classes is clearly present, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

ONESHOT_TEMPLATE = """Here is an example plan with the objects of class "{classes}" annotated with bounding boxes. If the class is absent, the correct answer is an empty array: <__media__>
The correct answer for this example is:
{example_json}

Now analyze this new plan: <__media__>
Find the objects in this plan that belong to the following class, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner.
Only report an object if you are sure it matches the class. Do not report similar-looking symbols. A missed object is better than a wrong one.
If no object of this class is clearly present, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

FEWSHOT_TEMPLATE = """Here are example plans with objects of class "{classes}" annotated with bounding boxes. An example without any instance of the class has the correct answer [] (an empty array).

{examples}

Now analyze this new plan: <__media__>
Find the objects in this plan that belong to the following class, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner.
Only report an object if you are sure it matches the class. Do not report similar-looking symbols. A missed object is better than a wrong one.
If no object of this class is clearly present, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

CROP_ONESHOT_TEMPLATE = """Here is a reference crop showing one object of class "{class_name}". It is only a close-up of the symbol and is NOT part of the plan: <__media__>

Now analyze this new plan: <__media__>
Find the objects in this plan that look like the reference symbol and belong to the following class, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner of the NEW plan. Do not return a box for the reference crop.
Only report an object if you are sure it matches the reference symbol. Do not report similar-looking symbols (for example other symbol types). A missed object is better than a wrong one.
If no object of this class is clearly present in the new plan, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

CROP_FEWSHOT_TEMPLATE = """Here are reference crops showing objects of class "{class_name}". They are only close-ups of the symbol and are NOT part of the plan.

{examples}

Now analyze this new plan: <__media__>
Find the objects in this plan that look like the reference symbol and belong to the following class, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner of the NEW plan. Do not return boxes for the reference crops.
Only report an object if you are sure it matches the reference symbol. Do not report similar-looking symbols (for example other symbol types). A missed object is better than a wrong one.
If no object of this class is clearly present in the new plan, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

# Positive crops from the target class + negative crops from confusing classes.
CONTRAST_TEMPLATE = """Here are reference crops showing objects of class "{class_name}". They are only close-ups of the symbol and are NOT part of the plan.

{positives}

Here are crops of OTHER symbols that look similar but are NOT "{class_name}". They are also NOT part of the plan. Never report symbols that look like these:

{negatives}

Now analyze this new plan: <__media__>
Find the objects in this plan that look like the positive reference crops and belong to the following class, if any are present:
{classes}
Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly one of the class names listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner of the NEW plan. Do not return boxes for the reference crops.
Only report an object if it matches the positive reference symbol and does NOT match the negative examples. A missed object is better than a wrong one.
If no object of this class is clearly present, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""

VERIFY_TEMPLATE = """You are verifying a single candidate symbol crop from an architectural or industrial plan.
Target class: "{class_name}".
Candidate crop: <__media__>

Decide whether the visible symbol is clearly an instance of the target class. Similar-looking symbols from other classes must be rejected. If the crop is ambiguous, cut off, blank, or does not clearly match, answer false.
Return JSON only, exactly in this format: [{{"match": true, "confidence": 0.0}}]
Set match to true only when the symbol clearly belongs to the target class. Confidence must be a number from 0 to 1. Do not include a bounding box or any other fields."""


def norm_label(s):
    return str(s).strip().lower()


def slug(s):
    return re.sub(r"\W+", "_", s).strip("_")


def base_name(file_name):
    """Roboflow augmentations share the prefix before '.rf.' -> same base image."""
    return file_name.split(".rf.")[0]


def find_annotation_file(valid_dir, explicit):
    if explicit:
        return Path(explicit)
    if valid_dir is not None:
        for name in ("annotation.json", "_annotations.coco.json", "annotations.json"):
            p = valid_dir / name
            if p.exists():
                return p
    raise FileNotFoundError("no COCO annotation file found; use --ann")


def resolve_img(file_name, roots):
    """Resolve a COCO file_name as absolute, relative to a root, or current directory."""
    p = Path(file_name)
    if p.is_absolute():
        return p
    for r in roots:
        if r is not None and (Path(r) / p).exists():
            return Path(r) / p
    return p


def out_stem(file_name):
    """Use the complete relative path to reduce collisions between equal filenames."""
    return slug(str(Path(file_name).with_suffix("")))


def prompt_class_names(coco):
    cats = coco["categories"]
    parents = {c.get("supercategory") for c in cats}
    return [
        c["name"]
        for c in cats
        if not (c.get("supercategory") == "none" and c["name"] in parents)
    ]


def build_prompt(template, names):
    listing = "\n".join(f"- {n}" for n in names)
    return template.replace("{classes}", listing)


def pick_examples(coco, cls, k):
    """Pick up to k positive images with few instances; do not repeat augmented bases."""
    cands = []
    for im in coco["images"]:
        g = [x for x in load_coco(coco, image_id=im["id"]) if norm_label(x["label"]) == cls]
        if g:
            cands.append((im, g))
    cands.sort(key=lambda t: len(t[1]))
    out, seen = [], set()
    for im, g in cands:
        b = base_name(im["file_name"])
        if b in seen:
            continue
        seen.add(b)
        out.append((im, g))
        if len(out) == k:
            break
    return out


def pick_negative_plan_examples(coco, cls, k):
    """Pick full plans with no GT instance of cls; prefer plans with fewer annotations."""
    if k <= 0:
        return []
    cands = []
    for im in coco["images"]:
        g = load_coco(coco, image_id=im["id"])
        if not any(norm_label(x["label"]) == cls for x in g):
            cands.append((len(g), im))
    cands.sort(key=lambda t: t[0])
    out, seen = [], set()
    for _, im in cands:
        b = base_name(im["file_name"])
        if b in seen:
            continue
        seen.add(b)
        out.append(im)
        if len(out) >= k:
            break
    return out


def pick_crop_examples(coco, cls, k):
    """Pick instances spread over bbox area; k=1 selects approximately median area."""
    items = []
    for im in coco["images"]:
        for x in load_coco(coco, image_id=im["id"]):
            if norm_label(x["label"]) == cls:
                x1, y1, x2, y2 = x["bbox"]
                area = (x2 - x1) * (y2 - y1)
                if area > 0:
                    items.append((area, im, x["bbox"]))
    if not items:
        return []
    items.sort(key=lambda t: t[0])
    n = len(items)
    out, seen = [], set()
    for i in range(k):
        target = int((2 * i + 1) * n / (2 * k))
        found = None
        for off in range(n):
            for j in (target - off, target + off):
                if 0 <= j < n and base_name(items[j][1]["file_name"]) not in seen:
                    found = items[j]
                    break
            if found:
                break
        if not found:
            break
        _, im, box = found
        seen.add(base_name(im["file_name"]))
        out.append((im, box))
    return out


def make_crop(img_path, box, out_path, pad, size):
    """Crop a normalized [0,1000] xyxy box and place it on a square white canvas."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(img_path) as source:
        im = source.convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = box
    x1, x2 = x1 / 1000 * W, x2 / 1000 * W
    y1, y2 = y1 / 1000 * H, y2 / 1000 * H
    m = max(8.0, pad * max(x2 - x1, y2 - y1))
    left = max(0, int(x1 - m))
    top = max(0, int(y1 - m))
    right = min(W, int(x2 + m))
    bottom = min(H, int(y2 + m))
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop box {box} for image size {(W, H)}")
    crop = im.crop((left, top, right, bottom))
    s = max(crop.size)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(crop, ((s - crop.size[0]) // 2, (s - crop.size[1]) // 2))
    canvas.resize((size, size), Image.LANCZOS).save(out_path)


def build_examples_block(shots_dets):
    blocks = []
    for i, dets in enumerate(shots_dets, 1):
        blocks.append(f"Example {i}: {MEDIA}\nCorrect answer for example {i}:\n{json.dumps(dets)}")
    return "\n\n".join(blocks)


def build_crop_examples_block(n):
    return "\n".join(f"Reference crop {i}: {MEDIA}" for i in range(1, n + 1))


def build_positive_block(n):
    return "\n".join(f"Positive crop {i}: {MEDIA}" for i in range(1, n + 1))


def build_negative_block(target, neg_labels):
    """One negative label per crop, in the same order as the images sent to the model."""
    return "\n".join(
        f'Negative crop {i} (this is "{lab}", NOT "{target}"): {MEDIA}'
        for i, lab in enumerate(neg_labels, 1)
    )


def inter_over_min(a, b):
    """Intersection over area of the smaller box; useful for nested duplicate boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / smaller if smaller > 0 else 0.0


def nms(dets, thr, cross_class, contain=0.8):
    """Suppress duplicate boxes; missing confidence is not treated as maximum confidence."""
    dets = sorted(
        dets,
        key=lambda d: -(d.get("confidence") if d.get("confidence") is not None else 0.0),
    )
    keep = []
    for d in dets:
        dup = any(
            (cross_class or k["label"] == d["label"])
            and (iou(k["bbox"], d["bbox"]) >= thr or inter_over_min(k["bbox"], d["bbox"]) >= contain)
            for k in keep
        )
        if not dup:
            keep.append(d)
    return keep


def extract_json(text):
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def clean_detections(items, classes, label_map, force_label):
    """Validate detections. Invalid labels are rejected rather than fuzzy-mapped to another class."""
    out = []
    allowed = set(classes)
    for it in items or []:
        if not isinstance(it, dict):
            continue
        bbox = it.get("bbox")
        ok = (
            isinstance(bbox, (list, tuple))
            and len(bbox) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
        )
        if not ok:
            continue
        bbox = [float(v) for v in bbox]
        if not all(0.0 <= v <= 1000.0 for v in bbox):
            continue
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            continue

        label = norm_label(force_label if force_label else it.get("label", ""))
        label = label_map.get(label, label)
        # Do not convert unknown labels to the nearest allowed label: that can create FPs.
        if label not in allowed:
            continue

        conf = it.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            conf = float(conf)
            if not 0.0 <= conf <= 1.0:
                continue
        else:
            conf = None
        out.append({"label": label, "bbox": bbox, "confidence": conf})
    return out


def run_vlm(args, image_path, prompt, shot_images=()):
    """Run llama.cpp; shot images are passed before the query image."""
    cmd = [args.llama_bin, "-m", args.model, "--mmproj", args.mmproj]
    if args.llama_args:
        cmd += shlex.split(args.llama_args)
    for s in shot_images:
        cmd += ["--image", str(s)]
    cmd += ["--image", str(image_path), "-p", prompt]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return "", -1, "timeout"
    return proc.stdout, proc.returncode, proc.stderr


def verify_detections(args, image_path, dets, raw_dir=None, stem="image"):
    """Second-stage verifier: crop each candidate and ask the VLM to accept/reject it."""
    kept = []
    rejected = 0
    with tempfile.TemporaryDirectory(prefix="floorplan_verify_") as tmp:
        for i, det in enumerate(dets, 1):
            crop_path = Path(tmp) / f"candidate_{i}.png"
            try:
                make_crop(str(image_path), det["bbox"], str(crop_path), args.crop_pad, args.crop_size)
            except Exception as exc:
                print(f"Warning: could not create verification crop for {stem} candidate {i}: {exc}", file=sys.stderr)
                rejected += 1
                continue

            prompt = VERIFY_TEMPLATE.replace("{class_name}", det["label"])
            stdout, code, stderr = run_vlm(args, crop_path, prompt)
            if raw_dir is not None:
                (raw_dir / f"{stem}.verify_{i}.txt").write_text(stdout)
            items = extract_json(stdout)
            decision = items[0] if items and isinstance(items[0], dict) else None
            match = decision.get("match") if decision else None
            conf = decision.get("confidence") if decision else None
            valid_conf = isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0 <= conf <= 1
            if match is True and valid_conf and float(conf) >= args.verify_min_confidence:
                kept.append(det)
            else:
                rejected += 1
                print(
                    f"  verifier rejected {stem} candidate {i} ({det['label']}): "
                    f"match={match!r}, confidence={conf!r}, exit={code}",
                    flush=True,
                )
    if rejected:
        print(f"  verifier: kept {len(kept)}/{len(dets)}, rejected {rejected}", flush=True)
    return kept


def average_precision(preds, gts_by_img, cls, thr):
    n_gt = sum(1 for g in gts_by_img.values() for x in g if x["label"] == cls)
    if n_gt == 0:
        return None

    cands = []
    for img, plist in preds.items():
        for p in plist:
            if p["label"] == cls:
                score = p.get("confidence") if p.get("confidence") is not None else 0.0
                cands.append((score, img, p))
    cands.sort(key=lambda t: -t[0])

    used = defaultdict(set)
    flags = []
    for _, img, p in cands:
        best, best_j = 0.0, None
        for j, g in enumerate(gts_by_img.get(img, [])):
            if g["label"] != cls or j in used[img]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v > best:
                best, best_j = v, j
        if best_j is not None and best >= thr:
            used[img].add(best_j)
            flags.append(1)
        else:
            flags.append(0)

    if not flags:
        return 0.0

    tp = fp = 0
    rec, prec = [], []
    for t in flags:
        tp += t
        fp += 1 - t
        rec.append(tp / n_gt)
        prec.append(tp / (tp + fp))

    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1))


def class_counts(preds, gts_by_img, cls, thr):
    tp = fp = fn = 0
    ious = []
    for img, gts in gts_by_img.items():
        g = [x for x in gts if x["label"] == cls]
        pr = [x for x in preds.get(img, []) if x["label"] == cls]
        ev = evaluate(g, pr, iou_thr=thr)
        tp += ev["tp"]
        fp += ev["fp"]
        fn += ev["fn"]
        ious += [m["iou"] for m in ev["matches"]]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    return tp, fp, fn, prec, rec, mean_iou


def main():
    ap = argparse.ArgumentParser(
        description="VLM object detection on plans with stricter false-positive filtering."
    )
    ap.add_argument("--ann", required=True,
                    help="COCO annotations to evaluate. Image file_name values point to the images.")
    ap.add_argument("--valid", default=None,
                    help="Optional base folder for relative file_name values in --ann.")
    ap.add_argument("--out", default="results")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--force-label", default=None)
    ap.add_argument("--label-map", default=None)
    ap.add_argument("--prompt-template", default=None)
    ap.add_argument("--oneshot-image", default=None)
    ap.add_argument("--classes", default=None, help="Subset of classes, comma-separated")
    ap.add_argument("--max-classes", type=int, default=None,
                    help="Randomly sample N classes that have GT in the evaluated images")
    ap.add_argument("--seed", type=int, default=None,
                    help="Seed for --max-classes")
    ap.add_argument("--only-positives", action="store_true",
                    help="Evaluate only images with at least one GT of selected classes")
    ap.add_argument("--oneshot-auto", "--fewshot-auto", dest="oneshot_auto", action="store_true",
                    help="One run per class with examples chosen automatically")
    ap.add_argument("--shots", type=int, default=1,
                    help="Positive examples per class for --oneshot-auto (default 1)")
    ap.add_argument("--example-crop", action="store_true",
                    help="Use symbol crops instead of full annotated plans as positive examples")
    ap.add_argument("--contrast-classes", default=None,
                    help="With --oneshot-auto --example-crop, comma-separated confuser classes for negative crops")
    ap.add_argument("--neg-shots", type=int, default=1,
                    help="Negative crops per confuser class (default 1)")
    ap.add_argument("--negative-plan-shots", type=int, default=0,
                    help="Full-plan examples with no instance of the target class; only with --oneshot-auto "
                         "and without --example-crop")
    ap.add_argument("--no-example", action="store_true",
                    help="Run zero-shot per class (no example images)")
    ap.add_argument("--crop-pad", type=float, default=0.3,
                    help="Margin around a crop as fraction of the longer bbox side")
    ap.add_argument("--crop-size", type=int, default=336,
                    help="Side length of square reference/verifier crops in pixels")
    ap.add_argument("--nms", type=float, default=None,
                    help="Optional per-class NMS IoU threshold")
    ap.add_argument("--nms-cross-class", action="store_true",
                    help="With --nms, suppress overlapping detections across classes too")
    ap.add_argument("--report-classes", default=None,
                    help="Classes used only for metrics; prompt still uses all selected classes")
    ap.add_argument("--example-ann", default=None,
                    help="COCO file to select examples from, e.g. train annotations")
    ap.add_argument("--example-dir", default=None,
                    help="Optional base folder for relative file_name values in --example-ann")
    ap.add_argument("--min-confidence", type=float, default=None,
                    help="Drop detections below this confidence (0..1). Missing confidence is dropped.")
    ap.add_argument("--verify-candidates", action="store_true",
                    help="Run a second VLM call on each candidate crop to accept/reject it; slower")
    ap.add_argument("--verify-min-confidence", type=float, default=0.5,
                    help="Minimum verifier confidence to keep a candidate (default 0.5)")
    ap.add_argument("--llama-args", default="")
    ap.add_argument("--llama-bin", default="llama.cpp/build/bin/llama-mtmd-cli")
    ap.add_argument("--model", default=f"{ROOT}/models/Qwen3.8-27B/Qwen3.8-27B-Q4_K_M.gguf")
    ap.add_argument("--mmproj", default=f"{ROOT}/models/mmproj-F16.gguf")
    args = ap.parse_args()

    if args.shots < 1:
        sys.exit("--shots must be >= 1")
    if args.neg_shots < 1:
        sys.exit("--neg-shots must be >= 1")
    if args.negative_plan_shots < 0:
        sys.exit("--negative-plan-shots must be >= 0")
    if args.min_confidence is not None and not 0.0 <= args.min_confidence <= 1.0:
        sys.exit("--min-confidence must be between 0 and 1")
    if not 0.0 <= args.verify_min_confidence <= 1.0:
        sys.exit("--verify-min-confidence must be between 0 and 1")
    if args.oneshot_image and not args.prompt_template:
        sys.exit("--oneshot-image requires --prompt-template with two <__media__> markers")
    if args.example_crop and not args.oneshot_auto:
        sys.exit("--example-crop requires --oneshot-auto")
    if args.no_example and not args.oneshot_auto:
        sys.exit("--no-example requires --oneshot-auto")
    if args.no_example and args.example_crop:
        sys.exit("--no-example and --example-crop are mutually exclusive")
    if args.contrast_classes and not (args.oneshot_auto and args.example_crop):
        sys.exit("--contrast-classes requires --oneshot-auto and --example-crop")
    if args.negative_plan_shots and not args.oneshot_auto:
        sys.exit("--negative-plan-shots requires --oneshot-auto")
    if args.negative_plan_shots and (args.example_crop or args.no_example):
        sys.exit("--negative-plan-shots cannot be combined with --example-crop or --no-example")

    valid_dir = Path(args.valid) if args.valid else None
    ann_path = find_annotation_file(valid_dir, args.ann)
    roots = [valid_dir, ann_path.parent]
    out_dir = Path(args.out)
    preds_dir = out_dir / "preds"
    raw_dir = out_dir / "raw"
    vis_dir = out_dir / "vis"
    for d in (preds_dir, raw_dir) + ((vis_dir,) if args.vis else ()):
        d.mkdir(parents=True, exist_ok=True)

    with open(ann_path) as f:
        coco = json.load(f)

    label_map = {}
    if args.label_map:
        with open(args.label_map) as f:
            label_map = {norm_label(k): norm_label(v) for k, v in json.load(f).items()}

    # ---------- Class selection ----------
    all_names = prompt_class_names(coco)
    if args.classes:
        wanted = [norm_label(c) for c in args.classes.split(",") if c.strip()]
        normalized_names = {norm_label(n) for n in all_names}
        missing = [w for w in wanted if w not in normalized_names]
        if missing:
            sys.exit(f"classes not found in dataset: {missing}")
        names = [n for n in all_names if norm_label(n) in wanted]
    else:
        names = all_names

    if args.max_classes and args.max_classes < len(names):
        cat_name = {c["id"]: norm_label(c["name"]) for c in coco["categories"]}
        pool_images = coco["images"] if (args.only_positives or not args.limit) else coco["images"][:args.limit]
        imgs_ok = {im["id"] for im in pool_images}
        imgs_per_cls = defaultdict(set)
        for a in coco["annotations"]:
            if a["image_id"] in imgs_ok:
                imgs_per_cls[cat_name[a["category_id"]]].add(a["image_id"])
        needs_examples = args.oneshot_auto and not args.example_ann and not args.no_example
        min_imgs = (args.shots + 1) if needs_examples else 1
        pool = [n for n in names if len(imgs_per_cls[norm_label(n)]) >= min_imgs]
        if not pool:
            sys.exit("no class has enough GT images to be sampled")
        rng = random.Random(args.seed)
        names = rng.sample(pool, min(args.max_classes, len(pool)))

    classes = [norm_label(n) for n in names]
    print(f"{len(names)} classes: {', '.join(names)}\n")

    # ---------- Set used for few-shot examples ----------
    if args.example_ann:
        with open(args.example_ann) as f:
            ex_coco = json.load(f)
        ex_roots = [Path(args.example_dir) if args.example_dir else None, Path(args.example_ann).parent]
        same_set = False
    else:
        ex_coco, ex_roots, same_set = coco, roots, True

    contrast = []
    if args.contrast_classes:
        all_norm = {norm_label(x) for x in all_names}
        contrast = [norm_label(c) for c in args.contrast_classes.split(",") if c.strip()]
        bad = [c for c in contrast if c not in all_norm]
        if bad:
            sys.exit(f"--contrast-classes not found in dataset: {bad}")

    runs = []
    excluded = set()
    (out_dir / "prompts").mkdir(exist_ok=True)

    # ---------- Build inference runs ----------
    if args.oneshot_auto:
        (out_dir / "examples").mkdir(exist_ok=True)
        from grid import draw_bbox

        for n in names:
            cls = norm_label(n)

            if args.no_example:
                tpl = Path(args.prompt_template).read_text() if args.prompt_template else DEFAULT_TEMPLATE
                runs.append((slug(cls), [cls], [], build_prompt(tpl, [n])))
                print(f"zero-shot run for '{cls}' (no example image)")
                continue

            shot_imgs, shot_dets, used_images = [], [], []

            if args.example_crop:
                exs = pick_crop_examples(ex_coco, cls, args.shots)
                if not exs:
                    print(f"Warning: no example instance for '{cls}', skipping", file=sys.stderr)
                    continue
                if len(exs) < args.shots:
                    print(f"Warning: only {len(exs)} example(s) for '{cls}' (wanted {args.shots})", file=sys.stderr)
                for i, (im, box) in enumerate(exs, 1):
                    ex_img = out_dir / "examples" / f"{slug(cls)}_{i}.png"
                    make_crop(str(resolve_img(im["file_name"], ex_roots)), box, str(ex_img), args.crop_pad, args.crop_size)
                    shot_imgs.append(str(ex_img))
                    used_images.append(im)
                    print(f"crop example {i} for '{cls}': {im['file_name']} box={[round(v) for v in box]}")

                neg_labels = []
                for conf in contrast:
                    if conf == cls:
                        continue
                    negs = pick_crop_examples(ex_coco, conf, args.neg_shots)
                    if not negs:
                        print(f"Warning: no crop for confuser '{conf}'", file=sys.stderr)
                        continue
                    for j, (nim, nbox) in enumerate(negs, 1):
                        neg_img = out_dir / "examples" / f"{slug(cls)}_neg_{slug(conf)}_{j}.png"
                        make_crop(str(resolve_img(nim["file_name"], ex_roots)), nbox, str(neg_img),
                                  args.crop_pad, args.crop_size)
                        shot_imgs.append(str(neg_img))
                        neg_labels.append(conf)
                        print(f"negative crop for '{cls}': '{conf}' from {nim['file_name']} "
                              f"box={[round(v) for v in nbox]}")

                if neg_labels:
                    p = (build_prompt(CONTRAST_TEMPLATE, [n])
                         .replace("{class_name}", n)
                         .replace("{positives}", build_positive_block(len(exs)))
                         .replace("{negatives}", build_negative_block(n, neg_labels)))
                else:
                    template = Path(args.prompt_template).read_text() if args.prompt_template else (
                        CROP_ONESHOT_TEMPLATE if len(exs) == 1 else CROP_FEWSHOT_TEMPLATE
                    )
                    p = (build_prompt(template, [n])
                         .replace("{class_name}", n)
                         .replace("{examples}", build_crop_examples_block(len(exs))))
            else:
                exs = pick_examples(ex_coco, cls, args.shots)
                if not exs:
                    print(f"Warning: no example image for '{cls}', skipping", file=sys.stderr)
                    continue
                if len(exs) < args.shots:
                    print(f"Warning: only {len(exs)} example(s) for '{cls}' (wanted {args.shots})", file=sys.stderr)
                for i, (im, g) in enumerate(exs, 1):
                    dets = [
                        {"label": cls, "bbox": [round(v) for v in x["bbox"]], "confidence": 1.0}
                        for x in g
                    ]
                    ex_img = out_dir / "examples" / f"{slug(cls)}_{i}.png"
                    draw_bbox(str(resolve_img(im["file_name"], ex_roots)), dets, str(ex_img), show_grid=True)
                    shot_imgs.append(str(ex_img))
                    shot_dets.append(dets)
                    used_images.append(im)
                    print(f"positive example {i} for '{cls}': {im['file_name']} ({len(g)} boxes)")

                # Full-plan negative examples: image has no GT instance of the target class.
                if args.negative_plan_shots:
                    neg_plans = pick_negative_plan_examples(ex_coco, cls, args.negative_plan_shots)
                    if len(neg_plans) < args.negative_plan_shots:
                        print(f"Warning: only {len(neg_plans)} negative plan(s) for '{cls}' "
                              f"(wanted {args.negative_plan_shots})", file=sys.stderr)
                    for i, im in enumerate(neg_plans, 1):
                        neg_path = resolve_img(im["file_name"], ex_roots)
                        shot_imgs.append(str(neg_path))
                        shot_dets.append([])
                        used_images.append(im)
                        print(f"negative full-plan example {i} for '{cls}': {im['file_name']} (answer [])")

                if args.prompt_template:
                    template = Path(args.prompt_template).read_text()
                else:
                    template = ONESHOT_TEMPLATE if len(shot_imgs) == 1 else FEWSHOT_TEMPLATE
                p = (build_prompt(template, [n])
                     .replace("{examples}", build_examples_block(shot_dets))
                     .replace("{example_json}", json.dumps(shot_dets[0])))

            if same_set:
                bases = {base_name(im["file_name"]) for im in used_images}
                excluded |= {
                    x["file_name"] for x in coco["images"]
                    if base_name(x["file_name"]) in bases
                }

            runs.append((slug(cls), [cls], shot_imgs, p))
    else:
        template = Path(args.prompt_template).read_text() if args.prompt_template else DEFAULT_TEMPLATE
        shot_imgs = [args.oneshot_image] if args.oneshot_image else []
        runs.append(("all", classes, shot_imgs, build_prompt(template, names)))

    for tag, _, shot_imgs, p in runs:
        (out_dir / "prompts" / f"{tag}.txt").write_text(p)
        expected = len(shot_imgs) + 1
        if p.count(MEDIA) != expected:
            print(f"Warning [{tag}]: prompt has {p.count(MEDIA)} {MEDIA}, expected {expected}", file=sys.stderr)

    # ---------- Select evaluation images ----------
    images = [im for im in coco["images"] if im["file_name"] not in excluded]
    if args.only_positives:
        cat_name = {c["id"]: norm_label(c["name"]) for c in coco["categories"]}
        pos_ids = {
            a["image_id"] for a in coco["annotations"]
            if cat_name[a["category_id"]] in classes
        }
        images = [im for im in images if im["id"] in pos_ids]
        print(f"--only-positives: {len(images)} positive image(s) available")
    if args.limit:
        images = images[:args.limit]
    if excluded:
        print(f"\n{len(excluded)} example image(s) (and augmented copies) excluded from evaluation")
    if not images:
        sys.exit("no images to evaluate")

    missing_imgs = [im["file_name"] for im in images if not resolve_img(im["file_name"], roots).exists()]
    if missing_imgs:
        sys.exit(f"{len(missing_imgs)} image(s) not found, e.g. '{missing_imgs[0]}'. "
                 "Check file_name paths in the JSON or use --valid as base folder")

    # ---------- Ground truths ----------
    gts_by_img, preds_by_img = {}, {}
    for im in images:
        gts = load_coco(coco, image_id=im["id"])
        for g in gts:
            g["label"] = norm_label(g["label"])
        gts_by_img[im["file_name"]] = [g for g in gts if g["label"] in classes]
        preds_by_img[im["file_name"]] = []

    # ---------- Inference ----------
    for tag, run_classes, shot_imgs, p in runs:
        run_pred_dir = preds_dir / tag
        run_raw_dir = raw_dir / tag
        run_pred_dir.mkdir(parents=True, exist_ok=True)
        run_raw_dir.mkdir(parents=True, exist_ok=True)
        n = len(images)
        for i, im in enumerate(images, 1):
            name, stem = im["file_name"], out_stem(im["file_name"])
            img_path = resolve_img(name, roots)
            pred_file = run_pred_dir / f"{stem}.json"

            if pred_file.exists() and not args.overwrite:
                with open(pred_file) as f:
                    dets = json.load(f)
            else:
                stdout, code, stderr = run_vlm(args, img_path, p, shot_imgs)
                (run_raw_dir / f"{stem}.txt").write_text(stdout)
                items = extract_json(stdout)
                if items is None:
                    print(f"[{tag} {i}/{n}] {name}: could not parse output (exit {code})", file=sys.stderr)
                dets = clean_detections(items, run_classes, label_map, args.force_label)
                if args.oneshot_auto:
                    dets = [d for d in dets if d["label"] in run_classes]
                # Keep the unthresholded raw detections in preds/ so thresholds can be changed
                # without rerunning inference. Filtering is applied below to both cached and new output.
                with open(pred_file, "w") as f:
                    json.dump(dets, f, indent=2)

            if args.min_confidence is not None:
                dets = [
                    d for d in dets
                    if d.get("confidence") is not None
                    and d["confidence"] >= args.min_confidence
                ]

            if args.verify_candidates and dets:
                dets = verify_detections(
                    args,
                    img_path,
                    dets,
                    raw_dir=run_raw_dir,
                    stem=stem,
                )

            preds_by_img[name] += dets
            print(f"[{tag} {i}/{n}] {name}: pred={len(dets)}", flush=True)

    # ---------- Optional NMS ----------
    if args.nms is not None:
        before = sum(len(v) for v in preds_by_img.values())
        for k in preds_by_img:
            preds_by_img[k] = nms(preds_by_img[k], args.nms, args.nms_cross_class)
        after = sum(len(v) for v in preds_by_img.values())
        print(f"\nNMS (IoU {args.nms}, cross-class={args.nms_cross_class}): {before} -> {after} predictions")

    # ---------- Restrict metrics to a subset of classes ----------
    if args.report_classes:
        report_set = {norm_label(c) for c in args.report_classes.split(",") if c.strip()}
        bad = sorted(report_set - set(classes))
        if bad:
            sys.exit(f"--report-classes not among the prompted classes: {bad}")
        dropped = sum(1 for v in preds_by_img.values() for p in v if p["label"] not in report_set)
        classes = [c for c in classes if c in report_set]
        for k in preds_by_img:
            preds_by_img[k] = [p for p in preds_by_img[k] if p["label"] in report_set]
            gts_by_img[k] = [g for g in gts_by_img[k] if g["label"] in report_set]
        print(f"\n--report-classes: metrics only on {len(classes)} class(es); "
              f"{dropped} prediction(s) with other labels omitted from metrics")

    # ---------- Per-image visualization and metrics ----------
    for im in images:
        name, stem = im["file_name"], out_stem(im["file_name"])
        if args.vis:
            from grid import draw_bbox
            draw_bbox(str(resolve_img(name, roots)), preds_by_img[name], str(vis_dir / f"{stem}.png"), show_grid=True)
        ev = evaluate(gts_by_img[name], preds_by_img[name], iou_thr=args.iou)
        print(
            f"{name}: GT={len(gts_by_img[name])} pred={len(preds_by_img[name])} "
            f"TP={ev['tp']} FP={ev['fp']} FN={ev['fn']} "
            f"mean IoU={ev['mean_iou_matched']:.3f}",
            flush=True,
        )

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds_by_img, f, indent=2)

    unknown = defaultdict(int)
    for plist in preds_by_img.values():
        for p in plist:
            if p["label"] not in classes:
                unknown[p["label"]] += 1
    if unknown:
        print("\nWarning: predicted labels not in the dataset categories (ignored in mAP):")
        for k, v in sorted(unknown.items(), key=lambda kv: -kv[1]):
            print(f"  '{k}': {v}")
        print("Use --label-map or --force-label to map labels to a dataset category.")

    thresholds = [0.5 + 0.05 * k for k in range(10)]
    rows, report = [], {}
    no_gt = {}
    for cls in sorted(classes):
        n_gt = sum(1 for g in gts_by_img.values() for x in g if x["label"] == cls)
        n_pred = sum(1 for pl in preds_by_img.values() for p in pl if p["label"] == cls)
        if n_gt == 0:
            no_gt[cls] = n_pred
            continue
        tp, fp, fn, prec, rec, miou = class_counts(preds_by_img, gts_by_img, cls, args.iou)
        ap50 = average_precision(preds_by_img, gts_by_img, cls, 0.5)
        ap75 = average_precision(preds_by_img, gts_by_img, cls, 0.75)
        aps = [average_precision(preds_by_img, gts_by_img, cls, t) for t in thresholds]
        ap_coco = sum(aps) / len(aps)
        rows.append((cls, n_gt, n_pred, tp, fp, fn, prec, rec, miou, ap50, ap75, ap_coco))
        report[cls] = {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": prec,
            "recall": rec,
            "mean_iou": miou,
            "AP50": ap50,
            "AP75": ap75,
            "AP50_95": ap_coco,
        }

    print(f"\nPer-class results (TP/FP/FN/P/R/IoU at IoU >= {args.iou})")
    header = (
        f"{'class':<34}{'GT':>5}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}"
        f"{'P':>7}{'R':>7}{'mIoU':>7}{'AP50':>8}{'AP75':>8}{'AP50:95':>9}"
    )
    print(header)
    print("-" * len(header))
    for cls, n_gt, n_pred, tp, fp, fn, prec, rec, miou, a50, a75, ac in rows:
        print(
            f"{cls[:33]:<34}{n_gt:>5}{n_pred:>6}{tp:>5}{fp:>5}{fn:>5}"
            f"{prec:>7.2f}{rec:>7.2f}{miou:>7.2f}{a50:>8.3f}{a75:>8.3f}{ac:>9.3f}"
        )
    if rows:
        k = len(rows)
        m = lambda i: sum(r[i] for r in rows) / k
        print("-" * len(header))
        print(
            f"{'mean / total':<34}{sum(r[1] for r in rows):>5}{sum(r[2] for r in rows):>6}"
            f"{sum(r[3] for r in rows):>5}{sum(r[4] for r in rows):>5}{sum(r[5] for r in rows):>5}"
            f"{m(6):>7.2f}{m(7):>7.2f}{m(8):>7.2f}{m(9):>8.3f}{m(10):>8.3f}{m(11):>9.3f}"
        )
        report["mAP"] = {"AP50": m(9), "AP75": m(10), "AP50_95": m(11)}
    else:
        print("No selected class has GT in the evaluated images.")

    if no_gt:
        print("\nClasses with no GT in the evaluated images (excluded from mAP, every prediction is a FP):")
        for cls, n_pred in no_gt.items():
            print(f"{cls[:33]:<34}  GT=0  pred={n_pred} (all FP, metrics undefined)")
        print(f"FP on classes with no GT: {sum(no_gt.values())}")
        report["no_gt"] = no_gt

    with open(out_dir / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt", "pred", "tp", "fp", "fn", "precision", "recall",
                    "mean_iou", "ap50", "ap75", "ap50_95"])
        for r in rows:
            w.writerow([r[0]] + [round(v, 4) if isinstance(v, float) else v for v in r[1:]])

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()