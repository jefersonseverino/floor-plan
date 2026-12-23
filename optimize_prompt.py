#!/usr/bin/env python3
"""Otimiza o prompt de detecção de UMA classe usando imagens de exemplo (sem few-shot).

Em vez de mandar os crops de exemplo junto com cada chamada de detecção, usamos os crops
só para ESCREVER texto: o VLM descreve a classe e a descrição entra no prompt de detecção
(que passa a ser só texto + a planta/tile). Depois a descrição é refinada olhando os erros
(falsos positivos e objetos perdidos) num conjunto de otimização (train).

Fluxo:
  0. baseline: prompt zero-shot só com o nome da classe
  1. describe: grade de crops positivos -> VLM escreve a descrição visual da classe
  2..N. refine: crops positivos + FPs + FNs do melhor prompt -> VLM reescreve a descrição
  Cada prompt é avaliado (AP50 / P / R) no conjunto de otimização; o melhor é
  reavaliado no conjunto final (--ann, normalmente valid) e comparado com o baseline.

Exemplo:
    python optimize_prompt.py \
        --base-module detect_vlm \
        --ann PID2Graph/Complete/pid_valid_coco.json \
        --example-ann PID2Graph/Complete/pid_train_coco.json \
        --cls instrumentation \
        --server-url http://localhost:8080 --workers 4 --no-think \
        --tiles 3 --out opt_instrumentation
"""
import argparse
import csv
import hashlib
import importlib
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

B = None  # módulo base (script de detecção), carregado em main()

DESCRIBE_TEMPLATE = """The image is a grid of {n} numbered close-up crops of symbols from architectural or industrial plans. All of them are instances of the same class, called "{class_name}": <__media__>

Write a visual description of this class that would let someone find these symbols in a large plan without seeing these crops. Cover: the outer shape(s) and their variants, internal lines or dividers, the text layout (what is written where, letters vs digits), line thickness, how the symbol connects to nearby lines, and anything that stays constant across the crops. Also say what is NOT part of the symbol (for example the pipe/line that crosses it, or the background).
Do not describe the background colour or the image quality. Do not refer to crop numbers. Use at most 120 words, plain text, no lists, no markdown. Return only the description."""

REFINE_HEAD = """You are improving the description used to detect the symbol class "{class_name}" in architectural or industrial plans.

Current description:
{description}

"""
REFINE_POS = """Correct examples of the class (numbered crops): <__media__>

"""
REFINE_FP = """FALSE POSITIVES: crops that the detector reported as "{class_name}" but that are NOT annotated as this class: <__media__>

"""
REFINE_FN = """MISSED OBJECTS: crops of annotated "{class_name}" objects that the detector did not find: <__media__>

"""
REFINE_TAIL = """Rewrite the description so that a detector finds the missed objects and avoids the false positives. Keep what already works. Say explicitly what distinguishes the class from the false positives. Use at most 150 words, plain text, no lists, no markdown. Return only the new description."""

DETECT_DESC_TEMPLATE = """Now analyze this plan: <__media__>
Find the objects in this plan that belong to the following class, if any are present:
{classes}

How to recognise this class:
{description}

Return all bounding boxes in a list in exactly the following format: [{"label": "class name", "bbox": [x1, y1, x2, y2], "confidence": c}, ...]
The label of each object must be exactly the class name listed above.
Coordinates must be integers from 0 to 1000, where (0,0) is the top-left corner and (1000,1000) is the bottom-right corner.
Only report an object if you are sure it matches the description. Do not report similar-looking symbols. A missed object is better than a wrong one.
If no object of this class is clearly present, return exactly [] (an empty array). An empty array is a valid and expected answer.
Use a low confidence (below 0.5) when you are unsure.
Return JSON only, without ```json ``` marks, ONLY THE JSON, inside an array []."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def gts_for(coco, im, cls):
    return [{"label": cls, "bbox": x["bbox"]}
            for x in B.load_coco(coco, image_id=im["id"])
            if B.norm_label(x["label"]) == cls]


def select_images(coco, cls, n_pos, n_neg, rng, exclude_bases):
    pos, neg, seen = [], [], set(exclude_bases)
    imgs = list(coco["images"])
    rng.shuffle(imgs)
    for im in imgs:
        b = B.base_name(im["file_name"])
        if b in seen:
            continue
        has = bool(gts_for(coco, im, cls))
        if has and len(pos) < n_pos:
            pos.append(im)
            seen.add(b)
        elif not has and len(neg) < n_neg:
            neg.append(im)
            seen.add(b)
    return pos + neg


def pick_positive_crops(coco, cls, k):
    """Crops (image dict, box) spread over bbox area, one per base image."""
    return B.pick_crop_examples(coco, cls, k)


def build_grid(args, items, roots, out_path, tmp, tag):
    """items: list of (image_path, box[0..1000]) -> numbered grid image. Returns path or None."""
    paths = []
    for i, (img_path, box) in enumerate(items):
        p = Path(tmp) / f"{tag}_{i}.png"
        try:
            B.make_crop(str(img_path), box, str(p), args.crop_pad, args.cell)
            paths.append(str(p))
        except Exception as exc:
            print(f"Warning: crop failed ({exc})", file=sys.stderr)
    if not paths:
        return None
    B.make_grid(paths, str(out_path), args.cell, cols=args.cols)
    return str(out_path)


def ask_text(args, query_img, prompt, shots=(), max_tokens=700):
    out, code, err = B.run_vlm(args, query_img, prompt, list(shots), no_think=True, max_tokens=max_tokens)
    if "</think>" in out:
        out = out.split("</think>", 1)[1]
    out = out.strip().strip("`").strip()
    if not out:
        print(f"Warning: empty answer from VLM (exit {code}) {err[:120]}", file=sys.stderr)
    return out


def match_errors(gts, preds, thr):
    used, fp = set(), []
    for p in sorted(preds, key=lambda d: -(d.get("confidence") or 0.0)):
        best, bj = 0.0, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = B.iou(p["bbox"], g["bbox"])
            if v > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj)
        else:
            fp.append(p["bbox"])
    fn = [g["bbox"] for j, g in enumerate(gts) if j not in used]
    return fp, fn


def detect(args, img_path, prompt, cls, pred_dir, raw_dir, stem, name):
    if args.tiles > 1:
        return B.detect_tiled(args, img_path, prompt, [], [cls], {}, pred_dir, raw_dir, stem, "opt", name)
    f = pred_dir / f"{stem}.json"
    if f.exists() and not args.overwrite:
        return json.loads(f.read_text())
    stdout, code, stderr = B.run_vlm(args, img_path, prompt, [])
    (raw_dir / f"{stem}.txt").write_text(stdout)
    items = B.extract_json(stdout)
    if items is None:
        print(f"{name}: could not parse output (exit {code}) {stderr[:120]}", file=sys.stderr)
    dets = B.clean_detections(items, [cls], {}, None)
    f.write_text(json.dumps(dets, indent=2))
    return dets


def evaluate_prompt(args, prompt, cls, images, coco, roots, out_dir, label):
    pid = hashlib.md5(prompt.encode()).hexdigest()[:8]
    run_dir = out_dir / "runs" / pid
    pred_dir, raw_dir = run_dir / "preds", run_dir / "raw"
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt)

    preds, gts = {}, {}
    for i, im in enumerate(images, 1):
        name, stem = im["file_name"], B.out_stem(im["file_name"])
        dets = detect(args, B.resolve_img(name, roots), prompt, cls, pred_dir, raw_dir, stem, name)
        if args.min_confidence is not None:
            dets = [d for d in dets if d.get("confidence") is not None and d["confidence"] >= args.min_confidence]
        preds[name] = dets
        gts[name] = gts_for(coco, im, cls)
        print(f"  [{label} {pid} {i}/{len(images)}] {name}: GT={len(gts[name])} pred={len(dets)}", flush=True)

    n_gt = sum(len(v) for v in gts.values())
    ap50 = B.average_precision(preds, gts, cls, 0.5) if n_gt else None
    tp, fp, fn, prec, rec, miou = B.class_counts(preds, gts, cls, args.iou)
    n_neg_fp = sum(len(preds[k]) for k in preds if not gts[k])
    return {"pid": pid, "ap50": ap50 or 0.0, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "mean_iou": miou,
            "fp_on_negative_images": n_neg_fp, "preds": preds, "gts": gts}


def fmt(r):
    return (f"AP50={r['ap50']:.3f} P={r['precision']:.2f} R={r['recall']:.2f} "
            f"TP={r['tp']} FP={r['fp']} FN={r['fn']} FP_neg_imgs={r['fp_on_negative_images']}")


def collect_errors(result, images, roots, rng, k, thr):
    fp_items, fn_items = [], []
    for im in images:
        name = im["file_name"]
        path = B.resolve_img(name, roots)
        fp, fn = match_errors(result["gts"][name], result["preds"][name], thr)
        fp_items += [(path, b) for b in fp]
        fn_items += [(path, b) for b in fn]
    rng.shuffle(fp_items)
    rng.shuffle(fn_items)
    return fp_items[:k], fn_items[:k]


def refine_description(args, name, description, pos_grid, fp_grid, fn_grid):
    prompt = REFINE_HEAD.replace("{class_name}", name).replace("{description}", description)
    imgs = [pos_grid]
    prompt += REFINE_POS
    if fp_grid:
        prompt += REFINE_FP.replace("{class_name}", name)
        imgs.append(fp_grid)
    if fn_grid:
        prompt += REFINE_FN.replace("{class_name}", name)
        imgs.append(fn_grid)
    prompt += REFINE_TAIL
    return ask_text(args, imgs[-1], prompt, shots=imgs[:-1])


def make_detect_prompt(name, description):
    return B.build_prompt(DETECT_DESC_TEMPLATE, [name]).replace("{description}", description)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Optimise the detection prompt of one class from example crops.")
    ap.add_argument("--base-module", default="detect_vlm",
                    help="Nome do módulo (sem .py) do script de detecção na mesma pasta (default detect_vlm)")
    ap.add_argument("--ann", required=True, help="COCO do conjunto FINAL de avaliação (ex.: valid)")
    ap.add_argument("--valid", default=None, help="Pasta base para file_name relativos de --ann")
    ap.add_argument("--example-ann", required=True,
                    help="COCO de onde saem os crops de exemplo e o conjunto de otimização (ex.: train)")
    ap.add_argument("--example-dir", default=None)
    ap.add_argument("--cls", required=True, help="Classe a otimizar, ex.: instrumentation")
    ap.add_argument("--out", default="opt_prompt")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--min-confidence", type=float, default=None)

    ap.add_argument("--n-examples", type=int, default=12, help="Crops positivos na grade de descrição")
    ap.add_argument("--n-errors", type=int, default=8, help="Crops de FP e de FN por rodada de refinamento")
    ap.add_argument("--iterations", type=int, default=3, help="Rodadas de refinamento depois do describe")
    ap.add_argument("--opt-images", type=int, default=15, help="Plantas positivas no conjunto de otimização")
    ap.add_argument("--opt-negatives", type=int, default=3, help="Plantas sem a classe no conjunto de otimização")
    ap.add_argument("--final-images", type=int, default=30, help="Plantas positivas no conjunto final (0 = todas)")
    ap.add_argument("--final-negatives", type=int, default=5)
    ap.add_argument("--cell", type=int, default=224)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--crop-pad", type=float, default=0.3)

    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--tile-overlap", type=float, default=0.2)
    ap.add_argument("--tile-edge-margin", type=float, default=15.0)
    ap.add_argument("--tile-nms", type=float, default=0.5)
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--llama-args", default="")
    ap.add_argument("--llama-bin", default="llama.cpp/build/bin/llama-mtmd-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mmproj", default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, ".")
    global B
    B = importlib.import_module(args.base_module)
    args.model = args.model or f"{B.ROOT}/models/Qwen3.8-27B/Qwen3.8-27B-Q4_K_M.gguf"
    args.mmproj = args.mmproj or f"{B.ROOT}/models/mmproj-F16.gguf"
    args.force_label = None
    if args.workers > 1 and not args.server_url:
        sys.exit("--workers > 1 requires --server-url")

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    ann_path = B.find_annotation_file(Path(args.valid) if args.valid else None, args.ann)
    roots = [Path(args.valid) if args.valid else None, ann_path.parent]
    ex_roots = [Path(args.example_dir) if args.example_dir else None, Path(args.example_ann).parent]
    coco = json.loads(ann_path.read_text())
    ex_coco = json.loads(Path(args.example_ann).read_text())

    cls = B.norm_label(args.cls)
    cat_names = {B.norm_label(c["name"]): c["name"] for c in ex_coco["categories"]}
    if cls not in cat_names:
        sys.exit(f"class '{cls}' not found in --example-ann")
    name = cat_names[cls]

    # ----- conjuntos -----
    crops = pick_positive_crops(ex_coco, cls, args.n_examples)
    if not crops:
        sys.exit("no example instance found")
    example_bases = {B.base_name(im["file_name"]) for im, _ in crops}
    opt_images = select_images(ex_coco, cls, args.opt_images, args.opt_negatives, rng, example_bases)
    final_images = select_images(coco, cls, args.final_images or 10**9, args.final_negatives, rng, set())
    print(f"classe '{name}': {len(crops)} crops de exemplo | otimização: {len(opt_images)} plantas "
          f"| final: {len(final_images)} plantas\n")

    history, best = [], None

    with tempfile.TemporaryDirectory(prefix="opt_prompt_") as tmp:
        pos_items = [(B.resolve_img(im["file_name"], ex_roots), box) for im, box in crops]
        pos_grid = build_grid(args, pos_items, ex_roots, out_dir / "positives_grid.png", tmp, "pos")

        # ----- 0. baseline -----
        baseline_prompt = B.build_prompt(B.DEFAULT_TEMPLATE, [name])
        print("== baseline (zero-shot, sem descrição)")
        r0 = evaluate_prompt(args, baseline_prompt, cls, opt_images, ex_coco, ex_roots, out_dir, "opt")
        print("  ->", fmt(r0), "\n")
        history.append({"step": "baseline", "description": "", **{k: v for k, v in r0.items() if k not in ("preds", "gts")}})
        best = {"result": r0, "prompt": baseline_prompt, "description": ""}

        # ----- 1. describe -----
        print("== describe")
        dprompt = (DESCRIBE_TEMPLATE.replace("{n}", str(len(pos_items)))
                   .replace("{class_name}", name))
        desc = ask_text(args, pos_grid, dprompt)
        if not desc:
            sys.exit("VLM returned no description")
        print("descrição:\n", desc, "\n")
        (out_dir / "description_v1.txt").write_text(desc)
        p1 = make_detect_prompt(name, desc)
        r1 = evaluate_prompt(args, p1, cls, opt_images, ex_coco, ex_roots, out_dir, "opt")
        print("  ->", fmt(r1), "\n")
        history.append({"step": "describe", "description": desc, **{k: v for k, v in r1.items() if k not in ("preds", "gts")}})
        if r1["ap50"] > best["result"]["ap50"]:
            best = {"result": r1, "prompt": p1, "description": desc}

        # ----- 2..N. refine -----
        for it in range(1, args.iterations + 1):
            if not best["description"]:
                break
            print(f"== refine {it}/{args.iterations} (partindo do melhor: AP50={best['result']['ap50']:.3f})")
            fp_items, fn_items = collect_errors(best["result"], opt_images, ex_roots, rng, args.n_errors, args.iou)
            print(f"  erros amostrados: {len(fp_items)} FP, {len(fn_items)} FN")
            fp_grid = build_grid(args, fp_items, ex_roots, Path(tmp) / f"fp_{it}.png", tmp, f"fp{it}") if fp_items else None
            fn_grid = build_grid(args, fn_items, ex_roots, Path(tmp) / f"fn_{it}.png", tmp, f"fn{it}") if fn_items else None
            if fp_grid:
                shutil.copy(fp_grid, out_dir / f"fp_grid_{it}.png")
                fp_grid = str(out_dir / f"fp_grid_{it}.png")
            if fn_grid:
                shutil.copy(fn_grid, out_dir / f"fn_grid_{it}.png")
                fn_grid = str(out_dir / f"fn_grid_{it}.png")
            if not fp_grid and not fn_grid:
                print("  sem erros para analisar; parando")
                break
            new_desc = refine_description(args, name, best["description"], pos_grid, fp_grid, fn_grid)
            if not new_desc:
                continue
            print("nova descrição:\n", new_desc, "\n")
            (out_dir / f"description_v{it + 1}.txt").write_text(new_desc)
            pn = make_detect_prompt(name, new_desc)
            rn = evaluate_prompt(args, pn, cls, opt_images, ex_coco, ex_roots, out_dir, "opt")
            print("  ->", fmt(rn), "\n")
            history.append({"step": f"refine_{it}", "description": new_desc, **{k: v for k, v in rn.items() if k not in ("preds", "gts")}})
            if rn["ap50"] > best["result"]["ap50"]:
                best = {"result": rn, "prompt": pn, "description": new_desc}
                print("  * novo melhor prompt\n")

    (out_dir / "best_prompt.txt").write_text(best["prompt"])
    (out_dir / "best_description.txt").write_text(best["description"])
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "pid", "ap50", "precision", "recall", "tp", "fp", "fn", "fp_on_negative_images"])
        for h in history:
            w.writerow([h["step"], h["pid"], round(h["ap50"], 4), round(h["precision"], 4),
                        round(h["recall"], 4), h["tp"], h["fp"], h["fn"], h["fp_on_negative_images"]])

    # ----- avaliação final (conjunto --ann), baseline vs melhor -----
    print("== avaliação final (conjunto --ann)")
    fb = evaluate_prompt(args, baseline_prompt, cls, final_images, coco, roots, out_dir, "final-base")
    if best["description"]:
        fo = evaluate_prompt(args, best["prompt"], cls, final_images, coco, roots, out_dir, "final-best")
    else:
        fo = fb
    print("\nbaseline :", fmt(fb))
    print("otimizado:", fmt(fo))
    (out_dir / "final_metrics.json").write_text(json.dumps({
        "baseline": {k: v for k, v in fb.items() if k not in ("preds", "gts")},
        "optimized": {k: v for k, v in fo.items() if k not in ("preds", "gts")},
        "description": best["description"],
    }, indent=2))
    print(f"\nMelhor prompt salvo em {out_dir / 'best_prompt.txt'}")


if __name__ == "__main__":
    main()