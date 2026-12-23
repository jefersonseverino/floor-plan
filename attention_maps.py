import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import eval_fewshot_pid as E

try:
    from eval_iou import load_coco
except ImportError:
    load_coco = E.load_coco

Image.MAX_IMAGE_PIXELS = None

QUESTION = 'Is there at least one "{cls}" symbol in this image? Answer Yes or No.'
GENERIC = "Write a general description of the image."
STOP = {"the", "and", "with", "that", "this", "are", "for", "from", "its", "has", "have", "into", "which", "can",
        "may", "any", "one", "two", "each", "other", "symbol", "symbols", "looks", "like", "what", "not", "but"}

_CFG = {"q": None, "layers": None, "img": None, "sink_tau": None}   # img = posições dos tokens de imagem
_STORE = []                           # (camada, tensor [n_queries, n_keys]) por camada do LLM
_SINKS = {}                           # camada -> máscara booleana [n_img]: token de imagem é sink?


def _sink_hook(module, args, kwargs):
    """Visual attention sink (Kang et al., ICLR 2025): tokens-sink têm ativação MASSIVA em poucas dimensões do
    hidden state (fluxo residual que entra na camada). As dimensões são achadas no primeiro token do prompt, que é
    o sink clássico dos modelos de linguagem; um token de imagem é sink se, nessas dimensões, |h| / RMS(h) >= tau."""
    li = getattr(getattr(module, "self_attn", None), "layer_idx", None)
    if _CFG["sink_tau"] is None or _CFG["img"] is None or (_CFG["layers"] is not None and li not in _CFG["layers"]):
        return
    h = kwargs.get("hidden_states", args[0] if args else None)
    if h is None or h.shape[1] < 2:
        return
    h = h[0].float()                                            # [tokens, dim]
    rel = h.abs() / h.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    dims = (rel[0] >= _CFG["sink_tau"]).nonzero().flatten()    # dimensões massivas do primeiro token
    if len(dims) == 0:
        _SINKS[li] = torch.zeros(len(_CFG["img"]), dtype=torch.bool)
        return
    img = _CFG["img"].to(h.device)
    _SINKS[li] = (rel[img][:, dims].max(-1).values >= _CFG["sink_tau"]).cpu()


def _rows_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """SDPA normal para a saída + cálculo à parte só das linhas de atenção pedidas (com máscara causal)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    out, _ = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    li = getattr(module, "layer_idx", None)
    if getattr(module, "is_causal", False) and query.shape[2] > 1 and \
            (_CFG["layers"] is None or li in _CFG["layers"]):
        qpos = _CFG["q"] if _CFG["q"] is not None else torch.tensor([query.shape[2] - 1])
        qpos = qpos.to(query.device)
        nh, groups = query.shape[1], query.shape[1] // key.shape[1]   # grouped-query attention
        sc = scaling if scaling is not None else query.shape[-1] ** -0.5
        kidx = torch.arange(key.shape[2], device=query.device)
        img = _CFG["img"].to(query.device)
        acc = None
        for h0 in range(0, nh, 4):   # 4 cabeças por vez: menos memória de GPU
            hs = torch.arange(h0, min(nh, h0 + 4), device=query.device)
            s = (query[:, hs][:, :, qpos].float() @ key[:, hs // groups].float().transpose(-1, -2)) * sc
            s = s.masked_fill(kidx[None, None, None, :] > qpos[None, None, :, None], float("-inf"))   # causal
            p = s.softmax(-1)[0].sum(0)[:, img]   # soma das cabeças do bloco, só colunas de imagem, float32
            acc = p if acc is None else acc + p
            del s
        _STORE.append((li, (acc / nh).cpu()))
    return out, None


class AttentionReader:
    def __init__(self, model_id, layers):
        from transformers import AutoProcessor, AttentionInterface
        try:
            from transformers import AutoModelForImageTextToText as Auto
        except ImportError:
            from transformers import AutoModelForVision2Seq as Auto
        AttentionInterface.register("rows", _rows_attention)
        _CFG["layers"] = layers
        self.proc = AutoProcessor.from_pretrained(model_id)
        ip = self.proc.image_processor   # sem limite de pixels: o processador não reduz a imagem sozinho
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = 10 ** 9
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size["longest_edge"] = 10 ** 9
        self.model = Auto.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto",
                                          attn_implementation="rows")
        self.model.eval()
        for n, m in self.model.named_modules():   # camadas do LLM (têm self_attn; o encoder visual fica de fora)
            if hasattr(m, "self_attn") and "visual" not in n:
                m.register_forward_pre_hook(_sink_hook, with_kwargs=True)
        cfg = self.model.config
        self.image_token = getattr(cfg, "image_token_id", None) or \
            self.proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vcfg = getattr(cfg, "vision_config", None)
        self.merge = getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2
        self._told = False

    @torch.no_grad()
    def __call__(self, image, before, after, cross=None):
        """Sem cross: [camadas, gh, gw] do último token. Com cross (texto posto entre a imagem e `after`):
        ([camadas, n_tokens, gh, gw], lista dos tokens) para cada token desse texto."""
        content = ([{"type": "text", "text": before}] if before else []) + [{"type": "image"}] + \
                  ([{"type": "text", "text": cross}] if cross else []) + [{"type": "text", "text": after}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
        t0 = time.perf_counter()
        inputs = self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        t_prep = time.perf_counter() - t0
        ids = inputs["input_ids"][0].cpu()
        pos = (ids == self.image_token).nonzero().flatten()
        _, gh, gw = inputs["image_grid_thw"][0].tolist()
        gh, gw = gh // self.merge, gw // self.merge
        if len(pos) != gh * gw:
            sys.exit(f"tokens de imagem ({len(pos)}) != grade {gh}x{gw}: versão do modelo/processador inesperada")
        if not self._told:
            print(f"  imagem {image.size[0]}x{image.size[1]} px -> grade {gw}x{gh} ({len(pos)} tokens de imagem)")
            self._told = True
        _CFG["q"], words = None, None
        if cross:   # posições dos tokens do texto `cross`, logo depois da imagem
            sub = self.proc.tokenizer(cross, add_special_tokens=False)["input_ids"][1:-1]   # sem as bordas
            start, seq = int(pos[-1]) + 1, ids.tolist()
            j = next((i for i in range(start, len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), None)
            if j is None:
                sys.exit("não achei os tokens da descrição no prompt")
            _CFG["q"] = torch.arange(j, j + len(sub))
            words = [self.proc.tokenizer.decode([t]) for t in sub]
        n_q = 1 if _CFG["q"] is None else len(_CFG["q"])
        print(f"      entrada: {len(ids)} tokens ({len(pos)} de imagem em grade {gw}x{gh}, {len(ids) - len(pos)} de texto); "
              f"atenção calculada para {n_q} token(s) de consulta", flush=True)
        _STORE.clear()
        _SINKS.clear()
        _CFG["img"] = pos
        t0 = time.perf_counter()
        self.model(**inputs, use_cache=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_fwd = time.perf_counter() - t0
        _CFG["q"] = None
        mem = f", pico de memória GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if torch.cuda.is_available() else ""
        print(f"      pré-processamento {t_prep:.1f}s, passada do modelo {t_fwd:.1f}s, "
              f"{len(_STORE)} camada(s) registrada(s){mem}", flush=True)
        if not _STORE:
            sys.exit("nenhuma atenção registrada: o transformers não usou attn_implementation='rows'")
        att = np.stack([a.numpy() for _, a in _STORE])   # [camadas, nq, n_img]
        att = att.reshape(att.shape[0], att.shape[1], gh, gw)
        bad = [li for (li, _), x in zip(_STORE, att) if not np.isfinite(x).all()]
        if bad:
            print(f"      AVISO: atenção inválida (NaN/inf) nas camadas {bad}; elas ficam fora da média", flush=True)
            for i, ((li, _), x) in enumerate(zip(_STORE, att)):
                if li in bad:
                    att[i] = np.nan
        if _CFG["sink_tau"] is not None:   # máscara de sinks alinhada com as camadas de _STORE
            self.sinks = np.stack([(_SINKS[li].numpy() if li in _SINKS else np.zeros(len(pos), bool)).reshape(gh, gw)
                                   for li, _ in _STORE])
            print(f"      sinks (ativação massiva, tau={_CFG['sink_tau']}): "
                  + ", ".join(f"camada {li}: {int(m.sum())}" for (li, _), m in zip(_STORE, self.sinks))
                  + f" de {len(pos)} tokens de imagem", flush=True)
        return (att, words) if cross else att[:, 0]


def description_map(reader, image, cls, desc, topk=10):
    """Mapa da descrição (modo xdesc) para uma imagem: média dos mapas dos --topk tokens da descrição que mais
    olham para a imagem, média das camadas do reader, normalizado pela média.
    Devolve [gh, gw] (cada célula cobre image.size / grade px)."""
    question = QUESTION.replace("{cls}", cls)
    per_tok, words = reader(image, "", question, cross=f'\nWhat a "{cls}" symbol looks like: {desc}\n')
    mass = np.nanmean(per_tok.sum(axis=(2, 3)), axis=0)
    ok = [i for i, w in enumerate(words)
          if len(w.strip()) >= 3 and w.strip().isalpha() and w.strip().lower() not in STOP]
    top = sorted(ok, key=lambda i: -mass[i])[:topk]
    sel = per_tok[:, top]
    att = (sel / np.maximum(sel.sum(axis=(2, 3), keepdims=True), 1e-12)).mean(1)   # [camadas, gh, gw]
    m = np.nanmean(att, axis=0)
    return m / max(float(np.nanmean(m)), 1e-12)


def parse_layers(s):
    if not s or s == "all":
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def quadrants(r, overlap):
    x0, y0, x1, y1 = r
    w, h = (x1 - x0) / 2, (y1 - y0) / 2
    ox, oy = w * overlap, h * overlap
    return [(int(max(x0, x0 + j * w - ox)), int(max(y0, y0 + i * h - oy)),
             int(min(x1, x0 + (j + 1) * w + ox)), int(min(y1, y0 + (i + 1) * h + oy)))
            for i in range(2) for j in range(2)]


def regions_at(W, H, depth, overlap):
    rs = [(0, 0, W, H)]
    for _ in range(depth):
        rs = [c for r in rs for c in quadrants(r, overlap)]
    return rs


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--valid", default=None)
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--image", default=None, help="Só esta planta (file_name do COCO ou o final dele)")
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-width", type=float, default=1.0)
    ap.add_argument("--desc", default=None, help="descriptions.json (modos desc e xdesc)")
    ap.add_argument("--modes", default="name,desc,xdesc", help="Quais modos rodar (name, desc, xdesc)")
    ap.add_argument("--topk", type=int, default=10, help="xdesc: quantos tokens da descrição entram no mapa")
    ap.add_argument("--layers", default="all", help="Camadas usadas, ex.: '20-26' ou '21,23,26' (padrão: todas)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--map-side", type=int, default=1536,
                    help="Lado maior (px) da planta na passada única (0 = planta inteira, sem redução)")
    ap.add_argument("--rel", choices=["ratio", "none"], default="none",
                    help="ratio = divide pelo mapa de uma pergunta genérica (com piso = mediana); none = mapa bruto")
    ap.add_argument("--sink-tau", type=float, default=None,
                    help="Remove do mapa os tokens-sink (Kang et al., ICLR 2025): ativação massiva no hidden state, "
                         "|h|/RMS(h) >= este valor nas dimensões massivas do primeiro token (ex.: 20). Padrão: desligado")
    ap.add_argument("--border", type=int, default=0,
                    help="Zera o mapa nas N primeiras/últimas linhas e colunas de tokens (moldura do desenho, artefatos de borda)")
    ap.add_argument("--depth", type=int, default=3, help="Profundidade das regiões avaliadas")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--agg", choices=["max", "mean"], default="max", help="Score da região a partir do mapa")
    ap.add_argument("--out", default="results/attention")
    ap.add_argument("--vis", action="store_true", help="Salva o mapa sobre a planta")
    a = ap.parse_args()

    out, kw = Path(a.out), a.keep_width
    out.mkdir(parents=True, exist_ok=True)
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()} if a.desc else {}
    modes = [m.strip() for m in a.modes.split(",") if m.strip() and (m.strip() == "name" or descs)]

    coco = json.load(open(a.ann))
    roots = [Path(a.valid) if a.valid else None, Path(a.ann).parent]
    cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
    cls_of_img = defaultdict(set)
    for x in coco["annotations"]:
        cls_of_img[x["image_id"]].add(cat[x["category_id"]])
    if a.image:
        match = [im for im in coco["images"] if im["file_name"] == a.image] or \
                [im for im in coco["images"] if im["file_name"].endswith(a.image)]
        if len(match) != 1:
            sys.exit(f"--image '{a.image}' corresponde a {len(match)} planta(s)")
        units = [(match[0], c) for c in classes if c in cls_of_img[match[0]["id"]]]
    else:
        pool = list(coco["images"])
        random.Random(a.seed).shuffle(pool)
        units = [(im, c) for c in classes for im in [im for im in pool if c in cls_of_img[im["id"]]][:a.per_class]]

    t_load = time.perf_counter()
    print(f"carregando {a.model} ...", flush=True)
    _CFG["sink_tau"] = a.sink_tau
    reader = AttentionReader(a.model, parse_layers(a.layers))
    print(f"modelo carregado em {time.perf_counter() - t_load:.0f}s", flush=True)
    n_modes = lambda c: sum(1 for m in modes if m == "name" or descs.get(c))
    total = sum(n_modes(c) for _, c in units) + (len({im["id"] for im, _ in units}) if a.rel == "ratio" else 0)
    done, t_start = 0, time.perf_counter()
    print(f"{len(units)} par(es) (planta, classe), modos {modes}: {total} passada(s) do modelo no total\n", flush=True)

    def fmt(sec):
        sec = int(round(sec))
        return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"

    def step(label):
        nonlocal done
        done += 1
        print(f"  [{done}/{total}] {label}", flush=True)

    def tick():
        el = time.perf_counter() - t_start
        print(f"      decorrido {fmt(el)}, média {el / done:.1f}s por passada, falta ~{fmt(el / done * (total - done))}",
              flush=True)
    rows, generic_cache = [], {}   # rows: (cls, mode, camada ou -1 = média, score, tem_objeto)
    for im, cls in units:
        name, stem = im["file_name"], E.out_stem(im["file_name"])
        path = E.resolve_img(name, roots)
        if kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        small = plan.copy()
        if a.map_side > 0:
            small.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
        gt = [x["bbox"] for x in load_coco(coco, image_id=im["id"]) if E.norm_label(x["label"]) == cls]
        centres = [((b[0] + b[2]) / 2 / kw / 1000 * W, (b[1] + b[3]) / 2 / 1000 * H) for b in gt
                   if (b[0] + b[2]) / 2 <= kw * 1000]
        regions = regions_at(W, H, a.depth, a.overlap)
        has = [any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for cx, cy in centres) for r in regions]
        question = QUESTION.replace("{cls}", cls)
        print(f"[{cls}] {name}: planta {W}x{H} px, {len(centres)} objeto(s) da classe; "
              f"{sum(has)} de {len(regions)} regiões (profundidade {a.depth}) com objeto", flush=True)

        for mode in modes:
            d = descs.get(cls)
            if mode != "name" and not d:
                continue
            step(f"{cls} | {name} | modo {mode}: "
                 + {"name": "atenção do último token, prompt [imagem][pergunta]",
                    "desc": "atenção do último token, prompt [descrição][imagem][pergunta]",
                    "xdesc": "atenção de cada token da descrição, prompt [imagem][descrição][pergunta]"}[mode])
            if mode == "name":
                att = reader(small, "", question)
            elif mode == "desc":
                att = reader(small, f'What a "{cls}" symbol looks like: {d}\n\n', question)
            else:   # xdesc: cada token da descrição olha para a imagem; ficam os que mais olham
                per_tok, words = reader(small, "", question, cross=f'\nWhat a "{cls}" symbol looks like: {d}\n')
                mass = np.nanmean(per_tok.sum(axis=(2, 3)), axis=0)          # atenção total na imagem, por token
                ok = [i for i, w in enumerate(words)
                      if len(w.strip()) >= 3 and w.strip().isalpha() and w.strip().lower() not in STOP]
                top = sorted(ok, key=lambda i: -mass[i])[:a.topk]
                print(f"  [{cls}] tokens que mais olham para a imagem: "
                      + ", ".join(f"{words[i].strip()} ({mass[i]:.2f})" for i in top), flush=True)
                sel = per_tok[:, top]
                att = (sel / np.maximum(sel.sum(axis=(2, 3), keepdims=True), 1e-12)).mean(1)   # [camadas, gh, gw]
            tick()
            if a.sink_tau is not None:   # tira os sinks do mapa de cada camada
                att = att.copy()
                att[reader.sinks] = 0.0
            if a.rel == "ratio":
                if stem not in generic_cache:
                    step(f"{name} | mapa genérico (pergunta 'descreva a imagem'), usado para dividir")
                    generic_cache[stem] = reader(small, "", GENERIC)
                    tick()
                print("      mapa / mapa genérico (piso = mediana do genérico)", flush=True)
                gen = generic_cache[stem]
                att = att / np.maximum(gen, np.median(gen, axis=(1, 2), keepdims=True))
            att = att / np.maximum(att.mean(axis=(1, 2), keepdims=True), 1e-12)
            layer_ids = sorted(_CFG["layers"]) if _CFG["layers"] else list(range(att.shape[0]))
            L, gh, gw = att.shape
            ys, xs = (np.arange(gh) + 0.5) / gh * H, (np.arange(gw) + 0.5) / gw * W
            for li, m in list(zip(layer_ids, att)) + [(-1, np.nanmean(att, axis=0))]:
                if not np.isfinite(m).all():
                    continue   # camada inválida
                for r, h in zip(regions, has):
                    v = m[np.ix_((ys >= r[1]) & (ys <= r[3]), (xs >= r[0]) & (xs <= r[2]))]
                    if v.size:
                        rows.append((cls, mode, li, float(v.max() if a.agg == "max" else v.mean()), h))
            pos_ = [r[3] for r in rows if r[0] == cls and r[1] == mode and r[2] == -1 and r[4]][-sum(has):] if sum(has) else []
            neg_ = [r[3] for r in rows if r[0] == cls and r[1] == mode and r[2] == -1 and not r[4]][-(len(has) - sum(has)):] \
                if len(has) > sum(has) else []
            print(f"      score por região = {a.agg} do mapa (média das camadas): com objeto {np.mean(pos_) if pos_ else float('nan'):.2f}, "
                  f"sem objeto {np.mean(neg_) if neg_ else float('nan'):.2f}; AUROC desta planta {auroc(pos_, neg_):.2f}", flush=True)
            if a.vis:
                mm = np.nan_to_num(np.nanmean(att, axis=0))
                hm = Image.fromarray(np.uint8(255 * np.clip(mm / max(np.percentile(mm, 99), 1e-12), 0, 1)))
                vis = plan.copy()
                vis.thumbnail((2000, 2000))
                hm = hm.resize(vis.size, Image.BILINEAR)
                over = Image.composite(Image.new("RGB", vis.size, (255, 0, 0)), vis, hm.point(lambda v: v * 0.6))
                over.save(out / f"{E.slug(cls)}_{stem}_{mode}.png")
                print(f"      imagem salva: {out / f'{E.slug(cls)}_{stem}_{mode}.png'}", flush=True)
        print("", flush=True)

    print(f"tempo total: {fmt(time.perf_counter() - t_start)}")
    print(f"\nRegiões da profundidade {a.depth} (score = {a.agg} do mapa; camadas: {a.layers}).")
    print(f"{'classe':<16}{'modo':<7}{'n com':>6}{'n sem':>6}{'AUROC':>8}{'corta':>7}{'melhor camada':>15}{'AUROC':>7}")
    report = {}
    for cls in classes:
        for mode in modes:
            rs = [r for r in rows if r[0] == cls and r[1] == mode]
            if not rs:
                continue

            def split(layer):
                sel = [r for r in rs if r[2] == layer]
                return [r[3] for r in sel if r[4]], [r[3] for r in sel if not r[4]]
            pos, neg = split(-1)
            au = auroc(pos, neg)
            cut = float(np.mean(np.asarray(neg) < np.percentile(pos, 5))) if pos and neg else float("nan")
            per_layer = {l: auroc(*split(l)) for l in sorted({r[2] for r in rs if r[2] >= 0})}
            best = max(per_layer, key=lambda l: -1 if np.isnan(per_layer[l]) else per_layer[l])
            report.setdefault(cls, {})[mode] = {"n_obj": len(pos), "n_empty": len(neg), "auroc": au,
                                                "cut_empty_at_keep95": cut, "auroc_per_layer": per_layer}
            print(f"{cls:<16}{mode:<7}{len(pos):>6}{len(neg):>6}{au:>8.2f}{100 * cut:>6.0f}%{best:>15}{per_layer[best]:>7.2f}")
    json.dump(report, open(out / "attention_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()