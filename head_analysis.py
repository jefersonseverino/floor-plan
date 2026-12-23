"""Quais attention heads apontam para os objetos? Mede CADA cabeça contra o ground truth, token por token.

Para cada (planta, classe) e modo, uma passada do modelo (Hugging Face) sobre a planta. Para cada camada e cada
cabeça (sem média), lê-se a atenção para os tokens de imagem:
  name   query = último token do prompt [imagem][pergunta com o nome da classe]
  xdesc  query = palavras da descrição, prompt [imagem][descrição][pergunta]; média das palavras de conteúdo
Métrica: attention ratio do ViCrop (Zhang et al., ICLR 2025): soma da atenção dentro da caixa GT dividida pela média
dessa soma em todas as caixas do mesmo tamanho na imagem (1 = acaso, > 1 = o modelo olha mais para o objeto). O ViCrop
usa um objeto por imagem; aqui a razão é calculada para CADA objeto da classe e se faz a média entre os objetos.

Uso em dois passos (as cabeças são escolhidas no TREINO e avaliadas na VALIDAÇÃO):
  1. treino:     python head_analysis.py --ann PID2Graph/Complete/pid_train_coco.json --desc ... --out results/heads_train
     -> head_auroc.json (AUROC médio de cada cabeça), top_heads.json e heatmap camada x cabeça
  2. validação:  python head_analysis.py --ann PID2Graph/Complete/pid_val_coco.json --desc ... \
                     --select results/heads_train/top_heads.json --k 3 --out results/heads_val
     -> compara: média de todas as cabeças, média das camadas 20-26, e as k cabeças escolhidas no treino
"""
import argparse
import json
import random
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

GENERIC = "Write a general description of the image."
QUESTION = 'Is there at least one "{cls}" symbol in this image? Answer Yes or No.'
STOP = {"the", "and", "with", "that", "this", "are", "for", "from", "its", "has", "have", "into", "which", "can",
        "may", "any", "one", "two", "each", "other", "symbol", "symbols", "looks", "like", "what", "not", "but"}

_CFG = {"q": None, "img": None}
_STORE = []   # (camada, tensor [cabeças, n_img]) por camada do LLM


class _StopForward(Exception):
    """Interrompe a passada do modelo depois da última camada de atenção pedida (stop_after)."""


def _heads_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """SDPA normal para a saída + atenção das queries pedidas para os tokens de imagem, POR CABEÇA
    (média das queries, se houver várias)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    out, _ = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if getattr(module, "is_causal", False) and query.shape[2] > 1 and _CFG.get("on", True):
        qpos = _CFG["q"] if _CFG["q"] is not None else torch.tensor([query.shape[2] - 1])
        qpos = qpos.to(query.device)
        nh, groups = query.shape[1], query.shape[1] // key.shape[1]
        sc = scaling if scaling is not None else query.shape[-1] ** -0.5
        kidx = torch.arange(key.shape[2], device=query.device)
        img = _CFG["img"].to(query.device)
        res = []
        for h0 in range(0, nh, 4):   # 4 cabeças por vez: menos memória
            hs = torch.arange(h0, min(nh, h0 + 4), device=query.device)
            s = (query[:, hs][:, :, qpos].float() @ key[:, hs // groups].float().transpose(-1, -2)) * sc
            s = s.masked_fill(kidx[None, None, None, :] > qpos[None, None, :, None], float("-inf"))
            if _CFG.get("per_token"):
                res.append(s.softmax(-1)[0][:, :, img])          # [cabeças do bloco, n_queries, n_img]
            else:
                res.append(s.softmax(-1)[0][:, :, img].mean(1))   # [cabeças do bloco, n_img]
            del s
        r = torch.cat(res)
        if _CFG.get("per_token"):   # média das cabeças válidas (sem NaN/inf): [n_queries, n_img]
            ok = torch.isfinite(r).all(-1, keepdim=True)
            r = torch.where(ok, r, torch.zeros_like(r)).sum(0) / ok.sum(0).clamp(min=1)
        lidx = getattr(module, "layer_idx", len(_STORE))
        _STORE.append((lidx, r.cpu()))
        if _CFG.get("stop_at") is not None and lidx >= _CFG["stop_at"]:
            raise _StopForward()
    return out, None


def _p2p_broken(devs):
    """True se a cópia direta entre alguma dupla dessas GPUs chega corrompida. Há servidores em que o peer-to-peer
    entre GPUs diz estar disponível mas entrega dados errados, sem erro nenhum: um modelo dividido entre GPUs
    (device_map) dá então lixo a partir da primeira camada da segunda GPU."""
    devs = sorted(devs)
    for i in devs:
        for j in devs:
            if i == j:
                continue
            x = torch.randn(1024, 1024, device=f"cuda:{i}")
            y = x.to(f"cuda:{j}")
            torch.cuda.synchronize()
            if not torch.equal(x.cpu(), y.cpu()):
                return True
    return False


def _route_via_cpu():
    """Toda passagem de tensores entre GPUs feita pelos hooks do accelerate (o device_map) passa pela CPU."""
    import accelerate.hooks as AH
    if getattr(AH.send_to_device, "_via_cpu", False):
        return
    orig = AH.send_to_device

    def hop(obj, tgt):
        if isinstance(obj, torch.Tensor):
            if obj.is_cuda and tgt.type == "cuda" and obj.device != tgt:
                return obj.cpu()
            return obj
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):
            return type(obj)(*[hop(o, tgt) for o in obj])
        if isinstance(obj, (list, tuple)):
            return type(obj)(hop(o, tgt) for o in obj)
        if isinstance(obj, dict):
            out = {k: hop(v, tgt) for k, v in obj.items()}
            try:
                return type(obj)(out)
            except Exception:
                return out
        return obj

    def wrapped(tensor, device, *args, **kwargs):
        try:
            tgt = torch.device(device)
        except Exception:
            return orig(tensor, device, *args, **kwargs)
        if tgt.type == "cuda" and tgt.index is None:
            tgt = torch.device("cuda", torch.cuda.current_device())
        return orig(hop(tensor, tgt), device, *args, **kwargs)

    wrapped._via_cpu = True
    AH.send_to_device = wrapped


class HeadReader:
    def __init__(self, model_id):
        from transformers import AutoProcessor, AttentionInterface
        try:
            from transformers import AutoModelForImageTextToText as Auto
        except ImportError:
            from transformers import AutoModelForVision2Seq as Auto
        AttentionInterface.register("heads", _heads_attention)
        self.proc = AutoProcessor.from_pretrained(model_id)
        ip = self.proc.image_processor
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = 10 ** 9
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size["longest_edge"] = 10 ** 9
        import os
        kw = {}
        gib = os.environ.get("HA_GPU_GIB")   # limite (GB) de PESOS por GPU; o resto fica na RAM e sobra GPU para as contas
        if gib:
            kw["max_memory"] = {i: f"{gib}GiB" for i in range(torch.cuda.device_count())}
            kw["max_memory"]["cpu"] = os.environ.get("HA_CPU_GIB", "400") + "GiB"
            print(f"HA_GPU_GIB={gib}: até {gib} GB de pesos por GPU, o resto na RAM", flush=True)
        self.model = Auto.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto", attn_implementation="heads",
                                          **kw)
        self.model.eval()
        gpus = {d if isinstance(d, int) else torch.device(d).index
                for d in (getattr(self.model, "hf_device_map", None) or {}).values()
                if isinstance(d, int) or str(d).startswith("cuda")}
        if len(gpus) > 1 and _p2p_broken(gpus):   # modelo dividido e a cópia direta entre as GPUs corrompe
            _route_via_cpu()
            print(f"aviso: a cópia direta entre as GPUs {sorted(gpus)} chega corrompida nesta máquina; a passagem "
                  f"entre elas vai pela CPU (mais lento, resultado correto)", flush=True)
        cfg = self.model.config
        self.image_token = getattr(cfg, "image_token_id", None) or \
            self.proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vcfg = getattr(cfg, "vision_config", None)
        self.merge = getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2
        tcfg = getattr(cfg, "text_config", cfg)
        lt = getattr(tcfg, "layer_types", None)   # índices (no LLM) das camadas de atenção completa, em ordem
        # sem layer_types (ex.: Qwen3-VL-8B), todas as camadas do LLM são de atenção completa
        self.full_idx = [i for i, t in enumerate(lt) if t == "full_attention"] if lt else \
            (list(range(tcfg.num_hidden_layers)) if getattr(tcfg, "num_hidden_layers", None) else None)

    @torch.no_grad()
    def __call__(self, image, after, cross=None, per_token=False, stop_after=None):
        """[camadas, cabeças, gh, gw]. Com cross: o texto vem entre a imagem e `after`, e a query é a média das
        palavras de conteúdo desse texto; sem cross: a query é o último token.
        per_token=True (precisa de cross): um mapa POR PALAVRA de conteúdo, com a média das cabeças válidas
        (como no TAD do HiDe); devolve ([camadas, palavras, gh, gw], lista das palavras).
        stop_after=k: para a passada logo depois da k-ésima camada de atenção completa (0 = a primeira); só as camadas
        0..k vêm no resultado (mesmos índices). Os mapas dessas camadas são idênticos aos da passada inteira, porque
        uma camada só depende das anteriores."""
        content = [{"type": "image"}] + ([{"type": "text", "text": cross}] if cross else []) + \
                  [{"type": "text", "text": after}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        ids = inputs["input_ids"][0].cpu()
        pos = (ids == self.image_token).nonzero().flatten()
        _, gh, gw = inputs["image_grid_thw"][0].tolist()
        gh, gw = gh // self.merge, gw // self.merge
        if len(pos) != gh * gw:
            sys.exit(f"tokens de imagem ({len(pos)}) != grade {gh}x{gw}")
        _CFG["q"] = None
        if cross:
            sub = self.proc.tokenizer(cross, add_special_tokens=False)["input_ids"][1:-1]
            start, seq = int(pos[-1]) + 1, ids.tolist()
            j = next((i for i in range(start, len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), None)
            if j is None:
                sys.exit("não achei os tokens da descrição no prompt")
            words = [self.proc.tokenizer.decode([t]).strip() for t in sub]
            keep = [j + i for i, w in enumerate(words) if len(w) >= 3 and w.isalpha() and w.lower() not in STOP]
            kept_words = [w for w in words if len(w) >= 3 and w.isalpha() and w.lower() not in STOP]
            _CFG["q"] = torch.tensor(keep)
        _CFG["img"] = pos
        _CFG["per_token"] = bool(per_token and cross)
        _STORE.clear()
        _CFG["stop_at"] = None
        if stop_after is not None:
            if not self.full_idx:
                sys.exit("stop_after: o modelo não informa layer_types")
            _CFG["stop_at"] = self.full_idx[int(stop_after)]
        try:
            self.model(**inputs, use_cache=False)
        except _StopForward:
            pass
        finally:
            _CFG["q"] = None
            _CFG["per_token"] = False
            _CFG["stop_at"] = None
        att = np.stack([a.numpy() for _, a in sorted(_STORE, key=lambda x: x[0])])   # [L, H ou palavras, n_img]
        att = att.reshape(att.shape[0], att.shape[1], gh, gw)
        return (att, kept_words) if per_token and cross else att


def aggregate_heads(per_class, how="class-geo"):
    """per_class: classe -> lista de [L, H] (attention ratio de cada cabeça, uma por planta).
    Devolve ([L, H] com o valor que ordena as cabeças, {classe: [L, H] ratio médio da classe}).
    plant = média de todas as plantas e classes juntas: uma classe com poucos objetos (arrow, ratios de 50 a 190)
            domina e escolhe as cabeças.
    class-geo = média geométrica, entre as classes, do ratio médio de cada classe: um 150 em arrow não compensa um 1,5
            em valve, e a cabeça precisa ser boa em todas (sem dado = acaso; piso 0,1)."""
    cls_mean = {c: np.nanmean(np.stack(v), axis=0) for c, v in per_class.items() if v}
    if how == "plant":
        return np.nanmean(np.stack([x for v in per_class.values() for x in v]), axis=0), cls_mean
    logs = np.stack([np.log(np.clip(np.nan_to_num(m, nan=1.0), 0.1, None)) for m in cls_mean.values()])
    return np.exp(logs.mean(0)), cls_mean


def attention_ratio(maps, boxes):
    """maps: [N, gh, gw] (N mapas, ex.: todas as cabeças); boxes: caixas GT em células da grade (r0, c0, r1, c1),
    fim exclusivo. Para cada caixa: soma do mapa dentro dela / média da soma em todas as janelas do mesmo tamanho.
    Devolve [N]: média das razões entre as caixas (nan sem caixas)."""
    if not boxes:
        return np.full(len(maps), np.nan)
    N, gh, gw = maps.shape
    ii = np.zeros((N, gh + 1, gw + 1))
    ii[:, 1:, 1:] = maps.cumsum(1).cumsum(2)   # imagem integral: soma de qualquer retângulo em O(1)
    win_mean = {}
    ratios = []
    for r0, c0, r1, c1 in boxes:
        h, w = r1 - r0, c1 - c0
        if (h, w) not in win_mean:   # média das somas de todas as janelas h x w
            sums = ii[:, h:, w:] - ii[:, :-h, w:] - ii[:, h:, :-w] + ii[:, :-h, :-w]
            win_mean[(h, w)] = sums.reshape(N, -1).mean(1)
        inside = ii[:, r1, c1] - ii[:, r0, c1] - ii[:, r1, c0] + ii[:, r0, c0]
        ratios.append(inside / np.maximum(win_mean[(h, w)], 1e-30))
    return np.mean(ratios, axis=0)


def auroc_rank(scores, labels):
    """AUROC pela soma dos postos (Mann-Whitney); rápido para milhares de tokens."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0 or not np.isfinite(scores).all():
        return float("nan")
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO das plantas analisadas (treino ou validação)")
    ap.add_argument("--valid", default=None)
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--image", default=None)
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-width", type=float, default=0.8)
    ap.add_argument("--desc", default=None, help="descriptions.json (ativa o modo xdesc)")
    ap.add_argument("--modes", default="name,xdesc")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--map-side", type=int, default=0, help="Lado maior (px) da planta (0 = sem redução)")
    ap.add_argument("--exclude", default=None,
                    help="plants.json de uma rodada anterior: essas plantas são puladas (avaliar em plantas novas)")
    ap.add_argument("--aggregate", choices=["class-geo", "plant"], default="class-geo",
                    help="Como ordenar as cabeças: class-geo (padrão) = média geométrica entre as classes do ratio médio "
                         "de cada uma, sem que uma classe com poucos objetos domine; plant = média simples de todas as "
                         "plantas e classes (o jeito antigo)")
    ap.add_argument("--select", default=None, help="top_heads.json de uma rodada no TREINO")
    ap.add_argument("--k", type=int, default=3, help="Com --select: quantas cabeças usar")
    ap.add_argument("--out", default="results/heads")
    a = ap.parse_args()

    out, kw = Path(a.out), a.keep_width
    out.mkdir(parents=True, exist_ok=True)
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()} if a.desc else {}
    modes = [m.strip() for m in a.modes.split(",") if m.strip() == "name" or (m.strip() == "xdesc" and descs)]
    chosen = None
    if a.select:
        sel = json.load(open(a.select))
        chosen = {m: [tuple(x) for x in sel[m][:a.k]] for m in modes if m in sel}
        print("cabeças escolhidas no treino: " + "; ".join(f"{m}: {v}" for m, v in chosen.items()))

    coco = json.load(open(a.ann))
    roots = [Path(a.valid) if a.valid else None, Path(a.ann).parent]
    cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
    cls_of_img = defaultdict(set)
    for x in coco["annotations"]:
        cls_of_img[x["image_id"]].add(cat[x["category_id"]])
    if a.image:
        match = [im for im in coco["images"] if im["file_name"].endswith(a.image)]
        units = [(match[0], c) for c in classes if c in cls_of_img[match[0]["id"]]]
    else:
        pool = list(coco["images"])
        random.Random(a.seed).shuffle(pool)
        if a.exclude:
            skip = set(json.load(open(a.exclude)))
            pool = [im for im in pool if im["file_name"] not in skip]
            print(f"{len(skip)} planta(s) da rodada anterior puladas")
        units = [(im, c) for c in classes for im in [im for im in pool if c in cls_of_img[im["id"]]][:a.per_class]]

    json.dump(sorted({im["file_name"] for im, _ in units}), open(out / "plants.json", "w"), indent=1)
    print(f"{len({im['file_name'] for im, _ in units})} planta(s) usadas (lista em {out / 'plants.json'})")
    print(f"carregando {a.model} ...", flush=True)
    reader = HeadReader(a.model)
    total = sum(1 for _, c in units for m in modes if m == "name" or descs.get(c))
    done, t0 = 0, time.perf_counter()
    per_head = defaultdict(list)   # (modo, classe) -> lista de [L, H] attention ratio, uma por planta
    combos = defaultdict(list)     # (modo, classe, nome do mapa) -> attention ratio por planta

    for im, cls in units:
        name, stem = im["file_name"], E.out_stem(im["file_name"])
        path = E.resolve_img(name, roots)
        if kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        if a.map_side > 0:
            plan.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
        gt = [x["bbox"] for x in load_coco(coco, image_id=im["id"]) if E.norm_label(x["label"]) == cls
              and (x["bbox"][0] + x["bbox"][2]) / 2 <= kw * 1000]
        gt_px = [(b[0] / kw / 1000 * W, b[1] / 1000 * H, min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H) for b in gt]
        q = QUESTION.replace("{cls}", cls)

        for mode in modes:
            if mode == "xdesc" and not descs.get(cls):
                continue
            done += 1
            att = reader(plan, q) if mode == "name" else \
                reader(plan, q, cross=f'\nWhat a "{cls}" symbol looks like: {descs[cls]}\n')
            L, Hh, gh, gw = att.shape
            cw, ch = W / gw, H / gh   # caixas GT em células da grade (pelo menos 1 célula)
            boxes = []
            for x1, y1, x2, y2 in gt_px:
                r0, c0 = int(y1 // ch), int(x1 // cw)
                boxes.append((r0, c0, max(r0 + 1, min(gh, int(np.ceil(y2 / ch)))), max(c0 + 1, min(gw, int(np.ceil(x2 / cw))))))
            flat = att.reshape(L * Hh, gh, gw)
            ar = attention_ratio(flat, boxes).reshape(L, Hh)
            per_head[(mode, cls)].append(ar)

            norm = flat / np.maximum(flat.sum((1, 2), keepdims=True), 1e-30)   # cada cabeça soma 1
            norm = norm.reshape(L, Hh, gh, gw)
            combos[(mode, cls, "todas as cabeças")].append(float(attention_ratio(norm.mean((0, 1))[None], boxes)[0]))
            if L > 26:
                combos[(mode, cls, "camadas 20-26")].append(float(attention_ratio(norm[20:27].mean((0, 1))[None], boxes)[0]))
            if chosen and mode in chosen:
                m = np.mean([norm[l, h] for l, h in chosen[mode]], axis=0)
                combos[(mode, cls, f"top-{a.k} do treino")].append(float(attention_ratio(m[None], boxes)[0]))
            best = np.unravel_index(np.nanargmax(ar), ar.shape)
            el = time.perf_counter() - t0
            print(f"[{done}/{total}] {cls} | {name} | {mode}: {len(boxes)} objeto(s); attention ratio: todas as cabeças "
                  f"{combos[(mode, cls, 'todas as cabeças')][-1]:.2f}, melhor cabeça L{best[0]} H{best[1]} {ar[best]:.2f}; "
                  f"falta ~{el / done * (total - done) / 60:.1f} min", flush=True)

    # ---------- resultados ----------
    report = {"per_class": {}, "top_heads": {}}
    print("\nAttention ratio (ViCrop; 1 = acaso, > 1 = olha mais para os objetos). Linhas = como o mapa é montado.")
    for mode in modes:
        print(f"\nmodo {mode}")
        names = [n for n in ["todas as cabeças", "camadas 20-26", f"top-{a.k} do treino"]
                 if any(k == (mode, c, n) for k in combos for c in classes)]
        print(f"{'mapa':<22}" + "".join(f"{c[:15]:>17}" for c in classes))
        for n in names:
            print(f"{n:<22}" + "".join(f"{np.nanmean(combos[(mode, c, n)]) if combos[(mode, c, n)] else float('nan'):>17.3f}"
                                         for c in classes))
        if not any(per_head[(mode, c)] for c in classes):
            continue
        mean_au, cls_mean = aggregate_heads({c: per_head[(mode, c)] for c in classes}, a.aggregate)   # [L, H]
        order = np.dstack(np.unravel_index(np.argsort(-np.nan_to_num(mean_au, nan=-1), axis=None), mean_au.shape))[0]
        report["top_heads"][mode] = [[int(l), int(h)] for l, h in order[:20]]
        report["per_class"][mode] = {c: np.nanmean(np.stack(per_head[(mode, c)]), axis=0).tolist()
                                     for c in classes if per_head[(mode, c)]}
        how = "média geométrica entre as classes do ratio médio de cada uma" if a.aggregate == "class-geo" \
            else "média de todas as plantas e classes"
        print(f"10 melhores cabeças ({how}): " + ", ".join(f"L{l}H{h} {mean_au[l, h]:.2f}" for l, h in order[:10]))
        for c, m in cls_mean.items():   # a melhor cabeça costuma mudar de uma classe para outra
            top = np.argsort(-np.nan_to_num(m, nan=-1), axis=None)[:3]
            print(f"  melhores em {c:<16}" + ", ".join(f"L{l}H{h} {m[l, h]:.1f}" for l, h in
                                                      (np.unravel_index(i, m.shape) for i in top)))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))
            im_ = ax.imshow(mean_au, cmap="RdBu_r", norm=matplotlib.colors.LogNorm(vmin=0.5, vmax=2.0), aspect="auto")
            ax.set_xlabel("cabeça")
            ax.set_ylabel("camada")
            ax.set_title(f"Attention ratio de cada cabeça ({mode}); 1 = acaso")
            fig.colorbar(im_)
            fig.savefig(out / f"heatmap_{mode}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"heatmap salvo: {out / f'heatmap_{mode}.png'}")
        except ImportError:
            print("(matplotlib não instalado: heatmap não salvo)")
    json.dump(report["top_heads"], open(out / "top_heads.json", "w"), indent=1)
    json.dump(report, open(out / "head_auroc.json", "w"))
    json.dump({f"{m}|{c}|{n}": v for (m, c, n), v in combos.items()}, open(out / "combos.json", "w"), indent=1)
    print(f"\nsalvo em {out}: top_heads.json (use com --select), head_auroc.json, combos.json")


if __name__ == "__main__":
    main()