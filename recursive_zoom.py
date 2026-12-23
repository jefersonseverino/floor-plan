"""Zoom recursivo guiado pelo próprio VLM (sem treino, um VLM só), estilo ZoomEye.

Para cada (planta, classe):
  1. A raiz é a planta inteira. Cada região é enviada reduzida para que o lado maior tenha no máximo --view-side px.
  2. Regiões mais fundas que --min-depth recebem antes uma pergunta Yes/No ("há um <classe> aqui?"); o score é
     P(Yes) / (P(Yes) + P(No)), lido dos logprobs do primeiro token. Se for < --tau, a região é descartada.
  3. A região é dividida em 4 quadrantes sobrepostos até ficar em resolução nativa ou chegar a --max-depth.
     A detecção só é pedida onde a árvore para (região sem nenhum filho aceito): cada área é detectada uma vez,
     na profundidade escolhida pelo gate.
  4. Caixas que encostam numa borda interna da região são descartadas (objeto cortado); o NMS junta as sobreposições.
     A confiança de uma caixa é o P(Yes) da sua região (1.0 nas regiões que não foram perguntadas).

Tudo isso pode ser desligado:
  --gate none        sem pergunta Yes/No: toda região é dividida até --max-depth (grade uniforme)
  --gate map         sem pergunta Yes/No: UMA passada (Hugging Face) calcula o mapa de atenção da descrição na
                     planta inteira; as regiões de --max-depth são ordenadas pela nota do mapa e só as --map-k
                     melhores são detectadas. Com vários valores (ex.: 16,32,48,64), detecta as max(K) melhores
                     uma vez e reporta o mAP de cada K. Precisa de --desc e de attention_maps.py na pasta.
                     Com --map-contrast / --map-neutral o mapa da classe perde o que é comum às outras classes /
                     a uma consulta genérica (só com --map-heads)
  --detect-at all    detecta em TODA região explorada, não só onde a árvore para (use com --keep-from deepest
                     para descartar as caixas de uma região que foi vista de novo mais de perto)
  --no-grammar       resposta livre (lida com um parser tolerante) em vez de forçada por gramática
  --prune-image      (desligado por padrão) tira o espaço em branco da região antes de enviar
  --edge-margin 0    não descarta caixas cortadas na borda;  --nms 0  sem NMS
  sem --desc e com --shots 0: só o nome da classe

Conhecimento da classe: --shots N crops de referência e/ou --desc (descrições do learn_class_prompts.py).
Toda resposta do VLM fica em cache em --out, com chave = prompt + imagens exatos: rodar de novo é grátis, e
mudar qualquer configuração nunca reaproveita uma resposta antiga.

    python recursive_zoom.py --ann PID2Graph/Complete/pid_val_coco.json --image "Dataset PID/53.png" \
        --classes valve,instrumentation,general,arrow --shots 0 --desc learned_prompts/descriptions.json
"""
import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import eval_fewshot_pid as E

try:
    from eval_iou import load_coco
except ImportError:
    load_coco = E.load_coco

Image.MAX_IMAGE_PIXELS = None
MEDIA = E.MEDIA

GRAMMAR_BOXES = r"""root ::= "[" ( box ( "," box )* )? "]"
box ::= "[" n "," n "," n "," n "]"
n ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]
"""

GRAMMAR_BOXES_ABS = r"""root ::= "[" ( box ( "," box )* )? "]"
box ::= "[" n "," n "," n "," n "]"
n ::= [1-9] [0-9] [0-9] [0-9] | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]
"""   # --coords abs: pixels of the image as the model sees it (up to 4 digits)
COORD_NORM = ("Coordinates are integers from 0 to 1000 relative to THIS image, where (0,0) is its top-left corner and "
              "(1000,1000) its bottom-right corner.")
COORD_ABS = ("Coordinates are integers in pixels of THIS image, which is {w} pixels wide and {h} pixels high: (0,0) is "
             "its top-left corner and ({w},{h}) its bottom-right corner.")


DETECT_Q25 = 'Locate every "{cls}" in the image and output the bbox coordinates in JSON format.'


def smart_resize(w, h, factor=28, min_px=56 * 56, max_px=28 * 28 * 16384):
    """Size (w, h) the Qwen2.5-VL processor resizes an image to (multiples of `factor`, pixel budget)."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_px:
        b = math.sqrt(h * w / max_px)
        hb, wb = math.floor(h / b / factor) * factor, math.floor(w / b / factor) * factor
    elif hb * wb < min_px:
        b = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * b / factor) * factor, math.ceil(w * b / factor) * factor
    return wb, hb


_N = r"(?:1000|[1-9][0-9]{0,2}|0)"   # inteiro de 0 a 1000, como na gramática
REGEX_BOXES = r"\[(?:\[" + ",".join([_N] * 4) + r"\](?:,\[" + ",".join([_N] * 4) + r"\])*)?\]"   # a mesma resposta, em regex

DETECT = """Now look at this image. It is {where}: <__media__>
Task: find the objects of class "{cls}"{match}.
Answer with a JSON list with one bounding box per object, exactly in this format: [[x1, y1, x2, y2], [x1, y1, x2, y2]]
Coordinates are integers from 0 to 1000 relative to THIS image, where (0,0) is its top-left corner and (1000,1000) its bottom-right corner.{no_refs}
Only report an object if it matches the {what}.
If no object of this class is present, answer exactly [].
Return JSON only, without ```json ``` marks."""

MULTI = """These are the symbol classes of a P&ID (piping and instrumentation diagram):
{lst}

Now look at this image. It is {where}: <__media__>
Question: for each class, does this image contain at least one symbol of that class? Answer in exactly this format,
one line per class, with one word (Yes or No) after each colon:
{fmt}"""


def multi_probs(choice, n):
    """P(Yes) de cada uma das n linhas 'classe: Yes/No', na ordem, a partir dos logprobs; None se não der para ler."""
    try:
        toks = choice["logprobs"]["content"]
    except (KeyError, TypeError):
        return None
    ps = []
    for t in toks:
        if t["token"].strip().strip('."\'').lower() not in ("yes", "no"):
            continue
        top = t.get("top_logprobs") or []
        py = sum(math.exp(x["logprob"]) for x in top if x["token"].strip().strip('."\'').lower() == "yes")
        pn = sum(math.exp(x["logprob"]) for x in top if x["token"].strip().strip('."\'').lower() == "no")
        ps.append(py / (py + pn) if py + pn else (1.0 if t["token"].strip().lower().startswith("y") else 0.0))
    return ps if len(ps) == n else None


SCORE = """Now look at this image. It is {where}: <__media__>
Question: does this image contain at least one object of class "{cls}"{match}? Answer with one word: Yes or No."""

VERIFY = """Now look at this image. It is a small piece of the plan, with one symbol in the centre: <__media__>
Question: is the symbol in the centre a "{cls}"{match}? Answer with one word: Yes or No."""

VERIFY_BATCH = """Now look at this image. It shows {n} small pieces of the {noun}, numbered 1 to {n} (left to right, then top to bottom), each with one {obj} in its centre: <__media__>
Question: for each piece, in order, is the {obj} in its centre a "{cls}"{match}? Answer with {n} letters separated by spaces, one per piece: Y for yes, N for no."""

COUNT = """Now look at this image. It is {where}: <__media__>
Question: how many objects of class "{cls}"{match} are in this image? Count every one you can see. Answer with a single integer only (0 if there is none)."""

MISSING = """You counted {n} objects of class "{cls}"{match}, but your list has {m}. List only the ones that are not in your list yet, in the same format. If none is missing, answer exactly []."""

REFINE = """This image is a close-up around one detected object of class "{cls}"{match}, near the centre of the image.
Task: give the bounding box of that object, tight around the whole object: all of it, and nothing else.
Answer with a JSON list in exactly this format: [[x1, y1, x2, y2]]
Coordinates are integers from 0 to 1000 relative to THIS image, where (0,0) is its top-left corner and (1000,1000) its bottom-right corner.
If there is no object of this class near the centre, answer exactly [].
Return JSON only, without ```json ``` marks."""

LEAF_NOTE = "\nThis image is already at full resolution: list every object of this class you can find."

CONT = """Some objects of class "{cls}"{match} may still be missing from your list. List only the ones that are not in your list yet, in the same format. If none is missing, answer exactly []."""

_HF = {"reader": None, "lock": threading.Lock()}   # --backend hf: o modelo do Hugging Face (o mesmo do mapa)
_BACKEND = {"tag": None}                           # entra na chave do cache: respostas de backends diferentes não se misturam


def hf_chat(images, prompt, max_tokens, logprobs=False):
    """Mesma interface do llama-server, rodando o modelo do Hugging Face. Resposta curta com logprobs (P(Yes)):
    uma passada e as 20 maiores probabilidades do próximo token; resto: geração gulosa (temperatura 0).
    Não há gramática: a resposta de detecção é lida pelo parser tolerante."""
    import torch
    import head_analysis as HA
    r = _HF["reader"]
    proc, model = r.proc, r.model
    parts, content, pil = prompt.split(MEDIA), [], []
    for k, text in enumerate(parts):
        if text:
            content.append({"type": "text", "text": text})
        if k < len(images):
            im = images[k] if isinstance(images[k], Image.Image) else Image.open(images[k])
            pil.append(im.convert("RGB"))
            content.append({"type": "image"})
    txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    with _HF["lock"], torch.no_grad():
        HA._CFG["on"] = False   # sem captura de atenção durante a geração
        try:
            inputs = proc(text=[txt], images=pil or None, return_tensors="pt").to(model.device)
            if logprobs and max_tokens <= 2:
                lp = torch.log_softmax(model(**inputs, use_cache=False).logits[0, -1].float(), -1)
                top = torch.topk(lp, 20)
                toks = [proc.tokenizer.decode([int(i)]) for i in top.indices]
                return {"message": {"content": toks[0]},
                        "logprobs": {"content": [{"token": toks[0], "top_logprobs": [
                            {"token": t, "logprob": float(v)} for t, v in zip(toks, top.values)]}]}}
            gen = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            return {"message": {"content": proc.tokenizer.decode(gen[0, inputs["input_ids"].shape[1]:],
                                                                skip_special_tokens=True)}}
        finally:
            HA._CFG["on"] = True


CACHE_FROM = []   # --cache-from


def _log_hit(p):
    """CACHE_HIT_LOG=arquivo: anota cada acerto de cache (para medir o tempo de um subconjunto de unidades)."""
    f = os.environ.get("CACHE_HIT_LOG")
    if f:
        with _calls_lock, open(f, "a") as fh:
            fh.write(str(p) + "\n")
CALLS, _calls_lock = {}, threading.Lock()   # custo: chamadas (com ou sem cache) e tokens de imagem, por tipo


TOKEN_PX = [32]   # px per image token side: Qwen3-VL 32, Qwen2.5-VL 28 (--token-px)


def count_call(kind, size=None):
    """Conta uma chamada de --kind; size=(w, h) da imagem enviada -> tokens de imagem (Qwen3-VL: 1 token a cada 32x32 px)."""
    t_ = TOKEN_PX[0]
    with _calls_lock:
        CALLS[kind] = CALLS.get(kind, 0) + 1
        if size is not None:
            CALLS[kind + "_img_tokens"] = CALLS.get(kind + "_img_tokens", 0) + \
                math.ceil(size[0] / t_) * math.ceil(size[1] / t_)
            if os.environ.get("DETS_DUMP"):   # análise offline: tokens da última chamada de cada tipo nesta thread
                _tls.__dict__.setdefault("last", {})[kind] = math.ceil(size[0] / t_) * math.ceil(size[1] / t_)


_tls = threading.local()   # slot do llama-server de cada thread (melhora o cache de prompt do servidor)


# ---------------- VLM ----------------

def to_url(x):
    if isinstance(x, Image.Image):
        buf = io.BytesIO()
        x.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return E._data_url(x)


_TOK = {"tok": None, "lock": threading.Lock()}


def n_text_tokens(text):
    """Tokens de um texto (tokenizador do modelo, local): conta o prompt novo das rodadas de continuação."""
    with _TOK["lock"]:
        if _TOK["tok"] is None:
            from transformers import AutoTokenizer
            _TOK["tok"] = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B-FP8")
    return len(_TOK["tok"](text, add_special_tokens=False)["input_ids"])


def chat(a, images, prompt, max_tokens, logprobs=False, grammar=None, turns=None, sampling=None):
    """Uma chamada ao modelo; cada <__media__> recebe a próxima imagem (caminho ou PIL). None se falhar.
    --backend llama: llama-server (com gramática); --backend hf: o modelo do Hugging Face, sem gramática."""
    if a.backend == "hf":
        try:
            return hf_chat(images, prompt, max_tokens, logprobs)
        except Exception as exc:
            print(f"  erro no modelo (Hugging Face): {str(exc)[:200]}", file=sys.stderr, flush=True)
            return None
    parts = prompt.split(MEDIA)
    content = []
    for k, text in enumerate(parts):
        if text:
            content.append({"type": "text", "text": text})
        if k < len(images):
            content.append({"type": "image_url", "image_url": {"url": to_url(images[k])}})
    msgs = [{"role": "user", "content": content}]
    for ans_, ask_ in (turns or []):   # --cont-rounds: as respostas anteriores e o pedido de continuação
        msgs += [{"role": "assistant", "content": ans_}, {"role": "user", "content": [{"type": "text", "text": ask_}]}]
    body = {"messages": msgs, "temperature": 0, "max_tokens": max_tokens,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    if sampling:   # --loop-resample: the model's own recommended sampling (seeded), instead of greedy decoding
        body.update(sampling)
    if logprobs:
        body["logprobs"], body["top_logprobs"] = True, 20
    if grammar:
        if a.structured == "grammar":      # vLLM: campo structured_outputs (EBNF)
            body["structured_outputs"] = {"grammar": grammar}
        elif a.structured == "regex":      # vLLM: campo structured_outputs (regex)
            body["structured_outputs"] = {"regex": REGEX_BOXES}
        else:                              # llama-server: campo grammar (GBNF)
            body["grammar"] = grammar
    if getattr(_tls, "slot", None) is not None:
        body["id_slot"] = _tls.slot
    req = urllib.request.Request(a.server_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as resp:
            r_ = json.loads(resp.read().decode())
            ch_ = r_["choices"][0]
            ch_["_usage"] = r_.get("usage") or {}
            return ch_
    except Exception as exc:
        print(f"  erro do servidor: {str(exc)[:150]}", file=sys.stderr, flush=True)
        return None


def yes_prob(choice):
    try:
        top = choice["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError):
        return None
    py = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().strip('."\'').lower() == "yes")
    pn = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().strip('."\'').lower() == "no")
    return py / (py + pn) if py + pn else None


def _parse_boxes_plain(text):
    """Leitura simples: a partir do primeiro '[' do texto (tolera ```json e colchetes finais faltando)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    s = text.find("[")
    if s == -1:
        return None
    t = text[s:].rstrip().rstrip(",")
    for cand in (t, t + "]", t + "]]"):
        try:
            v = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(v, list):
            return [b.get("bbox", b.get("bbox_2d")) if isinstance(b, dict) else b for b in v]
    return None


_FLAT_BOX = re.compile(r"\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3}\s*\]")   # [x1, y1, x2, y2] solto


def _flat_boxes(text):
    """Caixas soltas, '[x1, y1, x2, y2]' uma por linha (ou uma só), sem a lista externa: devolve o último grupo de caixas
    separadas só por espaço, vírgula ou quebra de linha."""
    ms = list(_FLAT_BOX.finditer(text))
    if not ms:
        return None
    grupo = [ms[-1]]
    for m in reversed(ms[:-1]):
        if text[m.end():grupo[0].start()].strip(" \t\r\n,;") == "":
            grupo.insert(0, m)
        else:
            break
    return [json.loads(m.group(0)) for m in grupo]


_BOX_LIST = re.compile(r"\[\s*(?:\[[^\[\]]*\]\s*,?\s*)*\]")   # [] ou [[...], [...]]: lista de listas, nunca [350, 550, ...] solto


def parse_boxes(text):
    """Resposta livre -> lista de caixas. None se ilegível. Primeiro a leitura simples (a de sempre); se ela não leu,
    o modelo provavelmente explicou antes de responder: tenta o último bloco ```json e, depois, a última lista de listas
    do texto (um '[350, 550, 450, 650]' solto no meio da explicação não conta); por último, caixas soltas uma por linha."""
    text = text.rsplit("</think>", 1)[-1]
    v = _parse_boxes_plain(text)
    if v and all(isinstance(b, (int, float)) for b in v) and len(v) % 4 == 0:   # [x1,y1,x2,y2, x1,y1,x2,y2, ...]
        return [v[i:i + 4] for i in range(0, len(v), 4)]
    if v is not None and all(isinstance(b, (list, dict)) or b is None for b in v):
        return v
    for blk in reversed(re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)):
        w = _parse_boxes_plain(blk)
        if w is not None and all(isinstance(b, (list, dict)) or b is None for b in w):
            return w
    for m in reversed(list(_BOX_LIST.finditer(text))):
        w = _parse_boxes_plain(m.group(0))
        if w is not None:
            return w
    f = _flat_boxes(text)   # o modelo deu as caixas soltas, sem a lista externa
    if f is not None:
        return f
    return v


def prune_indices(crop, mode, min_gap, keep_gap, ink, pad=8):
    """--prune-image: colunas/linhas da região (resolução cheia) que são mantidas antes do envio.
    Coluna (linha) em branco = nenhum pixel mais escuro que `ink`.
    margins: só a caixa em volta do desenho (+pad px); carve: também encolhe cada faixa branca interna
    mais larga que min_gap px para keep_gap px. Devolve (xs, ys), ou (None, None) se a região está em branco."""
    g = np.asarray(crop.convert("L"))
    has_x, has_y = (g < ink).any(axis=0), (g < ink).any(axis=1)
    if not has_x.any():
        return None, None

    def keep(has):
        n, idx = len(has), np.flatnonzero(has)
        if mode == "margins":
            return np.arange(max(0, idx[0] - pad), min(n, idx[-1] + 1 + pad))
        out, i = [], 0
        while i < n:
            if has[i]:
                out.append(i)
                i += 1
                continue
            j = i
            while j < n and not has[j]:
                j += 1
            run = j - i
            if i == 0:
                out.extend(range(j - min(run, pad), j))
            elif j == n:
                out.extend(range(i, i + min(run, pad)))
            elif run > min_gap:
                h = keep_gap // 2
                out.extend(range(i, i + h))
                out.extend(range(j - (keep_gap - h), j))
            else:
                out.extend(range(i, j))
            i = j
        return np.asarray(out)

    return keep(has_x), keep(has_y)


def unprune_box(b, xs, ys, rw, rh):
    """Caixa 0..1000 da imagem podada -> caixa 0..1000 da região original (rw x rh px)."""
    def m(v, idx, n_full, end):
        p = v / 1000 * len(idx)
        if end:
            k = min(len(idx) - 1, max(0, int(math.ceil(p)) - 1))
            return (idx[k] + 1) / n_full * 1000
        k = min(len(idx) - 1, max(0, int(p)))
        return idx[k] / n_full * 1000
    return [m(b[0], xs, rw, False), m(b[1], ys, rh, False), m(b[2], xs, rw, True), m(b[3], ys, rh, True)]


def cached(out, key, fn):
    """fn() guardado em disco; a chave é o conteúdo exato da chamada. Falhas (None) não são guardadas."""
    if _BACKEND["tag"]:
        key = list(key) + [_BACKEND["tag"]]
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    p = out / "cache" / h[:2] / f"{h}.json"
    def _read(q):   # arquivo corrompido (escrita concorrente antiga) = cache ausente
        try:
            return True, json.load(open(q))
        except (json.JSONDecodeError, OSError):
            return False, None
    if p.exists():
        ok_, v_ = _read(p)
        if ok_:
            _log_hit(p)
            return v_
    for d in CACHE_FROM:   # --cache-from: caches de outras rodadas, só leitura
        q = Path(d) / "cache" / h[:2] / f"{h}.json"
        if q.exists():
            ok_, v_ = _read(q)
            if ok_:
                _log_hit(q)
                return v_
    count_call("cache_miss")
    if os.environ.get("CACHE_ONLY") and not (key and str(key[0]) in os.environ.get("CACHE_ALLOW", "").split(",")):
        return None   # replay para análise offline: nenhuma chamada nova (falta = None), salvo os tipos em CACHE_ALLOW
    t0_ = time.perf_counter()
    v = fn()
    kind_ = (str(key[0]) + ("_labels" if key and key[-1] == "labels" else "")) if key else "?"
    with _calls_lock:   # tempo de cada tipo de chamada (soma; com várias threads passa do tempo de relógio)
        CALLS["sec_" + kind_] = round(CALLS.get("sec_" + kind_, 0) + time.perf_counter() - t0_, 2)
    if v is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp_ = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp_, "w") as f_:   # escrita atômica: duas threads com a mesma chave não corrompem o arquivo
            json.dump(v, f_)
        os.replace(tmp_, p)
    return v


def attention_clusters(m, z, min_size=1):
    """Clusters de atenção do mapa m [linhas, colunas]: tokens 'quentes' (valor > média + z desvios-padrão do mapa)
    agrupados por vizinhança (8 vizinhos). Devolve [(linha, coluna, massa, n_tokens)], com linha/coluna = centro de
    massa do cluster em unidades de token."""
    gh, gw = m.shape
    hot = m > m.mean() + z * m.std()
    seen = np.zeros_like(hot)
    out = []
    for r0, c0 in zip(*np.nonzero(hot)):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < gh and 0 <= cc < gw and hot[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        if len(cells) < min_size:
            continue
        rs, cs = np.array([x[0] for x in cells]), np.array([x[1] for x in cells])
        w = m[rs, cs]
        out.append((float((rs * w).sum() / w.sum()), float((cs * w).sum() / w.sum()), float(w.sum()), len(cells)))
    return out


def adaptive_boxes(m, frac, pad, min_px, W, H):
    """Patches adaptativos: manchas do mapa m acima de frac x o máximo (8 vizinhos) viram caixas do tamanho da mancha,
    com margem de pad células e lado mínimo min_px (px da planta); caixas que se sobrepõem são fundidas.
    Devolve [(x0, y0, x1, y1)] em px da planta, da nota (pico do mapa) mais alta para a mais baixa."""
    gh, gw = m.shape
    if not m.max() > 0:
        return []
    hot = m > frac * m.max()
    seen = np.zeros_like(hot)
    boxes = []
    for r0, c0 in zip(*np.nonzero(hot)):
        if seen[r0, c0]:
            continue
        stack, rs, cs = [(r0, c0)], [], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            rs.append(r)
            cs.append(c)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < gh and 0 <= cc < gw and hot[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        x0, x1 = (min(cs) - pad) / gw * W, (max(cs) + 1 + pad) / gw * W
        y0, y1 = (min(rs) - pad) / gh * H, (max(rs) + 1 + pad) / gh * H
        if x1 - x0 < min_px:
            x0, x1 = (x0 + x1) / 2 - min_px / 2, (x0 + x1) / 2 + min_px / 2
        if y1 - y0 < min_px:
            y0, y1 = (y0 + y1) / 2 - min_px / 2, (y0 + y1) / 2 + min_px / 2
        if x0 < 0:
            x0, x1 = 0.0, x1 - x0
        if y0 < 0:
            y0, y1 = 0.0, y1 - y0
        if x1 > W:
            x0, x1 = max(0.0, x0 - (x1 - W)), float(W)
        if y1 > H:
            y0, y1 = max(0.0, y0 - (y1 - H)), float(H)
        boxes.append([x0, y0, x1, y1, float(m[rs, cs].max())])
    merged = True
    while merged:
        merged, out = False, []
        for b in boxes:
            for o in out:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    o[:] = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3]), max(b[4], o[4])]
                    merged = True
                    break
            else:
                out.append(list(b))
        boxes = out
    boxes.sort(key=lambda b: -b[4])
    return [(int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))) for b in boxes]


class BackgroundCrops:
    """--gate bg: patches adaptativos ANTES do VLM. O DINOv2 descreve cada patch (14 px) da planta; patches de plantas do
    treino longe de qualquer caixa formam o banco de FUNDO (papel, linhas, texto); a nota de um patch é a distância ao
    fundo mais parecido. Os --bg-top % de nota mais alta viram manchas -> crops (margem --bg-pad patches, lado mínimo
    --bg-min px da planta), fundidos quando se sobrepõem. Não depende da classe: um cálculo por planta."""
    P, TILE = 14, 37

    def __init__(self, a, kw, out):
        import torch
        from transformers import AutoModel
        self.torch, self.a, self.kw = torch, a, kw
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModel.from_pretrained(a.bg_model).to(self.dev).eval()
        self.model = m.half() if self.dev == "cuda" else m
        # tamanho do patch vem do modelo: 14 no DINOv2, 16 no DINOv3; blocos de ~518 px
        self.P = int(getattr(m.config, "patch_size", 14))
        self.TILE = max(1, 518 // self.P)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.lock = threading.Lock()
        self.bank = None
        self.out = out
        if getattr(a, "bg_score", "bank") in ("rarity", "cluster", "attn"):   # zero-shot: sem banco, sem treino, sem anotação
            return
        key = json.dumps([a.bg_model, a.bg_scale, a.bg_train_ann, a.bg_n_train, a.bg_bank, kw])
        p = out / f"bg_bank_{hashlib.md5(key.encode()).hexdigest()[:10]}.pt"
        if p.exists():
            self.bank = torch.load(p).to(self.dev, self.model.dtype)
        else:
            t0 = time.perf_counter()
            self.bank = self._build_bank()
            out.mkdir(parents=True, exist_ok=True)
            torch.save(self.bank.cpu(), p)
            print(f"banco de fundo: {len(self.bank)} patches de {a.bg_n_train} plantas do treino "
                  f"({time.perf_counter() - t0:.0f}s), salvo em {p}", flush=True)

    def _prep(self, img):
        s, P = self.a.bg_scale, self.P
        img = img.resize((max(P, int(img.width * s)), max(P, int(img.height * s))), Image.LANCZOS)
        gw, gh = img.width // P, img.height // P
        return img.crop((0, 0, gw * P, gh * P)), gw, gh

    def _feats(self, img):
        torch, P, T = self.torch, self.P, self.TILE
        img, gw, gh = self._prep(img)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)
        x = (x - self.mean) / self.std
        out = None
        with torch.no_grad():
            for ty in range(0, gh, T):
                for tx in range(0, gw, T):
                    th, tw = min(T, gh - ty), min(T, gw - tx)
                    t = x[:, ty * P:(ty + th) * P, tx * P:(tx + tw) * P][None].to(self.dev, self.model.dtype)
                    o = self.model(pixel_values=t).last_hidden_state[0, -th * tw:].float()
                    if out is None:
                        out = torch.zeros(gh, gw, o.shape[-1])
                    out[ty:ty + th, tx:tx + tw] = o.view(th, tw, -1).cpu()
        return torch.nn.functional.normalize(out, dim=-1)

    def _build_bank(self):
        torch, a, P = self.torch, self.a, self.P
        coco = json.load(open(a.bg_train_ann))
        pool = list(coco["images"])
        random.Random(0).shuffle(pool)
        bank = []
        for im in pool[:a.bg_n_train]:
            with Image.open(E.resolve_img(im["file_name"], [None, Path(a.bg_train_ann).parent])) as src:
                img = src.convert("RGB")
            W0, H0 = img.size
            f = self._feats(img.crop((0, 0, int(W0 * self.kw), H0)))
            gh, gw = f.shape[:2]
            sx, sy = W0 * a.bg_scale / 1000, H0 * a.bg_scale / 1000
            near = np.zeros((gh, gw), bool)
            for x in E.load_coco(coco, im["id"]):   # célula que toca uma caixa (com 1 patch de margem) não é fundo
                b = x["bbox"]
                near[max(0, int(b[1] * sy // P) - 1):int(b[3] * sy // P) + 2,
                     max(0, int(b[0] * sx // P) - 1):int(b[2] * sx // P) + 2] = True
            bg = f[torch.from_numpy(~near)]
            bank.append(bg[torch.randperm(len(bg))[:min(len(bg), a.bg_bank // a.bg_n_train)]])
        return torch.cat(bank).to(self.dev, self.model.dtype)

    def _rarity(self, f, k, R):
        """Zero-shot: 1 - semelhança média com os k patches mais parecidos DA MESMA IMAGEM, ignorando os que estão a
        até R patches de distância (para o próprio símbolo não contar). Fundo tem milhares de gêmeos -> nota baixa."""
        torch = self.torch
        gh, gw, D = f.shape
        X = f.view(-1, D).to(self.dev, self.model.dtype)
        N = len(X)
        out = torch.empty(N)
        ys, xs = torch.arange(N, device=self.dev) // gw, torch.arange(N, device=self.dev) % gw
        with torch.no_grad():
            for i in range(0, N, 2048):
                r = torch.arange(i, min(N, i + 2048), device=self.dev)
                s = (X[r] @ X.T).float()
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        yy, xx = ys[r] + dy, xs[r] + dx
                        ok = (yy >= 0) & (yy < gh) & (xx >= 0) & (xx < gw)
                        s[torch.nonzero(ok).squeeze(1), (yy * gw + xx)[ok]] = -2.0
                out[i:i + len(r)] = s.topk(min(k, N - 1), dim=1).values.mean(1).cpu()
        return (1 - out).view(gh, gw).numpy()

    CLUSTER_Q = ("Here are {n} small pieces cut from one large image. Each piece is centered on a point marked by a "
                 "small red square: " + MEDIA + "\nIn most pieces, is the red square on a distinct object or symbol "
                 "(line drawings of symbols count as symbols), rather than on empty background, on the middle of a long "
                 "line, or on text? Answer Yes or No.")

    OVERLAY_Q = ("Here is a large image in which some regions are highlighted in red: " + MEDIA + "\nDo the red "
                 "highlights mostly mark distinct objects or symbols (line drawings of symbols count as symbols), rather "
                 "than empty background, long lines, or blocks of text? Answer Yes or No.")

    OVERLAY_Q_CLS = ("Here is a large image in which some regions are highlighted in red: " + MEDIA + "\nWe are looking "
                     "for objects of these kinds: {lst}.\nDo the red highlights mostly mark objects of these kinds (or "
                     "parts of them)? Answer Yes or No.")

    BOTH_Q = ("Image 1 is a large image in which some regions are lightly highlighted in red: " + MEDIA + "\nImage 2 "
              "shows close-ups of some of those highlighted regions; in each close-up, the highlighted spot is at the "
              "centre, inside a small red square: " + MEDIA + "\n{what}Looking mainly at the close-ups, are the "
              "highlighted regions mostly {target}? Answer Yes or No.")

    def _cluster_overlay_light(self, plan, lab, j, side=1536):
        """A imagem inteira, em cores, com os patches do grupo j levemente avermelhados (o conteúdo continua visível)."""
        base = plan.copy()
        base.thumbnail((side, side))
        mask = Image.fromarray(np.uint8(255 * (lab == j))).resize(base.size, Image.NEAREST)
        return Image.composite(Image.new("RGB", base.size, (255, 0, 0)), base, mask.point(lambda v: int(v * 0.4)))

    def _cluster_overlay(self, plan, lab, j, side=1536):
        """A imagem inteira (reduzida, em cinza claro) com os patches do grupo j pintados de vermelho."""
        base = plan.convert("L").convert("RGB")
        base.thumbnail((side, side))
        mask = Image.fromarray(np.uint8(255 * (lab == j))).resize(base.size, Image.NEAREST)
        red = Image.new("RGB", base.size, (255, 0, 0))
        light = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.35)
        return Image.composite(red, light, mask.point(lambda v: int(v * 0.75)))

    def cluster_p(self, plan, lab, j, gh, gw, ask=None):
        """P(Yes) do grupo j. Com --bg-cluster-view max, pergunta nas visões 'both' (imagem inteira + closes) e 'sheet'
        (só closes) e fica com o maior: a imagem inteira reconhece objetos grandes, os closes os pequenos.
        ask(images, prompt) -> P(Yes) ou None."""
        views = ["both", "sheet"] if getattr(self.a, "bg_cluster_view", "overlay") == "max" else [None]
        best = None
        for v in views:
            ims, prompt = self._cluster_image(plan, lab, j, gh, gw, view=v)
            if ims is None:
                continue
            ims = ims if isinstance(ims, list) else [ims]
            p = ask(ims, prompt)
            if p is not None:
                best = p if best is None else max(best, p)
        return best

    def _cluster_image(self, plan, lab, j, gh, gw, view=None):
        """O que o VLM vê para julgar o grupo j, e o prompt: --bg-cluster-view overlay (imagem inteira com o grupo em
        vermelho) ou sheet (folha de exemplos de patches)."""
        if (lab == j).sum() == 0:
            return None, None
        view = view or getattr(self.a, "bg_cluster_view", "overlay")
        if view == "both":   # onde (imagem inteira) + o quê (closes), numa pergunta só
            sheet, _ = self._cluster_sheet(plan, lab, j, gh, gw)
            if getattr(self.a, "bg_cluster_ask", "generic") == "classes":
                lst = ", ".join(c.strip().replace("-", " ").replace("_", " ") for c in self.a.classes.split(",") if c.strip())
                what, target = f"We are looking for objects of these kinds: {lst}.\n", "objects of these kinds (or parts of them)"
            else:
                what, target = "", ("distinct objects or symbols (line drawings of symbols count as symbols), rather than "
                                    "empty background, long lines, or text")
            return [self._cluster_overlay_light(plan, lab, j), sheet], \
                self.BOTH_Q.replace("{what}", what).replace("{target}", target)
        if view == "overlay":
            if getattr(self.a, "bg_cluster_ask", "generic") == "classes":   # a pergunta diz o que procuramos
                lst = ", ".join(c.strip().replace("-", " ").replace("_", " ") for c in self.a.classes.split(",") if c.strip())
                return self._cluster_overlay(plan, lab, j), self.OVERLAY_Q_CLS.replace("{lst}", lst)
            return self._cluster_overlay(plan, lab, j), self.OVERLAY_Q
        sheet, n = self._cluster_sheet(plan, lab, j, gh, gw)
        return sheet, self.CLUSTER_Q.replace("{n}", str(n))

    def _kmeans(self, X, k, iters=30, seed=0):
        """k-means esférico (cosseno) em X normalizado [N, D] -> grupo de cada linha, 0 = o maior."""
        torch = self.torch
        with torch.no_grad():
            g = torch.Generator(device=X.device).manual_seed(seed)
            C = X[torch.randperm(len(X), generator=g, device=X.device)[:1]]
            for _ in range(1, k):   # k-means++
                d = (1 - (X @ C.T).max(1).values).clamp_min(0) ** 2
                C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=g)]])
            for _ in range(iters):
                lab = (X @ C.T).argmax(1)
                for j in range(k):
                    m = lab == j
                    if m.any():
                        C[j] = torch.nn.functional.normalize(X[m].mean(0), dim=0)
            lab = (X @ C.T).argmax(1).cpu().numpy()
        order = np.argsort(-np.bincount(lab, minlength=k))
        remap = np.empty(k, int)
        remap[order] = np.arange(k)
        return remap[lab]

    def _cluster_sheet(self, plan, lab, j, gh, gw, n=24, seed=0):
        """Folha com até n patches do grupo j (com contexto de 2 patches em volta, centro contornado de vermelho)."""
        W, H = plan.size
        ys, xs = np.nonzero(lab == j)
        if len(ys) == 0:
            return None, 0
        pick = np.random.default_rng(seed).choice(len(ys), min(n, len(ys)), replace=False)
        pw, ph, T, cols = W / gw, H / gh, 200, 6
        sheet = Image.new("RGB", (cols * (T + 6), -(-len(pick) // cols) * (T + 6)), "white")
        for i, t in enumerate(pick):
            cx, cy = (xs[t] + 0.5) * pw, (ys[t] + 0.5) * ph
            c = plan.crop((int(cx - 3.5 * pw), int(cy - 3.5 * ph), int(cx + 3.5 * pw), int(cy + 3.5 * ph))).resize((T, T))
            ImageDraw.Draw(c).rectangle([T * 3 / 7, T * 3 / 7, T * 4 / 7, T * 4 / 7], outline=(255, 0, 0), width=3)
            sheet.paste(c, ((i % cols) * (T + 6), (i // cols) * (T + 6)))
        return sheet, len(pick)

    def _cluster_select(self, plan, f):
        """--bg-score cluster: k-means nos embeddings DESTA imagem; o VLM vê uma folha de exemplos de cada grupo e diz
        se são objetos/símbolos. Devolve 1.0 nos patches dos grupos aceitos e 0.0 no resto. Zero-shot."""
        a = self.a
        gh, gw, D = f.shape
        lab = self._kmeans(f.reshape(-1, D).to(self.dev).float(), a.bg_clusters, seed=0).reshape(gh, gw)
        size = np.bincount(lab.ravel(), minlength=a.bg_clusters) / lab.size
        ps = []
        def ask(ims, prompt):
            h = hashlib.md5()
            for im_ in ims:
                buf = io.BytesIO()
                im_.save(buf, "PNG")
                h.update(buf.getvalue())
            key = ["clusteryes", prompt, h.hexdigest()]
            return cached(self.out, key, lambda: yes_prob(chat(a, ims, prompt, 1, logprobs=True) or {}))

        for j in range(a.bg_clusters):
            p = self.cluster_p(plan, lab, j, gh, gw, ask)
            ps.append(p if p is not None else 0.0)
        ok = [j for j in range(a.bg_clusters) if size[j] <= a.bg_cluster_max]   # objetos são minoria da imagem
        keep = select_clusters(ps, size, a.bg_cluster_max, a.bg_cluster_tau, a.bg_cluster_floor, a.bg_cluster_top)
        print("    grupos: " + ", ".join(f"{j}:{100 * size[j]:.0f}%/P={ps[j]:.2f}" + ("*" if j in keep else "")
                                     for j in range(a.bg_clusters)) + "  (* = aceitos)", flush=True)
        return np.isin(lab, keep).astype(np.float32)

    def scores(self, plan):
        """Nota de cada patch [linhas, colunas]: banco = 1 - semelhança com o patch de fundo mais parecido do treino;
        rarity = raridade dentro da própria imagem (zero-shot); cluster = 1 nos grupos que o VLM aceitou (zero-shot)."""
        torch = self.torch
        with self.lock:
            f = self._feats(plan)
        if getattr(self.a, "bg_score", "bank") == "cluster":
            return self._cluster_select(plan, f)
        with self.lock:
            if self.bank is None:
                return self._rarity(f, self.a.bg_k, self.a.bg_radius)
            flat = f.view(-1, f.shape[-1])
            with torch.no_grad():
                sim = torch.cat([(flat[i:i + 4096].to(self.dev, self.bank.dtype) @ self.bank.T).max(1).values
                                 .float().cpu() for i in range(0, len(flat), 4096)])
        return (1 - sim).view(f.shape[:2]).numpy()

    def threshold(self, S):
        """Corte da nota: top = os --bg-top %% mais altos (igual para toda imagem); otsu = corte que melhor separa a
        distribuição das notas DESTA imagem em dois grupos; mad = mediana + --bg-z desvios robustos (MAD) desta imagem,
        ou seja, só o que é atípico para ela. otsu e mad marcam mais patches numa imagem cheia de objetos e menos numa
        vazia."""
        a = self.a
        if getattr(a, "bg_score", "bank") in ("cluster", "attn"):
            return 0.5   # a nota já é 0/1 (grupo aceito ou não)
        cut = getattr(a, "bg_cut", "top")
        if cut == "otsu":
            hist, edges = np.histogram(S, 256)
            p = hist / hist.sum()
            c = (edges[:-1] + edges[1:]) / 2
            w0 = np.cumsum(p)
            m0 = np.cumsum(p * c)
            w1, mt = 1 - w0, m0[-1]
            between = (mt * w0 - m0) ** 2 / np.maximum(w0 * w1, 1e-12)
            return float(c[int(np.argmax(between[:-1]))])
        if cut == "mad":
            med = float(np.median(S))
            return med + a.bg_z * 1.4826 * float(np.median(np.abs(S - med)))
        return float(np.percentile(S, 100 - a.bg_top))

    def labels(self, plan):
        """k-means (--bg-clusters grupos) nos embeddings desta planta: grupo de cada patch [linhas, colunas]."""
        with self.lock:
            f = self._feats(plan)
        gh, gw, D = f.shape
        return self._kmeans(f.reshape(-1, D).to(self.dev).float(), self.a.bg_clusters, seed=0).reshape(gh, gw)

    def crops(self, plan, S=None):
        """Crops (x0, y0, x1, y1) em px da planta. S: nota 0/1 já pronta por patch (ex.: grupos escolhidos pela
        atenção); sem S, usa self.scores()."""
        from scipy import ndimage
        a = self.a
        W, H = plan.size
        S = self.scores(plan) if S is None else S
        sel = S >= self.threshold(S)
        lab, nl = ndimage.label(sel, structure=np.ones((3, 3)))
        fx, fy = W / S.shape[1], H / S.shape[0]   # patch -> px da planta
        peak = ndimage.maximum(S, lab, np.arange(1, nl + 1)) if nl else []
        slices = ndimage.find_objects(lab)
        boxes = []
        for k in np.argsort(-np.asarray(peak)):   # da mancha mais forte para a mais fraca
            sl = slices[k]
            bx0, bx1, by0, by1 = sl[1].start * fx, sl[1].stop * fx, sl[0].start * fy, sl[0].stop * fy
            if any(b[0] <= bx0 and bx1 <= b[2] and b[1] <= by0 and by1 <= b[3] for b in boxes):
                continue   # a mancha já está inteira dentro de um crop: não cria outro
            x0, x1 = (sl[1].start - a.bg_pad) * fx, (sl[1].stop + a.bg_pad) * fx
            y0, y1 = (sl[0].start - a.bg_pad) * fy, (sl[0].stop + a.bg_pad) * fy
            if x1 - x0 < a.bg_min:
                x0, x1 = (x0 + x1 - a.bg_min) / 2, (x0 + x1 + a.bg_min) / 2
            if y1 - y0 < a.bg_min:
                y0, y1 = (y0 + y1 - a.bg_min) / 2, (y0 + y1 + a.bg_min) / 2
            if x0 < 0:
                x0, x1 = 0.0, x1 - x0
            if y0 < 0:
                y0, y1 = 0.0, y1 - y0
            if x1 > W:
                x0, x1 = max(0.0, x0 - (x1 - W)), float(W)
            if y1 > H:
                y0, y1 = max(0.0, y0 - (y1 - H)), float(H)
            boxes.append([x0, y0, x1, y1])
        M = a.bg_max if a.bg_max > 0 else float("inf")
        merged = True
        while merged:   # funde os crops que se sobrepõem, se o resultado não passar de --bg-max
            merged, out = False, []
            for b in boxes:
                for o in out:
                    u = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]
                    if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] and \
                            u[2] - u[0] <= M and u[3] - u[1] <= M:
                        o[:] = u
                        merged = True
                        break
                else:
                    out.append(list(b))
            boxes = out
        res = []
        for b in boxes:   # uma mancha maior que --bg-max vira janelas de --bg-max com 20% de sobreposição
            xs, ys = [b[0]], [b[1]]
            for v0, v1, vs in ((b[0], b[2], xs), (b[1], b[3], ys)):
                if v1 - v0 > M:
                    n = math.ceil((v1 - v0 - M) / (0.8 * M)) + 1
                    vs[:] = [v0 + i * (v1 - v0 - M) / (n - 1) for i in range(n)]
            for x0 in xs:
                for y0 in ys:
                    res.append([int(x0), int(y0), int(math.ceil(min(b[2], x0 + M))), int(math.ceil(min(b[3], y0 + M)))])
        return res

    def crops_grid(self, plan, S):
        """--bg-crop grid: grade global, alinhada à planta, de células de --bg-grid-cell px, sem sobreposição. Ficam
        só as células com pelo menos --bg-grid-min patches da área escolhida (máscara S). Cada célula ganha
        --bg-grid-margin px de margem de cada lado (dentro da planta), para não cortar objetos na borda."""
        a = self.a
        W, H = plan.size
        M = S >= 0.5
        gh, gw = M.shape
        fy, fx = H / gh, W / gw
        c, mg = a.bg_grid_cell, a.bg_grid_margin
        out = []
        for y0 in range(0, H, c):
            for x0 in range(0, W, c):
                x1, y1 = min(W, x0 + c), min(H, y0 + c)
                sub = M[int(y0 // fy):int(np.ceil(y1 / fy)), int(x0 // fx):int(np.ceil(x1 / fx))]
                if sub.sum() >= a.bg_grid_min:
                    out.append([max(0, x0 - mg), max(0, y0 - mg), min(W, x1 + mg), min(H, y1 + mg)])
        return out

    def crops_adaptive(self, plan, S):
        """--bg-crop adaptive: patches de tamanho adaptativo só dentro da área escolhida (máscara S), pela geometria,
        sem chamar o VLM. Quadtree: começa no retângulo de toda a área; cada nó encolhe para o retângulo da parte da
        área dentro dele (+ --bg-pad patches); vira patch final se o lado <= --bg-ad-max e (a área preenche
        >= --bg-ad-fill do nó, ou dividir faria pedaços menores que --bg-ad-min); senão divide (em grade com o
        mínimo de pedaços que cabem no máximo, ou em 2 x 2 se a área é esparsa), com --overlap, e descarta os
        pedaços sem nenhum patch da área. Patches finais menores que --bg-ad-min crescem até ele, em
        volta do centro, para o VLM ter contexto."""
        a = self.a
        W, H = plan.size
        M = S >= 0.5
        gh, gw = M.shape
        fy, fx = H / gh, W / gw
        out = []

        def visit(r0, c0, r1, c1, depth):
            sub = M[r0:r1, c0:c1]
            ys, xs = np.nonzero(sub)
            if not len(ys):
                return
            p = a.bg_pad
            fill = len(ys) / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))   # sem a margem
            r0, r1 = max(0, r0 + ys.min() - p), min(gh, r0 + ys.max() + 1 + p)
            c0, c1 = max(0, c0 + xs.min() - p), min(gw, c0 + xs.max() + 1 + p)
            side = max((c1 - c0) * fx, (r1 - r0) * fy)
            tol = 1 + a.overlap   # a sobreposição e a margem podem passar um pouco do máximo
            if depth >= 12 or (side <= a.bg_ad_max * tol and (fill >= a.bg_ad_fill or side / 2 < a.bg_ad_min)):
                x0, y0, x1, y1 = c0 * fx, r0 * fy, c1 * fx, r1 * fy
                for lo, hi, lim, k in ((x0, x1, W, 0), (y0, y1, H, 1)):
                    if hi - lo < a.bg_ad_min:   # pequeno demais: cresce em volta do centro, dentro da planta
                        c = (lo + hi) / 2
                        lo, hi = max(0.0, min(c - a.bg_ad_min / 2, lim - a.bg_ad_min)), 0
                        hi = min(lim, lo + a.bg_ad_min)
                    if k == 0:
                        x0, x1 = lo, hi
                    else:
                        y0, y1 = lo, hi
                out.append([int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))])
                return
            # divide: em grade se passa do máximo (o mínimo de pedaços que cabem), senão em 2 x 2 (área esparsa);
            # só divide um eixo se os pedaços continuarem >= --bg-ad-min; pedaços vizinhos se sobrepõem (--overlap)
            wpx, hpx = (c1 - c0) * fx, (r1 - r0) * fy
            if side > a.bg_ad_max * tol:
                nx, ny = int(np.ceil(wpx / a.bg_ad_max)), int(np.ceil(hpx / a.bg_ad_max))
            else:
                nx, ny = (2 if wpx / 2 >= a.bg_ad_min else 1), (2 if hpx / 2 >= a.bg_ad_min else 1)
            if nx * ny == 1:   # não dá para dividir sem passar do mínimo: fica como está
                out.append([int(c0 * fx), int(r0 * fy), int(np.ceil(c1 * fx)), int(np.ceil(r1 * fy))])
                return
            cw, ch = (c1 - c0) / nx, (r1 - r0) / ny
            ox, oy = a.overlap * cw / 2, a.overlap * ch / 2
            for i in range(ny):
                for j in range(nx):
                    ra, rb = r0 + i * ch - (oy if i else 0), r0 + (i + 1) * ch + (oy if i < ny - 1 else 0)
                    ca, cb = c0 + j * cw - (ox if j else 0), c0 + (j + 1) * cw + (ox if j < nx - 1 else 0)
                    visit(int(ra), int(ca), int(np.ceil(rb)), int(np.ceil(cb)), depth + 1)

        # cada área separada (pedaços a até --bg-hull-gap patches viram a mesma área) começa a sua própria divisão,
        # para a grade se ajustar a ela
        from scipy import ndimage
        g = getattr(a, "bg_hull_gap", 2)
        near = ndimage.binary_dilation(M, structure=np.ones((3, 3)), iterations=g) if g > 0 else M
        lab, n = ndimage.label(near, structure=np.ones((3, 3)))
        for sl in ndimage.find_objects(lab):
            visit(sl[0].start, sl[1].start, sl[0].stop, sl[1].stop, 0)
        # junta patches pequenos que se tocam (ou se sobrepõem) enquanto o retângulo da união couber em
        # --bg-ad-max: pedaços soltos e próximos viram um patch só, em vez de um patch mínimo para cada um
        out = [list(r) for r in out]
        merged = True
        while merged:
            merged = False
            out.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
            for i in range(len(out)):
                for j in range(i + 1, len(out)):
                    r, q = out[i], out[j]
                    if r[0] > q[2] or q[0] > r[2] or r[1] > q[3] or q[1] > r[3]:
                        continue   # não se tocam
                    u = [min(r[0], q[0]), min(r[1], q[1]), max(r[2], q[2]), max(r[3], q[3])]
                    if max(u[2] - u[0], u[3] - u[1]) <= a.bg_ad_max:
                        out = [x for k, x in enumerate(out) if k not in (i, j)] + [u]
                        merged = True
                        break
                if merged:
                    break
        uniq = []
        for r in out:   # tira patches repetidos ou contidos em outro
            if not any(u[0] <= r[0] and u[1] <= r[1] and r[2] <= u[2] and r[3] <= u[3] for u in uniq):
                uniq = [u for u in uniq if not (r[0] <= u[0] and r[1] <= u[1] and u[2] <= r[2] and u[3] <= r[3])] + [r]
        return uniq

    def crops_hull(self, plan, S):
        """--bg-crop hull: patches marcados a até --bg-hull-gap patches uns dos outros formam UMA área; áreas com
        menos de --bg-hull-min patches são descartadas; cada área vira o retângulo do seu convex hull (= o retângulo
        dos seus patches) + --bg-pad patches de margem. O tamanho sai da área: sem lado fixo. --bg-min > 0 impõe um
        lado mínimo; --bg-max > 0 corta áreas maiores em janelas de --bg-max (20% de sobreposição)."""
        from scipy import ndimage
        a = self.a
        W, H = plan.size
        sel = S >= 0.5
        g = a.bg_hull_gap
        near = ndimage.binary_dilation(sel, structure=np.ones((3, 3)), iterations=g) if g > 0 else sel
        lab, nl = ndimage.label(near, structure=np.ones((3, 3)))
        fx, fy = W / S.shape[1], H / S.shape[0]
        res = []
        for k in range(1, nl + 1):
            ys, xs = np.nonzero(sel & (lab == k))
            if len(ys) < a.bg_hull_min:
                continue
            x0, x1 = (xs.min() - a.bg_pad) * fx, (xs.max() + 1 + a.bg_pad) * fx
            y0, y1 = (ys.min() - a.bg_pad) * fy, (ys.max() + 1 + a.bg_pad) * fy
            if a.bg_min > 0:
                if x1 - x0 < a.bg_min:
                    x0, x1 = (x0 + x1 - a.bg_min) / 2, (x0 + x1 + a.bg_min) / 2
                if y1 - y0 < a.bg_min:
                    y0, y1 = (y0 + y1 - a.bg_min) / 2, (y0 + y1 + a.bg_min) / 2
            x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            M = a.bg_max if a.bg_max > 0 and a.bg_crop != "areas" else float("inf")   # areas: a mancha inteira
            xs_, ys_ = [x0], [y0]
            for v0, v1, vs in ((x0, x1, xs_), (y0, y1, ys_)):
                if v1 - v0 > M:
                    n = math.ceil((v1 - v0 - M) / (0.8 * M)) + 1
                    vs[:] = [v0 + i * (v1 - v0 - M) / (n - 1) for i in range(n)]
            for u in xs_:
                for v in ys_:
                    res.append([int(u), int(v), int(math.ceil(min(x1, u + M))), int(math.ceil(min(y1, v + M)))])
        return res


def select_clusters(ps, size, max_frac, tau, floor, top):
    """Grupos aceitos: os de P(Yes) >= tau, mais os `top` de maior P(Yes) que passem do piso `floor`. Grupos maiores que
    max_frac da imagem nunca entram. Se nenhum passar do piso, a imagem fica sem crops (não há objetos procurados)."""
    ok = [j for j in range(len(ps)) if size[j] <= max_frac]
    best = sorted((j for j in ok if ps[j] >= floor), key=lambda j: -ps[j])[:top]
    return sorted(set(best) | {j for j in ok if ps[j] >= tau})


_SAMPLING = {}


def model_sampling():
    """The served model's own recommended sampling (generation_config.json of --map-model, the same model)."""
    if not _SAMPLING:
        from transformers import GenerationConfig
        g_ = GenerationConfig.from_pretrained(_SAMPLING_MODEL[0])
        _SAMPLING.update({k: getattr(g_, k) for k in ("temperature", "top_p", "top_k") if getattr(g_, k, None) is not None})
        print(f"--loop-resample: sampling of {_SAMPLING_MODEL[0]}: {_SAMPLING}", flush=True)
    return dict(_SAMPLING)


_SAMPLING_MODEL = [None]


def same_size_run(boxes):
    """Longest run of consecutive boxes with exactly the same width and height (in the answer's own coordinates).
    A long run is a repetition loop: the model copies the size and the step of the previous box across the image
    (FINDINGS 4.31)."""
    best = cur = 0
    prev = None
    for b in boxes or []:
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            prev, cur = None, 0
            continue
        s_ = (b[2] - b[0], b[3] - b[1])
        cur = cur + 1 if s_ == prev else 1
        prev = s_
        best = max(best, cur)
    return best


def quadrants(r, overlap):
    x0, y0, x1, y1 = r
    w, h = (x1 - x0) / 2, (y1 - y0) / 2
    ox, oy = w * overlap, h * overlap
    return [(int(max(x0, x0 + j * w - ox)), int(max(y0, y0 + i * h - oy)),
             int(min(x1, x0 + (j + 1) * w + ox)), int(min(y1, y0 + (i + 1) * h + oy)))
            for i in range(2) for j in range(2)]


# ---------------- main ----------------

def main():
    global VERIFY, MULTI
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=["pid", "aerial", "image"], default="pid",
                    help="palavras dos prompts: pid = planta/símbolo de P&ID (padrão); aerial = imagem aérea/objeto")
    ap.add_argument("--ann", required=True, help="COCO de avaliação (ex.: pid_val_coco.json)")
    ap.add_argument("--valid", default=None, help="Pasta das imagens, se não for a do --ann")
    ap.add_argument("--classes", default="arrow,general,instrumentation,valve,inlet/outlet,pump,tank")
    ap.add_argument("--image", default=None, help="Só esta planta (file_name do COCO ou o final dele)")
    ap.add_argument("--per-class", type=int, default=10, help="Sem --image: N plantas por classe")
    ap.add_argument("--seed", type=int, default=None, help="Sorteia as plantas (sem: as primeiras do COCO)")
    ap.add_argument("--exclude", default=None,
                    help="plants_used.json do learn_grounded_prompts.py: essas plantas são puladas, para medir só em "
                         "plantas que nenhuma etapa de aprendizado usou (sem --image)")
    ap.add_argument("--shots", type=int, default=3, help="Crops de referência por classe (0 = nenhum)")
    ap.add_argument("--example-ann", default=None, help="COCO do treino, de onde vêm os crops (se --shots > 0)")
    ap.add_argument("--crop-pad", type=float, default=0.3)
    ap.add_argument("--crop-size", type=int, default=336)
    ap.add_argument("--desc", default=None, help="descriptions.json do learn_class_prompts.py")
    ap.add_argument("--keep-width", type=float, default=1.0, help="Usa só esta fração (esquerda) da largura")
    ap.add_argument("--view-side", type=int, default=1536, help="Lado maior (px) da imagem enviada para detecção")
    ap.add_argument("--bg-area-view", action="store_true",
                    help="(FINDINGS 4.51) with --bg-cover: an area of the chosen group larger than --bg-cover is still "
                         "covered by windows at full resolution, and is ALSO detected once as a whole (one window = the "
                         "area, reduced to --view-side), so objects larger than a window are seen complete. Uses the "
                         "area's extent (known), never the object size.")
    ap.add_argument("--bg-collage", action="store_true",
                    help="(FINDINGS 4.47) the chosen group's pieces (after --bg-cover, no --bg-pack/--bg-leaf-min) are cut "
                         "out at full resolution and placed side by side on canvases of at most --view-side px, separated "
                         "by --collage-gap px gray bars; one detection call per canvas. Boxes go back to their piece; a box "
                         "that is not >= 90%% inside one piece is dropped")
    ap.add_argument("--collage-gap", type=int, default=16, help="--bg-collage: width (px) of the gray bars between pieces")
    ap.add_argument("--bg-pieces", action="store_true",
                    help="(FINDINGS 4.49) control for --bg-collage: the same pieces (after --bg-cover, no --bg-pack, no "
                         "--bg-leaf-min), each in its own detection call, at the image's own scale (enlarged only by the "
                         "whole image's --view-upscale factor, max(1, --view-side / longer side))")
    ap.add_argument("--view-upscale", action="store_true",
                    help="detection only: a window smaller than --view-side is enlarged to it (LANCZOS) instead of "
                         "being sent at its own size; boxes are relative, so nothing else changes (FINDINGS 4.39-4.40)")
    ap.add_argument("--score-side", type=int, default=768, help="Lado maior (px) da imagem da pergunta Yes/No")
    ap.add_argument("--map-k", default="16,32,48,64",
                    help="--gate map: quantas regiões (as de nota mais alta) são detectadas; vários valores separados por vírgula")
    ap.add_argument("--map-model", default="Qwen/Qwen3-VL-8B-Instruct", help="--gate map: modelo do Hugging Face")
    ap.add_argument("--map-layers", default="20-26",
                    help="--gate map: camadas usadas no mapa; --bg-score attn sem --map-heads: média de todas as cabeças "
                         "destas camadas ('all' = todas; 'mid' = o terço do meio; zero-shot, sem escolher cabeças)")
    ap.add_argument("--map-heads", default=None,
                    help="--gate map: top_heads.json do head_analysis.py; o mapa usa só essas cabeças (modo xdesc) "
                         "em vez da média das camadas --map-layers")
    ap.add_argument("--map-n-heads", type=int, default=3, help="--map-heads: quantas cabeças usar")
    ap.add_argument("--map-contrast", action="store_true",
                    help="--gate map: mapa da classe MENOS a média dos mapas de todas as classes de --contrast-classes "
                         "na mesma planta (só a parte positiva): tira o que é comum a todas as descrições ('aqui tem "
                         "um símbolo') e deixa o que é específico da classe")
    ap.add_argument("--map-neutral", action="store_true",
                    help="--gate map: mapa da classe MENOS o mapa de uma consulta genérica (--neutral-desc: a mesma pergunta com "
                         "uma descrição que não é de nenhuma classe), só a parte positiva: tira o que o modelo põe em qualquer "
                         "consulta ('há símbolos aqui'). Sozinho ou junto com --map-contrast (aí os dois descontos se somam). "
                         "Custa uma passada a mais por planta")
    ap.add_argument("--neutral-desc", default="There are several symbols of different kinds in this drawing, such as shapes "
                    "connected to lines.", help="--map-neutral: a descrição da consulta genérica")
    ap.add_argument("--neutral-alpha", type=float, default=1.0, help="--map-neutral: peso do desconto")
    ap.add_argument("--blank-desc", default="An empty white area of the drawing, with no symbols and no lines.",
                    help="--map-variants com blank: a descrição da consulta sobre o espaço vazio (a mesma do viz_attention)")
    ap.add_argument("--blank-alpha", type=float, default=1.0, help="--map-variants com blank: peso do desconto")
    ap.add_argument("--structured", choices=["off", "grammar", "regex"], default="off",
                    help="Resposta de detecção RESTRITA no vLLM (saída estruturada, como a gramática do llama-server): "
                         "grammar = gramática EBNF; regex = a mesma resposta em regex. Liga --grammar sozinho. No início o "
                         "script confere se o servidor aplicou a restrição e para se não aplicou. Use junto com "
                         "--server-url do vLLM; sem isto (off) vale o comportamento de sempre")
    ap.add_argument("--no-detect", action="store_true",
                    help="Não chama o detector (nenhuma caixa): só decide as regiões (gate Yes/No ou mapa) e mede a COBERTURA: "
                         "% das regiões escolhidas com objeto e % dos objetos que caem nelas. Serve para comparar como cada método "
                         "ESCOLHE regiões sem depender de o detector acertar as caixas (os AP saem 0 por construção)")
    ap.add_argument("--gate-metrics", default=None,
                    help="--gate map: metrics.json de um run com --gate prob (o gate Yes/No) nas MESMAS plantas. Em cada classe, "
                         "cada mapa também detecta o mesmo número médio de regiões que o gate usou (regions_per_plan), e no fim "
                         "sai a tabela COMPARAÇÃO COM O GATE: AP50 do gate e de cada mapa, por classe")
    ap.add_argument("--map-variants", default="",
                    help="--gate map: VÁRIOS mapas no mesmo run, separados por vírgula: plain (o mapa da classe), contrast "
                         "(menos a média das classes), neutral (menos a consulta genérica), blank (menos a consulta do "
                         "espaço vazio) e combinações com + (ex.: plain,contrast,neutral,contrast+blank). Cada região é "
                         "detectada UMA vez (a união das K melhores de todos os mapas) e cada mapa tem sua tabela de K. "
                         "Sem isto: um mapa só, dado por --map-contrast / --map-neutral")
    ap.add_argument("--contrast-classes", default=None,
                    help="--map-contrast: classes usadas na média (padrão: as de --classes); todas precisam de descrição")
    ap.add_argument("--map-tau", default="",
                    help="--gate map: limiar adaptativo, um ou mais valores (ex.: 0.5,0.75,1.0): detecta toda região com "
                         "nota >= tau x nota média da planta. O número de regiões sai sozinho, planta por planta e classe "
                         "por classe (classes densas têm muitas regiões acima da média, esparsas têm poucas)")
    ap.add_argument("--map-cluster-z", default="",
                    help="--gate map: seleção por CLUSTERS de atenção, um ou mais valores de z (ex.: 2,3). Tokens com "
                         "atenção > média + z desvios do mapa formam clusters (manchas conectadas); detecta só as regiões "
                         "que contêm algum cluster, as com mais clusters primeiro. Poucos objetos -> poucos clusters -> "
                         "poucas regiões")
    ap.add_argument("--map-cluster-min", type=int, default=1, help="Tamanho mínimo (em tokens) de um cluster")
    ap.add_argument("--map-win", default="",
                    help="--gate map: JANELAS centradas nos clusters de atenção, um ou mais orçamentos (ex.: 8,16,32): "
                         "percorre os clusters do mais forte (maior massa) para o mais fraco; se o centro ainda não está "
                         "dentro de uma janela, cria uma janela de --map-win-size px centrada nele (cobrindo também os "
                         "centros vizinhos). Detecta nas janelas e reporta o resultado de cada orçamento")
    ap.add_argument("--map-win-size", type=int, default=768, help="Lado (pxB da planta) de cada janela")
    ap.add_argument("--map-win-z", type=float, default=2.0, help="z dos clusters usados para as janelas")
    ap.add_argument("--map-win-mode", choices=["fixed", "adaptive"], default="fixed",
                    help="--map-win: fixed = janelas de --map-win-size px; adaptive = patches do tamanho das manchas do "
                         "mapa (acima de --adapt-th x o máximo), com margem --adapt-pad e lado mínimo --adapt-min, "
                         "fundindo os que se sobrepõem. O orçamento de --map-win vira 'os N patches de pico mais alto'")
    ap.add_argument("--adapt-th", type=float, default=0.05, help="adaptive: limiar da mancha (fração do máximo do mapa)")
    ap.add_argument("--adapt-pad", type=int, default=2, help="adaptive: margem em células do mapa")
    ap.add_argument("--adapt-min", type=int, default=256, help="adaptive: lado mínimo (px da planta) do patch")
    ap.add_argument("--map-agg", choices=["max", "mean"], default="max",
                    help="--gate map: nota da região = ponto mais forte do mapa (max) ou atenção média dentro dela (mean)")
    ap.add_argument("--map-side", type=int, default=0, help="--gate map: lado maior (px) da planta no mapa (0 = inteira)")
    ap.add_argument("--box-verify", action="store_true",
                    help="Verifica cada caixa detectada: recorta o símbolo (margem --crop-pad) e pergunta 'isto é um "
                         "<classe>?'; o P(Yes) vira a confiança da caixa (em vez da nota da região)")
    ap.add_argument("--box-refine", action="store_true",
                    help="(off by default) before verification, ask the model for the tight box on the zoomed crop of each box")
    ap.add_argument("--verify-q", choices=["centre", "detpo"], default="centre",
                    help="--box-verify question: centre (ours: is the object in the centre a <class>?) or detpo (DetPO's "
                         "VQA score: is the <class> entirely inside the red box, and the only object? one box per call)")
    ap.add_argument("--verify-view", choices=["crop", "image"], default="crop",
                    help="--verify-q detpo: the box drawn on our zoomed crop (crop) or on the whole image (image, as DetPO)")
    ap.add_argument("--score-attn", action="store_true",
                    help="(off by default) final box score = verification P(Yes) x share of the class attention map "
                         "(the one that chose the windows) inside the box; no model call, no parameter (FINDINGS 4.36)")
    ap.add_argument("--verify-side", type=int, default=336, help="--box-verify: lado (px) do recorte enviado")
    ap.add_argument("--verify-workers", type=int, default=1,
                    help="--box-verify: perguntas em paralelo dentro de cada unidade (mesmas respostas, menos tempo)")
    ap.add_argument("--verify-batch", type=int, default=0,
                    help="--box-verify: N caixas por pergunta (mosaico numerado, resposta Y/N por caixa, P(Y) dos logprobs)")
    ap.add_argument("--verify-tile", type=int, default=224, help="--verify-batch: lado (px) de cada recorte no mosaico")
    ap.add_argument("--box-tau", type=float, default=None,
                    help="--box-verify: descarta caixas com P(Yes) abaixo disto (padrão: não descarta, só reordena)")
    ap.add_argument("--bg-train-ann", default=None, help="--gate bg: COCO do treino, de onde vem o banco de fundo")
    ap.add_argument("--bg-model", default="facebook/dinov2-base", help="--gate bg: modelo de features (Hugging Face)")
    ap.add_argument("--bg-scale", type=float, default=0.5, help="--gate bg: escala da planta antes do DINOv2")
    ap.add_argument("--bg-top", type=float, default=3.0, help="--gate bg, --bg-cut top: %% dos patches marcados")
    ap.add_argument("--bg-cut", choices=["top", "otsu", "mad"], default="top",
                    help="--gate bg: como cortar a nota. top = --bg-top %% fixo; otsu e mad = corte automático pela "
                         "distribuição das notas de cada imagem (sem porcentagem fixa)")
    ap.add_argument("--bg-z", type=float, default=5.0, help="--bg-cut mad: desvios robustos acima da mediana")
    ap.add_argument("--bg-pad", type=int, default=1, help="--gate bg: margem do crop, em patches")
    ap.add_argument("--bg-min", type=int, default=256, help="--gate bg: lado mínimo (px da planta) do crop")
    ap.add_argument("--bg-max", type=int, default=768,
                    help="--gate bg: lado máximo (px) de um crop; fusões maiores não acontecem e manchas maiores viram "
                         "janelas deste tamanho (0 = sem limite)")
    ap.add_argument("--bg-multi", action="store_true",
                    help="--bg-yesno: UMA pergunta por crop para todas as classes de --classes (em vez de uma por classe)")
    ap.add_argument("--bg-yesno", action="store_true",
                    help="--gate bg: pergunta Yes/No da classe em cada crop; detecta só onde P(Yes) >= --tau")
    ap.add_argument("--bg-n-train", type=int, default=20, help="--gate bg: plantas do treino no banco de fundo")
    ap.add_argument("--bg-bank", type=int, default=50000, help="--gate bg: patches no banco de fundo")
    ap.add_argument("--bg-clusters", type=int, default=8, help="--bg-score cluster: número de grupos (k-means)")
    ap.add_argument("--bg-cluster-tau", type=float, default=0.5,
                    help="--bg-score cluster: P(Yes) mínimo para aceitar um grupo como objetos")
    ap.add_argument("--bg-cluster-view", choices=["overlay", "sheet", "both", "max"], default="overlay",
                    help="--bg-score cluster: o VLM vê a imagem inteira com o grupo em vermelho (overlay) ou uma folha de "
                         "exemplos de patches (sheet)")
    ap.add_argument("--bg-cluster-ask", choices=["generic", "classes"], default="generic",
                    help="--bg-score cluster: generic = 'os destaques marcam objetos ou símbolos?'; classes = a pergunta "
                         "lista as classes de --classes ('marcam objetos destes tipos?')")
    ap.add_argument("--bg-cluster-floor", type=float, default=0.0,
                    help="--bg-score cluster: P(Yes) mínimo para um grupo entrar pelo ranking (abaixo disso, a imagem "
                         "pode ficar sem crops)")
    ap.add_argument("--bg-cluster-top", type=int, default=1,
                    help="--bg-score cluster: quantos grupos de maior P(Yes) (acima do piso) entram, além dos >= tau")
    ap.add_argument("--bg-cluster-max", type=float, default=0.3,
                    help="--bg-score cluster: grupos com mais que esta fração dos patches nunca são aceitos")
    ap.add_argument("--bg-grid-cell", type=int, default=768, help="grid: lado da célula da grade global (px da planta)")
    ap.add_argument("--bg-grid-margin", type=int, default=32,
                    help="grid: margem de cada lado da célula (px), para não cortar objetos na borda")
    ap.add_argument("--bg-grid-min", type=int, default=1,
                    help="grid: mínimo de patches da área escolhida dentro da célula para ela ficar")
    ap.add_argument("--bg-ask-max", type=float, default=2.0,
                    help="pyramid: só pergunta Yes/No em células de lado <= isto x --score-side; maiores só dividem")
    ap.add_argument("--bg-tau-hi", type=float, default=0.9,
                    help="pyramid: P(Yes) a partir do qual detecta na célula atual em vez de descer")
    ap.add_argument("--bg-crop", choices=["box", "hull", "areas", "adaptive", "grid", "pyramid", "masked"], default="box",
                    help="--bg-score attn: box = um crop por mancha, com lado entre --bg-min e --bg-max (antigo); "
                         "hull = manchas próximas viram uma área, crop = retângulo do convex hull + --bg-pad; "
                         "adaptive = patches de tamanho adaptativo só dentro da área escolhida (quadtree pela máscara); "
                         "grid = células de uma grade global que tocam a área escolhida; "
                         "pyramid = da planta inteira, divide em 4 onde a área aparece; a pergunta barata decide "
                         "descartar, detectar ali (P(Yes) >= --bg-tau-hi) ou descer")
    ap.add_argument("--bg-ad-max", type=int, default=768, help="adaptive: lado máximo do patch (px da planta)")
    ap.add_argument("--bg-ad-min", type=int, default=256, help="adaptive: lado mínimo do patch (px da planta)")
    ap.add_argument("--bg-ad-fill", type=float, default=0.5,
                    help="adaptive: para de dividir quando a área preenche pelo menos isto do patch")
    ap.add_argument("--bg-hull-gap", type=int, default=2,
                    help="--bg-crop hull: manchas a até tantos patches umas das outras viram a mesma área")
    ap.add_argument("--bg-hull-min", type=int, default=3,
                    help="--bg-crop hull: áreas com menos patches marcados que isso são descartadas (pontos soltos)")
    ap.add_argument("--bg-zoom", action="store_true",
                    help="--gate bg: em vez de detectar direto no crop, faz o zoom do gate dentro dele: divide em 4, "
                         "pergunta Yes/No (pergunta do gate, só a classe) em cada pedaço e desce nos que passam, até o "
                         "pedaço ter no máximo --bg-zoom-leaf px; detecta nas folhas")
    ap.add_argument("--bg-zoom-leaf", type=int, default=None,
                    help="--bg-zoom: lado máximo da folha, em px da planta (padrão: --view-side, a resolução original "
                         "na detecção)")
    ap.add_argument("--prior-ratio", type=float, default=0.0,
                    help="--gate prob: poda pela atenção (TAD com --bg-map tad) antes da pergunta: célula com "
                         "estatística < isto é descartada sem pergunta. 0 = desligado")
    ap.add_argument("--prior-stat", choices=["peak", "mass"], default="peak",
                    help="--prior-ratio: peak = máximo do mapa na célula / média da imagem; "
                         "mass = fração da atenção na célula / fração da área")
    ap.add_argument("--unit-order", choices=["class", "image"], default="class",
                    help="class: every image for one class, then the next class (default); image: every class of one "
                         "image in a row. Same units and same calls; only the order changes (prefix-cache reuse)")
    ap.add_argument("--cache-from", nargs="*", default=[], help="pastas de outras rodadas: cache só de leitura")
    ap.add_argument("--self-exemplar", action="store_true",
                    help="--gate bg: segunda chance zero-shot. As caixas do próprio pipeline confirmadas na verificação "
                         "(P(Yes) >= --se-tau) viram protótipos do DINO; onde há patches parecidos (>= quantil --se-q da "
                         "similaridade dentro das sementes) fora de qualquer predição, detecta de novo numa janela de "
                         "--se-win px (até --se-max janelas). Nenhum rótulo é usado.")
    ap.add_argument("--se-tau", type=float, default=0.9, help="--self-exemplar: confiança mínima de uma semente")
    ap.add_argument("--se-max-seeds", type=int, default=30, help="--self-exemplar: máximo de sementes (as mais confiantes)")
    ap.add_argument("--se-q", type=float, default=0.5,
                    help="--self-exemplar: limiar = este quantil da similaridade dos patches dentro das sementes")
    ap.add_argument("--se-win", type=int, default=768, help="--self-exemplar: lado (px) da janela de detecção extra")
    ap.add_argument("--se-max", type=int, default=16, help="--self-exemplar: máximo de janelas extras por imagem e classe")
    ap.add_argument("--bg-cover", type=int, default=0,
                    help="--bg-crop areas: mancha com lado > isto (px) vira várias janelas (lado <= isto) que seguem a "
                         "forma dela, cada uma encolhida aos patches do grupo que cobre; 0 = desligado (retângulo único)")
    ap.add_argument("--bg-pack", type=int, default=0,
                    help="--bg-crop areas: junta manchas vizinhas enquanto o retângulo da união tiver lado <= isto (px); "
                         "cada grupo recebe uma pergunta e uma detecção. 0 = desligado")
    ap.add_argument("--bg-leaf-min", type=int, default=0,
                    help="--bg-zoom/areas: lado mínimo (px) da janela de detecção na folha (contexto). 0 = desligado")
    ap.add_argument("--bg-ctx", type=float, default=None,
                    help="(FINDINGS 4.52) replaces the fixed --bg-leaf-min: each detection window gets a context margin "
                         "relative to its own size; its side becomes (1 + 2 x this) x the window's longest side (the "
                         "region fills the central part), never more than --view-side (the budget per call, so the window "
                         "is never reduced), inside the image. With --view-upscale the window is then enlarged to "
                         "--view-side: the smaller the region, the larger the zoom.")
    ap.add_argument("--bg-zoom-pad", type=int, default=None,
                    help="--bg-zoom/areas: margem (patches) ao recortar cada pedaço no retângulo do grupo (padrão: --bg-pad)")
    ap.add_argument("--bg-zoom-depth", type=int, default=4, help="--bg-zoom: níveis máximos de zoom dentro do crop")
    ap.add_argument("--bg-choose", choices=["attn", "mosaic", "combo"], default="attn",
                    help="como escolher o grupo (--bg-score attn): attn = maior atenção média; mosaic = uma pergunta ao "
                         "VLM com um mosaico dos grupos (mosaic_lib); combo = P(mosaico) x (alpha + atenção normalizada)")
    ap.add_argument("--mosaic-alpha", type=float, default=0.1, help="--bg-choose combo: peso mínimo da atenção")
    ap.add_argument("--mosaic-sample", choices=["attn", "spread", "mix"], default="attn")
    ap.add_argument("--mosaic-domain", default=None,
                    help="palavra do domínio no prompt do mosaico (padrão: aerial image | P&ID | photo)")
    ap.add_argument("--bg-attn-top", type=int, default=2,
                    help="--bg-score attn: quantos grupos de maior atenção média (por classe) viram crops")
    ap.add_argument("--bg-attn-ratio", type=float, default=0.0,
                    help="--bg-score attn: > 0 liga o grupo adaptativo: sempre o 1º grupo; os seguintes (até "
                         "--bg-attn-top) só entram se a nota deles for >= ratio * nota do 1º")
    ap.add_argument("--coords", choices=["norm", "abs"], default="norm",
                    help="detection box format: norm = 0..1000 of the image (Qwen3-VL); abs = pixels of the image as "
                         "the model sees it, sent resized to multiples of 28 (Qwen2.5-VL)")
    ap.add_argument("--det-prompt", choices=["pipeline", "qwen25"], default="pipeline",
                    help="detection prompt: pipeline = DETECT (0..1000 or pixels, box grammar); qwen25 = Qwen2.5-VL's "
                         "documented grounding prompt, free JSON (use with --coords abs)")
    ap.add_argument("--token-px", type=int, default=32,
                    help="image-token side in px for the token counts (Qwen3-VL 32, Qwen2.5-VL 28)")
    ap.add_argument("--bg-union-attn", action="store_true",
                    help="--bg-choose combo: if the attention's own top group differs from the mosaic x attention "
                         "choice, keep both (the mosaic only sees 4 tiles per group; FINDINGS 4.25)")
    ap.add_argument("--bg-map", choices=["mean", "tad", "gt"], default="mean",
                    help="--bg-score attn: mean = média das cabeças das camadas --map-layers (antigo); tad = TAD do HiDe: "
                         "um mapa por palavra da descrição, suavizado (--tad-sigma), min-max, menos a média dos mapas das "
                         "palavras de um prompt genérico (--tad-search, o sink/fundo); mapa = média das partes positivas; "
                         "gt = as caixas do GT no lugar do mapa (teto: grupo com maior fração dentro das caixas)")
    ap.add_argument("--bg-piece-top", type=int, default=0,
                    help="--bg-score attn: só os N pedaços (crops) com mais atenção dentro do grupo escolhido (0 = todos)")
    ap.add_argument("--bg-piece-mass", type=float, default=1.0,
                    help="--bg-score attn: pedaços em ordem de atenção até somar esta fração da atenção do(s) grupo(s) "
                         "(1.0 = todos); com --bg-piece-top, vale o que parar antes")
    ap.add_argument("--tad-sigma", type=float, default=3.0, help="--bg-map tad: sigma da gaussiana (em tokens do mapa)")
    ap.add_argument("--tad-search", default="Write a general description of the image.",
                    help="--bg-map tad: prompt genérico cujo mapa médio é subtraído (fundo/sink)")
    ap.add_argument("--bg-score", choices=["bank", "rarity", "cluster", "attn"], default="bank",
                    help="--gate bg: bank = distância ao fundo do treino (usa GT do treino); rarity = raridade dentro "
                         "da própria imagem (zero-shot, sem treino nem anotação)")
    ap.add_argument("--bg-k", type=int, default=5, help="--bg-score rarity: vizinhos usados na raridade")
    ap.add_argument("--bg-radius", type=int, default=2, help="--bg-score rarity: raio (patches) ignorado ao redor")
    ap.add_argument("--gate", choices=["prob", "none", "map", "bg"], default="prob",
                    help="prob = pergunta Yes/No antes de explorar regiões abaixo de --min-depth; "
                         "none = sem pergunta, toda região é dividida até --max-depth")
    ap.add_argument("--detect-at", choices=["end", "all"], default="end",
                    help="end = detecta só onde a árvore para; all = detecta em toda região explorada")
    ap.add_argument("--keep-from", choices=["all", "deepest"], default="all",
                    help="(com --detect-at all) deepest = descarta a caixa cujo centro está numa região mais funda "
                         "que também foi detectada (aquela área foi vista de novo com mais resolução)")
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True,
                    help="Força a resposta de detecção com gramática (--no-grammar: resposta livre)")
    ap.add_argument("--min-depth", type=int, default=1, help="Até esta profundidade não há pergunta (tudo é explorado)")
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.3, help="P(Yes) mínimo para explorar uma região")
    ap.add_argument("--overlap", type=float, default=0.2, help="Sobreposição entre quadrantes")
    ap.add_argument("--loop-split", type=int, default=0,
                    help="(off by default) a detection answer with --loop-run consecutive boxes of identical width and "
                         "height is a repetition loop: drop it and detect the window's 4 quadrants instead, up to this "
                         "many levels deep (FINDINGS 4.31)")
    ap.add_argument("--loop-run", type=int, default=8, help="run length that marks a repetition loop (--loop-split)")
    ap.add_argument("--loop-resample", type=int, default=0,
                    help="(off by default) when a detection answer loops (--loop-run identical consecutive boxes), ask "
                         "the same window again with the model's recommended sampling, up to this many seeds (FINDINGS 4.31)")
    ap.add_argument("--image-first", action="store_true",
                    help="(off by default) detection prompt with the window image BEFORE the text (Qwen3-VL-8B finds "
                         "3.6x more objects this way; the 27B finds fewer: FINDINGS 4.31)")
    ap.add_argument("--split-detect", action="store_true",
                    help="dividir antes de detectar: cada janela-folha é detectada nos seus 4 quadrantes (--overlap, a "
                         "mesma sobreposição do full) EM VEZ de na janela inteira; quadrante sem patch do grupo escolhido "
                         "sai sem chamada; sem Yes/No extra")
    ap.add_argument("--cont-rounds", type=int, default=0,
                    help="continuação da lista: depois da resposta de cada janela, na MESMA conversa, pede os objetos que "
                         "faltam; para quando o modelo responde [] ou nada novo (IoU > 0.5 com as já listadas). Este "
                         "número é só o teto de segurança de rodadas. 0 = desligado")
    ap.add_argument("--resid-tau", type=float, default=0.0,
                    help="(off by default) after each detection window, also detect its quadrants whose share of the "
                         "chosen group's class attention left uncovered by the window's boxes is above this (e.g. 0.02)")
    ap.add_argument("--second-look", choices=["none", "quad", "quad-yn", "flip"], default="none",
                    help="cada janela de detecção é vista de novo: quad = pelos 4 quadrantes (zoom), sempre; "
                         "quad-yn = só os quadrantes com patch do grupo escolhido que passam no Yes/No (--tau), "
                         "como o zoom do full; flip = a mesma janela espelhada (mesma escala, sem zoom)")
    ap.add_argument("--edge-margin", type=float, default=0.0, help="(desligado por padrão) descarta caixas a menos disto (0..1000) de uma borda interna")
    ap.add_argument("--nms", type=float, default=0.5, help="IoU do NMS; 0 = sem NMS")
    ap.add_argument("--neg", action="store_true",
                    help="procura cada classe em TODAS as imagens escolhidas, inclusive as que não a contêm "
                         "(protocolo padrão de detecção: falsos positivos nas imagens sem a classe contam)")
    ap.add_argument("--n-images", type=int, default=0,
                    help="usa só as N primeiras imagens do sorteio (--seed); com --neg, todas as classes em cada uma")
    ap.add_argument("--min-inst", type=int, default=0, help="só unidades com pelo menos N objetos da classe na imagem")
    ap.add_argument("--only-unit", default="", help="só estas unidades: 'sufixo_do_arquivo::classe', separadas por vírgula")
    ap.add_argument("--skip-unit", default="",
                    help="unidades a pular, 'sufixo_do_arquivo::classe' separados por vírgula")
    ap.add_argument("--bg-ask-tau", type=float, default=None,
                    help="--bg-yesno: limiar da pergunta Sim/Não na janela da mancha (padrão: --tau). Mais baixo = só "
                         "descarta janelas em que o VLM tem certeza de que não há a classe")
    ap.add_argument("--verify-dedup", action="store_true",
                    help="--box-verify: antes de verificar, junta as caixas repetidas (IoU > --nms, como o NMS final) e "
                         "verifica só uma por grupo; as outras recebem a mesma confiança (o NMS final as remove)")
    ap.add_argument("--prune-image", choices=["none", "margins", "carve"], default="none",
                    help="Tira o espaço em branco da região antes de enviar (mesma escala, menos tokens). "
                         "margins = recorta no desenho; carve = também encolhe faixas brancas internas")
    ap.add_argument("--prune-on", choices=["detect", "both"], default="detect",
                    help="--prune-image só na detecção ou também nas perguntas Yes/No")
    ap.add_argument("--prune-min-gap", type=int, default=40, help="carve: faixas brancas maiores que isto (px) encolhem")
    ap.add_argument("--prune-keep-gap", type=int, default=16, help="carve: largura (px) que a faixa encolhida mantém")
    ap.add_argument("--prune-ink", type=int, default=200, help="Pixel mais escuro que isto (0..255) conta como desenho")
    ap.add_argument("--backend", choices=["llama", "hf"], default="llama",
                    help="llama = detecção/P(Yes)/verificação no llama-server; hf = tudo no modelo do Hugging Face "
                         "(--map-model), o mesmo do mapa de atenção: um modelo só para tudo (sem gramática; mais lento)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--server-url", default="http://localhost:8080")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default="results_rzoom")
    ap.add_argument("--vis", action="store_true",
                    help="Salva uma imagem por (planta, classe) em <out>/vis; com --gate map, também o mapa em <out>/vis_map")
    a = ap.parse_args()
    _SAMPLING_MODEL[0] = a.map_model   # --loop-resample reads this model's recommended sampling
    TOKEN_PX[0] = a.token_px
    CACHE_FROM[:] = a.cache_from or []
    if a.bg_zoom_leaf is None:
        a.bg_zoom_leaf = a.view_side
    noun = "plan"
    if a.domain in ("aerial", "image"):   # mesmos prompts, trocando só as palavras do domínio
        noun = "aerial image" if a.domain == "aerial" else "image"
        VERIFY = VERIFY.replace("piece of the plan, with one symbol", f"piece of the {noun}, with one object") \
                       .replace("is the symbol in the centre", "is the object in the centre")
        MULTI = MULTI.replace("These are the symbol classes of a P&ID (piping and instrumentation diagram):",
                              f"These are object classes that can appear in an {noun}:" if a.domain == "aerial"
                              else "These are object classes that can appear in an image:") \
                     .replace("one symbol of that class", "one object of that class")
    if a.shots > 0 and not a.example_ann:
        sys.exit("--shots > 0 precisa de --example-ann (ou use --shots 0)")
    if a.structured != "off":
        if a.backend != "llama":
            sys.exit("--structured vale para o servidor (--backend llama, que também serve o vLLM)")
        if not a.grammar:
            print("--structured liga a restrição da resposta: --no-grammar foi ignorado", flush=True)
        a.grammar = True
        if not a.no_detect and not os.environ.get("CACHE_ONLY"):   # o teste: pede um texto qualquer; com a restrição, só pode sair uma lista de caixas
            ch_ = chat(a, [], "Write a short greeting.", 60, grammar=GRAMMAR_BOXES)
            txt_ = ((ch_ or {}).get("message") or {}).get("content") or ""
            if not re.fullmatch(r"\[(?:\[\d+,\d+,\d+,\d+\](?:,\[\d+,\d+,\d+,\d+\])*)?\]", txt_.strip()):
                sys.exit(f"--structured {a.structured}: o servidor NÃO aplicou a restrição (resposta ao teste: {txt_[:80]!r}). "
                         f"Tente --structured {'regex' if a.structured == 'grammar' else 'grammar'}, ou rode sem --structured.")
            print(f"--structured {a.structured}: o servidor aplica a restrição (resposta ao teste: {txt_.strip()})", flush=True)
    if a.backend == "hf":
        if a.gate == "map" and not a.map_heads:
            sys.exit("--backend hf com --gate map precisa de --map-heads (um modelo só, carregado uma vez)")
        if a.workers != 1:
            sys.exit("--backend hf: use --workers 1 (um modelo na GPU)")
        _BACKEND["tag"] = f"hf:{a.map_model}"
    map_ks = sorted({int(k) for k in a.map_k.split(",") if k.strip()}) if a.gate == "map" else []
    map_taus = sorted({float(t) for t in a.map_tau.split(",") if t.strip()}) if a.gate == "map" else []
    map_zs = sorted({float(z) for z in a.map_cluster_z.split(",") if z.strip()}) if a.gate == "map" else []
    map_wins = sorted({int(n) for n in a.map_win.split(",") if n.strip()}) if a.gate == "map" else []
    if a.gate == "map" and not a.desc:
        sys.exit("--gate map precisa de --desc (o mapa vem das palavras da descrição)")
    if a.map_contrast and not a.map_heads:
        sys.exit("--map-contrast precisa de --map-heads")
    if a.map_neutral and not a.map_heads:
        sys.exit("--map-neutral precisa de --map-heads")
    if a.map_variants.strip():
        variants = list(dict.fromkeys(v.strip() for v in a.map_variants.split(",") if v.strip()))
    else:   # um mapa só, como antes
        variants = ["+".join(n for n, on in (("contrast", a.map_contrast), ("neutral", a.map_neutral)) if on) or "plain"]
    for v in variants:
        comps = [] if v == "plain" else v.split("+")
        if any(x not in ("contrast", "neutral", "blank") for x in comps):
            sys.exit(f"--map-variants: '{v}' inválido; use plain ou combinações de contrast, neutral e blank com +")
        if comps and a.gate == "map" and not a.map_heads:
            sys.exit(f"--map-variants: '{v}' precisa de --map-heads")
    use_contrast = any("contrast" in v.split("+") for v in variants)

    gate_k, gate_ap, gate_cov_ref = {}, {}, {}
    if a.gate_metrics:
        gm_ = json.load(open(a.gate_metrics))
        gate_cov_ref = {E.norm_label(c_): v_ for c_, v_ in gm_.get("gate_coverage", {}).items()}
        for c_, v_ in gm_.items():
            if isinstance(v_, dict) and "regions_per_plan" in v_:
                gate_k[E.norm_label(c_)] = min(64, max(1, round(v_["regions_per_plan"])))
                gate_ap[E.norm_label(c_)] = v_["AP50"]
        print(f"gate Yes/No (de {a.gate_metrics}): regiões por planta {gate_k}", flush=True)

    out, kw = Path(a.out), a.keep_width
    (out / "examples").mkdir(parents=True, exist_ok=True)
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    descs = {E.norm_label(k): v for k, v in json.load(open(a.desc)).items()} if a.desc else {}
    contrast_classes = [E.norm_label(c) for c in (a.contrast_classes or a.classes).split(",") if c.strip()]
    if a.gate == "map" and use_contrast and any(c not in descs for c in contrast_classes):
        sys.exit(f"contraste: sem descrição para {[c for c in contrast_classes if c not in descs]}")

    # ---------- plantas ----------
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
        print(f"planta {match[0]['file_name']}: classes = {[c for _, c in units]}")
    else:
        pool = list(coco["images"])
        if a.seed is not None:
            random.Random(a.seed).shuffle(pool)
        if a.exclude:
            skip_ = set(json.load(open(a.exclude)))
            pool = [im for im in pool if im["file_name"] not in skip_]
            print(f"{len(skip_)} planta(s) puladas por --exclude", flush=True)
        if a.n_images:   # N imagens sorteadas (semente fixa), todas as classes presentes nelas (com --neg: todas as classes)
            pool = pool[:a.n_images]
        units = [(im, c) for c in classes for im in [im for im in pool if c in cls_of_img[im["id"]]][:a.per_class]]
        if a.neg and a.n_images:
            units = [(im, c) for c in classes for im in pool]
            print(f"--neg --n-images: {len(pool)} imagens x {len(classes)} classes = {len(units)} unidades "
                  f"({sum(c in cls_of_img[im['id']] for im, c in units)} com a classe)", flush=True)
        elif a.neg:   # protocolo padrão de detecção: cada classe procurada também nas imagens SEM ela (falsos positivos contam)
            imgs_ = list({im["id"]: im for im, _ in units}.values())
            units = [(im, c) for c in classes for im in imgs_]
            print(f"--neg: {len(imgs_)} imagens x {len(classes)} classes = {len(units)} unidades "
                  f"({sum(c in cls_of_img[im['id']] for im, c in units)} com a classe)", flush=True)
    if a.min_inst:   # só unidades com muitos objetos da classe na imagem
        n_of = defaultdict(int)
        for x in coco["annotations"]:
            n_of[(x["image_id"], cat[x["category_id"]])] += 1
        n0 = len(units)
        units = [(im, c) for im, c in units if n_of[(im["id"], c)] >= a.min_inst]
        print(f"--min-inst {a.min_inst}: {len(units)} de {n0} unidades", flush=True)
    if a.only_unit:   # só estas unidades: "sufixo_do_arquivo::classe", separadas por vírgula
        ok_ = {tuple(x.rsplit("::", 1)) for x in a.only_unit.split(",") if x}
        n0 = len(units)
        units = [(im, c) for im, c in units if any(im["file_name"].endswith(f) and c == E.norm_label(k) for f, k in ok_)]
        print(f"--only-unit: {len(units)} de {n0} unidades", flush=True)
    if a.skip_unit:
        sk = {tuple(x.rsplit("::", 1)) for x in a.skip_unit.split(",") if x}
        n0 = len(units)
        units = [(im, c) for im, c in units if not any(im["file_name"].endswith(f) and c == E.norm_label(k) for f, k in sk)]
        print(f"--skip-unit: {n0 - len(units)} unidade(s) removida(s)", flush=True)
    gts = {}
    for im, c in units:
        g = [x["bbox"] for x in load_coco(coco, image_id=im["id"]) if E.norm_label(x["label"]) == c]
        gts[(im["file_name"], c)] = [b for b in g if (b[0] + b[2]) / 2 <= kw * 1000]

    # ---------- conhecimento de cada classe: crops e/ou descrição ----------
    know = {}
    ex_coco = json.load(open(a.example_ann)) if a.shots > 0 else None
    for c in classes:
        refs = []
        for i, (im, box) in enumerate(E.pick_crop_examples(ex_coco, c, a.shots) if a.shots > 0 else [], 1):
            p = out / "examples" / f"{E.slug(c)}_{i}.png"
            if not p.exists():
                E.make_crop(str(E.resolve_img(im["file_name"], [None, Path(a.example_ann).parent])), box, str(p),
                            a.crop_pad, a.crop_size)
            refs.append(str(p))
        head, d = "", descs.get(c)
        if refs:
            head += (f'Here are reference crops showing objects of class "{c}". They are only close-ups of the '
                     f'symbol and are NOT part of the plan.\n\n' + E.build_crop_examples_block(len(refs)) + "\n\n")
        if d:
            head += f'What a "{c}" symbol looks like: {d}\n'
            if refs:
                head += "The reference crops show only some of its variants; the description lists all of them.\n"
            head += "\n"
        what = "description" if d else ("reference symbol" if refs else f'class "{c}"')
        know[c] = {"head": head, "refs": refs, "what": what,
                   "match": f" that matches the {what}" if (d or refs) else "",
                   "no_refs": " Do not return boxes for the reference crops." if refs else ""}
        print(f"  {c}: {len(refs)} crop(s), {'com' if d else 'sem'} descrição")

    # ---------- uma pergunta por crop para todas as classes (--bg-multi) ----------
    multi_lst = "\n".join(f'- "{c}"' + (f": {descs[c]}" if descs.get(c) else "") for c in classes)
    multi_fmt = "\n".join(f"{c}: Yes or No" for c in classes)
    multi_grammar = "root ::= " + ' "\\n" '.join(f'"{c}: " yn' for c in classes) + '\nyn ::= "Yes" | "No"\n'
    multi_locks, multi_master = {}, threading.Lock()   # crops iguais de classes diferentes: uma chamada só

    # ---------- mapa de atenção (--gate map) ----------
    map_reader, map_lock = None, threading.Lock()
    bgc = None
    if a.gate == "bg":
        if a.bg_score == "bank" and not a.bg_train_ann:
            sys.exit("--gate bg precisa de --bg-train-ann (COCO do treino)")
        print(f"carregando {a.bg_model} para os patches de fundo ...", flush=True)
        bgc = BackgroundCrops(a, kw, out)
    map_heads = None
    if a.backend == "hf":   # um modelo só: detecção, P(Yes), verificação e mapa
        import head_analysis as HA
        print(f"carregando {a.map_model} (Hugging Face) para tudo ...", flush=True)
        _HF["reader"] = HA.HeadReader(a.map_model)
    attn_bg = a.gate == "bg" and a.bg_score == "attn"
    if attn_bg:
        if not a.desc:
            sys.exit("--bg-score attn precisa de --desc (o mapa é o da descrição da classe)")
        if a.map_heads:   # cabeças escolhidas no head_analysis.py (usa rótulos)
            map_heads = [tuple(x) for x in json.load(open(a.map_heads))["xdesc"][:a.map_n_heads]]
        else:             # sem escolha de cabeças: média de TODAS as cabeças das camadas --map-layers ('all' = todas)
            print(f"mapa = média de todas as cabeças das camadas de atenção {a.map_layers}", flush=True)
    map_reader_box = {"r": None}

    def map_layer_idx(n):
        """--map-layers ('all', '20-26', '10,12-14') -> índices válidos entre as n camadas de atenção do modelo."""
        if a.map_layers in (None, "", "all"):
            return list(range(n))
        if a.map_layers == "mid":   # o terço do meio das camadas de atenção
            L = list(range(n // 3, (2 * n) // 3))
            if not map_layer_idx.__dict__.get("shown"):
                print(f"--map-layers mid: camadas de atenção {L[0]}-{L[-1]} de {n}", flush=True)
                map_layer_idx.shown = True
            return L
        L = sorted(i for part in a.map_layers.split(",")
                   for i in range(int(part.partition("-")[0]), int(part.partition("-")[2] or part.partition("-")[0]) + 1)
                   if i < n)
        if not L:
            sys.exit(f"--map-layers {a.map_layers}: o modelo só tem {n} camadas de atenção")
        return L

    def get_map_reader():
        """--bg-score attn: carrega o Qwen do Hugging Face só se algum mapa não estiver no cache."""
        if map_reader_box["r"] is None:
            import head_analysis as HA
            print(f"carregando {a.map_model} (Hugging Face) para os mapas que faltam no cache ...", flush=True)
            map_reader_box["r"] = _HF["reader"] or HA.HeadReader(a.map_model)
        return map_reader_box["r"]

    if a.gate == "map":
        print(f"carregando {a.map_model} para os mapas de atenção ...", flush=True)
        if a.map_heads:   # mapa só das cabeças escolhidas no head_analysis.py
            import head_analysis as HA
            map_heads = [tuple(x) for x in json.load(open(a.map_heads))["xdesc"][:a.map_n_heads]]
            print(f"mapa com as cabeças {map_heads}", flush=True)
            map_reader = _HF["reader"] or HA.HeadReader(a.map_model)
        else:
            import attention_maps as AM
            map_reader = AM.AttentionReader(a.map_model, AM.parse_layers(a.map_layers))

    # ---------- exploração ----------
    slots, slot_lock = iter(range(a.workers)), threading.Lock()

    def init_slot():
        with slot_lock:
            _tls.slot = next(slots)

    def explore(unit):
        im, cls = unit
        name, K = im["file_name"], know[cls]
        stem = E.out_stem(name)
        path = E.resolve_img(name, roots)
        if kw < 1.0:
            path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        centres = [((b[0] + b[2]) / 2 / kw / 1000 * W, (b[1] + b[3]) / 2 / 1000 * H) for b in gts[(name, cls)]]
        dets, detected, scored, pruned = [], [], [], []
        area_views = []   # --bg-area-view: areas larger than --bg-cover, also detected whole
        dlog = {"det": [], "quad": [], "resid": []}   # DETS_DUMP: cada detecção (região, tokens) e cada quadrante da 2ª olhada

        prune_cfg = [a.prune_image, a.prune_on, a.prune_min_gap, a.prune_keep_gap, a.prune_ink]
        prune_cache = {}

        masked = {"img": None, "tag": None}   # --bg-crop masked: imagem com cinza fora do(s) grupo(s) escolhido(s)

        def view(region, side, prune=False):
            """Imagem enviada para a região; com prune, sem o espaço em branco e na MESMA escala que a região
            inteira teria (os símbolos não mudam de tamanho). None = região toda em branco."""
            if not prune:
                c = (masked["img"] or plan).crop(region)
                c.thumbnail((side, side), Image.LANCZOS)
                return c
            if region not in prune_cache:
                prune_cache[region] = prune_indices(plan.crop(region), a.prune_image, a.prune_min_gap,
                                                    a.prune_keep_gap, a.prune_ink)
            xs, ys = prune_cache[region]
            if xs is None:
                return None
            s = min(1.0, side / max(region[2] - region[0], region[3] - region[1]))
            im = Image.fromarray(np.asarray(plan.crop(region))[np.ix_(ys, xs)])
            if s < 1.0:
                im = im.resize((max(1, round(len(xs) * s)), max(1, round(len(ys) * s))), Image.LANCZOS)
            return im

        def where(depth):
            return f"the whole {noun}" if depth == 0 else f"a zoomed-in region of the {noun} (zoom level {depth})"

        def multi_yes(region, depth):
            """--bg-multi: UMA chamada por crop responde Yes/No para todas as classes; o resultado vai para o cache e
            as outras classes do mesmo crop só leem. Devolve {classe: P(Yes)}."""
            img = view(region, min(a.score_side, a.view_side), False)
            if img is None:
                return {c: 0.0 for c in classes}
            prompt = MULTI.format(lst=multi_lst, where=where(depth), fmt=multi_fmt)
            key = ["multiyes", prompt, stem, kw, region, img.size]
            with multi_master:
                lk = multi_locks.setdefault(json.dumps(key, default=str), threading.Lock())
            with lk:
                ps = cached(out, key, lambda: multi_probs(
                    chat(a, [img], prompt, 12 * len(classes), logprobs=True,
                         grammar=multi_grammar if a.structured != "regex" else None) or {}, len(classes)))
            return dict(zip(classes, ps)) if ps else {}

        def p_yes(region, depth):
            prune = a.prune_image != "none" and a.prune_on == "both"
            img = view(region, min(a.score_side, a.view_side), prune)
            if img is None:
                return 0.0   # região em branco: nada a perguntar
            prompt = K["head"] + SCORE.format(where=where(depth), cls=cls, match=K["match"])
            count_call("yesno", img.size)
            key = ["score", prompt, K["refs"], stem, kw, region, img.size] + (prune_cfg if prune else []) + \
                  ([masked["tag"]] if masked["tag"] else [])
            return cached(out, key, lambda: yes_prob(chat(a, K["refs"] + [img], prompt, 1, logprobs=True) or {}))

        def detect(region, depth, leaf, flip=False, img_in=None, where_txt=None, up_cap=None):
            # img_in (--bg-collage): the canvas built by run_collage; region is then only the cache key
            img = img_in if img_in is not None else view(region, a.view_side, a.prune_image != "none")
            if img is None:
                return []   # região em branco: nenhuma chamada
            if a.view_upscale and max(img.size) < a.view_side:   # --view-upscale: a window smaller than --view-side
                s_ = a.view_side / max(img.size)                  # is enlarged to it (real zoom: objects gain pixels)
                if up_cap is not None:   # --bg-pieces: never more than the whole image's own enlargement
                    s_ = min(s_, up_cap)
                img = img.resize((round(img.size[0] * s_), round(img.size[1] * s_)), Image.LANCZOS)
            if flip:   # --second-look flip: a mesma janela, mesma escala, espelhada na horizontal
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            prompt = K["head"] + DETECT.format(where=where_txt or where(depth), cls=cls, match=K["match"], what=K["what"],
                                               no_refs=K["no_refs"]) + (LEAF_NOTE if leaf else "")
            if a.coords == "abs":   # Qwen2.5-VL: boxes in pixels of the image it sees (sent already at that size)
                img = img.resize(smart_resize(*img.size), Image.BICUBIC)
                prompt = prompt.replace(COORD_NORM, COORD_ABS.format(w=img.size[0], h=img.size[1]))
            if a.det_prompt == "qwen25":   # the model's own documented grounding prompt (JSON with bbox_2d)
                prompt = K["head"] + MEDIA + "\n" + DETECT_Q25.format(cls=cls)
                if a.image_first:   # --image-first: the window first, then the same text
                    assert not K["refs"], "--image-first is for zero-shot prompts (no reference crops)"
                    prompt = MEDIA + K["head"] + DETECT_Q25.format(cls=cls)
            elif a.image_first:   # --image-first: the window first, then the same text (without the 'Now look...' line)
                assert not K["refs"], "--image-first is for zero-shot prompts (no reference crops)"
                line_ = DETECT.split(MEDIA)[0].format(where=where_txt or where(depth)) + MEDIA + "\n"
                assert line_ in prompt
                prompt = MEDIA + prompt.replace(line_, "")
            count_call("detect", img.size)
            key = ["detect", prompt, K["refs"], stem, kw, region, img.size, a.grammar] + \
                  ([a.max_tokens] if a.backend == "hf" else []) + \
                  ([a.structured] if a.structured != "off" else []) + \
                  (prune_cfg if a.prune_image != "none" else []) + \
                  ([masked["tag"]] if masked["tag"] else []) + (["flip"] if flip else [])

            def run():
                gb_ = (GRAMMAR_BOXES_ABS if a.coords == "abs" else GRAMMAR_BOXES) \
                    if a.grammar and a.det_prompt == "pipeline" else None   # native format: free JSON
                ch = chat(a, K["refs"] + [img], prompt, a.max_tokens, grammar=gb_)
                try:
                    bx_ = parse_boxes((ch or {})["message"]["content"] or "")
                except (KeyError, TypeError):
                    return None   # falha: não entra no cache (tenta de novo na próxima execução)
                if a.coords == "abs" and bx_:   # pixels -> 0..1000 of the window, as everywhere else
                    sw_, sh_ = img.size
                    bx_ = [[int(round(min(max(v / (sw_ if i % 2 == 0 else sh_) * 1000, 0), 1000))) for i, v in enumerate(b)]
                           if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) else b
                           for b in bx_]
                return bx_
            boxes = cached(out, key, run)
            if a.loop_resample > 0 and boxes is not None and same_size_run(boxes) >= a.loop_run:
                # --loop-resample: the greedy answer fell into a repetition loop (a run of identical boxes, FINDINGS
                # 4.31): ask the same window again with the model's recommended sampling, seeds 1..N, and keep the
                # first answer that does not loop (else the last one)
                with _calls_lock:
                    CALLS["loop_resample"] = CALLS.get("loop_resample", 0) + 1
                for t_ in range(1, a.loop_resample + 1):
                    smp_ = dict(model_sampling(), seed=t_)

                    def run_s(smp_=smp_):
                        gb_ = (GRAMMAR_BOXES_ABS if a.coords == "abs" else GRAMMAR_BOXES) \
                            if a.grammar and a.det_prompt == "pipeline" else None
                        ch = chat(a, K["refs"] + [img], prompt, a.max_tokens, grammar=gb_, sampling=smp_)
                        try:
                            bx_ = parse_boxes((ch or {})["message"]["content"] or "")
                        except (KeyError, TypeError):
                            return None
                        if a.coords == "abs" and bx_:
                            sw_, sh_ = img.size
                            bx_ = [[int(round(min(max(v / (sw_ if i % 2 == 0 else sh_) * 1000, 0), 1000))) for i, v in enumerate(b)]
                                   if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) else b
                                   for b in bx_]
                        return bx_
                    count_call("detect", img.size)
                    b2_ = cached(out, key + ["resample", smp_], run_s)
                    if b2_ is None:
                        break
                    boxes = b2_
                    if same_size_run(boxes) < a.loop_run:
                        break
                with _calls_lock:
                    k_ = "loop_resample_still" if same_size_run(boxes) >= a.loop_run else "loop_resample_fixed"
                    CALLS[k_] = CALLS.get(k_, 0) + 1
            if a.cont_rounds > 0 and not flip and boxes is not None:
                boxes = continue_list(img, prompt, key, boxes)
            return boxes

        def continue_list(img, prompt, key, first):
            """--cont-rounds: a mesma conversa continua (imagem e primeira resposta já processadas pelo servidor: só o
            texto novo é pago). Rodada r: 'faltam objetos? liste só os que não estão na lista'. Para quando a resposta
            é [] ou só repete caixas já listadas."""
            ok_ = lambda b: isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
            ask = CONT.format(cls=cls, match=K["match"])
            allb, prev, turns, used = list(first), first, [], 0
            for r in range(1, a.cont_rounds + 1):
                if not prev:
                    break   # o modelo já disse que não há (mais) nenhum
                turns.append((json.dumps(prev, separators=(",", ":")), ask))

                def run_c(turns_=list(turns)):
                    ch = chat(a, K["refs"] + [img], prompt, a.max_tokens,
                              grammar=GRAMMAR_BOXES if a.grammar else None, turns=turns_)
                    try:
                        nb = parse_boxes((ch or {})["message"]["content"] or "")
                    except (KeyError, TypeError):
                        return None
                    if nb is None:
                        return None
                    # prompt novo desta rodada (o que vem depois da primeira mensagem: respostas e pedidos; limite de
                    # cima, o servidor também reaproveita os blocos das respostas que ele mesmo gerou)
                    newp = sum(n_text_tokens(x) + n_text_tokens(y) + 10 for x, y in turns_)
                    return {"boxes": nb, "new_prompt_tokens": newp,
                            "gen_tokens": ch["_usage"].get("completion_tokens"),
                            "prompt_tokens": ch["_usage"].get("prompt_tokens")}
                v = cached(out, key + ["cont", r, ask], run_c)
                count_call("detect_cont")
                if v is None:
                    break
                used = r
                with _calls_lock:
                    CALLS["cont_new_prompt_tokens"] = CALLS.get("cont_new_prompt_tokens", 0) + (v.get("new_prompt_tokens") or 0)
                    CALLS["cont_gen_tokens"] = CALLS.get("cont_gen_tokens", 0) + (v.get("gen_tokens") or 0)
                prev = v["boxes"]
                new = [b for b in prev if ok_(b) and not any(ok_(o) and E.iou(b, o) > 0.5 for o in allb)]
                with _calls_lock:
                    CALLS["cont_new_boxes"] = CALLS.get("cont_new_boxes", 0) + len(new)
                allb += new
                if not new:
                    break   # nada novo: o modelo só repetiu
            with _calls_lock:
                CALLS[f"cont_rounds_{used}"] = CALLS.get(f"cont_rounds_{used}", 0) + 1
            return allb

        def run_detect(region, depth, leaf, p, flip=False, second=True, lvl=0, up_cap=None):
            if a.split_detect and second and leaf and not flip and not a.no_detect:
                # --split-detect: os 4 quadrantes no lugar da janela (mesma escala de pixels, recortes menores)
                for q_ in quadrants(region, a.overlap):
                    Sz = zoom_mask["S"]
                    if Sz is not None:
                        gh_, gw_ = Sz.shape
                        fy_, fx_ = H / gh_, W / gw_
                        if not Sz[int(q_[1] // fy_):int(np.ceil(q_[3] / fy_)),
                                  int(q_[0] // fx_):int(np.ceil(q_[2] / fx_))].any():
                            continue
                    run_detect(q_, depth + 1, True, p, second=False)
                return
            _tls.last = {}
            boxes = [] if a.no_detect else (detect(region, depth, leaf, flip, up_cap=up_cap) or [])
            if a.loop_split > lvl and not flip and same_size_run(boxes) >= a.loop_run:
                # --loop-split: the answer fell into a repetition loop (a run of identical boxes): it is dropped and
                # the window is detected again as its 4 quadrants (fewer objects per answer), at most --loop-split
                # levels deep. Each quadrant is checked the same way.
                with _calls_lock:
                    CALLS[f"loop_split_{lvl}"] = CALLS.get(f"loop_split_{lvl}", 0) + 1
                for q_ in quadrants(region, a.overlap):
                    run_detect(q_, depth + 1, True, p, second=False, lvl=lvl + 1)
                return
            if a.loop_split > 0 and lvl == a.loop_split and not flip and same_size_run(boxes) >= a.loop_run:
                with _calls_lock:   # still a loop at the deepest level: kept (diagnostic count only)
                    CALLS["loop_kept"] = CALLS.get("loop_kept", 0) + 1
            if os.environ.get("DETS_DUMP"):
                dlog["det"].append({"region": list(map(int, region)), "depth": depth, "second": second, "flip": flip,
                                    "leaf": leaf, "tok": _tls.last.get("detect", 0), "n": len(boxes)})
            if flip:   # caixas da imagem espelhada -> coordenadas da janela
                boxes = [[1000 - b[2], b[1], 1000 - b[0], b[3]] if isinstance(b, list) and len(b) == 4 and
                         all(isinstance(v, (int, float)) for v in b) else b for b in boxes]
            else:
                detected.append((region, depth))
            if a.prune_image != "none" and boxes:   # caixas da imagem podada -> coordenadas da região
                xs, ys = prune_cache[region]
                rw, rh = region[2] - region[0], region[3] - region[1]
                boxes = [unprune_box(b, xs, ys, rw, rh) if isinstance(b, list) and len(b) == 4 and
                         all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in b) else b for b in boxes]
            objs = [{"bbox": b, "label": cls, "confidence": p if p is not None else 1.0} for b in boxes]
            mine_ = []   # this window's accepted boxes (global 0..1000), for --resid-tau
            for d in E.clean_detections(objs, [cls]):
                if depth == 0 or not E.cut_by_tile_edge(d["bbox"], region, W, H, a.edge_margin):
                    dets.append({**d, "bbox": E.tile_to_global(d["bbox"], region, W, H), "depth": depth,
                                 **({"src": list(map(int, region)), "p0": d.get("confidence")}
                                    if os.environ.get("DETS_DUMP") else {})})
                    mine_.append(dets[-1]["bbox"])
            if second and leaf and not flip and a.resid_tau > 0 and not a.no_detect and \
                    zoom_mask["S"] is not None and zoom_mask.get("g") is not None:
                # --resid-tau: attention left without a box (FINDINGS 4.15-4.16). For each quadrant of the window
                # (with --overlap), the share of the chosen group's class attention that falls on group patches of
                # the quadrant not covered by any box of this window. Above --resid-tau the quadrant is detected
                # too: same pixel scale, smaller crop, fewer objects per answer. The window's boxes stay (no vote);
                # all boxes are verified and go to the final NMS. A window whose boxes cover its attention: no call.
                Sz_ = zoom_mask["S"]
                gz_ = np.clip(np.asarray(zoom_mask["g"], np.float32), 0, None)
                assert gz_.shape == Sz_.shape, (gz_.shape, Sz_.shape)
                gh_, gw_ = Sz_.shape
                gtot_ = float((gz_ * Sz_).sum()) or 1.0
                cov_ = np.zeros_like(Sz_)
                for b in mine_:
                    r0 = int(b[1] / 1000 * gh_); r1 = min(gh_, max(int(np.ceil(b[3] / 1000 * gh_)), r0 + 1))
                    c0 = int(b[0] / 1000 * gw_); c1 = min(gw_, max(int(np.ceil(b[2] / 1000 * gw_)), c0 + 1))
                    cov_[r0:r1, c0:c1] = True
                for q_ in quadrants(region, a.overlap):
                    r0, r1 = int(q_[1] / H * gh_), int(np.ceil(q_[3] / H * gh_))
                    c0, c1 = int(q_[0] / W * gw_), int(np.ceil(q_[2] / W * gw_))
                    un_ = Sz_[r0:r1, c0:c1] & ~cov_[r0:r1, c0:c1]
                    res_ = float((gz_[r0:r1, c0:c1] * un_).sum()) / gtot_
                    go_ = res_ > a.resid_tau
                    with _calls_lock:
                        CALLS["resid_quads"] = CALLS.get("resid_quads", 0) + 1
                        CALLS["resid_quads_run"] = CALLS.get("resid_quads_run", 0) + int(go_)
                    if os.environ.get("DETS_DUMP"):
                        dlog["resid"].append({"parent": list(map(int, region)), "q": list(map(int, q_)),
                                              "depth": depth + 1, "resid": res_, "run": go_})
                    if go_:
                        vq_ = view(q_, a.view_side, a.prune_image != "none")
                        if vq_ is not None:
                            count_call("resid_detect", vq_.size)   # its share of detect_img_tokens
                        run_detect(q_, depth + 1, True, p, second=False)
            # --second-look: cada janela de detecção é vista uma segunda vez (as caixas se juntam no NMS final)
            #   quad: pelos seus 4 quadrantes (com --overlap): mais zoom;  flip: a mesma janela espelhada: mesma escala
            if second and leaf and a.second_look != "none" and not a.no_detect:
                if a.second_look == "quad":
                    for q_ in quadrants(region, a.overlap):
                        run_detect(q_, depth + 1, True, p, second=False)
                elif a.second_look == "quad-yn":   # o mesmo filtro do zoom: grupo escolhido e Yes/No
                    for q_ in quadrants(region, a.overlap):
                        Sz = zoom_mask["S"]
                        if Sz is not None:   # quadrante sem nenhum patch do grupo: sai sem pergunta
                            gh_, gw_ = Sz.shape
                            fy_, fx_ = H / gh_, W / gw_
                            if not Sz[int(q_[1] // fy_):int(np.ceil(q_[3] / fy_)),
                                      int(q_[0] // fx_):int(np.ceil(q_[2] / fx_))].any():
                                continue
                        _tls.last = {}
                        pq = p_yes(q_, depth + 1)
                        if os.environ.get("DETS_DUMP"):
                            dlog["quad"].append({"parent": list(map(int, region)), "q": list(map(int, q_)),
                                                 "depth": depth + 1, "pq": pq, "yn_tok": _tls.last.get("yesno", 0)})
                        if pq is not None:
                            scored.append((pq, any(q_[0] <= cx <= q_[2] and q_[1] <= cy <= q_[3] for cx, cy in centres)))
                            if pq < a.tau:
                                pruned.append(q_)
                                continue
                        run_detect(q_, depth + 1, True, pq if pq is not None else p, second=False)
                else:
                    run_detect(region, depth, True, p, flip=True, second=False)

        zoom_mask = {"S": None}
        prior = {"g": None, "n": 0}   # --prior-ratio   # máscara dos grupos escolhidos (--bg-score attn), para o zoom ficar na área do grupo

        def pyramid(region, depth, bg_log):
            """--bg-crop pyramid: começa na planta inteira e divide em 4 (metades, grade global) só onde a área
            escolhida aparece. Em cada célula, a pergunta barata (Yes/No com a imagem reduzida a --score-side):
              P(Yes) < --tau         -> descarta a célula
              P(Yes) >= --bg-tau-hi  -> detecta aqui (pega objetos grandes nesta escala) E também desce
              no meio                -> só divide em 4 e repete
            Quando a célula já cabe em --score-side (a pergunta vê os pixels originais), detecta e para."""
            x0, y0, x1, y1 = region
            Sz = zoom_mask["S"]
            if Sz is not None:
                gh_, gw_ = Sz.shape
                fy_, fx_ = H / gh_, W / gw_
                if not Sz[int(y0 // fy_):int(np.ceil(y1 / fy_)), int(x0 // fx_):int(np.ceil(x1 / fx_))].any():
                    return
            # célula muito maior que a imagem da pergunta (> --bg-ask-max x --score-side): o objeto fica pequeno
            # demais para o VLM; não pergunta, só divide (o único filtro aqui é a área do DINO)
            ask = max(x1 - x0, y1 - y0) - 2 * a.bg_grid_margin <= a.bg_ask_max * a.score_side
            pc = (multi_yes(region, depth).get(cls) if a.bg_multi else p_yes(region, depth)) if ask else None
            if pc is not None:
                has = any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in centres)
                scored.append((pc, has))
                bg_log.append({"cls": cls, "stem": stem, "crop": list(region), "p": pc, "has": has, "W": W, "H": H,
                               "depth": depth})
                if pc < a.tau:
                    pruned.append(region)
                    return
            core = max(x1 - x0, y1 - y0) - 2 * a.bg_grid_margin   # tamanho da célula sem a margem
            if core <= a.score_side:   # a pergunta já vê (quase) os pixels originais: detecta e para
                run_detect(region, depth, True, pc if pc is not None else 1.0)
                return
            if pc is not None and pc >= a.bg_tau_hi:   # confiante nesta escala: detecta aqui (objetos grandes) E desce
                run_detect(region, depth, True, pc)
            mx, my, mg = (x0 + x1) // 2, (y0 + y1) // 2, a.bg_grid_margin
            for cx0, cx1 in ((x0, mx), (mx, x1)):
                for cy0, cy1 in ((y0, my), (my, y1)):
                    pyramid((max(x0, cx0 - mg), max(y0, cy0 - mg), min(x1, cx1 + mg), min(y1, cy1 + mg)),
                            depth + 1, bg_log)

        def run_collage(tiles, p):
            """--bg-collage (FINDINGS 4.47): the pieces are cut out at full resolution and placed side by side (shelf
            packing, tallest first) on canvases of at most --view-side px with gray bars between them; nothing is
            shrunk (a piece is never larger than --view-side: --bg-cover splits bigger ones). One detection call per
            canvas (--view-upscale still enlarges a canvas smaller than --view-side). Each box goes back to the piece
            that holds >= 90% of its area, then to the image; a box across pieces or bars is dropped."""
            C, gap = a.view_side, a.collage_gap
            tiles = sorted({tuple(int(v) for v in t[:4]) for t in tiles}, key=lambda t: (-(t[3] - t[1]), t[1], t[0]))
            canvases, cur, x, y, rowh = [], [], 0, 0, 0
            for t in tiles:
                tw, th = min(t[2] - t[0], C), min(t[3] - t[1], C)
                t = (t[0], t[1], t[0] + tw, t[1] + th)
                if cur and x + tw > C:   # next row
                    x, y, rowh = 0, y + rowh + gap, 0
                if cur and y + th > C:   # next canvas
                    canvases.append(cur)
                    cur, x, y, rowh = [], 0, 0, 0
                cur.append((t, x, y))
                x += tw + gap
                rowh = max(rowh, th)
            if cur:
                canvases.append(cur)
            wtxt = f"several regions of the {noun}, cut out at full resolution and placed side by side (gray bars separate them)"
            for cv in canvases:
                cw = max(px + t[2] - t[0] for t, px, py in cv)
                ch = max(py + t[3] - t[1] for t, px, py in cv)
                img = Image.new("RGB", (cw, ch), (128, 128, 128))
                for t, px, py in cv:
                    img.paste(plan.crop(t), (px, py))
                key_region = ["collage", gap] + [list(t) + [px, py] for t, px, py in cv]
                if os.environ.get("COLLAGE_VIS"):   # the canvas as sent (before --view-upscale), to look at
                    (out / "vis_collage").mkdir(exist_ok=True)
                    img.save(out / "vis_collage" / f"{E.slug(cls)}_{stem}_{canvases.index(cv)}.jpg", quality=85)
                _tls.last = {}
                boxes = [] if a.no_detect else (detect(key_region, a.max_depth, True, img_in=img, where_txt=wtxt) or [])
                with _calls_lock:
                    CALLS["collage_canvases"] = CALLS.get("collage_canvases", 0) + 1
                    CALLS["collage_pieces"] = CALLS.get("collage_pieces", 0) + len(cv)
                if os.environ.get("DETS_DUMP"):
                    dlog["det"].append({"region": [0, 0, cw, ch], "tiles": key_region[2:], "depth": a.max_depth,
                                        "second": True, "flip": False, "leaf": True,
                                        "tok": _tls.last.get("detect", 0), "n": len(boxes)})
                for t, px, py in cv:
                    detected.append((t, a.max_depth))
                objs = [{"bbox": b, "label": cls, "confidence": p} for b in boxes]
                for d in E.clean_detections(objs, [cls]):
                    b = d["bbox"]
                    bx = [b[0] / 1000 * cw, b[1] / 1000 * ch, b[2] / 1000 * cw, b[3] / 1000 * ch]
                    area = max((bx[2] - bx[0]) * (bx[3] - bx[1]), 1e-9)
                    best, frac = None, 0.0
                    for t, px, py in cv:
                        iw = max(0.0, min(bx[2], px + t[2] - t[0]) - max(bx[0], px))
                        ih = max(0.0, min(bx[3], py + t[3] - t[1]) - max(bx[1], py))
                        if iw * ih / area > frac:
                            best, frac = (t, px, py), iw * ih / area
                    if best is None or frac < 0.9:
                        with _calls_lock:
                            CALLS["collage_dropped_across"] = CALLS.get("collage_dropped_across", 0) + 1
                        continue
                    t, px, py = best
                    tw, th = t[2] - t[0], t[3] - t[1]
                    tb = [min(max((bx[0] - px) / tw * 1000, 0), 1000), min(max((bx[1] - py) / th * 1000, 0), 1000),
                          min(max((bx[2] - px) / tw * 1000, 0), 1000), min(max((bx[3] - py) / th * 1000, 0), 1000)]
                    if E.cut_by_tile_edge(tb, t, W, H, a.edge_margin):
                        continue
                    dets.append({**d, "bbox": E.tile_to_global(tb, t, W, H), "depth": a.max_depth,
                                 **({"src": list(t), "p0": d.get("confidence")} if os.environ.get("DETS_DUMP") else {})})

        def zoom_region(region, depth, p):
            """--bg-zoom: a região do DINO é a raiz de uma busca igual à do gate. Se ela é maior que --bg-zoom-leaf,
            divide em 4 (com --overlap); com --bg-score attn, só fica a área do grupo escolhido: pedaço sem nenhum patch
            do grupo é descartado sem pergunta, e o resto é recortado no retângulo do grupo dentro dele (+ --bg-pad).
            Faz a pergunta do gate (só esta classe) em cada pedaço, desce nos que passam em --tau e repete; nas folhas
            (<= --bg-zoom-leaf px) roda a detecção. A imagem nunca é ampliada."""
            x0, y0, x1, y1 = region
            if max(x1 - x0, y1 - y0) <= a.bg_zoom_leaf or depth >= a.max_depth + a.bg_zoom_depth:
                if a.bg_ctx is not None or a.bg_leaf_min > 0:   # contexto: a folha da detecção tem lado mínimo
                    # (centrada, dentro da planta): --bg-ctx relativo ao tamanho da janela (até o orçamento), ou
                    # --bg-leaf-min fixo em px
                    m_ = (min(a.view_side, (1 + 2 * a.bg_ctx) * max(x1 - x0, y1 - y0)) if a.bg_ctx is not None
                          else a.bg_leaf_min)
                    if x1 - x0 < m_:
                        c_ = (x0 + x1) / 2; x0, x1 = int(max(0, min(W - m_, c_ - m_ / 2))), int(min(W, max(m_, c_ + m_ / 2)))
                    if y1 - y0 < m_:
                        c_ = (y0 + y1) / 2; y0, y1 = int(max(0, min(H - m_, c_ - m_ / 2))), int(min(H, max(m_, c_ + m_ / 2)))
                run_detect((x0, y0, x1, y1), depth, True, p)
                return
            for ch in quadrants(region, a.overlap):
                Sz = zoom_mask["S"]
                if Sz is not None:   # só a área do grupo do DINO: pedaço sem patch do grupo sai, o resto encolhe
                    gh_, gw_ = Sz.shape
                    fy_, fx_ = H / gh_, W / gw_
                    r0, r1 = int(ch[1] // fy_), int(np.ceil(ch[3] / fy_))
                    c0, c1 = int(ch[0] // fx_), int(np.ceil(ch[2] / fx_))
                    ys_, xs_ = np.nonzero(Sz[r0:r1, c0:c1])
                    if not len(ys_):
                        continue
                    pd = a.bg_pad if a.bg_zoom_pad is None else a.bg_zoom_pad
                    ch = (int(max(ch[0], (c0 + xs_.min() - pd) * fx_)), int(max(ch[1], (r0 + ys_.min() - pd) * fy_)),
                          int(min(ch[2], (c0 + xs_.max() + 1 + pd) * fx_)), int(min(ch[3], (r0 + ys_.max() + 1 + pd) * fy_)))
                big = a.bg_crop == "areas" and max(ch[2] - ch[0], ch[3] - ch[1]) > a.bg_ask_max * a.score_side
                pc = None if big else p_yes(ch, depth + 1)   # areas: grande demais para a pergunta -> só divide
                if pc is not None:
                    scored.append((pc, any(ch[0] <= cx <= ch[2] and ch[1] <= cy <= ch[3] for cx, cy in centres)))
                    if pc < a.tau:
                        pruned.append(ch)
                        continue
                zoom_region(ch, depth + 1, pc if pc is not None else p)

        def prior_stat(region):
            gp = prior["g"]
            ghp, gwp = gp.shape
            x0, y0, x1, y1 = region
            r0, r1 = int(y0 / H * ghp), max(int(np.ceil(y1 / H * ghp)), int(y0 / H * ghp) + 1)
            c0, c1 = int(x0 / W * gwp), max(int(np.ceil(x1 / W * gwp)), int(x0 / W * gwp) + 1)
            cell = gp[r0:r1, c0:c1]
            if a.prior_stat == "peak":
                return float(cell.max()) / max(float(gp.mean()), 1e-30)
            return (float(cell.sum()) / max(float(gp.sum()), 1e-30)) / (cell.size / gp.size)

        def visit(region, depth):
            x0, y0, x1, y1 = region
            leaf = max(x1 - x0, y1 - y0) <= a.view_side or depth >= a.max_depth
            if prior["g"] is not None and depth > 0 and prior_stat(region) < a.prior_ratio:
                pruned.append(region)   # poda pela atenção: sem pergunta
                prior["n"] += 1
                return False
            p = None
            if (a.gate == "prob" or a.bg_crop == "masked") and depth > a.min_depth:
                p = p_yes(region, depth)
                if p is not None:   # falha na pergunta: explora (lado seguro)
                    scored.append((p, any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in centres)))
                    if p < a.tau:
                        pruned.append(region)
                        return False
            if a.detect_at == "all":
                run_detect(region, depth, leaf, p)
                if not leaf:
                    for ch in quadrants(region, a.overlap):
                        visit(ch, depth + 1)
                return True
            if not leaf and any([visit(ch, depth + 1) for ch in quadrants(region, a.overlap)]):
                return True   # algum filho foi explorado: a detecção acontece lá embaixo
            run_detect(region, depth, leaf, p)
            return True

        def second_chance():
            """--self-exemplar: ache algumas, encontre todas. Protótipos do DINO tirados das caixas que o próprio
            pipeline confirmou (sem GT, sem exemplos rotulados); detecção extra onde há patches parecidos sem predição."""
            from scipy import ndimage
            seeds = sorted([d for d in dets if (d.get("confidence") or 0) >= a.se_tau],
                           key=lambda d: -d["confidence"])[:a.se_max_seeds]
            if not seeds:
                print(f"[{cls}] {name}: segunda chance: nenhuma semente com P(Yes) >= {a.se_tau}", flush=True)
                return
            with bgc.lock:
                f = bgc._feats(plan).numpy()          # [gh, gw, D], normalizados
            gh_, gw_, _ = f.shape
            cell = lambda b: (int(b[1] / 1000 * gh_), max(int(np.ceil(b[3] / 1000 * gh_)), int(b[1] / 1000 * gh_) + 1),
                              int(b[0] / 1000 * gw_), max(int(np.ceil(b[2] / 1000 * gw_)), int(b[0] / 1000 * gw_) + 1))
            protos, seed_px = [], []
            for d in seeds:
                r0, r1, c0, c1 = cell(d["bbox"])
                px = f[r0:r1, c0:c1].reshape(-1, f.shape[2])
                v = px.mean(0)
                protos.append(v / max(np.linalg.norm(v), 1e-9)); seed_px.append(px)
            P_ = np.stack(protos)
            sim = (f.reshape(-1, f.shape[2]) @ P_.T).max(1).reshape(gh_, gw_)
            # limiar sem autocomparação: patches de cada semente contra os protótipos das OUTRAS sementes
            loo = [np.delete(px @ P_.T, k, axis=1).max(1) for k, px in enumerate(seed_px)] if len(seeds) > 1 \
                else [seed_px[0] @ P_.T[:, 0]]
            thr = float(np.quantile(np.concatenate(loo), a.se_q))
            covered = np.zeros((gh_, gw_), bool)
            for d in dets:
                if (d.get("confidence") or 0) >= 0.5:
                    r0, r1, c0, c1 = cell(d["bbox"]); covered[max(0, r0 - 1):r1 + 1, max(0, c0 - 1):c1 + 1] = True
            cand = (sim >= thr) & ~covered
            lab_, n_ = ndimage.label(cand, structure=np.ones((3, 3)))
            if not n_:
                print(f"[{cls}] {name}: segunda chance: {len(seeds)} semente(s), nenhum patch parecido sem predição",
                      flush=True)
                return
            peak = ndimage.maximum(sim, lab_, np.arange(1, n_ + 1))
            com = ndimage.center_of_mass(cand, lab_, np.arange(1, n_ + 1))
            wins, m_ = [], a.se_win
            for k in np.argsort(-np.asarray(peak)):
                cy_, cx_ = (com[k][0] + 0.5) / gh_ * H, (com[k][1] + 0.5) / gw_ * W
                if any(w[0] <= cx_ <= w[2] and w[1] <= cy_ <= w[3] for w in wins):
                    continue
                x0_ = int(max(0, min(W - m_, cx_ - m_ / 2))); y0_ = int(max(0, min(H - m_, cy_ - m_ / 2)))
                wins.append((x0_, y0_, int(min(W, x0_ + m_)), int(min(H, y0_ + m_))))
                if len(wins) >= a.se_max:
                    break
            n0 = len(dets)
            for w in wins:
                run_detect(w, a.max_depth + 1, True, 1.0)
            new = dets[n0:]
            verify_boxes(new)
            dets[n0:] = new
            print(f"[{cls}] {name}: segunda chance: {len(seeds)} semente(s), limiar {thr:.2f}, {n_} mancha(s) parecida(s) "
                  f"sem predição, {len(wins)} janela(s), {sum((d.get('confidence') or 0) >= 0.5 for d in new)} caixa(s) "
                  f"nova(s) com P(Yes) >= 0.5", flush=True)

        def verify_boxes(lst=None):
            """--box-verify: confiança de cada caixa = P(Yes) da pergunta feita sobre o recorte do próprio símbolo."""
            lst = dets if lst is None else lst
            if not a.box_verify or not lst:
                return
            t0 = time.perf_counter()
            prompt = K["head"] + VERIFY.format(cls=cls, match=K["match"])
            members = {}   # --verify-dedup: índice do representante -> caixas repetidas dele
            todo = lst
            if a.verify_dedup and a.nms > 0:
                reps_ = []
                for d in sorted(lst, key=lambda d: -(d.get("confidence") or 0.0)):
                    r_ = next((r for r in reps_ if E.iou(d["bbox"], r["bbox"]) > a.nms), None)
                    if r_ is None:
                        reps_.append(d); members[id(d)] = []
                    else:
                        members[id(r_)].append(d)
                todo = reps_
                print(f"[{cls}] {name}: {len(lst)} caixa(s) -> {len(todo)} sem repetição", flush=True)
            vtag = [os.environ["VERIFY_TAG"]] if os.environ.get("VERIFY_TAG") else []

            def crop_of(d, side):
                x1, y1 = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                x2, y2 = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                m = max(8.0, a.crop_pad * max(x2 - x1, y2 - y1))
                box = (int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(W, x2 + m)), int(min(H, y2 + m)))
                c = plan.crop(box)
                sd = max(c.size)
                sq = Image.new("RGB", (sd, sd), (255, 255, 255))
                sq.paste(c, ((sd - c.size[0]) // 2, (sd - c.size[1]) // 2))
                return box, sq.resize((side, side), Image.LANCZOS)

            def set_conf(d, p):
                if p is not None:
                    d["confidence"] = p
                    for x_ in members.get(id(d), []):
                        x_["confidence"] = p

            if a.box_refine:
                # --box-refine: look closer to fix each box before it is verified. The model gets the verification
                # crop of the box (30% margin, square, --verify-side px), image first, and is asked for the tight box of
                # the object near the centre. Of the boxes it returns, the one overlapping the original box most
                # replaces it (no overlap or no answer: the original stays). The Yes/No verification then scores the
                # refined box.
                rp_ = MEDIA + "\n" + K["head"] + REFINE.format(cls=cls, match=K["match"])
                ok_ = lambda b: isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) \
                    and b[2] > b[0] and b[3] > b[1]

                rv_ = os.environ.get("REFINE_VARIANT", "")   # analysis: "detect" (our detection prompt), "nopad"
                if "detect" in rv_:
                    rp_ = MEDIA + "\n" + K["head"] + DETECT.split(MEDIA)[1].lstrip("\n").format(
                        cls=cls, match=K["match"], what=K["what"], no_refs=K["no_refs"])

                def one_refine(d):
                    box, sq = crop_of(d, a.verify_side)
                    sd_ = max(box[2] - box[0], box[3] - box[1])
                    ox_, oy_ = (sd_ - (box[2] - box[0])) // 2, (sd_ - (box[3] - box[1])) // 2
                    if "nopad" in rv_:   # the crop as it is (no white padding to a square), long side --verify-side
                        if os.environ.get("REFINE_PAD"):   # analysis: a wider margin (x the box's long side)
                            bx0_, by0_ = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                            bx1_, by1_ = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                            m_ = max(8.0, float(os.environ["REFINE_PAD"]) * max(bx1_ - bx0_, by1_ - by0_))
                            box = (int(max(0, bx0_ - m_)), int(max(0, by0_ - m_)), int(min(W, bx1_ + m_)), int(min(H, by1_ + m_)))
                        c_ = plan.crop(box); f2_ = a.verify_side / max(c_.size)
                        sq = c_.convert("RGB").resize((max(1, round(c_.size[0] * f2_)), max(1, round(c_.size[1] * f2_))),
                                                      Image.LANCZOS)
                        sd_x, sd_y, ox_, oy_ = box[2] - box[0], box[3] - box[1], 0, 0
                    else:
                        sd_x = sd_y = sd_
                    x1, y1 = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                    x2, y2 = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                    orig = [(x1 - box[0] + ox_) / sd_x * 1000, (y1 - box[1] + oy_) / sd_y * 1000,
                            (x2 - box[0] + ox_) / sd_x * 1000, (y2 - box[1] + oy_) / sd_y * 1000]
                    key = ["refine", rp_, stem, kw, box, a.verify_side] + vtag + (["nopad"] if "nopad" in rv_ else [])
                    count_call("refine", sq.size)

                    def run_r():
                        ch = chat(a, [sq], rp_, 256, grammar=GRAMMAR_BOXES if a.grammar else None)
                        try:
                            return parse_boxes((ch or {})["message"]["content"] or "")
                        except (KeyError, TypeError):
                            return None
                    raw_ = cached(out, key, run_r)
                    cand = [b for b in (raw_ or []) if ok_(b)]
                    best = max(cand, key=lambda b: E.iou(b, orig), default=None)
                    if os.environ.get("REFINE_DUMP"):   # analysis: the exact image sent, original (green) and answer (red)
                        rd_ = Path(os.environ["REFINE_DUMP"]); rd_.mkdir(parents=True, exist_ok=True)
                        v_ = sq.copy(); dv_ = ImageDraw.Draw(v_); f_ = sq.size[0] / 1000
                        dv_.rectangle([c * f_ for c in orig], outline=(0, 200, 0), width=2)
                        for b in cand:
                            dv_.rectangle([c * f_ for c in b], outline=(255, 0, 0), width=2)
                        tag_ = f"{E.slug(cls)}__{stem}__{'_'.join(str(int(v)) for v in d['bbox'])}"
                        v_.save(rd_ / f"{tag_}.png")
                        with open(rd_ / "answers.jsonl", "a") as fh_:
                            fh_.write(json.dumps({"tag": tag_, "orig_sq": orig, "raw": raw_, "sent_size": sq.size,
                                                  "crop": list(box), "prompt": rp_}) + "\n")
                    k_ = "refine_empty" if not cand else "refine_kept" if E.iou(best, orig) <= 0 else "refine_changed"
                    with _calls_lock:
                        CALLS[k_] = CALLS.get(k_, 0) + 1
                    d["refine"] = k_[7:]   # changed / empty / kept (DETS_DUMP)
                    if k_ == "refine_changed":
                        gx = lambda v: min(max((v / 1000 * sd_x - ox_ + box[0]) / W * 1000, 0), 1000)
                        gy = lambda v: min(max((v / 1000 * sd_y - oy_ + box[1]) / H * 1000, 0), 1000)
                        d["bbox0"] = d["bbox"]
                        d["bbox"] = [gx(best[0]), gy(best[1]), gx(best[2]), gy(best[3])]
                with ThreadPoolExecutor(max(1, a.verify_workers)) as ex_:
                    list(ex_.map(one_refine, lst))
            if a.verify_q == "detpo":
                # --verify-q detpo: DetPO's VQA-score question (with the class text, as their "+ VQA Score" row), one
                # box per call (its score does not depend on other boxes), the box drawn in red (width 3 px), image
                # first. --verify-view crop: on our zoomed crop around the box; image: on the whole image (as DetPO).
                # Score = P(Yes) / (P(Yes) + P(No)) of the first answer token.
                d0_ = descs.get(cls)
                vq_ = MEDIA + "\n" + (f"Given the '{cls}' class defined as follows: {d0_}\n\n" if d0_ else "") + \
                    (f"Is the main subject or object being referred to as: '{cls}' located inside the red bounding box "
                     "in the image? Please answer Yes or No. Note: The object should be entirely inside the bounding box, "
                     "with no part outside, and it must be the only object present inside - no other objects should "
                     "appear within the box.")
                whole_ = {}
                print(f"[{cls}] {name}: verificando {len(todo)} caixa(s), pergunta do DetPO ({a.verify_view}) ...", flush=True)

                def one_q(d):
                    x1, y1 = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                    x2, y2 = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                    if a.verify_view == "crop":
                        box, im_ = crop_of(d, a.verify_side)
                        sd_ = max(box[2] - box[0], box[3] - box[1])
                        ox_, oy_ = (sd_ - (box[2] - box[0])) // 2, (sd_ - (box[3] - box[1])) // 2
                        s_ = a.verify_side / sd_
                        rect = [(x1 - box[0] + ox_) * s_, (y1 - box[1] + oy_) * s_,
                                (x2 - box[0] + ox_) * s_, (y2 - box[1] + oy_) * s_]
                    else:
                        with _calls_lock:
                            if "im" not in whole_:
                                t_ = plan.copy(); t_.thumbnail((a.view_side, a.view_side), Image.LANCZOS)
                                whole_["im"] = t_
                        im_ = whole_["im"].copy()
                        s_ = im_.size[0] / W
                        rect = [x1 * s_, y1 * s_, x2 * s_, y2 * s_]
                    ImageDraw.Draw(im_).rectangle(rect, outline=(255, 0, 0), width=3)
                    key = ["verify_q", a.verify_q, a.verify_view, vq_, stem, kw,
                           [round(v, 2) for v in d["bbox"]], im_.size] + vtag
                    count_call("verify", im_.size)
                    set_conf(d, cached(out, key, lambda: yes_prob(chat(a, [im_], vq_, 1, logprobs=True) or {})))
                with ThreadPoolExecutor(max(1, a.verify_workers)) as ex_:
                    list(ex_.map(one_q, todo))
            elif a.verify_batch > 1:   # N caixas por pergunta: mosaico numerado, uma letra Y/N por caixa
                B, T = a.verify_batch, a.verify_tile
                groups_ = [todo[i:i + B] for i in range(0, len(todo), B)]
                print(f"[{cls}] {name}: verificando {len(todo)} caixa(s) em {len(groups_)} pergunta(s) de até {B} ...", flush=True)
                obj = "symbol" if a.domain == "pid" else "object"

                def one_batch(g_):
                    n_ = len(g_)
                    cols = min(4, n_); rows = (n_ + cols - 1) // cols
                    M = Image.new("RGB", (cols * T, rows * T), (255, 255, 255))
                    dr_ = ImageDraw.Draw(M)
                    boxes_ = []
                    for k_, d in enumerate(g_):
                        box, t_ = crop_of(d, T)
                        boxes_.append(box)
                        M.paste(t_, ((k_ % cols) * T, (k_ // cols) * T))
                        dr_.rectangle([(k_ % cols) * T, (k_ // cols) * T, (k_ % cols) * T + 22, (k_ // cols) * T + 16],
                                      fill=(255, 255, 255))
                        dr_.text(((k_ % cols) * T + 4, (k_ // cols) * T + 2), str(k_ + 1), fill=(0, 0, 0))
                    pr_ = K["head"] + VERIFY_BATCH.format(n=n_, noun=noun, obj=obj, cls=cls, match=K["match"])
                    gram = "root ::= " + ' " " '.join(["yn"] * n_) + '\nyn ::= "Y" | "N"'
                    key = ["verify_batch", pr_, K["refs"], stem, kw, boxes_, T] + vtag
                    count_call("verify", M.size)

                    def call_():
                        ch_ = chat(a, K["refs"] + [M], pr_, 2 * n_ + 2, logprobs=True, grammar=gram)
                        try:
                            toks = ch_["logprobs"]["content"]
                        except (KeyError, TypeError):
                            return None
                        ps = []
                        for t in toks:
                            py = sum(math.exp(x["logprob"]) for x in t["top_logprobs"] if x["token"].strip().upper() == "Y")
                            pn = sum(math.exp(x["logprob"]) for x in t["top_logprobs"] if x["token"].strip().upper() == "N")
                            if t["token"].strip().upper() in ("Y", "N"):
                                ps.append(py / (py + pn) if py + pn else (1.0 if t["token"].strip().upper() == "Y" else 0.0))
                        return ps if len(ps) == n_ else None
                    ps = cached(out, key, call_)
                    for d, p in zip(g_, ps or [None] * n_):
                        set_conf(d, p)
                with ThreadPoolExecutor(max(1, a.verify_workers)) as ex_:
                    list(ex_.map(one_batch, groups_))
            else:
                print(f"[{cls}] {name}: verificando {len(todo)} caixa(s), uma pergunta Yes/No por caixa ...", flush=True)

                def one_box(d):
                    box, sq = crop_of(d, a.verify_side)
                    key = ["verify", prompt, K["refs"], stem, kw, box, a.verify_side] + vtag
                    count_call("verify", (a.verify_side, a.verify_side))
                    set_conf(d, cached(out, key, lambda: yes_prob(chat(a, K["refs"] + [sq], prompt, 1, logprobs=True) or {})))
                with ThreadPoolExecutor(max(1, a.verify_workers)) as ex_:
                    list(ex_.map(one_box, todo))
            print(f"    [{cls}] {name}: {len(todo)} caixas verificadas em {time.perf_counter() - t0:.0f} s", flush=True)
            with _calls_lock:
                CALLS["verify_seconds"] = CALLS.get("verify_seconds", 0) + round(time.perf_counter() - t0, 1)
            if a.box_tau is not None:
                n0 = len(lst)
                lst[:] = [d for d in lst if d["confidence"] >= a.box_tau]
                print(f"[{cls}] {name}: {n0 - len(lst)} caixa(s) descartada(s) com P(Yes) < {a.box_tau}", flush=True)

        d_ = descs.get(cls)   # mapa de atenção da classe (usado por --bg-score attn e por --prior-ratio)

        def map_compute():
            img = plan.copy()
            if a.map_side > 0:
                img.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
            w_ = "symbol" if a.domain == "pid" else "object"
            if a.bg_map == "tad":   # TAD do HiDe (mesma conta do k_clusters_dota_tad.py / mask_test.py)
                from scipy import ndimage
                nrm = lambda x: (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
                sm = lambda A: np.stack([nrm(ndimage.gaussian_filter(np.nan_to_num(x), a.tad_sigma)) for x in A])
                with map_lock:
                    rd = get_map_reader()
                    q = f'Is there at least one "{cls}" {w_} in this image? Answer Yes or No.'
                    attc, _ = rd(img, q, cross=f'\nWhat a "{cls}" {w_} looks like: {d_}\n', per_token=True)
                    A = sm(attc[map_layer_idx(attc.shape[0])].mean(0))          # [palavras, h, w]

                    def bg_compute():   # o fundo não depende da classe: uma vez por imagem
                        atts, _ = rd(img, "Describe the image.", cross="\n" + a.tad_search + "\n", per_token=True)
                        return sm(atts[map_layer_idx(atts.shape[0])].mean(0)).mean(0).tolist()
                    Sb = np.array(cached(out, ["tadbg", a.map_model, a.map_layers, a.map_side, a.tad_sigma,
                                               a.tad_search, stem, kw], bg_compute), dtype=np.float32)
                m_ = np.clip(A - Sb[None], 0, None).mean(0)
                return (m_ / max(float(m_.sum()), 1e-30)).tolist()
            with map_lock:
                rd = get_map_reader()
                q = f'Is there at least one "{cls}" {w_} in this image? Answer Yes or No.'
                att = rd(img, q, cross=f'\nWhat a "{cls}" {w_} looks like: {d_}\n',
                         stop_after=max(l for l, _ in map_heads) if map_heads else None)   # só até a última cabeça usada
                if map_heads:
                    sel = np.stack([att[l, h] for l, h in map_heads])
                else:   # todas as cabeças das camadas pedidas (índices = posição entre as camadas de atenção)
                    Ls = map_layer_idx(att.shape[0])
                    sel = att[Ls].reshape(-1, att.shape[2], att.shape[3])
                okh = np.isfinite(sel).all((1, 2)) & (sel.sum((1, 2)) > 0)   # sem cabeças com NaN/inf/vazias
                if not okh.any():
                    sys.exit(f"mapa de {cls} em {stem}: todas as cabeças com NaN/inf")
                sel = sel[okh]
                mm_ = (sel / sel.sum((1, 2), keepdims=True)).mean(0)
            return np.nan_to_num(mm_).tolist()
        mkey = ["mapgrid", a.map_model, map_heads or ["layers", a.map_layers], a.map_side, d_, cls, stem, kw] + \
            (["tad", a.tad_sigma, a.tad_search] if a.bg_map == "tad" else [])

        finals_k, map_stats, finals_t, stats_t, finals_c, stats_c, finals_w, stats_w = {}, {}, {}, {}, {}, {}, {}, {}
        gate_cov = None   # (regiões detectadas, as que têm objeto, objetos cobertos, objetos): só no gate Yes/No e na grade
        if a.gate == "map":
            if not descs.get(cls):
                sys.exit(f"--gate map: a classe '{cls}' não tem descrição em {a.desc}")
            regions = [(0, 0, W, H)]
            for _ in range(a.max_depth):
                regions = [c for r in regions for c in quadrants(r, a.overlap)]

            m_last = []

            def grid_for(c, desc=None):
                """Mapa da descrição da classe c nesta planta (guardado no cache). Com desc, usa esse texto no lugar da
                descrição da classe (a consulta neutra usa c = 'symbol')."""
                d_ = desc if desc is not None else descs[c]

                def compute():
                    img = plan.copy()
                    if a.map_side > 0:
                        img.thumbnail((a.map_side, a.map_side), Image.LANCZOS)
                    with map_lock:
                        if map_heads:
                            w_ = "symbol" if a.domain == "pid" else "object"   # palavra do domínio
                            q = f'Is there at least one "{c}" {w_} in this image? Answer Yes or No.'
                            att = map_reader(img, q, cross=f'\nWhat a "{c}" {w_} looks like: {d_}\n',
                                             stop_after=max(l for l, _ in map_heads))
                            sel = np.stack([att[l, h] for l, h in map_heads])
                            mm_ = (sel / np.maximum(sel.sum((1, 2), keepdims=True), 1e-30)).mean(0)
                        else:
                            mm_ = AM.description_map(map_reader, img, c, d_)
                    return np.nan_to_num(mm_).tolist()
                key = ["mapgrid", a.map_model, map_heads or a.map_layers, a.map_side, d_, c, stem, kw]
                return np.array(cached(out, key, compute))

            t0 = time.perf_counter()
            print(f"[{cls}] {name}: calculando o mapa de atenção da descrição ...", flush=True)
            m_cls = grid_for(cls)

            def variant_map(v):
                """O mapa da classe menos o que a variante tira (só a parte positiva)."""
                comps = [] if v == "plain" else v.split("+")
                if not comps:
                    return m_cls
                sub = np.zeros_like(m_cls)
                if "contrast" in comps:   # a média dos mapas de todas as classes
                    sub = sub + np.mean([m_cls if c == cls else grid_for(c) for c in contrast_classes], axis=0)
                if "neutral" in comps:    # uma consulta genérica sobre símbolos, igual para todas as classes
                    sub = sub + a.neutral_alpha * grid_for("symbol", a.neutral_desc)
                if "blank" in comps:      # uma consulta sobre o espaço vazio, igual para todas as classes
                    sub = sub + a.blank_alpha * grid_for("blank", a.blank_desc)
                return np.maximum(m_cls - sub, 0.0)

            ks_cls = sorted(set(map_ks) | ({gate_k[cls]} if cls in gate_k else set()))   # os K pedidos + o do gate
            vmaps = {v: variant_map(v) for v in variants}
            print(f"[{cls}] {name}: mapas {variants}", flush=True)
            m = vmaps[variants[0]]   # o primeiro mapa também guia tau, clusters, janelas e --vis
            m_last[:] = [m]
            gh, gw = m.shape
            ys, xs = (np.arange(gh) + 0.5) / gh * H, (np.arange(gw) + 0.5) / gw * W
            agg = np.max if a.map_agg == "max" else np.mean
            sc_v = {v: [float(agg(mv[np.ix_((ys >= r[1]) & (ys <= r[3]), (xs >= r[0]) & (xs <= r[2]))])) for r in regions]
                    for v, mv in vmaps.items()}
            sc = sc_v[variants[0]]
            # clusters de atenção: centros em pixels da planta; cada região conta quantos centros contém
            clusters = {z: [((c + 0.5) / gw * W, (r + 0.5) / gh * H, mass, n)
                            for r, c, mass, n in attention_clusters(m, z, a.map_cluster_min)] for z in map_zs}

            print(f"[{cls}] {name}: mapa pronto em {time.perf_counter() - t0:.0f}s", flush=True)
            order = sorted(range(len(regions)), key=lambda i: -sc[i])
            top = max(sc) or 1.0
            order_v = {v: sorted(range(len(regions)), key=lambda i, s=s_: -s[i]) for v, s_ in sc_v.items()}
            rank_v = {v: {i: p for p, i in enumerate(o)} for v, o in order_v.items()}
            mean_sc = float(np.mean(sc)) or 1.0
            sel_t = {t: [i for i in order if sc[i] >= t * mean_sc] for t in map_taus}   # limiar adaptativo
            in_reg = lambda r, x, y: r[0] <= x <= r[2] and r[1] <= y <= r[3]
            sel_c = {}
            for z, cl in clusters.items():   # regiões com algum cluster, as com mais clusters primeiro
                cnt = [sum(in_reg(r, x, y) for x, y, _, _ in cl) for r in regions]
                sel_c[z] = sorted([i for i in range(len(regions)) if cnt[i] > 0], key=lambda i: (-cnt[i], -sc[i]))
            n_detect = max([max(ks_cls)] + [len(v) for v in sel_t.values()] + [len(v) for v in sel_c.values()])
            to_detect = list(order[:n_detect])
            for v in variants[1:]:   # as K melhores dos outros mapas que ainda não estão na lista
                to_detect += [i for i in order_v[v][:max(ks_cls)] if i not in to_detect]
            n_detect = len(to_detect)
            print(f"[{cls}] {name}: detectando as {n_detect} regiões de nota mais alta"
                  + "".join(f"; tau={t}: {len(v)} regiões" for t, v in sel_t.items())
                  + "".join(f"; z={z}: {len(clusters[z])} clusters em {len(v)} regiões" for z, v in sel_c.items()),
                  flush=True)
            if a.vis:   # uma imagem por K: mapa (vermelho), regiões escolhidas (azul), GT (verde)
                base = plan.copy()
                base.thumbnail((2000, 2000))
                mm = np.nan_to_num(m_last[0])
                hm = Image.fromarray(np.uint8(255 * np.clip(mm / max(np.percentile(mm, 99), 1e-30), 0, 1)))
                base = Image.composite(Image.new("RGB", base.size, (255, 0, 0)), base,
                                       hm.resize(base.size, Image.BILINEAR).point(lambda v: v * 0.6))
                sx, sy = base.size[0] / W, base.size[1] / H
                (out / "vis_map").mkdir(exist_ok=True)
                for k, chosen in [(k, order[:k]) for k in map_ks] + [(f"tau{t}", sel_t[t]) for t in map_taus] \
                        + [(f"z{z}", sel_c[z]) for z in map_zs]:
                    img_k = base.copy()
                    dr = ImageDraw.Draw(img_k)
                    if str(k).startswith("z"):   # centros dos clusters em amarelo
                        for x, y, _, _ in clusters[float(str(k)[1:])]:
                            dr.ellipse([x * sx - 5, y * sy - 5, x * sx + 5, y * sy + 5], fill=(255, 200, 0))
                    for i in chosen:
                        r = regions[i]
                        dr.rectangle([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy], outline=(0, 90, 255), width=3)
                    for b in gts[(name, cls)]:
                        dr.rectangle([b[0] / kw / 1000 * W * sx, b[1] / 1000 * H * sy,
                                      b[2] / kw / 1000 * W * sx, b[3] / 1000 * H * sy], outline=(0, 170, 0), width=2)
                    dr.rectangle([0, 0, 520, 30], fill=(255, 255, 255))
                    dr.text((6, 8), f"{cls} ({k}): {len(chosen)} de {len(regions)} regioes escolhidas (azul); GT verde",
                            fill=(0, 0, 0))
                    img_k.save(out / "vis_map" / f"{E.slug(cls)}_{stem}_K{k}.png")
            t0 = time.perf_counter()
            for rank, i in enumerate(to_detect):
                n0 = len(dets)
                run_detect(regions[i], a.max_depth, True, sc[i] / top)   # confiança = nota do mapa (0..1)
                for d in dets[n0:]:
                    d["rank"], d["ridx"] = rank_v[variants[0]][i], i
                el = time.perf_counter() - t0
                print(f"    [{cls}] {name}: região {rank + 1}/{n_detect} (nota {sc[i]:.2f}): "
                      f"{len(dets) - n0} caixa(s); {el / (rank + 1):.1f}s por região, "
                      f"falta ~{el / (rank + 1) * (n_detect - rank - 1) / 60:.1f} min neste par", flush=True)
            verify_boxes()
            for v in variants:   # resultado de cada mapa e cada K: só as caixas das k regiões de nota mais alta DESSE mapa
                top_v = max(sc_v[v]) or 1.0
                for k in ks_cls:
                    dk = [d for d in dets if rank_v[v][d["ridx"]] < k]
                    if not a.box_verify:   # sem verificação, a confiança é a nota da região neste mapa
                        dk = [{**d, "confidence": sc_v[v][d["ridx"]] / top_v} for d in dk]
                    fk = E.nms(dk, a.nms, cross_class=False) if a.nms > 0 else dk
                    if kw < 1.0:
                        fk = [{**d, "bbox": [d["bbox"][0] * kw, d["bbox"][1], d["bbox"][2] * kw, d["bbox"][3]]} for d in fk]
                    finals_k[(v, k)] = fk
            inside = lambda r, cx, cy: r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
            has_obj = [any(inside(r, cx, cy) for cx, cy in centres) for r in regions]
            for v in variants:   # regiões escolhidas sem nenhum objeto, e objetos cobertos, em cada mapa
                for k in ks_cls:
                    sel = order_v[v][:k]
                    n_emp = sum(not has_obj[i] for i in sel)
                    cov = sum(any(inside(regions[i], cx, cy) for i in sel) for cx, cy in centres)
                    map_stats[(v, k)] = (n_emp, len(sel), cov, len(centres), sum(not h for h in has_obj), len(regions))
                    print(f"    [{cls}] {name}: {v} K={k}: {n_emp} de {len(sel)} regiões escolhidas sem objeto; "
                          f"cobrem {cov} de {len(centres)} objeto(s) (a planta tem {sum(not h for h in has_obj)} "
                          f"de {len(regions)} regiões sem objeto)", flush=True)
            for t in map_taus:   # limiar adaptativo: caixas só das regiões acima de tau x média
                keep = set(sel_t[t])
                dt = [d for d in dets if d["ridx"] in keep]
                ft = E.nms(dt, a.nms, cross_class=False) if a.nms > 0 else dt
                if kw < 1.0:
                    ft = [{**d, "bbox": [d["bbox"][0] * kw, d["bbox"][1], d["bbox"][2] * kw, d["bbox"][3]]} for d in ft]
                finals_t[t] = ft
                sel = sel_t[t]
                n_emp = sum(not has_obj[i] for i in sel)
                cov = sum(any(inside(regions[i], cx, cy) for i in sel) for cx, cy in centres)
                stats_t[t] = (n_emp, len(sel), cov, len(centres), sum(not h for h in has_obj), len(regions))
                print(f"    [{cls}] {name}: tau={t}: {len(sel)} de {len(regions)} regiões escolhidas, {n_emp} sem objeto; "
                      f"cobrem {cov} de {len(centres)} objeto(s)", flush=True)
            for z in map_zs:   # seleção por clusters de atenção
                keep = set(sel_c[z])
                dz = [d for d in dets if d["ridx"] in keep]
                fz = E.nms(dz, a.nms, cross_class=False) if a.nms > 0 else dz
                if kw < 1.0:
                    fz = [{**d, "bbox": [d["bbox"][0] * kw, d["bbox"][1], d["bbox"][2] * kw, d["bbox"][3]]} for d in fz]
                finals_c[z] = fz
                sel = sel_c[z]
                n_emp = sum(not has_obj[i] for i in sel)
                cov = sum(any(inside(regions[i], cx, cy) for i in sel) for cx, cy in centres)
                stats_c[z] = (n_emp, len(sel), cov, len(centres), len(clusters[z]))
                print(f"    [{cls}] {name}: z={z}: {len(clusters[z])} clusters (GT: {len(centres)} objetos) -> "
                      f"{len(sel)} regiões, {n_emp} sem objeto; cobrem {cov} de {len(centres)} objeto(s)", flush=True)
            if map_wins:   # janelas centradas nos clusters, cobrindo os centros vizinhos (do cluster mais forte ao mais fraco)
                cl = sorted(attention_clusters(m, a.map_win_z, a.map_cluster_min), key=lambda c: -c[2])
                S = a.map_win_size
                wins, cents = [], [((c + 0.5) / gw * W, (r + 0.5) / gh * H) for r, c, _, _ in cl]
                if a.map_win_mode == "adaptive":
                    allw = adaptive_boxes(m, a.adapt_th, a.adapt_pad, a.adapt_min, W, H)
                    wins = allw[:max(map_wins)]
                    cents = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in wins]
                    print(f"[{cls}] {name}: {len(allw)} patch(es) adaptativo(s) (limiar {a.adapt_th}, margem "
                          f"{a.adapt_pad}, mín {a.adapt_min} px), usando {len(wins)} (GT: {len(centres)} objetos)",
                          flush=True)
                else:
                    for x, y in cents:
                        if len(wins) >= max(map_wins):
                            break
                        if any(inside(wb, x, y) for wb in wins):
                            continue
                        x0 = int(min(max(0.0, x - S / 2), max(0.0, W - S)))
                        y0 = int(min(max(0.0, y - S / 2), max(0.0, H - S)))
                        wins.append((x0, y0, min(W, x0 + S), min(H, y0 + S)))
                    print(f"[{cls}] {name}: {len(cl)} clusters (z={a.map_win_z}) -> {len(wins)} janela(s) de {S} px "
                          f"(GT: {len(centres)} objetos)", flush=True)
                wdets, t0 = [], time.perf_counter()
                for j, wb in enumerate(wins):
                    n0 = len(dets)
                    run_detect(wb, a.max_depth, True, 1.0)
                    detected.pop()   # a janela não entra na contagem de regiões das outras tabelas
                    new = dets[n0:]
                    del dets[n0:]
                    for d in new:
                        d["widx"] = j
                    wdets += new
                    el = time.perf_counter() - t0
                    print(f"    [{cls}] {name}: janela {j + 1}/{len(wins)}: {len(new)} caixa(s); "
                          f"falta ~{el / (j + 1) * (len(wins) - j - 1) / 60:.1f} min neste par", flush=True)
                verify_boxes(wdets)
                for nb in map_wins:
                    dw = [d for d in wdets if d["widx"] < nb]
                    fw = E.nms(dw, a.nms, cross_class=False) if a.nms > 0 else dw
                    if kw < 1.0:
                        fw = [{**d, "bbox": [d["bbox"][0] * kw, d["bbox"][1], d["bbox"][2] * kw, d["bbox"][3]]} for d in fw]
                    finals_w[nb] = fw
                    sel = wins[:nb]
                    n_emp = sum(not any(inside(wb, cx, cy) for cx, cy in centres) for wb in sel)
                    cov = sum(any(inside(wb, cx, cy) for wb in sel) for cx, cy in centres)
                    stats_w[nb] = (n_emp, len(sel), cov, len(centres), len(cl))
                    print(f"    [{cls}] {name}: orçamento {nb}: {len(sel)} janela(s), {n_emp} sem objeto; "
                          f"cobrem {cov} de {len(centres)} objeto(s)", flush=True)
                if a.vis:   # janelas (azul), centros dos clusters (amarelo), GT (verde)
                    base = plan.copy()
                    base.thumbnail((2000, 2000))
                    mm = np.nan_to_num(m)
                    hm = Image.fromarray(np.uint8(255 * np.clip(mm / max(np.percentile(mm, 99), 1e-30), 0, 1)))
                    base = Image.composite(Image.new("RGB", base.size, (255, 0, 0)), base,
                                           hm.resize(base.size, Image.BILINEAR).point(lambda v: v * 0.6))
                    sx, sy = base.size[0] / W, base.size[1] / H
                    for nb in map_wins:
                        img_w = base.copy()
                        dr = ImageDraw.Draw(img_w)
                        for x, y in cents:
                            dr.ellipse([x * sx - 4, y * sy - 4, x * sx + 4, y * sy + 4], fill=(255, 200, 0))
                        for wb in wins[:nb]:
                            dr.rectangle([wb[0] * sx, wb[1] * sy, wb[2] * sx, wb[3] * sy], outline=(0, 90, 255), width=3)
                        for b in gts[(name, cls)]:
                            dr.rectangle([b[0] / kw / 1000 * W * sx, b[1] / 1000 * H * sy,
                                          b[2] / kw / 1000 * W * sx, b[3] / 1000 * H * sy], outline=(0, 170, 0), width=2)
                        dr.rectangle([0, 0, 560, 30], fill=(255, 255, 255))
                        dr.text((6, 8), f"{cls}: {len(wins[:nb])} janelas (azul), centros (amarelo), GT (verde)",
                                fill=(0, 0, 0))
                        (out / "vis_map").mkdir(exist_ok=True)
                        img_w.save(out / "vis_map" / f"{E.slug(cls)}_{stem}_win{nb}.png")
            covered = sum(any(inside(regions[i], cx, cy) for i in order[:max(map_ks)]) for cx, cy in centres)
            print(f"[{cls}] {name}: mapa -> {len(regions)} regiões ordenadas; as {max(map_ks)} primeiras cobrem "
                  f"{covered} de {len(centres)} objeto(s)", flush=True)
        elif a.gate == "bg":   # crops do DINOv2 (fundo), um cálculo por planta servindo a todas as classes
            key = ["bgcrops2", a.bg_model, a.bg_scale, a.bg_top, a.bg_pad, a.bg_min, a.bg_train_ann, a.bg_n_train,
                   a.bg_bank, stem, kw] + ([a.bg_max] if a.bg_max > 0 else []) + \
                  (["rarity", a.bg_k, a.bg_radius] if a.bg_score == "rarity" else []) + \
                  (["attnk", a.bg_clusters, a.bg_cluster_max] if a.bg_score == "attn" else []) + \
                  (["cluster", a.bg_clusters, a.bg_cluster_tau, a.bg_cluster_max, a.bg_cluster_view,
                    a.bg_cluster_floor, a.bg_cluster_top]
                   + ([a.bg_cluster_ask, a.classes] if a.bg_cluster_ask != "generic" else [])
                   if a.bg_score == "cluster" else []) + \
                  ([a.bg_cut] + ([a.bg_z] if a.bg_cut == "mad" else []) if a.bg_cut != "top" else [])
            with multi_master:   # uma planta calcula os crops uma vez só; as outras classes leem do cache
                plock = multi_locks.setdefault("crops:" + stem, threading.Lock())
            if a.bg_score == "attn":   # grupos do DINO escolhidos pela atenção do VLM para ESTA classe
                d_ = descs.get(cls)
                if not d_:
                    sys.exit(f"--bg-score attn: a classe '{cls}' não tem descrição em {a.desc}")

                with plock:
                    lab = np.array(cached(out, key + ["labels"], lambda: bgc.labels(plan).tolist()))
                gh, gw = lab.shape
                if a.bg_map == "gt":   # teto: as caixas do GT no lugar da atenção
                    g = np.zeros((gh, gw), np.float32)
                    for b in gts[(name, cls)]:
                        x1_, x2_ = b[0] / kw / 1000 * W, b[2] / kw / 1000 * W
                        y1_, y2_ = b[1] / 1000 * H, b[3] / 1000 * H
                        c0_, r0_ = min(int(x1_ / W * gw), gw - 1), min(int(y1_ / H * gh), gh - 1)
                        g[r0_:max(int(np.ceil(y2_ / H * gh)), r0_ + 1), c0_:max(int(np.ceil(x2_ / W * gw)), c0_ + 1)] = 1
                else:
                    count_call("attn_map_tad" if a.bg_map == "tad" else "attn_map")   # 1 forward do Qwen local (+ fundo do TAD 1x por imagem)
                    amap = np.array(cached(out, mkey, map_compute), dtype=np.float32)
                    g = np.asarray(Image.fromarray(amap, mode="F").resize((gw, gh), Image.BILINEAR))
                size = np.bincount(lab.ravel(), minlength=a.bg_clusters) / lab.size
                score = [float(g[lab == j].mean()) if (lab == j).any() and size[j] <= a.bg_cluster_max else -1.0
                         for j in range(a.bg_clusters)]
                chosen = [int(j) for j in np.argsort(score)[::-1][:a.bg_attn_top] if score[j] >= 0]
                if a.bg_choose != "attn" and a.bg_map != "gt":   # escolha zero-shot por uma pergunta (mosaico)
                    import mosaic_lib as ML
                    M_, rows_ = ML.build(plan, lab, g, sample=a.mosaic_sample)
                    dom_ = a.mosaic_domain or {"aerial": "aerial image", "pid": "piping and instrumentation diagram (P&ID)"
                                               }.get(a.domain, "photo")
                    q_ = ML.prompt(len(rows_), dom_, cls, d_)
                    def mos_compute():
                        r_ = chat(a, [M_], MEDIA + q_, 1, logprobs=True)
                        try:
                            pr_ = ML.row_probs(r_["logprobs"]["content"][0]["top_logprobs"], len(rows_))
                        except (KeyError, IndexError, TypeError):
                            return None
                        return {str(rows_[i - 1]): v for i, v in pr_.items()}
                    count_call("mosaic")
                    with _calls_lock:
                        CALLS["mosaic_img_tokens"] = CALLS.get("mosaic_img_tokens", 0) + math.ceil(M_.size[0] / TOKEN_PX[0]) * math.ceil(M_.size[1] / TOKEN_PX[0])   # px per token as in count_call
                    mp_ = cached(out, ["mosaic", mkey, a.mosaic_sample, dom_, q_], mos_compute)
                    if mp_:
                        att_ = np.array([g[lab == j].mean() for j in rows_])
                        an_ = (att_ - att_.min()) / (att_.max() - att_.min() + 1e-12)
                        sc_ = [mp_.get(str(j), 0.0) * ((a.mosaic_alpha + an_[i]) if a.bg_choose == "combo" else 1.0)
                               for i, j in enumerate(rows_)]
                        chosen = [int(rows_[int(np.argmax(sc_))])]
                        print(f"[{cls}] {name}: mosaico ({a.bg_choose}): grupo {chosen[0]}; P = "
                              + ", ".join(f"{j}:{mp_.get(str(j), 0):.2f}" for j in rows_), flush=True)
                        if a.bg_union_attn:   # two signals disagree -> take both groups
                            ja_ = int(rows_[int(np.argmax(att_))])
                            if ja_ not in chosen:
                                chosen.append(ja_)
                                print(f"[{cls}] {name}: união com a atenção: + grupo {ja_}", flush=True)
                if os.environ.get("BG_FORCE_GROUPS"):   # escolha feita fora (ex.: mosaico): {"<classe>__<stem>": [grupos]}
                    _fg = json.load(open(os.environ["BG_FORCE_GROUPS"])).get(f"{E.slug(cls)}__{stem}")
                    if _fg is not None:
                        chosen = [int(j) for j in _fg]
                if a.bg_attn_ratio > 0 and chosen:   # adaptativo: o 2º (3º...) só entra se a atenção estiver em dúvida
                    chosen = chosen[:1] + [j for j in chosen[1:] if score[j] >= a.bg_attn_ratio * score[chosen[0]]]
                if os.environ.get("BG_DUMP"):   # análise offline: grupos, atenção e GT desta unidade
                    gtb = [[b[0] / kw / 1000 * gw, b[1] / 1000 * gh, b[2] / kw / 1000 * gw, b[3] / 1000 * gh]
                           for b in gts[(name, cls)]]
                    dd = Path(os.environ["BG_DUMP"]); dd.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(dd / f"{E.slug(cls)}__{stem}.npz", lab=lab, g=g, size=size,
                                        score=np.array(score), gt=np.array(gtb, np.float32).reshape(-1, 4),
                                        chosen=np.array(chosen, dtype=np.int64))
                    if os.environ.get("BG_DUMP_ONLY"):   # só os dados dos grupos: nenhuma chamada ao VLM
                        return unit, [], 0, [], {}, {}, {}, {}, {}, {}, {}, {}, None
                print(f"    [{cls}] {name}: grupos pela atenção: " + ", ".join(
                    f"{j}:{100 * size[j]:.0f}%/a={score[j]:.2e}" + ("*" if j in chosen else "")
                    for j in np.argsort(score)[::-1][:6]) + "  (* = escolhidos)", flush=True)
                S = np.isin(lab, chosen).astype(np.float32)
                zoom_mask["S"] = S > 0
                zoom_mask["g"] = g
                ck = key + ["attn", cls, a.bg_attn_top] + chosen + \
                    (["hull", a.bg_hull_gap, a.bg_hull_min] if a.bg_crop == "hull" else []) + \
                    (["areas", a.bg_hull_gap, a.bg_hull_min, a.bg_min, a.bg_pad] if a.bg_crop == "areas" else []) + \
                    (["adaptive", a.bg_ad_max, a.bg_ad_min, a.bg_ad_fill, a.overlap, a.bg_pad]
                     if a.bg_crop == "adaptive" else []) + \
                    (["grid", a.bg_grid_cell, a.bg_grid_margin, a.bg_grid_min] if a.bg_crop == "grid" else [])
                crops = [tuple(c) for c in cached(
                    out, ck, lambda: bgc.crops_hull(plan, S) if a.bg_crop in ("hull", "areas")
                    else bgc.crops_adaptive(plan, S) if a.bg_crop == "adaptive"
                    else bgc.crops_grid(plan, S) if a.bg_crop == "grid" else bgc.crops(plan, S))]
                if crops and a.bg_cover > 0 and a.bg_area_view:
                    area_views[:] = [tuple(int(v) for v in c[:4]) for c in crops if max(c[2] - c[0], c[3] - c[1]) > a.bg_cover]
                if crops and a.bg_cover > 0:   # mancha grande -> janelas menores que seguem a forma dela
                    fy_, fx_ = H / gh, W / gw
                    Sm_, pc_ = S > 0, a.bg_pad
                    ty_ = max(1, int(a.bg_cover / fy_) - 2 * pc_)   # lado da janela em patches (com a margem dentro)
                    tx_ = max(1, int(a.bg_cover / fx_) - 2 * pc_)
                    n_antes, new_ = len(crops), []
                    for c in crops:
                        if max(c[2] - c[0], c[3] - c[1]) <= a.bg_cover:
                            new_.append(c)
                            continue
                        r0, r1 = int(c[1] // fy_), int(np.ceil(c[3] / fy_))
                        c0, c1 = int(c[0] // fx_), int(np.ceil(c[2] / fx_))
                        M_ = Sm_[r0:r1, c0:c1].copy()
                        while M_.any():   # cobertura gulosa: patch do grupo mais acima ainda descoberto -> janela
                            ys_, xs_ = np.nonzero(M_)
                            y_ = int(ys_.min()); x_ = int(xs_[ys_ == y_].min())
                            xa_ = int(max(0, min(M_.shape[1] - tx_, x_ - tx_ // 2)))
                            wy_, wx_ = np.nonzero(M_[y_:y_ + ty_, xa_:xa_ + tx_])
                            M_[y_:y_ + ty_, xa_:xa_ + tx_] = False
                            # a janela encolhe até os patches do grupo que ela cobre (tamanho dinâmico)
                            new_.append((int(max(0, (c0 + xa_ + wx_.min() - pc_) * fx_)),
                                         int(max(0, (r0 + y_ + wy_.min() - pc_) * fy_)),
                                         int(min(W, (c0 + xa_ + wx_.max() + 1 + pc_) * fx_)),
                                         int(min(H, (r0 + y_ + wy_.max() + 1 + pc_) * fy_))))
                    crops = new_
                    print(f"    [{cls}] {name}: cobertura das manchas grandes: {n_antes} -> {len(crops)} janela(s) "
                          f"(lado <= {a.bg_cover} px)", flush=True)
                if crops and a.bg_pack > 0 and not (a.bg_collage or a.bg_pieces):   # manchas vizinhas -> uma janela só (lado <= --bg-pack)
                    n_antes, cur = len(crops), [list(c) for c in crops]
                    merged = True
                    while merged:
                        merged = False
                        cur.sort(key=lambda c: (c[1], c[0]))
                        for i in range(len(cur)):
                            for j in range(i + 1, len(cur)):
                                u = [min(cur[i][0], cur[j][0]), min(cur[i][1], cur[j][1]),
                                     max(cur[i][2], cur[j][2]), max(cur[i][3], cur[j][3])]
                                if max(u[2] - u[0], u[3] - u[1]) <= a.bg_pack:
                                    cur[i] = u; del cur[j]; merged = True
                                    break
                            if merged:
                                break
                    crops = [tuple(c) for c in cur]
                    print(f"    [{cls}] {name}: manchas agrupadas: {n_antes} -> {len(crops)} janela(s) "
                          f"(lado <= {a.bg_pack} px)", flush=True)
                if crops and (a.bg_piece_top > 0 or a.bg_piece_mass < 1.0):
                    # nota de cada pedaço = atenção (do mapa usado na escolha) somada nos patches do grupo dentro dele
                    Sg = (S > 0) * np.clip(g, 0, None)
                    fy_, fx_ = H / gh, W / gw
                    sc_ = [float(Sg[int(c[1] // fy_):int(np.ceil(c[3] / fy_)), int(c[0] // fx_):int(np.ceil(c[2] / fx_))].sum())
                           for c in crops]
                    order_ = sorted(range(len(crops)), key=lambda i: -sc_[i])
                    tot_, acc_, keep_ = max(float(Sg.sum()), 1e-30), 0.0, []
                    for i in order_:
                        if (a.bg_piece_top > 0 and len(keep_) >= a.bg_piece_top) or acc_ / tot_ >= a.bg_piece_mass:
                            break
                        keep_.append(i); acc_ += sc_[i]
                    print(f"    [{cls}] {name}: pedaços pela atenção: {len(keep_)} de {len(crops)} "
                          f"({100 * min(acc_ / tot_, 1):.0f}% da atenção do grupo)", flush=True)
                    crops = [crops[i] for i in keep_]
            else:
                with plock:
                    crops = [tuple(c) for c in cached(out, key, lambda: bgc.crops(plan))]
            print(f"[{cls}] {name}: {len(crops)} crops de fundo ("
                  f"{'grupos aceitos' if a.bg_score in ('cluster', 'attn') else 'top ' + str(a.bg_top) + '%' if a.bg_cut == 'top' else a.bg_cut}, "
                  f"{'raridade k=' + str(a.bg_k) if a.bg_score == 'rarity' else 'grupos do DINO' if a.bg_score == 'cluster' else 'grupos pela atenção' if a.bg_score == 'attn' else 'banco do treino'})", flush=True)
            t0 = time.perf_counter()
            bg_log = []
            if a.bg_crop == "pyramid":   # a planta inteira é a raiz; não há lista de crops
                pyramid((0, 0, W, H), 0, bg_log)
                crops = []
            if a.bg_crop == "masked":   # mesma busca do --gate prob, mas o VLM só vê o(s) grupo(s): o resto fica cinza
                mk = Image.fromarray(np.uint8(255 * zoom_mask["S"])).resize((W, H), Image.NEAREST)
                masked["img"] = Image.composite(plan, Image.new("RGB", (W, H), (128, 128, 128)), mk)
                masked["tag"] = ["masked", a.bg_map, a.bg_clusters, a.bg_attn_top] + chosen
                if True:   # miniatura do que o VLM vê (barata), para conferir
                    (out / "vis_masked").mkdir(exist_ok=True)
                    tmb = masked["img"].copy(); tmb.thumbnail((1536, 1536))
                    tmb.save(out / "vis_masked" / f"{E.slug(cls)}_{stem}.jpg")
                visit((0, 0, W, H), 0)
                crops = []
            if a.bg_pieces and crops:   # --bg-pieces: each piece in its own call, no context added, image's own scale
                cap_ = max(1.0, a.view_side / max(W, H))
                for r in crops:
                    run_detect(tuple(int(v) for v in r[:4]), a.max_depth, True, 1.0, up_cap=cap_)
                crops = []
            if a.bg_collage and crops:   # --bg-collage: the pieces on canvases instead of one window each
                run_collage(crops, 1.0)
                crops = []
            for j, r in enumerate(crops):
                p = None
                if a.bg_yesno and not (a.bg_crop == "areas" and
                                       max(r[2] - r[0], r[3] - r[1]) > a.bg_ask_max * a.score_side):
                    # pergunta da classe antes de detectar no crop (areas: só se a área cabe na pergunta)
                    p = multi_yes(r, a.max_depth).get(cls) if a.bg_multi else p_yes(r, a.max_depth)
                    if p is not None:
                        has = any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for cx, cy in centres)
                        scored.append((p, has))
                        bg_log.append({"cls": cls, "stem": stem, "crop": list(r), "p": p, "has": has, "W": W, "H": H})
                        if p < (a.tau if a.bg_ask_tau is None else a.bg_ask_tau):
                            pruned.append(r)
                            continue
                if os.environ.get("BG_STOP_AFTER_ASK") == "1":   # análise: só a seleção das janelas, sem zoom nem detecção
                    bg_log.append({"cls": cls, "stem": stem, "crop": list(r), "p": p, "accepted": True, "W": W, "H": H})
                    continue
                if a.bg_zoom or a.bg_crop == "areas":   # opção A: zoom do gate dentro da região do DINO
                    zoom_region(r, a.max_depth, p if p is not None else 1.0)
                else:
                    run_detect(r, a.max_depth, True, p if p is not None else 1.0)
                if (j + 1) % 20 == 0 or j + 1 == len(crops):
                    el = time.perf_counter() - t0
                    print(f"    [{cls}] {name}: crop {j + 1}/{len(crops)}, "
                          f"falta ~{el / (j + 1) * (len(crops) - j - 1) / 60:.1f} min", flush=True)
            for r in area_views:   # --bg-area-view: the whole area in one window (reduced to --view-side)
                CALLS["area_views"] = CALLS.get("area_views", 0) + 1
                run_detect(r, a.max_depth, True, 1.0)
            if os.environ.get("BG_STOP_AFTER_ASK"):
                gtp = [[b[0] / kw / 1000 * W, b[1] / 1000 * H, b[2] / kw / 1000 * W, b[3] / 1000 * H] for b in gts[(name, cls)]]
                with map_lock:
                    with open(out / "selection.jsonl", "a") as fh:
                        fh.write(json.dumps({"unit": f"{E.slug(cls)}__{stem}", "cls": cls, "W": W, "H": H, "chosen": chosen,
                                             "crops": [list(c) for c in crops], "pruned": [list(c) for c in pruned],
                                             "accepted": [x["crop"] for x in bg_log if x.get("accepted")],
                                             "p": [x["p"] for x in bg_log if x.get("accepted")], "gt": gtp,
                                             "leaves": [list(r) for r, _ in detected]}) + "\n")
                return unit, [], 0, [], {}, {}, {}, {}, {}, {}, {}, {}, None
            if bg_log:   # P(Yes) de cada crop, para análises offline (ex.: comparar com a atenção)
                with map_lock:
                    with open(out / "bg_pyes.jsonl", "a") as fh:
                        for x in bg_log:
                            fh.write(json.dumps(x) + "\n")
            verify_boxes()
            if a.self_exemplar:
                second_chance()
            in_ = lambda r, cx, cy: r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
            kept = [r for r, _ in detected]   # com --bg-yesno, só os crops que passaram na pergunta
            if a.vis:   # nota do DINOv2 (vermelho), patches marcados (amarelo), crops aceitos (azul),
                #         recusados pelo Yes/No (cinza), GT (verde)
                S = bgc.scores(plan)
                base = plan.copy()
                base.thumbnail((3000, 3000))
                sx, sy = base.size[0] / W, base.size[1] / H
                lo, hi = np.percentile(S, 50), S.max()
                hm = Image.fromarray(np.uint8(255 * np.clip((S - lo) / max(hi - lo, 1e-9), 0, 1)))
                base = Image.composite(Image.new("RGB", base.size, (255, 0, 0)), base,
                                       hm.resize(base.size, Image.NEAREST).point(lambda v: v * 0.7))
                top = Image.fromarray(np.uint8(255 * (S >= bgc.threshold(S))))
                base = Image.composite(Image.new("RGB", base.size, (255, 200, 0)), base,
                                       top.resize(base.size, Image.NEAREST).point(lambda v: v * 0.5))
                dr = ImageDraw.Draw(base)
                lw = max(2, base.size[0] // 1000)
                kset = set(map(tuple, kept))
                for r in crops:
                    ok = tuple(r) in kset
                    dr.rectangle([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy],
                                 outline=(0, 90, 255) if ok else (150, 150, 150), width=lw * (2 if ok else 1))
                for b in gts[(name, cls)]:
                    dr.rectangle([b[0] / kw / 1000 * W * sx, b[1] / 1000 * H * sy,
                                  b[2] / kw / 1000 * W * sx, b[3] / 1000 * H * sy], outline=(0, 170, 0), width=lw)
                dr.rectangle([0, 0, 900, 34], fill=(255, 255, 255))
                dr.text((8, 10), f"{cls}: {len(crops)} crops, {len(kept)} aceitos (azul), recusados (cinza), "
                                 f"marcados (amarelo), GT (verde)", fill=(0, 0, 0))
                (out / "vis_bg").mkdir(exist_ok=True)
                base.save(out / "vis_bg" / f"{E.slug(cls)}_{stem}.png")
            gate_cov = (len(kept), sum(any(in_(r, cx, cy) for cx, cy in centres) for r in kept),
                        sum(any(in_(r, cx, cy) for r in kept) for cx, cy in centres), len(centres))
        else:
            if a.prior_ratio > 0:
                count_call("attn_map_tad" if a.bg_map == "tad" else "attn_map")
                prior["g"] = np.array(cached(out, mkey, map_compute), dtype=np.float32)
            visit((0, 0, W, H), 0)
            if a.prior_ratio > 0:
                print(f"[{cls}] {name}: poda pela atenção ({a.prior_stat} < {a.prior_ratio}): "
                      f"{prior['n']} célula(s) sem pergunta", flush=True)
            verify_boxes()
            regs_ = [r for r, _ in detected]
            in_ = lambda r, cx, cy: r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
            gate_cov = (len(regs_), sum(any(in_(r, cx, cy) for cx, cy in centres) for r in regs_),
                        sum(any(in_(r, cx, cy) for r in regs_) for cx, cy in centres), len(centres))
        if os.environ.get("MASKED_YN") and os.environ.get("DETS_DUMP"):
            # análise: Sim/Não de cada janela da 1ª olhada com as caixas já achadas (de qualquer janela) cobertas pela
            # cor mediana da janela (caixa +10% de cada lado); mesma pergunta e mesmo tamanho (--score-side) do Yes/No
            wins_ = [(tuple(d["region"]), d["depth"]) for d in dlog["det"] if d["second"] and not d["flip"]]
            wset_ = set(wins_)
            first_ = [d for d in dets if d.get("src") is not None and (tuple(d["src"]), d["depth"]) in wset_]
            dlog["masked"] = []
            for reg_, dep_ in wins_:
                crop_ = plan.crop(reg_)
                fill_ = tuple(int(v) for v in np.median(np.asarray(crop_).reshape(-1, 3), axis=0))
                drw_ = ImageDraw.Draw(crop_)
                mk_ = []
                for d in first_:
                    x1, y1 = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                    x2, y2 = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                    if x2 <= reg_[0] or x1 >= reg_[2] or y2 <= reg_[1] or y1 >= reg_[3]:
                        continue
                    pw_, ph_ = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
                    r_ = [int(max(reg_[0], x1 - pw_) - reg_[0]), int(max(reg_[1], y1 - ph_) - reg_[1]),
                          int(min(reg_[2], x2 + pw_) - reg_[0]), int(min(reg_[3], y2 + ph_) - reg_[1])]
                    drw_.rectangle(r_, fill=fill_)
                    mk_.append(r_)
                crop_.thumbnail((min(a.score_side, a.view_side),) * 2, Image.LANCZOS)
                prompt_ = K["head"] + SCORE.format(where=where(dep_), cls=cls, match=K["match"])
                count_call("masked_yn", crop_.size)
                key_ = ["masked_yn", prompt_, K["refs"], stem, kw, list(reg_), crop_.size, mk_, "median", 0.1]
                p_ = cached(out, key_, lambda: yes_prob(chat(a, K["refs"] + [crop_], prompt_, 1, logprobs=True) or {}))
                dlog["masked"].append({"region": list(reg_), "depth": dep_, "p": p_, "n_masked": len(mk_),
                                       "tok": math.ceil(crop_.size[0] / 32) * math.ceil(crop_.size[1] / 32)})
                if len(dlog["masked"]) == 1:   # um exemplo por unidade, para conferir a máscara
                    vd_ = Path(os.environ["DETS_DUMP"]) / "masked_examples"; vd_.mkdir(parents=True, exist_ok=True)
                    crop_.save(vd_ / f"{E.slug(cls)}__{stem}.jpg", quality=90)
        if os.environ.get("MASKED_DET") and os.environ.get("DETS_DUMP"):
            # análise: DETECÇÃO de novo em cada janela da 1ª olhada, com as caixas já achadas na 1ª olhada (de qualquer
            # janela) cobertas pela cor mediana da janela (caixa +10% de cada lado, como MASKED_YN); conversa nova, mesmo
            # prompt e mesma resolução (--view-side) da detecção. Caixas devolvidas em coordenadas da planta (0..1000).
            assert a.prune_image == "none", "MASKED_DET: só sem --prune-image"
            wins_ = [(tuple(d["region"]), d["depth"], d.get("leaf", True)) for d in dlog["det"]
                     if d["second"] and not d["flip"]]
            wset_ = set((r_, d_) for r_, d_, _ in wins_)
            first_ = [d for d in dets if d.get("src") is not None and (tuple(d["src"]), d["depth"]) in wset_]
            dlog["masked_det"] = []
            for reg_, dep_, leaf_ in wins_:
                crop_ = plan.crop(reg_)
                fill_ = tuple(int(v) for v in np.median(np.asarray(crop_).reshape(-1, 3), axis=0))
                drw_ = ImageDraw.Draw(crop_)
                mk_ = []
                for d in first_:
                    x1, y1 = d["bbox"][0] / 1000 * W, d["bbox"][1] / 1000 * H
                    x2, y2 = d["bbox"][2] / 1000 * W, d["bbox"][3] / 1000 * H
                    if x2 <= reg_[0] or x1 >= reg_[2] or y2 <= reg_[1] or y1 >= reg_[3]:
                        continue
                    pw_, ph_ = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
                    r_ = [int(max(reg_[0], x1 - pw_) - reg_[0]), int(max(reg_[1], y1 - ph_) - reg_[1]),
                          int(min(reg_[2], x2 + pw_) - reg_[0]), int(min(reg_[3], y2 + ph_) - reg_[1])]
                    drw_.rectangle(r_, fill=fill_)
                    mk_.append(r_)
                crop_.thumbnail((a.view_side, a.view_side), Image.LANCZOS)
                prompt_ = K["head"] + DETECT.format(where=where(dep_), cls=cls, match=K["match"], what=K["what"],
                                                    no_refs=K["no_refs"]) + (LEAF_NOTE if leaf_ else "")
                count_call("masked_det", crop_.size)
                key_ = ["masked_det", prompt_, K["refs"], stem, kw, list(reg_), crop_.size, mk_, "median", 0.1,
                        a.grammar]

                def run_mdet(crop_=crop_, prompt_=prompt_):
                    ch_ = chat(a, K["refs"] + [crop_], prompt_, a.max_tokens,
                               grammar=GRAMMAR_BOXES if a.grammar else None)
                    try:
                        return parse_boxes((ch_ or {})["message"]["content"] or "")
                    except (KeyError, TypeError):
                        return None
                bx_ = cached(out, key_, run_mdet) or []
                rw_, rh_ = reg_[2] - reg_[0], reg_[3] - reg_[1]
                glob_ = [[(reg_[0] + b[0] / 1000 * rw_) / W * 1000, (reg_[1] + b[1] / 1000 * rh_) / H * 1000,
                          (reg_[0] + b[2] / 1000 * rw_) / W * 1000, (reg_[1] + b[3] / 1000 * rh_) / H * 1000]
                         for b in bx_ if isinstance(b, list) and len(b) == 4 and
                         all(isinstance(v, (int, float)) for v in b) and b[2] > b[0] and b[3] > b[1]]
                dlog["masked_det"].append({"region": list(reg_), "depth": dep_, "n_masked": len(mk_), "masks": mk_,
                                           "tok": math.ceil(crop_.size[0] / 32) * math.ceil(crop_.size[1] / 32),
                                           "n": len(bx_), "boxes": glob_})
                if len(dlog["masked_det"]) == 1:   # um exemplo por unidade, para conferir a máscara
                    vd_ = Path(os.environ["DETS_DUMP"]) / "masked_det_examples"; vd_.mkdir(parents=True, exist_ok=True)
                    crop_.save(vd_ / f"{E.slug(cls)}__{stem}.jpg", quality=90)
        if os.environ.get("ZOOM_DET") and os.environ.get("DETS_DUMP"):
            # análise: cada quadrante já detectado na 2ª olhada, detectado de novo AMPLIADO até --view-side (zoom de
            # verdade: o objeto ganha pixels); mesmo prompt da detecção do quadrante. Caixas em coordenadas da planta.
            assert a.prune_image == "none", "ZOOM_DET: só sem --prune-image"
            qset_ = set(tuple(q["q"]) for q in dlog["quad"])
            dlog["zoom_det"] = []
            for d in [d for d in dlog["det"] if not d["second"] and not d["flip"] and tuple(d["region"]) in qset_]:
                reg_, dep_, leaf_ = tuple(d["region"]), d["depth"], d.get("leaf", True)
                crop_ = plan.crop(reg_)
                s_ = a.view_side / max(crop_.size)
                if s_ <= 1.0:
                    continue   # já grande: não há o que ampliar
                crop_ = crop_.resize((round(crop_.size[0] * s_), round(crop_.size[1] * s_)), Image.LANCZOS)
                prompt_ = K["head"] + DETECT.format(where=where(dep_), cls=cls, match=K["match"], what=K["what"],
                                                    no_refs=K["no_refs"]) + (LEAF_NOTE if leaf_ else "")
                count_call("zoom_det", crop_.size)
                key_ = ["zoom_det", prompt_, K["refs"], stem, kw, list(reg_), crop_.size, "lanczos", a.grammar]

                def run_zdet(crop_=crop_, prompt_=prompt_):
                    ch_ = chat(a, K["refs"] + [crop_], prompt_, a.max_tokens,
                               grammar=GRAMMAR_BOXES if a.grammar else None)
                    try:
                        return parse_boxes((ch_ or {})["message"]["content"] or "")
                    except (KeyError, TypeError):
                        return None
                bx_ = cached(out, key_, run_zdet) or []
                rw_, rh_ = reg_[2] - reg_[0], reg_[3] - reg_[1]
                glob_ = [[(reg_[0] + b[0] / 1000 * rw_) / W * 1000, (reg_[1] + b[1] / 1000 * rh_) / H * 1000,
                          (reg_[0] + b[2] / 1000 * rw_) / W * 1000, (reg_[1] + b[3] / 1000 * rh_) / H * 1000]
                         for b in bx_ if isinstance(b, list) and len(b) == 4 and
                         all(isinstance(v, (int, float)) for v in b) and b[2] > b[0] and b[3] > b[1]]
                dlog["zoom_det"].append({"region": list(reg_), "depth": dep_, "scale": s_, "n": len(bx_),
                                         "tok": math.ceil(crop_.size[0] / 32) * math.ceil(crop_.size[1] / 32),
                                         "tok_same": d["tok"], "boxes": glob_})
        if os.environ.get("COUNT_DET") and os.environ.get("DETS_DUMP"):
            # análise: numa MESMA conversa, por janela da 1ª olhada: (1) contar (= a pergunta de COUNT_Q, mesma imagem),
            # (2) detectar (o texto de DETECT, sem a imagem de novo), (3) se a lista tem menos caixas que a contagem,
            # pedir só as que faltam (uma rodada). Caixas em coordenadas da planta.
            assert a.prune_image == "none", "COUNT_DET: só sem --prune-image"
            ok_ = lambda b: isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) \
                and b[2] > b[0] and b[3] > b[1]
            dlog["count_det"] = []
            for d in [d for d in dlog["det"] if d["second"] and not d["flip"]]:
                reg_, dep_, leaf_ = tuple(d["region"]), d["depth"], d.get("leaf", True)
                img_ = view(reg_, a.view_side, False)
                p1_ = K["head"] + COUNT.format(where=where(dep_), cls=cls, match=K["match"])
                c_ = cached(out, ["count_q", p1_, K["refs"], stem, kw, list(reg_), img_.size], lambda: None) or {}
                if c_.get("n") is None:
                    continue   # sem a contagem da 4.19 no cache
                t1_ = (c_.get("raw") or "").strip()
                p2_ = "Now find these objects in the same image.\n" + DETECT.split("\n", 1)[1].format(
                    cls=cls, match=K["match"], what=K["what"], no_refs=K["no_refs"]) + (LEAF_NOTE if leaf_ else "")
                base_ = ["count_det", p1_, K["refs"], stem, kw, list(reg_), img_.size, a.grammar]

                def run_t(turns_):
                    ch_ = chat(a, K["refs"] + [img_], p1_, a.max_tokens,
                               grammar=GRAMMAR_BOXES if a.grammar else None, turns=turns_)
                    try:
                        return parse_boxes((ch_ or {})["message"]["content"] or "")
                    except (KeyError, TypeError):
                        return None
                count_call("count_det", img_.size)
                b2_ = cached(out, base_ + [t1_, p2_], lambda: run_t([(t1_, p2_)])) or []
                b2_ = [b for b in b2_ if ok_(b)]
                b3_ = []
                if len(b2_) < c_["n"]:
                    p3_ = MISSING.format(n=c_["n"], cls=cls, match=K["match"], m=len(b2_))
                    a2_ = json.dumps(b2_, separators=(",", ":"))
                    count_call("count_det_missing")
                    b3_ = cached(out, base_ + [t1_, p2_, a2_, p3_], lambda: run_t([(t1_, p2_), (a2_, p3_)])) or []
                    b3_ = [b for b in b3_ if ok_(b)]
                rw_, rh_ = reg_[2] - reg_[0], reg_[3] - reg_[1]
                g_ = lambda bs: [[(reg_[0] + b[0] / 1000 * rw_) / W * 1000, (reg_[1] + b[1] / 1000 * rh_) / H * 1000,
                                  (reg_[0] + b[2] / 1000 * rw_) / W * 1000, (reg_[1] + b[3] / 1000 * rh_) / H * 1000]
                                 for b in bs]
                dlog["count_det"].append({"region": list(reg_), "depth": dep_, "count": c_["n"], "n2": len(b2_),
                                          "n3": len(b3_), "boxes2": g_(b2_), "boxes3": g_(b3_)})
        if os.environ.get("COUNT_Q") and os.environ.get("DETS_DUMP"):
            # análise: contagem em cada janela da 1ª olhada, pergunta separada, na MESMA imagem da detecção (view)
            dlog["count"] = []
            for reg_, dep_ in [(tuple(d["region"]), d["depth"]) for d in dlog["det"] if d["second"] and not d["flip"]]:
                img_ = view(reg_, a.view_side, a.prune_image != "none")
                if img_ is None:
                    continue
                prompt_ = K["head"] + COUNT.format(where=where(dep_), cls=cls, match=K["match"])
                count_call("count_q", img_.size)
                key_ = ["count_q", prompt_, K["refs"], stem, kw, list(reg_), img_.size]

                def run_count(img_=img_, prompt_=prompt_):
                    ch_ = chat(a, K["refs"] + [img_], prompt_, 8)
                    try:
                        t_ = (ch_ or {})["message"]["content"] or ""
                    except (KeyError, TypeError):
                        return None
                    m_ = re.search(r"\d+", t_)
                    return {"n": int(m_.group(0)) if m_ else None, "raw": t_}
                v_ = cached(out, key_, run_count) or {}
                dlog["count"].append({"region": list(reg_), "depth": dep_, "n": v_.get("n"), "raw": v_.get("raw"),
                                      "tok": math.ceil(img_.size[0] / 32) * math.ceil(img_.size[1] / 32)})
        if os.environ.get("DETS_DUMP"):   # análise offline: todas as caixas (antes do NMS) com a origem e a confiança
            dd_ = Path(os.environ["DETS_DUMP"]); dd_.mkdir(parents=True, exist_ok=True)
            Sz_, gz_ = zoom_mask.get("S"), zoom_mask.get("g")
            np.savez_compressed(
                dd_ / f"{E.slug(cls)}__{stem}.npz",
                meta=json.dumps({"cls": cls, "name": name, "stem": stem, "W": W, "H": H, "kw": kw,
                                 "gt": gts[(name, cls)], "det": dlog["det"], "quad": dlog["quad"],
                                 "resid": dlog.get("resid", []),
                                 "masked": dlog.get("masked", []),
                                 "count": dlog.get("count", []),
                                 "masked_det": dlog.get("masked_det", []),
                                 "zoom_det": dlog.get("zoom_det", []),
                                 "count_det": dlog.get("count_det", []),
                                 "dets": [{"bbox": d["bbox"], "depth": d["depth"], "src": d.get("src"),
                                           "p0": d.get("p0"), "conf": d.get("confidence"),
                                           "refine": d.get("refine"), "bbox0": d.get("bbox0")} for d in dets]},
                                default=float),
                S=Sz_ if Sz_ is not None else np.zeros((0, 0), bool),
                g=np.asarray(gz_, np.float32) if gz_ is not None else np.zeros((0, 0), np.float32))
        if a.score_attn:   # nota = P(Yes) da verificação x parte da atenção da classe dentro da caixa (FINDINGS 4.36)
            ga_ = zoom_mask.get("g")
            if ga_ is None or np.asarray(ga_).size == 0:
                raise SystemExit("--score-attn needs the class attention map (--gate bg with --bg-score attn)")
            ga_ = np.clip(np.asarray(ga_, float), 0, None); gh_, gw_ = ga_.shape; gs_ = ga_.sum() or 1e-12
            for d in dets:
                b_ = d["bbox"]
                r0_ = int(b_[1] / 1000 * gh_); r1_ = min(gh_, max(int(math.ceil(b_[3] / 1000 * gh_)), r0_ + 1))
                c0_ = int(b_[0] / 1000 * gw_); c1_ = min(gw_, max(int(math.ceil(b_[2] / 1000 * gw_)), c0_ + 1))
                d["verify"] = d.get("confidence") or 0.0
                d["attn_share"] = float(ga_[r0_:r1_, c0_:c1_].sum() / gs_)
                d["confidence"] = d["verify"] * d["attn_share"]
        if a.keep_from == "deepest":
            def seen_deeper(d):
                cx = (d["bbox"][0] + d["bbox"][2]) / 2 / 1000 * W
                cy = (d["bbox"][1] + d["bbox"][3]) / 2 / 1000 * H
                return any(dep > d["depth"] and r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r, dep in detected)
            dets[:] = [d for d in dets if not seen_deeper(d)]
        final = E.nms(dets, a.nms, cross_class=False) if a.nms > 0 else dets
        if kw < 1.0:   # volta para as coordenadas da planta inteira
            final = [{**d, "bbox": [d["bbox"][0] * kw, d["bbox"][1], d["bbox"][2] * kw, d["bbox"][3]]} for d in final]
        depths = defaultdict(int)
        for _, dep in detected:
            depths[dep] += 1
        print(f"[{cls}] {name}: detectado em {len(detected)} região(ões) {dict(sorted(depths.items()))}, "
              + (f"{len(scored)} perguntas, {len(pruned)} descartadas, " if a.gate == "prob" or a.bg_yesno else "")
              + f"pred={len(final)}", flush=True)

        with map_lock:   # predições finais desta (planta, classe), para visualizar depois
            with open(out / "preds.jsonl", "a") as fh:
                fh.write(json.dumps({"cls": cls, "stem": stem, "W": W, "H": H,
                                     "regions": [[list(map(int, r)), dpt] for r, dpt in detected],
                                     "preds": [{"bbox": d["bbox"], "score": d.get("score"), "confidence": d.get("confidence"), **({"verify": d["verify"], "attn_share": d["attn_share"]} if "verify" in d else {})} for d in final]},
                                    default=float) + "\n")
        if a.vis:   # GT em verde, predições em vermelho
            img = plan.copy()
            img.thumbnail((3000, 3000))
            dr = ImageDraw.Draw(img)
            lw = max(3, img.size[0] // 600)
            nb = lambda b: [b[0] / kw / 1000 * img.size[0], b[1] / 1000 * img.size[1],
                            b[2] / kw / 1000 * img.size[0], b[3] / 1000 * img.size[1]]
            for b in gts[(name, cls)]:
                dr.rectangle(nb(b), outline=(0, 170, 0), width=lw)
            for d in final:
                dr.rectangle(nb(d["bbox"]), outline=(220, 0, 0), width=lw)
            (out / "vis").mkdir(exist_ok=True)
            img.save(out / "vis" / f"{E.slug(cls)}_{stem}.png")
        return unit, final, len(detected), scored, finals_k, map_stats, finals_t, stats_t, finals_c, stats_c, \
            finals_w, stats_w, gate_cov

    if a.unit_order == "image":   # --unit-order image: every class of one image in a row (same unit set, other order),
        first_ = {}                 # so the server's prefix cache can reuse the image part across the image's classes
        for i_, (im_, _) in enumerate(units):
            first_.setdefault(im_["file_name"], i_)
        units = sorted(units, key=lambda u_: first_[u_[0]["file_name"]])   # stable: classes keep their order
    with ThreadPoolExecutor(max_workers=a.workers, initializer=init_slot) as ex:
        results = list(ex.map(explore, units))

    # ---------- métricas ----------
    if a.no_detect:
        print("\n(--no-detect: não houve detecção, então os AP abaixo são 0 por construção; olhe as tabelas de COBERTURA)")
    print(f"\n{'classe':<16}{'GT':>6}{'pred':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>6}{'R':>6}{'AP50':>7}{'AP75':>7}{'regiões':>9}")
    report, aps = {}, []
    for cls in classes:
        rs = [r for r in results if r[0][1] == cls]
        preds = {r[0][0]["file_name"]: r[1] for r in rs}
        g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]] for r in rs}
        n_gt = sum(len(v) for v in g.values())
        if not n_gt:
            continue
        tp, fp, fn, p, rc, _ = E.class_counts(preds, g, cls, 0.5)
        ap50, ap75 = E.average_precision(preds, g, cls, 0.5), E.average_precision(preds, g, cls, 0.75)
        nodes = sum(r[2] for r in rs) / len(rs)
        aps.append(ap50)
        report[cls] = {"gt": n_gt, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc,
                       "AP50": ap50, "AP75": ap75, "regions_per_plan": nodes}
        print(f"{cls:<16}{n_gt:>6}{tp + fp:>6}{tp:>6}{fp:>6}{fn:>6}{p:>6.2f}{rc:>6.2f}{ap50:>7.3f}{ap75:>7.3f}{nodes:>9.1f}")
    if aps:
        report["mAP50"] = sum(aps) / len(aps)
        print(f"{'mAP50':<16}{report['mAP50']:>68.3f}")

    gcs = {cls: [r[12] for r in results if r[0][1] == cls and r[12]] for cls in classes}
    if any(gcs.values()):
        print("\nCOBERTURA DO GATE (não depende do detector): regiões onde ele detecta, por planta; % delas com objeto; "
              "% dos objetos que caem nelas")
        print(f"{'classe':<16}{'regiões':>9}{'têm objeto':>12}{'cobre objetos':>15}")
        report["gate_coverage"] = {}
        for cls in classes:
            st = gcs[cls]
            if not st:
                continue
            reg = sum(x[0] for x in st) / len(st)
            com = 100 * sum(x[1] for x in st) / max(1, sum(x[0] for x in st))
            cob = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
            print(f"{cls:<16}{reg:>9.1f}{com:>11.0f}%{cob:>14.0f}%")
            report["gate_coverage"][cls] = {"regions": reg, "with_object_pct": com, "covered_pct": cob}

    # o gate separa regiões com objeto das vazias? (ajuda a escolher --tau)
    print(f"\nP(Yes): % de regiões COM objeto mantidas / % SEM objeto descartadas, por limiar")
    taus = [0.1, 0.3, 0.5, 0.7]
    print(f"{'classe':<16}{'n com':>6}{'n sem':>6}" + "".join(f"{'t=' + str(t):>12}" for t in taus))
    for cls in classes:
        sc = [s for r in results if r[0][1] == cls for s in r[3]]
        obj, emp = [p for p, h in sc if h], [p for p, h in sc if not h]
        if not sc:
            continue
        cell = lambda t: (f"{100 * sum(p >= t for p in obj) / len(obj):.0f}" if obj else "-") + "/" + \
                         (f"{100 * sum(p < t for p in emp) / len(emp):.0f}" if emp else "-")
        print(f"{cls:<16}{len(obj):>6}{len(emp):>6}" + "".join(f"{cell(t):>12}" for t in taus))
    if map_ks:
        report["map_gate"] = {}
        for v in variants:
            print(f"\n--gate map, mapa '{v}': mAP50 por número de regiões detectadas (K) por planta e classe")
            print(f"{'K':>4}" + "".join(f"{c[:14]:>16}" for c in classes) + f"{'mAP50':>8}")
            for k in map_ks:
                row, aps_k = {}, []
                for cls in classes:
                    rs = [r for r in results if r[0][1] == cls]
                    preds = {r[0][0]["file_name"]: r[4][(v, k)] for r in rs}
                    g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]]
                         for r in rs}
                    if sum(len(x) for x in g.values()):
                        row[cls] = E.average_precision(preds, g, cls, 0.5)
                        aps_k.append(row[cls])
                report["map_gate"].setdefault(v, {})[k] = {**row, "mAP50": sum(aps_k) / len(aps_k) if aps_k else float("nan")}
                print(f"{k:>4}" + "".join(f"{row.get(c, float('nan')):>16.3f}" for c in classes)
                      + f"{report['map_gate'][v][k]['mAP50']:>8.3f}")
            print(f"  regiões escolhidas SEM objeto (% das escolhidas) / objetos cobertos (%)")
            for k in map_ks:
                cells = []
                for cls in classes:
                    st = [r[5][(v, k)] for r in results if r[0][1] == cls and (v, k) in r[5]]
                    if not st:
                        cells.append(f"{'-':>16}")
                        continue
                    emp = 100 * sum(x[0] for x in st) / max(1, sum(x[1] for x in st))
                    cov = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
                    cells.append(f"{emp:>7.0f}% / {cov:>3.0f}%")
                print(f"{k:>4}" + "".join(cells))
        print(f"\nRESUMO: mAP50 de cada mapa por K (as detecções são as mesmas; muda só quais regiões cada mapa escolhe)")
        print(f"{'mapa':<20}" + "".join(f"{'K=' + str(k):>9}" for k in map_ks))
        for v in variants:
            print(f"{v:<20}" + "".join(f"{report['map_gate'][v][k]['mAP50']:>9.3f}" for k in map_ks))
        print("K = chamadas de detecção por planta e classe. Compare com o --gate prob nas mesmas plantas.")
        if gate_k:
            print(f"\nCOMPARAÇÃO COM O GATE Yes/No: AP50 por classe; o mapa detecta o mesmo número médio de regiões que o gate usou")
            print(f"{'classe':<16}{'regiões':>8}{'gate':>8}" + "".join(f"{v[:16]:>18}" for v in variants))
            col, g_aps = {v: [] for v in variants}, []
            report["gate_comparison"] = {}
            for cls in classes:
                rs = [r for r in results if r[0][1] == cls]
                g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]] for r in rs}
                if cls not in gate_k or not sum(len(x) for x in g.values()):
                    continue
                cells = []
                for v in variants:
                    preds = {r[0][0]["file_name"]: r[4][(v, gate_k[cls])] for r in rs}
                    ap_c = E.average_precision(preds, g, cls, 0.5)
                    col[v].append(ap_c)
                    cells.append(f"{ap_c:>18.3f}")
                    report["gate_comparison"].setdefault(cls, {})[v] = ap_c
                g_aps.append(gate_ap[cls])
                report["gate_comparison"][cls]["gate"] = gate_ap[cls]
                report["gate_comparison"][cls]["regions"] = gate_k[cls]
                print(f"{cls:<16}{gate_k[cls]:>8}{gate_ap[cls]:>8.3f}" + "".join(cells))
            if g_aps:
                print(f"{'mAP50':<16}{'':>8}{sum(g_aps) / len(g_aps):>8.3f}"
                      + "".join(f"{sum(col[v]) / len(col[v]):>18.3f}" for v in variants))
            if gate_cov_ref:
                print("\nCOBERTURA COM O MESMO Nº DE REGIÕES (não depende do detector): "
                      "% dos objetos que caem nas regiões / % das regiões com objeto")
                print(f"{'classe':<16}{'regiões':>8}{'gate':>16}" + "".join(f"{v[:16]:>18}" for v in variants))
                report["coverage_vs_gate"] = {}
                for cls in classes:
                    if cls not in gate_k or cls not in gate_cov_ref:
                        continue
                    gc, cells = gate_cov_ref[cls], []
                    report["coverage_vs_gate"][cls] = {"regions": gate_k[cls], "gate": gc}
                    for v in variants:
                        st = [r[5][(v, gate_k[cls])] for r in results if r[0][1] == cls and (v, gate_k[cls]) in r[5]]
                        if not st:
                            cells.append(f"{'-':>18}")
                            continue
                        cob = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
                        com = 100 - 100 * sum(x[0] for x in st) / max(1, sum(x[1] for x in st))
                        cells.append(f"{f'{cob:.0f}% / {com:.0f}%':>18}")
                        report["coverage_vs_gate"][cls][v] = {"covered_pct": cob, "with_object_pct": com}
                    gcell = f"{gc['covered_pct']:.0f}% / {gc['with_object_pct']:.0f}%"
                    print(f"{cls:<16}{gate_k[cls]:>8}{gcell:>16}" + "".join(cells))
    if map_taus:
        print(f"\n--gate map, limiar adaptativo: detecta as regiões com nota >= tau x média da planta")
        print("por classe: mAP50 / regiões detectadas por planta (de 64) / % regiões escolhidas sem objeto / % objetos cobertos")
        print(f"{'tau':>6}" + "".join(f"{c[:22]:>26}" for c in classes) + f"{'mAP50':>8}{'regiões':>9}")
        report["map_tau"] = {}
        for t in map_taus:
            cells, aps_t, n_reg = [], [], []
            for cls in classes:
                rs = [r for r in results if r[0][1] == cls]
                preds = {r[0][0]["file_name"]: r[6][t] for r in rs}
                g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]]
                     for r in rs}
                st = [r[7][t] for r in rs]
                if not sum(len(v) for v in g.values()) or not st:
                    cells.append(f"{'-':>26}")
                    continue
                ap_c = E.average_precision(preds, g, cls, 0.5)
                aps_t.append(ap_c)
                reg = sum(x[1] for x in st) / len(st)
                n_reg += [x[1] for x in st]
                emp = 100 * sum(x[0] for x in st) / max(1, sum(x[1] for x in st))
                cov = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
                cells.append(f"{ap_c:>7.3f} /{reg:>5.1f} /{emp:>4.0f}% /{cov:>4.0f}%")
                report["map_tau"].setdefault(str(t), {})[cls] = {"AP50": ap_c, "regions": reg, "empty_pct": emp,
                                                                "covered_pct": cov}
            m = sum(aps_t) / len(aps_t) if aps_t else float("nan")
            report["map_tau"].setdefault(str(t), {})["mAP50"] = m
            print(f"{t:>6}" + "".join(cells) + f"{m:>8.3f}{(sum(n_reg) / max(1, len(n_reg))):>9.1f}")
    if map_zs:
        print(f"\n--gate map, clusters de atenção: detecta só as regiões que contêm algum cluster")
        print("por classe: mAP50 / regiões por planta (de 64) / clusters por planta (objetos GT por planta) / "
              "% regiões escolhidas sem objeto / % objetos cobertos")
        print(f"{'z':>5}" + "".join(f"{c[:30]:>36}" for c in classes) + f"{'mAP50':>8}{'regiões':>9}")
        report["map_clusters"] = {}
        for z in map_zs:
            cells, aps_z, n_reg = [], [], []
            for cls in classes:
                rs = [r for r in results if r[0][1] == cls]
                preds = {r[0][0]["file_name"]: r[8][z] for r in rs}
                g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]]
                     for r in rs}
                st = [r[9][z] for r in rs]
                if not sum(len(v) for v in g.values()) or not st:
                    cells.append(f"{'-':>36}")
                    continue
                ap_c = E.average_precision(preds, g, cls, 0.5)
                aps_z.append(ap_c)
                reg = sum(x[1] for x in st) / len(st)
                n_reg += [x[1] for x in st]
                ncl = sum(x[4] for x in st) / len(st)
                ngt = sum(x[3] for x in st) / len(st)
                emp = 100 * sum(x[0] for x in st) / max(1, sum(x[1] for x in st))
                cov = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
                cells.append(f"{ap_c:>6.3f} /{reg:>5.1f} /{ncl:>5.1f} ({ngt:>4.1f}) /{emp:>4.0f}% /{cov:>4.0f}%")
                report["map_clusters"].setdefault(str(z), {})[cls] = {
                    "AP50": ap_c, "regions": reg, "clusters": ncl, "gt_objects": ngt, "empty_pct": emp, "covered_pct": cov}
            mz = sum(aps_z) / len(aps_z) if aps_z else float("nan")
            report["map_clusters"].setdefault(str(z), {})["mAP50"] = mz
            print(f"{z:>5}" + "".join(cells) + f"{mz:>8.3f}{(sum(n_reg) / max(1, len(n_reg))):>9.1f}")
    if map_wins:
        print(f"\n--gate map, " + (f"patches adaptativos (limiar {a.adapt_th}, margem {a.adapt_pad}, mín {a.adapt_min} px)"
              if a.map_win_mode == "adaptive" else f"janelas de {a.map_win_size} px centradas nos clusters de atenção (z={a.map_win_z})"))
        print("por classe: mAP50 / janelas por planta / % janelas sem objeto / % objetos cobertos")
        print(f"{'orçam.':>7}" + "".join(f"{c[:24]:>28}" for c in classes) + f"{'mAP50':>8}{'janelas':>9}")
        report["map_windows"] = {}
        for nb in map_wins:
            cells, aps_w, n_w = [], [], []
            for cls in classes:
                rs = [r for r in results if r[0][1] == cls]
                preds = {r[0][0]["file_name"]: r[10][nb] for r in rs}
                g = {r[0][0]["file_name"]: [{"label": cls, "bbox": b} for b in gts[(r[0][0]["file_name"], cls)]]
                     for r in rs}
                st = [r[11][nb] for r in rs]
                if not sum(len(v) for v in g.values()) or not st:
                    cells.append(f"{'-':>28}")
                    continue
                ap_c = E.average_precision(preds, g, cls, 0.5)
                aps_w.append(ap_c)
                nw = sum(x[1] for x in st) / len(st)
                n_w += [x[1] for x in st]
                emp = 100 * sum(x[0] for x in st) / max(1, sum(x[1] for x in st))
                cov = 100 * sum(x[2] for x in st) / max(1, sum(x[3] for x in st))
                cells.append(f"{ap_c:>7.3f} /{nw:>5.1f} /{emp:>4.0f}% /{cov:>4.0f}%")
                report["map_windows"].setdefault(str(nb), {})[cls] = {"AP50": ap_c, "windows": nw, "empty_pct": emp,
                                                                      "covered_pct": cov}
            mw = sum(aps_w) / len(aps_w) if aps_w else float("nan")
            report["map_windows"].setdefault(str(nb), {})["mAP50"] = mw
            print(f"{nb:>7}" + "".join(cells) + f"{mw:>8.3f}{(sum(n_w) / max(1, len(n_w))):>9.1f}")
        print("Compare com as 64 regiões fixas (0.771) e com a tabela de K: o número de janelas é o número de detecções.")
    json.dump(report, open(out / "metrics.json", "w"), indent=2)
    json.dump(CALLS, open(out / "calls.json", "w"), indent=2)
    print("chamadas:", json.dumps(CALLS), flush=True)


if __name__ == "__main__":
    main()