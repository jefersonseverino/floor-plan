"""Aprende a descrição de cada classe para RECONHECER e ENCONTRAR, com um modelo só (Hugging Face).

Para cada classe, em rodadas:
  1. ESCREVER: rodada 0 = a descrição de --init (ex.: learned_prompts/descriptions.json) ou, sem --init, uma
     descrição escrita a partir de uma folha de exemplos do treino.
  2. RECONHECER: crops separados (metade da classe, metade de outras classes), "segundo a descrição, isto é um
     <classe>?" -> acurácia balanceada (como no learn_class_prompts.py).
  3. PALAVRAS: quanto a atenção de CADA palavra da descrição (cabeças do head_analysis.py) cai nos símbolos da
     classe (attention ratio, 1 = acaso). Com --word-source plants (padrão), medido nas --loc-plants, a planta
     inteira. Com --word-source crops, em MOSAICOS de crops do treino (metade de crops da classe e metade de outras
     classes, em posições sorteadas, sem números): mais símbolos por medida, mas os símbolos ficam grandes e isolados.
  4. REESCREVER (--mode rewrite, padrão): o modelo vê a descrição atual e uma folha de exemplos NOVOS a cada
     rodada e a reescreve com o prompt de --rewrite-prompt (rewrite_prompt.txt, editável). Não há lista de palavras
     proibidas nem remoção por código. A medida da atenção por palavra aparece no log só para você ler; o que ela
     decide é a ESCOLHA FINAL da rodada. (Modos antigos: --mode avoid = lista de palavras proibidas; --mode edit =
     remoção por regex e conserto pelo modelo.)
  5. ESCOLHA FINAL: entre as rodadas com reconhecimento até --tol abaixo do melhor, a de melhor localização em
     plantas de VALIDAÇÃO (--val-plants, ou sorteadas fora das --loc-plants). As plantas usadas aqui ficam em
     <out>/plants_used.json: passe-o no --exclude da avaliação final, para não medir nas mesmas plantas.
Os pedaços de token de uma palavra ("vari" + "ants") são juntados na palavra inteira ("variants"), inclusive os
pedaços curtos.

    python learn_grounded_prompts.py --example-ann PID2Graph/Complete/pid_train_coco.json \
        --loc-ann PID2Graph/Complete/pid_train_coco.json --loc-plants results/heads_sel/plants.json \
        --heads results/heads_sel/top_heads.json --init learned_prompts/descriptions.json --rounds 3
"""
import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import dilution_test as BD
import eval_fewshot_pid as E
import head_analysis as HA
from learn_class_prompts import CHECK, CHECK_NAME, FIRST, crop, resolve, sheet, slug

try:
    from eval_iou import load_coco
except ImportError:
    load_coco = E.load_coco

Image.MAX_IMAGE_PIXELS = None
MEDIA = "<__media__>"
QUESTION = 'Is there at least one "{cls}" symbol in this image? Answer Yes or No.'

FIX = """This is a description of the symbol class "{cls}" in P&ID drawings. Some words were just removed from it by an automatic process, because they do not help a model to find the symbols:
\"\"\"{desc}\"\"\"
Here are {n} examples of "{cls}": <__media__>
Fix only what the removals broke (dangling articles or prepositions, broken sentences, empty parentheses, stray punctuation). If a sentence lost its meaning, you may fill the gap with a concrete visual word (a shape, a line, a fill, a proportion) that you can see in the examples. Never use any of the removed words: {bad}. Do not change, add or remove anything else: keep every other word, every variant, the numbering and the meaning. Ignore text labels.
Plain text, the corrected description only."""

AVOID = '''This is the current description of the symbol class "{cls}" in P&ID drawings:
\"\"\"{desc}\"\"\"
Here are {n} examples of "{cls}": <__media__>
When a model reads this description while looking at real P&ID drawings, the words listed below do NOT make it look at the "{cls}" symbols: they point at empty paper or at nothing in particular. Write an improved description.

RULES
- Do NOT use any of these words anywhere in the new description, in any form (plural, capitalized, inside a longer sentence): {banned}
- Do NOT replace a forbidden word by a synonym that is just as abstract or general. Either leave it out and fix the grammar, or use a concrete visual word about what is drawn (a shape, a line, a fill, a proportion) that you can actually see in the examples.
- Do NOT mention other kinds of symbols. Never write any of: {others}
- Do NOT add variants, counts or facts that you cannot see in the examples.
- Do NOT remove variants or correct information that is already in the description.
- Do NOT change the parts of the description that do not contain a forbidden word: keep the other words, their order and the numbering.
- Do NOT make the description longer than the current one.
- Do NOT write explanations, comments, headings, quotation marks or markdown. Ignore text labels in the drawings.
Answer with the new description only, in plain text.'''

RETRY = '''You rewrote a description of the symbol class "{cls}" in P&ID drawings, but your answer still contains words that are forbidden: {left}.
Your answer was:
\"\"\"{new}\"\"\"
Rewrite it again.
- Do NOT use any of these words anywhere, in any form: {banned}
- Do NOT replace them by equally abstract or general synonyms: leave them out and fix the grammar, or use a concrete visual word (a shape, a line, a fill, a proportion).
- Do NOT mention other kinds of symbols ({others}), do NOT add anything new and do NOT change anything else.
- Do NOT write explanations, quotation marks or markdown.
Answer with the description only, in plain text.'''


def used_words(text, words):
    """Quais das palavras proibidas ainda aparecem no texto (palavra inteira, com plural, sem diferenciar maiúsculas).
    Só confere: não altera o texto."""
    return [w for w in words if re.search(r"\b" + re.escape(w) + r"(?:s|es)?\b", text, flags=re.I)]


SKIP = set("""the a an of in on at to by with without and or is are be been it its this that these those there
than as from for into each all any both either also can may one two three no not only just then when where
which while has have had their them they such more most less very other same equal equals slightly typically
usually roughly include includes including variants variant class symbol symbols consists consist contains
contain several distinct main drawing drawings""".split())


def class_words(c):
    """Palavras que nomeiam a classe c, com plurais (ex.: 'inlet/outlet' -> inlet, inlets, outlet, outlets)."""
    toks = re.findall(r"[a-z]+", c.lower())
    return {t for t in toks} | {t + "s" for t in toks} | {t + "es" for t in toks}


def combine_heads(maps, how="mean"):
    """Junta os mapas das cabeças (eixo 0; cada um somando 1 no último eixo).
    mean = média: qualquer pico de UMA cabeça sobrevive. geo = média geométrica (consenso): só fica atenção onde TODAS as
    cabeças colocam; picos isolados de uma cabeça só somem. O resultado soma 1."""
    maps = np.asarray(maps, dtype=np.float64)
    if how == "geo":
        eps = 1e-3 / maps.shape[-1]
        m = np.exp(np.mean(np.log(maps + eps), axis=0))
        return m / np.maximum(m.sum(-1, keepdims=True), 1e-30)
    return maps.mean(0)


def merge_pieces(desc, items):
    """Junta pedaços de token em palavras inteiras da descrição. items = [(pedaço, mapa)] na ordem do texto;
    devolve [(palavra, média dos mapas dos pedaços)]. Se o alinhamento falhar em boa parte dos pedaços,
    devolve os pedaços como vieram."""
    whole = re.findall(r"[A-Za-z]+", desc)
    clean = [re.sub(r"[^a-z]", "", w.strip().lower()) for w, _ in items]
    merged, used, j = [], set(), 0
    for w in whole:
        wl = w.lower()
        for s in range(j, min(len(items), j + 8)):
            acc, k = "", s
            while k < len(items) and clean[k] and wl.startswith(acc + clean[k]):
                acc += clean[k]
                k += 1
                if acc == wl:
                    break
            if acc == wl:
                merged.append((wl, np.mean([items[t][1] for t in range(s, k)], axis=0)))
                used.update(range(s, k))
                j = k
                break
    if len(used) < 0.5 * len(items):
        print(f"  aviso: só {len(used)}/{len(items)} pedaços alinhados às palavras; usando os pedaços", flush=True)
        return items
    return merged


def remove_words(desc, words):
    """Tira as palavras (inteiras, sem diferenciar maiúsculas) e limpa a pontuação que sobra."""
    out = desc
    for w in words:
        out = re.sub(r"\b" + re.escape(w) + r"\b", "", out, flags=re.I)
    out = re.sub(r"\(\s*(?:the|a|an)?\s*\)", "", out, flags=re.I)
    out = re.sub(r"\( +", "(", out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r" +([,.;:)])", r"\1", out)
    out = re.sub(r",\s*([.;:])", r"\1", out)
    out = re.sub(r"\n[ \t]+", "\n", out)
    return out.strip()


def drop_other_class_items(desc, cls, classes):
    """Tira os itens numerados cujo título cita outra classe (palavra inteira ou plural) e renumera.
    Devolve (descrição, títulos tirados)."""
    others = set().union(*[class_words(c) for c in classes if c != cls]) - class_words(cls)
    item = re.compile(r"^(\s*)(\d+)\.(\s+)(.*)$")
    kept, dropped, n = [], [], 0
    for ln in desc.split("\n"):
        m = item.match(ln)
        if not m:
            if ln.strip():
                n = 0
            kept.append(ln)
            continue
        title = re.sub(r"\*", "", m.group(4)).split(":", 1)[0]
        if any(w in others for w in re.findall(r"[a-z]+", title.lower())):
            dropped.append(title.strip())
            continue
        n += 1
        kept.append(f"{m.group(1)}{n}.{m.group(3)}{m.group(4)}")
    return "\n".join(kept), dropped


def crop_with_box(img, bbox, pad=0.3, size=224):
    """Crop quadrado (fundo branco) em volta do símbolo e a caixa do símbolo dentro do crop (px do crop)."""
    x, y, w, h = bbox
    W, H = img.size
    m = max(8.0, pad * max(w, h))
    x0, y0, x1, y1 = max(0, int(x - m)), max(0, int(y - m)), min(W, int(x + w + m)), min(H, int(y + h + m))
    c = img.crop((x0, y0, x1, y1))
    s = max(c.size)
    canvas = Image.new("RGB", (s, s), "white")
    ox, oy = (s - c.size[0]) // 2, (s - c.size[1]) // 2
    canvas.paste(c, (ox, oy))
    k = size / s
    box = ((x - x0 + ox) * k, (y - y0 + oy) * k, (x + w - x0 + ox) * k, (y + h - y0 + oy) * k)
    return canvas.resize((size, size), Image.LANCZOS), box


def mosaic(tiles, cols=4, tile=224, gap=16):
    """Mosaico sem números: tiles = [(crop, caixa, é_da_classe)] -> (imagem, [(caixa no mosaico, é_da_classe)])."""
    rows = -(-len(tiles) // cols)
    S = Image.new("RGB", (cols * (tile + gap) + gap, rows * (tile + gap) + gap), "white")
    boxes = []
    for k, (c, b, pos) in enumerate(tiles):
        x, y = gap + (k % cols) * (tile + gap), gap + (k // cols) * (tile + gap)
        S.paste(c, (x, y))
        boxes.append(((b[0] + x, b[1] + y, b[2] + x, b[3] + y), pos))
    return S, boxes


class Model:
    """Um modelo só: gera texto, responde Yes/No e dá a atenção de cada palavra da descrição (via BD.DiagReader)."""

    def __init__(self, model_id, heads):
        self.heads = heads
        self.diag = BD.DiagReader(model_id, {l for l, _ in heads})
        self.diag.min_len = 1   # pedaços curtos de token também entram (são juntados nas palavras inteiras)
        BD._CFG["keep"] = set(heads)
        self.proc, self.model = self.diag.proc, self.diag.model

    def _inputs(self, images, prompt):
        parts, content = prompt.split(MEDIA), []
        for k, text in enumerate(parts):
            if text:
                content.append({"type": "text", "text": text})
            if k < len(images):
                content.append({"type": "image"})
        txt = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                            add_generation_prompt=True)
        return self.proc(text=[txt], images=[im.convert("RGB") for im in images] or None,
                         return_tensors="pt").to(self.model.device)

    @torch.no_grad()
    def generate(self, images, prompt, max_new_tokens=400):
        BD._CFG["q"], BD._CFG["img"] = None, None   # sem captura de atenção
        inp = self._inputs(images, prompt)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def yes(self, image, prompt):
        BD._CFG["q"], BD._CFG["img"] = None, None
        inp = self._inputs([image], prompt)
        lp = torch.log_softmax(self.model(**inp, use_cache=False).logits[0, -1].float(), -1)
        top = torch.topk(lp, 20)
        py = pn = 0.0
        for i, v in zip(top.indices.tolist(), top.values.tolist()):
            w = self.proc.tokenizer.decode([i]).strip().strip('."\'').lower()
            py += math.exp(v) if w == "yes" else 0.0
            pn += math.exp(v) if w == "no" else 0.0
        return py > pn

    def word_maps(self, image, cls, desc, combine="mean"):
        """[(palavra inteira, mapa [gh, gw])] de cada palavra de conteúdo (cabeças escolhidas juntas por combine:
        mean = média, geo = consenso)."""
        gh, gw = self.diag(image, QUESTION.replace("{cls}", cls), f'\nWhat a "{cls}" symbol looks like: {desc}\n')
        if not getattr(self, "_told", False):   # confirma o que o hook de atenção capturou de fato
            print(f"  conferência: o modelo registrou a atenção de {['L%dH%d' % k for k in sorted(BD._ATTQ)]} "
                  f"para {len(self.diag.words)} tokens de palavra; grade de imagem {gh}x{gw}", flush=True)
            self._told = True
        items = []
        for i, w in enumerate(self.diag.words):
            m = combine_heads([(BD._ATTQ[(l, h)][i] / BD._ATTQ[(l, h)][i].sum().clamp_min(1e-30)).numpy()
                               for l, h in self.heads], combine)
            items.append((w, m.reshape(gh, gw)))
        return merge_pieces(desc, items), gh, gw


def to_cells(boxes_px, W, H, gh, gw):
    cells = []
    for x1, y1, x2, y2 in boxes_px:
        r0, c0 = int(y1 // (H / gh)), int(x1 // (W / gw))
        cells.append((r0, c0, max(r0 + 1, min(gh, int(np.ceil(y2 / (H / gh))))),
                      max(c0 + 1, min(gw, int(np.ceil(x2 / (W / gw)))))))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example-ann", required=True, help="COCO de onde vêm os exemplos, os crops e os mosaicos")
    ap.add_argument("--loc-ann", required=True, help="COCO das plantas usadas para medir a localização")
    ap.add_argument("--loc-plants", required=True, help="plants.json com as plantas da localização")
    ap.add_argument("--val-plants", default=None,
                    help="plants.json com plantas de VALIDAÇÃO (escolhem a rodada final). Sem isto, sorteia "
                         "--n-val-plants plantas por classe do --loc-ann, fora das --loc-plants")
    ap.add_argument("--n-val-plants", type=int, default=3)
    ap.add_argument("--val-max", type=int, default=3,
                    help="Máximo de plantas de validação por classe (cada medida é uma passada de ~15 s numa planta inteira)")
    ap.add_argument("--heads", required=True, help="top_heads.json do head_analysis.py")
    ap.add_argument("--n-heads", type=int, default=3)
    ap.add_argument("--init", default=None, help="descriptions.json para começar (rodada 0)")
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=16, help="Exemplos por folha")
    ap.add_argument("--n-eval", type=int, default=50, help="Crops de avaliação da classe (e o mesmo número de outras)")
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--n-feedback", type=int, default=8)
    ap.add_argument("--word-source", choices=["crops", "plants"], default="plants",
                    help="plants (padrão) = palavras ranqueadas pela atenção nas --loc-plants, a planta inteira; "
                         "crops = em mosaicos de crops do treino")
    ap.add_argument("--n-mosaics", type=int, default=6, help="crops: quantos mosaicos")
    ap.add_argument("--mosaic-tiles", type=int, default=16, help="crops: crops por mosaico (metade da classe)")
    ap.add_argument("--mode", choices=["rewrite", "avoid", "edit"], default="rewrite",
                    help="rewrite (padrão) = o modelo reescreve a descrição vendo exemplos novos, com o prompt de "
                         "--rewrite-prompt; sem listas de palavras e sem remoção por código. avoid = com lista de palavras "
                         "proibidas. edit = remoção por regex")
    ap.add_argument("--rewrite-prompt", default="rewrite_prompt.txt",
                    help="Arquivo de texto com o prompt da reescrita (edite à vontade). Marcadores: {cls} {desc} {n} "
                         "{words} {others}; <__media__> é onde entra a folha de exemplos")
    ap.add_argument("--retries", type=int, default=1,
                    help="avoid: se o modelo ainda usar uma palavra proibida, quantas vezes pedir de novo (por prompt)")
    ap.add_argument("--bad-thr", type=float, default=1.0, help="edit: palavra ruim = ratio abaixo disto (1 = acaso)")
    ap.add_argument("--bad-k", type=int, default=0, help="edit: se >0, as k candidatas de menor ratio saem")
    ap.add_argument("--skip-words", default="", help="edit: palavras extras que nunca são removidas")
    ap.add_argument("--keep-other-class-items", action="store_true")
    ap.add_argument("--no-fix", action="store_true", help="edit: só a remoção por código, sem o conserto do modelo")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="Refaz todas as classes. Por padrão, as que já estão em <out>/descriptions.json e "
                         "history.json são puladas (o arquivo é gravado ao fim de cada classe)")
    ap.add_argument("--keep-width", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", default="learned_grounded")
    a = ap.parse_args()

    out, kw = Path(a.out), a.keep_width
    out.mkdir(parents=True, exist_ok=True)
    classes = [E.norm_label(c) for c in a.classes.split(",") if c.strip()]
    heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]
    init = {E.norm_label(k): v for k, v in json.load(open(a.init)).items()} if a.init else {}
    rng = random.Random(a.seed)
    skip = SKIP | {w.strip().lower() for w in a.skip_words.split(",") if w.strip()}
    rewrite_tpl = ""
    if a.mode == "rewrite":
        if not Path(a.rewrite_prompt).exists():
            raise SystemExit(f"prompt de reescrita não encontrado: {a.rewrite_prompt} (copie o rewrite_prompt.txt "
                             f"para a pasta ou passe --rewrite-prompt)")
        rewrite_tpl = Path(a.rewrite_prompt).read_text().strip()
        print(f"prompt de reescrita ({a.rewrite_prompt}):\n{rewrite_tpl}\n", flush=True)

    # exemplos, crops de avaliação e mosaicos (treino)
    coco = json.load(open(a.example_ann))
    cat = {c["id"]: E.norm_label(c["name"]) for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    by_cls = defaultdict(list)
    for x in coco["annotations"]:
        if x["bbox"][2] >= 2 and x["bbox"][3] >= 2:
            by_cls[cat[x["category_id"]]].append((files[x["image_id"]], x["bbox"]))
    roots = [None, Path(a.example_ann).parent]
    opened = {}

    def plant_img(fn):
        if fn not in opened:
            opened.clear()
            with Image.open(resolve(fn, roots)) as src:
                opened[fn] = src.convert("RGB")
        return opened[fn]

    def crops_of(samples):
        return [crop(plant_img(fn), bbox) for fn, bbox in samples]

    # plantas da localização e de validação (caixas GT de cada classe em pixels)
    lcoco = json.load(open(a.loc_ann))
    lroots = [None, Path(a.loc_ann).parent]
    lnames = set(json.load(open(a.loc_plants)))

    def load_plants(images):
        res = []
        for im in images:
            path = E.resolve_img(im["file_name"], lroots)
            stem = E.out_stem(im["file_name"])
            if kw < 1.0:
                path = E.cropped_plan(path, out / "cropped" / f"{stem}_w{int(round(kw * 100))}.png", kw)
            with Image.open(path) as src:
                plan = src.convert("RGB")
            W, H = plan.size
            boxes = defaultdict(list)
            for x in load_coco(lcoco, image_id=im["id"]):
                b = x["bbox"]
                if (b[0] + b[2]) / 2 <= kw * 1000:
                    boxes[E.norm_label(x["label"])].append((b[0] / kw / 1000 * W, b[1] / 1000 * H,
                                                            min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H))
            res.append((im["file_name"], plan, boxes))
        return res

    loc_plants = load_plants([im for im in lcoco["images"] if im["file_name"] in lnames])
    lcat = {c["id"]: E.norm_label(c["name"]) for c in lcoco["categories"]}
    present = defaultdict(set)
    for x in lcoco["annotations"]:
        if x["bbox"][2] >= 2 and x["bbox"][3] >= 2:
            present[x["image_id"]].add(lcat[x["category_id"]])
    cand_imgs = [im for im in lcoco["images"] if im["file_name"] not in lnames]
    if a.val_plants:
        vnames = set(json.load(open(a.val_plants))) - lnames
        val_imgs = [im for im in cand_imgs if im["file_name"] in vnames]
    else:
        rng_val, chosen = random.Random(a.seed + 1), {}
        for c in classes:
            pool_v = [im for im in cand_imgs if c in present[im["id"]]]
            for im in rng_val.sample(pool_v, min(a.n_val_plants, len(pool_v))):
                chosen[im["id"]] = im
        val_imgs = list(chosen.values())
    val_plants = load_plants(val_imgs)
    used = sorted({p[0] for p in loc_plants} | {p[0] for p in val_plants})
    json.dump(used, open(out / "plants_used.json", "w"), indent=1)
    print(f"localização: {[p[0] for p in loc_plants]}\nvalidação: {[p[0] for p in val_plants]}\n"
          f"-> {out / 'plants_used.json'}: passe no --exclude da avaliação final", flush=True)

    M = Model(a.model, heads)
    print(f"atenção de cada palavra = média das {len(heads)} cabeças {['L%dH%d' % hh for hh in heads]} "
          f"(de {a.heads}; cada cabeça normalizada para somar 1)", flush=True)

    def recognition(cls, desc, ev):
        prompt = (CHECK.replace("{desc}", desc) if desc else CHECK_NAME).replace("{cls}", cls)
        hits = {True: [0, 0], False: [0, 0]}
        for c, is_pos in ev:
            hits[is_pos][0] += M.yes(c, prompt) == is_pos
            hits[is_pos][1] += 1
        rec, spec = hits[True][0] / max(1, hits[True][1]), hits[False][0] / max(1, hits[False][1])
        return (rec + spec) / 2

    def localization(cls, desc, plants):
        """Attention ratio médio da descrição nos objetos da classe (plantas) e o ratio de cada palavra."""
        per_word, totals = defaultdict(list), []
        todo = [p_ for p_ in plants if p_[2].get(cls)]
        for k_, (name, plan, boxes) in enumerate(todo, 1):
            t_p = time.perf_counter()
            W, H = plan.size
            wm, gh, gw = M.word_maps(plan, cls, desc)
            cells = to_cells(boxes[cls], W, H, gh, gw)
            for w, m in wm:
                per_word[w].append(float(HA.attention_ratio(m[None], cells)[0]))
            totals.append(float(HA.attention_ratio(np.mean([m for _, m in wm], axis=0)[None], cells)[0]))
            print(f"      planta {k_}/{len(todo)} ({name}): {time.perf_counter() - t_p:.0f}s", flush=True)
        return (float(np.mean(totals)) if totals else float("nan")), \
            {w: float(np.median(v)) for w, v in per_word.items()}

    def crop_words(cls, desc, mosaics):
        """Ratio de cada palavra nos símbolos da classe, nos mosaicos de crops; e a especificidade
        (ratio nos símbolos da classe / ratio nos crops das outras classes)."""
        per_word, spec = defaultdict(list), defaultdict(list)
        for img, boxes in mosaics:
            W, H = img.size
            wm, gh, gw = M.word_maps(img, cls, desc)
            pos = to_cells([b for b, p in boxes if p], W, H, gh, gw)
            neg = to_cells([b for b, p in boxes if not p], W, H, gh, gw)
            for w, m in wm:
                rp = float(HA.attention_ratio(m[None], pos)[0])
                rn = float(HA.attention_ratio(m[None], neg)[0])
                per_word[w].append(rp)
                spec[w].append(rp / max(rn, 0.01))
        return {w: float(np.median(v)) for w, v in per_word.items()}, \
            {w: float(np.median(v)) for w, v in spec.items()}

    best, history = {}, {}
    if a.resume and (out / "descriptions.json").exists() and (out / "history.json").exists():
        best.update(json.load(open(out / "descriptions.json")))
        history.update(json.load(open(out / "history.json")))
        print(f"já prontas em {out}: {[c for c in classes if c in best and c in history]}", flush=True)
    for cls in classes:
        if a.resume and cls in best and cls in history:
            print(f"\n[{cls}] já pronta (descriptions.json e history.json): pulando", flush=True)
            continue
        rng = random.Random(f"{a.seed}:{cls}")   # uma semente por classe: retomar não muda as amostras das outras
        n_mos_pos = a.n_mosaics * (a.mosaic_tiles // 2) if a.word_source == "crops" else 0
        if len(by_cls[cls]) < 8:
            print(f"\n[{cls}] só {len(by_cls[cls])} exemplo(s) no treino: poucos demais, pulando", flush=True)
            continue
        n_eval = min(a.n_eval, max(5, len(by_cls[cls]) // 3))   # classes raras: sobram exemplos para as folhas
        print(f"\n[{cls}] {len(by_cls[cls])} exemplos no treino; avaliação com {n_eval}+{n_eval} crops", flush=True)
        pool = rng.sample(by_cls[cls], min(len(by_cls[cls]), (a.rounds + 1) * a.n + n_eval + n_mos_pos))
        ev_pos, mos_pos, ex_samples = pool[:n_eval], pool[n_eval:n_eval + n_mos_pos], pool[n_eval + n_mos_pos:]
        others = [c for c in by_cls if c != cls]
        ev_neg = [rng.choice(by_cls[rng.choice(others)]) for _ in range(n_eval)]
        ev = [(c, True) for c in crops_of(ev_pos)] + [(c, False) for c in crops_of(ev_neg)]
        mosaics = []
        if a.word_source == "crops":   # mosaicos: metade da classe, metade de outras, posições sorteadas
            half = a.mosaic_tiles // 2
            for k in range(a.n_mosaics):
                pos_s = mos_pos[k * half:(k + 1) * half]
                neg_s = [rng.choice(by_cls[rng.choice(others)]) for _ in range(half)]
                tiles = [crop_with_box(plant_img(fn), b) + (True,) for fn, b in pos_s] + \
                        [crop_with_box(plant_img(fn), b) + (False,) for fn, b in neg_s]
                rng.shuffle(tiles)
                mosaics.append(mosaic([(c, b, p) for c, b, p in tiles]))
            mosaics[0][0].save(out / f"{slug(cls)}_mosaico_exemplo.png")
        hist = []
        val_cls = [p for p in val_plants if p[2].get(cls)][:a.val_max]
        protected, cls_words = set(), class_words(cls)
        banned = []   # avoid: palavras proibidas, acumuladas entre as rodadas

        def record(rnd, desc):
            t0 = time.perf_counter()
            bacc = recognition(cls, desc, ev)
            t1 = time.perf_counter()
            loc, pwords = localization(cls, desc, loc_plants)
            t2 = time.perf_counter()
            vloc = float("nan")   # a validação só é medida no fim, nas rodadas que ainda concorrem
            words, wspec = crop_words(cls, desc, mosaics) if a.word_source == "crops" else (pwords, {})
            ranked = sorted(words.items(), key=lambda kv: -kv[1])
            hist.append({"round": rnd, "description": desc, "balanced_acc": bacc, "localization": loc,
                         "val_localization": vloc, "words": words, "word_specificity": wspec})
            fmt = lambda lst: ", ".join(f"{w} {v:.1f}" + (f" (esp. {wspec[w]:.1f})" if w in wspec else "")
                                        for w, v in lst)
            print(f"\n[{cls}] rodada {rnd}: reconhecimento {bacc:.2f} ({t1 - t0:.0f}s), localização nas plantas "
                  f"{loc:.2f} ({t2 - t1:.0f}s); palavras medidas em "
                  f"{'mosaicos de crops' if a.word_source == 'crops' else 'plantas'}"
                  f"\n  contribuem para o mapa: {fmt(ranked[:a.n_feedback])}"
                  f"\n  não contribuem: {fmt(ranked[-a.n_feedback:])}\n  {desc}", flush=True)
            return ranked

        desc = init.get(cls)
        if not desc:
            sh = sheet(crops_of(ex_samples[:a.n]))
            desc = M.generate([sh], FIRST.replace("{cls}", cls).replace("{n}", str(a.n))
                              .replace("{words}", str(a.words)))
        ranked = record(0, desc)
        for r in range(1, a.rounds + 1):
            if a.mode == "avoid":
                elig = [(w, v) for w, v in ranked if w.isalpha() and len(w) >= 3 and w not in skip
                        and w not in cls_words and w not in banned
                        and re.search(r"\b" + re.escape(w) + r"\b", desc, flags=re.I)]
                new_bad = [w for w, v in (elig[-a.bad_k:] if a.bad_k else [x for x in elig if x[1] < a.bad_thr])]
                if not new_bad:
                    print(f"\n[{cls}] nenhuma palavra nova que não contribua para o mapa: para aqui", flush=True)
                    break
                banned += new_bad
                others = ", ".join(sorted(set().union(*[class_words(c) for c in classes if c != cls]) - cls_words))
                batch = ex_samples[r * a.n:(r + 1) * a.n] or ex_samples[:a.n]
                sh = sheet(crops_of(batch))
                sh.save(out / f"{slug(cls)}_r{r}.png")
                print(f"\n[{cls}] rodada {r}: palavras proibidas agora: {', '.join(banned)} "
                      f"(novas: {', '.join(new_bad)})", flush=True)
                prompt = (AVOID.replace("{cls}", cls).replace("{desc}", desc).replace("{n}", str(len(batch)))
                          .replace("{banned}", ", ".join(banned)).replace("{others}", others))
                new = M.generate([sh], prompt, max_new_tokens=600).strip().strip('"')
                for k_ in range(a.retries):
                    left = used_words(new, banned)
                    if not left:
                        break
                    print(f"  o modelo ainda usou: {', '.join(left)}; pedindo de novo ({k_ + 1}/{a.retries})", flush=True)
                    prompt = (RETRY.replace("{cls}", cls).replace("{left}", ", ".join(left)).replace("{new}", new)
                              .replace("{banned}", ", ".join(banned)).replace("{others}", others))
                    new = M.generate([], prompt, max_new_tokens=600).strip().strip('"')
                left = used_words(new, banned)
                print("  o modelo obedeceu: nenhuma palavra proibida no texto" if not left
                      else f"  AINDA usa palavras proibidas: {', '.join(left)}", flush=True)
                if new == desc:
                    print(f"[{cls}] a descrição não mudou: para aqui", flush=True)
                    break
                desc = new
                ranked = record(r, desc)
                continue
            if a.mode == "edit":
                elig = [(w, v) for w, v in ranked if w.isalpha() and len(w) >= 3 and w not in skip
                        and w not in protected and w not in cls_words
                        and re.search(r"\b" + re.escape(w) + r"\b", desc, flags=re.I)]
                cand = [w for w, v in (elig[-a.bad_k:] if a.bad_k else [x for x in elig if x[1] < a.bad_thr])]
                pre, dropped = ((desc, []) if a.keep_other_class_items
                                else drop_other_class_items(desc, cls, classes))
                if not cand and not dropped:
                    print(f"\n[{cls}] nenhuma palavra que não contribua, nem item de outra classe: para aqui", flush=True)
                    break
                print(f"\n[{cls}] rodada {r}: tirando {', '.join(cand) or '-'}; itens de outras classes: "
                      f"{dropped or '-'}", flush=True)
                new = remove_words(pre, cand)
                if cand and not a.no_fix:
                    batch = ex_samples[r * a.n:(r + 1) * a.n] or ex_samples[:a.n]
                    sh = sheet(crops_of(batch))
                    sh.save(out / f"{slug(cls)}_r{r}.png")
                    prompt = (FIX.replace("{cls}", cls).replace("{desc}", new).replace("{bad}", ", ".join(cand))
                              .replace("{n}", str(len(batch))))
                    fixed = M.generate([sh], prompt).strip().strip('"')
                    back = [w for w in cand if re.search(r"\b" + re.escape(w) + r"\b", fixed, flags=re.I)]
                    protected.update(back)   # a frase precisava delas: ficam e não são candidatas de novo
                    print(f"  o modelo recolocou: {back or 'nenhuma'}"
                          + (" (ficam e passam a ser protegidas)" if back else ""), flush=True)
                    new = fixed
                if new == desc:
                    print(f"[{cls}] a descrição não mudou: para aqui", flush=True)
                    break
                desc = new
                ranked = record(r, desc)
                continue
            batch = ex_samples[r * a.n:(r + 1) * a.n] or ex_samples[:a.n]
            sh = sheet(crops_of(batch))
            sh.save(out / f"{slug(cls)}_r{r}.png")
            others = ", ".join(sorted(set().union(*[class_words(c) for c in classes if c != cls]) - cls_words))
            prompt = (rewrite_tpl.replace("{cls}", cls).replace("{desc}", desc).replace("{n}", str(len(batch)))
                      .replace("{words}", str(a.words)).replace("{others}", others))
            print(f"\n[{cls}] rodada {r}: reescrevendo com {len(batch)} exemplos novos", flush=True)
            new = M.generate([sh], prompt, max_new_tokens=600).strip().strip('"')
            if new == desc:
                print(f"[{cls}] a descrição não mudou: para aqui", flush=True)
                break
            desc = new
            ranked = record(r, desc)

        top_b = max(h["balanced_acc"] for h in hist)

        def score(h):   # localização (validação, senão a das plantas); empate ou sem localização: melhor reconhecimento
            for k in ("val_localization", "localization"):
                if h[k] == h[k]:
                    return (h[k], h["balanced_acc"])
            return (-1.0, h["balanced_acc"])

        eligible = [h for h in hist if h["balanced_acc"] >= top_b - a.tol]
        if val_cls and len(eligible) > 1:   # com uma só rodada elegível não há o que escolher
            print(f"\n[{cls}] validação em {len(val_cls)} planta(s) das {len(eligible)} rodada(s) que concorrem "
                  f"(reconhecimento até {a.tol} abaixo do melhor)", flush=True)
            for h in eligible:
                t_v = time.perf_counter()
                h["val_localization"] = localization(cls, h["description"], val_cls)[0]
                print(f"  rodada {h['round']}: validação {h['val_localization']:.2f} "
                      f"({time.perf_counter() - t_v:.0f}s)", flush=True)
        pick = max(eligible, key=score)
        best[cls] = pick["description"]
        history[cls] = hist
        print(f"\n[{cls}] escolhida: rodada {pick['round']} (reconhecimento {pick['balanced_acc']:.2f}, "
              f"localização {pick['localization']:.2f}, validação {pick['val_localization']:.2f})", flush=True)
        print(f"\n[{cls}] métricas de todas as rodadas (a validação só existe para as que concorreram):")
        print(f"  {'rodada':<8}{'reconhecimento':>16}{'localização':>13}{'validação':>11}")
        for h in hist:
            v = h["val_localization"]
            print(f"  {h['round']:<8}{h['balanced_acc']:>16.2f}{h['localization']:>13.2f}"
                  f"{('%.2f' % v) if v == v else '-':>11}")
        json.dump(best, open(out / "descriptions.json", "w"), indent=1)
        json.dump(history, open(out / "history.json", "w"), indent=1)

    print("\nresumo por rodada (reconhecimento / localização / validação):")
    for cls, hs in history.items():
        print(f"  {cls:<16} " + "  ".join(f"r{h['round']}={h['balanced_acc']:.2f}/{h['localization']:.2f}/"
                                        f"{h['val_localization']:.2f}" for h in hs))
    print(f"descrições em {out / 'descriptions.json'}; plantas usadas em {out / 'plants_used.json'}")


if __name__ == "__main__":
    main()