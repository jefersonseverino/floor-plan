"""Gera uma descrição visual de cada classe com o próprio VLM, em ciclo, e mede a qualidade de cada versão.

Para cada classe:
  - rodada 1: o VLM vê uma folha com N exemplos do treino e escreve a descrição;
  - rodadas seguintes: vê N exemplos NOVOS e atualiza a descrição.
  - AVALIAÇÃO (depois de cada rodada, e uma vez só com o nome da classe, como base): crops separados, que o
    VLM nunca viu ao descrever, metade da classe e metade de OUTRAS classes. Para cada crop pergunta-se
    "segundo a descrição, isto é um <classe>? Yes/No". Mede recall (aceita os da classe), especificidade
    (rejeita os outros) e a média dos dois (acurácia balanceada). O conjunto de avaliação é o mesmo em
    todas as rodadas, então os números são comparáveis.
  - Fica a descrição com a maior acurácia balanceada.

--style sentence (padrão): a descrição é UMA frase que explica o que é a classe e o que os símbolos têm em comum.
--style list: a descrição lista cada variante (comportamento antigo).

Saída: descriptions.json (a melhor de cada classe, para simple_detect.py --desc) e history.json (todas).

    python learn_class_prompts.py --example-ann PID2Graph/Complete/pid_train_coco.json \
        --classes valve,instrumentation,general,arrow --rounds 3
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from simple_detect import chat, get_font, norm

Image.MAX_IMAGE_PIXELS = None

FIRST = """Here are {n} examples of the symbol class "{cls}" from P&ID (piping and instrumentation diagram) drawings, each in a numbered cell: <__media__>
Describe what a "{cls}" symbol looks like, so that someone can find all of them in a drawing: shapes, lines, fills, proportions. If there are several different variants, list each one. Ignore text labels.
At most {words} words, plain text, description only."""

UPDATE = """This is the current description of the symbol class "{cls}" in P&ID drawings:
\"\"\"{desc}\"\"\"
Here are {n} NEW examples of "{cls}": <__media__>
Update the description so that it also covers these examples: add missing variants, fix anything wrong, keep what is correct.
At most {words} words, plain text, description only."""

FIRST_SENTENCE = """Here are {n} examples of the symbol class "{cls}" from P&ID (piping and instrumentation diagram) drawings, each in a numbered cell: <__media__>
In ONE sentence, explain what a "{cls}" symbol is and what the symbols of this class have in common, so that someone can recognize one in a drawing. Do NOT list variants and do NOT use numbered items or bullet points. Ignore text labels.
At most {words} words, plain text, the sentence only."""

UPDATE_SENTENCE = """This is the current one-sentence description of the symbol class "{cls}" in P&ID drawings:
\"\"\"{desc}\"\"\"
Here are {n} NEW examples of "{cls}": <__media__>
Improve the sentence so that it also fits these examples, and keep what is correct. It must stay ONE sentence: do NOT list variants and do NOT use numbered items or bullet points.
At most {words} words, plain text, the sentence only."""

CHECK = """Description of the symbol class "{cls}" in P&ID (piping and instrumentation diagram) drawings:
\"\"\"{desc}\"\"\"
Here is a piece of a P&ID drawing, with a symbol in the centre: <__media__>
According to the description, is the symbol in the centre a "{cls}"? Answer Yes or No."""

CHECK_NAME = """Here is a piece of a P&ID (piping and instrumentation diagram) drawing, with a symbol in the centre: <__media__>
Is the symbol in the centre a "{cls}"? Answer Yes or No."""


def resolve(file_name, roots):
    """Caminho da imagem: tenta o file_name como está e relativo à pasta do COCO."""
    for r in roots:
        p = Path(r) / file_name if r else Path(file_name)
        if p.exists():
            return p
    sys.exit(f"imagem não encontrada: '{file_name}' (procurei em {[str(r) for r in roots if r] + ['.']})")


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def crop(img, bbox, pad=0.3, size=224):
    x, y, w, h = bbox   # COCO: x, y, largura, altura (pixels)
    m = max(8.0, pad * max(w, h))
    c = img.crop((max(0, int(x - m)), max(0, int(y - m)), int(x + w + m), int(y + h + m)))
    s = max(c.size)
    canvas = Image.new("RGB", (s, s), "white")
    canvas.paste(c, ((s - c.size[0]) // 2, (s - c.size[1]) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def sheet(crops, cols=4, tile=224, gap=10, head=22):
    rows = -(-len(crops) // cols)
    S = Image.new("RGB", (cols * (tile + gap) + gap, rows * (tile + head + gap) + gap), "white")
    dr, font = ImageDraw.Draw(S), get_font(16)
    for k, c in enumerate(crops):
        x, y = gap + (k % cols) * (tile + gap), gap + (k // cols) * (tile + head + gap)
        dr.text((x, y), str(k + 1), fill="black", font=font)
        S.paste(c, (x, y + head))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example-ann", required=True, help="COCO do treino")
    ap.add_argument("--classes", default="valve,instrumentation,general,arrow")
    ap.add_argument("--style", choices=["sentence", "list"], default="sentence",
                    help="sentence = uma frase que explica o que é a classe; list = lista as variantes")
    ap.add_argument("--rounds", type=int, default=3, help="Rodadas (folhas de exemplos) por classe")
    ap.add_argument("--n", type=int, default=16, help="Exemplos por folha")
    ap.add_argument("--n-eval", type=int, default=20, help="Crops de avaliação da classe (e o mesmo número de outras)")
    ap.add_argument("--words", type=int, default=None, help="Tamanho máximo da descrição (padrão: 40 em sentence, 120 em list)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--server-url", default="http://localhost:8080")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", default="learned_prompts")
    a = ap.parse_args()
    if a.words is None:
        a.words = 40 if a.style == "sentence" else 120

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    coco = json.load(open(a.example_ann))
    cat = {c["id"]: norm(c["name"]) for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    by_cls = defaultdict(list)
    for x in coco["annotations"]:
        by_cls[cat[x["category_id"]]].append((files[x["image_id"]], x["bbox"]))
    roots = [None, Path(a.example_ann).parent]
    rng = random.Random(a.seed)

    opened = {}
    def crops_of(samples):
        res = []
        for fn, bbox in samples:
            if fn not in opened:
                opened.clear()   # mantém só uma planta aberta (são imagens grandes)
                with Image.open(resolve(fn, roots)) as src:
                    opened[fn] = src.convert("RGB")
            res.append(crop(opened[fn], bbox))
        return res

    yes_no = 'root ::= "Yes" | "No"\n'

    def evaluate(cls, desc, ev):
        """Recall / especificidade / acurácia balanceada da descrição (desc=None: só o nome da classe)."""
        prompt = (CHECK.replace("{desc}", desc) if desc else CHECK_NAME).replace("{cls}", cls)
        hits = {True: [0, 0], False: [0, 0]}   # é da classe? -> [acertos, total]
        for c, is_pos in ev:
            text, err = chat(a.server_url, a.timeout, [c], prompt, 2, grammar=yes_no)
            if err:
                continue
            hits[is_pos][0] += (text.strip() == "Yes") == is_pos
            hits[is_pos][1] += 1
        rec = hits[True][0] / max(1, hits[True][1])
        spec = hits[False][0] / max(1, hits[False][1])
        return {"recall": rec, "specificity": spec, "balanced_acc": (rec + spec) / 2}

    best, history = {}, {}
    for cls in [norm(c) for c in a.classes.split(",") if c.strip()]:
        pool = rng.sample(by_cls[cls], min(len(by_cls[cls]), a.rounds * a.n + a.n_eval))
        ev_pos, desc_samples = pool[:a.n_eval], pool[a.n_eval:]   # avaliação nunca é usada para descrever
        others = [c for c in by_cls if c != cls]
        ev_neg = [rng.choice(by_cls[rng.choice(others)]) for _ in range(a.n_eval)]
        ev = [(c, True) for c in crops_of(ev_pos)] + [(c, False) for c in crops_of(ev_neg)]

        base = evaluate(cls, None, ev)
        print(f"\n[{cls}] só o nome: recall {base['recall']:.2f}, especificidade {base['specificity']:.2f}, "
              f"acurácia balanceada {base['balanced_acc']:.2f}")
        history[cls] = [{"round": 0, "description": None, **base}]

        desc = None
        for r in range(a.rounds):
            batch = desc_samples[r * a.n:(r + 1) * a.n]
            if not batch:
                break
            sh = sheet(crops_of(batch))
            sh.save(out / f"{slug(cls)}_r{r + 1}.png")
            if a.style == "sentence":
                tpl = FIRST_SENTENCE if desc is None else UPDATE_SENTENCE
            else:
                tpl = FIRST if desc is None else UPDATE
            prompt = (tpl.replace("{cls}", cls).replace("{n}", str(len(batch)))
                      .replace("{words}", str(a.words)).replace("{desc}", desc or ""))
            text, err = chat(a.server_url, a.timeout, [sh], prompt, 1500)
            if err:
                print(f"[{cls}] rodada {r + 1}: erro {err[:150]}")
                continue
            desc = text.rsplit("</think>", 1)[-1].strip().strip('"')
            sc = evaluate(cls, desc, ev)
            history[cls].append({"round": r + 1, "description": desc, **sc})
            print(f"\n[{cls}] rodada {r + 1}: recall {sc['recall']:.2f}, especificidade {sc['specificity']:.2f}, "
                  f"acurácia balanceada {sc['balanced_acc']:.2f}\n{desc}")

        top = max(history[cls], key=lambda h: h["balanced_acc"])
        if top["description"]:
            best[cls] = top["description"]
        print(f"\n[{cls}] melhor: rodada {top['round']} (acurácia balanceada {top['balanced_acc']:.2f}"
              + (", NENHUMA descrição superou o nome da classe" if top["round"] == 0 else "") + ")")
        json.dump(best, open(out / "descriptions.json", "w"), indent=1)
        json.dump(history, open(out / "history.json", "w"), indent=1)

    print("\nresumo (acurácia balanceada por rodada; 0 = só o nome):")
    for cls, hs in history.items():
        print(f"  {cls:<16} " + "  ".join(f"r{h['round']}={h['balanced_acc']:.2f}" for h in hs))
    print(f"descrições salvas em {out / 'descriptions.json'}")


if __name__ == "__main__":
    main()