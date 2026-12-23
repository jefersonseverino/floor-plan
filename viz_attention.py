"""Visualiza a atenção das descrições aprendidas (learn_grounded_prompts.py): descrição original (A) x escolhida (B).

Para cada classe e planta em --plants, salva <run-dir>/viz/<classe>/<planta>.png com DOIS painéis lado a lado
(A = rodada --a, padrão 0; B = --b, padrão "best" = descriptions.json), já com ZOOM numa região da planta:
  - o desenho aparece clareado, as caixas GT em verde;
  - em amarelo/vermelho só os 20% mais fortes da atenção média da descrição (--top-pct);
  - o título mostra o attention ratio e a % da atenção que cai dentro das caixas GT.
O zoom padrão ("auto") pega a janela da planta (--zoom-frac do tamanho) com mais objetos da classe; --zoom full mostra
a planta inteira; --zoom x0,y0,x1,y1 (frações de 0 a 1) escolhe a região. Com --words, salva também
<planta>_words.png: as palavras que ficaram (maior ratio) e as que saíram (menor ratio), um mapa por palavra.
O terminal mostra os números de cada planta e o tamanho de cada célula do mapa (a atenção é uma grade grossa).
Com --topk K, o mapa de cada descrição usa só as K palavras que mais atenção colocam na imagem (soma da atenção nos
tokens de imagem, média das cabeças), em vez de todas; o título lista essas palavras. --topk 0 (padrão) = todas.
Com --select ink, as K palavras são as que MENOS atenção colocam em células da planta sem nenhum traço (só pelos pixels,
sem GT); o mapa em si não é alterado.
Com --query desc,crops,both (ou all) salva também <planta>_modos.png, com um painel por modo, para comparar o que
cada representação da classe faz a atenção olhar na MESMA planta e com as MESMAS cabeças:
  desc   só a descrição (--b): prompt [planta][descrição][pergunta], query = as palavras da descrição
  crops  só o few-shot: prompt [planta][recortes][pergunta]; query = os tokens dos --shots recortes do --example-ann
         (os mesmos do few-shot do recursive_zoom.py): imagem olhando para imagem, sem palavras
  both   few-shot + descrição: prompt [planta][recortes][descrição][pergunta]; mapa = média do mapa dos recortes e
         do mapa das palavras da descrição, cada um normalizado para somar 1 (os dois pesam igual)
Sem --query (padrão desc), só sai o A x B de sempre.
Com --binarize, imprime também uma métrica POR CÉLULA (patch) do mapa binarizado, em vez de olhar a atenção fora do GT:
cada célula do mapa vira "marcada" ou "não marcada" por um limiar (mean = acima da média do mapa; z:2 = média + 2
desvios; top:5 = os 5% mais fortes; minmax:0.7 = acima de min + 0,7 x (max - min), depois da normalização min-max) e se
compara com as células que tocam as caixas da classe: precisão, recall, IoU e % dos objetos com alguma célula marcada.
Os valores de "acaso" são o que um mapa aleatório com o mesmo número de células marcadas daria.
Com --tiles, imprime também, UMA tabela por planta e classe, com quantas das regiões do zoom recursivo (a grade de 64
regiões do recursive_zoom.py: profundidade 3, 20% de sobreposição) escolhidas pela atenção são as certas. Cada mapa
(linha) ordena as regiões pela sua atenção média dentro delas; para cada K (--tile-k) a célula mostra a % das K primeiras
que têm um objeto da classe (o centro de alguma caixa dentro da região) e a % dos objetos cobertos por elas; a última
coluna é quantas regiões cobrem 90% dos objetos. A linha 'acaso' é a ordem aleatória (média de 300 sorteios).
Com --agree, mede a CONCORDÂNCIA entre os mapas nas regiões do zoom, sem usar o GT: para cada par de mapas (A, B,
few-shot, few-shot + descrição, contraste), quantas das K regiões de maior atenção os dois escolhem (acaso = K/64) e a
correlação de Spearman das notas das 64 regiões; e a concordância entre as próprias cabeças. No fim, uma tabela por
classe com a média das plantas. Dois mapas independentes que apontam as mesmas regiões são uma evidência a favor sem GT;
mas concordar não prova que estão certos (podem errar juntos). Usa --tile-k, --tile-agg, --tile-depth e --tile-overlap.
Com --vs-gate, compara cada mapa com o GATE YES/NO do zoom, reproduzindo a DESCIDA real do recursive_zoom.py --gate prob:
o modelo responde "há um <classe> nesta região?" (a descrição --b) só nas profundidades > --gate-min-depth (1, como o
zoom: os quadrantes nunca são perguntados; as 16 regiões de profundidade 2 sim), e só desce nas regiões com P(Yes) >=
--gate-tau, onde pergunta nas 4 filhas, até --tile-depth. Isso dá, por planta e classe, quantas perguntas o gate faz e
quais das 64 menores regiões ele escolhe (a detecção roda nelas), rejeita (perguntou e P(Yes) baixo) ou poda antes
(uma região maior foi rejeitada). Para cada mapa, a tabela final mostra, das N regiões de maior atenção (N = quantas o gate
escolheu), a % de cada um desses três casos. Usa o modelo como rótulo, sem GT. As respostas ficam em
<run-dir>/viz/pyes_cache.json: rodar de novo não repete as perguntas. Custo: 16 perguntas por planta e classe, mais 4 por
região aceita na profundidade 2 (de 16 a 80).
Com --neutral, o contraste ganha um terceiro mapa: o da classe MENOS o mapa de uma consulta genérica (--neutral-desc, a
mesma pergunta com uma descrição que não é de nenhuma classe), em vez de menos a média das outras classes. Tira o que o
modelo põe em qualquer consulta ("há símbolos aqui") e também a atenção que as palavras genéricas jogam no branco. Custa uma
passada a mais por planta. Todos os mapas do contraste mostram também a % da atenção no BRANCO (células sem nenhum pixel
escuro). --neutral-alpha pesa o desconto (mapa - alfa x consulta genérica).
Com --blank, o contraste ganha um painel "contraste + branco": o mapa da classe menos a média das outras classes E menos o
mapa de uma consulta sobre o espaço vazio (--blank-desc: a mesma pergunta com uma descrição de "área branca, sem símbolos e
sem linhas"). É a mesma ideia do contraste, aplicada ao branco, e não olha os pixels da planta (a % no branco impressa é só a
medida). Sem --contrast, vira "só branco": o mapa da classe menos o da consulta de área vazia. --blank-alpha pesa o desconto.
Com --contrast, salva também <planta>_contraste.png: o mapa da descrição (--b) SEM contraste e COM contraste, que é
o mapa da classe menos a média dos mapas das --contrast-classes na mesma planta (só a parte positiva): tira o que é
comum a todas as descrições ("aqui tem um símbolo"). O título traz a % da atenção nas caixas da classe e nas das OUTRAS
classes: é a confusão entre classes que o contraste deveria reduzir. Usa todas as palavras (o --topk não vale aqui).

    python viz_attention.py --run-dir learned_grounded_val_items --loc-ann PID2Graph/Complete/pid_train_coco.json \
        --heads results/heads_sel/top_heads.json --plants results/heads_sel/plants.json
"""
import argparse
import hashlib
import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def sample_map(m, region, W, H, outw, outh):
    """Amostra o mapa [gh, gw] (que cobre a planta inteira W x H) na região (x0, y0, x1, y1) em pixels da planta,
    com interpolação bilinear, numa imagem outh x outw."""
    gh, gw = m.shape
    x0, y0, x1, y1 = region
    gx = np.clip((x0 + (np.arange(outw) + 0.5) / outw * (x1 - x0)) / W * gw - 0.5, 0, gw - 1)
    gy = np.clip((y0 + (np.arange(outh) + 0.5) / outh * (y1 - y0)) / H * gh - 0.5, 0, gh - 1)
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    ix1, iy1 = np.minimum(ix + 1, gw - 1), np.minimum(iy + 1, gh - 1)
    wx, wy = (gx - ix)[None, :], (gy - iy)[:, None]
    top = m[iy][:, ix] * (1 - wx) + m[iy][:, ix1] * wx
    bot = m[iy1][:, ix] * (1 - wx) + m[iy1][:, ix1] * wx
    return top * (1 - wy) + bot * wy


def render(plan, m, boxes, region, outw, top_pct, norm_pct=100.0, ref=None):
    """Região da planta clareada + (opcional) atenção acima do percentil top_pct + caixas GT em verde.
    O mapa é dividido pelo percentil norm_pct dele (100 = pelo máximo) e cortado em 1: com poucas células extremas,
    dividir pelo máximo deixa todo o resto invisível. Com ref, divide por esse valor (mesma escala em vários painéis)."""
    W, H = plan.size
    x0, y0, x1, y1 = region
    outh = max(1, int(round(outw * (y1 - y0) / (x1 - x0))))
    base = np.asarray(plan.crop(tuple(int(v) for v in region)).resize((outw, outh), Image.LANCZOS).convert("L"),
                      dtype=np.float32)
    img = np.repeat((255 - 0.55 * (255 - base))[..., None], 3, axis=-1)
    if m is not None:
        mn = np.asarray(m, dtype=np.float32)
        mn = np.clip(mn / max(float(np.percentile(mn, norm_pct)) if ref is None else float(ref), 1e-30), 0, 1)
        t = float(np.percentile(mn, top_pct))
        s = np.clip((sample_map(mn, region, W, H, outw, outh) - t) / max(1 - t, 1e-6), 0, 1)
        col = np.stack([np.full_like(s, 255), 255 * (1 - s), np.zeros_like(s)], axis=-1)   # amarelo -> vermelho
        a = 0.85 * s[..., None]
        img = img * (1 - a) + col * a
    out = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(out)
    sx, sy = outw / (x1 - x0), outh / (y1 - y0)
    for bx1, by1, bx2, by2 in boxes:
        if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
            continue
        d.rectangle([(bx1 - x0) * sx, (by1 - y0) * sy, (bx2 - x0) * sx, (by2 - y0) * sy], outline=(0, 160, 0), width=2)
    return out


def ascii_(t):
    """A fonte padrão do PIL não tem acentos: tira-os dos títulos."""
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()


def panel(img, lines):
    f = font(15)
    head = 8 + 20 * len(lines)
    out = Image.new("RGB", (img.width, img.height + head), "white")
    out.paste(img, (0, head))
    d = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        d.text((6, 4 + 20 * i), ascii_(ln), fill="black", font=f)
    return out


def grid(rows, gap=8):
    rows = [r for r in rows if r]
    W = max(sum(p.width for p in r) + gap * (len(r) - 1) for r in rows)
    H = sum(max(p.height for p in r) for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (W, H), "white")
    y = 0
    for r in rows:
        x = 0
        for p in r:
            out.paste(p, (x, y))
            x += p.width + gap
        y += max(p.height for p in r) + gap
    return out


def uniq(word_maps):
    """Uma entrada por palavra (média dos mapas de suas ocorrências)."""
    acc = defaultdict(list)
    for w, m in word_maps:
        acc[w].append(m)
    return {w: np.mean(ms, axis=0) for w, ms in acc.items()}


def box_cells(boxes, W, H, gh, gw):
    cells = []
    for x1, y1, x2, y2 in boxes:
        r0, c0 = int(y1 // (H / gh)), int(x1 // (W / gw))
        cells.append((r0, c0, max(r0 + 1, min(gh, int(np.ceil(y2 / (H / gh))))),
                      max(c0 + 1, min(gw, int(np.ceil(x2 / (W / gw)))))))
    return cells


def inside_stats(m, cells):
    """(% da atenção dentro das caixas, % da grade coberta pelas caixas)."""
    mask = np.zeros(m.shape, dtype=bool)
    for r0, c0, r1, c1 in cells:
        mask[r0:r1, c0:c1] = True
    return float(m[mask].sum() / max(float(m.sum()), 1e-30)), float(mask.mean())


def auto_region(boxes, W, H, frac):
    """Janela (frac da largura e da altura) com mais centros de caixa; sem caixas, a planta inteira."""
    if not boxes or frac >= 1:
        return (0, 0, W, H)
    c = np.array([((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes])
    rw, rh = W * frac, H * frac
    best, reg = -1, (0, 0, rw, rh)
    for x0 in np.linspace(0, W - rw, 11):
        for y0 in np.linspace(0, H - rh, 11):
            n = int(((c[:, 0] >= x0) & (c[:, 0] <= x0 + rw) & (c[:, 1] >= y0) & (c[:, 1] <= y0 + rh)).sum())
            if n > best:
                best, reg = n, (x0, y0, x0 + rw, y0 + rh)
    return reg


def cells_mask(cells, gh, gw):
    mask = np.zeros((gh, gw), dtype=bool)
    for r0, c0, r1, c1 in cells:
        mask[r0:r1, c0:c1] = True
    return mask


def binarize(m, spec):
    """Células 'marcadas' do mapa. spec: mean | z:K | top:P | minmax:A."""
    if spec == "mean":
        t = m.mean()
    elif spec.startswith("z:"):
        t = m.mean() + float(spec[2:]) * m.std()
    elif spec.startswith("top:"):
        t = np.percentile(m, 100 - float(spec[4:]))
    elif spec.startswith("minmax:"):
        t = m.min() + float(spec[7:]) * (m.max() - m.min())
    else:
        raise SystemExit(f"--binarize '{spec}': use mean, z:K, top:P ou minmax:A")
    return m > t


def bin_metrics(m, spec, cells, cells_other):
    """Métrica por célula do mapa binarizado contra as células que tocam as caixas da classe.
    precisão = marcadas dentro / marcadas; recall = marcadas dentro / células da classe; IoU; objetos = % das caixas da
    classe com alguma célula marcada. 'ign.' = precisão sem contar as células das caixas de OUTRAS classes (símbolo de
    outra classe não é erro de fundo); acaso = fração da planta que as caixas ocupam."""
    gh, gw = m.shape
    B, G = binarize(m, spec), cells_mask(cells, gh, gw)
    O = cells_mask(cells_other, gh, gw) if cells_other else np.zeros_like(G)
    tp, nb, nb_ign = int((B & G).sum()), int(B.sum()), int((B & ~O).sum())
    return {"marcadas": float(B.mean()), "precisao": tp / nb if nb else float("nan"), "recall": tp / max(int(G.sum()), 1),
            "iou": tp / max(int((B | G).sum()), 1), "precisao_ign": tp / nb_ign if nb_ign else float("nan"),
            "objetos": float(np.mean([bool(B[r0:r1, c0:c1].any()) for r0, c0, r1, c1 in cells])) if cells else float("nan"),
            "acaso": float(G.mean())}


def bin_str(m, spec, cells, cells_other):
    r = bin_metrics(m, spec, cells, cells_other)
    pc = lambda x: "—" if x != x else f"{100 * x:.0f}%"   # nenhuma célula marcada: a precisão não existe (não é 0%)
    return (f"{100 * r['marcadas']:.1f}% das células marcadas; precisão {pc(r['precisao'])} "
            f"(acaso {100 * r['acaso']:.0f}%; sem contar caixas de outras classes {pc(r['precisao_ign'])}), "
            f"recall {100 * r['recall']:.0f}%, IoU {100 * r['iou']:.0f}%, objetos com célula marcada {100 * r['objetos']:.0f}%")


def quadrants(r, overlap):
    """Os 4 quadrantes (com sobreposição) de uma região: o mesmo do recursive_zoom.py."""
    x0, y0, x1, y1 = r
    w, h = (x1 - x0) / 2, (y1 - y0) / 2
    ox, oy = w * overlap, h * overlap
    return [(int(max(x0, x0 + j * w - ox)), int(max(y0, y0 + i * h - oy)),
             int(min(x1, x0 + (j + 1) * w + ox)), int(min(y1, y0 + (i + 1) * h + oy)))
            for i in range(2) for j in range(2)]


def tile_regions(W, H, depth=3, overlap=0.2):
    """A grade de regiões do zoom (depth 3 = 64 regiões), na planta de W x H px."""
    rs = [(0, 0, W, H)]
    for _ in range(depth):
        rs = [c for r in rs for c in quadrants(r, overlap)]
    return rs


def tile_scores(m, regions, W, H, agg="mean"):
    """Nota de cada região do zoom = atenção média (ou máxima) do mapa dentro dela."""
    gh, gw = m.shape
    ys, xs = (np.arange(gh) + 0.5) / gh * H, (np.arange(gw) + 0.5) / gw * W
    f = np.max if agg == "max" else np.mean
    return np.array([float(f(m[np.ix_((ys >= r[1]) & (ys <= r[3]), (xs >= r[0]) & (xs <= r[2]))])) for r in regions])


def agree_pair(sx, sy, ks):
    """Concordância de dois mapas nas regiões: [overlap@K para cada K] + [Spearman]. overlap@K = fração das K regiões de
    maior nota do mapa X que também estão entre as K de maior nota do Y."""
    ox, oy = np.argsort(-sx), np.argsort(-sy)
    ov = [len(set(ox[:k]) & set(oy[:k])) / k for k in ks]
    rho = float(np.corrcoef(np.argsort(np.argsort(sx)), np.argsort(np.argsort(sy)))[0, 1])
    return ov + [rho]


def compute_pyes(D, plan, cls, desc, region, depth, side):
    """P(Yes) = P(Yes) / (P(Yes) + P(No)) do primeiro token da resposta, para a pergunta do gate do zoom
    (a mesma do recursive_zoom.py --gate prob com descrição, sem recortes) sobre o recorte `region` da planta."""
    import torch
    import dilution_test as BD
    import eval_fewshot_pid as E
    from recursive_zoom import SCORE
    where = "the whole plan" if depth == 0 else f"a zoomed-in region of the plan (zoom level {depth})"
    prompt = (f'What a "{cls}" symbol looks like: {desc}\n\n'
              + SCORE.format(where=where, cls=cls, match=" that matches the description"))
    parts = prompt.split(E.MEDIA)
    img = plan.crop(region)
    img.thumbnail((side, side), Image.LANCZOS)
    content = [{"type": "text", "text": parts[0]}, {"type": "image"}, {"type": "text", "text": parts[1]}]
    text = D.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                      add_generation_prompt=True)
    inputs = D.proc(text=[text], images=[img.convert("RGB")], return_tensors="pt").to(D.model.device)
    BD._CFG["q"], BD._CFG["img"] = None, None   # sem captura de atenção nesta passada
    with torch.no_grad():
        logits = D.model(**inputs, use_cache=False).logits[0, -1].float()
    top = torch.topk(torch.log_softmax(logits, -1), 20)
    py = pn = 0.0
    for i, v in zip(top.indices.tolist(), top.values.tolist()):
        t = D.proc.tokenizer.decode([i]).strip().strip('."\'').lower()
        py += math.exp(v) if t == "yes" else 0.0
        pn += math.exp(v) if t == "no" else 0.0
    return py / (py + pn) if py + pn else float("nan")


def simulate_gate(W, H, pyes_fn, tau, min_depth, max_depth, overlap, view_side):
    """Reproduz a DESCIDA do gate do recursive_zoom.py (--gate prob; função visit): a região só é perguntada se a profundidade
    > min_depth; P(Yes) < tau poda a região; sem pergunta (profundidade <= min_depth) ela sempre desce; a detecção roda na
    folha (profundidade máxima ou região <= view_side) ou na região cujos filhos foram todos podados.
    Devolve [(índice, profundidade, P(Yes))] das perguntas e [(índice, profundidade)] das detecções. O índice é o caminho em
    base 4, a mesma ordem de tile_regions."""
    asked, detect = [], []

    def visit(region, depth, idx):
        x0, y0, x1, y1 = region
        leaf = max(x1 - x0, y1 - y0) <= view_side or depth >= max_depth
        if depth > min_depth:
            p = pyes_fn(region, depth)
            asked.append((idx, depth, p))
            if p == p and p < tau:   # p NaN = a pergunta falhou: explora (lado seguro), como o zoom
                return False
        if not leaf and any([visit(c, depth + 1, idx * 4 + k) for k, c in enumerate(quadrants(region, overlap))]):
            return True
        detect.append((idx, depth))
        return True

    visit((0, 0, W, H), 0, 0)
    return asked, detect


def gate_status(asked, detect, tau, max_depth, min_sel_depth=2):
    """O que o gate fez com cada uma das 4**max_depth regiões menores: 0 = escolhida (a detecção roda nela ou numa região
    maior que a contém, de profundidade >= min_sel_depth); 1 = perguntada na profundidade máxima e rejeitada; 2 = podada
    antes (uma região maior que a contém foi rejeitada, então nem foi perguntada)."""
    st = np.full(4 ** max_depth, 2)
    span = lambda idx, d: slice(idx * 4 ** (max_depth - d), (idx + 1) * 4 ** (max_depth - d))
    for idx, d, p in asked:
        if p == p and p < tau and d == max_depth:
            st[span(idx, d)] = 1
    for idx, d in detect:
        if d >= min_sel_depth:
            st[span(idx, d)] = 0
    return st


def gate_compare(scores, status):
    """As N regiões de maior atenção (N = quantas o gate escolheu) contra o que o gate fez com elas: fração escolhida pelo
    gate, rejeitada por ele e podada antes dele."""
    n_sel = int((status == 0).sum())
    if not n_sel:
        return float("nan"), float("nan"), float("nan")
    top = status[np.argsort(-scores)[:n_sel]]
    return float((top == 0).mean()), float((top == 1).mean()), float((top == 2).mean())


def tile_table(maps, regions, centres, W, H, ks, agg="mean", n_mc=300):
    """Tabela das regiões do zoom. maps = [(rótulo, mapa)]. Cada mapa ordena as regiões pela sua atenção (agg = média ou
    máximo dentro da região). Para cada K, cada célula mostra 'A / B': A = % das K regiões de maior atenção que têm um
    objeto da classe (o centro de alguma caixa dentro da região); B = % dos objetos cobertos por elas. A coluna final é
    quantas regiões são necessárias para cobrir 90% dos objetos. A linha 'acaso' é a ordem aleatória (média de n_mc
    sorteios). Mapas iguais (ex.: só descrição = B) aparecem uma vez."""
    if not centres:
        return "      regiões: sem objetos da classe"
    gh, gw = maps[0][1].shape
    ys, xs = (np.arange(gh) + 0.5) / gh * H, (np.arange(gw) + 0.5) / gw * W
    inside = np.array([[r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for cx, cy in centres] for r in regions])
    has, n = inside.any(1), len(regions)
    rng = np.random.default_rng(0)
    perms = [rng.permutation(n) for _ in range(n_mc)]
    cover = lambda idx: float(inside[idx].any(0).mean())

    def k90(o):
        got = np.zeros(len(centres), dtype=bool)
        for k, i in enumerate(o, 1):
            got |= inside[i]
            if got.mean() >= 0.9:
                return k
        return n

    ks = [min(k, n) for k in ks]
    cells = lambda vals: "".join(f"{100 * p:>7.0f} /{100 * c:>4.0f} " for p, c in vals)
    f = np.max if agg == "max" else np.mean
    lines = [f"      regiões do zoom: {n} no total, {100 * has.mean():.0f}% têm a classe. Cada célula = % das K regiões de maior "
             f"atenção que têm a classe / % dos objetos que elas cobrem",
             f"         {'':<24}" + "".join(f"{'K=' + str(k):^14}" for k in ks) + "  K p/ 90% dos objetos",
             f"         {'acaso (ordem aleatória)':<24}" + cells([(has.mean(), np.mean([cover(p[:k]) for p in perms])) for k in ks])
             + f"{np.mean([k90(p) for p in perms]):>12.0f}"]
    seen = []
    for label, m in maps:
        if any(np.array_equal(m, s_) for s_ in seen):
            continue
        seen.append(m)
        sc = np.array([float(f(m[np.ix_((ys >= r[1]) & (ys <= r[3]), (xs >= r[0]) & (xs <= r[2]))])) for r in regions])
        order = np.argsort(-sc)
        lines.append(f"         {label[:24]:<24}" + cells([(has[order[:k]].mean(), cover(order[:k])) for k in ks])
                     + f"{k90(order):>12d}")
    return "\n".join(lines)


def split_image_tokens(pos, thw, merge):
    """Posições dos tokens de imagem do prompt -> (as da 1a imagem = planta, as das demais = recortes, gh, gw da planta).
    thw = image_grid_thw de cada imagem, na ordem do prompt."""
    n = [int(t) * int(h) * int(w) // (merge * merge) for t, h, w in thw]
    if sum(n) != len(pos):
        raise SystemExit(f"tokens de imagem ({len(pos)}) != soma das grades ({sum(n)}): processador inesperado")
    return pos[:n[0]], pos[n[0]:], int(thw[0][1]) // merge, int(thw[0][2]) // merge


def query_map(rows_per_head, combine="mean"):
    """Atenção [n_queries, n_tokens da planta] de cada cabeça -> mapa: cada query normalizada para somar 1, média das
    queries, depois as cabeças juntas por combine (mean = média, geo = consenso)."""
    from learn_grounded_prompts import combine_heads
    return combine_heads([(r / np.maximum(r.sum(1, keepdims=True), 1e-30)).mean(0) for r in rows_per_head], combine)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="saída do learn_grounded_prompts.py (history.json, "
                                                      "descriptions.json)")
    ap.add_argument("--loc-ann", required=True, help="COCO das plantas")
    ap.add_argument("--heads", required=True, help="top_heads.json")
    ap.add_argument("--plants", required=True, help="json com os nomes das plantas a visualizar")
    ap.add_argument("--classes", default=None, help="padrão: as classes do history.json")
    ap.add_argument("--a", default="0", help="rodada da descrição A")
    ap.add_argument("--b", default="best", help='"best" (descriptions.json) ou o número de uma rodada')
    ap.add_argument("--zoom", default="auto", help='"auto", "full" ou x0,y0,x1,y1 em frações da planta (0 a 1)')
    ap.add_argument("--zoom-frac", type=float, default=0.25, help="auto: tamanho da janela (fração da planta)")
    ap.add_argument("--panel-w", type=int, default=720, help="Largura de cada painel em px")
    ap.add_argument("--top-pct", type=float, default=80, help="Mostra só a atenção acima deste percentil do mapa (0 = mapa inteiro)")
    ap.add_argument("--norm-pct", type=float, default=99,
                    help="Divide o mapa por este percentil dele (100 = pelo máximo). Evita que poucas células extremas "
                         "apaguem o resto")
    ap.add_argument("--words", action="store_true", help="Salva também o mapa de cada palavra (ficaram x saíram)")
    ap.add_argument("--n-words", type=int, default=3, help="Palavras por linha, com --words")
    ap.add_argument("--topk", type=int, default=0,
                    help="Se > 0, o mapa usa só as k palavras que mais atenção colocam na imagem (padrão 0: todas)")
    ap.add_argument("--select", choices=["mass", "ink"], default="mass",
                    help="Com --topk: mass = as palavras de maior massa de atenção na imagem; ink = as que menos "
                         "atenção colocam em células sem traço (branco)")
    ap.add_argument("--query", default="desc",
                    help="Modos de query, separados por vírgula: desc (só descrição), crops (só few-shot), both "
                         "(few-shot + descrição), ou all. Com crops ou both, salva <planta>_modos.png")
    ap.add_argument("--example-ann", default=None, help="crops/both: COCO de onde vêm os recortes (o treino)")
    ap.add_argument("--shots", type=int, default=3, help="crops/both: quantos recortes")
    ap.add_argument("--crop-pad", type=float, default=0.3)
    ap.add_argument("--crop-size", type=int, default=336)
    ap.add_argument("--contrast", action="store_true",
                    help="Salva também <planta>_contraste.png: mapa da classe sem e com contraste (menos a média dos mapas "
                         "das outras classes)")
    ap.add_argument("--neutral", action="store_true",
                    help="Contraste com uma consulta genérica (--neutral-desc): o mapa da classe menos o da consulta neutra")
    ap.add_argument("--neutral-desc", default="There are several symbols of different kinds in this drawing, such as shapes "
                    "connected to lines.", help="--neutral: a descrição da consulta neutra (a mesma pergunta, sem classe)")
    ap.add_argument("--neutral-alpha", type=float, default=1.0, help="--neutral: peso do desconto")
    ap.add_argument("--blank", action="store_true",
                    help="Contraste + branco: o mapa da classe menos a média das outras classes e menos o de uma consulta sobre o "
                         "espaço vazio (--blank-desc)")
    ap.add_argument("--blank-desc", default="An empty white area of the drawing, with no symbols and no lines.",
                    help="--blank: a descrição da consulta sobre o branco")
    ap.add_argument("--blank-alpha", type=float, default=1.0, help="--blank: peso do desconto")
    ap.add_argument("--contrast-classes", default=None,
                    help="--contrast: classes da média (padrão: todas as do descriptions.json); 1 passada por classe e planta")
    ap.add_argument("--binarize", default=None,
                    help="Imprime a métrica por célula do mapa binarizado: mean | z:K | top:P | minmax:A (ex.: top:5)")
    ap.add_argument("--vs-gate", action="store_true",
                    help="Compara cada mapa com a descida real do gate Yes/No do zoom (quais regiões ele escolhe, rejeita e poda), "
                         "sem GT; tabela no fim")
    ap.add_argument("--gate-tau", type=float, default=0.5, help="--vs-gate: P(Yes) mínimo para a região ser aceita")
    ap.add_argument("--gate-min-depth", type=int, default=1,
                    help="--vs-gate: o gate só pergunta nas regiões de profundidade > este valor (igual ao --min-depth do zoom)")
    ap.add_argument("--view-side", type=int, default=1536,
                    help="--vs-gate: região com lado <= este valor é folha (igual ao --view-side do zoom)")
    ap.add_argument("--score-side", type=int, default=768, help="--vs-gate: lado maior (px) do recorte da pergunta")
    ap.add_argument("--agree", action="store_true",
                    help="Concordância entre os mapas (e entre as cabeças) nas regiões do zoom, sem GT; tabela no fim")
    ap.add_argument("--tiles", action="store_true",
                    help="Imprime, por mapa, quantas das regiões do zoom (64) escolhidas pela atenção são as certas")
    ap.add_argument("--tile-k", default="8,16,32", help="--tiles: os K (quantas regiões) a mostrar")
    ap.add_argument("--tile-agg", choices=["mean", "max"], default="mean",
                    help="--tiles: nota da região = atenção média ou máxima do mapa dentro dela")
    ap.add_argument("--tile-depth", type=int, default=3, help="--tiles: profundidade do zoom (3 = 64 regiões)")
    ap.add_argument("--tile-overlap", type=float, default=0.2, help="--tiles: sobreposição entre os quadrantes")
    ap.add_argument("--combine", choices=["mean", "geo"], default="mean",
                    help="Como juntar as cabeças: mean = média (padrão); geo = consenso (média geométrica): só fica "
                         "atenção onde todas as cabeças concordam, e os picos isolados de uma cabeça somem")
    ap.add_argument("--n-heads", type=int, default=3)
    ap.add_argument("--keep-width", type=float, default=0.8, help="mesmo valor usado no treino")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()

    import eval_fewshot_pid as E
    qmodes = ["desc", "crops", "both"] if a.query.strip() == "all" else \
        [m for m in ("desc", "crops", "both") if m in {x.strip() for x in a.query.split(",")}]
    bad = {x.strip() for x in a.query.split(",")} - {"desc", "crops", "both", "all"}
    if bad or not qmodes:
        raise SystemExit(f"--query: modo desconhecido {sorted(bad)}; use desc, crops, both ou all")
    need_crops = any(m in qmodes for m in ("crops", "both"))
    if need_crops and not a.example_ann:
        raise SystemExit("--query crops/both precisa de --example-ann (o COCO do treino, de onde vêm os recortes)")
    import head_analysis as HA
    import dilution_test as BD
    from learn_grounded_prompts import Model, combine_heads, merge_pieces
    try:
        from eval_iou import load_coco
    except ImportError:
        load_coco = E.load_coco

    run, kw = Path(a.run_dir), a.keep_width
    history = json.load(open(run / "history.json"))
    best = json.load(open(run / "descriptions.json"))
    classes = [E.norm_label(c) for c in a.classes.split(",")] if a.classes else list(history)
    heads = [tuple(x) for x in json.load(open(a.heads))["xdesc"][:a.n_heads]]

    lcoco = json.load(open(a.loc_ann))
    lroots = [None, Path(a.loc_ann).parent]
    names = set(json.load(open(a.plants)))
    plants = []
    for im in [im for im in lcoco["images"] if im["file_name"] in names]:
        path = E.resolve_img(im["file_name"], lroots)
        if kw < 1.0:
            path = E.cropped_plan(path, run / "cropped" / f"{E.out_stem(im['file_name'])}_w{int(round(kw * 100))}.png",
                                  kw)
        with Image.open(path) as src:
            plan = src.convert("RGB")
        W, H = plan.size
        boxes = defaultdict(list)
        for x in load_coco(lcoco, image_id=im["id"]):
            b = x["bbox"]
            if (b[0] + b[2]) / 2 <= kw * 1000:
                boxes[E.norm_label(x["label"])].append((b[0] / kw / 1000 * W, b[1] / 1000 * H,
                                                        min(1000, b[2] / kw) / 1000 * W, b[3] / 1000 * H))
        plants.append((im["file_name"], plan, boxes))
    print(f"{len(plants)} planta(s): {[p[0] for p in plants]}", flush=True)

    M = Model(a.model, heads)

    def masses(desc):
        """Massa de atenção na imagem de cada palavra da ÚLTIMA passada do modelo (média das cabeças), com a mesma
        junção de pedaços de token do word_maps: a lista sai na mesma ordem das palavras do word_maps."""
        mass = np.mean([BD._ATTQ[hd].numpy().sum(1) for hd in heads], axis=0)
        return [float(v[0]) for _, v in merge_pieces(desc, [(w, np.array([mass[i]])) for i, w in enumerate(M.diag.words)])]

    ex_coco = json.load(open(a.example_ann)) if need_crops else None
    crop_cache = {}

    def crop_imgs(cls):
        """Os mesmos recortes do few-shot do recursive_zoom.py (pick_crop_examples + make_crop), salvos em viz/exemplos."""
        if cls not in crop_cache:
            d = run / "viz" / "exemplos"
            d.mkdir(parents=True, exist_ok=True)
            paths = []
            for i, (im, box) in enumerate(E.pick_crop_examples(ex_coco, cls, a.shots), 1):
                p = d / f"{E.slug(cls)}_{i}.png"
                if not p.exists():
                    E.make_crop(str(E.resolve_img(im["file_name"], [None, Path(a.example_ann).parent])), box, str(p),
                                a.crop_pad, a.crop_size)
                paths.append(p)
            crop_cache[cls] = [Image.open(p).convert("RGB") for p in paths]
        return crop_cache[cls]

    def fewshot_maps(plan, cls, crops, desc):
        """UMA passada com [planta][recortes][descrição][pergunta]. Devolve (mapa dos recortes, mapa das palavras da
        descrição, mapa dos dois), cada um [gh, gw] somando 1. Os tokens dos recortes vêm ANTES da descrição e a
        atenção é causal: o mapa deles é o mesmo que sairia num prompt só com os recortes (modo crops)."""
        import torch
        D = M.diag
        cross = f'\nWhat a "{cls}" symbol looks like: {desc}\n'
        content = [{"type": "text", "text": "Here is a P&ID drawing: "}, {"type": "image"},
                   {"type": "text", "text": f'\nHere are {len(crops)} examples of the "{cls}" symbol: '}] + \
                  [{"type": "image"} for _ in crops] + [{"type": "text", "text": cross},
                   {"type": "text", "text": f'\nWhere are the "{cls}" symbols in the drawing?'}]
        text = D.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                          add_generation_prompt=True)
        inputs = D.proc(text=[text], images=[plan] + crops, return_tensors="pt").to(D.model.device)
        ids = inputs["input_ids"][0].cpu()
        pos = (ids == D.image_token).nonzero().flatten()
        plan_pos, crop_pos, gh_, gw_ = split_image_tokens(pos, inputs["image_grid_thw"].tolist(), D.merge)
        sub = D.proc.tokenizer(cross, add_special_tokens=False)["input_ids"][1:-1]
        seq, start = ids.tolist(), int(pos[-1]) + 1
        j = next((i for i in range(start, len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), None)
        if j is None:
            raise SystemExit("não achei os tokens da descrição no prompt")
        txt_pos = torch.arange(j, j + len(sub))
        nc = len(crop_pos)
        for dct in (BD._ATT, BD._VAL, BD._PHI, BD._DIMS, BD._ATTQ):
            dct.clear()
        BD._CFG["q"], BD._CFG["img"] = torch.cat([crop_pos, txt_pos]), plan_pos
        with torch.no_grad():
            D.model(**inputs, use_cache=False)
        BD._CFG["q"] = None
        rows = [np.asarray(BD._ATTQ[hd].numpy(), dtype=np.float64) for hd in heads]   # [recortes + palavras, n_planta]
        m_crops = query_map([r[:nc] for r in rows], a.combine)
        norm = lambda r: r / np.maximum(r.sum(1, keepdims=True), 1e-30)
        tok_maps = combine_heads([norm(r[nc:]) for r in rows], a.combine)             # um mapa por token da descrição
        pieces = [D.proc.tokenizer.decode([t]).strip() for t in sub]
        keep = [i for i, w in enumerate(pieces) if w.isalpha() and w.lower() not in BD.STOP]
        merged = merge_pieces(desc, [(pieces[i].lower(), tok_maps[i]) for i in keep])   # palavras inteiras, como no word_maps
        m_text = np.mean([m for _, m in merged], axis=0)
        both = 0.5 * (m_crops / m_crops.sum()) + 0.5 * (m_text / m_text.sum())
        return m_crops.reshape(gh_, gw_), m_text.reshape(gh_, gw_), both.reshape(gh_, gw_), nc

    def topk_mean(wm, ms, inked=None):
        """Média dos mapas: de todas as palavras (--topk 0) ou só das k escolhidas (--select mass: maior massa;
        --select ink: menor fração da atenção em células sem traço)."""
        if a.topk <= 0:
            return np.mean([m for _, m in wm], axis=0), []
        assert len(ms) == len(wm), "massas e palavras desalinhadas"
        cand = [i for i, (w, _) in enumerate(wm) if w.isalpha() and len(w) >= 3]
        if a.select == "ink":
            key = lambda i: float(wm[i][1][~inked].sum() / max(float(wm[i][1].sum()), 1e-30))
        else:
            key = lambda i: -ms[i]
        idx = sorted(cand, key=key)[:a.topk]
        return np.mean([wm[i][1] for i in idx], axis=0), [wm[i][0] for i in idx]

    contrast_classes = [E.norm_label(c) for c in a.contrast_classes.split(",") if c.strip()] if a.contrast_classes \
        else list(best)
    cmap_cache = {}
    agree_store = defaultdict(lambda: defaultdict(list))   # classe -> par de mapas -> [concordância de cada planta]
    gate_store = defaultdict(lambda: defaultdict(list))    # classe -> mapa -> [medidas de cada planta]
    gt_store = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # classe -> mapa -> contagens somadas das plantas
    pyes_file = run / "viz" / "pyes_cache.json"
    pyes_cache = json.load(open(pyes_file)) if (a.vs_gate and pyes_file.exists()) else {}

    def class_map(name, plan, k):
        """Mapa (média de todas as palavras) da descrição --b da classe k nesta planta; guardado para não repetir."""
        if (name, k) not in cmap_cache:
            try:
                d = desc_of(k, a.b)
            except (StopIteration, KeyError):
                d = best[k]   # a classe não tem essa rodada: usa a escolhida
            wm_k, _, _ = M.word_maps(plan, k, d, a.combine)
            cmap_cache[(name, k)] = np.mean([m for _, m in wm_k], axis=0)
        return cmap_cache[(name, k)]

    def neutral_map(name, plan):
        """Mapa da consulta genérica nesta planta (média das palavras de --neutral-desc); guardado por planta."""
        if (name, "__neutral__") not in cmap_cache:
            wm_n, _, _ = M.word_maps(plan, "symbol", a.neutral_desc, a.combine)
            cmap_cache[(name, "__neutral__")] = np.mean([m for _, m in wm_n], axis=0)
        return cmap_cache[(name, "__neutral__")]

    def blank_map(name, plan):
        """Mapa da consulta sobre o espaço vazio nesta planta (média das palavras de --blank-desc); guardado por planta."""
        if (name, "__blank__") not in cmap_cache:
            wm_b, _, _ = M.word_maps(plan, "blank", a.blank_desc, a.combine)
            cmap_cache[(name, "__blank__")] = np.mean([m for _, m in wm_b], axis=0)
        return cmap_cache[(name, "__blank__")]

    def white_frac(m, plan):
        """% da atenção em células da grade sem nenhum pixel escuro (branco)."""
        gh_, gw_ = m.shape
        dark = (np.asarray(plan.convert("L")) < 128).astype(np.uint8)
        H_, W_ = dark.shape
        inked = np.maximum.reduceat(np.maximum.reduceat(dark, np.arange(gh_) * H_ // gh_, axis=0),
                                    np.arange(gw_) * W_ // gw_, axis=1) > 0
        return float(m[~inked].sum() / max(float(m.sum()), 1e-30))

    def desc_of(cls, which):
        if which == "best":
            return best[cls]
        return next(h["description"] for h in history[cls] if h["round"] == int(which))

    for cls in classes:
        if cls not in history or cls not in best:
            print(f"[{cls}] fora do history.json/descriptions.json, pulando", flush=True)
            continue
        desc_a, desc_b = desc_of(cls, a.a), desc_of(cls, a.b)
        (run / "viz" / cls).mkdir(parents=True, exist_ok=True)
        (run / "viz" / cls / "descriptions.txt").write_text(f"A (rodada {a.a}):\n{desc_a}\n\nB ({a.b}):\n{desc_b}\n")
        for name, plan, boxes in plants:
            if not boxes.get(cls):
                continue
            W, H = plan.size
            bx = boxes[cls]
            wm_a, gh, gw = M.word_maps(plan, cls, desc_a, a.combine)
            ms_a = masses(desc_a) if a.topk > 0 else []   # logo depois da passada de A
            wm_b, _, _ = M.word_maps(plan, cls, desc_b, a.combine)
            ms_b = masses(desc_b) if a.topk > 0 else []
            head_maps = []   # o mapa de CADA cabeça (média das palavras de B), para medir a concordância entre elas
            if a.agree:
                for hd in heads:
                    r_ = np.asarray(BD._ATTQ[hd].numpy(), dtype=np.float64)
                    head_maps.append((r_ / np.maximum(r_.sum(1, keepdims=True), 1e-30)).mean(0).reshape(gh, gw))
            cells = box_cells(bx, W, H, gh, gw)
            other_boxes = [b_ for k_ in contrast_classes if k_ != cls for b_ in boxes.get(k_, [])]
            cells_o_all = box_cells(other_boxes, W, H, gh, gw) if other_boxes else []
            tile_rs = tile_regions(W, H, a.tile_depth, a.tile_overlap) if (a.tiles or a.agree or a.vs_gate) else None
            centres_px = [((b_[0] + b_[2]) / 2, (b_[1] + b_[3]) / 2) for b_ in bx]
            tile_ks = [int(k_) for k_ in a.tile_k.split(",") if k_.strip()]
            tile_maps = []   # (rótulo, mapa) de cada mapa desta planta e classe; a tabela sai no fim
            if a.zoom == "full":
                region = (0, 0, W, H)
            elif a.zoom == "auto":
                region = auto_region(bx, W, H, a.zoom_frac)
            else:
                f0, f1, f2, f3 = [float(v) for v in a.zoom.split(",")]
                region = (f0 * W, f1 * H, f2 * W, f3 * H)

            def ratio(m):
                return float(HA.attention_ratio(np.asarray(m)[None], cells)[0])

            inked = None
            if a.topk > 0 and a.select == "ink":   # células da grade com algum pixel escuro (traço, símbolo ou texto)
                dark = (np.asarray(plan.convert("L")) < 128).astype(np.uint8)
                inked = np.maximum.reduceat(np.maximum.reduceat(dark, np.arange(gh) * H // gh, axis=0),
                                            np.arange(gw) * W // gw, axis=1) > 0
            (mean_a, top_a), (mean_b, top_b) = topk_mean(wm_a, ms_a, inked), topk_mean(wm_b, ms_b, inked)
            pa, aa = inside_stats(mean_a, cells)
            pb, ab = inside_stats(mean_b, cells)
            print(f"[{cls}] {name}: grade {gw}x{gh} (cada célula ≈ {W / gw:.0f}x{H / gh:.0f} px de uma planta "
                  f"{W}x{H}); caixas cobrem {100 * aa:.0f}% da planta. Atenção dentro das caixas: "
                  f"A {100 * pa:.0f}% (ratio {ratio(mean_a):.1f}), B {100 * pb:.0f}% (ratio {ratio(mean_b):.1f})",
                  flush=True)
            if a.binarize:
                print(f"      binarizado ({a.binarize}) A: {bin_str(mean_a, a.binarize, cells, cells_o_all)}\n"
                      f"                              B: {bin_str(mean_b, a.binarize, cells, cells_o_all)}", flush=True)
            if a.tiles or a.agree or a.vs_gate:
                tile_maps += [(f"A (rodada {a.a})", mean_a), (f"B ({a.b})", mean_b)]
            if a.topk > 0:
                print(f"      top-{a.topk} palavras  A: {', '.join(top_a)}\n                      B: {', '.join(top_b)}",
                      flush=True)
            tag = f"zoom {int(region[0])},{int(region[1])}-{int(region[2])},{int(region[3])} px"
            legend = (f"cabeças: {'média' if a.combine == 'mean' else 'consenso (geo)'}; "
                      "verde = caixas GT; amarelo/vermelho = atenção da descrição, "
                      + ("mapa inteiro" if a.top_pct <= 0 else f"só os {100 - a.top_pct:.0f}% mais fortes") + " (nos dois painéis)")
            pan = [panel(render(plan, mean_a, bx, region, a.panel_w, a.top_pct, a.norm_pct),
                         [f"{cls} - A (rodada {a.a}): {100 * pa:.0f}% da atenção nas caixas, ratio {ratio(mean_a):.1f}",
                          f"{name} | {tag}", legend] + ([f"top-{a.topk}: {', '.join(top_a)}"[:95]] if a.topk > 0 else [])),
                   panel(render(plan, mean_b, bx, region, a.panel_w, a.top_pct, a.norm_pct),
                         [f"{cls} - B ({a.b}): {100 * pb:.0f}% da atenção nas caixas, ratio {ratio(mean_b):.1f}",
                          f"{name} | {tag}", legend] + ([f"top-{a.topk}: {', '.join(top_b)}"[:95]] if a.topk > 0 else []))]
            dest = run / "viz" / cls / f"{E.out_stem(name)}.png"
            grid([pan]).save(dest)
            print(f"      salvo: {dest}", flush=True)

            if need_crops:   # um painel por modo pedido: só descrição, só few-shot, few-shot + descrição
                crops = crop_imgs(cls)
                mc, _mt, mboth, n_q = fewshot_maps(plan, cls, crops, desc_b)
                maps_by_mode = {"desc": (mean_b, f"so descricao ({a.b})"),
                                "crops": (mc, f"so few-shot ({len(crops)} recortes)"),
                                "both": (mboth, "few-shot + descricao")}
                legend_m = legend.replace("atenção da descrição", "atenção")
                pans_m, summ = [], []
                for mname in qmodes:
                    mm_, label = maps_by_mode[mname]
                    pin_, _ = inside_stats(mm_, cells)
                    pans_m.append(panel(render(plan, mm_, bx, region, a.panel_w, a.top_pct, a.norm_pct),
                                        [f"{cls} - {label}: {100 * pin_:.0f}% da atenção nas caixas, ratio {ratio(mm_):.1f}",
                                         f"{name} | {tag}", legend_m]))
                    summ.append(f"{label}: {100 * pin_:.0f}% (ratio {ratio(mm_):.1f})")
                    if a.binarize:
                        print(f"      binarizado ({a.binarize}) {label}: {bin_str(mm_, a.binarize, cells, cells_o_all)}",
                              flush=True)
                    if a.tiles or a.agree or a.vs_gate:
                        tile_maps.append((label, mm_))
                print("      modos: " + "; ".join(summ), flush=True)
                dest_c = run / "viz" / cls / f"{E.out_stem(name)}_modos.png"
                grid([pans_m]).save(dest_c)
                print(f"      salvo: {dest_c}", flush=True)

            if a.contrast or a.neutral or a.blank:   # mapa da classe sem contraste e com contraste (classes, neutra, branco)
                m_cls = class_map(name, plan, cls)
                variants = [("sem contraste", m_cls)]
                others_b = [b_ for k in contrast_classes if k != cls for b_ in boxes.get(k, [])]
                ks, cells_o = [], (box_cells(others_b, W, H, gh, gw) if others_b else [])
                if a.contrast:
                    ks = [k for k in contrast_classes if k in best]
                    if cls not in ks:
                        ks.append(cls)
                    m_con = np.maximum(m_cls - np.mean([class_map(name, plan, k) for k in ks], axis=0), 0.0)
                    others = [b_ for k in ks if k != cls for b_ in boxes.get(k, [])]
                    cells_o = box_cells(others, W, H, gh, gw) if others else []
                    variants.append((f"com contraste (menos a média de {len(ks)} classes)", m_con))
                if a.neutral:
                    m_neu = np.maximum(m_cls - a.neutral_alpha * neutral_map(name, plan), 0.0)
                    others_n = [b_ for k in contrast_classes if k != cls for b_ in boxes.get(k, [])]
                    cells_o = cells_o or (box_cells(others_n, W, H, gh, gw) if others_n else [])
                    variants.append(("com contraste neutro (menos uma consulta genérica)", m_neu))
                if a.blank:
                    base_ = m_con if a.contrast else m_cls
                    m_blk = np.maximum(base_ - a.blank_alpha * blank_map(name, plan), 0.0)
                    variants.append(("com contraste + branco (menos a média das classes e uma consulta de área vazia)"
                                     if a.contrast else "só branco (menos uma consulta de área vazia)", m_blk))
                pans_c, summ_c = [], []
                ref_c = float(np.percentile(m_cls, a.norm_pct))   # a MESMA escala em todos os painéis
                for label, mm_ in variants:
                    pin_, _ = inside_stats(mm_, cells)
                    pout_ = inside_stats(mm_, cells_o)[0] if cells_o else float("nan")
                    wf_ = white_frac(mm_, plan)
                    pans_c.append(panel(render(plan, mm_, bx, region, a.panel_w, a.top_pct, a.norm_pct, ref_c),
                                        [f"{cls} - {label}: {100 * pin_:.0f}% nas caixas da classe, ratio {ratio(mm_):.1f}",
                                         f"{100 * pout_:.0f}% da atenção nas caixas das OUTRAS classes; {100 * wf_:.0f}% no branco",
                                         f"{name} | {tag} | mesma escala em todos os painéis", legend]))
                    summ_c.append(f"{label.split(' (')[0]}: {100 * pin_:.0f}% na classe, {100 * pout_:.0f}% nas outras, "
                                  f"{100 * wf_:.0f}% no branco")
                    if a.binarize:
                        print(f"      binarizado ({a.binarize}) {label.split(' (')[0]}: "
                              f"{bin_str(mm_, a.binarize, cells, cells_o_all)}", flush=True)
                    if a.tiles or a.agree or a.vs_gate:
                        tile_maps.append((label.split(' (')[0], mm_))
                print("      contraste: " + "; ".join(summ_c), flush=True)
                dest_k = run / "viz" / cls / f"{E.out_stem(name)}_contraste.png"
                grid([pans_c]).save(dest_k)
                print(f"      salvo: {dest_k}", flush=True)

            if a.tiles:
                print(tile_table(tile_maps, tile_rs, centres_px, W, H, tile_ks, a.tile_agg), flush=True)

            uniq_maps = []
            if a.agree or a.vs_gate:
                short = lambda l: ("A" if l.startswith("A (") else "B" if l.startswith("B (") else
                                   "few-shot" if l.startswith("so few-shot") else "few+desc" if l.startswith("few-shot +")
                                   else "neutro" if l.startswith("com contraste neutro")
                                   else "contraste+branco" if l.startswith("com contraste + branco")
                                   else "contraste" if l.startswith("com contraste") else None)
                seen_ = []
                for l_, m_ in tile_maps:   # só os mapas com nome curto e sem repetição (só descrição = B)
                    if short(l_) and not any(np.array_equal(m_, x_) for x_ in seen_):
                        seen_.append(m_)
                        uniq_maps.append((short(l_), tile_scores(m_, tile_rs, W, H, a.tile_agg)))

            if a.vs_gate:   # o gate Yes/No: a descida real do zoom, nas profundidades > --gate-min-depth
                dh_ = hashlib.md5(desc_b.encode()).hexdigest()[:8]
                fresh = [0]

                def pyes_fn(region, depth):
                    key_ = f"{name}|{cls}|{dh_}|{depth}|{a.score_side}|{region}"
                    if key_ not in pyes_cache:
                        pyes_cache[key_] = compute_pyes(M.diag, plan, cls, desc_b, region, depth, a.score_side)
                        fresh[0] += 1
                    return pyes_cache[key_]

                asked_, detect_ = simulate_gate(W, H, pyes_fn, a.gate_tau, a.gate_min_depth, a.tile_depth, a.tile_overlap,
                                                a.view_side)
                if fresh[0]:
                    pyes_file.parent.mkdir(parents=True, exist_ok=True)
                    json.dump(pyes_cache, open(pyes_file, "w"))
                st_ = gate_status(asked_, detect_, a.gate_tau, a.tile_depth)
                acc = lambda d_: sum(1 for _, dd, p in asked_ if dd == d_ and not (p == p and p < a.gate_tau))
                qn = lambda d_: sum(1 for _, dd, _p in asked_ if dd == d_)
                info_ = {"q2": qn(2), "a2": acc(2), "q3": qn(3), "a3": acc(3), "sel": int((st_ == 0).sum()),
                         "det": len(detect_), "fall": sum(1 for _, dd in detect_ if dd < 2)}
                gate_store[cls]["__info"].append(info_)
                print(f"      gate Yes/No (descida real, P(Yes) >= {a.gate_tau}): perguntas {qn(2)} na prof. 2 "
                      f"({acc(2)} aceitas) + {qn(3)} na prof. 3 ({acc(3)} aceitas); detecção em {len(detect_)} regiões, "
                      f"{info_['sel']} das {len(st_)} menores escolhidas"
                      f"{f' ({fresh[0]} perguntas novas)' if fresh[0] else ' (do cache)'}", flush=True)
                for lab_, sc_ in uniq_maps:
                    gate_store[cls][lab_].append(gate_compare(sc_, st_))
                # onde atenção e gate discordam, quem tem razão? checa o GT: a região tem o centro de algum objeto da classe
                sel_ = st_ == 0
                if sel_.any() and centres_px:
                    inside_ = np.array([[r_[0] <= cx_ <= r_[2] and r_[1] <= cy_ <= r_[3] for cx_, cy_ in centres_px]
                                        for r_ in tile_rs])
                    has_ = inside_.any(1)
                    g_ = gt_store[cls]["__gate"]
                    g_["n"] += int(sel_.sum()); g_["has"] += int(has_[sel_].sum())
                    g_["cov"] += int(inside_[sel_].any(0).sum()); g_["objs"] += len(centres_px)
                    g_["tiles"] += len(has_); g_["tiles_has"] += int(has_.sum())
                    for lab_, sc_ in uniq_maps:
                        top_ = np.zeros(len(sc_), dtype=bool)
                        top_[np.argsort(-sc_)[:int(sel_.sum())]] = True
                        d2_ = gt_store[cls][lab_]
                        d2_["n"] += int(top_.sum()); d2_["has"] += int(has_[top_].sum())
                        d2_["cov"] += int(inside_[top_].any(0).sum()); d2_["objs"] += len(centres_px)
                        ao_, go_ = top_ & ~sel_, sel_ & ~top_
                        d2_["ao"] += int(ao_.sum()); d2_["ao_has"] += int(has_[ao_].sum())
                        d2_["go"] += int(go_.sum()); d2_["go_has"] += int(has_[go_].sum())

            if a.agree:
                for i_ in range(len(uniq_maps)):
                    for j_ in range(i_ + 1, len(uniq_maps)):
                        agree_store[cls][f"{uniq_maps[i_][0]} x {uniq_maps[j_][0]}"].append(
                            agree_pair(uniq_maps[i_][1], uniq_maps[j_][1], tile_ks))
                hs_ = [tile_scores(m_, tile_rs, W, H, a.tile_agg) for m_ in head_maps]
                if len(hs_) > 1:
                    agree_store[cls][f"cabeças ({len(hs_)}, média dos pares)"].append(np.nanmean(
                        [agree_pair(hs_[i_], hs_[j_], tile_ks) for i_ in range(len(hs_)) for j_ in range(i_ + 1, len(hs_))],
                        axis=0).tolist())
                agree_store[cls]["__n_regioes"] = len(tile_rs)

            if a.words:
                ua, ub = uniq(wm_a), uniq(wm_b)
                ok = lambda w: w.isalpha() and len(w) >= 3
                stay = sorted(((w, ratio(m), m) for w, m in ub.items() if ok(w)), key=lambda t: -t[1])[:a.n_words]
                gone = sorted(((w, ratio(m), m) for w, m in ua.items() if ok(w) and w not in ub),
                              key=lambda t: t[1])[:a.n_words]
                ww = max(300, a.panel_w // 2)
                rows = [[panel(render(plan, m, bx, region, ww, a.top_pct, a.norm_pct), [f"ficou: {w}", f"ratio {r:.1f}"])
                         for w, r, m in stay],
                        [panel(render(plan, m, bx, region, ww, a.top_pct, a.norm_pct), [f"saiu: {w}", f"ratio {r:.1f}"])
                         for w, r, m in gone]]
                dest_w = run / "viz" / cls / f"{E.out_stem(name)}_words.png"
                grid(rows).save(dest_w)
                print(f"      salvo: {dest_w}", flush=True)

    if a.agree:   # uma tabela por classe: a média das plantas
        ks_ = [int(k_) for k_ in a.tile_k.split(",") if k_.strip()]
        print("\nconcordância entre os mapas nas regiões do zoom, SEM usar o GT (média das plantas de cada classe)."
              "\nCada célula: % das K regiões de maior atenção que os dois mapas escolhem; ρ = correlação de Spearman "
              "das notas das regiões (0 = nada em comum, 1 = a mesma ordem)")
        for c_, d_ in agree_store.items():
            n_ = d_.pop("__n_regioes", 64)
            n_pl = max((len(v_) for v_ in d_.values()), default=0)
            print(f"\n  {c_} ({n_pl} planta(s))" + " " * 24 + "".join(f"{'K=' + str(k_):>8}" for k_ in ks_) + f"{'ρ':>8}")
            print(f"    {'acaso':<36}" + "".join(f"{100 * min(k_, n_) / n_:>7.0f}%" for k_ in ks_) + f"{0.0:>8.2f}")
            for pair_, v_ in d_.items():
                mean_ = np.nanmean(np.array(v_, dtype=float), axis=0)
                print(f"    {pair_:<36}" + "".join(f"{100 * x_:>7.0f}%" for x_ in mean_[:-1]) + f"{mean_[-1]:>8.2f}")

    if a.vs_gate:   # comparação com o gate Yes/No: uma tabela por classe
        gate_classes = list(gate_store)
        print(f"\ncomparação de cada mapa com a DESCIDA REAL do gate Yes/No (P(Yes) >= {a.gate_tau}; só pergunta nas "
              f"profundidades > {a.gate_min_depth}), média das plantas de cada classe.\n  Para cada mapa: das N regiões de maior "
              f"atenção (N = quantas das {4 ** a.tile_depth} menores o gate escolheu), a % que o gate\n    escolheu | "
              f"perguntou e rejeitou | podou antes (nem perguntou).")
        for c_, d_ in gate_store.items():
            inf_ = d_.pop("__info")
            mi_ = lambda k_: np.mean([x_[k_] for x_ in inf_])
            n_pl = len(inf_)
            print(f"\n  {c_} ({n_pl} planta(s)). O gate faz em média {mi_('q2'):.0f} perguntas na prof. 2 ({mi_('a2'):.0f} aceitas) + "
                  f"{mi_('q3'):.0f} na prof. 3 ({mi_('a3'):.0f} aceitas), e detecta em {mi_('det'):.0f} regiões "
                  f"({mi_('sel'):.0f} das {4 ** a.tile_depth} menores escolhidas; {mi_('fall'):.1f} detecções em região grande "
                  f"porque tudo abaixo foi podado)")
            print(f"    {'mapa':<48}{'escolheu':>10}{'rejeitou':>10}{'podou':>8}")
            for lab_, v_ in d_.items():
                arr_ = np.array(v_, dtype=float)
                if np.isnan(arr_).all():   # o gate não escolheu nenhuma região (planta pequena: nem pergunta)
                    print(f"    {lab_:<48}{'—':>10}{'—':>10}{'—':>8}")
                    continue
                m_ = np.nanmean(arr_, axis=0)
                print(f"    {lab_:<48}{100 * m_[0]:>9.0f}%{100 * m_[1]:>9.0f}%{100 * m_[2]:>7.0f}%")

        print(f"\nCHECAGEM COM O GT nas regiões em que a atenção e o gate discordam (soma das plantas em que o gate escolheu "
              f"alguma região).\n  'têm objeto' = % das regiões com o centro de algum objeto da classe; 'cobre objetos' = % dos "
              f"objetos que caem nessas regiões.\n  'só a atenção' = regiões de maior atenção que o gate não escolheu; 'só o "
              f"gate' = regiões que o gate escolheu e a atenção não.\n  Se as 'só a atenção' têm objeto com frequência, o gate "
              f"perdeu regiões boas; se as 'só o gate' quase não têm, o gate escolheu regiões vazias.")
        pct = lambda x_, y_: f"{100 * x_ / y_:.0f}%" if y_ else "—"
        for c_, d_ in gt_store.items():
            g_ = d_.pop("__gate", None)
            if not g_ or not g_["n"]:
                print(f"\n  {c_}: o gate não escolheu nenhuma região (plantas pequenas: ele nem pergunta)")
                continue
            print(f"\n  {c_}: {g_['objs']} objetos; {pct(g_['tiles_has'], g_['tiles'])} das regiões têm objeto")
            print(f"    {'':<22}{'regiões':>9}{'têm objeto':>12}{'cobre objetos':>15}   | só a atenção:{'regiões':>8}"
                  f"{'têm objeto':>12}   | só o gate:{'regiões':>8}{'têm objeto':>12}")
            print(f"    {'gate Yes/No':<22}{g_['n']:>9}{pct(g_['has'], g_['n']):>12}{pct(g_['cov'], g_['objs']):>15}")
            for lab_, v_ in d_.items():
                print(f"    {lab_:<22}{v_['n']:>9}{pct(v_['has'], v_['n']):>12}{pct(v_['cov'], v_['objs']):>15}"
                      f"   |              {v_['ao']:>8}{pct(v_['ao_has'], v_['ao']):>12}   |           {v_['go']:>8}"
                      f"{pct(v_['go_has'], v_['go']):>12}")
        for c_ in gate_classes:
            if c_ not in gt_store:
                print(f"\n  {c_}: o gate não escolheu nenhuma região em nenhuma planta (plantas pequenas: ele nem pergunta)")


if __name__ == "__main__":
    main()