# Zero-shot multi-object detection with a VLM: findings so far

Status as of 2026-12-16. Everything below is zero-shot: no training and no annotated examples of the target classes. The
only class information is a class name plus a one-sentence text description. One exception, marked in section 4.6: the 3
localization heads are chosen once with boxes from a different dataset and then frozen.

## 1. Goal and setting

- **Task.** Detect *all* instances of a class in large images (aerial scenes, engineering drawings) with a general VLM,
  while spending far fewer VLM calls than searching the whole image.
- **VLM.** Qwen3.8-27B-FP8, served with vLLM.
- **Grouping model.** DINOv2-with-registers-base, used as a patch-feature extractor and clustered into k = 8 groups.
- **Attention maps.** Cross-attention from the class description to image tokens (mid layers, image resized to 2048
  px), with the sink-reduction step of HiDe ("TAD", token-wise attention decoupling).
- **Baseline ("full").** Recursive zoom over the whole image. A Yes/No gate at each level decides where to descend, the
  leaves run detection, and every box is verified (`--gate prob`).
- **Method ("common configuration").**
  1. DINO groups the patches.
  2. One group is chosen per (image, class).
  3. The group's blobs are packed into windows of at most 1536 px.
  4. A Yes/No question filters the windows.
  5. Inside each kept window, the zoom descends only where group patches exist, asks Yes/No again, and runs detection
     at leaves of at least 1024 px.

  Flags:

  ```
  --gate bg --bg-score attn --bg-map tad --bg-attn-top 1 --bg-clusters 8 --bg-crop areas --bg-yesno
  --bg-leaf-min 1024 --bg-zoom-pad 3 --bg-pack 1536 --bg-ask-tau 0.1
  ```

## 2. End-to-end results (mAP50 and cost)

### DOTA v1.0 val subset: 40 images, 96 (image, class) units, only classes present in each image

| configuration | mAP50 | wall time |
|---|---|---|
| full (whole-image search) | 0.422 | 41.2 min |
| full + verification dedup | 0.412 | 36.3 min |
| common + window packing | 0.425 | 34.0 min |
| **common + packing + ask threshold 0.1** | **0.440** | 36.0 min |
| ... + ask only on windows ≤ 768 px | 0.420 | 58.6 min |
| ... + verification dedup | 0.432 | 32.7 min |

- An ask threshold of 0.1 means a window is discarded only when the VLM is confident the class is absent. This was the
  useful change.
- Restricting the question to windows ≤ 768 px removed the filter and made the run much slower.
- Verification dedup trades about 1 mAP point for about 10% less time.

### DOTA standard detection protocol: every class searched in every image

40 images × 15 classes = 598 units. Two pathological units (small-vehicle on dota_0304 and dota_0242) were excluded from
both runs.

| | full | common |
|---|---|---|
| mAP50 | 0.380 | **0.389** |
| predicted boxes / false positives | 4876 / 4020 | 3690 / 2900 |
| detection calls | 1980 | **600** |
| verification calls | 6157 | 4679 |
| Yes/No calls | 4736 | 7634 |
| image tokens | 6.12 M | **4.13 M** |

- The 4.13 M image tokens **exclude** the 598 TAD attention maps (one 27B forward each).
- The common configuration mainly wins by rejecting absent classes early. False positives drop sharply on rare classes;
  for example, swimming-pool goes from 110 to 10.
- It loses on plane (0.54 → 0.42) and helicopter (0.33 → 0.10), where objects are tiny relative to the window.

### P&ID (PID2Graph): 10 plants per class, 4 classes, 40 units

| | full | common |
|---|---|---|
| mAP50 | **0.719** | 0.696 |
| wall time | 69.1 min | **36.2 min** |
| image tokens | 3.67 M | **1.76 M** |

Per-class AP50 (full → common):

| class | full | common |
|---|---|---|
| instrumentation | 0.957 | 0.953 |
| arrow | 0.514 | 0.589 |
| valve | 0.843 | 0.775 |
| general | 0.562 | 0.465 |

### RF20-VL: 5 images per dataset, standard protocol (exploratory)

- On small images (≤ ~800 px), the common configuration is **2–5× slower** than full and does not gain mAP. The fixed
  cost of DINO and the attention map dominates.
- Results are mixed on large or dense images:

  | dataset | full | common |
  |---|---|---|
  | aquarium-combined | 0.599 | 0.657 |
  | actions | 0.328 | 0.417 |
  | defect-detection (4000 px, sparse) | 0.388 | 0.238 |

- 5 images per dataset is too few to conclude anything per dataset.

### V*Bench: single-object VQA, 191 questions (exploratory)

| answer from | accuracy |
|---|---|
| whole image only | 84.3% |
| + crop from the full search | **91.6%** |
| + crop from the common configuration | 85.9% |
| + ground-truth crop (ceiling) | 94.2% |

- HiDe reports 79.1 → 92.1 on Qwen2.5-VL-7B.
- The common configuration does not help on single-object VQA: it produced no crop for 69/191 questions and was slower.
- **Decision: V\* and small-image datasets are out of scope.** The method targets many instances in large images.
- **Re-check, 2026-12-17, with the current dynamic method** (same configuration as the full-set DOTA/P&ID runs: mosaic ×
  attention with the 3 frozen RF20-VL heads, `--bg-cover 1536`, batched verification), against the full search with the
  same verification. Localization only, 245 (image, object) units; the multiple-choice answers were stopped before the end.
  Script: `results/vstar/run_dyn.sh`.

  | | full search | dynamic |
  |---|---|---|
  | best box correct (IoU ≥ 0.5) | 160/245 (65%) | 124/245 (51%) |
  | some box correct | 70% | 51% |
  | units with no box at all | 20 (8%) | **83 (34%)** |
  | localization mAP50 | 0.633 | 0.496 |
  | search image tokens | 1.33 M | 0.73 M (55%; mosaic 0.29 M) |

  When the dynamic method returns a box, it is right; the whole loss is units with no box, where a single small object
  was dropped by the selection or the Yes/No. This is the same failure as the rare P&ID classes (4.23): few objects →
  lost at selection.

## 3. The problem, stated explicitly: attention alone does not enumerate

**Setup.**

- 245 (image, class) units from the **full DOTA v1.0 val** (458 images), keeping only units with **≥ 20 instances**:

  | instances per unit | units |
  |---|---|
  | 20–40 | 119 |
  | 41–99 | 74 |
  | ≥ 100 | 52 |

- No VLM calls: only DINO groups, the TAD attention map and the ground truth, all on the patch grid.
- An object counts as covered if ≥ 50% of its box lies inside the selection.

### 3.1 How much area does attention alone need?

Select the highest-attention patches up to X% of the image (HiDe/TAD-style token selection):

| instances | 5% | 10% | 20% | 30% | 50% | area to cover 80% |
|---|---|---|---|---|---|---|
| 20–40 | 23% | 37% | 56% | 71% | 88% | 39% |
| 41–99 | 15% | 26% | 45% | 58% | 78% | 53% |
| ≥ 100 | 7% | 14% | 28% | 42% | 67% | **62%** |

- With ≥ 100 instances, the attention curve is close to the diagonal, i.e. barely better than random patches.
- Covering 80% of the objects requires opening most of the image, so there is no saving over a whole-image search.

### 3.2 Same area budget (~12% of the image, the size of one DINO group)

| instances | attention: 1 window at peak | attention: hottest patches | DINO group, chosen by mean attention | DINO best group (oracle) |
|---|---|---|---|---|
| 20–40 | 29% | 43% | 41% | **72%** |
| 41–99 | 21% | 30% | 36% | **82%** |
| ≥ 100 | 18% | 17% | 15% | **75%** |
| all | 20% | 23% | 23% | **76%** |

- **Attention alone finds *an* instance but not *all* of them.** In units with ≥ 2 instances, attention-only selections
  contain at least one object in 84–100% of cases. Coverage of *all* instances collapses as density grows.
- **Appearance grouping has the capacity.** The best DINO group covers 72–82% of the instances with ~12% of the image,
  at every density.
- **The bottleneck is choosing the group.** Mean attention picks the best group in only 101/245 units.

Per class, same area budget (attention-only / DINO mean-attention choice / DINO oracle):

| class | attention only | DINO, mean attention | DINO oracle |
|---|---|---|---|
| ship | 16% | 6% | 80% |
| large-vehicle | 29% | 41% | 83% |
| small-vehicle | 31% | 30% | 66% |
| plane | 18% | 22% | 59% |
| harbor | 22% | 15% | 66% |
| storage-tank | 33% | 56% | 93% |

**Qualitative pattern** (`results/problem/exemplos/`). On dense scenes, attention concentrates on a few points at image
borders or on context such as piers, water or docks, not on the instances. The highest-attention group is then a
background texture covering 0% of the objects, while another group contains them almost perfectly. For example, in
dota_0136 the best group covers 99% of 428 ships.

**Why mean attention looked fine before.**

- The earlier 40-image subset had only 8 units with > 60 instances, and 5 of them were "salient" classes (storage tanks,
  parking lots).
- It had no dense marinas.
- On P&ID, attention picks the best group in **35/40** units: the white background leaves nothing else to compete with
  the symbols.

| P&ID class | coverage, group chosen by attention | best group |
|---|---|---|
| valve | 100% | 100% |
| general | 79% | 86% |
| instrumentation | 76% | 98% |
| arrow | 79% | 94% |

- Attention-based selection therefore works on documents and fails on natural scenes with strong context.

### 3.3 Re-scoring the groups from the attention map does not help

None of the following raises dense-scene coverage above 26%; the oracle is 76%.

- median attention;
- mean attention with image borders removed;
- local attention contrast;
- an "instance-like" blob prior;
- combinations of the above.

The attention map does not carry the information about which group is the class.

Taking the union of the top-k groups by attention covers more, but at a large area:

| union of top-k groups | coverage | area |
|---|---|---|
| top-1 | 23% | 12% |
| top-2 | 44% | 26% |
| top-3 | 66% | 39% |
| top-4 | 81% | 53% |

The best group is ranked 1st by attention in 101 units, 2nd in 55, 3rd in 35 and 4th in 23.

## 4. A zero-shot fix: choose the group with one VLM question ("mosaic")

**How it works.**

1. For each (image, class), each DINO group becomes one numbered row of a mosaic.
2. Each row holds 4 crops sampled from that group **in the test image itself** (224 px, spread over the group), with
   pixels outside the group painted gray.
3. The VLM gets the mosaic plus the class name and description, and answers with the row number.
4. The probability of each row is read from the logprobs of the first token.

**Why it stays zero-shot.** No annotated or external examples of the class are used. It is the same kind of evidence
as the existing Yes/No gate (crops of the test image plus a text description), batched into a single call.

**Cost.** 1 call per unit: 245 calls took 168 s.

Group selection on the 245 dense DOTA units (coverage of the chosen group):

| selection | 20–40 | 41–99 | ≥ 100 | all | area |
|---|---|---|---|---|---|
| mean attention (current) | 41% | 36% | 15% | 23% | 12% |
| always group 0 (position-bias control) | 8% | 4% | 17% | 13% | — |
| **mosaic, 1 group** | 56% | 73% | 63% | **64%** | 12% |
| **mosaic, 2 most likely groups** | 68% | 87% | 80% | **80%** | 22% |
| oracle best group | 72% | 81% | 75% | 76% | 12% |

- The mosaic picks the best group in **189/245** units, against 101/245 for mean attention.
- Its choices are spread over all 8 row numbers, so there is no position bias.

**Tile sampling.** Choosing each group's 4 crops at its highest-attention patches (non-adjacent) instead of spread over
the group improves the choice further. Attention is not good at choosing *which group*, but it is good at choosing
*which examples of a group* to show.

| mosaic tile sampling | 20–40 | 41–99 | ≥ 100 | all | best group picked |
|---|---|---|---|---|---|
| spread over the group | 56% | 73% | 63% | 64% | 189/245 |
| **highest-attention patches** | 65% | 75% | 68% | **69%** | **208/245** |

- Gains are largest on harbor (37 → 51%), storage-tank (72 → 93%) and ship (70 → 77%).
- It is worse on bridge (81 → 52%) and swimming-pool (57 → 17%), but these have only 4 units each.
- Cost is unchanged: 245 calls took 205 s.
- The leaf-level and end-to-end runs above and below used the spread sampling.

### 4.1 Inside the full pipeline (zoom and Yes/No questions, stopped before detection)

Each leaf of the zoom is one detection call. Coverage = objects with ≥ 50% of their box inside the union of the leaves.

| group selection | covered: 20–40 | 41–99 | ≥ 100 | **all** | leaf area | **detections / unit** | Yes/No + mosaic calls |
|---|---|---|---|---|---|---|---|
| mean attention, top-1 (current) | 95% | 89% | 86% | **88%** | 78% | **6.2** | 3031 |
| top-4 by attention + Yes/No | 95% | 97% | 99% | **98%** | 87% | **11.7** | 5078 |
| **mosaic, 1 group** | 94% | 96% | 97% | **97%** | 79% | **6.4** | 3475 |

- **Mosaic vs current:** +9 points of coverage overall (+11 at ≥ 100 instances) for the same number of detections and the
  same area.
- **Mosaic vs top-4:** the same coverage with **half the detections** and ~30% fewer questions.
- **Limitation.** In these dense scenes, every variant still opens ~80% of the image, because detection leaves are at
  least 1024 px. Choosing the group correctly fixes *where* to look, but the leaf size caps the savings. This is the
  next parameter to study.

### 4.2 End-to-end on 20 dense units (1,030 objects)

| | mAP50 | time | detections | Yes/No | box verifications | image tokens |
|---|---|---|---|---|---|---|
| full | 0.433 | 21 min | 176 | 268 | 2100 | 591 k |
| current (attention picks the group) | 0.431 | 29 min | 142 | 276 | 2244 | 567 k + 20 maps |
| mosaic (attention-sampled tiles) | **0.482** | 27 min | 174 | 293 | 2370 | 649 k + 20 maps + 20 mosaics |

- The mosaic fixes group selection: +5 mAP points.
- In dense scenes the cost is dominated by **box verification**: one Yes/No call per predicted box, run sequentially
  inside each unit. Region selection does not reduce it.

### 4.3 Cheaper box verification (same 20 units, mosaic config)

Detections and questions come from the cache, so the measured time is essentially verification only.

| verification | mAP50 | time | verify calls | verify image tokens |
|---|---|---|---|---|
| sequential, 1 box per call (before) | 0.486 | 521 s | 2370 | 287 k |
| 8 calls in parallel | 0.477 | 343 s | 2370 | 287 k |
| dedup + 8 in parallel | 0.477 | 220 s | 1471 | 178 k |
| **8 boxes per call (numbered mosaic, Y/N per box from logprobs)** | **0.498** | **139 s** | **305** | **117 k** |

- **Batching 8 boxes per call is the clear win:** 3.7× faster than sequential, 7.8× fewer calls and 59% fewer image
  tokens, with no mAP loss.
- Per class it is better on plane, ship and storage-tank, and slightly worse on large-vehicle and small-vehicle.
- The sequential and parallel runs ask identical questions but differ by about 0.01 mAP. This is server-side
  nondeterminism (FP8, batching), so differences of about 0.01 are noise.
- The new options are `--verify-workers N` and `--verify-batch N` (with `--verify-tile`, 224 px).

### 4.4 Where the time goes (mosaic config, 20 dense DOTA units, from scratch, batched verification)

Wall time 1,256 s, mAP50 0.496. Per call type (seconds summed over 8 concurrent workers, so they exceed wall time and include server queueing):

| call | calls | summed time | share |
|---|---|---|---|
| detection | 174 | 3,367 s | 60% |
| batched verification | 297 | 1,149 s | 21% |
| attention maps (class + background) | 20 + 20 | 667 s | 12% |
| Yes/No questions | 293 | 296 s | 5% |
| DINO groups | 20 | 107 s | 2% |
| mosaic question | 20 | ~16 s | 0.3% |

Detection dominates. About 38% of predicted boxes are duplicates (dedup cut verification from 2,370 to 1,471 boxes): overlapping leaves make the model write the same object more than once.

### 4.5 One rule for both datasets: mosaic × attention

Group score = P_mosaic(group) × (0.1 + attention normalized to [0, 1]); pick the maximum. The 0.1 was set by hand and tested only on these data.

Group coverage (no detection):

| rule | DOTA (245 dense units) | P&ID (40 units) |
|---|---|---|
| attention only | 23% | 86% |
| mosaic only | 69% | 76% |
| mosaic × attention | 71% | 86% |
| oracle best group | 76% | 95% |

On P&ID the mosaic alone is worse than attention (class "general": 48% vs 79%). On the 20 DOTA units the combined rule picks the same group as the mosaic in all 20, so its DOTA end-to-end result is the mosaic's (0.496).

End-to-end on P&ID (same 40 units and options as the earlier runs; sequential verification):

| | mAP50 | valve | instrumentation | general | arrow | Yes/No | detections | verifications | image tokens |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.719 | 0.843 | 0.957 | 0.562 | 0.514 | 2,820 | 1,600 | 3,099 | 3.67 M |
| current (attention) | 0.696 | 0.775 | 0.953 | 0.465 | 0.589 | 1,254 | 805 | 1,749 | 1.76 M |
| mosaic only | 0.707 | 0.777 | 0.936 | 0.533 | 0.580 | 1,518 | 938 | 1,990 | 2.04 M |
| **mosaic × attention** | **0.729** | 0.775 | 0.950 | 0.527 | 0.662 | 1,315 | 828 | 1,767 | **1.82 M** |

Image tokens exclude the 40 attention maps and the 40 mosaic questions. 40 units only: differences of about 0.01–0.03 mAP are within noise (arrow has 33 objects in total).

### 4.6 Localization heads: 3 attention heads replace the TAD map

Question: do a few attention heads give a better map than the TAD average of the middle layers (as in Kang et al., CVPR 2025,
"Your LVLM only needs a few attention heads for visual grounding")?

Setup (`heads_probe.py`):
- One 27B forward per unit with the method's own prompt; the map of every head of the 16 full-attention layers × 24 heads
  (384 heads) is stored.
- Same units and DINO groups as the coverage analysis: 245 dense DOTA units, 40 P&ID units. Only the map changes.
- Head selection:
  - **Kang (label-free):** among heads with high image attention, those with the lowest spatial entropy, by vote over images.
  - **GT of the other dataset:** heads ranked by AUROC of their map against the GT mask on DOTA, applied to P&ID, and
    vice versa. No label of the evaluated dataset is used.
  - **GT of the same dataset:** ceiling only.

Coverage of the group chosen by attention alone (share of objects inside the chosen DINO group):

| map | DOTA (245 dense) | P&ID (40) |
|---|---|---|
| TAD, middle layers (previous) | 23% | 86% |
| mean of middle-layer heads, no TAD | 16% | 95% |
| Kang, 3 heads chosen on the other dataset | 2% | 95% |
| Kang, 16 heads chosen on the same dataset | 31% | 95% |
| **3 heads chosen by the GT of the other dataset** | **57%** | **95%** |
| 3 heads chosen by the GT of the same dataset (ceiling) | 54% | 95% |

Map AUROC against the GT on DOTA: 0.758 (TAD) → 0.850 (3 heads from P&ID).

Findings:
- **Kang's criterion fails on dense scenes.** It favours early-layer heads (layers 1–7 of 16) that focus on one blob.
- **The best heads are shared across domains.** The top GT heads of DOTA and P&ID overlap: layer 8 head 18, layer 5 head 1,
  layer 5 head 10 (layer index among the 16 full-attention layers). Heads chosen on one dataset transfer to the other as well
  as heads chosen on the dataset itself.
- **TAD hurts on P&ID** (95% → 86% with attention alone) and is far below the 3 heads on DOTA.

With the mosaic rebuilt from the 3-head map (tiles and attention term), group coverage:

| rule | DOTA: TAD | DOTA: 3 heads | P&ID: TAD | P&ID: 3 heads |
|---|---|---|---|---|
| attention only | 23% | 57% | 86% | **95%** |
| mosaic only | 69% | 70% | 76% | 92% |
| mosaic × attention | 71% | **72%** | 86% | 92% |
| oracle best group | 76% | 76% | 95% | 95% |

Mosaic cost: 245 calls in 170 s (DOTA), 40 calls in 33 s (P&ID).

**Protocol caveat.** The 3 heads are chosen once with boxes from another dataset and then frozen (Kang et al. choose theirs on
RefCOCO). No example of the test class or domain is used. For the paper they should be chosen on a set outside the benchmark
and used unchanged on every dataset; here DOTA used the heads chosen on P&ID (8/18, 5/1, 5/10) and P&ID the heads chosen on
DOTA (8/18, 5/1, 7/1).

### 4.6b Frozen heads from RF20-VL, and early stop

To keep the benchmark untouched, the 3 heads are now chosen once on **RF20-VL**, a held-out set that is not a benchmark
(`rf20_heads.py`): 167 units with ≥ 5 objects, at most 12 per dataset, 16 datasets (aerial-airport excluded as too close to
DOTA), same prompt and text descriptions as the method. Heads ranked by AUROC against the GT mask; the top 3 are frozen and
used unchanged on DOTA and P&ID (`results/heads/rf20/heads_rf20.json`):

| head (full-attention layer, head) | RF20-VL AUROC |
|---|---|
| 5, 1 | 0.777 |
| 5, 15 | 0.766 |
| 5, 10 | 0.765 |

Full-attention layer 5 of 16 is LLM layer 23 of 64. Group coverage with these frozen heads (attention top-1 / mosaic ×
attention): DOTA 245 dense **58% / 71%**, P&ID 40 **95% / 92%**, the same as the heads chosen on the other benchmark
(57% / 72% and 95% / 92%).

**Early stop.** Since all 3 heads sit in layer 23, the map forward raises an exception right after it (`HeadReader(...,
stop_after=...)` in `head_analysis.py`). Maps are bit-identical (max difference 0) and 4.8× faster on 4 test units. Part
of that gain comes from our setup: on 48 GB A6000s the 27B model is dequantized to bf16 and its later layers are offloaded
to CPU, so skipping them saves more than the ~2.7× expected from the layer count.

### 4.7 End-to-end with 3 heads (same framework on both domains, batched verification)

Configuration on both domains: DINO groups, mosaic × attention with the 3-head map (`--bg-map mean --map-heads <json>
--map-n-heads 3 --bg-choose combo`), blob windows, Yes/No, zoom inside the group, detection, batched verification
(`--verify-batch 8`). The only domain difference is the DINO scale (1.0 on DOTA, 0.5 on P&ID).

DOTA, 20 dense units (1,030 objects), from scratch:

| | mAP50 | wall time | map time | Yes/No | detections | verifications |
|---|---|---|---|---|---|---|
| full (whole image) | 0.443 | — | — | — | — | — |
| attention only, TAD | 0.414 | — | — | — | — | — |
| mosaic × attention, TAD | 0.496 | 1,256 s | 667 s (2 forwards per unit) | 293 | 174 | 297 |
| **mosaic × attention, 3 heads** | **0.499** | 1,248 s | **363 s** (1 forward) | 292 | 171 | 317 |
| attention only, 3 heads | 0.456 | (from cache) | 363 s | 267 | 154 | 301 |

P&ID, the same 40 units as before, all with batched verification:

| | mAP50 | valve | instrumentation | general | arrow | wall time | Yes/No | detections | image tokens |
|---|---|---|---|---|---|---|---|---|---|
| full (whole image) | 0.681 | **0.816** | 0.929 | **0.466** | 0.512 | 3,587 s | 2,824 | 1,599 | 3.45 M |
| **mosaic × attention, 3 heads** | **0.691** | 0.773 | **0.945** | 0.403 | **0.643** | **1,789 s** | 1,175 | 747 | **1.59 M** |
| mosaic × attention, TAD | 0.698 | 0.773 | 0.945 | 0.446 | 0.628 | (from cache) | 1,263 | 799 | — |
| attention only, 3 heads | 0.687 | 0.773 | 0.945 | 0.388 | 0.643 | (from cache) | 1,071 | 672 | — |

The full and the 3-head runs ran at the same time on two separate servers, so their wall times are comparable.

Findings:
- **3 heads match TAD** (DOTA 0.499 vs 0.496; P&ID 0.691 vs 0.698, within noise for 40 units) with one forward instead of
  two: map time −46% on DOTA. Total time barely changes on DOTA because detection dominates.
- **Same framework, both domains: the method beats the full search at lower cost.** DOTA 0.499 vs 0.443; P&ID 0.691 vs
  0.681 with half the wall time and 54% fewer image tokens.
- **Batched verification costs about 3 points on P&ID for every method** (full 0.719 → 0.681; mosaic × attention with TAD
  0.729 → 0.698), almost all in "general". Smaller crops (224 px vs 336 px) and 8 boxes per question hurt the most
  ambiguous class. It did not matter on DOTA. Since it affects the full search equally, the comparison holds.
- **The mosaic still matters on DOTA** (+4 points over attention alone with 3 heads); on P&ID attention alone with 3 heads is
  already within 0.004 mAP.
- Implemented since: the map forward stops after the last full-attention layer the heads need (`stop_after`; see 4.6b).

### 4.8 Full-dataset runs

**Protocol warning (added 2026-12-18).** Every full-set run from here to 4.25 (DOTA val, P&ID test) used the referential protocol: a class is searched only in the images that contain it, so no false positive can come from the other images. The method-vs-full-search comparisons stay fair (same protocol on both sides), but the absolute numbers are not comparable with the literature. From now on every benchmark run uses the standard protocol (`--neg --n-images 100000`: every class in every image), as in 2.x and in the RF20-VL run (4.30).

Referential protocol on the full sets (each class present in each image), mosaic × attention with the TAD map, batched
verification:

| run | status | mAP50 |
|---|---|---|
| DOTA val full search (1,057 units, 26,944 objects) | done, 17,805 s | 0.329 |
| P&ID test, mosaic × attention (641 units, 7 classes) | done, 29,949 s | 0.528 |
| DOTA val, mosaic × attention (TAD) | paused at 821 of 1,057 units | — |
| DOTA val, mosaic × attention, frozen RF20-VL heads | done, 18,502 s | 0.339 |
| **DOTA val, + dynamic windows (`--bg-cover 1536`)** | **done, 12,508 s** | **0.345** |
| P&ID test full search | done (two parts, shared server) | **0.589** |
| P&ID test, frozen RF20-VL heads + dynamic windows | done (resumed once after an OOM) | 0.492 |

The DOTA rows with heads and dynamic windows are analysed in 4.9, the P&ID rows in 4.10.

- P&ID per class (mosaic × attention): valve 0.776, instrumentation 0.925, general 0.375, arrow 0.393, inlet/outlet 0.015,
  pump 0.648, tank 0.563. Restricted to the 4 classes of the 40-unit subset: 0.617 (the subset gave 0.729; general and arrow
  are harder on the full set).
- **inlet/outlet** has only 13 objects, all in 3 OPEN100 plants. The class description ("solid right-pointing arrowhead")
  does not match the real symbol: a pentagonal label with text, pointing left or right. Its AP is noise and lowers the
  7-class mean from 0.613 to 0.528.
- Both paused runs keep their caches and can resume. They were stopped to run the localization-head study and use the old
  TAD map.
- Bug fixed: two verification threads writing the same cache file corrupted it and crashed the DOTA run. `cached()` now
  writes atomically and treats a corrupted file as a miss. `preds.jsonl` now stores each box's confidence, so partial AP
  can be computed during a run.

**SOTA context for P&ID.** Published PID2Graph detection results are all supervised: the PID2Graph paper (Stürmer et al.)
reports symbol mAP@0.5 of 74–84 on whole plans (Faster R-CNN or Relationformer, trained on real and synthetic plans);
SynthPID (CVPRW 2026) reports 64.2 on OPEN100 with synthetic-only training. No zero-shot detection result was found. These
numbers are not directly comparable: different test splits (our test split is 104 Dataset-P&ID, 55 synthetic and 3 OPEN100
plants), all classes detected at once instead of the referential protocol, and the whole plan instead of 80% of its width.

### 4.9 Why the method was not cheaper on DOTA, and dynamic windows

**The problem.** On the full DOTA val, mosaic × attention with frozen heads beat the full search in mAP (0.339 vs 0.329)
but not in cost (18,502 s vs 17,805 s wall; ~158 k s of summed model time each). Where the time went:

| stage (summed seconds) | method | full |
|---|---|---|
| detection | 108,739 (4,109 calls) | 115,575 (5,701 calls) |
| Yes/No | 19,682 (15,405 calls) | 15,778 (10,828 calls) |
| verification | 25,481 | 26,574 |
| map + mosaic + DINO labels | 4,258 | 0 |

- Detection is ~70% of the cost and is dominated by **generating box text**, which grows with the number of objects; both
  methods must write the same boxes. The method made 28% fewer detection calls, but each was longer (26 s vs 20 s), so
  detection time fell only 6%.
- **The extra Yes/No questions come from big blobs.** A blob window larger than 1,536 px is split into quadrants, and each
  quadrant is asked again (tau 0.5) until it is ≤ 1,536 px: 11,627 of the 15,405 questions are these in-zoom questions,
  only 3,772 are window-level. 10% of the units hold 53% of the questions.
- On P&ID the method was already 2× cheaper: the target occupies a small part of the drawing, and the full search spends
  calls on the rest. In dense aerial scenes most of the image holds objects, so there is little to skip.

**The fix: dynamic, shape-following windows** (`--bg-cover S`, S = 1,536). Before packing, any blob larger than S is covered
greedily by windows: start at the topmost uncovered group patch, centre a window of side ≤ S on it horizontally, shrink the
window to the group patches it covers, and repeat until every group patch of the blob is covered. A long arc-shaped blob
becomes a chain of small windows along the arc instead of one big box. No quadrant splitting, no in-zoom Yes/No questions;
the windows then go through the same packing and window-level Yes/No. Offline, on 245 dense DOTA units: 155 blobs > 1,536
px, 2,007 → 1,222 windows (−39%) with the same object coverage (99%).

**5 dense DOTA units** (one per class; all three from scratch, one after the other, same server):

| | full | current windows | dynamic windows |
|---|---|---|---|
| mAP50 | 0.403 | **0.548** | 0.512 |
| wall time | 774 s | 995 s | **619 s** |
| Yes/No / detections / verifications | 80 / 59 / 280 | 85 / 60 / 334 | **59 / 36 / 194** |

The full search scored 0.001 on plane here (259 boxes, 3 correct); without plane: full 0.503, current 0.578, dynamic 0.534.

**20 dense DOTA units** (the set of 4.7; dynamic and full from scratch, one after the other, same server):

| | full | current windows (4.7, other heads) | **dynamic windows** |
|---|---|---|---|
| mAP50 | 0.434 | 0.499 | **0.476** |
| wall time | 918 s | 1,248 s | **609 s** |
| Yes/No | 268 | 292 | **131** |
| detections | 175 | 171 | **98** |
| verifications | 268 | 317 | **211** |
| image tokens | 437 k | — | **358 k** |

Per class, full → dynamic: plane .700 → .769, ship .386 → .473, storage-tank .528 → .857, bridge .026 → .000,
large-vehicle .626 → .508, small-vehicle .342 → .250.

**Full DOTA val (1,057 units, 26,944 objects)**, frozen RF20-VL heads, batched verification:

| | full | current windows | **dynamic windows** |
|---|---|---|---|
| **mAP50** | 0.329 | 0.339 | **0.345** |
| wall time | 17,805 s | 18,502 s | **12,508 s** (−30%) |
| detections | 5,701 | 4,109 | **3,020** (−47%) |
| Yes/No | 10,828 | 15,405 | **6,169** (−43%) |
| verifications | 6,470 | 6,254 | **4,334** (−33%) |
| image tokens (mosaic + Yes/No + detect + verify) | 14.3 M | 14.7 M | **10.3 M** (−28%) |
| summed model time | ~158 k s | ~158 k s | **~109 k s** (−31%) |

| class | full | current | dynamic |
|---|---|---|---|
| plane | .496 | .570 | **.577** |
| ship | **.347** | .247 | .250 |
| storage-tank | **.582** | .534 | .536 |
| baseball-diamond | .257 | .308 | **.350** |
| tennis-court | .611 | .626 | **.632** |
| basketball-court | **.209** | .180 | **.209** |
| ground-track-field | .413 | **.533** | .530 |
| harbor | .173 | **.287** | .273 |
| bridge | **.031** | .023 | .018 |
| large-vehicle | **.411** | .377 | .354 |
| small-vehicle | **.145** | .137 | .134 |
| helicopter | .204 | .199 | **.216** |
| roundabout | .323 | .296 | **.342** |
| soccer-ball-field | .537 | .575 | **.588** |
| swimming-pool | **.198** | .187 | .164 |

Notes on the full-val comparison:
- The wall times are not strictly comparable: the full search shared the machine with other runs, and the dynamic run's
  map stage was 3.5× slower (5,487 s vs 1,547 s) because another user's jobs on the map GPU forced most weights to CPU
  (`HA_GPU_GIB=14`). Call and token counts do not depend on load and show the same saving.
- Dynamic vs full: better on 8 classes, tie on 1, worse on 6.

**Findings.**
- **With dynamic windows, the method is better and cheaper than the full search on DOTA** (+1.6 mAP, about half the calls,
  −28% image tokens). Dynamic windows replace the current windows as the default: +0.6 mAP and −32% wall time over them.
- **Where the full search still wins:**
  - ship: the class spreads over several DINO groups and the method keeps one;
  - small and dense objects (vehicles, storage-tank, swimming-pool).
- **Why vehicles** (inspected on the 20 dense units):
  1. *Window too large for many small objects.* With hundreds of cars in one view the model lists fewer of them; the full
     search splits into smaller windows. dota_0118 small-vehicle: full 4 windows of ~970×820 px → 125 boxes; dynamic 2
     windows of ~1,500×1,024 px → 27 boxes. The 1,024-token answer limit also caps one answer at roughly 60 boxes.
  2. *Prompt sensitivity.* On dota_0012 small-vehicle both methods sent the same window (the whole image). The full search's
     prompt says "the whole image" and got 61 boxes; the method's prompt says "a zoomed-in region (zoom level 3) … already at
     full resolution" and got `[]`.
  3. *Missing annotations.* large-vehicle on dota_0304 (7,305 × 6,759 px airport, 30 annotated large vehicles): the dynamic
     run produced 255 boxes, 222 of them on unannotated areas; many are real unannotated trucks, buses and service vehicles,
     some are hallucinations (a diagonal row of boxes on grass). The full search made 14 boxes there, none correct. Without
     this image, large-vehicle AP on the 20 units is full .681 vs dynamic .637 (instead of .627 vs .508). Duplicate boxes from
     overlapping windows are not the cause: 8 of 366 false positives.

### 4.10 P&ID: full test set with dynamic windows, and the full search

Same commands as DOTA: `--gate prob` for the full search; frozen RF20-VL heads + `--bg-cover 1536` (+ `--bg-scale 0.5`)
for the dynamic run. "Current" is the 4.8 run (mosaic × attention, **TAD map**, quadrant windows), so dynamic vs current
changes both the map and the windows. 641 units, 7 classes.

| class | full | current (TAD) | dynamic |
|---|---|---|---|
| valve | **.817** | .776 | .745 |
| instrumentation | **.939** | .925 | .902 |
| general | **.428** | .375 | .283 |
| arrow | **.435** | .393 | .405 |
| inlet/outlet (13 objects) | **.171** | .015 | .013 |
| pump | **.707** | .648 | .531 |
| tank | **.628** | .563 | .565 |
| **mAP50** | **0.589** | 0.528 | 0.492 |

| cost | full | current | dynamic |
|---|---|---|---|
| Yes/No | 39,492 | 23,120 | **8,570** |
| detections | 22,005 | 12,874 | **6,548** |
| verifications | 6,011 | 4,067 | **2,408** |
| image tokens | 48.1 M | 27.1 M (56%) | **16.4 M (34%)** |

Wall times are not comparable: the full search ran in two parts and shared the server with the dynamic run and other
tests; the dynamic run crashed at 512/641 units (CUDA OOM on the map GPU, caused by another user's job) and resumed from
cache. Call and token counts are load-independent.

- **The ranking is the opposite of DOTA.** On P&ID the full search wins on every class (+6.1 over current, +9.7 over
  dynamic); the dynamic run costs a third of the full search's tokens but loses most on general (−14.5) and pump (−17.6).
- Recall is the gap, not precision: valve recall .90 full vs .81 dynamic, general .65 vs .40, with similar or better
  precision for the dynamic run.
- inlet/outlet: full finds 7 of 13 objects vs 1 for the other two; the class is still too small for a stable AP.

**Why the full search wins: multiplicity, not coverage.** For every ground-truth object we counted the detection windows
that contain it (DOTA 20 dense units and the P&ID units done at the time):
- Almost every object falls inside at least one detection window in both methods (1–5% are never seen), so the region
  selection is not what loses objects.
- Objects seen in exactly one window have about the same recall in both methods (valve .81 vs .79, large-vehicle .53 vs
  .53, small-vehicle .33 vs .33; exception: instrumentation .96 vs .90).
- The full search sees most objects more than once, in overlapping quadrants and at deeper zoom: 86% of valves sit in 2+
  windows in the full search vs 29% in the dynamic run (ship: 49% vs 32%). Full search: 5,950 valve detection windows;
  dynamic: 1,598.
- Recall grows with the number of looks: valve 1 window .81, 2 windows .89, 3+ windows .94.

So the full search's advantage comes from **seeing each object several times**, at different crops and scales, and
taking the union. On DOTA this gain is offset by its false positives and misses on large or scattered classes; on P&ID,
with small, dense symbols on a clean background, it dominates. A controlled test was started (`--second-look quad|flip`:
each leaf detection window is seen again through its 4 quadrants, or mirrored at the same scale, to separate zoom from
repetition) and stopped at 10/20 units to finish the full-set runs; it has no result yet.

### 4.11 Per-stage error analysis (full DOTA val and full P&ID test)

Computed from what each run already stored (`preds.jsonl`, `bg_pyes.jsonl`, the detection cache); no new model calls.
The DOTA full search was replayed from its cache only to recover box confidences (same mAP, 0.329). Script:
`results/analysis/err_stage.py`. Every ground-truth object gets exactly one label:
- **found**: matched (IoU ≥ 0.5, one-to-one, highest confidence first; the AP matching);
- **det_miss**: entirely inside ≥ 1 detection window, not found (the detector saw it and missed it);
- **edge**: centre inside a detection window, but not entirely inside any;
- **yesno**: not in any detection window, centre inside a candidate window rejected by Yes/No (full search: every
  region outside the detection windows was pruned by Yes/No);
- **not_sel**: centre outside every candidate window (method only: lost by the group / blob selection).
Ranking loss = AP with the true ranking order minus AP with an oracle order (all TPs before all FPs; this equals recall).

| share of GT objects | DOTA full | DOTA current | DOTA dynamic | P&ID full | P&ID dynamic |
|---|---|---|---|---|---|
| found | 48.4% | 45.5% | 42.8% | 82.5% | 69.6% |
| **det_miss** | **48.6%** | **50.6%** | **54.8%** | **16.0%** | **28.4%** |
| edge | 0.8% | 0.2% | 0.3% | 0.2% | 0.4% |
| yesno | 2.2% | 0.9% | 1.5% | 1.3% | 0.5% |
| not_sel | — | 2.9% | 0.6% | — | 1.2% |
| mAP (oracle ranking) | 0.486 | 0.473 | 0.466 | 0.785 | 0.647 |
| mAP (actual) | 0.329 | 0.339 | 0.345 | 0.591 | 0.496 |
| ranking loss | 0.157 | 0.134 | 0.121 | 0.194 | 0.151 |

(P&ID current is not in the table: its `preds.jsonl` has no confidences. Its stage shares are found 77.1%, det_miss
21.0%, not_sel 1.6%.)

**1. Selection and Yes/No are not the bottleneck; the detector is.** The group/blob selection loses 0.6% (DOTA) and
1.2% (P&ID) of the objects with dynamic windows, and Yes/No 0.5–1.5%. Almost all lost objects were **inside a detection
window** and the model did not return them.

**2. P&ID: the gap to the full search is multiplicity, not resolution or selection.**
- Recall of an object seen entirely inside exactly one detection window: full .70, dynamic .69, so it is the same.
- Recall rises with the number of windows that see the object. Full search: 1 window .70, 2 windows .84, 3+ windows
  .89. 83% of the full search's objects are seen 2+ times, against 28% for the dynamic run.
- Smaller windows also help. In the dynamic run, recall is .78 in windows of 1,024–1,280 px and .69 in windows of
  1,280–1,536 px. The full search's leaves are 1,024–1,280 px.
- Resolution is not the cause. The windows go to the model at native pixels (the processor limit is 16.7 MP), and no
  P&ID answer comes near the box limit: at most ~23 boxes for the full search and ~46 for the dynamic run.

**3. DOTA: crowded windows cap recall.**
- Recall of objects seen entirely in a window, by the number of same-class objects in that window (dynamic): 1–10 .60,
  11–30 .62, 31–60 .62, **> 60 .29**. The full search: .58 / .67 / .63 / **.34**.
- More than half of the DOTA objects (14.3 k of 26.2 k seen objects, dynamic) sit in windows with > 60 same-class
  objects. There are 121 such windows (dynamic) and 143 (full); those with > 120 objects hold on average 219–263 objects
  and get 77–106 final boxes.
- One answer is capped at about 61 boxes by `--max-tokens 1024`, and the boxes-per-answer histogram has a spike at
  61–62 boxes (truncated answers). Only ~20–35 answers per run hit the cap, though; in most crowded windows the model
  stops earlier. So raising the token limit alone would not fix this; the window holds more objects than one answer
  enumerates.
- This is the main DOTA loss for small-vehicle, ship and large-vehicle, the classes where the full search's smaller
  windows help.

**4. Yes/No loses whole, visible objects of rare DOTA classes (dynamic run).**
- yesno share per class: ground-track-field 33%, helicopter 35%, basketball-court 20%, swimming-pool 16%,
  baseball-diamond 12%, roundabout 12%. The full search's shares are 0–6%.
- Almost all of these objects were entirely inside the rejected window (e.g. ground-track-field 40 of 43), with median
  P(Yes) ≈ 0.01, so the model answered a confident "No".
- The question image is the window downscaled to `--score-side 768`, half the detection resolution. A 23 px swimming
  pool becomes ~12 px.
- These classes are small in count but weigh 1/15 of the mAP each.

**5. Ranking (verification) costs 0.12–0.19 mAP in every run.**
- DOTA: high-confidence false positives are mostly localization errors (0.1 ≤ IoU < 0.5) and background. mAP@0.3 is
  0.12 higher than mAP@0.5 for all three runs (dynamic 0.466 vs 0.345), largely the horizontal-hull ground truth of
  rotated objects; this is the same for all methods.
- P&ID: mAP@0.3 is only 0.02–0.03 higher, so localization is fine there. The false positives are boxes on symbols of
  another class, mainly for general (3,647 in the full search), and background boxes for arrow (1,713).

**6. The "whole image" prompt issue (4.9) is not measurable in aggregate.** In the 151 dynamic units where one window is
the whole image, recall is .435 for the dynamic run and .406 for the full search; dota_0012 was an isolated case.

**What this implies.** The three mechanisms are domain-general, so the changes must be too: the same rule on every
dataset, triggered by what the pipeline observes, never by dataset or class. None has been run yet.
- **Objects per look** (findings 2–3). Recall falls when one answer must list many objects. It rises with the number of
  looks on both datasets (full search, seen in 1 / 2 / 3+ windows: DOTA .41 / .55 / .74, P&ID .70 / .84 / .89). One rule
  covers both: re-detect each window through its quadrants. That gives every object a second look, in a smaller crop with fewer
  objects per answer. Optionally, do this only when the first answer is dense relative to the window.
- **Resolution consistency** (finding 4). The Yes/No gate should see a window at the same resolution as the detector.
  Otherwise it rejects objects that detection would find.
- **Ranking** (finding 5) costs 0.12–0.19 mAP everywhere. It is the next general target after recall.

### 4.12 Second look through quadrants (same rule on both subsets)

`--second-look quad`: every detection window of the dynamic run is detected again through its 4 quadrants (with
`--overlap`), always. `--second-look quad-yn`: only quadrants that hold patches of the chosen group and pass the
full search's Yes/No (tau 0.5). Boxes from both looks are merged by the final NMS and verified together. Counts include
cache hits; image tokens = mosaic + Yes/No + detection + verification. The full search on P&ID 40 comes from the
full-test run restricted to the same units; its token count is estimated from the run's per-call averages.

| DOTA 20 dense units | full | dynamic | + quad (always) | + quad-yn |
|---|---|---|---|---|
| mAP50 | 0.434 | 0.476 | 0.512 | **0.540** |
| Yes/No / detections / verifications | 268 / 175 / 268 | 131 / 98 / 211 | 131 / 490 / 682 | 523 / 311 / 548 |
| image tokens | 437 k | **329 k** | 765 k | 785 k |

Per class, dynamic → quad-yn: plane .769 → .692, ship .473 → .490, storage-tank .857 → .854, bridge .000 → .001,
large-vehicle .508 → .652, small-vehicle .250 → .549 (recall .39 → .80). Always-quad hurt plane (.588) and ship
(.391): extra false positives with high confidence, same or lower recall.

| P&ID 40 units | full | dynamic | + quad-yn |
|---|---|---|---|
| mAP50 | **0.732** | 0.659 | 0.704 |
| Yes/No / detections / verifications | 2,740 / 1,540 / 396 | 599 / 491 / 167 | 2,558 / 1,719 / 414 |
| image tokens | ~3.3 M (est.) | **1.22 M** | 3.10 M |

Per class, dynamic → quad-yn → full: valve .779 → .832 → .816, instrumentation .935 → .939 → .944,
general .353 → .478 → .463, arrow .570 → .568 → .706.

**Findings.**
- A second look in a smaller crop recovers the recall the analysis in 4.11 located, on both datasets: +6.4 mAP on DOTA 20, +4.5 on
  P&ID 40. On DOTA the gain is in crowded classes; on P&ID it is in valve and general, which reach the full search.
- **It costs about as much as the full search, or more.** The quadrant Yes/No filter cut detections by 37% on DOTA, but
  in dense scenes almost every quadrant passes, and the extra questions cost more than they save. Of the 4,315 boxes
  verified on DOTA 20 (quad-yn), only 2,126 survive NMS: half the verification is spent on the same object twice.
- So the extra look is the right mechanism, but paying a new image per look is too expensive. A cheaper way to get a
  second look is needed.

### 4.13 List continuation in the same conversation (`--cont-rounds`)

After each detection answer, the same conversation continues: "Some objects of class X may still be missing from your
list. List only the ones that are not in your list yet, in the same format. If none is missing, answer exactly []."
This repeats until the answer is `[]` or holds no new box (IoU ≤ 0.5 with every listed box); 5 rounds is only a safety
cap. The image and the first answer are a shared prefix, so the server reuses their computation, and a round pays only
for the new text. Same configuration on both subsets; first answers, Yes/No and groups come from the dynamic run's cache.

| | DOTA 20: dynamic | + continuation | + quad-yn (4.12) | P&ID 40: dynamic | + continuation | + quad-yn |
|---|---|---|---|---|---|---|
| mAP50 | 0.476 | 0.487 | **0.540** | 0.659 | 0.664 | **0.704** |
| continuation rounds | — | 130 | — | — | 505 | — |
| new boxes from continuation | — | 199 | — | — | 20 | — |
| image tokens | 329 k | 339 k | 785 k | 1.22 M | 1.22 M | 3.10 M |
| new text tokens (prompt / generated) | — | 54 k / 7 k | — | — | 49 k / 1 k | — |

- Rounds used per window, DOTA: 0 in 4, 1 in 59, 2 in 34, 3 in 1. P&ID: 0 in 4, 1 in 469, 2 in 18. On P&ID the model almost
  always answers that nothing is missing.
- Per class, DOTA: large-vehicle .508 → .554, small-vehicle .250 → .265 (recall .39 → .41), storage-tank .857 → .871; the
  others are unchanged. P&ID: valve .779 → .789, arrow .570 → .584; the others are unchanged.
- The token count assumes the image stays in the server's prefix cache after the first call. In this test the first
  answers came from disk, so the server processed each image again in the first round (prefix-cache hits: 67 k of
  381 k queried tokens on DOTA).

**Finding.** Asking the model to continue its own list costs almost nothing but recovers little. The model considers
its list complete, even in crowded windows (small-vehicle recall only .39 → .41, against .80 with quadrants). This does
**not** show that a second, independent look at the same view is useless. The model sees its previous answer and may
simply confirm it, and at temperature 0 the identical request gives the identical answer by construction.

**Correction to the "zoom" reading of 4.12.** Detection crops are never enlarged: `view()` only shrinks an image to
`--view-side`. A quadrant of a ≤ 1,536 px window is therefore sent at the **same pixel scale** as the window. It is a
smaller crop with fewer objects and a different border, not a magnified one. The full search's extra looks are of the
same kind: 98% of its P&ID detections are depth-3 leaves of 1,024–1,280 px, and the multiplicity comes from their
overlap. The open question is therefore "smaller crop" vs "a different crop of the same size", not zoom vs no zoom.
`--second-look flip` (a mirrored copy of the same window) was proposed as the same-scale control, borrowed from flip
test-time augmentation. It is a poor control: mirroring is not neutral for P&ID (mirrored text, asymmetric symbols), and
it does not test a different crop.

### 4.14 Split before detecting (`--split-detect`)

The selection and the window Yes/No are those of the dynamic run. Each leaf window is detected in its 4 quadrants
(`--overlap 0.2`, the full search's overlap) **instead of** as a whole. A quadrant without patches of the chosen group is
dropped without a call; there is no extra Yes/No. A quadrant spans 60% of the window's side (half the side + 10% overlap
on the inner edge): ~920 px for a 1,536 px window (measured median 909 px DOTA, 895 px P&ID), somewhat smaller than the
full search's 1,024–1,280 px leaves, at the same pixel scale. (Corrected: an earlier version said ~1,075 px.) Detections of quadrants come from the earlier quadrant runs' caches where
available. Same configuration on both subsets.

| | full | dynamic | + quad-yn (4.12) | **+ split** |
|---|---|---|---|---|
| **P&ID 40** mAP50 | **0.732** | 0.659 | 0.704 | 0.701 |
| P&ID 40 detections / Yes/No / verifications | 1,540 / 2,740 / 396 | 491 / 599 / 167 | 1,719 / 2,558 / 414 | 1,959 / 599 / 333 |
| P&ID 40 image tokens | ~3.3 M (est.) | 1.22 M | 3.10 M | **1.69 M** |
| **DOTA 20** mAP50 | 0.434 | 0.476 | **0.540** | 0.492 |
| DOTA 20 detections / Yes/No / verifications | 175 / 268 / 268 | 98 / 131 / 211 | 311 / 523 / 548 | 392 / 131 / 480 |
| DOTA 20 image tokens | 437 k | 329 k | 785 k | 516 k |

Per class, dynamic → split:
- P&ID: valve .779 → .823, instrumentation .935 → .924, general .353 → .435, arrow .570 → .621.
- DOTA: small-vehicle .250 → .540 (recall .39 → .76), storage-tank .857 → .886, plane .769 → .630,
  ship .473 → .387, large-vehicle .508 → .503, bridge .000 → .009.

**Findings.**
- **P&ID: split matches quad-yn (0.701 vs 0.704) at about half the full search's image tokens** (1.69 M vs ~3.3 M).
  The full search reaches 0.732. Most of the recall that quad-yn recovered comes from the smaller crops themselves, not
  from also detecting in the large window or from the quadrant Yes/No.
- **DOTA dense units: split recovers small-vehicle recall but loses precision.** Precision falls in every class (e.g.
  large-vehicle .50 → .30, storage-tank .63 → .21): smaller crops produce many more false positives. Plane and ship drop.
  On these 20 dense units split costs 1.18× the full search.
- The group-patch filter removes almost no quadrant (DOTA 392 = 4 × 98; P&ID 1,959 of 1,964), because the windows are
  built around the group.
- Small subsets (20 and 40 units): differences of a few points are within noise. The P&ID full-search token count is an
  estimate from per-call averages.

### 4.15 Which quadrants need a second look? Offline gate analysis (no model calls)

**Question.** quad-yn (4.12) recovers quality on both subsets but costs about as much as the full search, or more. Can a
signal that is known *before* the second look pick the quadrants where it finds new objects?

**Method.** Both quad-yn runs (DOTA 20, P&ID 40) were replayed from their caches with `CACHE_ONLY=1` (a cache miss
returns nothing and no model call is made) and `DETS_DUMP` (every box before the final NMS, with the window or quadrant
it came from, its verified confidence, each quadrant's Yes/No and the image tokens of each call). Zero cache misses; the
replays reproduce the runs exactly (mAP50 0.540 and 0.704, same call counts). For a set K of kept quadrants, the
simulated run keeps every first-look box plus the boxes of the quadrants in K, with the confidences of the replay, then
NMS 0.5. Tokens = quad-yn tokens minus the Yes/No, detection and verification tokens of every quadrant not in K.
Script: `results/analysis/gate_sim/simulate.py`.

Candidate signals, all computed per quadrant from the first look only:
- uncovered group patches: patches of the chosen group in the quadrant not covered by any first-look box of its window
  (count, count with boxes dilated by 1 patch, fraction);
- **attention residual**: share of the class attention inside the chosen group that falls on those uncovered patches;
- group patches in the quadrant; first-look boxes in the quadrant or in its window (crowding);
- the quadrant's Yes/No (reference only: it is already a paid call).
"Useful" quadrant = it finds ≥ 1 ground-truth object that no first-look box found (IoU 0.5; uses GT, analysis only).

**Endpoints and noise.** With no second look the simulation gives 0.487 (DOTA 20) and 0.671 (P&ID 40), against 0.476
and 0.659 for the real dynamic runs at the same tokens (329 k, 1.22 M). The ~0.01 difference is verification-batch
context: in batched verification a box's confidence depends slightly on the other crops in its batch. So **the
second look's own gain is +0.053 (DOTA 20) and +0.033 (P&ID 40), not +0.064 and +0.045**; part of the measured quad-yn
gain was this noise.

| | DOTA 20 | P&ID 40 |
|---|---|---|
| quadrants that reached Yes/No / detected / useful | 392 / 213 / 55 (14%) | 1,959 / 1,228 / 119 (6%) |
| second-look cost: Yes/No / detection / verification | 189 k / 135 k / 133 k | 973 k / 809 k / 100 k |
| AUC, attention residual | **0.82** | **0.67** |
| AUC, Yes/No of the quadrant (already paid) | 0.75 | 0.62 |
| AUC, uncovered group patches (count, +1 patch) | 0.41, 0.40 | 0.63, 0.64 |
| AUC, first-look boxes in the quadrant | 0.73 | 0.52 |
| AUC, group patches in the quadrant | 0.46 | 0.62 |

mAP50 (image tokens) of the simulated runs:

| | DOTA 20 | P&ID 40 |
|---|---|---|
| no second look | 0.487 (329 k) | 0.671 (1.22 M) |
| all quadrants (quad-yn) | 0.540 (785 k) | 0.704 (3.10 M) |
| attention residual > 0.02 | 0.545 (599 k) | 0.708 (2.56 M) |
| **attention residual > 0.05** (same threshold on both) | **0.562 (487 k)** | **0.691 (1.80 M)** |
| top 10% of quadrants by attention residual | 0.548 (397 k) | 0.665 (1.46 M) |
| random 20% of quadrants (mean of 5) | 0.498 (418 k) | 0.677 (1.60 M) |
| oracle: top 10% by new objects found (uses GT) | 0.574 (430 k) | 0.733 (1.49 M) |
| real full search (not simulated) | 0.434 (437 k) | 0.732 (~3.3 M est.) |

**Findings.**
1. **Few quadrants matter, and the others hurt.** Only 14% (DOTA) and 6% (P&ID) of the second looks find an object the
   first look missed. The oracle that keeps only those beats keeping all of them (DOTA 0.574 vs 0.540, P&ID 0.733 vs
   0.704) at about half the tokens: second looks on useless quadrants add false positives. Gating is about precision as
   much as cost.
2. **The best general signal is the class attention that the first look's boxes did not explain.** It is the top signal
   on both datasets (AUC 0.82 and 0.67). Uncovered group patches without the attention weight do not work on DOTA (AUC
   0.41, below chance): there the group is the whole runway/apron, mostly empty pavement.
3. **One threshold, two outcomes.** With attention residual > 0.05 on both: DOTA 20 gets more than the whole quad-yn
   gain (0.562 vs 0.540) for 35% of its extra tokens; P&ID 40 gets 60% of the gain (0.691 vs 0.704) for 31% of the extra
   tokens. On P&ID the signal ranks the useful quadrants only moderately (AUC 0.67); the oracle shows that knowing them
   would reach the full search's 0.732 at ~45% of its tokens.
4. **On P&ID even the whole second look does not reach the full search** (0.704 vs 0.732). Closing the P&ID gap needs
   either a better predictor of useful quadrants or more views per object than one extra look gives.
5. Caveats: the signals and the thresholds were looked at on the same small subsets (20 and 40 units), so the numbers
   above are optimistic; a gate must be validated on the full sets. Differences below ~0.01 are within the
   verification-batch noise.

### 4.16 Object scale and view agreement (offline, no model calls)

**Recall by object size relative to the window** (object's longer side / longer side of the smallest detection window
that contains it whole; objects seen by exactly one window; full test sets; `results/analysis/rel_size.py`):

| relative size | < 0.02 | 0.02–0.04 | 0.04–0.08 | 0.08–0.16 | ≥ 0.16 |
|---|---|---|---|---|---|
| DOTA full / dynamic | .10 / .21 | .28 / .27 | .54 / .55 | .74 / .75 | .65 / .68 |
| DOTA, windows with ≤ 30 same-class objects (full) | .14–.19 | .55 | .60–.62 | .66–.77 | .65 |
| P&ID full / dynamic | .10 / .09 | .55 / .45 | .73 / .71 | .78 / .73 | .87 / .89 |

- The shape is shared: recall rises with relative size up to ~0.08 of the window side, then levels off. The low DOTA
  values at 0.02–0.08 come from crowded windows (> 60 objects); with ≤ 30 objects DOTA and P&ID are close.
- At the same relative size, one view of the dynamic method is as good as one view of the full search. The P&ID gap is
  the number of views: at 0.04–0.08, objects seen by 2+ windows have recall .88 (full) against .71 for one view.
- **Object scale does not tell where a second look helps.** As a gate for quad-yn (second look where the median
  first-look box is small relative to the window), AUC 0.42 (DOTA 20) and 0.54 (P&ID 40): chance or worse.

**Agreement between views** (quad-yn runs, all quadrants kept; agreement = distinct source regions with a box at IoU ≥
0.5; `results/analysis/gate_sim/agree.py`). Precision of final boxes:

| views agreeing | 1 | 2 | 3+ |
|---|---|---|---|
| DOTA 20 | 0.19 (n = 1,172) | 0.59 (453) | 0.72 (501) |
| P&ID 40 | 0.20 (482) | 0.62 (425) | 0.78 (467) |

Ranking boxes seen by 2+ views before the others (then by verified confidence), simulated mAP50:

| | DOTA 20 conf / agreement | P&ID 40 conf / agreement | tokens DOTA / P&ID |
|---|---|---|---|
| no second look | 0.487 / 0.475 | 0.671 / 0.649 | 329 k / 1.22 M |
| attention residual > 0.05 | 0.562 / 0.562 | 0.691 / 0.667 | 487 k / 1.80 M |
| attention residual > 0.02 | 0.545 / 0.554 | 0.708 / 0.713 | 599 k / 2.56 M |
| all quadrants | 0.540 / 0.558 | 0.704 / 0.718 | 785 k / 3.10 M |

**Findings.**
1. Agreement between views is the same strong signal on both datasets: a box found by one view is right 1 time in 5, by
   two views 3 times in 5.
2. It helps the ranking only when every object gets a second view (all quadrants: +0.018 DOTA, +0.014 P&ID). With a
   gated second look it hurts on P&ID, because correct objects that were not looked at again cannot agree.
3. So on P&ID a second view pays twice (new objects and confirmation), but only when it covers everything, at a cost
   close to the full search (best simulated 0.718 at 3.10 M vs the full search's 0.732 at ~3.3 M). The oracle of 4.15
   (0.733 at 1.49 M) says the views that matter are few; none of the signals tested so far finds them well on P&ID
   (best AUC 0.67).

### 4.17 Masked Yes/No as the second-look gate

**Idea.** The quadrant Yes/No answers "yes" whenever an already-found object is there. After the first look, cover every
box already found in the window (box + 10% per side, filled with the window's median colour) and ask the same Yes/No
question on the window (same prompt, `--score-side` 768): "is there still an object of the class here?". One call per
first-look window.

**Decision criterion, fixed before the run:** adopt it only if it beats the attention residual (4.15) on both subsets
(AUC) and P&ID 40 reaches ~0.72 mAP50 in the simulation with < 60% of the full search's tokens (< ~2.0 M).

**Run.** The quad-yn replays (4.15) with `CACHE_ONLY=1 CACHE_ALLOW=masked_yn MASKED_YN=1`: the only new model calls are
the masked questions (98 on DOTA 20, 491 on P&ID 40; 50 k and 254 k image tokens). Script
`results/analysis/gate_sim/masked.sh`, evaluation `masked_eval.py`, one masked window per unit saved for checking in
`masked/<run>_dets/masked_examples/`.

| | DOTA 20 | P&ID 40 |
|---|---|---|
| masked P(Yes): median / share ≥ 0.5 | 0.15 / 12% | 0.44 / 44% |
| AUC, quadrant level: masked Yes/No vs attention residual | 0.70 vs **0.82** | **0.76** vs 0.67 |
| AUC, window level: masked Yes/No vs attention residual (max) | 0.69 vs **0.81** | **0.76** vs 0.64 |
| masked p ≥ 0.5, quadrant Yes/No kept: mAP50 (tokens) | 0.541 (455 k) | 0.711 (2.40 M) |
| masked p ≥ 0.5, quadrant Yes/No dropped (approx.; mAP is a lower bound) | ≥ 0.541 (~441 k) | ≥ 0.711 (~2.12 M) |
| masked p ≥ 0.7, quadrant Yes/No kept | 0.537 (416 k) | 0.706 (2.11 M) |
| attention residual > 0.05 | **0.562 (487 k)** | 0.691 (1.80 M) |
| no second look / all quadrants | 0.487 (329 k) / 0.540 (785 k) | 0.671 (1.22 M) / 0.704 (3.10 M) |

**Outcome: criterion not met.** The masked question is the best signal so far on P&ID (AUC 0.76) but clearly worse on
DOTA (0.70 vs 0.82): after masking, the model says "no" in most DOTA windows (median 0.15) although a third of them
still hold objects a second look finds. On P&ID it reaches 0.711 at 2.1–2.4 M tokens, short of ~0.72 under 2.0 M. As
decided, the gate stays the attention residual (one rule for both datasets). The two signals are better on different
datasets; combining them was not tested, because any combination would be fitted on these same small subsets.

### 4.18 What the first-look detection leaves out (offline, no model calls)

**Question.** Inside one first-look window, which objects does the detection answer leave out, and why? For every
first-look window of the quad-yn replays (4.15), take the GT objects whole inside the window, the boxes of the window's
own answer and the boxes of its quadrants (same pixel scale, smaller crop). Greedy one-to-one matching at IoU 0.5.
Script `results/analysis/det_fail/examples.py`; figures `results/figures/fig5_detector_misses_{pid,dota}.png`.

| | P&ID 40 | DOTA 20 |
|---|---|---|
| first-look windows / objects whole inside | 491 / 1103 | 98 / 1465 |
| listed by the window's answer | 72% | 58% |
| left out / of those, listed by a quadrant of the same window | 28% / 48% | 42% / 64% |

**The losses are concentrated, not spread evenly.** The aggregate "~30% left out per look" (4.16) hides that:

- **P&ID: the class "general" holds 68% of the left-out objects.** Recall inside the window is 0.38 for general,
  0.81 valve, 0.92 instrumentation, 0.98 arrow. "general" is a catch-all class (its description lists 8 unrelated
  shapes). The model answers 1–2 boxes per window, often on instrumentation bubbles, and the quadrant recovers only 41%
  of what it left out. This is a class-concept problem, not a listing problem. Without "general", the window lists ~87%
  of the objects, and quadrants recover 59–77% of the rest.
- **DOTA: small-vehicle and large-vehicle hold 90% of the left-out objects** (recall 0.38 and 0.59; plane 0.91,
  storage-tank 0.92; bridge 0.00, whose boxes never match at IoU 0.5). Three failure modes:
  1. **Empty answer.** The model answers `[]` in 3 small-vehicle windows with 122, 36 and 34 cars, which is 31% of
     all DOTA left-out objects. Their quadrants list 154 of those 192 cars.
  2. **Output limit.** `--max-tokens 1024` allows ~65 boxes (about 15.6 tokens per box with the grammar). The longest
     answers stop at 58–71 boxes. 9 of 98 windows reach ≥ 55 boxes, for example a window with 99 large vehicles
     answered with 62 boxes. This is a configuration limit, not a model failure. P&ID answers never exceed 16 boxes.
  3. **Under-listing in crowded windows below the limit,** for example 79 large vehicles answered with 29 boxes, 12 of
     them correct.
- **Orientation is not the cause.** P&ID valve recall is 0.87 for tall boxes and 0.93 for wide ones.

### 4.19 Count first, then detect? Count diagnostic (one new question per window)

**Idea (count → detect → "you counted N and listed M, find the missing ones").** List continuation (4.13) failed
because the model judges its own list complete. A separate count could give it an outside target. This only works if
the count carries information the list does not.

**Run.** The quad-yn replays with `CACHE_ONLY=1 CACHE_ALLOW=count_q COUNT_Q=1`. The only new calls are one question
per first-look window, on the same image the detection saw: 'how many objects of class X (that match the description)
are in this image? ... Answer with a single integer only.' Calls: 98 on DOTA 20 (170 k image tokens), 491 on P&ID 40
(844 k image tokens). Script `results/analysis/count_diag/count.sh`, evaluation `count_eval.py`.

**Criterion, fixed before the run:** (a) where the list left objects out, count > list length in ≥ 50% of windows;
(b) where the list is complete, count ≤ list length in ≥ 80%.

| | DOTA 20 | P&ID 40 |
|---|---|---|
| (a) list left objects out: count > list | **23%** of 60 windows | **25%** of 158 |
| (b) list complete: count ≤ list | 89% of 38 | 89% of 324 |
| count within ±1 of GT (centre inside) / list length within ±1 | 48% / 37% | 76% / 75% |
| windows with count > list: left-out objects they hold / summed gap (count − list) | 298 of 612 / 119 | 75 of 311 / 110 |

Per class, (a): P&ID valve 42%, instrumentation 47%, general 13%. DOTA plane 50%, small-vehicle 29%, large-vehicle 15%
(its count averages 10.6 below the GT).

**Outcome: criterion not met on either dataset.** When the list misses objects, the count usually misses them too: the
count reflects the same perception as the list. Upper bound for step 2 (find count − list more objects in windows where
count > list): 119 of 612 left-out objects on DOTA (19%) and 75 of 311 on P&ID (24%), against 64% and 48% that a
quadrant recovers (4.18). On the catch-all class "general" the count is no better than the list (13%).
Not tested: counting inside the same answer before the list, and point-based counting (which amounts to detection).

### 4.20 Masked re-detection as the second look

**Idea.** Cover every first-look box in the window (box + 10% per side, window median colour, as in 4.17) and ask the
detection again: a new conversation, the same prompt, the same resolution (`--view-side`). Fewer objects remain per
answer, and the model does not see its previous list. The cost is one detection per window, against up to 4 Yes/No + 4
detections for the quadrants. Run: the quad-yn replays with `CACHE_ONLY=1 CACHE_ALLOW=masked_det MASKED_DET=1`, script
`results/analysis/masked_det/masked_det.sh`, evaluation `masked_det_eval.py`. New boxes are those whose centre lies
outside the masks; precision counts a new box as correct if it matches (IoU 0.5) a GT object that the window's
first-look boxes had not matched. Quadrant new boxes are those with IoU < 0.5 to every first-look box of the window.

**Criterion, fixed before the run:** recovery of the window's left-out objects ≥ half of the quadrants' (≥ 32% DOTA,
≥ 24% P&ID), and precision of new boxes ≥ that of the quadrants' new boxes.

| | DOTA 20: masked | quadrant | P&ID 40: masked | quadrant |
|---|---|---|---|---|
| left-out objects of the window's answer that the second look lists | **10%** | 64% | 29% | 48% |
| objects no first-look box found that the second look lists | 14% | 62% | 34% | 45% |
| new boxes / their precision | 916 / **0.07** | 1,322 / 0.28 | 654 / **0.14** | 650 / 0.24 |
| image tokens of the second look | 170 k | 323 k | 859 k | 1,782 k |

Per class, objects no first-look box found that the second look lists (masked vs quadrant): DOTA small-vehicle 14% vs
71%, large-vehicle 18% vs 69%; P&ID valve 60% vs 56%, instrumentation 87% vs 87%, general 22% vs 38%.

**Outcome: criterion not met on either dataset.**
- **DOTA: masking does not help.** With the found vehicles covered, the model still does not list the remaining ones
  in the large window. The quadrant (a smaller crop at the same pixel scale) does.
- **P&ID: recovery passes, precision fails.** On valve and instrumentation, the masked window recovers as much as the
  quadrants at less than half the tokens. But its new boxes are mostly wrong (precision 0.14; arrow 147 new boxes, none
  correct). The false positives are not mask artifacts: only 1% (DOTA) and 4% (P&ID) of them overlap a mask by more than
  10% of their area. Asked again, the model fills its answer with other symbols or background.
- Together with 4.13 (continuation) and 4.19 (count): asking again about the same view (same list, a count, or the
  view minus what was found) recovers little on DOTA. What recovers crowded objects is a smaller crop.

### 4.21 Count → detect → "list the missing ones", in one conversation (vs list continuation)

**Setup.** Per first-look window, one conversation: (1) the count question of 4.19 (same image; answer from its cache),
(2) the detection request as text (same wording as `DETECT`, the image is not sent again), (3) only if the list has
fewer boxes than the count: "You counted N objects …, but your list has M. List only the ones that are not in your list
yet …" (one round). Compared, on the same windows, with the plain first answer and with list continuation (4.13,
replayed from its cache with no new call). Script `results/analysis/count_det/count_det.sh`, evaluation
`count_det_eval.py`. Recall over objects whole inside the window; precision over boxes matched to any GT overlapping it.

**Criterion, fixed before the run:** on at least one dataset, window recall +5 points over the plain answer with
precision down ≤ 5 points, and on the other dataset neither falls by more than 2 points.

| window level | DOTA 20 recall | precision | boxes | P&ID 40 recall | precision | boxes |
|---|---|---|---|---|---|---|
| plain first answer | 0.582 | 0.543 | 1,612 | 0.713 | 0.711 | 1,149 |
| + continuation ("others missing?", 4.13) | **0.628** | 0.521 | 1,811 | 0.718 | 0.707 | 1,169 |
| count, then detect | 0.524 | **0.734** | 1,057 | 0.720 | **0.740** | 1,119 |
| count, detect, list the missing | 0.548 | 0.718 | 1,131 | 0.720 | 0.738 | 1,122 |

**Outcome: criterion not met.**
- Counting first makes the model list **fewer, more accurate** boxes. On DOTA, recall falls 5.8 points while precision
  rises 19 points. The model seems to commit to its count, which is usually low, and lists up to it.
- So the "missing" turn almost never fires: in 7 of 98 DOTA windows (74 boxes added) and 2 of 482 P&ID windows (3
  boxes). The list already reaches the count.
- Continuation remains the best "ask again" variant for recall (+4.6 DOTA, +0.5 P&ID), below the 5-point bar.
- Not tested: whether the precision gain of counting first helps the final ranking, which costs 0.12–0.19 mAP (4.11).

### 4.22 Two views + vote: one rule that helps both datasets and both methods (offline, no model calls)

**Observation behind it (4.16).** The precision of a final box depends on how many views found it, and this holds equally on
both datasets: about 0.2 for one view, 0.6 for two, 0.75 for three or more (DOTA / P&ID). A hallucinated box usually comes
from one crop only; a real object tends to be found by every view that contains it. NMS throws this information away. The
earlier rank "boxes seen by 2+ views first" hurt under a gate (P&ID 0.691 → 0.667), because it also demoted boxes that no
second view had looked at.

**Rule (no tuned parameter).** Views = every detection region that was run. For each box: cover = views whose region holds
the box entirely; agree = those views that produced a box with IoU ≥ 0.5 with it (its own view included).
score = verified confidence × agree / cover, then NMS 0.5 as before. A box only one view could see keeps its confidence; a
box that two views could see but only one found is halved. Script `results/analysis/gate_sim/agree_gate.py`; the full
search was replayed from its cache with `DETS_DUMP` (`replay_full.sh`, mAP reproduced: 0.435 / 0.732).

**Criterion, fixed before the run:** the vote works on both if, at the same gate threshold, it beats the plain confidence
ranking on both datasets, and at one threshold both datasets gain ≥ 4 points over no second look. **Met** (thresholds
≤ 0.02).

| mAP50 (image tokens) | DOTA 20 plain | DOTA 20 vote | P&ID 40 plain | P&ID 40 vote |
|---|---|---|---|---|
| full search | 0.435 (437 k) | **0.485** (+5.1) | 0.732 (3.44 M) | **0.763** (+3.1) |
| ours, no second look | 0.487 (329 k) | 0.488 | 0.671 (1.22 M) | 0.698 (+2.7) |
| ours, second look where attention residual > 0.05 | 0.562 (487 k) | 0.555 (−0.7) | 0.691 (1.80 M) | 0.743 (+5.2) |
| ours, attention residual > 0.02 | 0.545 (599 k) | 0.552 (+0.7) | 0.708 (2.56 M) | **0.765** (+5.7) |
| ours, all quad-yn quadrants | 0.540 (785 k) | 0.558 (+1.8) | 0.704 (3.10 M) | 0.759 (+5.5) |

**Findings.**
- **The vote helps both datasets and both methods.** On the full search: +5.1 DOTA, +3.1 P&ID. On ours with every
  quadrant: +1.8 DOTA, +5.5 P&ID. It costs nothing (it only re-scores boxes already produced).
- **Fair comparison (vote on both sides), one rule for both datasets (second look where the residual > 0.02, then vote):**
  P&ID 0.765 vs full 0.763 at 74% of its tokens; DOTA 0.552 vs full 0.485 (+6.7) at 137% of its tokens on these 20
  densest units. At threshold 0.05: DOTA 0.555 at 111%, P&ID 0.743 at 52%. Without second look, ours + vote ties the full
  search + vote on DOTA (0.488 vs 0.485) at 75% of its tokens.
- **Limit: crowded windows.** The vote lowers DOTA small-vehicle (0.584 → 0.541 at 0.05). There, the window view leaves
  cars out because it is crowded, not because the quadrant's boxes are wrong, so disagreement is not evidence of a false
  positive.
- Caveats: small subsets (20 and 40 units); the simulated no-second-look run differs from the real one by ~1 point
  (verification-batch context, 4.15); DOTA cost on the 20 densest units is the worst case and the full-val cost is unknown.

### 4.23 Three more ideas tested offline (all negative), and where the P&ID gap really is

Everything below comes from stored outputs: the full-set `preds.jsonl` and the quad-yn dumps of the subsets. No model
calls. Scripts: `results/analysis/cross_class/` (`cross_class.py`, `fp_oracle.py`) and
`results/analysis/gate_sim/count_gate.py`.

**Which false positives cost AP.** The table gives the AP gain if every FP of one type were removed (oracle, analysis
only, full sets). The types are those of 4.11.

| FP type | P&ID full | P&ID dynamic | DOTA full | DOTA dynamic |
|---|---|---|---|---|
| other class (IoU ≥ 0.5 with an object of another class) | +0.071 | +0.077 | +0.001 | +0.003 |
| background | +0.077 | +0.039 | +0.038 | +0.039 |
| localization (0.1 ≤ IoU < 0.5) | +0.020 | +0.013 | +0.081 | +0.058 |
| duplicate | +0.001 | +0.001 | +0.002 | +0.000 |
| all FPs (oracle order) | +0.194 | +0.151 | +0.157 | +0.121 |

Only background FPs cost about the same on both datasets (~0.04 for ours). Class confusion matters only on P&ID, and
localization mostly on DOTA (rotated-box ground truth, 4.11). The mAP recomputed from `preds.jsonl` is P&ID 0.591 / 0.496
against 0.589 / 0.492 in `metrics.json`. The difference comes from resumed runs repeating lines; the last line is kept.

1. **Cross-class arbitration (negative).**
   - Rule, fixed before the run: for each box, take the highest confidence among each other class's boxes at
     IoU ≥ 0.5 in the same image. Scale the confidences claimed for one object so that they sum to at most 1:
     s / max(1, s + Σ s′).
   - Reference: hard cross-class NMS.

   | mAP50 | plain | projected (hard NMS) |
   |---|---|---|
   | P&ID full | 0.591 | 0.571 (0.562) |
   | P&ID dynamic | 0.496 | 0.482 (0.459) |
   | DOTA full | 0.329 | 0.329 (0.319) |
   | DOTA dynamic | 0.345 | 0.347 (0.332) |

   - On P&ID, 49% (full) and 33% (dynamic) of boxes are also claimed by another class. "General" gains (+0.076 full),
     but tank (−0.144) and pump lose.
   - Cause: the one-vs-rest verifier says Yes to several classes on the same symbol and does not prefer the right one,
     so its confidences cannot arbitrate between classes.
   - The rule's premise holds: only 0.2% (P&ID) and 0.03% (DOTA) of GT objects coincide with an object of another
     class. On DOTA, class confusion costs almost nothing.
2. **Second-look gate in object units (negative).**
   - Rule: divide the attention residual by the attention per object already found (class attention on the group
     patches covered by the unit's first-look boxes, divided by the number of those boxes). The result estimates how
     many objects the quadrant is missing; a second look runs if it is ≥ 1.
   - The estimate is far too high: median 7.1 per quadrant on DOTA 20 and 4.7 on P&ID 40. Background attention inside
     the group dominates it.
   - As a result, 73% and 87% of quadrants pass. The gate costs almost as much as looking at every quadrant: 697 k vs
     785 k tokens on DOTA 20, 2.95 M vs 3.10 M on P&ID 40.
   - It also ranks useful quadrants worse on DOTA (AUC 0.62 vs 0.82); on P&ID it is slightly better (0.73 vs 0.67).
3. **Dropping the quadrant Yes/No (small saving, not pursued).**
   - The quadrant Yes/No accepts 54% (DOTA 20) and 63% (P&ID 40) of quadrants, and it costs as many image tokens as a
     detection.
   - Estimated tokens without it, at residual > 0.05: DOTA 472 k vs 487 k (108% vs 112% of the full search), P&ID
     1.61 M vs 1.80 M (47% vs 52%). On DOTA, the extra verifications of crowded quadrants (12.7 boxes each) cancel most
     of the saving.
   - The quality of the detections it would add cannot be known offline.

**Where the P&ID full-set gap is.** mAP averages the classes, and three of the seven P&ID classes are rare. The table
gives AP50 per class for the full search and for ours. The last column is each class's share of the 0.095 mAP gap
(AP difference / 7).

| class | objects | full | dynamic | share of gap |
|---|---|---|---|---|
| pump | 73 | 0.719 | 0.555 | 0.024 |
| inlet/outlet | 13 | 0.171 | 0.013 | 0.023 |
| general | 4,269 | 0.428 | 0.283 | 0.021 |
| valve | 5,817 | 0.817 | 0.745 | 0.010 |
| tank | 128 | 0.629 | 0.569 | 0.009 |
| instrumentation | 2,584 | 0.939 | 0.902 | 0.005 |
| arrow | 486 | 0.435 | 0.405 | 0.004 |

- **Pump, tank and inlet/outlet hold 214 objects (1.6% of all) but account for 0.056 of the 0.095 gap (59%).** Pump
  and inlet/outlet alone (86 objects) account for 0.047.
- **They are lost at selection, not at detection.**
  - inlet/outlet: the full search finds 7 of 13, ours finds 1; 10 of the 13 lie outside every candidate window.
  - pump: ours loses 6 objects to selection and 6 to the window Yes/No (full search 64 of 73 found, ours 58).
  - tank: ours loses 12 objects to the window Yes/No.
- The four large classes (98.4% of objects) account for 0.040 of the gap. "General" is the main one (det_miss 56% vs
  32%).
- **The P&ID 40 subset contains only the four large classes** (10 units each). The subset experiments (4.12–4.22)
  therefore cannot show the rare-class part of the gap, and second look + vote do not address it.
- DOTA, for reference: ours ends with no prediction on 77 units (the full search on 22). They hold 827 objects (3.1%),
  mostly small-vehicle (566) and large-vehicle (140).

### 4.24 Dropping the window Yes/No (DOTA 20, P&ID 40, V*)

**Why.** The window Yes/No is asked on the window shrunk to 768 px (`--score-side`), half of the detector's 1,536 px, so
small objects vanish at that scale.
- On V* the objects have a median side of 44 px, in photos of ~2,250 px.
  - The dynamic run loses 64 of 245 objects there: the window held the object and the Yes/No answered p < 0.1.
  - Selection loses only 16 (outside every candidate window).
  - The full search never asks a question on these images: its depth-1 quadrants are already leaves, so it detects
    directly.
- On the full sets (dynamic runs, logged window questions):

| | DOTA val | P&ID test | V* |
|---|---|---|---|
| windows the Yes/No rejects | 51% | 24% | 65% |
| rejected windows holding an object | 284 | 86 | 70 |
| objects lost only by it (stage "yesno", 4.11) | 1.5% | 0.5% (tank 12, pump 6) | 26% |
| image tokens of the window Yes/No | 2.63 M | 3.66 M | 0.18 M |
| image tokens to detect the rejected windows instead | 4.23 M | 1.84 M | 0.27 M |

**Change.** Run without the window Yes/No (`--bg-yesno` off). Every candidate window is detected, and the detector's
empty answer acts as the gate. Nothing else changes. Groups, maps, mosaics and the detections of windows the Yes/No had
accepted come from the dynamic runs' caches. Script: `results/cost/run_noyn.sh`; summary:
`results/cost/noyn_summary.py`.

mAP50 (image tokens):

| | DOTA 20 | P&ID 40 | V* (localization) |
|---|---|---|---|
| full search | 0.434 (437 k) | 0.732 (3.44 M) | 0.633 (1.33 M) |
| dynamic | 0.476 (329 k) | 0.659 (1.22 M) | 0.496 (0.73 M) |
| **dynamic, no window Yes/No** | **0.475 (331 k)** | **0.657 (1.11 M)** | **0.637 (1.00 M)** |

V*:
- Best box correct: 124 → 160 of 245 (full search: 160).
- Units with no box at all: 83 → 27 (full search: 20).

**Findings.**
- **Dense subsets: same quality.** The differences on DOTA 20 and P&ID 40 are within the ~0.01 verification-batch
  noise.
- **Cost:** the same on DOTA 20, and 9% lower on P&ID 40.
- **V\*:** the change closes the gap to the full search (0.637 vs 0.633) at 75% of its tokens.
- It removes a step and adds no parameter.

**Caveats.**
- DOTA 20 and P&ID 40 had only 3 rejected windows that held an object. They test the cost and the false-positive side,
  not the recall side.
- The full sets are measured below.
- V* VQA accuracy is measured below.
- On V* the mosaic is 29% of the tokens; see the accounting fix in §5.

**V\* multiple-choice answers** (191 questions; `vstar_eval.py answer`: the whole photo plus a crop around the top box of
each object; script `results/vstar/run_answers.sh`):

| boxes from | attributes (115) | relative position (76) | overall | questions with a crop |
|---|---|---|---|---|
| none (whole photo only) | 86.1% | 81.6% | 84.3% | 0 |
| GT boxes (ceiling) | 94.8% | 93.4% | 94.2% | 191 |
| full search, batched verification | 92.2% | 93.4% | 92.7% | 175 |
| dynamic | 87.8% | 90.8% | 89.0% | 135 |
| **dynamic, no window Yes/No** | **88.7%** | **93.4%** | **90.6%** | **174** |

- Change 1 raises V* accuracy from 89.0% to 90.6% (+3 questions) and gives a crop on almost as many questions as the full
  search (174 vs 175).
- It is 2.1 points (4 questions) below the full search, all on attributes. The two runs disagree on 12 questions
  (8 vs 4), which is not significant (exact McNemar p ≈ 0.39).

**Full sets (DOTA val, 1,057 units; P&ID test, 641 units).**
- Same commands as the full-set dynamic runs, minus `--bg-yesno`, with caches from them.
- Script: `results/fullset/run_noyn.sh`.
- Same-unit partial check while running: `results/fullset/partial_map.py`. It reproduces the logged mAPs.
- The full-search DOTA reference is the replay with confidences (`results/analysis/dota_full_replay`).
- Mosaic tokens of the dynamic rows are recounted at 32 px (§5).

| | DOTA mAP50 | DOTA image tokens | P&ID mAP50 | P&ID image tokens |
|---|---|---|---|---|
| full search | 0.329 | 14.30 M | 0.589 | 48.06 M |
| dynamic | 0.345 | 10.11 M | 0.492 | 16.30 M |
| **dynamic, no window Yes/No** | **0.345** | **12.91 M** | **0.510** | **15.59 M** |

| | TP (DOTA) | predictions (DOTA) | TP (P&ID) | predictions (P&ID) |
|---|---|---|---|---|
| full search | 13,047 | 33,089 | 11,032 | 20,282 |
| dynamic | 11,530 | 26,379 | 9,307 | 13,741 |
| dynamic, no window Yes/No | 11,764 | 32,057 | 9,413 | 14,577 |

- **P&ID: better and cheaper** (+0.018 mAP, −4% tokens).
  - Most of the gain is pump: 0.531 → 0.621 (+0.013 of mAP).
  - AP of the other classes: general +0.010, arrow +0.007, inlet/outlet +0.006, valve +0.005.
- **DOTA: same mAP, +28% tokens.** Still −10% against the full search.
  - The 3,149 windows the Yes/No used to reject are mostly empty. Detecting them adds 234 TP (+2%) and 5,678
    predictions (+22%).
  - Per class, the changes cancel out: ground-track-field +0.063, baseball-diamond −0.045, the rest within ±0.015.
- **Across the three sets, against the full search:**
  - with the Yes/No: DOTA 0.345 at 71% of the tokens; P&ID 0.492 at 34%; V* 0.496 at 55%;
  - without it: DOTA 0.345 at 90%; P&ID 0.510 at 32%; V* 0.637 at 75%.
  - Only the version without it meets "quality ≥ full search at lower cost" on V*, the sparse set. Neither version
    meets it on P&ID.
- Wall times are not comparable: both runs reused caches and ran at the same time.

**Rare P&ID classes (recall side).** All 104 test units of pump, tank and inlet/outlet. The full search and the dynamic
rows are cache-only replays restricted to these units, so their token counts cover the same units. Script:
`results/cost/run_rare.sh`.

| AP50 | pump (73) | tank (128) | inlet/outlet (13) | mean | image tokens |
|---|---|---|---|---|---|
| full search | 0.707 | 0.627 | 0.171 | 0.502 | 2.39 M |
| dynamic | 0.531 | 0.565 | 0.013 | 0.370 | 1.34 M |
| dynamic, no window Yes/No | 0.607 | 0.573 | 0.019 | 0.400 | 1.97 M |

- **Recall is recovered.** Objects found, measured on pump and tank units: pump 58 → 65 (full search 64); tank, on the
  111 objects of the units finished first, 87 → 92 (full search 90).
- **AP rises less than recall.** Mean AP +0.030. Detecting the windows the Yes/No used to reject adds many boxes (pump
  137 → 240), and the verifier ranks some of them high.
- **Cost:** +47% on these units (1.34 M → 1.97 M, 82% of the full search). On rare classes the Yes/No rejected 61% of
  windows, so it did pay for itself here. On the whole P&ID test it costs more than it saves (table above).
- **What remains of the rare-class gap:**
  - inlet/outlet (0.019 vs 0.171) is lost at selection;
  - pump's gap (0.607 vs 0.707) is now ranking, not recall.
- **Checked per number of views** (`results/analysis/rare_views.py`).
  - Each object counts when it lies whole inside ≥ 1 detection window. Recall uses the AP matching.

  | | pump, seen by 1 window | tank, seen by 1 window | pump recall / AP | tank recall / AP |
  |---|---|---|---|---|
  | full search | 27/31 | 36/45 | 0.88 / 0.707 | 0.84 / 0.627 |
  | dynamic, no window Yes/No | 47/50 | 87/98 | 0.89 / 0.607 | 0.85 / 0.573 |

  - For pump and tank, one dynamic view finds as much as one full-search view, and total recall is the same.
  - The AP gap is the ranking of the extra boxes (pump 240 vs 177 predictions, tank 386 vs 255).
  - inlet/outlet has 13 objects in 3 images. 10 are never whole inside a dynamic window (full search: all 13). That is
    too few to diagnose further.

### 4.25 Why objects are lost at selection, and a rule with no new parameter (offline, no model calls)

**Question.** Some objects lie outside every candidate window ("not_sel", 4.11). Is that the group choice or the window
building, and what would bring them back on every dataset?

**Method.**
- Cache-only replays of the dynamic runs dump, per unit:
  - the DINO groups;
  - the class attention on the group grid;
  - the chosen group;
  - the GT.
  The dumps stop before any window call. Scripts: `results/analysis/selection/dump.sh` (V*, rare P&ID) and
  `dump_full.sh` (DOTA val, P&ID test).
- The mosaic probabilities come from the replay logs.
- An object is selection-lost when its centre lies outside every candidate window logged in `bg_pyes.jsonl`.
- Its group is the majority DINO label under its box.
- Analysis: `results/analysis/selection/analyze.py`, which writes `selection_<set>.json`.

| | DOTA val | P&ID test | V* |
|---|---|---|---|
| selection-lost objects | 264 of 26,944 (1.0%), 60 units | 185 of 13,370 (1.4%), 50 units | 16 of 245 (6.5%) |
| ... whose group was chosen | 0 | 0 | 0 |
| ... whose group is the attention's top group | 117 (44%) | 83 (45%) | 8 (50%) |
| mosaic P of their group (median) | 0.01 | 0.00 | 0.07 |
| ... in none of the 4 mosaic tiles of their group | 178 (67%) | 151 (82%) | 6 (38%) |

The rare P&ID classes are part of the P&ID column:
- inlet/outlet: 10 objects;
- pump: 6 objects.
They come from only 3 images (OPEN100_1, _6, _7).

**What happens.**
- **Window building loses nothing.** Every selection loss is a group-choice loss.
- **The mosaic has a blind spot.**
  - The mosaic shows each group as 4 tiles of 224 px around the group's 4 hottest patches.
  - Most lost objects are in none of those tiles. The mosaic judged other parts of their group, so its P ≈ 0 is not
    evidence against them.
  - The combo score multiplies P by attention, so a P near 0 vetoes the attention's choice, even when the attention,
    which sees the whole image, ranked the group first.
- **Mosaic uncertainty is not a usable trigger across datasets.**
  - On P&ID the top-1 P is below 0.9 in 82% of the units where nothing was lost (median 0.41).
  - So "add groups until the mosaic mass reaches 0.9" would select 80% of the P&ID image.
  - On V* and DOTA the same trigger is cheap.

**Candidate rules.** Each cell gives:
- the number of selection-lost objects whose group enters the selection;
- the share of units where the rule adds a group;
- the mean share of the image covered by the selected groups, before → after.

The area is a cost proxy only: the windows are packed around the selected groups.

| rule | DOTA val | P&ID test | V* |
|---|---|---|---|
| **union: combo choice + attention's top group (no parameter)** | **117/264, 32%, 0.12 → 0.16** | **83/185, 12%, 0.10 → 0.11** | **8/16, 29%, 0.10 → 0.13** |
| top-2 by combo | 90, 100%, 0.12 → 0.28 | 93, 100%, 0.10 → 0.23 | 10, 100%, 0.10 → 0.26 |
| add by combo until mosaic mass ≥ 0.9 | 66, 31%, 0.12 → 0.23 | 184, 82%, 0.10 → 0.80 | 13, 30%, 0.10 → 0.18 |
| combo ≥ 0.1 × best | 79, 20%, 0.12 → 0.16 | 73, 23%, 0.10 → 0.14 | 12, 23%, 0.10 → 0.15 |
| mosaic P ≥ 0.05 | 54, 31%, 0.12 → 0.19 | 17, 22%, 0.10 → 0.13 | 10, 31%, 0.10 → 0.18 |
| attention top-2 | 152, 100%, 0.12 → 0.26 | 152, 100%, 0.10 → 0.22 | 11, 100%, 0.10 → 0.22 |

**Proposal: the union.**
- When the mosaic×attention choice and the attention's own top group disagree, take both.
- It brings back about half of the selection losses on all three datasets (44%, 45%, 50%).
- It adds a group only when the two signals disagree, and it has no threshold.
- Selected area grows by +29% (DOTA), +11% (P&ID) and +25% (V*) in relative terms.
- The ratio rule (combo ≥ 0.1 × best) is close, but it needs a threshold.
- On the rare P&ID classes the union recovers pump 3/6 and inlet/outlet 3/10.

**Caveats.**
- Group area is a proxy: tokens, false positives and AP were not measured.
- A group entering the selection does not make its object found. Detection and, if kept, the window Yes/No still apply.
- On DOTA and P&ID, selection losses are 1.0–1.4% of the objects, so the mAP effect there should be small. The
  subsets have few of them: DOTA 20 has 9 (the union reaches all 9), P&ID 40 has 4 (the union reaches 3).
- The effect should matter on V* (6.5% of objects) and on rare classes, but the rare-class evidence is 3 images.

**End-to-end test (negative).**
- Setup: `--bg-union-attn` on top of change 1 (no window Yes/No), on the same sets as 4.24.
- Caches come from the no-Yes/No runs, so only units where the union fires change. Checked: 2/20, 7/40, 51/245 and
  8/104 units changed. All of them are union units except one on P&ID 40 and one on V*.
- Script: `results/cost/run_union.sh`; summary: `results/cost/noyn_summary.py`; per-unit diff:
  `results/analysis/selection/union_units.py`.
- Tokens are detection + verification. The mosaic is the same call in both runs, but the no-Yes/No rows of DOTA 20,
  P&ID 40 and V* were counted before the §5 accounting fix.

| | DOTA 20 | P&ID 40 | V* (localization) | rare P&ID (mean AP50) |
|---|---|---|---|---|
| no window Yes/No | 0.475 (308 k) | 0.657 (1.06 M) | 0.637 (716 k) | 0.400 (1.87 M) |
| + group union | 0.450 (306 k) | 0.651 (1.04 M) | 0.621 (759 k) | 0.405 (1.88 M) |
| units where the union fires | 5/20 | 6/40 | 71/245 | 8/104 |

- **The recovered groups rarely turn into found objects.**
  - V*: none of the 7 lost objects that the union brought into the selection was found. Best box correct: 160 → 158.
  - Rare P&ID:
    - pump: +2 TP (OPEN100_1), AP 0.607 → 0.631;
    - inlet/outlet: the share of objects inside a window rises from 23% to 62%, but TP stays at 1/13 and AP goes from
      0.019 to 0.010. The full search finds 7/13.
- **Adding a group also re-packs the windows of the group already chosen.** Objects that were already covered are then
  seen in different windows, and the detections change:
  - DOTA ship, image 0432: TP 14 → 12;
  - P&ID general, image 465: TP 9 → 5.
  The extra area also adds false positives: DOTA small-vehicle, image 0118, 27 → 62 predictions for +6 TP.
- **By number of objects per unit** (same dumps; recall from the full-set runs, AP matching, with the window Yes/No):

  | objects per unit | 1 | 2–5 | 6–20 | 21+ |
  |---|---|---|---|---|
  | lost at selection: DOTA / P&ID / V* | 3.6% / 0% / 6.5% | 2.0% / 2.6% | 2.9% / 2.2% | 0.6% / 1.2% |
  | recall, full search → dynamic, DOTA | 0.66 → 0.59 | 0.56 → 0.56 | 0.57 → 0.57 | 0.47 → 0.40 |
  | recall, full search → dynamic, P&ID | 0.87 → 0.87 | 0.81 → 0.82 | 0.90 → 0.84 | 0.82 → 0.67 |
  | boxes per GT object, full search / dynamic, DOTA | 8.0 / 6.7 | 2.2 / 2.1 | 2.5 / 2.0 | 0.9 / 0.7 |

  - The DINO groups do not fail on sparse units. Selection loses a few percent more objects there, but end-to-end recall
    with 1–20 objects is equal to the full search, except DOTA single-object units (−0.07).
  - The dynamic method's recall gap is in the dense units (21+ objects).
  - Sparse units have a precision problem in both methods: 6–8 boxes per GT object.
- **Verdict:** the union is not kept. Selection loses only 1–1.4% of objects on the dense sets. On V* and on rare
  classes, what follows selection (detecting the object inside the window) is the binding step, not the group
  choice. The flag stays in the code, off by default.

### 4.26 V* with a small model: Qwen2.5-VL-3B for everything

**Why.** Training-free zoom methods (ViCrop, HiDe) report V* with Qwen2.5-VL-3B. Their reported numbers, overall
(attributes / spatial):
- model alone: 73.3 (80.9 / 61.8);
- ViCrop: 75.4;
- HiDe: 80.1 (85.2 / 72.4).

**Setup.** The 3B does every step; nothing comes from the 27B.
- Serving: vLLM on GPU 1, port 8002 (`results/vstar_q25vl3b/vllm_8002_cmd.sh`).
- Targets: the 3B extracts the objects from each question (`VSTAR_OUT=... vstar_eval.py prep`). It is worse at this
  than the 27B: the object count differs from the annotation on 44 questions (27B: 23), and it gives 225 search units
  instead of 245.
- Attention maps: the 3B's own 3 localization heads, chosen on RF20-VL with the same script and units as for the 27B
  (`rf20_heads.py --model Qwen/Qwen2.5-VL-3B-Instruct`). The heads are (13,3), (4,5), (5,15), with AUROC 0.72
  (27B: 0.77).
- Detection: `--coords abs --det-prompt qwen25`. The model gets pixel coordinates and its own documented grounding
  prompt (free JSON with `bbox_2d`). With the pipeline's prompt and box grammar, the 3B mostly answers `[]`: on 30 V*
  objects (whole photo) it finds 4 against 18 with the native prompt; adding the class description gives 16.
- Everything else is the 27B configuration. Image tokens are counted at 28 px.
- Scripts: `results/vstar_q25vl3b/run_search.sh`, `run_all.sh`.

| boxes for the answer crop | attributes (115) | spatial (76) | overall | best box correct | image tokens (search) |
|---|---|---|---|---|---|
| none (whole photo only) | 73.0 | 56.6 | 66.5 | — | — |
| GT boxes (ceiling of this answer protocol) | 87.8 | 63.2 | 78.0 | — | — |
| full search | 77.4 | 55.3 | 68.6 | 71/225 | 1.55 M |
| **dynamic, no window Yes/No** | **80.0** | **57.9** | **71.2** | **95/225** | **1.17 M** |

**Findings.**
- **With the 3B, the dynamic method beats the full search** on every measure:
  - accuracy: +2.6 points;
  - localization: best box correct 95 vs 71, mAP50 0.498 vs 0.424;
  - tokens: −25%.
- **It gains +4.7 points over the model alone,** against +2.1 for ViCrop and +6.8 for HiDe, each over its own baseline.
- **The absolute numbers are not comparable with the HiDe table.**
  - Our model-alone baseline is 66.5, against the reported 73.3. Our protocol sends the whole photo at a 2,048 px long
    side, with our prompt, and asks for one letter.
  - With perfect (GT) boxes, our protocol reaches only 78.0, below HiDe's 80.1. Its spatial score with GT boxes is 63.2,
    against 72.4 for HiDe.
  - So for a small model, the answer step (whole photo + one crop as a second image) limits the score, not the search.

**Same answer protocol as the HiDe code** (`VSTAR_PROTOCOL=hide` in `vstar_eval.py`; script
`results/vstar_q25vl3b/run_answers_hide.sh`). Read from Tennine2077/HiDe, `Hide/Qwen2.5/inference.py` and
`Vstar_Metric.py`:
- images at their own resolution (the Qwen processor's pixel limits, max 16384 × 28 × 28);
- content = original image + crop image(s) + question with options + "Answer with the option's letter from the given
  choices directly.", with no other text;
- an answer counts only if it is exactly the letter.

Here our crop is the union of the top boxes, at original resolution. The searches are the same runs as above, with no
new search calls.

| V*, Qwen2.5-VL-3B | attributes | spatial | overall |
|---|---|---|---|
| model alone, ours under this protocol | 81.7 | 63.2 | 74.3 |
| model alone, as reported in the HiDe table | 80.9 | 61.8 | 73.3 |
| ViCrop (reported) | 81.7 | 65.8 | 75.4 |
| HiDe (reported) | 85.2 | 72.4 | 80.1 |
| full search (ours) | 81.7 | 64.5 | 74.9 |
| dynamic, with the window Yes/No (ours) | 84.3 | 67.1 | 77.5 |
| **dynamic, no window Yes/No (ours)** | **87.8** | **65.8** | **79.1** |
| GT boxes (ceiling of this protocol) | 93.0 | 71.1 | 84.3 |

- **The protocol is reproduced:** the model alone gives 74.3, against 73.3 reported (+1 point, i.e. 2 questions).
- **Ours vs HiDe:** 79.1 vs 80.1, a difference of 2 questions of 191.
  - On attributes ours is better: 87.8 vs 85.2.
  - On spatial it is worse: 65.8 vs 72.4.
- **Ours vs the others:** +3.7 over ViCrop, and +4.8 over the model alone (HiDe: +5.8 over our reproduced baseline).
- **Ours vs the full search:** 79.1 vs 74.9, at 75% of its search tokens.
- **With the window Yes/No (3B), the result is 77.5.**
  - The run is `results/vstar_q25vl3b/dinamico`, cache from the no-Yes/No run; under our own protocol it scores 68.6.
  - The top box is right as often as without the Yes/No (97 vs 95 of 225), at fewer tokens (0.92 M vs 1.17 M).
  - But 58 units end with no box, so only 138 of 191 questions get a crop (182 without the Yes/No).
- **The spatial gap is the answer format, not the search.** With perfect GT boxes, one union crop gives only 71.1 on
  spatial, below HiDe's 72.4. HiDe's layout-preserving image (LPD: target regions packed with their relative layout) is
  built for exactly these questions.
- **The search is not worse on spatial questions.** With the dynamic method (3B), the top box is right for 45% of the
  spatial-question objects and 39% of the attribute-question objects.
  - Under this protocol, crops help spatial questions less even when they are perfect. GT boxes add +7.9 over the model
    alone on spatial against +11.3 on attributes; ours adds +2.6 and +6.1.
  - The answer crop is small for both question types: median 8% of the image, mostly the 512 px minimum side.

**HiDe's layout-preserving image on our boxes (inconclusive).** `VSTAR_CROP=lpd` in `vstar_eval.py`, script
`results/vstar_q25vl3b/run_answers_lpd.sh`, HiDe protocol.
- Method, following Tennine2077/HiDe `Get_box.py`:
  - each object gets its own region, the same crop as before around its box;
  - overlapping regions are merged;
  - every band of rows or columns crossed by no region is removed;
  - the regions are pasted in their relative order on a white canvas.
- With one region the image is identical to the union crop. With two or more it differs: 54 questions with GT boxes,
  39 with ours.

| V*, Qwen2.5-VL-3B, HiDe protocol | attributes | spatial | overall |
|---|---|---|---|
| GT boxes, union crop → LPD | 93.0 → 93.0 | 71.1 → 67.1 | 84.3 → 82.7 |
| dynamic, no window Yes/No, union → LPD | 87.8 → 87.8 | 65.8 → 69.7 | 79.1 → 80.6 |
| dynamic, with the window Yes/No, union → LPD | 84.3 → 84.3 | 67.1 → 68.4 | 77.5 → 78.0 |
| full search, union → LPD | 81.7 → 81.7 | 64.5 → 64.5 | 74.9 → 74.9 |

- Questions with an identical image gave identical answers in both runs, so the changes are not run-to-run noise.
- The direction is not consistent:
  - with our boxes, 4 questions gained and 1 lost (80.6, above HiDe's reported 80.1);
  - with GT boxes, 3 gained and 6 lost.
- Neither difference is significant (sign test p ≈ 0.4–0.5).
- The compaction alone does not reproduce HiDe's spatial advantage. HiDe's regions come from attention maps, not
  object boxes, and may carry more context. Not kept.

### 4.27 V* with Qwen2.5-VL-7B for everything (HiDe answer protocol)

**Setup.** Same as 4.26, with the 7B. Scripts: `results/vstar_q25vl7b/` (`vllm_8003_cmd.sh`, `run_search.sh`,
`run_all.sh`).
- The weights are on the local disk, because home has 19 GB free:
  `/tmp/claude-8651/s/568478372195/scratchpad/models/Qwen2.5-VL-7B-Instruct`. They can be downloaded again.
- Heads chosen on RF20-VL: (4,8), (8,27), (15,15), AUROC ~0.72.
- Targets extracted by the 7B: the names match the annotation on 135 of 191 questions (3B 115, 27B 161). This gives
  226 search units.
- Native grounding prompt checked again on 30 objects: 19 found, against 16 with the pipeline prompt.

| V*, Qwen2.5-VL-7B | attributes | spatial | overall | best box correct | search image tokens |
|---|---|---|---|---|---|
| model alone, ours under this protocol | 80.9 | 76.3 | 79.1 | — | — |
| model alone (reported in the HiDe table) | 80.9 | 76.3 | 79.1 | — | — |
| ViCrop (reported) | 89.6 | 71.1 | 82.2 | — | — |
| DeepEyes (reported, RL-trained) | 91.3 | 88.2 | 90.1 | — | — |
| HiDe (reported) | 94.8 | 88.2 | 92.1 | — | — |
| full search (ours) | 87.0 | 76.3 | 82.7 | 85/226 | 1.57 M |
| dynamic, with the window Yes/No (ours) | 86.1 | 84.2 | 85.3 | 89/226 | 0.87 M |
| **dynamic, no window Yes/No (ours)** | **87.0** | **82.9** | **85.3** | **101/226** | **1.17 M** |
| GT boxes (ceiling of this protocol) | 97.4 | 92.1 | 95.3 | — | — |

- **The baseline matches the reported one exactly:** 79.1 overall, 80.9 attributes, 76.3 spatial.
- **Ours vs the others:**
  - +6.2 over the model alone (HiDe +13.0);
  - +3.1 over ViCrop;
  - +2.6 over the full search;
  - −6.8 under HiDe.
- **The two dynamic variants tie at 85.3.** The window Yes/No saves 26% of the search tokens.
- **Where the 10 points to the GT ceiling go** (dynamic, no window Yes/No):
  - all GT objects inside the answer crop: 134 questions, 92.5% correct (GT crop 94.8%);
  - some GT object outside it: 39 questions, 61.5% (GT crop 97.4%);
  - no crop: 18 questions, 83.3% (GT crop 94.4%).
  - So about 14 of the ~19 lost questions are crops that miss the target.
- **Of those 39 misses:**
  - in 22 the target lies under a lower-ranked box, so the top-box ranking failed;
  - in 17 no box touches it;
  - in 9 of the 39, the 7B's object names differ from the annotation.
- So, as for pump on P&ID (4.24), **ranking is the main remaining loss**, ahead of detection.
- HiDe answers from attention regions, without picking one box per object.

### 4.28 Why the verification ranks a wrong box first (offline, no model calls)

Question: in V* (few objects) and in P&ID (many), the right box is often found but ranked below a wrong one (4.24,
4.27). Is there one cause common to both? The box confidence is the P(Y) of the batched verification (8 crops per call,
one Y/N letter each); both the V* answer crop and the AP order boxes by it. Scripts: `results/analysis/ranking/`
(`ranking.py`, `paired.py`, `views_conf.py`, `pair_noise.py`, `batch_context.py`).

**1. Not ties or saturation.** No case where the wrong top box and the right box share the same confidence, and none
with both ≥ 0.99.

**2. V*: the verifier scores the right object low.** Units where the top box is wrong but a lower box is right:

| V*, dynamic without window Yes/No | 27B | 7B | 3B | 7B full search |
|---|---|---|---|---|
| top box right | 160 | 101 | 95 | 85 |
| top wrong, a lower box right | 4 | 22 | 44 | 49 |
| no right box / no box | 54 / 27 | 103 / 0 | 86 / 0 | 92 / 0 |
| confidence of the wrong top box (median) | 0.90 | 0.83 | 0.59 | 0.80 |
| confidence of the right box (median); share < 0.5 | 0.42; 3/4 | 0.35; 17/22 | 0.17; 42/44 | 0.44; 26/49 |
| wrong top box lies elsewhere (no overlap with any annotated object) | 1/4 | 18/22 | 40/44 | 37/49 |

- Looking at the 22 cases of the 7B: the wrong top box is usually plainly another thing (a red sign for "clock", lettering
  for "fire hydrant", a bush for "green statue", a façade for "pillar box"). The right box is plainly the object and still
  gets a low score (fire hydrant 0.09, telephone booth 0.25, pillar box 0.35). So this is not query ambiguity; the small
  models' verification fails. With the 27B it almost never happens (4 units); the 27B's V* loss is "no right box".
- The full search does not rank better on V* (85 vs 101 top-right with the 7B): its extra views add wrong boxes too.

**3. P&ID: same object, same box fit, lower confidence in the dynamic.** GT objects found by both full-set runs:

| P&ID test, same objects | objects | confidence dynamic / full (median) | IoU with GT dynamic / full | right boxes < 0.5, dynamic / full |
|---|---|---|---|---|
| all classes | 8,930 | 0.755 / 0.893 | 0.821 / 0.824 | 26% / 18% |
| valve | 4,559 | 0.706 / 0.867 | 0.812 / 0.819 | — |
| pump | 57 | 0.469 / 0.500 | 0.926 / 0.935 | 52% / 47% |

1,525 of these objects are < 0.5 in the dynamic and ≥ 0.5 in the full search; 615 the other way round.

**4. Why: the full search verifies each object several times and keeps the max.** Pre-NMS boxes of the full search
(`DETS_DUMP` replays of 4.22):

| full search, pre-NMS | P&ID 40 | DOTA 20 |
|---|---|---|
| objects verified ≥ 2 times | 571 of 829 | 223 of 1,030 |
| of those, one verification < 0.5 and another ≥ 0.5 | 40% | 29% |
| found objects < 0.5: max over views / one random view | 15% / 27% | 38% / 41% |
| mAP50 with the kept box scored by the max (real) | 0.732 | 0.435 |
| ... by one random view | 0.694 | 0.439 |
| ... by the mean of the views | 0.688 | 0.438 |

- On P&ID, scoring by one view takes the full search from 0.732 to 0.694, and its share of right boxes < 0.5 (27%)
  becomes that of the dynamic (26%). That is about half of the P&ID 40 gap (0.732 vs 0.66–0.67).
- On DOTA, the max over views does not help (0.435 vs 0.439).
- The mean is no better than one view. So the max helps because objects found by more windows get a higher max: it acts
  as a hidden vote, the effect measured directly in 4.16/4.22. It is not noise averaging.

**5. One verification call is noisy, and the noise is not the crop.** Two boxes on the same object, verified in different
batches:

| box IoU between the two | P&ID 40: \|Δconf\| median; one < 0.5, other ≥ 0.5 | DOTA 20 |
|---|---|---|
| 0.95–1.00 (same crop) | 0.15; 19% (426 pairs) | 0.08; 11% (123 pairs) |
| 0.85–0.95 | 0.17; 23% | 0.09; 14% |
| 0.50–0.70 | 0.18; 29% | 0.18; 29% |

- The difference does not follow whether the batch-mates are real objects or false boxes (correlation −0.04 / +0.00).
- It partly follows the batch-mates' mean confidence (+0.10 P&ID, +0.48 DOTA): the whole call shifts up or down.
- Position in the batch: −0.16 / +0.16, weak and of opposite sign.

**Conclusion.**
- There is no ranking pattern (ties, saturation, box shape) that is common to both cases.
- The common element is that **one batched verification call is a weak, noisy ranker**:
  - P&ID with the 27B: the dynamic loses the hidden vote that repeated views give the full search. The general remedy
    already measured is a second look + vote (4.22), which restores several views.
  - V* with the small models: the verifier itself rejects clear objects. More views do not fix it (the full search ranks
    worse on V*).
- Not measured: whether the 8-crop numbered mosaic is what fails for the small models (letter-to-crop mapping), against
  one crop per call. 4.7 found batching costs ~3 points on P&ID with the 27B and nothing on DOTA.

### 4.29 Heads chosen on COCO instead of RF20-VL (so that RF20-VL can be a test set)

The frozen heads of 4.6b were chosen on 167 RF20-VL test units with their GT boxes, so RF20-VL could not be a benchmark.
They were chosen again on COCO val2017, which is in none of the benchmarks (DOTA, P&ID, V*, RF20-VL). Following Kang et al.
(CVPR 2025), heads are chosen on COCO images (their RefCOCO is COCO images), but with our criterion (AUROC against every
instance of the class).

- Units: (image, class) pairs with ≥ 5 instances and no crowd region of that class, at most 2 per class, the fullest
  first: 130 units, 68 classes, 127 images, median 10 objects (`results/heads/coco/make_units.py`).
- Class descriptions: one sentence per class written by the 27B from the name only (`make_desc.py`).
- Same script and criterion as before: `rf20_heads.py --root data/coco_heads --exclude none --per-ds 1000
  --out results/heads/coco` (GPU 2, ~6 s per unit, ~15 min).

**Heads:** COCO (9,2), (9,15), (8,18) vs current (5,1), (5,15), (5,10), with none shared. (8,18) was one of the best
heads on both DOTA and P&ID in 4.6. (5,1) is 4th on COCO.

| 3-head map (`results/heads/coco/compare.py`, stored maps, no model call) | current heads | COCO heads |
|---|---|---|
| AUROC, COCO (130 units) | 0.812 | 0.821 |
| AUROC, RF20-VL (167 units, where the current heads were chosen) | 0.798 | 0.747 |
| AUROC, DOTA dense (245 units) | 0.849 | 0.801 |
| DOTA group coverage: attention top-1 / mosaic × attention | 58% / 71% | 36% / 71% |
| AUROC, P&ID (40 units) | 0.956 | 0.941 |
| P&ID group coverage: attention top-1 / mosaic × attention | 95% / 89% | 95% / 89% |

- The COCO heads give a weaker map on DOTA alone (top-1 coverage 58% → 36%). But the method's choice (mosaic ×
  attention) covers the same share. It picks a different group in only 3 of 245 DOTA units and 0 of 40 P&ID units.
- Caveat: this used the stored mosaic answers. The mosaic tiles are taken at the hottest attention points of each group
  (`mosaic_lib._centers`, sample "attn"), so with the new heads the mosaic images, and possibly its answers, change too.
  Not re-run yet.

### 4.30 RF20-VL test, standard protocol (running)

- 20 datasets, every class searched in every test image (`--neg --n-images 100000`): 24,449 units (10,131 with the class).
- Dynamic method without the window Yes/No, configuration of V* (`--domain image`, `--bg-scale 1.0`), COCO heads (4.29),
  class descriptions = each dataset's own class text (the RF100-VL "instructions" setting).
- Script `results/rf20vl/run_std.sh` (paper-parts split by class into 4 jobs); outputs `results/rf20vl_std/`.
- COCO AP (pycocotools, maxDets 500, as RF100-VL): `results/rf20vl/coco_ap.py`.
- A first launch in the referential protocol (`results/rf20vl/`) was stopped; its cache is reused.
- Reference rows (DetPO paper, Qwen3-VL 8B, RF20-VL test, AP50:95 x 100; domains of RF100-VL appendix R; "All" = mean over
  the 20 datasets, which reproduces their 15.3 and 17.5):

| | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL 8B, class names + instructions (zero-shot) | 7.1 | 7.3 | 24.8 | 9.3 | 0.2 | 10.2 | 10.9 | 11.4 |
| w/ DetPO (prompts optimized on few-shot training images) | 8.3 | 19.1 | 30.3 | 13.7 | 0.1 | 14.2 | 12.2 | 15.3 |
| + VQA score | 12.3 | 24.2 | 32.3 | 13.5 | 0.2 | 17.2 | 14.3 | 17.5 |

- Domain split of the 20 datasets: Aerial = aerial-airport, wildfire-smoke; Document = all-elements, paper-parts;
  Flora & Fauna = trail-camera, gwhd2021, aquarium-combined, wb-prova; Industrial = recode-waste, water-meter,
  defect-detection; Medical = dentalai, x-ray-id; Sports = lacrosse-object-detection, actions; Other = soda-bottles,
  flir-camera-objects, new-defects-in-wood, the-dreidel-project, orionproducts. `coco_ap.py` prints this breakdown.

**Final RF20-VL result, Qwen3-VL-8B, dynamic method (no window Yes/No, image first, COCO heads), standard protocol**
(every class on every image, 24,449 units; `results/rf20vl_q3vl8b/dynif/`, run 18:45–01:18). COCO AP50:95 x 100 at
maxDets 100 (the DetPO code's setting; maxDets 500 gives the same values here). "All" = mean over the 20 datasets.

| | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL 8B, class names + instructions (DetPO paper) | 7.1 | 7.3 | 24.8 | 9.3 | 0.2 | 10.2 | 10.9 | 11.4 |
| DetPO (prompts optimized on labeled training images) | 8.3 | 19.1 | 30.3 | 13.7 | 0.1 | 14.2 | 12.2 | 15.3 |
| DetPO + VQA score | 12.3 | 24.2 | 32.3 | 13.5 | 0.2 | 17.2 | 14.3 | 17.5 |
| **ours (zero-shot, same text input as the first row)** | **16.1** | 14.2 | 29.9 | 11.2 | **0.5** | **20.6** | **17.7** | 17.2 |

Per dataset (AP50:95 / AP50): actions 10.6 / 22.2, aerial-airport 13.9 / 32.2, all-elements 19.0 / 39.5,
aquarium-combined 29.3 / 50.6, defect-detection 4.2 / 10.0, dentalai 0.1 / 0.3, flir-camera-objects 20.7 / 46.9,
gwhd2021 6.3 / 16.8, lacrosse-object-detection 30.6 / 48.3, new-defects-in-wood 12.2 / 25.8, orionproducts 8.1 / 17.4,
paper-parts 9.4 / 25.9, recode-waste 22.1 / 28.9, soda-bottles 15.5 / 39.4, the-dreidel-project 31.9 / 40.6,
trail-camera 45.6 / 78.4, water-meter 7.3 / 31.1, wb-prova 38.4 / 51.2, wildfire-smoke 18.3 / 41.8, x-ray-id 0.9 / 4.0.

- +5.8 over the same model's zero-shot baseline with the same text input (11.4 -> 17.2), above DetPO (15.3), 0.3 below
  DetPO + VQA (17.5). Best of the four rows in Aerial, Medical, Sports and Other; below DetPO in Document, Flora & Fauna
  and Industrial.
- Cost: 83.1 M image tokens (mosaic 23.6 M, detection 55.2 M, verification 4.3 M); 24,449 mosaic calls, 45,208 detection
  calls, 19,728 verification batches. The DetPO baseline makes one detection call per (class, image); its token count is
  not reported.
- The baseline rows are the DetPO paper's numbers; the baseline was not re-run here.

**Where the 8B (image first) loses AP on the weak RF20-VL datasets** (offline, test GT used for diagnosis only;
`results/analysis/rf20_weak/miss_profile.py`). rec@.5 / rec@.1 = share of GT objects matched by some box at IoU 0.5 /
0.1 (maxDets 500); "crowded misses" = share of the objects missed at IoU 0.5 that sit in (class, image) units with >= 10
objects.

| dataset | AP50:95 / AP50 | rec@.5 / rec@.1 | boxes per GT object | crowded misses | median objects per unit |
|---|---|---|---|---|---|
| gwhd2021 | 6.3 / 16.8 | 0.24 / 0.33 | 0.4 | 100% | 39 |
| recode-waste | 22.1 / 28.9 | 0.38 / 0.42 | 0.6 | 58% | 6 |
| all-elements | 19.0 / 39.5 | 0.45 / 0.57 | 1.3 | 53% | 2 |
| paper-parts (first 10 classes) | 7.9 / 20.0 | 0.61 / 0.88 | 5.7 | 0% | 1 |
| water-meter | 7.3 / 31.1 | 0.43 / 0.82 | 1.1 | 0% | 1 |
| defect-detection | 4.2 / 10.0 | 0.46 / 0.56 | 2.2 | 4% | 1 |
| trail-camera (reference) | 45.6 / 78.4 | 0.81 / 0.86 | 1.1 | 0% | 1 |

- Under-listing in crowded units (what a finer look such as the attention-residual refinement targets) explains gwhd2021
  and part of recode-waste and all-elements.
- paper-parts and water-meter lose AP to loose boxes (found at IoU 0.1, not 0.5) and, for paper-parts, to many extra
  boxes; defect-detection to recognition. A finer look does not address these.
- Diagnosis only: it does not measure what a finer look would recover, and the attention residual was only measured with
  the 27B (4.15–4.16).

### 4.31 Qwen3-VL-8B: repetition loops and the image position in the detection prompt

**Symptom.** On RF20-VL, the 8B with our method got mAP50 0.008 on aerial-airport: 23 of 34 units answered with a grid of
identical boxes (e.g. `[488,427,512,456],[512,427,536,456],[536,427,560,456],...`): the model copies the size and the
step of the previous box across the image. A DetPO-style cap ("at most 20 detections") or a cap of 100 would not
change this: the loop starts at the 2nd box (median) and our answers never reach 100 boxes (max 84; 1,024 tokens).

**The 27B loops too, on dense DOTA windows** (offline, replay of DOTA 20 with every pre-NMS box and its window):

| boxes in a run of N consecutive boxes with the same width and height | 1-4 | 5-7 | 8-11 | 12+ |
|---|---|---|---|---|
| DOTA 20, 27B: boxes | 1,481 | 43 | 30 | 172 |
| ... that overlap a GT object (IoU >= 0.5) | 57% | 60% | 33% | 7% |

P&ID: no run of 5 or more in any answer.

**Fixes tried for the loop** (a loop = 8 or more consecutive identical boxes; options kept in the code, off):

| | COCO dense, 8B (73 units) | DOTA 20, 27B | P&ID 40, 27B |
|---|---|---|---|
| dynamic, no window Yes/No (reference) | 0.070 | 0.475 | 0.657 |
| `--loop-split 2`: drop a looping answer, detect its 4 quadrants (twice at most) | 0.055 | 0.460 | 0.657 |
| `--image-first` (see below) | **0.262** | **0.521** | 0.667 |
| `--image-first --loop-resample 3`: re-ask a looping window with the model's recommended sampling | 0.243 | 0.476 (without --image-first) | 0.658 (without --image-first) |

COCO dense = the COCO head-choice units with >= 10 objects of the class (outside every benchmark, only units with the
class: a diagnostic, not a benchmark protocol). Values are mAP50.
- Splitting does not stop the 8B's loop: 22 of the 80 quadrants loop again.
- Re-asking with sampling (the model's own generation_config: 8B T 0.7, top-p 0.8, top-k 20; 27B T 1.0, top-p 0.95,
  top-k 20) removes the loops (COCO: 9 of 9, DOTA 20: 7 of 7) but does not help after verification: the garbage grid
  boxes are already rejected by the verifier (8B on COCO: median P(Yes) 1.00 for boxes on an object, 0.02 for the
  others), and a looping answer also contains real objects (8B: recall 0.53 inside the looping answers).
- So the loop is not what breaks the 8B; neither fix is adopted.

**What breaks the 8B: the image in the middle of the prompt.** Our detection prompt is
`<class description> Now look at this image. It is <where>: <image> Task: ...`. Raw answers, no verification, whole
photo, greedy, box grammar, same 73 COCO units (recall at IoU 0.5):

| prompt | 8B | 27B |
|---|---|---|
| ours, image in the middle (as the pipeline sends it) | 0.092 | **0.432** |
| ours, image first (same text without the 'Now look at this image' line) | **0.336** | 0.393 |
| earlier format test (image first, description in parentheses, no where line, no leaf note) | 0.317 | 0.477 |
| earlier-test text with the image in the middle | 0.153 | - |

- The text pieces do not matter for the 8B (truthful 'the whole image' instead of 'zoomed-in region (zoom level 3)',
  with or without the leaf note: all 0.096-0.100). The position of the image does (3.6x).
- On these raw COCO answers the 27B goes the other way (0.432 middle vs 0.393 first), but **inside the method, on the
  development subsets, the image first also helps the 27B**: DOTA 20 mAP50 0.475 -> 0.521 (recall 0.637 -> 0.736),
  P&ID 40 0.657 -> 0.667, same calls and image tokens.
  - DOTA 20 per class: small-vehicle .263 -> .489 (recall .39 -> .64), storage-tank .814 -> .905, plane .762 -> .800,
    bridge .000 -> .024, large-vehicle .494 -> .484, ship .518 -> .422 (20 objects).
  - P&ID 40 per class: general .361 -> .446, instrumentation .933 -> .944, arrow .558 -> .565, valve .777 -> .711.
  - So one layout (image first) for every model is possible; it is not adopted yet (decision pending), and every
    earlier number uses the image in the middle.
- Why the RF20-VL 8B run used the bad layout: the format test that chose our prompt for the 8B (42% vs 33% for the
  native prompt, 30 COCO objects) sent the image first, not as the pipeline does. The verification and mosaic prompts
  also put the image in the middle, but they ask about content, not coordinates, and the 8B verifier separates well.
- Inside the method (with verification), `--image-first` takes the 8B on COCO dense from mAP50 0.070 to 0.262
  (recall 0.101 to 0.318), same number of calls.
- RF20-VL with the 8B, standard protocol, rerun with `--image-first` (`results/rf20vl_q3vl8b/run.sh dynif`, outputs
  `results/rf20vl_q3vl8b/dynif/`, running). First datasets, AP50:95 / AP50 (maxDets 500), image in the middle -> first:
  lacrosse .029/.125 -> .306/.483, aerial-airport .002/.009 -> .139/.322, wildfire-smoke .025/.078 -> .183/.418.
  On the airport, answers with a run of 8+ identical boxes: 23 of 34 units -> 5 of 26 answers, and the run now starts at
  the 16th box (median) instead of the 2nd.
- Scripts: `results/analysis/loop/` (scan_calls.py, run_precision.py, prompt_decode_test.py, image_pos_test.py,
  image_pos_27b.py, score_jsonl.py, compare.py, run_coco8b.sh, run_27b.sh).

### 4.32 Can the window size follow the number of objects? (offline, no model calls)

**Limitation.** The dynamic method sizes windows in pixels only: an area wider than 1,536 px becomes several windows, and
a window is never smaller than 1,024 px (`--bg-leaf-min`) and never upscaled. A crowded image of 1,024 px or less is
therefore one window. On RF20-VL gwhd2021 (1,024 x 1,024 px, median 39 wheat heads, up to 126, ~70 px each) all 500
windows were the whole image, and the 8B listed fewer boxes the more heads there were:

| heads in the image | units | recall (IoU 0.5) | final boxes per head |
|---|---|---|---|
| up to 20 | 47 | 0.49 | 0.68 |
| 21-40 | 212 | 0.35 | 0.57 |
| 41-60 | 139 | 0.25 | 0.45 |
| 61+ | 102 | 0.12 | 0.27 |

Not loops (28 answers) and not the token limit (7 answers): the model stops early. (gwhd is a test set: this is a
diagnosis, nothing was tuned on it.)

**How many objects does one answer hold well?** Recall of the window's own boxes by objects in the window (first looks;
DETS_DUMP replays; `results/analysis/loop/window_capacity.py`):

| objects in the window | 1-5 | 6-10 | 11-20 | 21-40 | 41+ |
|---|---|---|---|---|---|
| DOTA 20, 27B | 0.53 (38) | 0.74 (13) | 0.69 (7) | 0.65 (21) | 0.44 (11) |
| P&ID 40, 27B | 0.70 (346) | 0.66 (46) | 0.85 (2) | - | - |
| COCO dense, 8B, image first | - | 0.40 (16) | 0.32 (57) | - | - |

(windows in parentheses). P&ID windows almost never hold more than 10 objects.

**Can the method know the count before detecting?** Spearman correlation between the GT count of a first-look window and
signals the method already has (`density_signals.py`), against the model's own first answer:

| signal | DOTA 20 | P&ID 40 | COCO dense |
|---|---|---|---|
| attention peaks (3x3 local maxima above 0.25 of the image's top) | +0.61 | +0.29 | +0.05 |
| attention mass in the window | +0.37 | +0.35 | -0.06 |
| blobs of the chosen DINO group | -0.42 | +0.28 | -0.08 |
| group patches | -0.12 | +0.30 | -0.10 |
| boxes in the model's first answer (after detecting) | +0.60 | +0.64 | -0.09 |

- On DOTA the attention peaks predict the count as well as the model's own answer; on P&ID they are weaker; DINO blobs
  go the wrong way on DOTA (adjacent vehicles merge into one blob).
- COCO dense is not informative here: every unit holds 10-26 objects (narrow range), and nothing correlates.
- No window-sizing rule is adopted; decision pending.

**Count-gated refinement, offline** (`results/analysis/gate_sim/bucket_gate.py`; 27B quad-yn dumps, old prompt layout).
A window whose first answer lists >= K boxes is complemented ("add") or replaced by its quadrants' answers; the other
windows are left as they are.

| mAP50 (with vote) / image tokens | DOTA 20 | P&ID 40 |
|---|---|---|
| no refinement | 0.487 (0.488) / 329 k | 0.672 (0.699) / 1.22 M |
| K = 10–30, add | 0.504–0.510 (0.520–0.523) / 468–601 k | 0.671–0.672 (0.698–0.699) / 1.22–1.25 M |
| K = 10–30, replace | 0.468–0.476 | 0.669–0.673 |
| every window, add | 0.540 (0.558) / 785 k | 0.704 (0.759) / 3.10 M |

- P&ID: almost no window lists 10 or more boxes (4 of 491), so the gate does nothing.
- DOTA, K = 10 add: large-vehicle .53 -> .66 and storage-tank .86 -> .91 are recovered, but small-vehicle only
  .24 -> .29 (every window: .52). The model lists few small vehicles even in windows it does not report as crowded.
- "replace" is a lower bound: quadrants rejected by the quadrant Yes/No have no boxes in these dumps.

**Finding.** The first answer's box count cannot tell which windows are under-listed. With object scale (4.16, AUC
0.42 / 0.54) and the pre-detection attention peaks (above), the only signal measured so far that locates under-listed
windows is the attention left uncovered by the boxes (4.15–4.16).

### 4.33 Attention-residual refinement in the pipeline (`--resid-tau`), image first

**What it does.** After each detection window, for each of its 4 quadrants (with `--overlap` 0.2): the share of the
chosen group's class attention that falls on group patches of the quadrant not covered by any box of this window
(the residual of 4.15). Above `--resid-tau` the quadrant is detected too, at the same pixel scale (smaller crop, fewer
objects per answer). The window's boxes stay (no vote); all boxes are verified and go to the final NMS. A window whose
boxes cover its attention costs nothing more. One level only (quadrants are not split again). Off by default.

**Setup.** Same dev subsets and options as the image-first baselines of 4.31 (DOTA 20 and P&ID 40 with the 27B, COCO
dense with the 8B; dense units, so a relative comparison, not the standard protocol of the paper). Window detections
come from the baseline cache; new calls are the quadrants and the verification of their boxes. Thresholds: the two
values of the offline simulation (4.15), 0.02 and 0.05. Scripts and logs in `results/analysis/resid/` (`run.sh`,
`compare.py`, `fp_profile.py`, `conf_shift.py`; box dumps in `*_dets/`). The baselines were replayed from cache with box
dumps (`*_ifrep`): 0.520 / 0.667 / 0.263, no new call.

| mAP50 (image tokens) | DOTA 20, 27B | P&ID 40, 27B | COCO dense, 8B |
|---|---|---|---|
| image first, no residual | 0.521 (363k) | 0.667 (1.10M) | 0.262 (149k) |
| residual > 0.02 | 0.536 (646k, +78%) | 0.675 (2.09M, +91%) | **0.280** (235k, +58%) |
| **residual > 0.05** | **0.569** (516k, +42%) | **0.710** (1.51M, +38%) | 0.276 (220k, +48%) |

- **Quadrants detected (0.05):** DOTA 94 of 524 (18%), P&ID 543 of 2,396 (23%), COCO 124 of 292 (42%).
- **The gate follows the number of objects.** On DOTA at 0.05 no plane or ship quadrant fired, and their AP is
  identical (0.800, 0.422). Gains are on the crowded classes: small-vehicle 0.489 → 0.682, large-vehicle 0.484 → 0.584.
  P&ID: arrow 0.565 → 0.707, instrumentation 0.944 → 0.970, general 0.446 → 0.467, valve 0.711 → 0.696.
- **New objects found by the quadrants (IoU ≥ 0.5, matched by no window box), 0.05:** DOTA 102 small-vehicle and 49
  large-vehicle; P&ID 30; COCO 88. Most other quadrant boxes are duplicates (removed by NMS) or false positives.
- **Within-run decomposition** (same verification): window boxes only → all boxes. 0.05: DOTA 0.519 → 0.569, P&ID
  0.670 → 0.710, COCO 0.260 → 0.277. 0.02: DOTA 0.501 → 0.536, P&ID 0.605 → 0.675, COCO 0.259 → 0.280.
- **Why 0.02 is worse than 0.05 although it detects a superset:** more false positives, and the batched verification.
  The same window box changes its verification score when its batch mates change (the quadrant boxes enter the
  batches of 8): |change| > 0.3 for 14–16% of window boxes on DOTA, 21–25% on P&ID, 5% on COCO. At 0.02 this alone
  dropped the P&ID window boxes from 0.666 (baseline scores) to 0.605 (arrow 0.56 → 0.36); at 0.05 it did not
  (0.670).
- **Dropping quadrant boxes that touch an inner edge of the quadrant** (cut objects; margin 5/1000): at 0.02 DOTA
  +0.018, P&ID +0.006, COCO −0.008; at 0.05 DOTA +0.002, P&ID −0.010, COCO −0.004. Not adopted.
- **On dev,** 0.05 improves all three subsets (+0.048 / +0.043 / +0.014) for +38–48% image tokens; but see the
  RF20-VL sample below.
- **Measurement caveat for every dev comparison:** batched verification makes a box's score depend on its batch mates,
  so changes that add or remove boxes also move the scores of the others (here up to 0.06 mAP50 on P&ID). A
  batch-independent verification would remove this noise (see next steps, item 5).

**RF20-VL sample (test data), standard protocol, Qwen3-VL-8B, residual > 0.05.** Asked by the user: the losing
domains (Document, Flora & Fauna, Industrial), 40 images per dataset (first 40 of the full run's seed-0 shuffle),
every class on every image (2,440 units). Windows from the full run's cache; the baseline replayed from cache on the
same sample gives exactly the full run's numbers on these units. Scripts: `results/rf20vl_q3vl8b/run_resid.sh`,
`results/rf20vl/coco_ap_subset.py`, `results/rf20vl/resid_variants.py`.

| AP50:95 ×100 (maxDets 100), same 40 images | baseline | residual, as run | residual without quadrants of empty windows (offline) |
|---|---|---|---|
| all-elements | 18.4 | 13.5 | 14.4 |
| paper-parts | 17.9 | 12.9 | 12.8 |
| trail-camera | 43.5 | 42.7 | 42.8 |
| gwhd2021 | 4.7 | 4.8 | 4.8 |
| aquarium-combined | 28.7 | 30.4 | 29.3 |
| wb-prova | 41.7 | 32.8 | 32.6 |
| recode-waste | 24.0 | 27.0 | 26.0 |
| water-meter | 8.2 | 6.8 | 7.2 |
| defect-detection | 5.4 | 3.8 | 3.8 |
| **Document / Flora & Fauna / Industrial** | **18.1 / 29.7 / 12.6** | 13.2 / 27.7 / 12.5 | 13.6 / 27.4 / 12.3 |

- **It hurts the few-object datasets and helps only the crowded ones** (recode-waste +3.0, aquarium +1.7).
- **Cost:** detection image tokens 5.92M (windows) + 1.23M (quadrants of windows with boxes) + 3.71M (quadrants of
  windows with no box) = +83%.
- **Quadrants of empty windows (the model answered "none").** With no box, all the window's attention is "uncovered",
  so every quadrant passes 0.05: most of them are in images without the class (all-elements 1,018 of 1,439 quadrants,
  paper-parts p1 1,985 of 2,105). On dev they carry almost no gain (DOTA 1 quadrant, 0 boxes; P&ID 89 quadrants, 0
  boxes; COCO 39 quadrants, mAP50 0.276 → 0.274 without them), but removing them does not repair RF20-VL.
- **The loss comes from quadrants of windows with boxes.** Their boxes are mostly wrong: false positives in images
  without the class (wb-prova 48 of 125, all-elements 297 of 931, paper-parts p1 263 of 479), parts of an object, and
  boxes cut at the quadrant's inner edge. New objects: wb-prova 3, all-elements 39, paper-parts p1 2 (recode-waste
  187). The 8B verification keeps 65–82% of the wrong quadrant boxes at score ≥ 0.5.
- **The gate is not selective on few-object windows:** in images with the class it fired on 74% of the quadrants on
  all-elements (dev: 18–23%), because the attention around one large object spreads beyond its box.
- **Why dev did not show it:** DOTA 20, P&ID 40 and COCO dense are dense units that all contain the class.
- **Verdict:** the residual as designed is not adopted; it is not one method for few and many objects.

### 4.34 DetPO's VQA question in our verification (`--verify-q detpo`)

**What changes.** Only the verification. DetPO's "+ VQA Score" question (with the class text first, as in their paper
row): "Is the main subject or object being referred to as '<class>' located inside the red bounding box? ... entirely
inside ..., the only object present inside". The box is drawn in red (3 px) on **our zoomed crop** around it (30%
margin, 336 px), image first, **one box per call** (no batch mates), score = P(Yes) / (P(Yes) + P(No)). Differences
from DetPO's own "+ VQA": their box is drawn on the whole image, their class text is DetPO-optimized with labeled images
(ours is the original C+I text, still zero-shot), and the boxes are ours. Detections from cache; only the verification
is new. The whole-image variant (DetPO exactly) was started and stopped at the user's request (not needed).

| | current verification (batches of 8, "is the object in the centre a <class>?") | DetPO question on our crop |
|---|---|---|
| DOTA 20, 27B: mAP50 / mean AP75 (image tokens) | **0.521** / **0.228** (363k) | 0.508 / 0.212 (538k, +48%) |
| P&ID 40, 27B | **0.667** / 0.305 (1.10M) | 0.659 / **0.333** (1.18M, +8%) |
| COCO dense, 8B | 0.262 / 0.130 (149k) | **0.283** / **0.147** (233k, +56%) |
| RF20-VL sample (4.33), 8B, AP50:95 ×100 maxDets 100: Document / Flora & Fauna / Industrial | 18.1 / 29.7 / 12.6 | 18.0 / **30.7** / 12.6 |

- RF20-VL per dataset (base → DetPO question): all-elements 18.4 → 21.3, paper-parts 17.9 → 14.7, aquarium 28.7 →
  29.5, gwhd 4.7 → 5.4, trail-camera 43.5 → 43.7, wb-prova 41.7 → 44.1, recode-waste 24.0 → 24.5, water-meter 8.2 →
  8.8, defect-detection 5.4 → 4.4. Mean of the 9 datasets 21.4 → 21.8.
- DOTA losses: plane 0.800 → 0.742, large-vehicle 0.484 → 0.425; P&ID: valve +0.024, arrow −0.041.
- **Mixed, not adopted as is:** small gains on Flora & Fauna and COCO, losses on DOTA and paper-parts, Document and
  Industrial unchanged. The verification costs 2.4× its tokens (one 336 px crop per box instead of 224 px tiles in
  batches of 8).
- Not separated: how much comes from the question and how much from verifying one box per call (no batch mates).
  That would need our own question with one box per call (`--verify-batch 1`).

### 4.35 Box refinement on the zoomed crop (`--box-refine`)

**What it does.** Before verification, each box's verification crop (30% margin, square, 336 px) is sent image first
with "give the bounding box of that object, tight around the whole object: all of it, and nothing else" (0..1000, or
[] if no object near the centre). Of the returned boxes, the one overlapping the original most (IoU > 0) replaces it;
the Yes/No verification then scores the refined box. One extra call per box. Detections from cache.

| mAP50 / mean AP75 | current | with refinement |
|---|---|---|
| DOTA 20, 27B | **0.521 / 0.228** | 0.467 / 0.118 |
| P&ID 40, 27B | **0.667 / 0.305** | 0.457 / 0.058 |
| COCO dense, 8B | 0.262 / 0.130 | **0.267 / 0.139** |
| RF20-VL sample (4.33), AP50:95 ×100: Document / Flora & Fauna / Industrial | **18.1 / 29.7 / 12.6** | 12.1 / 28.6 / 11.8 |

- RF20-VL per dataset: paper-parts 17.9 → 6.7, all-elements 18.4 → 17.4, gwhd 4.7 → 3.8, recode-waste 24.0 → 22.1,
  water-meter 8.2 → 8.6; the rest within ±2.4.
- **Not a coordinate bug.** The crop ↔ image mapping round-trips exactly, and drawn examples
  (`results/analysis/resid/refine_examples.png`; green original, red refined, blue GT) show refined boxes on real
  objects at the right place.
- **The model's refined boxes are worse than its first boxes** (27B, from cache replays `*_refinerep`): P&ID boxes grow
  (area ratio median 1.39, 75th percentile 1.86; centres unchanged), e.g. an arrow box grows to include the attached
  lines; best IoU with GT median 0.75 → 0.55, share ≥ 0.75 50% → 21%. DOTA: 0.49 → 0.38; some boxes jump to a
  neighbouring object (IoU with the original barely above 0). Small vehicles sometimes get tighter.
- The refinement answered [] for 11% (DOTA) and 31% (COCO) of the boxes: not yet tested as a rejection signal.
- **Not adopted.** A cheaper single-call version would not fix it: the problem is the boxes the model returns.
- **Review (the drop looked too large to be normal).** P&ID subset, 3 units per class (303 boxes), 27B, base mAP50
  0.619; script `results/analysis/resid/refine_diag.sh`, analysis-only switches `REFINE_VARIANT`, `REFINE_PAD`,
  `REFINE_DUMP` (saves the exact image sent with the original box in green and the answer in red:
  `refine_sent_pid.png`, `refine_sent_wide.png`). Best IoU with GT of the boxes the refinement changed:

  | variant | mAP50 | IoU with GT, median before → after | worse / better (±0.05) |
  |---|---|---|---|
  | as run (white padding to a square, refine prompt) | 0.449 | 0.77 → 0.58 | 52% / 11% |
  | our detection prompt instead | 0.474 | 0.78 → 0.60 | 51% / 9% |
  | no white padding | 0.393 | 0.77 → 0.59 | 54% / 9% |
  | both | 0.482 | 0.77 → 0.61 | 41% / 9% |
  | both, margin 2× the box (object ~20% of the crop) | 0.321 | 0.80 → 0.48 | 73% / 8% |

  The exact images sent have the original box in the right place and the answers are in the requested 0..1000
  frame, so no coordinate bug. Neither the padding nor the prompt wording explains the drop, and a wider view makes it
  worse. The answers are displaced, stretched on one axis, or cover part of a symbol (one half of a valve). The 27B
  localizes a symbol worse when asked again on a crop than it did inside its detection window.

### 4.36 Box score = verification × class attention inside the box (offline re-scoring, no model call)

**Why.** Ranking is where the method loses most (0.12–0.19 mAP, 4.11), and one batched verification call is a noisy
ranker (4.28; batch-mate effect in 4.33). The method already computes the class attention map (3 heads) to choose
the windows; it was not used to score boxes.

**Score.** score = P(Yes) of the verification × share of the image's class attention that falls inside the box (cells
of the DINOv2 grid the box covers / whole map, attention clipped at 0). A product: no new parameter, no new call. NMS
0.5 with the new score, then AP, as the pipeline. Scripts in `results/analysis/attn_rank/` (`attn_signal.py`: AUC of
each signal; `rank_combo.py`: AP). Boxes and maps come from cache-only replays with `DETS_DUMP` (no model call; the
replay of the full RF20-VL run, `results/rf20vl_q3vl8b/run_replay.sh` → `dynif_rep/`, reproduces 17.2 and every
dataset's number exactly).

**Separation of right and wrong boxes (AUC; 0.5 = chance).** Verification / attention share: DOTA 20 0.778 / 0.825,
COCO dense 0.796 / 0.812, paper-parts p1 0.661 / 0.883, all-elements 0.644 / 0.691, recode-waste 0.608 / 0.695;
weaker on P&ID 40 0.760 / 0.563 and water-meter 0.802 / 0.523. Among boxes the verification already accepts (≥ 0.5)
the attention share still separates them (DOTA 0.726, COCO 0.719, paper-parts p1 0.860).

| | verification only | × attention share |
|---|---|---|
| DOTA 20 (27B), mAP50 | 0.521 | **0.573** |
| P&ID 40 (27B) | 0.667 | **0.684** |
| COCO dense (8B) | 0.263 | **0.270** |
| RF20-VL full, 8B, AP50:95 ×100, All | 17.2 | **17.9** |

RF20-VL by domain (DetPO paper rows: C+I / DetPO / DetPO + VQA):

| | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| C+I | 7.1 | 7.3 | 24.8 | 9.3 | 0.2 | 10.2 | 10.9 | 11.4 |
| DetPO | 8.3 | 19.1 | 30.3 | 13.7 | 0.1 | 14.2 | 12.2 | 15.3 |
| DetPO + VQA | 12.3 | 24.2 | 32.3 | 13.5 | 0.2 | 17.2 | 14.3 | 17.5 |
| ours, verification only | 16.1 | 14.2 | 29.9 | 11.2 | 0.5 | 20.6 | 17.7 | 17.2 |
| **ours, × attention share** | **16.4** | 18.6 | 30.4 | 11.1 | 0.4 | **21.2** | **17.8** | **17.9** |

- Per dataset: paper-parts 9.4 → 16.2, soda-bottles 15.5 → 20.4, wb-prova 38.4 → 42.4, all-elements 19.0 → 21.0,
  wildfire-smoke 18.3 → 20.2, defect-detection 4.2 → 5.8, actions 10.6 → 12.2, flir 20.7 → 21.7, trail-camera,
  recode-waste +0.7. Losses: new-defects-in-wood 12.2 → 8.3, water-meter 7.3 → 4.8, aquarium 29.3 → 27.2,
  the-dreidel-project 31.9 → 30.3, aerial-airport 13.9 → 12.7, gwhd −0.5, lacrosse −0.4, x-ray-id −0.2.
- Other forms are worse: attention share alone 16.8; verification × (max attention in the box / image max) 16.6.
- **Provenance:** found on 2026-12-19 after looking at the RF20-VL sample (test data); it has no parameter and it
  improves the three dev subsets, which is what supports it.
- **In the pipeline as `--score-attn`** (off by default, 2026-12-19): after the verification and before NMS, each box's
  confidence becomes P(Yes) x share of the clipped class attention map (`zoom_mask["g"]`) inside the box; preds.jsonl
  also keeps `verify` and `attn_share`. Checked by cache-only replays (no cache miss, no model call): DOTA 20 0.573,
  P&ID 40 0.684, COCO dense 0.270 (`results/analysis/resid/*_sattn`); RF20-VL soda-bottles 20.4, water-meter 4.8
  (`results/rf20vl_q3vl8b/dynif_sattn`, AP50:95) — all identical to the offline re-scoring.

**Per class on the dev subsets** (27B, image first; `results/analysis/attn_rank/dev_detail.py`): AP50 current → new,
and AUC right-vs-wrong over all boxes before NMS of verification | attention share | product.

| class | boxes (right) | AP50 | AUC verif. | AUC attn share | AUC product |
|---|---|---|---|---|---|
| DOTA large-vehicle | 1339 (502) | 0.484 → **0.656** | 0.687 | 0.894 | 0.909 |
| DOTA ship | 41 (25) | 0.422 → **0.586** | 0.454 | 0.850 | 0.780 |
| DOTA storage-tank | 151 (91) | 0.905 → 0.913 | 0.945 | 0.934 | 0.972 |
| DOTA bridge | 79 (4) | 0.024 → 0.023 | 0.602 | 0.627 | 0.617 |
| DOTA small-vehicle | 606 (299) | 0.489 → 0.478 | 0.789 | 0.679 | 0.784 |
| DOTA plane | 233 (192) | 0.800 → 0.781 | 0.681 | 0.522 | 0.580 |
| P&ID arrow | 185 (46) | 0.566 → **0.685** | 0.862 | 0.831 | 0.912 |
| P&ID instrumentation | 327 (321) | 0.944 → 0.949 | 0.668 | 0.795 | 0.854 |
| P&ID general | 288 (221) | 0.446 → 0.432 | 0.787 | 0.665 | 0.776 |
| P&ID valve | 360 (309) | 0.712 → 0.672 | 0.713 | **0.267** | 0.531 |

- The mean gain on dev (DOTA +0.052, P&ID +0.017) comes from three classes (large-vehicle, ship, arrow); four classes
  lose a little (valve −0.040, plane −0.019, general −0.015, small-vehicle −0.011). Same picture as RF20-VL: it helps
  where the class attention sits on the objects and the verification does not separate (large-vehicle: wrong boxes
  are tiny boxes with ~0 attention; arrow: wrong boxes in the notes/title block with ~0 attention).
- P&ID valve: the attention share ranks wrong boxes ABOVE right ones (AUC 0.27; median share 0.41 % wrong vs
  0.18 % right, with similar box sizes): the "valve" attention lights several symbol types, not the valves.
- Figures: `dev_examples_helps.png` (DOTA large-vehicle dota_0330: wrong-above-right pairs 957 → 520, image AP50
  0.70 → 0.76; P&ID arrow 343: 33 → 8, 0.20 → 0.46), `dev_example_hurts.png` (P&ID valve 221: 18 → 87, 0.73 → 0.69),
  `dev_scatter_verification_vs_attention.png`; RF20-VL: `example_helps_paper_parts.png`, `example_hurts_water_meter.png`,
  `scatter_verification_vs_attention.png` (all in `results/analysis/attn_rank/`).

### 4.37 Why the Document domain lags DetPO + VQA (18.6 vs 24.2)

Offline breakdown of the RF20-VL 8B run with `--score-attn` (`results/analysis/doc_gap/doc_errors.py`, output in
`doc_errors.txt`): per class AP, recall of the GT at IoU >= 0.5 / >= 0.1, and the type of the wrong boxes among the top N
of each class (N = its GT count, the part of the ranking that decides AP).

- **paper-parts (16.2): mostly loose boxes, then hierarchy conventions.** 63 % of the top wrong boxes sit on the right
  object with IoU 0.1–0.5: paragraph (345; recall 0.92 at IoU 0.1 vs 0.58 at 0.5: paragraphs merged or split), page
  number (175; AP50 42.5 but AP75 1.5: tiny boxes never tight), figure (53), equation number, equation. 29 % are boxes on
  images without the class, mostly convention confusions: section / subsection / subsubsection (24 + 21 + 28 swaps),
  author found in reference lists, title vs chapter. The rare classes (author, title, chapter, subsubsection, each
  2–3 AP) weigh as much as paragraph in the class mean.
- **all-elements (21.0): class definitions of small UI elements.** Icon has 514 of the 1,035 GT boxes and 2.7 AP
  (recall 0.22 at IoU 0.5; its top wrong boxes are mostly on nothing, or on check boxes). Checked vs unchecked is
  swapped: Check box -> Checked box 21, Radio button -> Checked Radio button 21. Wrong-box types: background 31 %,
  images without the class 28 %, other class 21 %, loose 20 %.
- AP50 is about twice AP50:95 in both (class means 42.2 vs 21.0 and 35.6 vs 16.2): box tightness costs half the AP.
- Reading: the gap is mainly what DetPO learns from labeled images — the dataset's conventions (what one "paragraph"
  box spans, section vs subsection, checked vs unchecked, what an "Icon" is) — plus tight boxes on tiny text-like
  objects. DetPO's own prompt optimization moves Document 7.3 -> 19.1 (the largest jump of all its domains), which fits.
  Our zero-shot run already doubles their zero-shot Document baseline (7.3 -> 18.6).

### 4.38 Qwen2.5-VL-7B on RF20-VL: setup checks (2026-12-19)

- **Heads chosen on COCO** for the 7B (never on RF20-VL): `rf20_heads.py --root data/coco_heads --exclude none
  --per-ds 1000 --model <7B> --out results/heads/coco_q25vl7b` -> (15,15), (15,1), (14,11). (The older
  `results/heads/rf20_q25vl7b` heads were chosen on RF20-VL and are only valid for V*.)
- **Detection prompt.** The V* setup (`--det-prompt qwen25`, the model's own grounding prompt, 4.26-4.27) fails when many
  objects must be listed: with the class text before it, the 7B answers one box (e.g. a whole group of 13 people, or
  1 of 13 cars). Direct requests on the 73 COCO dense units (whole image, `results/analysis/q25_layout/layout_check.py`):

| 7B layout | boxes per unit | units with <= 1 box | GT found (IoU >= 0.5) |
|---|---|---|---|
| image, class text, grounding prompt (as `--det-prompt qwen25 --image-first`) | 1.4 | 69 / 73 | 6.5 % |
| image, grounding prompt, class text | 2.2 | 57 | 11.5 % |
| image, grounding prompt, no class text | 4.2 | 33 | 19.2 % |

  The method on the same units (`results/analysis/loop/run_coco7b.sh`, mAP50): qwen25 prompt 0.044, qwen25 + image
  first 0.069, **pipeline prompt (one box per instance, box grammar) + pixel coordinates + image first 0.192** (8B with
  the same prompt: 0.262). `--image-first` now also works with `--det-prompt qwen25` (image, class text, prompt).
- **RF20-VL run** (`results/rf20vl_q25vl7b/run.sh`, started 23:15): standard protocol, C+I class text, pipeline prompt,
  `--coords abs --token-px 28 --image-first --score-attn`, DETS_DUMP for the verification-only score. Server :8003 on
  GPU 1 (the idle 8B server was stopped for it), maps and DINO on GPU 2. DetPO rows to compare (Qwen2.5-VL 7B,
  AP50:95): base 6.2, DetPO 9.1, DetPO + VQA 11.9.

**RF20-VL result, Qwen2.5-VL-7B** (finished 2026-12-20 06:47, no errors; AP50:95 x 100, maxDets 100;
`results/rf20vl/coco_ap.py`; verification-only score recomputed offline from the dumps,
`results/analysis/rf20_errors/verify_only.py` -> `q25vl7b_verify_only.txt`):

| Qwen2.5-VL-7B | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| C+I (DetPO paper) | 4.9 | 5.1 | 13.5 | 3.9 | 0.1 | 7.3 | 5.0 | 6.2 |
| DetPO | 6.2 | 12.1 | 19.3 | 4.2 | 0.0 | 9.1 | 7.5 | 9.1 |
| DetPO + VQA | 9.4 | 17.3 | 23.4 | 7.2 | 0.0 | 12.8 | 8.8 | 11.9 |
| ours, verification only | 9.0 | 9.5 | 22.6 | 6.4 | 0.1 | 14.7 | 10.2 | 11.4 |
| ours, x attention share (the run) | 8.7 | 11.4 | 23.1 | 5.8 | 0.0 | 15.6 | 9.1 | 11.3 |

- Above DetPO (9.1) and the C+I baseline, 0.6 below DetPO + VQA, with no labeled image. paper-parts 8.7 (8B: 16.2).
- The attention re-scoring does not help the 7B (11.4 -> 11.3; paper-parts 4.7 -> 8.7 and actions 6.6 -> 8.7, but
  water-meter, new-defects-in-wood, flir lose), unlike the 8B (17.2 -> 17.9).

### 4.39 Where RF20-VL AP is lost, 8B and 7B (offline, no model calls; 2026-12-20)

Script `results/analysis/rf20_errors/errors.py` (outputs `q3vl8b.txt`, `q25vl7b.txt`): final boxes rebuilt from the
DETS_DUMP as in the pipeline (verification x attention share, NMS 0.5), AP50:95 x 100 at maxDets 100, mean over
datasets; it reproduces 17.9 (8B, 20 datasets) and 11.5 (7B, the 19 finished). Oracle gains, each alone:

| | 8B | 7B (19 datasets) |
|---|---|---|
| current | 17.9 | 11.5 |
| drop every wrong box (dup, other class, background, images without the class) | +4.6 | +3.8 |
| ... of which other class / images without the class / background | +2.3 / +0.7 / +0.5 | +1.7 / +0.7 / +0.3 |
| loose boxes (IoU 0.1-0.5) replaced by their object's box | +11.4 | +8.6 |
| correct boxes (IoU >= 0.5) made exact | +15.0 | +9.7 |
| all three together (ceiling with the objects already boxed) | 64.2 | 48.5 |
| GT objects with no detector box at IoU >= 0.1 (pooled over datasets) | 47 % | 77 % |
| ... whose centre a detection window covered | 46 of the 47 | 76 of the 77 |

- **Ranking is no longer the main loss** (+4.6 / +3.8 for a perfect removal of wrong boxes). The losses are objects the
  model never boxes, then box quality (AP50 is about twice AP50:95).
- **Never-boxed objects are listed-out, not unseen:** the search reached them. 71 % (8B) / 85 % (7B) of them are in
  units where the model returned fewer boxes than there are objects (median 27 objects in those images, vs 12 / 7 for
  found objects); 9 % / 6 % in units with no box at all (class not recognized: actions, orionproducts, dentalai,
  defect-detection). Their size is a median 8 % of the window side (found: 13 % / 17 %). Pooled counts are dominated by
  gwhd2021, recode-waste and x-ray-id.
- **On small images the method never zooms.** Windows are never smaller than 1,024 px and never upscaled (4.32), so an
  image of <= 1,024 px is one window at native size: 50 % of the units, and every unit of 8 datasets (aerial-airport,
  dentalai, flir-camera-objects, gwhd2021, orionproducts, water-meter, wildfire-smoke, x-ray-id).
- **Evidence that magnification helps (stored, not in the method):** `results/analysis/zoom_det/zoom_det_eval.py`
  (27B, second-look quadrants detected again upscaled to 1,536 px, ~1.7x, same prompt): DOTA 20 recall +13.2 points
  (large-vehicle 0.65 -> 0.84, storage-tank 0.89 -> 0.98) and higher precision, 3.2x image tokens; P&ID 40 unchanged
  (-0.1). This result had not been recorded here before.

### 4.40 Enlarging small detection windows (`--view-upscale`), dev test (2026-12-20)

**Why.** 4.39: the largest loss is objects the model never lists in crowded windows, and on images of <= 1,024 px the
method never zooms (one window at native size). A stored test (zoom_det) had shown +13 recall points on DOTA from
enlarging the same crop 1.7x.

**Change.** `--view-upscale` (off by default): a detection window whose image is smaller than `--view-side` (1,536 px)
is enlarged to it (LANCZOS) before the detection call. Only detection; windows, maps, verification and prompts are
unchanged; boxes are relative, so nothing else moves. A 640 px COCO image is sent at 1,536 px (2.4x).

**Test** (`results/analysis/upscale/`: `run.sh`, `compare.py` -> `compare.txt`). Qwen3-VL-8B, the RF20-VL 8B
configuration (image first, verification x attention share), each set without and with the option. New dev set
`data/coco_std` (`make_coco_std.py`): 20 COCO val2017 images outside the head-choice set, no crowd regions, standard
protocol over the 68 described classes (1,360 units, 52 with the class, mostly 1-2 objects). Criterion fixed before
the run: adopt only if COCO dense improves and the other three do not get worse.

| 8B, mAP50 (pipeline) | without | with `--view-upscale` | detection image tokens |
|---|---|---|---|
| COCO dense (73 units, >= 10 objects) | 0.270 | **0.371** | 6.0x |
| COCO standard sample (1,360 units; COCO AP50:95) | 0.555 (48.9) | **0.582 (50.0)** | 6.2x |
| DOTA 20 | 0.334 | **0.357** | 1.2x |
| P&ID 40 | 0.365 | **0.397** | 1.3x |

- Passes the criterion on all four sets. On the standard sample the final boxes drop from 153 to 92: the enlarged image
  gives fewer wrong boxes, not more (unlike the residual, 4.33).
- P&ID +0.03 and DOTA +0.02 are within the batch-mate noise of the verification (up to 0.06 on P&ID, 4.33): read them
  as "not worse". The clear gain is on small crowded images (COCO dense +0.10).
- Cost: 6x detection image tokens on small images, ~1.2x on large ones; verification unchanged.
- Next: RF20-VL with the 8B (`results/rf20vl_q3vl8b_up/run.sh`), test data, run once.

- **Related work (2026-10, preprint):** Shi, Gan, Jiang, "Why VLMs Miss Small Objects, and When Zooming In Is Safe"
  (arXiv 2610.09313; read through a fetch: first and last parts verbatim, middle summarized). Recall depends on S (visual
  tokens across an object's side) and L (content one call must cover); enlarging raises S without new information, and
  decomposition cannot lower recall if no view zooms out. FSC-147 counting upsampled to a 1,536 px long side: small
  objects +0.09 (GPT-5.6) / +0.08 (Claude Sonnet 5.5), large objects +0.02; no effect for fixed-grid models (Gemini 3.8,
  Gemma 4). They prefer native-pixel tiles when native pixels exist. No Qwen enlargement result in the parts read.
  Their data include construction drawings and FloorPlanCAD (overlap with our drawing work). Our S/L reading: the
  upscale raises S; gwhd2021 (+2.2 only, ~40 heads per image) looks L-limited.

### 4.41 Other RF20-VL results in the literature, and the cost of `--view-upscale` (2026-12-20)

**Published RF20-VL numbers** (mAP / AP50:95 x 100, All = mean of the 20 datasets). DetPO (arXiv 2603.23455, Tables
2, 3, 5; read from the paper): zero-shot specialists GroundingDINO 16.8, LLMDet 17.2, SAM3 16.3, MQ-GLIP 14.0, YOLO-E
13.4 (C + V); Qwen3-VL 30B-A3B 11.9 -> DetPO + VQA 21.6; Qwen2.5-VL 72B 10.4 -> 16.5; Gemini 3 Pro (C + I + V) 23.8 ->
DetPO + VQA 26.3; Qwen3-VL 8B LoRA 13.2; GroundingDINO fine-tuned on the 10 shots 33.4. DetPO uses the 10-shot training
images and asks one class per call (its single-class protocol). Soft prompting for Qwen3-VL-8B (arXiv 2609.11310,
preprint; Table 1 values from a summary of the page, not read verbatim): 8B class names + instructions 11.3, DetPO
re-evaluated in their single-call multi-class protocol 12.5, soft prompt (10-shot, ~7K trained parameters) 14.2, LoRA
14.2, GroundingDINO zero-shot 17.3, GroundingDINO 10-shot fine-tune 35.7. They note DetPO's per-class protocol is not
comparable to one call per image with all classes.

**Cost of `--view-upscale`** (`results/analysis/upscale/*/calls.json`; image tokens counted for mosaic + detection +
verification; the attention-map pass is extra and unchanged): COCO standard sample 1.69M -> 3.57M (2.1x; detection alone
6.2x), COCO dense 149k -> 232k (1.6x), DOTA 20 / P&ID 40 detection 1.2x / 1.3x.
- Units run class-major (`units = [(im, c) for c in classes for im in pool]`), so an image comes back for the next class
  long after its previous call. During the RF20-VL upscale run the server reused only 14 % of prompt tokens from its
  prefix cache (3.7M of 27.2M, vLLM metrics at 18:40). With `--image-first` the image opens the prompt, so asking every
  class of an image in a row could compute a whole-image window once per image instead of once per class. Not tested.

### 4.42 RF20-VL with `--view-upscale`: final results, 8B and 7B (2026-12-21)

Both runs: the model's earlier RF20-VL configuration (4.36 for the 8B, the 7B table before 4.39) plus `--view-upscale`,
nothing else changed. STANDARD protocol, 24,449 units, C+I class text, no labeled images. Scripts:
`results/rf20vl_q3vl8b_up/run.sh`, `results/rf20vl_q25vl7b_up/run.sh` (each reuses its model's earlier cache). Box dumps
are on the local scratchpad (`/tmp/claude-8651/s/568478372195/scratchpad/rf20vl_q{3vl8b,25vl7b}_up_dets`; not durable,
regenerable by a cache-only replay). AP50:95 x 100, maxDets 100:

| | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL 8B** | | | | | | | | |
| DetPO + VQA | 12.3 | 24.2 | 32.3 | 13.5 | 0.2 | 17.2 | 14.3 | 17.5 |
| ours, before upscaling | 16.4 | 18.6 | 30.4 | 11.1 | 0.4 | 21.2 | 17.8 | 17.9 |
| **ours + upscaling** | **28.4** | **25.3** | **32.6** | **18.6** | **2.1** | **23.3** | **20.4** | **22.3** |
| same boxes, verification-only score | 27.2 | 20.3 | 32.0 | 19.1 | 2.2 | 22.6 | 20.4 | 21.6 |
| **Qwen2.5-VL 7B** | | | | | | | | |
| DetPO + VQA | 9.4 | 17.3 | 23.4 | 7.2 | 0.0 | 12.8 | 8.8 | 11.9 |
| ours, before upscaling | 8.7 | 11.4 | 23.1 | 5.8 | 0.0 | 15.6 | 9.1 | 11.3 |
| ours + upscaling | 6.9 | 12.5 | 20.9 | 7.4 | 0.0 | 15.0 | 8.2 | 10.8 |
| same boxes, verification-only score | 7.6 | 10.2 | 20.9 | 10.1 | 0.2 | 13.9 | 8.5 | 11.0 |

Per dataset, 8B before -> after: aerial-airport 12.7 -> 26.6, all-elements 21.0 -> 34.0, water-meter 4.8 -> 25.2,
wildfire-smoke 20.2 -> 30.3, flir 21.7 -> 30.0, orionproducts 8.2 -> 15.4, trail-camera 46.3 -> 51.4, actions 12.2 -> 15.2;
paper-parts 16.2 -> 16.5, soda-bottles 20.4 -> 20.4; the only drop is the-dreidel-project 30.3 -> 28.0.
7B: water-meter 1.2 -> 7.2, all-elements 14.1 -> 15.8, actions 8.7 -> 10.2; drops on wildfire-smoke 10.6 -> 6.4,
trail-camera 38.0 -> 34.2, wb-prova 36.7 -> 33.4, lacrosse 22.4 -> 19.8, soda-bottles 7.2 -> 5.4 (errors.py numbers).

**8B.** 22.3 is above DetPO + VQA with the same model (17.5) on every domain, and above DetPO + VQA with Qwen3-VL 30B
(21.6). The attention factor still helps (21.6 verification-only -> 22.3), mainly on Document.

**7B: upscaling does not help (11.3 -> 10.8).** Offline checks on the dumps (scripts `results/analysis/rf20_errors/boxcount.py`,
`boxbias.py`, `negboxes.py`; error tables `results/analysis/rf20_errors/q25vl7b_up.txt`):
- Not a coordinate bug: for every GT, the best raw box has median centre ratio pred/GT 1.00 and the same width/height
  ratios before and after (pixel boxes are mapped back from the enlarged image correctly).
- The boxes do not get tighter. Median IoU of the best box per GT, 8B before -> after: aerial-airport .67 -> .77, flir
  .68 -> .76, water-meter .51 -> .70, wildfire .58 -> .66. 7B: aerial-airport .65 -> .62, flir .66 -> .66, wildfire
  .50 -> .39; only water-meter (311 px images) improves, .39 -> .56.
- The 7B lists fewer objects on flir (2.3 -> 1.5 raw boxes per positive unit; GT found at IoU >= .1: 1,754 -> 1,466) and
  boxes more negatives: share of negative units with a box, trail-camera 27% -> 33%, lacrosse 33% -> 40%, water-meter
  55% -> 68% (8B: 15% -> 11%, 26% -> 32%, 15% -> 23%).
- So the 8B's gain is tighter boxes (box counts barely change), and the 7B does not get them. This matches the
  model-dependence in arXiv 2610.09313 (upscaling gains differ by model). A plausible but untested reason: Qwen2.5-VL
  grounds in absolute pixels of the image it sees, Qwen3-VL in relative 0-1000 coordinates.

**Protocol note.** The 8B upscaling passed the dev check (4.40) before its RF20-VL run; the 7B was run on RF20-VL without
its own dev check. Whether upscaling is used with the 7B must be decided on the dev sets (COCO dense/std, DOTA 20, P&ID 40),
not on these test numbers.

**7B dev check (run after the RF20-VL numbers above; same sets and criterion as 4.40).** Script
`results/analysis/upscale_7b/run.sh`, summary `results/analysis/upscale_7b/compare.txt`. mAP50, base -> upscaled:

| set | Qwen2.5-VL 7B | (Qwen3-VL 8B, 4.40) |
|---|---|---|
| COCO dense (73 units) | 0.211 -> **0.129** | 0.270 -> 0.371 |
| COCO standard sample (1,360 units) | 0.624 -> 0.662 (AP50:95 51.4 -> 53.7) | 0.555 -> 0.582 |
| DOTA 20 | 0.067 -> 0.065 | 0.334 -> 0.357 |
| P&ID 40 | 0.063 -> 0.087 | 0.365 -> 0.397 |

- **The 7B fails the criterion on COCO dense (-0.082), so upscaling is not used with the 7B.** Its RF20-VL number stays
  11.3 (without upscaling); the decision comes from the dev set, and agrees with the test result.
- Same mechanism as on RF20-VL. COCO dense, raw detector boxes: the 8B makes fewer but tighter boxes when enlarged
  (16.1 -> 11.1 per unit, median IoU of the best box per GT .62 -> .78, GT found at IoU >= .5 33% -> 38%); the 7B makes
  fewer and looser boxes (7.4 -> 4.9 per unit, IoU .52 -> .43, GT found 23% -> 15%).
- Side finding: with this pipeline the 7B barely works on the large dense images (DOTA 20 0.067, P&ID 40 0.063, against
  0.334 / 0.365 for the 8B), while it is on par with the 8B on the sparse COCO sample.

### 4.43 Unit order for prefix-cache reuse (`--unit-order image`), first test (2026-12-21)

**Idea.** With the image first in every prompt, all questions about one image share a prefix. Units run class by class,
so on RF20-VL an image comes back only after hundreds of other calls and the vLLM prefix cache has evicted it (14% of
prompt tokens hit the cache in the 8B RF20-VL run). `--unit-order image` runs every class of one image in a row; same
units, same calls, other order. Script `results/analysis/unit_order/run.sh`, summary `compare.txt`: the COCO standard
sample (20 images x 68 classes, 1,360 units), 8B, RF20-VL configuration with `--view-upscale`, both runs from scratch,
server restarted (empty cache) before each; class order ran first.

| order | requests | prompt tokens | computed | cache hit | prefill time (summed) | request time (summed) | wall |
|---|---|---|---|---|---|---|---|
| class | 2,775 | 3.92 M | 1.72 M | 56% | 1,188 s | 2,206 s | 621 s |
| image | 2,776 | 3.92 M | 1.72 M | 56% | 572 s | 1,186 s | 501 s |

- Outputs agree: 1,340 of 1,360 units have identical final boxes; AP50:95 49.7 vs 50.1 (batching noise).
- **The test does not measure what it was meant to.** The cache hit rate is the same (56%) in both orders: the 20
  images fit in the server's KV cache (~160 k tokens), so class order loses nothing here. The expected saving needs
  more images than the cache holds, as on RF20-VL (hundreds per dataset).
- Image order was faster (prefill 0.48x, wall 0.81x) with the same computed tokens. The cause is not known, and the run
  order is confounded (class always ran first). Not a result until repeated in the other order.

**Second test: validation split with more images than the cache holds (2026-12-21).** Script
`results/analysis/unit_order/valid/run.sh`, summary `valid/compare.txt`. 100 images of the paper-parts **valid** split
(pages of ~1700x2200 px; annotations from `data/rf20vl/rf/paper-parts/valid`, converted to
`data/rf20vl_valid/paper-parts/valid_coco.json`) x 19 classes = 1,900 units, same 8B configuration with
`--view-upscale`, server restarted before each run, and the run order reversed (image order first).

| order | requests | prompt tokens | computed | cache hit | image-encoder cache hit | prefill (summed) | request time (summed) | wall |
|---|---|---|---|---|---|---|---|---|
| class | 7,403 | 12.22 M | 12.14 M | 0.7% | 27.7% | 6,711 s | 18,800 s | 3,070 s |
| image | 7,392 | 12.22 M | **5.08 M** | **58.4%** | 48.5% | **2,295 s** | 6,540 s | **2,135 s** |

- **Image order computes 0.42x the prompt tokens, with 0.34x the prefill time and 0.70x the wall time.** In class order
  the pages are evicted before the next class comes back (0.7% hit); in image order 58% of prompt tokens are reused.
  Image order ran first, so the gain is not a run-order effect. Wall time falls less than compute because the
  attention maps (GPU 2), DINO and the client-side work do not change.
- **Outputs are not bit-identical.** 1,352 of 1,900 units have identical final boxes; 1,085 units are empty in both
  runs and 9 are empty in only one; 25 units chose different windows (7 of them also differ in boxes). Of the class-order boxes, 50.8% have an
  IoU >= 0.99 match in the image-order run, 77.5% IoU >= 0.9 and 90.5% IoU >= 0.5. Most differences are shifts of one
  coordinate step (median 0.5 px, p90 1.4 px; one step of the 0..1000 grid is 1.7 px on these pages); verification
  probabilities of matched boxes differ by a median of 4e-4. This is numerical noise from reusing cached KV versus
  recomputing it, which then changes some generated boxes. Without a same-order repeat it is not measured whether this
  is larger than ordinary run-to-run noise. AP on this split is not meaningful (190 annotations on 175 images), but it
  does not move against image order (AP50:95 7.6 class vs 8.4 image).
- **Same-order repeat (run-to-run noise).** `run_repeat.sh` ran the image order a second time from scratch (out dir
  `image2`; same cost: 5.10 M computed tokens, 58% cache hit, 2,147 s wall). Agreement (`agree.py`, `agree.txt`):

  | pair | identical units | different windows | empty in only one | boxes matched IoU>=0.99 | IoU>=0.9 | IoU>=0.5 | mAP50 |
  |---|---|---|---|---|---|---|---|
  | image vs image2 (same order) | 1,359 | 18 | 7 | 53% | 80% | 94% | 0.256 / 0.243 |
  | class vs image | 1,352 | 25 | 9 | 51% | 78% | 91% | 0.238 / 0.256 |
  | class vs image2 | 1,355 | 21 | 6 | 52% | 78% | 92% | 0.238 / 0.243 |

  Changing the order moves the outputs about as much as running the same order twice: two runs of the same
  configuration already differ in ~540 of 1,900 units (concurrent batching on the server). The order adds at most a
  few points of box disagreement at IoU>=0.5, and the mAP50 spread between the two same-order runs (0.013) is larger
  than the gap between orders. **Image order is result-neutral within run-to-run noise and computes 0.42x the prompt
  tokens.**
- Not adopted retroactively: runs already reported keep class order. New runs can use `--unit-order image` and say so.

### 4.44 Why does upscaling hurt the 7B? Blur vs size test (2026-12-21)

**Question.** `--view-upscale` helped the 8B and hurt the 7B (4.42). Enlarging a window changes three things at once:
the picture gets blurry (no new detail), the 7B's pixel coordinates get larger, and the picture becomes more image
tokens. **Test** (`results/analysis/blur_test/`: `make_sets.py`, `run.sh`, `analyze.py`, `analyze.txt`): three versions
of the same pictures, **A** small and sharp (long side 640, LANCZOS down), **B** big and blurry (A enlarged to C's size,
what `--view-upscale` does), **C** big and sharp (long side 1536, down from the original). B and C have the same size,
coordinate range and token count; only sharpness differs. Pictures: 30 DOTA val crops of 1536x1536 with >= 10 objects
(1,633 objects, seed 0) and the RF20-VL **valid** images with long side >= 1536 of aquarium, lacrosse, wb-prova and
dreidel (125 images, 170 objects). Model alone: one detection call per (picture, class) on the whole picture
(`--max-depth 0 --gate none`), image-first prompt, box grammar, same verification, standard protocol; 8B and 7B.
"Raw" columns are the detector's boxes before verification (DETS_DUMP).

| model | set | version | AP50:95 | AP50 | raw: GT found (IoU>=0.5) | raw: IoU of hits | raw: negative units with a box |
|---|---|---|---|---|---|---|---|
| 8B | DOTA crops | A small sharp | 6.1 | 15.4 | 8.3% | 0.33 | 5.7% |
| 8B | DOTA crops | B big blurry | 18.6 | 28.6 | 13.6% | 0.56 | 6.0% |
| 8B | DOTA crops | C big sharp | 13.5 | 29.2 | 14.2% | 0.55 | 7.0% |
| 8B | RF20-VL valid | A | 23.8 | 31.4 | 61.2% | 0.89 | 39.7% |
| 8B | RF20-VL valid | B | 26.6 | 33.0 | 63.8% | 0.91 | 40.4% |
| 8B | RF20-VL valid | C | 25.7 | 32.7 | 64.4% | 0.90 | 40.2% |
| 7B | DOTA crops | A | 2.1 | 8.9 | 1.3% | 0.35 | 24.0% |
| 7B | DOTA crops | B | 3.4 | 7.5 | 2.8% | 0.48 | 29.2% |
| 7B | DOTA crops | C | 3.1 | 8.0 | 3.1% | 0.42 | 30.2% |
| 7B | RF20-VL valid | A | 21.2 | 29.6 | 51.2% | 0.83 | 49.7% |
| 7B | RF20-VL valid | B | 22.6 | 31.7 | 53.8% | 0.86 | 55.5% |
| 7B | RF20-VL valid | C | 21.1 | 28.7 | 50.0% | 0.82 | 54.0% |

- **Blur is not the cause.** B and C are close for both models on both sets (8B DOTA AP50 28.6 vs 29.2; 7B RF20-VL
  valid 31.7 vs 28.7, blurry ahead). The 8B's gain from upscaling is the gain from size, as the S/L paper predicts.
- **In this clean setting upscaling does not hurt the 7B either.** On DOTA planes (137 objects, ~14 per unit) its
  raw recall goes 6% (A) -> 20% (B) -> 24% (C); on the RF20-VL valid pictures B is the best version. On DOTA as a whole
  the 7B is near the floor (1-3% of objects found in every version), so that set says little about it. The RF20-VL
  valid sets are small (170 objects): per-dataset numbers are noisy and only the pooled row is read.
- **So the 7B's loss in 4.42 is not explained by blur or by size alone.** What this test does not have, and the
  losing runs had: real low-resolution photos (native 640 px JPEGs whose compression artefacts are enlarged; here A is
  a clean downsample of a high-resolution original), crowded scenes where the 7B works (COCO dense, ~27 objects per
  unit), and the full pipeline around the call (windows, attention score). Not tested yet.
- Side lesson: `run.sh` started the servers in the background and ended with a bare `wait`, which also waited on the
  servers; both sat idle 1.5 h after the runs ended until stopped by hand. Fixed (waits on the run PIDs only).

### 4.45 Why upscaling did not help the 7B on RF20-VL: offline breakdown of the two runs (2026-12-21)

Offline, from the box dumps of the 7B and 8B RF20-VL runs before and after `--view-upscale` (no model call). Scripts and
outputs in `results/analysis/upscale_7b_rf20/`: `per_dataset.py` (AP per dataset and how much the detection windows were
enlarged), `edges.py` (per GT object: found at IoU >= .5, IoU of the best raw box, signed error of each box edge;
units whose image is < 1536 px, so every window was enlarged), `counts.py` (raw boxes per unit, positive units with no
box, negative units with a box). The after-runs reused the before-runs' cache, so windows that were not enlarged give
identical answers; every difference comes from an enlarged window.

| datasets (by median enlargement of the enlarged windows) | 7B mean AP change | 8B mean AP change |
|---|---|---|
| 7 with strong enlargement (1.9x-4.8x: water-meter, dentalai, x-ray-id, aerial-airport, flir, wildfire, orionproducts) | +0.3 (water-meter +6.0, wildfire -4.2, the rest -0.9..+0.6) | +9.1 (aerial +13.9, wildfire +10.1, flir +8.3, water-meter +20.4) |
| 12 with mild enlargement (1.1x-1.5x: the large-photo datasets) | -1.1 (10 of 12 drop, by 0.1 to 3.8) | +2.1 (all-elements +13.0; the rest -2.3..+5.1) |

- **Where the 8B gains the most, the 7B gains almost nothing.** On the fully enlarged images (`edges.py`), GT found at
  IoU >= .5, before -> after: 8B aerial 42 -> 63%, wildfire 51 -> 67%, flir 50 -> 59%, water-meter 43 -> 84%, orion
  23 -> 32%; 7B aerial 27 -> 26%, wildfire 37 -> 25%, flir 36 -> 28%, orion 10 -> 10%, only water-meter 20 -> 50%.
  The 7B's boxes do not get tighter either (median IoU of hits aerial .65 -> .62, flir .66 -> .66, wildfire .50 -> .39),
  while the 8B's do (.67 -> .77, .68 -> .76, .58 -> .66). Box edges show no systematic shift for either model (median
  edge errors within a few % of the GT size before and after): not a coordinate problem.
- **The 7B's average drop (11.3 -> 10.8) comes from the mild-enlargement datasets.** A 1.1x-1.5x enlargement cannot
  plausibly make a large difference, but the 7B drops on 10 of these 12 datasets (about -1.1 AP on average), so a small
  negative effect is likely; run-to-run noise (4.43) explains part of each single drop but not the consistent sign.
- On the fully enlarged images the 7B leaves more positive units with no box (wildfire 8 -> 17%, flir 15 -> 22%) and
  boxes more negative units (trail-camera 25 -> 31%, water-meter 55 -> 68%, dentalai 76 -> 88%).
- **Reading.** The 8B turns the extra pixels into more objects found and tighter boxes; the 7B does not, on these
  photos. With 4.44: blur is not the cause, and on clean pictures (downsampled from high resolution) the 7B can use the
  extra pixels (DOTA planes 6 -> 20% found). Why it does not on the real RF20-VL photos is a property of the model that
  these outputs cannot pin down further.

### 4.46 RF20-VL baselines: the 8B alone matches the full method (2026-12-22)

**Setup.** `results/rf20vl_q3vl8b_base/run.sh`: Qwen3-VL-8B **alone**, one detection call per (image, class) on the
whole image (`--max-depth 0 --gate none`; longer side reduced to 1,536 px if larger), the same detection prompt as the
method (image first, box grammar), the same crop verification, score = verification. Standard protocol, 24,449 units,
C+I class text, `--unit-order image`. Two modes, one server (GPU 0): `whole`, then `whole_up` (+ `--view-upscale`,
reusing `whole`'s cache, so only enlarged pictures differ). Results `final_ap_whole.txt`, `final_ap_whole_up.txt`;
wall time 1 h 47 min and 1 h 03 min (the method's run: ~7 h). AP50:95 x 100:

| | Aerial | Document | Flora & Fauna | Industrial | Medical | Sports | Other | All |
|---|---|---|---|---|---|---|---|---|
| DetPO base (C+I), their pipeline | 7.1 | 7.3 | 24.8 | 9.3 | 0.2 | 10.2 | 10.9 | 11.4 |
| DetPO + VQA | 12.3 | 24.2 | 32.3 | 13.5 | 0.2 | 17.2 | 14.3 | 17.5 |
| **8B alone, our prompt + verification** | 16.7 | 18.4 | 32.7 | 15.1 | 0.5 | 19.4 | 18.0 | **18.8** |
| **8B alone + upscaling** | 27.7 | 23.8 | 34.0 | 22.8 | 2.3 | 20.5 | 21.2 | **23.0** |
| our method, before upscaling (4.36) | 16.4 | 18.6 | 30.4 | 11.1 | 0.4 | 21.2 | 17.8 | 17.9 |
| our method + upscaling (4.42) | 28.4 | 25.3 | 32.6 | 18.6 | 2.1 | 23.3 | 20.4 | 22.3 |

- **The search (attention maps, DINO groups, mosaic, windows, attention score) adds nothing on RF20-VL on average.**
  The model alone with the same prompt, verification and upscaling gets 23.0 against the method's 22.3, at a fraction
  of the cost; without upscaling, 18.8 against 17.9. The gap is within plausible run-to-run noise (4.43); the point is
  that the method does not beat the baseline.
- **Where the gains over DetPO come from:** the prompt with the image first and the box grammar plus crop verification
  (11.4 in DetPO's pipeline -> 18.8 here, same model alone), and upscaling small pictures (18.8 -> 23.0).
- Per dataset (method + upscaling vs alone + upscaling): the method is ahead on wildfire-smoke +5.5, soda-bottles +5.2,
  actions +3.0, lacrosse +2.7, all-elements +2.5; behind on defect-detection -8.6 (14.7 -> 6.1), the-dreidel-project
  -6.9, aerial-airport -4.1, water-meter -3.7, aquarium -3.5, new-defects-in-wood -3.5, trail-camera -2.9. The large
  losses are on large-photo datasets (defect-detection 4000 px, dreidel 4032 px, aquarium 2048 px), where the method
  searches only the windows of the chosen group; on small pictures the method's window is the whole picture, so there
  the difference is the prompt wording (zoom-level text and leaf note vs "the whole image"), the attention factor in
  the score, and noise. Not analysed yet (to be done on the valid split, not on test).
- RF20-VL is mostly small or medium pictures with objects that are not tiny. Whether the search pays off where it was
  designed for (very large images with tiny objects: DOTA, P&ID) needs the same baseline there (whole image +
  upscaling vs the method); the earlier comparisons (4.9, 4.10, 4.24) were against the recursive full search, not this.

### 4.47 `--bg-collage`: the search's pieces on one canvas; timing check on 10 large DOTA images (2026-12-22)

**Idea (the user's).** Keep the search (DINO + attention -> mosaic -> the chosen group's pieces) but, instead of one
detection call per window, cut the pieces out at full resolution and place them side by side on canvases of at most
`--view-side` (1,536 px), separated by 16 px gray bars (`--collage-gap`); nothing is shrunk. One detection call per
canvas; the prompt says the image is several regions placed side by side. Each box goes back to the piece that holds
>= 90% of its area, then to the image; a box across pieces or bars is dropped. Pieces are the group's areas after
`--bg-cover` (no `--bg-pack`, no `--bg-leaf-min`). Verification and score unchanged. Code: `run_collage` in
`recursive_zoom.py`; `COLLAGE_VIS=1` saves each canvas.

**Timing check** (`results/analysis/collage/`: `run.sh`, `compare.py`, `compare.txt`): 10 DOTA val images with both
sides >= 3,000 px (4,000-8,204 px; `data/dota_v10_full/val/dota_val_big10.json`, seed 0) x 15 classes = 150 units,
standard protocol, 8B, image-first prompt, `--view-upscale`, `--unit-order image`. The collage run reuses the method
run's maps and mosaics (cache), so its wall time excludes them (maps 394 s and mosaics 136 s of summed worker time in
the method run, ~3.5 s per unit).

| configuration | wall | detection calls | detection image tokens | server request time (summed) | mAP50 |
|---|---|---|---|---|---|
| whole image (reduced to 1,536 px) | 76 s | 150 | 0.31 M | 239 s | 0.039 |
| method (windows) | 1,263 s | 2,429 | 5.01 M | 5,884 s | 0.189 |
| collage | 827 s (+ maps, mosaics) | 1,729 | 3.35 M | 3,653 s | 0.202 |

- **On large images the search is what makes detection work:** the whole image reduced to 1,536 px gets mAP50 0.039,
  the search ~0.19-0.20 (10 images, 277 objects: indicative only). This is the case RF20-VL lacks (4.46).
- **The collage cuts the detection cost by about a third** (calls -29%, image tokens -33%, server time -38%) with
  similar mAP50 on this tiny sample. 7,240 pieces on 1,729 canvases (4.2 per canvas; 34% of canvases hold a single
  piece, because `--bg-cover` pieces can reach 1,536 px); 3 boxes dropped for crossing pieces.
- Per large image (15 classes): method ~2 min, collage ~1.4 min plus the maps and mosaics; the whole image ~8 s.
- Not yet measured: accuracy on enough data (DOTA 20 / P&ID 40 / COCO with negatives) and against whole + upscaling.

### 4.48 `--bg-collage` dev check: not adopted; the search is essential on large images (2026-12-22)

(The P&ID 40 collage row below used another DINO scale than the method; see the correction at the end of 4.49.)

`results/analysis/collage_dev/` (`run.sh`, `compare.py`, `compare.txt`). Same four dev sets and configuration as 4.40
(8B, image first, verification x attention, `--view-upscale`); the method's runs are `results/analysis/upscale/{set}_up`.
Per set: the model alone on the whole image (`--max-depth 0 --gate none`, + upscaling) and the method with
`--bg-collage` (reusing the method's maps and mosaics). Criterion fixed before: adopt the collage if its mAP50 is at
least the method's on every set while costing less.

| set | whole image + upscaling | method (windows) | collage |
|---|---|---|---|
| COCO dense (73 units) | 0.366 | 0.371 | 0.342 |
| COCO standard sample (1,360 units) | 0.576 (AP50:95 50.0) | 0.582 (50.0) | 0.446 (34.0) |
| DOTA 20 | **0.141** | **0.357** | 0.256 |
| P&ID 40 | **0.000** | **0.397** | 0.211 |

Detection calls / image tokens, method -> collage: COCO dense 73 / 0.12 M -> 73 / 0.10 M; COCO std 1,360 / 2.25 M ->
1,360 / 2.01 M; DOTA 20 130 / 0.26 M -> 108 / 0.21 M; P&ID 40 588 / 1.20 M -> 669 / 1.26 M.

- **The collage is not adopted:** it loses on every set (DOTA 20 -0.10, P&ID 40 -0.19, COCO std AP50:95 50.0 -> 34.0)
  and is not cheaper on P&ID (3,935 small pieces on 669 canvases). Likely reasons, not analysed: the pieces are cut
  tight (no `--bg-leaf-min` context, no packing of neighbours), so objects at piece edges are cut or dropped (59 boxes
  on DOTA 20 and 119 on P&ID 40 crossed pieces), and the stitched canvas is an unnatural image. The option stays in the
  code, off by default.
- **The search is essential on large images:** the whole image reduced to 1,536 px gets 0.141 on DOTA 20 (method
  0.357) and 0.000 on P&ID 40 (method 0.397); on 10 large DOTA images 0.039 vs 0.189 (4.47). On small images (COCO) the
  whole image and the method are equal (0.366 vs 0.371; 0.576 vs 0.582), as on RF20-VL (4.46).

### 4.49 `--bg-pieces`: the collage's pieces, each in its own call; context is what makes the windows work (2026-12-22)

Control for 4.48 (asked by the user): the same pieces as `--bg-collage` (the chosen group's areas after `--bg-cover`, no
`--bg-pack`, no `--bg-leaf-min`), each in its own detection call at the image's own scale (enlarged only by the whole
image's upscaling factor, so a piece of a 640 px COCO image is seen at the same 2.4x as the whole image). Same dev sets
and cache as 4.48; `results/analysis/collage_dev/run_pieces.sh`, `compare.txt`. mAP50 (detection calls):

| set | whole image | method (windows) | collage | separate pieces |
|---|---|---|---|---|
| COCO dense | 0.366 (73) | **0.371** (73) | 0.342 (73) | 0.354 (104) |
| COCO standard sample | 0.576 (1,360) | **0.582** (1,360) | 0.446 (1,360) | 0.518 (2,171) |
| (COCO std AP50:95) | 50.0 | **50.0** | 34.0 | 36.7 |
| DOTA 20 | 0.141 (20) | **0.357** (130) | 0.256 (108) | 0.322 (406) |
| P&ID 40 | 0.000 (40) | **0.397** (588) | 0.211 (669) | 0.144 (3,935) |

- **Separate tight pieces also lose to the method on every set**, so the main cause of the collage's loss is the tight
  cut, not the stitching: the method's windows keep context around the group's areas (at least 1,024 px of the image,
  `--bg-leaf-min`, and neighbouring areas packed into one window, `--bg-pack`), and that context is what the detector
  needs. Without it objects at the edge of a piece are cut and the model sees fragments.
- Stitching costs more on DOTA (0.322 -> 0.256) and COCO std (0.518 -> 0.446); on P&ID it is better than separate
  pieces (0.211 vs 0.144), where the separate pieces are tiny (3,935 calls) and the canvas at least shows neighbours.
- Neither option is adopted; both stay in the code, off by default.
- **Correction (found while writing the 4.52 script): the P&ID 40 rows of the collage and the separate pieces (4.48 and
  4.49) are not comparable.** `collage_dev/run.sh` and `run_pieces.sh` passed the P&ID set's options before the method's,
  so the method's `--bg-scale 1.0` overrode P&ID's `--bg-scale 0.5` (argparse keeps the last value). Those two runs
  computed new DINO groups at another scale (other groups and more areas: e.g. 34 instead of 9 windows for valve on
  Synthetic/193), while the method's run used 0.5. The COCO and DOTA rows are unaffected (their set options do not
  repeat any of the method's), and both options lose to the method there, so the decision (not adopted) stands; only
  the P&ID numbers (0.211, 0.144, 3,935 calls) are invalid. The 4.51 script passes the set options last and is correct.

### 4.50 Why the search loses to the whole image on large photos (RF20-VL valid split)

Question: on RF20-VL test the search lost to the whole image (+ upscale) on large photos with large objects
(defect-detection -8.6, dreidel -6.9, aquarium -3.5, new-defects -3.5; 4.46). Diagnosed on the **valid** split of
those four datasets (155 images, 830 units, standard protocol, Qwen3-VL-8B, image-first, `--view-upscale`,
`--unit-order image`), whole image vs the full method. Script `results/analysis/rf20_valid_search/analyze.py`, output
`analyze.txt`. An object counts as found if a raw detector box has IoU >= 0.5 with it. For objects the whole image
finds and the search misses: `outside` = centre in no detection window (search looked elsewhere), `cut` = centre in a
window but the object is not fully inside any window, `inside` = fully inside a window and still missed.

| valid set | AP50:95 whole / method | AP50 whole / method | windows per unit | found: both / whole only / search only / neither | whole-only: outside / cut / inside |
|---|---|---|---|---|---|
| defect-detection | 14.9 / 3.7 | 28.7 / 15.9 | 5.8 | 10 / 12 / 4 / 14 | 2 / 9 / 1 |
| the-dreidel-project | 32.5 / 18.1 | 38.4 / 25.6 | 4.1 | 28 / 14 / 4 / 14 | 2 / 9 / 3 |
| aquarium-combined | 27.8 / 19.7 | 35.8 / 30.8 | 2.0 | 23 / 6 / 8 / 13 | 3 / 2 / 1 |
| new-defects-in-wood | 21.7 / 8.2 | 34.9 / 15.0 | 2.4 | 25 / 3 / 4 / 18 | 1 / 2 / 0 |
| all | | | | 86 / 35 / 20 / 59 | 8 / 22 / 5 |

- The valid split reproduces the test-split loss on all four sets, so it is a property of the method, not test noise.
- **Main cause: the window cuts the object (22 of 35, 63%).** For the cut objects the object's side is a median
  1.5-1.9x the side of the window that holds its centre: the object is **larger than the window**, so no window at
  full resolution can contain it. Object sizes in these valid sets (longest side): defect-detection median 1378 px,
  52% > 1024 px, 35% > 1536 px; dreidel 25% / 15%; aquarium 20% / 5%; new-defects 8% / 4%. Windows are 1024-1536 px
  (`--bg-leaf-min 1024`, `--bg-cover 1536`), so on 4000 px photos large objects are split across windows and the
  detector returns partial boxes (misses at IoU 0.5 and extra false positives). The whole image (reduced to 1536)
  shows them complete.
- Wrong region (`outside`, 8, 23%) and plain detector misses (`inside`, 5, 14%) are minor.
- Where the search wins (search only, 20 objects) is small objects, as on DOTA / P&ID (4.48).
- Consequence: the fixed full-resolution window size is the problem on large objects, not the region choice. The
  region extent (attention blob / DINO group) is known at inference time, while the object size is not; any fix must
  use the region extent or the image, never the object size. Not tested.

### 4.51 `--bg-area-view`: also detect each large area whole (not adopted)

Fix for 4.50 (objects larger than a window are cut): with `--bg-cover`, an area of the chosen group larger than
`--bg-cover` (1536 px) is still covered by full-resolution windows, and is **also** detected once as a whole (one
window = the area's box, reduced to `--view-side`). It uses the area's extent (known at inference), never the object
size. Everything else is the method's; `--cache-from` the method's runs, so only the area views are new calls. Script
`results/analysis/area_view/run.sh`, comparison `compare.py` / `compare.txt`. COCO was not run: its images are
<= 640 px, so no area can exceed 1536 px and the result is identical by construction.
Criterion (fixed before the run): adopt if the mean AP50:95 over the four valid sets goes up and neither DOTA 20 nor
P&ID 40 mAP50 drops by more than 0.01.

| set | whole image | method | method + area view | area views |
|---|---|---|---|---|
| defect-detection valid (AP50:95 / AP50) | 14.9 / 28.7 | 3.7 / 15.9 | 7.5 / 20.0 | 187 (117 of 124 units) |
| the-dreidel-project valid | 32.5 / 38.4 | 18.1 / 25.6 | 22.1 / 31.5 | 237 (133 of 288) |
| aquarium-combined valid | 27.8 / 35.8 | 19.7 / 30.8 | 19.7 / 30.8 | 58 (48 of 228) |
| new-defects-in-wood valid | 21.7 / 34.9 | 8.2 / 15.0 | 9.6 / 18.0 | 107 (59 of 190) |
| **mean AP50:95, valid** | **24.2** | **12.4** | **14.7** | |
| DOTA 20 (mAP50) | 0.141 | 0.357 | 0.348 | 10 |
| P&ID 40 (mAP50) | 0.000 | 0.397 | **0.379** | 57 |

- **Not adopted:** P&ID 40 drops 0.018 (> 0.01). With the cache only the area views are new, so the drop is the
  effect of the added boxes, not run-to-run noise. The option stays in the code, off by default.
- **It does fix what 4.50 found.** Final boxes matched at IoU 0.5 (pycocotools, maxDets 100), whole / method / area
  view: defect-detection 22 / 14 / 23 of 40 GT, dreidel 42 / 32 / 41 of 60, aquarium 29 / 31 / 31 of 60, new-defects
  28 / 28 / 30 of 50. With the area view the search finds as many objects as the whole image.
- **The remaining gap on these sets is precision / ranking, not recall.** Final boxes, whole / area view:
  defect-detection 172 / 353, dreidel 202 / 294, new-defects 214 / 373 (more windows, more false boxes). Offline
  rescoring of the dumps (`verify_only_valid.py`; it reproduces the online numbers): with the verification score
  alone the area-view run gives aquarium 27.5, defect 4.6, new-defects 19.2, dreidel 22.5 (mean 18.5) vs 14.7 with
  verification x attention share. On these large-photo sets the attention share ranks the boxes worse (it helped on
  RF20-VL test overall, 4.42), and the extra windows add false boxes. Whole image: 24.2.

### 4.52 `--bg-ctx`: detection window relative to the region instead of the fixed 1,024 px minimum (not adopted)

The user's idea: the search removes the tokens that do not matter and spends the budget on zoom, with no fixed window
size besides the budget per call. The method's detection window had a fixed minimum side (`--bg-leaf-min 1024`, never
studied: 4.1 already noted it caps the savings, pending item 6), so on a 640 px photo the window is the whole photo
and the search removes nothing. `--bg-ctx 0.5` replaces it: each window's side becomes 2x its own longest side (the
region fills the central half), never more than the budget `--view-side` 1536 (a window is never reduced), inside the
image; `--view-upscale` then enlarges it to 1536. Everything else is the method's (cache from
`results/analysis/upscale/{set}_up`). Script `results/analysis/ctx_window/run.sh`, `compare.py`, `compare.txt`.
Criterion fixed before: adopt if COCO dense mAP50 goes up vs the method and no other set drops by more than 0.01.

| set (mAP50; detection calls; detection image tokens) | whole image | method | relative window |
|---|---|---|---|
| COCO dense | 0.366; 73; 0.12 M | 0.371; 73; 0.12 M | 0.371; 73; 0.12 M |
| COCO standard sample | 0.576; 1,360; 2.25 M | 0.582; 1,360; 2.25 M | 0.616; 1,360; 2.33 M |
| (COCO std AP50:95) | 50.0 | 50.0 | 52.9 |
| DOTA 20 | 0.141; 20; 0.04 M | 0.357; 130; 0.26 M | **0.314**; 130; 0.29 M |
| P&ID 40 | 0.000; 40; 0.07 M | 0.397; 588; 1.20 M | **0.346**; 588; 1.35 M |

- **Not adopted:** COCO dense is unchanged and DOTA 20 (-0.043) and P&ID 40 (-0.051) drop.
- **COCO dense: identical.** In a crowded photo the class's region is the whole photo, so there is nothing to remove
  (zoom per window, median 2.40 in both).
- **COCO std: practically unchanged.** 256 of 1,360 units got a smaller window (more zoom), but 246 of them have no
  object of the class and gave the same output; only 10 units have different final boxes (one false box of 0.202
  removed, the rest moved by a few units). The +2.9 AP50:95 comes from those one or two boxes in a sample with few
  objects per class, so it is not evidence either way.
- **DOTA 20 and P&ID 40: the windows got larger, not smaller.** The old minimum gave a region of 600 px a 1,024 px
  window; 2x the region gives 1,200-1,536 px. Windows grew in 13 of 20 DOTA units and in all 40 P&ID units (zoom per
  window, mean, 1.14 -> 1.07 and 1.15 -> 1.03). On DOTA the same objects are found (342 -> 345 verified boxes at IoU
  >= 0.5) but the final boxes go from 1,416 to 1,824 (P&ID 513 -> 613): larger, more overlapping windows add false and
  duplicate boxes, and precision drops.
- Reading: a 2x margin is too much context on large images; the margin was fixed before without evidence. On these dev
  sets the search has room to remove tokens mainly on large images (on COCO the region is the whole photo or the class
  is absent). The option stays in the code, off by default.

### 4.53 Smaller relative margins for `--bg-ctx`: none beats the fixed 1,024 px window (not adopted)

Follow-up of 4.52 (asked by the user): the same relative window with smaller margins, halving: `--bg-ctx 0.25` (window
= 1.5x the region) and `0.125` (1.25x); no margin at all is the tight cut that lost in 4.49. Everything else as 4.52
(set options passed last, so P&ID keeps `--bg-scale 0.5`). Script `results/analysis/margin_study/run.sh`,
`compare.py`, `compare.txt`. Criterion fixed before: a margin is adopted only if both DOTA 20 and P&ID 40 mAP50 go up
by more than 0.01 vs the method and neither COCO set drops by more than 0.01.

| set (mAP50) | method (fixed 1,024 px minimum) | margin 0.5 (2x) | margin 0.25 (1.5x) | margin 0.125 (1.25x) |
|---|---|---|---|---|
| COCO dense | 0.371 | 0.371 | 0.372 | 0.377 |
| COCO standard sample | 0.582 | 0.616 | 0.604 | 0.634 |
| (COCO std AP50:95) | 50.0 | 52.9 | 51.0 | 52.1 |
| DOTA 20 | **0.357** | 0.314 | 0.306 | 0.346 |
| P&ID 40 | **0.397** | 0.346 | 0.340 | 0.325 |
| final boxes DOTA 20 / P&ID 40 | 1,416 / 513 | 1,824 / 613 | 1,747 / 604 | 1,617 / 598 |
| zoom per window, mean, DOTA 20 / P&ID 40 | 1.14 / 1.15 | 1.07 / 1.03 | 1.12 / 1.06 | 1.17 / 1.11 |
| detection image tokens, P&ID 40 | 1.20 M | 1.35 M | 1.35 M | 1.35 M |

- **Not adopted: every relative margin loses to the fixed 1,024 px window on DOTA 20 and P&ID 40.** On P&ID it gets
  worse as the margin shrinks (0.346 -> 0.340 -> 0.325). The relative windows are square (both sides >= the margin x the
  longest side), so they also cost more image tokens.
- **The COCO gains are not evidence.** With margin 0.125 only 37 of the 1,360 standard-sample units change their final
  boxes (57 -> 54 boxes); the sample has 110 objects over 68 classes, so two or three boxes move the class-averaged AP
  by points. COCO dense: 23 of 73 units change, +0.006.
- Interpretation, not tested: on DOTA and P&ID the objects have nearly constant pixel size (vehicles at one ground
  resolution, symbols at one drawing scale), so the context the detector needs is roughly a fixed number of pixels
  around them, not proportional to the region the search found. A region-relative margin makes small regions too
  tight and large regions too wide (more false and duplicate boxes).
- For the paper this answers "why 1,024 px": among the alternatives tested (tight pieces 4.49, relative margins 0.5 /
  0.25 / 0.125) the fixed context size is best on the large-image sets. A sensitivity table of the fixed size itself
  (e.g. 768 / 1,024 / 1,536, pending item 6) has not been run.

### 4.54 Held-out images for the large-image test: what development has already used (2026-12-22)

The paper's large-image story (DOTA and P&ID) needs test images that no development run has touched. Audit of every
`preds.jsonl` under `results/`: the `stem` field of all units in runs that contain DOTA or P&ID units.
- **DOTA-v1.0 val** (`data/dota_v10_full/val`, 458 images): **455 used** in development (150 runs; 485 distinct stems
  including tile-named stems of earlier crops). DOTA val is a dev set.
- **P&ID `split_test`** (`PID2Graph/Complete/split_test_coco.json`, 162 images): **all 162 used** (90 runs). Dev set.
- **P&ID `split_train`** (600 images: Dataset PID 396, PID2Graph Synthetic 195, OPEN100 9): **no results run used it**,
  but 32 of its images (and 17 of split_test's) are in `learned_grounded_split/cropped`, the cropped plans that
  `attention_maps.py` writes for the images it processes in that folder, which also holds the learned class descriptions
  (`descriptions.json`, `history.json`). So these 49 images likely informed the descriptions. Untouched: 568 images.
- **The dev checks used for adopt/reject decisions are drawn from these same images:** DOTA 20 from DOTA val
  (`results/problem/sub20/units.txt`), P&ID 40 from `split_test`. Decisions such as `--view-upscale`, the 1,024 px
  minimum window and the rejected window variants (4.40, 4.48-4.53) were taken on them.
- **DOTA-v1.0 test** (`data/dota_v10_full/test/images`, 937 images): never used; **labels are not public**, scoring needs
  the official evaluation server (Task2, horizontal boxes, VOC-style mAP; https://captain-whu.github.io/DOTA/tasks.html).
- **DOTA-v1.0 train** (1,411 images): not downloaded, never used, labels public. The method has no training step, so
  these are unseen images for it.
- Disk: the home disk has 4.6 GB free; the local root disk has 61 GB.

Which held-out set the paper uses is the user's decision (pending).

## 5. Caveats

- **Mosaic tokens were over-counted until 2026-12-17.** They were counted with 28 px patches (the Qwen2.5-VL size)
  instead of 32 px like every other call, which overstates the mosaic by ~31% (e.g. DOTA val mosaic 1.24 M → ~0.95 M).
  This overstated our cost, not the baselines'. It is fixed in `recursive_zoom.py`; the numbers in this file are as
  logged.

- **TAD maps are not in the token counts.** Each map is a 27B forward at 2048 px, computed once per (image, class).
  Reusing the image prefill across classes would reduce this to one forward per image.
- **Some results come from small subsets** (40 DOTA images, 40 P&ID units, 5 images per RF20-VL dataset). The dense-scene
  analysis uses the full DOTA val, but only units with ≥ 20 instances.
- **Ground-truth convention.** Boxes are horizontal hulls of the DOTA polygons; "difficult" objects are excluded, as in
  the official evaluation.
- **Excluded units.** Two units where generation looped were excluded from timing and mAP:
  - small-vehicle on dota_0304 (hundreds of hallucinated boxes per window);
  - small-vehicle on dota_0242 (> 40 min, no small vehicles in the ground truth).
- **"Coverage" is an upper bound** on what detection can find inside the selected regions. It is not recall of the
  detector.

## 6. Benchmarks (decided scope: many instances per image, high resolution)

| dataset | status |
|---|---|
| **DOTA v1.0** | Downloaded in full: val with labels (458 images, 26,944 objects, long side median 2145 px) and test images (937, no public labels). The 40-image subset is a strict subset of the new val with identical file names. |
| **SODA-A** | Not downloaded yet. 2,513 images (~4761×2777 px), ~350 objects per image, 9 classes, public test labels; splits 1067 train / 576 val / 870 test; ~11 GB in a single image archive. |
| **PID2Graph** | Available. |
| **FloorPlanCAD** | Checked 2026-12-17, does not fit the scope. Test split from the Voxel51 mirror of the official PNGs (`data/floorplancad/voxel51/`; the official Google Drive link hit its download quota): 5,308 images of 1000×1000 px. Median 3 thing objects per image (p90 20); 18% of images have none. Median 2 objects per (image, class) unit; 12% of units have ≥ 5. Median symbol long side 90 px (9% of the image side). Small images with few large symbols. |
| out | V*Bench, the small-image RF20-VL datasets, SKU-110K (~1 MP images), DIOR |

## 7. Next steps

1. Done: mosaic × attention is integrated in `recursive_zoom.py` (`--bg-choose combo`).
2. Done: 3 localization heads frozen from RF20-VL (4.6b).
3. Done: full DOTA val (4.9) and full P&ID test (4.10) with dynamic windows and the full search.
3a. Done: per-stage error analysis on both datasets (4.11).
4. Done: the map forward stops at the last needed layer (4.6b).
4a. Use the "whole image" prompt when a window covers the whole image; on dense units, shrink the detection window when the
   first answer is crowded (vehicles).
4b. Choose a second group when the class spreads over several groups (ship).
5. Recover the points lost to batched verification (batches of 4, or 336 px tiles).
6. Study the detection leaf size (`--bg-leaf-min` 1024 → 768 / 512) and the ~38% duplicate boxes from overlapping leaves.
7. SODA-A.
8. Baselines for the paper:
   - Qwen without zoom;
   - full search;
   - an attention-only zoom (HiDe/ZoomEye adapted to detection);
   - GroundingDINO / OWLv2.

## 8. Where things are

- **Scripts:**
  - `problem_coverage.py`, `problem_area.py`, `problem_vis.py`: the problem analysis;
  - `mosaic_select.py`, `mosaic_lib.py`: mosaic selection (offline and inside the pipeline);
  - `heads_probe.py`: per-head maps and head selection (Kang, GT of another dataset, ceiling);
  - `rf20_heads.py`: head selection on RF20-VL (the frozen heads);
  - `problem_sel_eval.py`: window and leaf coverage;
  - `dota_full_to_coco.py`: DOTA val conversion.
- **Pipeline options added** (all off by default):
  - `--neg`: standard protocol;
  - `--n-images`, `--min-inst`, `--skip-unit`: unit selection;
  - `--bg-cover S`: dynamic, shape-following windows for blobs larger than S px;
  - `--bg-union-attn`: also select the attention's own top group when the mosaic × attention choice differs (4.25;
    negative, off by default);
  - `--coords abs`, `--det-prompt qwen25`, `--token-px 28`: Qwen2.5-VL detection (pixel coordinates, the model's own
    grounding prompt) and its token size (4.26);
  - `--split-detect`: detect each leaf window in its 4 quadrants instead of as a whole;
  - `--cont-rounds N`: list continuation in the same conversation (N = safety cap on rounds);
  - `--second-look quad|quad-yn|flip`: each leaf detection window is seen again (4 quadrants always, quadrants
    filtered by group and Yes/No, or mirrored);
  - `--map-heads <json> --map-n-heads 3 --bg-map mean`: map from the frozen localization heads;
  - `--domain image`: generic prompts;
  - environment variables `BG_DUMP`, `BG_DUMP_ONLY`, `BG_FORCE_GROUPS`, `BG_STOP_AFTER_ASK`: offline analysis;
  - environment variables `CACHE_ONLY` (replay with no model call: a cache miss returns nothing; `CACHE_ALLOW` lists
    call types still allowed) and `DETS_DUMP` (every box before the final NMS with its source region and confidence,
    per-quadrant Yes/No and per-call tokens); `MASKED_YN` (with `DETS_DUMP`): Yes/No of each first-look window with
    the boxes already found covered; `COUNT_Q` (with `DETS_DUMP`): a separate count question on each first-look window,
    same image as the detection; `MASKED_DET` (with `DETS_DUMP`): detection again on each first-look window with the
    first-look boxes covered (new conversation, same prompt and resolution); `ZOOM_DET` (with `DETS_DUMP`): each
    second-look quadrant detected again upscaled to `--view-side`; `COUNT_DET` (with `DETS_DUMP`): count → detect →
    "list the missing ones" in one conversation per first-look window.
- **Results:**
  - `results/analysis/gate_sim/agree_gate.py` + `replay_full.sh`: two views + vote (4.22);
  - `results/analysis/cross_class/` (`cross_class.py`, `fp_oracle.py`) and `results/analysis/gate_sim/count_gate.py`:
    cross-class arbitration, AP cost per FP type, second-look gate in object units (4.23);
  - `results/analysis/selection/` (`dump.sh`, `dump_full.sh`, `analyze.py`, `selection_<set>.json`): why objects are
    lost at selection, the candidate group-union rules and the per-unit diff of the end-to-end test (4.25);
  - `results/problem/`: dense-scene analysis, mosaic and leaf runs;
  - `results/large/`: DOTA subset and standard protocol;
  - `results/pid_rec/`: P&ID;
  - `results/heads/`: localization heads (per-head maps, mosaics, end-to-end DOTA 20 and P&ID 40; head lists in
    `heads3_for_dota.json`, `heads3_for_pid.json`);
  - `results/fullset/`: full DOTA val and P&ID test runs (`run_din.sh`: DOTA dynamic; `run_pid_din.sh`: P&ID dynamic +
    full resume; `run_pid_din_resume.sh`: P&ID dynamic resume after the OOM);
  - `results/figures/`: explanatory figures of the dynamic method (`make_figures.py`; example data from
    `dump_examples.sh`, replayed from cache): DINOv2 groups (fig1), full search vs dynamic on one DOTA and one P&ID
    image (fig2), full-set mAP and cost (fig3), per-class AP50 (fig4);
  - `results/analysis/`: per-stage error analysis (`err_stage.py`, `ap_iou.py`, `trunc_hist.py`) and the DOTA full-search
    replay with confidences (`dota_full_replay/`); `results/analysis/gate_sim/`: offline second-look gate analysis
    (`replay.sh`, `simulate.py`, dumps and `*_sim.json`);
  - `results/cost/`: 5 and 20 dense-unit comparisons of current windows, dynamic windows and full search;
  - `results/heads/rf20/`: frozen RF20-VL heads;
  - `results/rf20/`: RF20-VL;
  - `results/vstar/`: V*.
  - `results/analysis/resid/`: attention-residual refinement tests (4.33).

## 9. Positioning: a training-free search for exhaustive detection

Framing agreed on 2026-12-19 for the paper. The method is a **search** over the image (which areas, how many windows,
where), done **without training**: no weight update and no labeled images of the target domain.

| family | examples | what it does |
|---|---|---|
| trains the zoom (SFT / RL) | V*/SEAL, DeepEyes, Chain-of-Focus, Mini-o3; for detection, Active-o3 | updates the model's weights so it learns where to zoom |
| training-free, for VQA | ViCrop, ZoomEye, HiDe | looks for one region to answer a question about one or a few objects |
| no weight training, but labeled data | DetPO | optimizes the prompts with labeled images of the domain |
| **ours** | — | training-free, no labels of the target domain, and the search serves **exhaustive detection**: it must find every instance of a class and decide by itself how many windows to use and where (DINOv2 groups + class attention) |

- **The difference from the training-free VQA methods** is the task. They need one region for one question; we need
  every instance, which makes the number and placement of the windows part of the problem.
- **State the head selection honestly:** the 3 attention heads were chosen once, on COCO, with labels (4.29). Wording:
  "training-free and without labels of the target domain; heads selected once on COCO".
- **Expected reviewer request:** a comparison with a method that trains the zoom. On V* it already exists: DeepEyes
  (RL-trained) reports 90.1 with Qwen2.5-VL-7B (4.27).
- The related-work names above were listed from memory: check each paper before citing it.
