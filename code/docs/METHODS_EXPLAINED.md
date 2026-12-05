---
title: "BTPYOLOAITODV2 — Methods explained"
subtitle: "YOLO-IOD (CPR, IKS, CAKD), the improvements A1–A5, A3b, B1–B3, and the V2 forgetting fixes C1–C4 (AI-TOD, DIOR-IOD)"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "24 November 2026"
---

# How to read this document

This document explains every method used in `BTPYOLOAITOD`, in simple terms. For each method it gives:

- **the problem** it addresses, with the evidence from our first full run (v1, `BTPNEWYOLOTEST` on AI-TOD-v2);
- **the formula**, and what every term means and how it affects training;
- **what goes wrong without it**, and **how it fixes the problem**;
- **where it lives in the code** and which switch turns it on;
- **references**.

Part 1 explains the setting and the metrics. Part 2 explains YOLO-IOD itself (CPR, IKS, CAKD). Part 3 explains the improvements. Part 4 is a summary table and Part 5 the reference list.

Every improvement has its own on/off switch in `YOLO-IOD/aitod/common.py` (`IMPROVE`). With all switches OFF the code produces exactly the v1 training configurations; this is checked automatically.

# Part 1 — The setting

## 1.1 Incremental object detection

A detector learns the classes in **stages**. In stage $t$ it sees only the images of the stage's new classes $C_t$, and only the boxes of $C_t$ are labelled. After the last stage it must detect **all** classes learned so far. Two things can go wrong:

- **Forgetting:** while learning new classes, the detector loses old ones.
- **Weak learning inside a stage:** a stage has few images or few iterations, so its own classes are learned badly.

Our settings on AI-TOD (8 classes): `joint` (all classes at once, the upper bound), `4+4`, `7+1` (person last) and `2+2+2+2`. On COCO (80 classes) we use YOLO-IOD's settings: `40+40`, `70+10`, `40-10`, `40-20`, `20-20`, `10-10` and LoCo `40+40`.

## 1.2 The base detector

YOLO-IOD is built on **YOLO-World** (Cheng et al., 2024), an open-vocabulary YOLOv8 detector. It reads class names as text (with a CLIP text encoder) and compares them with image features. The detector predicts a box and class scores at every **prior point** of three feature maps with strides 8, 16 and 32 pixels (P3, P4, P5).

During training a **label assigner** decides which prior points are "positive" for each ground-truth box (task-aligned assignment, Feng et al., 2021). This matters a lot for tiny objects (A3, A3b).

## 1.3 Metrics

- **AP**: average precision over IoU thresholds 0.50:0.05:0.95 and over classes (COCO style). AP50 and AP75 use one IoU threshold.
- **AI-TOD sizes:** AP_vt (very tiny, $\sqrt{\text{area}} < 8$ px), AP_t (8–16), AP_s (16–32), AP_m (> 32). Up to 1500 detections per image are counted.
- **COCO sizes:** AP_s (< 32² px²), AP_m, AP_l (> 96²). Up to 100 detections per image.
- **AP old / AP new:** AP over the classes of the earlier stages / of the last stage.
- **AbsGap** = joint AP − incremental AP. **RelGap** = AbsGap ÷ joint AP.

## 1.4 What v1 taught us

| # | v1 finding | Improvement that targets it |
|---|---|---|
| 1 | Forgetting is small (0–3.8 AP); weak learning inside a stage is large (7–12 AP). | A1, A2, B2 |
| 2 | Short stages never leave the learning-rate warm-up (peak 1–11 % of the set learning rate). | A1 |
| 3 | Rare classes collapse: windmill ≈ 0 everywhere (2.1 joint), bridge 0.0–0.5 in every incremental model. | A2 |
| 4 | Very tiny objects suffer most: 4+4 keeps 79 % of the joint AP on medium objects but only 38 % on very tiny ones. AP50 is more than twice AP. | A3, A3b, A5, B3 |
| 5 | CPR finds few "unknown" objects (15–167 boxes per setting, except 7+1), often with names that make no sense in aerial images (clock, broccoli). | A4 |
| 6 | Pseudo-labels follow the quality of the old model: 16,648 boxes from good base models, 70–259 from weak ones. | B1 |

# Part 2 — YOLO-IOD's own components

YOLO-IOD (AAAI 2026, arXiv 2512.22973) has three parts. We use them unchanged; they are the baseline.

## 2.1 CPR — Conflict-aware Pseudo-label Refinement

CPR fights two kinds of **label conflict**. In stage $t$ the images also contain objects of old classes and of future classes, but those objects are **not labelled**. Without help the detector learns "these objects are background", which hurts the old classes now and the future classes later.

### (a) Pseudo-labels for old classes

The old model $M_{t-1}$ detects the old classes on the new stage's images. A detection with score $s > 0.1$ that does not overlap a ground-truth box (IoU < 0.5) is added as a **pseudo-label** that keeps its score $s$.

The paper's **Enhanced Pseudo-label Loss** uses the score as a soft target:

$$L^{cls}_{pseudo} = -\,|s - p_t|^{\gamma}\,\log(p_t) \;+\; \lambda\,(1 - s)^{\delta}\, H(\hat y) \qquad \text{(paper Eq. 1)}$$

- $s$: confidence of the pseudo-label (from the old model). Ground-truth boxes have $s = 1$.
- $p_t$: the predicted probability of the pseudo-labelled class.
- $|s-p_t|^\gamma$: a focal-style factor. The loss is small when the prediction already matches the confidence.
- $H(\hat y)$: entropy of the predicted class distribution; $\lambda (1-s)^\delta H$ keeps uncertain pseudo-labels uncertain.

**In the released code** (which we use) the score enters through the label assigner: the classification target of every prior assigned to a pseudo-label is multiplied by the box's score (`BatchTaskAlignedScoreV2Assigner`). Low-confidence pseudo-labels give weak targets; ground truth gives full targets.

**Without it:** old-class objects in new images are trained as background, so old classes are forgotten faster.

### (b) Clustered unknown pseudo-labels (for future classes)

In the base stage, the pre-trained YOLO-World looks for objects of a **general vocabulary** of 270 names (released file `coco_class_unknown.json`). Detections with score > 0.5 that are not a known class and do not overlap ground truth become "unknown" objects. Their names are grouped with **frequency-weighted K-Means** on the CLIP text features (weights $\log(1+\text{count})$) into $K = 30$ super-categories `unknown_0 … unknown_29`. The cluster centres are their text features. The base model learns them as extra classes.

**Without it:** future-class objects in base-stage images are trained as background, which makes them harder to learn later. Note that the vocabulary deliberately contains future classes: on COCO it contains all 80 COCO names.

## 2.2 IKS — Importance-based Kernel Selection

Only the most **important** convolution kernels are trained in each stage; all other kernels keep their values. This protects old knowledge (stability) while leaving room to learn (plasticity).

The paper defines the importance of a kernel $w^k$ with $d_k$ weights from the Fisher information:

$$I_t(w^k) = \sum_{j=1}^{d_k} \left( \frac{1}{N_t} \sum_{n=1}^{N_t} \frac{\partial \log p(y_n \mid x_n; \theta)}{\partial w^k_j} \right)^2 \qquad \text{(paper Eq. 2)}$$

and a "differential" importance $\Delta I_t = I_t - \rho \sum_{i<t} I_i$ (paper Eq. 3); the top-$K$ kernels are trained.

**What the released code (and therefore v1) actually does:**

1. One pass over the stage's data accumulates $|g|$, the absolute gradient of every weight. The importance of a (kernel, input-channel) pair is the mean of $|g|$ over its $k\times k$ weights.
2. Each layer $l$ gets a weight $w_l$ = its mean importance ÷ the mean over all layers.
3. Layer $l$ trains its top $n_l = \lfloor \min(w_l K,\ 0.8) \cdot N_l \rfloor$ pairs, where $N_l$ is the number of pairs in the layer and 0.8 is a per-layer cap.
4. After every optimizer step, the unselected weights are reset to their stage-start values.

The differential term of Eq. 3 is not in the released loop. $K$ is 20 % in the base stage and 12 % in incremental stages (paper values; the released configs leave 0.8). In v1 this trained **10.1 %** of the parameters in the 4+4 base stage and **4.3 %** in its incremental stage.

**Terms:** $K$ sets the balance: larger $K$ learns more but forgets more (the paper's Fig. 4 shows forgetting grows at larger ratios). B2 makes $K$ adaptive.

## 2.3 CAKD — Cross-stage Asymmetric Knowledge Distillation

Two frozen **teachers** guide the incremental model $M_t$ (the student):

- the **old model** $M_{t-1}$, expert on the old classes;
- the **current-stage model** $M^s_t$, trained only on the new classes $C_t$ of this stage.

The student's neck features are passed through each teacher's **head** ("cross-stage"). The outputs are compared with the teacher's own outputs at every location $p$:

$$L^{cls}_{kd} = \sum_p \lVert E_{teacher}(p) - E_{student\to teacher}(p) \rVert_2^2 \cdot w_{focal}(p) \qquad \text{(paper Eq. 4)}$$

$$L^{reg}_{kd} = \sum_p L_{IoU}\big(B_{teacher}(p),\, B_{student\to teacher}(p)\big) \cdot w_{focal}(p) \qquad \text{(paper Eq. 5)}$$

$$L_{CAKD} = \alpha\, L^{cls}_{kd} + \beta\, L^{reg}_{kd} \qquad \text{(paper Eq. 6)}$$

- $E(p)$: the region embedding at location $p$ (compared with the class text features to give class scores). The code uses L2-normalised embeddings.
- $B(p)$: the predicted box at $p$. The code uses GIoU and only locations where the teacher's probability is above 0.1.
- $w_{focal}(p) = \max_j \text{score}_{teacher}(p, j)$: the teacher's highest class confidence at $p$. It concentrates the distillation on likely objects and ignores background.
- $\alpha, \beta$: weights; in the code 1000 and 2 for the old teacher, 800 and 1 for the current teacher.

**Without it:** the student drifts from what the teachers know. Old classes are forgotten, and the new classes are learned less precisely.

B3 changes only $w_{focal}$, giving small objects more weight.

# Part 3 — The improvements

Each subsection gives the switch name. Parameters are in `IMPROVE_HP` in `aitod/common.py`.

## A1 — Stage-length warm-up (`stage_warmup`)

**Problem (v1).** The learning rate starts at 0 and rises linearly ("warm-up") over

$$W_{v1} = \max(3 \cdot N_e,\; 2000)$$

loader iterations ($N_e$ = iterations per epoch, 20 epochs per stage). In v1 every loader iteration holds 32 images (2 GPUs × 16), so 2000 iterations are 64,000 images, the same as the released 4-GPU code. A stage with fewer than 2000 iterations in total never finishes the warm-up:

| Stage | Iterations in total | v1 warm-up | Share of the stage in warm-up |
|---|---|---|---|
| 2+2+2+2, stage 0 (326 images) | 220 | 2000 | 100 % (never reaches the set learning rate) |
| 2+2+2+2, stage 3 (953 images) | 640 | 2000 | 100 % |
| 4+4, base stage (5626 images) | 4000 | 2000 | 50 % |

The v1 logs show the 2+2+2+2 stage 0 peaking at 3 % of the set learning rate. Short stages reached only 4–61 % of the joint AP on their classes; stages with more than 3500 iterations reached 63–93 %.

**Formula.**

$$W_{A1} = \min\!\big(W_{v1},\ \text{round}(r \cdot E \cdot N_e)\big), \qquad r = 0.15,\ E = 20$$

$$\text{lr}(i) = \frac{i}{W}\, \text{lr}_{set}(\text{epoch}) \quad \text{for } i \le W, \qquad \text{then the normal linear decay}$$

- $r$: largest share of the stage spent warming up. $r = 0.15$ equals the 3 of 20 epochs that the YOLOv5 schedule itself uses, so **every stage with more than about 667 iterations per epoch keeps exactly the v1 warm-up**. Only stages that the 2000-iteration minimum stretched are changed.
- $N_e$ is taken from the real data loader of the run. It therefore follows the real number of images (including A2's repeats), the number of GPUs, and an automatic batch-size change after an out-of-memory error.

| Stage | v1 warm-up | A1 warm-up |
|---|---|---|
| 2+2+2+2, stage 0 (220 it.) | 2000 | 33 |
| 2+2+2+2, stage 3 (640 it.) | 2000 | 96 |
| 4+4, base (4000 it.) | 2000 | 600 |
| a COCO 40+40 stage (≈ 2000 it./epoch) | 6000 | 6000 (unchanged) |

**Without it:** short stages train at a tiny learning rate for their whole length and learn their classes badly. This is the biggest cause of the large gap of 2+2+2+2.

**How it fixes it:** the learning rate reaches its set value after at most 15 % of the stage, in every stage.

**Code:** `yolo_world/engine/hooks/stage_warmup_hook.py` (`StageWarmupParamSchedulerHook`, a subclass of mmyolo's `YOLOv5ParamSchedulerHook`). The log prints the chosen warm-up per stage (`[A1 stage_warmup]`).

**Reference:** Goyal et al., 2017 (linear warm-up for large batches).

## A2 — Repeat-factor sampling (`rfs`)

**Problem (v1).** AI-TOD is very unbalanced: vehicles are about 88 % of all objects. Windmill reaches 2.1 AP even in joint training and about 0 in every incremental model; bridge is 0.0–0.5.

**Formula** (LVIS, Gupta et al., 2019), computed per stage on that stage's training images:

$$f_c = \frac{\#\text{images of the stage that contain class } c}{\#\text{images of the stage}}, \qquad r_c = \max\!\Big(1,\ \sqrt{t / f_c}\Big)$$

$$r_i = \min\!\Big(\max_{c \in i} r_c,\ r_{max}\Big)$$

- $f_c$: how common class $c$ is in this stage. Only real ground truth counts; CPR "unknown" boxes and old-class pseudo-labels do not.
- $t = 0.2$: classes in fewer than 20 % of the images are "rare" and get $r_c > 1$.
- $r_i$: how often image $i$ is used per epoch on average; $r_{max} = 4$ limits over-fitting to a few images.
- Each image is used $\lfloor r_i \rfloor$ times, plus once more with probability $r_i - \lfloor r_i \rfloor$. This is drawn once with a fixed seed, so every epoch and every resumed run use the same list.

**Effect on our stages** (computed from the AI-TOD-v2 labels):

| Stage | Rare classes ($f_c$ → $r_c$) | Epoch length |
|---|---|---|
| 4+4 stage 0 | airplane 0.020 → 3.17, bridge 0.038 → 2.28, storage tank 0.058 → 1.85 | × 1.13 |
| 4+4 stage 1 | windmill 0.003 → 4 (cap), swimming pool 0.025 → 2.83, person 0.156 → 1.13 | × 1.08 |
| 2+2+2+2 stage 0 | none (airplane 0.34, bridge 0.66 are both common in this stage) | × 1.00 |

**Without it:** in a stage the model mostly sees images of the dominant class and learns the rare class from a handful of examples per epoch.

**How it fixes it:** images that contain a rare class are shown 2–4 times as often, which balances the stage without changing the loss. The mosaic partners are drawn from the same repeated list.

**Code:** `yolo_world/datasets/rfs_dataset.py` (`RepeatFactorMultiModalDataset`). The log prints $f_c$ and $r_c$ for every class (`[A2 rfs]`).

**Reference:** Gupta, Dollár, Girshick, LVIS, CVPR 2019.

## A3 — Normalized Wasserstein Distance in the assigner (`nwd`)

**Problem (v1).** The assigner rates each candidate prior by the alignment metric

$$t = s^{\alpha} \cdot o^{\beta}, \qquad \alpha = 0.5,\ \beta = 6$$

where $s$ is the predicted score for the box's class and $o$ the overlap (CIoU) between the predicted and ground-truth box. IoU is very sensitive to small shifts of tiny boxes, and $\beta = 6$ magnifies that:

| Box size | Shift | IoU | NWD | Blend (A3) | IoU$^6$ | Blend$^6$ |
|---|---|---|---|---|---|---|
| 6 px | 1 px | 0.532 | 0.895 | 0.714 | 0.0226 | 0.1321 |
| 6 px | 2 px | 0.286 | 0.802 | 0.544 | 0.0005 | 0.0258 |
| 32 px | 2 px | 0.784 | 0.802 | 0.793 | 0.2322 | 0.2484 |

For a 6-pixel object, a 2-pixel error already makes the metric almost zero. The assigner then picks poor positives and gives them a very low classification target (the target is the normalised metric). In v1, AP50 is more than twice AP, so the boxes are found but not placed precisely.

**Formula** (Wang et al., 2021). A box $(c_x, c_y, w, h)$ is modelled as a 2-D Gaussian with mean $(c_x, c_y)$ and covariance $\mathrm{diag}(w^2/4, h^2/4)$. For two such Gaussians the Wasserstein distance has a simple closed form:

$$W_2^2(a, b) = \big\lVert (c_{x,a},\, c_{y,a},\, \tfrac{w_a}{2},\, \tfrac{h_a}{2}) - (c_{x,b},\, c_{y,b},\, \tfrac{w_b}{2},\, \tfrac{h_b}{2}) \big\rVert_2^2$$

$$NWD(a,b) = \exp\!\left(-\frac{\sqrt{W_2^2(a,b)}}{C}\right), \qquad C = 12.8 \text{ px}$$

$$o_{A3} = (1 - \lambda)\cdot \mathrm{CIoU} + \lambda \cdot NWD, \qquad \lambda = 0.5$$

- $C$: the typical object size; 12.8 px is the mean absolute object size of AI-TOD. A centre error of $C$ pixels lowers NWD to $e^{-1} \approx 0.37$.
- NWD changes smoothly with the shift and does not drop to 0 when two tiny boxes stop overlapping.
- $\lambda = 0.5$ keeps half of the IoU-based overlap, so large objects behave almost as before (third row of the table).

The blended overlap is used everywhere the assigner uses the overlap: choosing the top-$k$ candidates, resolving priors claimed by two boxes, and the classification target.

**Why not in the box loss as well:** the YOLOv8 head computes the box loss on boxes divided by the stride of each level. IoU is unaffected by that scaling, but NWD is not, so its constant would have to change per level. NWD-RKA (Xu et al., 2022) also gets its main gain from the assignment. We therefore use NWD only in the assigner.

**Without it:** tiny objects get few and poor positive samples, and low classification targets.

**Code:** `nwd_overlaps()` and `blend_nwd()` in the assigner `utils.py`; used by `BatchTaskAlignedAssigner` (base, teacher, joint) and `BatchTaskAlignedScoreV2Assigner` (incremental model) when the config has `nwd_cfg`.

**References:** Wang, Xu, Yang, Yu, arXiv 2110.13389 (2021); Xu, Wang, Yang, Yu, Xia, ISPRS J. 2022 (AI-TOD-v2, NWD-RKA).

## A3b — Positives for boxes smaller than a stride (`tiny_assign`)

**Problem (found in the v1 code).** Before ranking, the assigner keeps only priors whose **centre lies inside the ground-truth box**. The stride-8 prior centres are 8 pixels apart. A box of $w \times h$ pixels smaller than the stride contains a prior centre with probability of about

$$P \approx \frac{w}{8}\cdot\frac{h}{8}: \qquad 4\times 4 \text{ px} \rightarrow 25\,\%, \qquad 6 \times 6 \text{ px} \rightarrow 56\,\%$$

A box without any candidate **never gets a positive sample**: it is simply not learned. About 12 % of AI-TOD objects are smaller than 8 px. NWD (A3) cannot help here, because this filter runs before the overlap is used.

**Rule.** A real ground-truth box that has no candidate prior at any level gets the $k = 4$ priors of the **finest level** whose centres are nearest to its centre as candidates. The normal top-$k$ ranking then picks the positives among them. Boxes that already have candidates are unchanged.

- $k = 4$: the 2 × 2 block of grid points around the box centre, at most about $s/\sqrt 2$ pixels away.
- Limitation: a prior outside the box predicts a box that must still contain the prior's centre, so its best possible IoU is below 1. The full fix for very tiny objects is a finer level (A5).

**Diagnostics (always on, logging only):** every few hundred assignments the log prints how many sampled ground-truth boxes had no candidate (`[assigner diagnostics]`). This measures the problem in the baseline run, and with A3b the remaining number after the fix.

**Code:** `add_tiny_candidates()` in the assigner `utils.py`, active when the config has `tiny_cfg`.

**References:** TOOD (Feng et al., ICCV 2021) for the task-aligned assigner; the rank-based assignment of NWD-RKA (Xu et al., 2022) for the idea of guaranteeing positives to tiny boxes.

## A4 — Aerial vocabulary for CPR (`aerial_vocab`)

**Problem (v1).** CPR found only 15–167 unknown boxes per setting (2,020 in 7+1), often with names that make no sense in aerial images (clock, broccoli). The released vocabulary describes everyday indoor and street scenes.

**Change.**

- **Vocabulary:** 82 object names from aerial benchmarks: DOTA-v2.0, xView, DIOR, FAIR1M, plus a few common aerial objects. Scene-level classes (airport, harbour, dam, golf course, stadium, train station) are left out: they are regions, not objects, and would cover whole 800 × 800 crops. File `data/texts/aerial_class_unknown.json`; sources listed next to it.
- **Synonyms of the current stage's classes count as known.** For example, while "vehicle" is a class of the stage, "car", "truck" and "bus" are not "unknown" (`AITOD_SYNONYMS` in `aitod/common.py`).
- **Future-class names stay in the vocabulary**, exactly like YOLO-IOD's COCO vocabulary contains all 80 COCO names. Finding objects of classes that come later is the purpose of CPR.
- **Lower thresholds** (detection score 0.5 → 0.3, in both CPR steps): YOLO-World is much less confident on tiny aerial objects than on COCO objects.

**Without it:** almost no unknown supervision. Future-class objects in base-stage images are trained as background.

**How it fixes it:** more and meaningful unknown objects (e.g. cars, boats and planes of later stages, and other aerial objects), clustered into unknown super-categories as before. Only usable on AI-TOD; the pipeline refuses it for COCO.

**References:** YOLO-IOD's CPR design; DOTA (Xia et al., 2018; Ding et al., 2022), xView (Lam et al., 2018), DIOR (Li et al., 2020), FAIR1M (Sun et al., 2022).

## A5 — Extra stride-4 detection level (`p2_head`)

**Problem (v1).** AP_vt is only 7.6 in joint training and 2–5 in the incremental models. A stride-8 map has one prior every 8 pixels, about the size of a very tiny object.

**Change.**

$$P_2 = \mathrm{CSP}\big(\mathrm{concat}(\mathrm{Up}_{\times 2}(P_3),\ C_2)\big)$$

- $C_2$: the backbone stage-1 output (stride 4, 160 channels at X scale).
- $\mathrm{Up}_{\times 2}(P_3)$: the stride-8 neck output, upsampled to stride 4.
- CSP: a `CSPLayerWithTwoConv` block (as in YOLOv8). Its output has the same width as P3 (320 channels), so the head's layer widths are unchanged.

The outputs are ordered (P3, P4, P5, **P2**) with strides [8, 16, 32, 4]. In this order the pre-trained neck and head layers keep their names and indices, and the YOLO-World checkpoint loads into them exactly as before. Only the P2 layers are new.

**IKS and new layers:** in the stages that start from the pre-trained YOLO-World (base and current-stage teacher) the new layers have random values. IKS would freeze most of them at those values, so **every kernel of the new layers is trainable in those stages** (`full_train_patterns`). In the incremental stages they are already trained and follow normal IKS.

**Cost:** at 800 px the number of priors grows from 13,125 to 53,125 (× 4), so the assigner and the head need more memory and time. The automatic out-of-memory retry halves the per-GPU batch and doubles the accumulation, keeping the effective batch.

**Without it:** very tiny objects compete for one stride-8 prior and rarely get a well-placed positive.

**Code:** `yolo_world/models/necks/p2_pafpn.py`, `yolo_world/models/backbones/p2_backbone.py`.

**References:** TPH-YOLOv5 (Zhu et al., ICCV Workshops 2021); the YOLOv8-P2 model of Ultralytics (Jocher et al., 2023).

## B1 — Class-adaptive pseudo-label thresholds (`adaptive_pseudo`)

**Problem (v1).** One threshold (0.1) is used for every old class. For a class that the old model detects confidently, 0.1 lets in many noisy boxes. For a class it detects weakly, almost no box passes 0.1. The number of pseudo-labels followed the base model: 16,648 from good base models, 70–259 from weak ones.

**Formula.** In one pass over the new stage's images, the old model's detections of class $c$ with score $\ge \tau_{min}$ give $m_c$, their mean score:

$$\tau_c = \mathrm{clip}\!\left(\tau_0 \cdot \frac{m_c}{\bar m},\ \tau_{min},\ \tau_{max}\right), \qquad \bar m = \frac{1}{|C_{old}|} \sum_{k \in C_{old}} m_k$$

- $\tau_0 = 0.1$: the v1 threshold. On average the thresholds stay at 0.1.
- $m_c / \bar m$: how confident the old model is about class $c$ compared with the other old classes.
- $\tau_{min} = 0.05$, $\tau_{max} = 0.5$: limits. A class without detections gets $\tau_{min}$.

A pseudo-label of class $c$ is kept when its score is above $\tau_c$ and it does not overlap ground truth (IoU < 0.5, as in v1). It still carries its score, which the pseudo-label loss uses as weight. The thresholds and counts are written to `train_part{t}_ps_stats.json`.

**Without it:** strong classes get noisy labels and weak classes get almost none, so the weak old classes are forgotten fastest.

**How it fixes it:** each class's threshold follows how the old model scores that class, in the spirit of FreeMatch's self-adaptive class thresholds. Because the score is kept as a soft weight, the extra low-score labels of weak classes count only a little.

**Code:** `aitod/pseudo_label.py` (`--adaptive`, `adaptive_thresholds()`).

**References:** Unbiased Teacher (Liu et al., ICLR 2021); FreeMatch (Wang et al., ICLR 2023); Consistent-Teacher (Wang et al., CVPR 2023).

## B2 — Adaptive IKS ratio (`adaptive_iks`)

**Problem.** One fixed ratio $K$ cannot suit every stage. A big new stage (much to learn) needs more trainable kernels; a tiny stage risks over-writing old knowledge with few examples. YOLO-IOD's Fig. 4 shows that results depend strongly on $K$.

**Formula.** With the IKS importance of Part 2.2, the **coverage** of a ratio $K$ is the share of each layer's total importance held by its selected pairs, averaged over the layers:

$$\mathrm{Cov}(K) = \frac{1}{L}\sum_{l=1}^{L} \frac{\sum_{q \in \mathrm{top}\,n_l(K)} I_q}{\sum_{q \in l} I_q}, \qquad n_l(K) = \big\lfloor \min(w_l K,\, 0.8)\, N_l \big\rfloor$$

$\mathrm{Cov}(K)$ grows with $K$. B2 chooses the smallest

$$K^{\star} \in [\,0.5\,K_0,\ 2\,K_0\,] \quad \text{with} \quad \mathrm{Cov}(K^{\star}) \ge \rho_{role}$$

- $K_0$: the paper ratio (20 % base stage and current-stage teacher, 12 % incremental stage).
- $\rho_{role}$: the coverage that the paper ratio reached in the v1 runs, averaged over the settings 4+4, 7+1 and 2+2+2+2 (`aitod/calibrate_iks.py` reads the v1 importance files). On COCO the target comes from the COCO reproduction run in the same way.
- If a stage's importance is **concentrated** (few kernels matter), $K^{\star}$ is smaller than $K_0$: less is changed. If it is **spread out**, $K^{\star}$ is larger: more kernels may learn.
- Bounds 0.5–2 × $K_0$ keep the choice safe.

The log prints $K_0$, its coverage, the target and the chosen $K^{\star}$ (`[B2 adaptive_iks]`); $K^{\star}$ is also stored in `iks_state.pth`.

**Without it:** the same share of kernels is trained in a 220-iteration 2-class stage as in a 4000-iteration stage.

**How it fixes it:** it keeps the stability–plasticity balance of the paper ratio, measured in importance rather than in kernel count.

**Code:** `yolo_world/engine/runner/iks_adaptive.py` (numpy, also used by the calibration), `gps_loops.py` (`adaptive_iks` in the training loop config).

**References:** YOLO-IOD Fig. 4 (sensitivity to $K$); EWC (Kirkpatrick et al., PNAS 2017) for importance-weighted protection of parameters.

## B3 — Size-weighted distillation (`scale_kd`)

**Problem (v1).** The CAKD weight $w_{focal}(p)$ is the teacher's confidence. Large objects cover many locations and have confident teachers, so they dominate the distillation. Tiny objects, which lose the most (4+4 keeps 38 % of joint AP on very tiny objects but 79 % on medium ones), get little of it.

**Formula.** With $s(p) = \sqrt{w\,h}$, the size in pixels of the teacher's box at location $p$:

$$w_{size}(p) = \mathrm{clip}\!\left(\Big(\frac{s_{ref}}{s(p)}\Big)^{\gamma},\ 1,\ w_{max}\right)$$

$$w'(p) = w_{focal}(p)\cdot w_{size}(p)\cdot Z, \qquad Z = \frac{\sum_p w_{focal}(p)}{\sum_p w_{focal}(p)\, w_{size}(p)}$$

- $s_{ref} = 32$ px: objects of 32 px and more keep weight 1. A 16 px object gets 2, an 8 px or smaller object gets 4 ($w_{max}$).
- $\gamma = 1$: the weight is inversely proportional to the object size.
- $Z$: rescales so that the **total** distillation weight is unchanged. B3 moves weight from large objects to small ones; it does not make the distillation stronger.

$w'$ replaces $w_{focal}$ in both distillation losses (Eq. 4 and Eq. 5), for both teachers. Since small boxes are predicted mainly on the stride-8 level, this also puts more weight on the high-resolution level.

**Without it:** distillation keeps the old model's knowledge of large objects well and that of tiny objects badly.

**Code:** `YOLOIODDetector.size_weight()` and the two distillation functions in `yolo_world/models/detectors/yolo_iod.py`.

**References:** FGD (Yang et al., CVPR 2022: separate foreground and scale-aware weighting in detector distillation); ERD (Feng et al., CVPR 2022: elastic response distillation for incremental detection).

# Part 3b — V2: forgetting of old classes (C1–C4) and DIOR-IOD

The AI-TOD ablations (23 Nov, `RESULTS.md` §0) showed that the better the first-stage model, the more it loses in the next stage: 4+4 base classes 31.3 → 20.4 AP with all switches ON; bridge 19.0 → 0.3. Two read-only checks of 24 Nov (`RESULTS.md` §0.1) located the causes:

- **Old objects are almost never seen again.** In the 4+4 stage-1 training images there are only 35 of the 603 bridges (5.8 %) and 336 of the 666 airplanes: 94 % of the bridges are never shown to the model after stage 0.
- **The old-class pseudo-labels are mostly wrong.** AI-TOD labels every class, so the real old objects in the stage-1 images bound the correct pseudo-labels: the baseline kept 11,897 ship pseudo-labels for 1,943 real ships (precision at most 16 %), 1,237 airplanes for 336 (≤ 27 %), 3,563 storage tanks for 1,386 (≤ 39 %).
- **CAKD acts only where the old model fires.** Its classification distillation is weighted per anchor by the old model's highest score, so on the new images it mostly acts at the (false) pseudo-label spots; the old-class score channels get BCE negatives on every other anchor.

C1–C4 target these three causes. Each is a switch (default OFF) that works on any dataset; "our method" is A1 + A2 plus the C switches that help.

## C1 — Class-balanced exemplar replay (`replay`) — a DECLARED variant

**Problem.** Bridge (and half the airplanes) never reappear after stage 0, so nothing in stage 1 anchors what the model learned about them. Distillation on new images cannot transfer knowledge about objects those images do not contain.

**What C1 does.** For stage *t*, a small memory of earlier training images is trained on again. Pool = images of the training sets of stages 0..*t*−1 that are **not** in stage *t*'s set. Memory size = ⌈5 % × |pool|⌉, raised so that every old class has at least 20 memory images (all of them if it has fewer). Classes are filled rarest first, each with a seeded random order; the rest of the budget round-robin. A memory image keeps its own old-class ground truth; the old model's pseudo-labels (for other old classes) and the current-stage teacher's pseudo-labels (for the new classes, which are not labelled in old images) are added like on every other image.

**Effect in numbers (AI-TOD 4+4, stage 1):** 261 memory images (5 % of a pool of 5,218) with 252 bridges, 330 airplanes, 299 ships and 2,890 storage tanks, instead of 35 bridges without replay.

**Honesty.** C1 stores old images, so it is **not exemplar-free**. Its results are reported separately; the main comparison (with YOLO-IOD and with STAR-IOD on DIOR-IOD) stays exemplar-free. Replay with a small class-balanced memory is the standard rehearsal baseline (iCaRL; for detection e.g. CL-DETR's exemplar variant).

## C2 — Precision-first pseudo-labels (`precise_pseudo`)

**Problem.** With v1's fixed threshold 0.1 most kept old-class pseudo-labels are false (precision ≤ 16–39 %, above). The incremental model is trained to find ships and airplanes where there are none, mostly in vehicle-dense images, which hurts the old classes and confuses the new ones.

**What C2 does.** Per old class *c*, the old model's candidate scores (≥ 0.05, not overlapping ground truth) are split into two clusters with 1-D k-means (k = 2, centres started at the lowest and highest score):

$$\tau_c = \mathrm{clip}\Big(\tfrac{\mu_\text{low} + \mu_\text{high}}{2},\ 0.1,\ 0.5\Big)$$

The floor 0.1 is v1's threshold, so C2 never keeps more boxes than v1; it removes the low-score cluster. Fewer than 10 candidates → 0.1. Kept labels keep their score (EPL weight), as before. After thresholding, a **class-agnostic NMS** (IoU > 0.65) keeps one old class per object: the detector outputs multi-label boxes (`multi_label=True`), so without it one object can receive several conflicting old-class labels. (A higher floor such as STAR-IOD's 0.3 is not used: their threshold refers to Grounding DINO scores, while YOLO-World's old-class scores on AI-TOD average 0.14–0.27.)

**Relation to the literature.** STAR-IOD's Clustering-driven Pseudo-label Generator also chooses class-specific thresholds with K-Means; in their ablation it is the module with the largest gain. C2 is the label-free one-dimensional version on YOLO-World scores, with v1's threshold as the floor. It differs from B1, which only re-scaled the global threshold by the mean score (and lowered it for bridge, keeping more false boxes); B1 and C2 exclude each other.

## C3 — Old-class score protection (`old_score_protect`)

**Problem.** In the incremental stage the old-class score channels are trained with BCE targets 0 on every anchor that has no (pseudo-)label of that class, i.e. almost everywhere, while CAKD's distillation acts mainly where the old model is confident. A rare old class with few pseudo-labels (bridge: 8–42) is pushed towards "background" with nothing pulling it back.

**What C3 does.** In the classification loss of the incremental model, for every OLD-class channel and every anchor that is not a positive of that class, the target is the **old model's score of that class at the same anchor** instead of 0:

$$y_{a,c} = \begin{cases} \text{assigned target (TAL)} & \text{if anchor } a \text{ is a positive of class } c \\ \sigma\big(z^{\text{old}}_{a,c}\big) & \text{if } c \text{ is an old class and } a \text{ is not its positive} \\ 0 & \text{otherwise (new classes, as before)} \end{cases}$$

This is dense score distillation on all anchors for the old classes, inside the existing loss (same normalisation, weight 1.0). YOLO-World's text list is shuffled per image (`RandomLoadText`), so the old model's scores (fixed class order) are mapped onto each image's own channel order by class name.

Anchors that are assigned to an object (a ground-truth or pseudo-labelled box of any class) are excluded: there the target of every other class stays 0, so a new-class object (e.g. a vehicle) is never trained to keep the old model's confusion with an old class (e.g. "ship 0.3").

**Without it**, an old class can only keep its scores where pseudo-labels exist. The idea is the background-shift correction of incremental learning (old classes are not "background" just because they are unlabelled: MiB, Cermelli et al. 2020; dense logit distillation in detectors: Faster ILOD, ERD).

## C4 — Weight interpolation (`weight_interp`), evaluation only

$$\theta_\alpha = \alpha\,\theta_\text{old} + (1-\alpha)\,\theta_\text{new}, \qquad \alpha \in \{0.2,\ 0.4\}$$

for every parameter (model and EMA weights) that both models share with the same shape; the frozen teachers inside the incremental checkpoint and integer buffers are kept. Because IKS updates only a small share of the kernels, the new model stays close to the old one and the straight line between them is a natural stability–plasticity knob (model soups / WiSE-FT, Wortsman et al. 2022). Nothing is trained: the final model of each setting is blended and evaluated on the same data; `results/interp.md` lists α = 0 / 0.2 / 0.4. YOLO-IOD has no weight averaging (its merge step only packs the two teachers).

## D1 — Stronger first-stage model and teacher (`strong_base_teacher`)

**Problem.** YOLO-IOD's IKS trains only the most important kernels. We follow the paper's ratios (base 20 %, incremental 12 %), while the released 40+40 configs use 0.8. Our current-stage teacher used the base value too. On AI-TOD the all-OFF base model reaches 23.5 AP on its 4 classes against about 33 in joint training (all switches ON: 31.3), and the new classes end at 15.8 AP against about 19.9 in joint training.

**What D1 does.** The base stage uses the released ratio 0.8. The current-stage teacher (used only as the CAKD teacher for the new classes and discarded after its stage) is trained without IKS, like joint training. The incremental model keeps IKS 12 %, so the forgetting control is unchanged.

**Expected effect and risk.** A better teacher distils better new-class knowledge; a better base starts the old classes higher. Our ablations showed that better base models also lose more in the next stage (31.3 → 20.4), so only part of a base gain survives. Estimate +0.5 to +2 AP on AI-TOD; possibly more on DIOR-IOD (larger objects, a larger domain shift from COCO). It is a departure from the paper's IKS ratios and is reported as such.

## DIOR-IOD under the STAR-IOD protocol (dataset `dior_iod`)

STAR-IOD (arXiv 2605.20738) built DIOR-IOD from DIOR: 20 classes, a two-step 10+10 and a multi-step 5+5+5+5 split with fixed class lists (their Table 1 and Sec. 5.2). Stage *t* trains on the images that contain a stage-*t* class (only new + co-occurrence; images with only old classes are left out) with stage-*t* labels only; the metric is COCO mAP 0.5:0.95 (maxDets 100) on the test set, and the headline is mAP over all classes after the last stage (their 10+10: 48.6, 5+5+5+5: 36.9; Grounding DINO). We match their data (splits, class order, images per stage, test set, metric) and keep our own training settings. Before any run, `run/check_dior_split.sh` checks all 40 per-class counts of their Table 1. The validations inside our trainings use a fixed 500-image subset of the test set **for monitoring only** (no choice is ever made on it; the last checkpoint is always used).

# Part 4 — Summary

| Id | Switch | Where it acts | Stages | Main target | Extra cost |
|---|---|---|---|---|---|
| A1 | `stage_warmup` | learning-rate schedule | all trainings | short stages | none |
| A2 | `rfs` | training image list | all trainings | rare classes | +4–13 % iterations on AI-TOD |
| A3 | `nwd` | label assigner | all trainings | tiny-box localisation | small |
| A3b | `tiny_assign` | label assigner | all trainings | boxes < stride | small |
| A4 | `aerial_vocab` | CPR (base stage) | base stage | unknown supervision | none |
| A5 | `p2_head` | model (neck + head) | all trainings | very tiny objects | about 4× priors; more memory and time |
| B1 | `adaptive_pseudo` | pseudo-labels | incremental stages | old-class labels | none |
| B2 | `adaptive_iks` | IKS ratio | base, teacher, incremental | stability vs plasticity | none |
| B3 | `scale_kd` | CAKD weights | incremental stages | tiny objects in distillation | none |

**Not used, for fairness:** exemplar or image replay. YOLO-IOD is exemplar-free, and replay would make the COCO comparison unfair. It is listed as future work.

**Engineering changes that do not change results:** the best checkpoint (the better of the validations at epochs 10 and 20, which v1 already ran), atomic checkpoint writes, automatic Slurm requeue before the time limit, and reuse of identical finished steps between experiments. See the CODE_GUIDE.

# Part 5 — References

1. YOLO-IOD: *Towards Real-Time Incremental Object Detection*. AAAI 2026, arXiv 2512.22973. Code: github.com/qiangzai-lv/YOLO-IOD.
2. T. Cheng et al. *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR 2024, arXiv 2401.17270.
3. C. Feng, Y. Zhong, Y. Gao, M. R. Scott, W. Huang. *TOOD: Task-aligned One-stage Object Detection*. ICCV 2021, arXiv 2108.07755.
4. G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*, 2023.
5. P. Goyal et al. *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*. arXiv 1706.02677, 2017.
6. A. Gupta, P. Dollár, R. Girshick. *LVIS: A Dataset for Large Vocabulary Instance Segmentation*. CVPR 2019.
7. J. Wang, C. Xu, W. Yang, L. Yu. *A Normalized Gaussian Wasserstein Distance for Tiny Object Detection*. arXiv 2110.13389, 2021.
8. C. Xu, J. Wang, W. Yang, H. Yu, L. Yu, G.-S. Xia. *Detecting tiny objects in aerial images: A normalized Wasserstein distance and a new benchmark*. ISPRS J. Photogramm. Remote Sens., 2022, arXiv 2206.13996 (AI-TOD-v2, NWD-RKA).
9. J. Wang, W. Yang, H. Guo, R. Zhang, G.-S. Xia. *Tiny Object Detection in Aerial Images*. ICPR 2021 (AI-TOD).
10. X. Zhu, S. Lyu, X. Wang, Q. Zhao. *TPH-YOLOv5*. ICCV Workshops 2021, arXiv 2108.11539.
11. G.-S. Xia et al. *DOTA: A Large-scale Dataset for Object Detection in Aerial Images*. CVPR 2018; J. Ding et al. *Object Detection in Aerial Images: A Large-Scale Benchmark and Challenges*. TPAMI 2022 (DOTA-v2.0).
12. D. Lam et al. *xView: Objects in Context in Overhead Imagery*. arXiv 1802.07856, 2018.
13. K. Li, G. Wan, G. Cheng, L. Meng, J. Han. *Object detection in optical remote sensing images: A survey and a new benchmark*. ISPRS J. 2020 (DIOR).
14. X. Sun et al. *FAIR1M: A benchmark dataset for fine-grained object recognition in high-resolution remote sensing imagery*. ISPRS J. 2022.
15. Y.-C. Liu et al. *Unbiased Teacher for Semi-Supervised Object Detection*. ICLR 2021, arXiv 2102.09480.
16. Y. Wang et al. *FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning*. ICLR 2023, arXiv 2205.07246.
17. X. Wang et al. *Consistent-Teacher: Towards Reducing Inconsistent Pseudo-targets in Semi-supervised Object Detection*. CVPR 2023, arXiv 2209.01589.
18. J. Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks*. PNAS 114(13), 2017 (EWC).
19. Z. Yang et al. *Focal and Global Knowledge Distillation for Detectors*. CVPR 2022, arXiv 2111.11837 (FGD).
20. T. Feng, M. Wang, H. Yuan. *Overcoming Catastrophic Forgetting in Incremental Object Detection via Elastic Response Distillation*. CVPR 2022, arXiv 2204.02136 (ERD).
21. Incremental COCO protocol and baselines as cited by YOLO-IOD: Mo et al. 2024 (BPF, ECCV 2024) and Kim et al. 2024 (SDDGR, CVPR 2024).
22. Y. Zhang, Q. Zhou, J. Gao, Q. Wang. *STAR-IOD: Scale-decoupled Topology Alignment with Pseudo-label Refinement for Remote Sensing Incremental Object Detection*. arXiv 2605.20738, 2026 (DIOR-IOD, DOTA-IOD; CPG). Code and data: github.com/zyt95579/STAR-IOD.
23. X. Wang, Z. Wang, Z. Lin. *GCD: Advancing Vision-Language Models for Incremental Object Detection via Global Alignment and Correspondence Distillation*. AAAI 2025.
24. S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. H. Lampert. *iCaRL: Incremental Classifier and Representation Learning*. CVPR 2017 (exemplar memory, C1).
25. Y. Liu, B. Schiele, A. Vedaldi, C. Rupprecht. *Continual Detection Transformer for Incremental Object Detection*. CVPR 2023 (CL-DETR, with an exemplar variant).
26. F. Cermelli, M. Mancini, S. Rota Bulò, E. Ricci, B. Caputo. *Modeling the Background for Incremental Learning in Semantic Segmentation*. CVPR 2020 (MiB: unlabelled old classes are not background, C3).
27. C. Peng, K. Zhao, B. C. Lovell. *Faster ILOD: Incremental Learning for Object Detectors based on Faster RCNN*. Pattern Recognition Letters 2020 (dense output distillation).
28. M. Wortsman et al. *Robust fine-tuning of zero-shot models*. CVPR 2022 (WiSE-FT, weight interpolation, C4); M. Wortsman et al. *Model soups*. ICML 2022.
