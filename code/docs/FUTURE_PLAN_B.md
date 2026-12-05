---
title: "Future plan B — cross-dataset continual learning towards the AI-TOD state of the art"
subtitle: "Plan only, nothing implemented"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "18 November 2026"
---

# 1. Goal

The current work improves *incremental* results on AI-TOD and compares with YOLO-IOD on COCO. Beating the **overall** AI-TOD-v2 state of the art is not its goal. Plan B describes how continual learning across datasets could be used to try that later.

| Method | AI-TOD-v2 test AP | Note |
|---|---|---|
| Dome-DETR-L + ReDHF | 35.7 | NeurIPS 2026, arXiv 2611.07994 |
| Dome-DETR-L | 34.6 | ACM MM 2025; its repository picks the best checkpoint on the test set; last-epoch AP ≈ 34.1 |
| YOLO-World-X joint (our v1, val) | 26.5 | 800 px, 20 epochs, train → val |

The gap is large (about 8–9 AP). It cannot come from continual learning alone; it needs a stronger tiny-object detector and/or more aerial data.

# 2. Idea

Learn aerial detection **in stages across datasets**: for example VisDrone and DOTA first, then AI-TOD. Continual learning (CPR, IKS, CAKD and the B-improvements of this project) keeps the knowledge of the earlier datasets while adapting to AI-TOD:

1. **Stage 0 — external aerial data:** VisDrone2019-DET (vehicles, people at small scale) and DOTA-v2.0 (planes, ships, storage tanks, bridges, swimming pools, …). Class names are mapped to the AI-TOD names where they mean the same object (e.g. car / van / truck / bus → vehicle; pedestrian / people → person; plane → airplane).
2. **Stage 1 — AI-TOD:** all 8 classes, starting from the stage-0 model, with distillation from it so that it keeps the extra knowledge. Alternatively AI-TOD can be split again (e.g. 4+4) to report a continual-learning result.
3. **Evaluation:** AI-TOD-v2 test set, trainval → test protocol, last checkpoint, test never used for choices.

# 3. Rules that must hold

- **Declare the extra data.** Results with external data are reported separately from the standard AI-TOD protocol and are not presented as directly comparable.
- **No test leakage.** AI-TOD was built from DOTA-v1.5, xView, VisDrone2018, Airbus Ship and WiderPerson. Images (or crops of images) that are in the AI-TOD **test** set must be removed from the external data before stage 0. This needs a matching step (source file names where available, otherwise image hashing of crops).
- **Same model selection rule as now:** best checkpoint only on a held-out slice of the training data.

# 4. Work packages

| # | Work | Output |
|---|---|---|
| 1 | Download VisDrone2019-DET and DOTA-v2.0; crop DOTA to 800 × 800 tiles like AI-TOD | datasets on the DGX |
| 2 | Class mapping table and a leakage filter against the AI-TOD-v2 test images | mapping file, list of removed images, report |
| 3 | Add the datasets to `prepare_data.py` / `DATASETS` (a new dataset kind with several sources) | new settings, e.g. `x_stage0 → aitod` |
| 4 | Stage 0 training (YOLO-World-X with the best AI-TOD switches, P2 if it helped) | stage-0 model and its AP on AI-TOD val |
| 5 | Stage 1 on AI-TOD trainval with CAKD from the stage-0 model | test AP |
| 6 | Optional stronger detector: try the same staged recipe on Dome-DETR (code public) | test AP |
| 7 | Report: data declared, leakage check, comparison with SOTA | Markdown + PDF |

# 5. Cost and risks

- **GPU time:** VisDrone (≈ 6.5k training images) and DOTA tiles (tens of thousands) at 800 px add about 1–3 days per training run on 2 × A100. Dome-DETR-L itself needs about 30 min per epoch on 2 × H200 for 160 epochs, which is far beyond our budget.
- **Risk 1:** the YOLO-World-X baseline is about 8 AP below SOTA; extra data may close only part of that gap.
- **Risk 2:** label definitions differ between datasets (e.g. what counts as "vehicle"), which can confuse the model.
- **Risk 3:** leakage is easy to miss; without a careful filter the result is not valid.

# 6. Decisions needed before starting

1. Which external datasets (VisDrone, DOTA, both, others).
2. Which detector (YOLO-World-X with our improvements, or Dome-DETR).
3. How much GPU time can be spent.
4. Whether a cross-dataset result is acceptable for the report, declared as using extra data.
