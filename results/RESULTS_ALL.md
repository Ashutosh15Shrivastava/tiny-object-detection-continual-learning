# RESULTS.md — all experiment numbers

All AP values are in % on the AI-TOD protocol (maxDets 1500, IoU 0.50:0.95).

| Column | Meaning |
|---|---|
| vt / t / s / m | AP on objects with √area < 8, 8–16, 16–32 and > 32 px |
| Old / New | AP over the classes of the first stage / of the later stages |
| AbsGap | joint AP − incremental AP |
| RelGap | AbsGap ÷ joint AP |

---

## V2. `BTPYOLOAITODV2` on the DGX: **done, 3 Dec 2026** (final results of the project)
Source: `BTPYOLOAITODV2/logs/dgx_jobA_5478/`, `dgx_jobB_5480_final/`, `dgx_jobC_5481/` (each experiment's `results/summary.md`, `per_class.csv`; C4 values from the Job A log). Jobs 5478 (A, 2 GPUs), 5480 (B, 2 GPUs), 5481 (C, 1 GPU); all `COMPLETED`, no errors. YOLO-World-X, 800 px, 20 epochs per stage. One run per experiment (noise about ±0.6 AP). FULL = A1 A2 D1 D2 C2 C3 E1 A6 (+E0), exemplar-free.

### V2.1 DIOR-IOD, STAR-IOD protocol (COCO mAP 0.50:0.95, maxDets 100, test set, all classes after the last stage)
| Experiment | 10+10 (2 GPUs) | Old | New | Stage-0 AP | 5+5+5+5 (1 GPU) | Old | New | Stage-0 AP |
|---|---|---|---|---|---|---|---|---|
| YOLO-IOD baseline (E0 only) | 45.8 | 30.4 | 61.1 | 34.9 | 38.9 | 39.0 | 38.6 | 34.5 |
| A1A2 | 49.6 | 34.8 | 64.5 | 39.3 | 42.7 | 43.3 | 41.0 | 42.5 |
| A1A2 + C2 C3 | 50.9 | 37.4 | 64.5 | 39.3 | 46.8 | 48.9 | 40.4 | 42.5 |
| **FULL** | **53.7** | 43.3 | 64.2 | 48.2 | **49.5** | 52.2 | 41.5 | 55.2 |
| STAR-IOD (published) | 48.6 | | | | 36.9 | | | |
| GCD (published) | 46.9 | | | | 34.5 | | | |
| Joint (`dior_joint`, 2 GPUs) | 61.5 | | | | | | | |

FULL 10+10: AbsGap 7.8, RelGap 12.7 %. 5+5+5+5 first-stage classes (baseline / A1A2 / +C2C3 / FULL): airport 8.4 / 18.3 / 34.2 / 49.7; expressway service area 0.4 / 2.0 / 28.6 / 40.8; expressway toll station 13.2 / 14.4 / 28.3 / 39.0.

### V2.2 AI-TOD-v2 (train → val, maxDets 1500, 2 GPUs)
| Experiment | 4+4 AP | Old | New | 2+2+2+2 AP | Old | New |
|---|---|---|---|---|---|---|
| A1A2 (reference) | 18.7 | 19.9 | 17.4 | 16.8 | 20.5 | 5.4 |
| A1A2 + C2 C3 | 19.2 | 21.0 | 17.3 | 16.7 | 20.5 | 5.5 |
| A1A2 + D1 D2 | 21.9 | 25.8 | 17.9 | 17.3 | 21.3 | 5.4 |
| A1A2 + C1 | 22.5 | 27.2 | 17.7 | 21.0 | 26.0 | 5.8 |
| **FULL** | **22.5** | 26.9 | 18.1 | **18.1** | 22.5 | 4.9 |
| FULL + C4 (α 0.2 / 0.4) | 23.0 / 21.8 | | | 18.3 / 18.3 | | |
| **FULL + C1** | **25.2** | 32.3 | 18.1 | **22.6** | 28.5 | 5.0 |

Reference points: YOLO-IOD as released (v1, §1) 16.6 / 14.2; joint 26.5 (v1) and 26.9 (§0 run). Base model AP after stage 0 (4+4): A1A2 29.5, FULL 35.0. 4+4 per class (A1A2 → FULL → FULL+C1): airplane 19.2 → 28.8 → 34.7, bridge 0.3 → 8.7 → 18.1.

---

## 0. `BTPYOLOAITOD` ablations on the DGX: **done, 23 Nov 2026**
Source: `BTPYOLOAITODRESULTS/outputs/_comparison/aitod.md` and each experiment's `results/summary.md`; explained in `BTPYOLOAITOD_Results_Explained.pdf`.
Setup: as v1 (YOLO-World-X, train → val, 800 px, 20 epochs per stage, 2 × A100). Slurm jobs 5227 → 5232 (handover at the 2-day limit), 19 Nov 20:40 – 23 Nov 02:51 IST, 78 h. One run per experiment; run-to-run noise about ±0.6 AP (baseline vs v1).

| Experiment | 4+4 AP | Δ | vt | t | s | m | Old | New | RelGap | 2+2+2+2 AP | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (all OFF) | 16.3 | – | 3.0 | 14.2 | 27.4 | 40.3 | 17.7 | 15.0 | 39.4 % | 13.6 | – |
| A1 stage warm-up | 17.3 | +1.0 | 3.4 | 15.1 | 28.4 | 41.4 | 19.0 | 15.7 | 35.7 % | 15.4 | +1.8 |
| A2 repeat-factor sampling | 17.9 | +1.6 | 3.5 | 15.5 | 28.6 | 43.6 | 19.4 | 16.5 | 33.4 % | 14.7 | +1.1 |
| A3 NWD assigner | 16.4 | +0.1 | 2.9 | 14.2 | 27.6 | 40.1 | 18.1 | 14.6 | 39.2 % | – | – |
| A3b tiny-box candidates | 16.5 | +0.2 | 3.1 | 14.3 | 27.5 | 40.0 | 18.2 | 14.8 | 38.8 % | – | – |
| A4 aerial vocabulary | 16.2 | −0.1 | 2.9 | 14.2 | 27.5 | 39.6 | 17.8 | 14.6 | 39.8 % | – | – |
| A5 P2 head | 16.4 | +0.1 | 3.3 | 14.3 | 27.0 | 40.2 | 17.9 | 14.9 | 39.1 % | – | – |
| B1 adaptive pseudo-labels | 16.4 | +0.1 | 2.9 | 14.1 | 27.5 | 40.0 | 17.8 | 15.1 | 39.1 % | – | – |
| B2 adaptive IKS ratio | 16.3 | 0.0 | 2.8 | 14.2 | 27.4 | 39.5 | 17.8 | 14.8 | 39.5 % | 13.6 | 0.0 |
| B3 size-weighted KD | 16.6 | +0.2 | 3.1 | 14.4 | 27.5 | 40.6 | 18.0 | 15.2 | 38.5 % | – | – |
| **all ON** | **18.1** | **+1.8** | **4.5** | **16.3** | **28.8** | **42.9** | **20.4** | 15.8 | **32.7 %** | **15.8** | **+2.2** |

Joint (baseline run): 26.9 AP (v1 26.5); 2+2+2+2 baseline 13.6 (v1 14.2); 4+4 baseline 16.3 (v1 16.6).

**Main lessons:**
- A1 and A2 clearly help (+1.0 to +1.8 AP each). All ON is best (18.1 / 15.8, very tiny 4.5) but only 0.2–0.4 AP above the best single switch; its clear advantage is on very tiny objects.
- A3, A3b, A4, A5, B1, B2, B3 alone are within noise on the final model. A3b removes the 27–29 % of ground-truth boxes that had no candidate prior; A4 finds 687 aerial-named unknowns instead of 167 COCO-named ones; B2's ratios stay close to the paper's (0.11–0.23).
- Better base models lose more in the next stage: 4+4 base-class AP 23.5 → 17.7 (baseline), 31.3 → 20.4 (all ON). Bridge: 19.0 in the all-ON base model (joint 18.3) → 0.3 after stage 1. Forgetting of rare old classes is now the main limit.
- A1 fixes the short-stage problem: 2+2+2+2 stage 0 (220 iterations) 1.9 → 12.4 AP.

## 0.1 Read-only data checks (24 Nov 2026)
Source: AI-TOD v2 train labels (`annotations_v2.zip`, same stage rule as `prepare_data.py`; stage image counts 5,626 / 5,986 match the 4+4 manifest) and `BTPYOLOAITODRESULTS/outputs/*/data/c4_4/train_part1_ps_stats.json`.

**4+4: old-class objects in the stage-1 training images vs old-class pseudo-labels kept**

| Old class | Real boxes in stage-1 images | Share of the class's train boxes | Pseudo-labels: baseline / B1 / all ON | Upper bound on pseudo-label precision (baseline) |
|---|---|---|---|---|
| airplane | 336 (75 images) | 50.5 % | 1,237 / 997 / 1,928 | ≤ 27 % |
| bridge | 35 (16 images) | 5.8 % | 42 / 119 / 8 | – |
| storage tank | 1,386 (190 images) | 24.9 % | 3,563 / 3,244 / 3,245 | ≤ 39 % |
| ship | 1,943 (152 images) | 13.8 % | 11,897 / 12,483 / 6,232 | ≤ 16 % |

2+2+2+2: old-class boxes in later-stage images: stage 1 airplane 144, bridge 108; stage 2 airplane 336, bridge 35, storage tank 1,386, ship 1,942; stage 3 only 1 airplane, 1 ship.

**Lessons:** bridge is forgotten because 94 % of its objects are never seen after stage 0 (not because unlabelled bridges are trained as background); old-class pseudo-labels are mostly false positives. These motivate C1–C3 in `BTP_PLAN_TRACKAB_24NOV.md`.

## 1. Full baseline on the DGX (`BTPNEWYOLOTEST`): **done, 14 Nov 2026**

Source: `BTPDGXV1RESULTS/outputs/main/results/` (`summary.md`, CSVs); explained in `BTPDGXV1_Results_Explained.pdf`.
Setup: YOLO-World-X, the full train set (11,214 images), evaluated on val (2,804 images), 800 px, 20 epochs per stage, IKS 20 % / 12 %, 2 × A100. One Slurm job (5018), 26.6 h in total.

| Setting | AP | AP50 | AP75 | vt | t | s | m | Old | New | AbsGap | RelGap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| joint | 26.5 | 56.6 | 20.3 | 7.6 | 24.1 | 37.2 | 51.3 | – | – | – | – |
| c4_4 | 16.6 | 35.8 | 12.9 | 2.9 | 14.2 | 27.6 | 40.6 | 18.1 | 15.0 | 9.9 | 37.5 % |
| c7_1 | 15.0 | 31.9 | 11.5 | 2.7 | 12.8 | 25.3 | 40.2 | 16.1 | 7.7 | 11.4 | 43.2 % |
| c2_2_2_2 | 14.2 | 30.6 | 10.9 | 2.7 | 13.3 | 22.8 | 36.6 | 17.6 | 3.9 | 12.3 | 46.5 % |
| loco4_4 | 15.0 | 32.5 | 11.6 | 4.9 | 15.5 | 23.3 | 36.0 | 0.8 | 29.3 | 11.4 | 43.2 % |
| loco2_2_2_2 | 10.5 | 23.9 | 7.4 | 2.1 | 9.6 | 19.6 | 29.3 | 7.5 | 19.8 | 15.9 | 60.2 % |

LoCo 7+1 was not run (degenerate split: the new stage would have only 20 images).

### Per class (final models)
| Setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| joint | 32.2 | 16.8 | 44.8 | 38.4 | 31.4 | 33.5 | 12.6 | 2.1 |
| c4_4 | 16.9 | 0.0 | 29.3 | 26.1 | 19.1 | 29.8 | 10.0 | 1.1 |
| c7_1 | 12.9 | 0.5 | 35.0 | 24.2 | 14.2 | 25.7 | 7.7 | 0.0 |
| c2_2_2_2 | 3.0 | 0.0 | 35.1 | 24.4 | 15.6 | 27.4 | 7.8 | 0.0 |
| loco4_4 | 3.1 | 0.0 | 41.5 | 34.1 | 0.0 | 31.0 | 10.6 | 0.0 |
| loco2_2_2_2 | 0.2 | 0.0 | 14.1 | 21.5 | 9.0 | 29.5 | 10.1 | 0.0 |

### Main lessons (they motivate the `BTPYOLOAITOD` improvements)
- Forgetting is small (0–3.8 AP); weak learning inside each stage is large (7–12 AP).
- Short stages never leave the learning-rate warm-up (they peak at 1–11 % of the set learning rate).
- Rare classes collapse (windmill ≈ 0, bridge 0.0–0.5 in all incremental models).
- Very tiny objects suffer most (4+4 keeps 79 % of joint AP on medium objects but 38 % on very tiny); AP50 is more than 2 × AP.
- CPR finds few unknowns, often with names that make no sense in aerial images.
- LoCo isolates the rare classes into tiny stages on AI-TOD, so it is dropped from the AI-TOD experiments.

---

## 2. Reduced-scale run (`BTPGAURAV`): **done, 10 Nov 2026**

Source: `BTPGAURAV_results_20261110_2103/` (`summary.md`, `final_models.csv`, `per_class.csv`, `run_info.json`).

**Setup:**
- YOLO-World-L for training, YOLO-World-X for CPR; 800 px;
- 8 epochs per stage (mosaic off for the last 4); lr 5e-5; 1 image per step, 16 per update (12 for the incremental model);
- IKS 20% / 12%;
- data: a stratified subset of **1,500 training images** (42,156 boxes) and **700 validation images** (19,766 boxes), seed 0;
- hardware: RTX 4060 Laptop (8 GB). Total time **1.93 h**; peak GPU memory 4.1 GB in normal training, 6.2 GB in the incremental step; no skipped iterations.

### Final models
| Setting | AP | AP50 | AP75 | vt | t | s | m | Old | New | AbsGap | RelGap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| joint | 6.2 | 14.8 | 3.9 | 0.7 | 5.2 | 11.5 | 19.2 | – | – | – | – |
| c4_4 (YOLO-IOD) | 2.6 | 6.2 | 1.7 | 0.2 | 2.1 | 6.1 | 11.9 | 2.9 | 2.3 | 3.6 | **58.2%** |

### Per stage
| Setting | Stage | Classes | AP | AP50 |
|---|---|---|---|---|
| c4_4 | 0 | airplane, bridge, storage tank, ship | 2.9 | 6.8 |
| c4_4 | 1 | all 8 | 2.6 (old 2.9 / new 2.3) | 6.2 |

### Per class (final model)
| Setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| joint | 5.6 | 1.3 | 19.1 | 4.6 | 5.2 | 11.8 | 1.9 | 0.2 |
| c4_4 | 2.3 | 0.1 | 7.6 | 1.4 | 0.3 | 8.4 | 0.7 | 0.0 |

The c4_4 stage-0 model, on the old classes only, scored airplane 5.1, bridge 0.0, storage tank 3.3 and ship 3.4.

### Pipeline statistics
- **CPR** found 28 unknown boxes, grouped into 12 clusters (11 of them "car"). The COCO-derived vocabulary fits aerial scenes poorly.
- **Old-class pseudo-labels** in stage 1: 595 boxes.
- **Class imbalance:** vehicles are 82.3% of the training boxes.

### Interpretation
- **Old-class AP held** at its stage-0 level (2.9 → 2.9), so little forgetting happened during stage 1.
- **The large RelGap therefore comes mainly from weak per-stage models.** Each stage sees only 4 classes, a few hundred images and 8 epochs. Joint training benefits more from the shared data.
- **AP50 is about 2.4× AP.** Objects are *found*, but their boxes aren't tight. This is typical for 8–16 px objects, where a 1–2 px shift drops the IoU a lot.
- **Very-tiny AP is about 0**, and rare classes (windmill, bridge, person) score near 0.
- **These are low-budget numbers.** They are not comparable to the paper or to the AI-TOD literature, because of the subset, the smaller model and the fewer epochs.

---

## 3. Reference numbers (for context)
- **YOLO-IOD paper, COCO, AP:**
  - joint 54.5;
  - 40+40: 53.0 (RelGap 2.7%);
  - 70+10: RelGap 3.9%;
  - LoCo 40+40: 52.2.
- **AI-TOD literature** (approximate; verify before citing):
  - Faster R-CNN about 12.8 AP;
  - DetectoRS about 16;
  - tiny-object-specific methods about 20–26.
