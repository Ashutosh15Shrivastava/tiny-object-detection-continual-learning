---
title: "BTPYOLOAITODV2 — CHANGES"
subtitle: "What V2 changes against BTPYOLOAITOD, and (below) what BTPYOLOAITOD changed against BTPNEWYOLOTEST (v1)"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "24 November 2026"
---

# Part A — `BTPYOLOAITODV2` against `BTPYOLOAITOD` (24 Nov 2026)

`BTPYOLOAITODV2` is a copy of `BTPYOLOAITOD` (code and docs; no outputs, logs or weights), which is now read-only so the AI-TOD ablation results stay reproducible. Same layout and conventions. **All switches OFF still reproduce the 29 v1 configs** (`check_v1_equivalence`: 0 real differences), and **A1 + A2 generate byte-identical configs** to `BTPYOLOAITOD` (checked on the PC with the v1 run's data, 24 Nov).

## A.1 Folder, paths, environment
- `config.env`: project `/home/ashutosh/BTPYOLOAITODV2`; the venv `/home/ashutosh/venvs/BTPYOLOAITOD` is **reused read-only** (no new package needed); new variables `DIOR_SOURCE`, `DIOR_IOD_ROOT`, `DIOR_ROOT`, `DOTA_IOD_ROOT`, `DIOR_OFFICIAL_TRAIN` (default `trainval`).
- `run/run_all.sbatch`: `#SBATCH` paths point to V2.
- `config.env` `PYTHONPATH`: V2's own `YOLO-IOD/third_party/mmyolo` comes first, because the reused venv has mmyolo installed in editable mode from `BTPYOLOAITOD` (found by `check_ready.sh` on 24 Nov; both copies are identical, so nothing run before was affected).
- `setup/01_create_env.sh`: only **checks** the reused venv (versions of the pinned stack); never installs.
- New `setup/06_download_dior_official.sh` (fallback: official DIOR from the Zenodo mirror, md5-checked, resumable) and `setup/07_place_dior_dota_iod.sh` (extracts the STAR-IOD archives copied from the PC; prints their md5).
- `run/run_direct.sh` is **disabled** (direct runs are not used in V2: outside-Slurm kills at 10-minute marks, `CLAUDE.md` §4). `aitod/direct_run.py` is kept unchanged.

## A.2 Engineering (no effect on training results)
- **Per-experiment lock** (`run/runner_lock.sh` `take_experiment_lock`, used by `run_all.sbatch`): `outputs/<experiment>/runner.lock` instead of one lock per project. A 2-GPU and a 1-GPU job (QOS: 3 GPUs, 2 running jobs) can run at the same time on different experiments; an experiment held by another job is skipped. Lock history in `outputs/<experiment>/runner_history.log`; `status.sh` shows who works on each experiment; `runner_lock.sh test-exp-lock` tests it.
- **GPU count per experiment** (`EXPERIMENTS[...]['gpus']`, default 2; `experiment_gpus()`): `submit.sh` asks Slurm for exactly that count (1 GPU: 16 CPUs, 64 GB) and refuses to mix counts in one job; the pipeline refuses another count; `experiment.json` and `summary.md` record it.
- `pseudo_label.py`: an input box that already has a `score` keeps it (v1 input has none → unchanged); used by C1.
- `check_v1_equivalence.py`: no-op stubs for the new steps.
- `summarize.py`: DIOR-IOD title; GPU count line; `summarize_interp()` for C4.

## A.3 DIOR-IOD (`dior_iod`)
- `common.py`: `DIOR_NAMES` (text prompts), `ORDER_DIOR_10_10`, `ORDER_DIOR_5X4` (STAR-IOD's class lists), `STAR_IOD_TABLE1` (per-class counts), settings `dior_joint`, `dior_10_10`, `dior_5x4`; `DATASETS['dior_iod']`: 800 px, COCO metric (maxDets 100, COCO sizes), test-set evaluation of every stage, monitoring validations on a fixed 500-image test subset (never used for a choice).
- New `aitod/dior.py`: loaders for the STAR-IOD release (COCO jsons) and the official DIOR (VOC xml + ImageSets), name mapping, same cleaning rules as AI-TOD.
- `prepare_data.py`: `dior_iod` branch (stage rule unchanged = STAR-IOD's only new + co-occurrence).
- New `aitod/check_dior_split.py` + `run/check_dior_split.sh`: all 40 class counts against STAR-IOD Table 1, image files, per-stage counts and co-occurrence share.

## A.4 New switches (default OFF; details in METHODS_EXPLAINED Part 3b)
| Id | Switch | Where |
|---|---|---|
| C1 | `replay` (declared, not exemplar-free) | new `aitod/replay.py`; pipeline steps `s{t}_replay_mem` (before pseudo-labels) and `s{t}_replay_new` (after the teacher) |
| C2 | `precise_pseudo` | `pseudo_label.py --kmeans` (1-D k-means threshold per old class, floor 0.1) |
| C3 | `old_score_protect` | `yolo_iod.py` (`loss_old_score_protect`, `c3_soft_targets`), `yolo_world_cross_kd_head_score.py` (soft targets in `loss_by_feat`); config block in `gen_configs.py` (task) |
| C4 | `weight_interp` | new `aitod/interpolate_weights.py`; pipeline step `s{T-1}_interp_a{alpha}` (evaluation only) |
| D1 | `strong_base_teacher` (26 Nov) | `common.py`, `gen_configs.py` (teacher: plain training loop as joint training; base: IKS ratio 0.8 = the released YOLO-IOD value), `pipeline.py` (resume rule for the teacher) |
| D2 | `full_base` (26 Nov) | base stage trained with the standard loop of joint training (IKS freezes every 1-D parameter, the stem and the contrastive head, so an IKS base cannot re-calibrate them); `gen_configs.py` (loop), `pipeline.py` (resume rule), `train.py` (resume log line) |
| E0 | `kd_gpu_norm` (26 Nov) | distillation losses × (GPUs / 2) in `yolo_iod.py` (`loss` wrapper). The head multiplies the detection losses by the GPU count, the distillation losses are per-GPU sums, so without E0 a 1-GPU run distils twice as hard as a 2-GPU run. ON in every V2 experiment; on 2 GPUs nothing is written to the config, so 2-GPU runs are identical to runs without E0 |
| E1 | `teacher_bn_eval` (26 Nov) | `yolo_iod.py`: `train()` keeps the BN layers of both frozen teachers in eval mode (the runner calls `model.train()` every epoch, which put them back in train mode: batch statistics, drifting running statistics). Only BN; the heads are untouched (CLAUDE.md §7). A one-batch diagnostic prints an `[E1]` line (old model's scores, BN train vs eval) |
| A6 | `aerial_flip` (26 Nov) | `gen_configs.py`: the training RandomFlip becomes horizontal / vertical / diagonal, 0.25 each (boxes stay exact) |

**26 Nov changes (after a review of an external audit):** C3 no longer replaces the old-class targets at foreground anchors (an anchor assigned to an object, e.g. a new-class vehicle, keeps target 0 on the other classes); C2 adds a class-agnostic NMS (IoU 0.65) over the kept old-class pseudo-labels (the detector outputs multi-label boxes); `dior.py` and `check_dior_split.py` are left out of the code fingerprint so a DIOR loader fix cannot break step reuse in queued AI-TOD jobs.

**26 Nov, second review (`BTP_V2_CODE_REVIEW_SECOND_OPINION_26NOV.md`):** D2, E0, E1 and A6 added (table above). New headline set `FULL` = D1 D2 C2 C3 E1 A6 (with A1 A2 E0), exemplar-free. Checked on the PC: every config of the earlier switch sets (v1, A1A2, C2C3, D1C2C3, the old `aitod_c` set) is byte-identical to the 9bcaa19 code on 2 GPUs, with E0 ON; the CPR config does not change with FULL.

## A.5 Experiments and jobs
**26 Nov job order (headline first):** `dior_jobB` = joint → `dior_10_10_FULL` → `dior_10_10_A1A2` → `dior_10_10_A1A2_C2C3`; `aitod_jobA` = `aitod2_A1A2` → `aitod2_FULL` → `aitod2_FULL_C1` → `aitod2_A1A2_C1` → `aitod2_A1A2_C2C3` → `aitod2_FULL_C4` → `dior_10_10_baseline` → `aitod2_A1A2_D1D2`; `dior_jobC` (1 GPU) = `dior_5x4_FULL` → `dior_5x4_A1A2` → `dior_5x4_baseline` → `dior_5x4_A1A2_C2C3`. Dropped: `aitod2_A1A2_C2` (C2 alone), `aitod2_A1A2_C1_C4`; `aitod2_A1A2_D1` and `dior_10_10_A1A2_D1_C2C3` stay defined but are not in a job.

`aitod2_*` (AI-TOD, A1 + A2 base), `dior_*` (DIOR-IOD) and the groups `dior_jobB` (2 GPUs), `aitod_jobA` (2 GPUs), `dior_jobC` (1 GPU) in `common.py`; smoke modes `aitod_c`, `dior_off`, `dior_on`, `dior_1gpu`, `v2` in `run/smoke_test.sh`; `checks.py` adds the V2 unit check.

# Part B — `BTPYOLOAITOD` against `BTPNEWYOLOTEST` (v1), unchanged history

# CHANGES.md — what differs from `BTPNEWYOLOTEST` (v1)

`BTPYOLOAITOD` is a copy of `BTPNEWYOLOTEST` (v1, unchanged and read-only). With **every improvement switch OFF** it generates the same training configs as v1. `python -m aitod.check_v1_equivalence` rebuilds all 29 configs of the v1 run and compares them; the only difference is the documented best-checkpoint line (section 3). Its data preparation for AI-TOD gives the same splits as v1 (all settings, groups and per-stage image and box counts checked against `BTPDGXV1RESULTS`).

## 1. Copy, paths and environment
- **Copy:** all code of `BTPNEWYOLOTEST` (255 files, verified by md5); no outputs, logs or weights.
- **`config.env`:**
  - project `/home/ashutosh/BTPYOLOAITOD`;
  - new venv `/home/ashutosh/venvs/BTPYOLOAITOD`;
  - new variables `AITOD_V2_FULL_ROOT`, `COCO_ROOT`, `V1_PROJECT_ROOT`;
  - `RUN_NAME` is the default experiment.
- **`setup/01_create_env.sh`:** same pinned stack plus `gdown`. An old or incomplete venv is moved aside, never deleted.
- **`setup/03_download_weights.sh`:** copies the weights from the v1 project (checksum verified); downloads only if that is impossible.
- **New `setup/04_download_coco.sh`:** MS COCO 2017. Resumable `wget`; md5, with a zip test before rejecting anything; gentle chunked unpacking; image check.
- **New `setup/05_download_aitod_v2_full.sh`:** AI-TOD-v2 trainval/test labels from Google Drive (`gdown`) into a new folder, with checks.

## 2. Switches and experiments (`aitod/common.py`)
- **`IMPROVE`:** one on/off switch per improvement, all OFF by default:
  - A1 `stage_warmup`, A2 `rfs`, A3 `nwd`, A3b `tiny_assign`, A4 `aerial_vocab`, A5 `p2_head`;
  - B1 `adaptive_pseudo`, B2 `adaptive_iks`, B3 `scale_kd`.
- **`IMPROVE_HP`** holds the parameters of each switch. `AITOD_SYNONYMS` lists synonyms of the AI-TOD classes (A4).
- **`OPTIONS`:** `use_best_for_next_stage` (OFF = v1: the last checkpoint goes to the next stage).
- **`DATASETS`:**
  - `aitod`: train → val;
  - `aitod_test`: trainval → test, with a held-out 3 % slice to pick `best`;
  - `coco`: COCO 2017, YOLO-IOD protocol.
- **New settings:** COCO `joint`, `40+40`, `70+10`, `40-10`, `40-20`, `20-20`, `10-10`, and the LoCo versions. The LoCo groups are read from the released `script/loco_coco_split.py`.
- **`EXPERIMENTS`:** AI-TOD ablations, best combination, trainval → test, and COCO reproduction and improved runs.
  - `BEST_AITOD_SWITCHES` is to be filled in after the ablations.
  - `BEST_COCO_SWITCHES` is provisional.
  - `IKS_CALIBRATION_SOURCE` says where B2's calibration comes from.

## 3. Engineering changes (no effect on training results)
- **Best checkpoint:** `save_best='coco/bbox_mAP'`. The better of the two validations v1 already ran (epochs 10 and 20) is kept as `best_*.pth`. Reports and the next stage use `last`, as in v1.
- **Atomic checkpoints:** written to a temporary file and renamed (`train.py`).
- **Automatic requeue:** `run/run_all.sbatch` has `--requeue` and `--open-mode=append`. On the 15-minute warning (`USR1`) it stops the running step and calls `scontrol requeue`. It takes the experiment name as its argument.
- **Run scripts:**
  - **One job runs several experiments:** `run/run_all.sbatch` takes one or more experiment names and runs them one after another in the same job, so there is no queue wait between experiments. If one fails, the job goes on with the others (except those that reuse its steps) and lists the failures at the end.
  - `run/submit.sh <experiment or group> [more ...]` expands groups (`EXPERIMENT_GROUPS` in `common.py`, e.g. `aitod_ablations` = baseline + all ablations), checks the names, prints the run order and submits one job; extra `sbatch` options can follow the names.
  - `run/experiments.sh` lists the groups and experiments.
  - `run/status.sh <experiment or group>` shows the progress of one experiment or of every member of a group.
- **Direct run while the job waits (`run/run_direct.sh`, `aitod/direct_run.py`, `run/runner_lock.sh`):** the same experiments on 2 GPUs chosen by the user, outside Slurm. It stops at once when either GPU has less than 10 GB free, when the sbatch job starts (the job asks it to stop and continues from its progress), on Ctrl+C, or when a step runs out of memory (no smaller-batch retry). It never restarts by itself. Only one runner works on the project at a time (lock). Its memory per step is capped so it alone never pushes a GPU below the 10 GB margin. Same 2 GPUs and batch as the job, so training is unchanged; each finished training records which runner trained it. Tested by `bash run/smoke_test.sh direct`.
- **Code fingerprint for reuse** leaves out the files that only control running and stopping (`pipeline.py`, `direct_run.py`, `checks.py`, `compare.py`, `check_v1_equivalence.py`), so fixes there never invalidate finished steps.
- **GPU test before the experiments:** works as in v1, directly on free GPUs chosen by the user, not through `sbatch`. It is extended: first it checks that all switches OFF reproduce the v1 configs and computes the B2 calibration, then it runs the tiny pipeline with all switches OFF and with all switches ON (`off`, `on`, `all`, and COCO variants).
- **Readiness check:** additionally checks the improvement code, the COCO metric protocol, and does a second CPU dry run with all switches ON.
- **Experiment guard:** `outputs/<experiment>/experiment.json` records switches, options, dataset and hyper-parameter overrides. A submission with different values is refused.
- **Reuse of identical steps:** each finished step records a signature (code fingerprint, config text, command, upstream signatures). An ablation links identical finished steps of its reference experiment instead of recomputing them.
- **B2 calibration step:** `aitod/calibrate_iks.py` reads the importance files of an all-OFF run.
- **Evaluation:** `evaluate.py --test-ann` evaluates on the test set (trainval → test protocol). The evaluation work files go to `outputs/<experiment>/eval_work/`.
- **`summarize.py`:** dataset-aware (AI-TOD or COCO size columns). It takes the joint AP from `joint_ref` when the experiment has no joint run.
- **New `compare.py`:** one table of all experiments, with differences to the baseline, v1 and the YOLO-IOD paper (COCO).
- **New `check_v1_equivalence.py`:** described above.
- **`checks.py`:** `--light` mode, plus new checks of the improvement code, the COCO metric protocol and a CPU dry run with all switches ON.
- **Assigner diagnostics:** the assigners log how many ground-truth boxes have no candidate prior. This is logging only.

## 4. Improvements (each behind its switch; details in METHODS_EXPLAINED)

| Id | Files | Change |
|---|---|---|
| A1 | `yolo_world/engine/hooks/stage_warmup_hook.py` | warm-up = min(v1 warm-up, 15 % of the stage's iterations) |
| A2 | `yolo_world/datasets/rfs_dataset.py` | LVIS repeat-factor sampling per stage ($t = 0.2$, cap 4, fixed seed) |
| A3 | assigner `utils.py` (both copies), both task-aligned assigners | overlap = 0.5 · CIoU + 0.5 · NWD ($C$ = 12.8 px) in the assignment |
| A3b | same | a box with no candidate prior gets the 4 nearest finest-level priors |
| A4 | `aitod/cpr_unknown.py`, `data/texts/aerial_class_unknown.json`, `pipeline.py` | aerial vocabulary (82 names), synonyms of current classes count as known, CPR thresholds 0.3 |
| A5 | `yolo_world/models/necks/p2_pafpn.py`, `.../backbones/p2_backbone.py`, `gps_loops.py`, `train.py` | P2 level (P3, P4, P5, P2 order); new layers fully trainable in the stages that create them |
| B1 | `aitod/pseudo_label.py` | per-class thresholds $\tau_c = \mathrm{clip}(0.1 \cdot m_c/\bar m, 0.05, 0.5)$; statistics file |
| B2 | `yolo_world/engine/runner/iks_adaptive.py`, `gps_loops.py`, `aitod/calibrate_iks.py` | IKS ratio from the importance coverage, calibrated on the all-OFF run, bounds 0.5–2 × paper ratio |
| B3 | `yolo_world/models/detectors/yolo_iod.py` | CAKD weights × size weight $\mathrm{clip}(32/s, 1, 4)$, total weight unchanged |

## 5. COCO support
- `configs/coco_base/yolov8_x_mask-refine_640.py`: the released base config (640 px, 300 detections), in the same form as the AI-TOD base.
- `prepare_data.py`: COCO loader (ids, crowd flags and polygons kept; image order kept, so the LoCo random assignment with seed 42 is the released one).
- `yolo_world/evaluation/aitod_metric.py`: `size_protocol='coco'` (maxDets 1/10/100, sizes s/m/l), the same numbers as pycocotools.
- Quick-check settings for COCO (`run/quick_check.sbatch coco`).

## 6. Not changed
- **The YOLO-IOD method:** CPR, IKS, CAKD and the pseudo-label loss, when the switches are OFF.
- **Hyper-parameters (`HP`):** YOLO-World-X, 800 px for AI-TOD and 640 px for COCO, 20 epochs per stage with mosaic off for the last 10, AdamW lr 2e-4 (backbone × 0.1), effective batch 64 / 48, IKS 20 % / 12 %, CPR 30 clusters.
- **All v1 fixes:** IKS counter reset, missing masks, SyncBN in frozen teachers, memory-safe assigner, annotation ids from 1, AI-TOD metric, out-of-memory retry.
