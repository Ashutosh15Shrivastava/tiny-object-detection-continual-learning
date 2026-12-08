---
title: "BTPYOLOAITODV2 — CHANGES"
subtitle: "What V2 changes against BTPYOLOAITOD, and (below) what BTPYOLOAITOD changed against BTPNEWYOLOTEST (v1)"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "24 November 2026"
---

> Paths on the PC in this file are relative to the BTP folder (the project root), so the folder can be moved.

# 1 Dec 2026 (22:10) — fixes from the V2 DGX audit: ON THE PC ONLY (not yet on the DGX)

An independent audit of this folder (`../ML_AUDIT_REPORT_V2_DGX_01DEC.md`) found no result-changing bug and confirmed the speed changes below; it found operational risks. Each finding was checked against the code (review: section 5 of that report). The three DGX jobs had already been submitted with the earlier code (Job A 5478 running, B 5480 and C 5481 pending), so **these code fixes are on the PC only** and must not be copied to the DGX before those jobs end. Previous files: `_to_delete/before_audit_fixes_20261201/`.

| File | Change (engineering only, results identical) | On the DGX? |
|---|---|---|
| `YOLO-IOD/yolo_world/evaluation/aitod_metric.py` | CRITICAL-1: workers in a `ProcessPoolExecutor` (a killed worker raises `BrokenProcessPool` → serial `evaluate()`; `multiprocessing.Pool` would wait forever); default processes ≤ one per 8 GB of `SLURM_MEM_PER_NODE`; `gc.collect()` before fork | **no**, after the jobs |
| `YOLO-IOD/aitod/evaluate.py` | CRITICAL-2: same `AITOD_DIST_TIMEOUT_S` (5,400 s) wrapper as `train.py` | **no**, after the jobs |
| `YOLO-IOD/aitod/pipeline.py` | HIGH-1: the line `find_unused_parameters = …` is left out of the training reuse signature | **no**, after the jobs (a new pipeline process would compute different signatures than the steps already finished → no reuse) |
| `YOLO-IOD/aitod/check_speedups.py` | tests for the above: killed worker → serial fallback with identical result; 64 GB job → ≤ 8 processes | **no** (tests the new metric) |
| `run/run_all.sbatch` | MEDIUM-2: resubmit text through `bash run/submit.sh <experiments>` (right GPU count, CPUs, memory); `trap '' TERM` before `scontrol requeue` | safe to copy now (not in the fingerprint; submitted jobs keep Slurm's own copy) |
| `YOLO-IOD/aitod/checks.py` | (18:55) misplaced `@check` decorator: the all-ON dry run is labelled correctly again | safe to copy now (labels only) |
| `config.env` | CRITICAL-1 mitigation without code: `AITOD_EVAL_PROCS` = 4 in a 64 GB job (Job C), 8 otherwise; read when a job starts | **yes** (appended on the DGX at 21:55; same text) |

Not changed (see the report's section 5): CRITICAL-3 (disk; check `df -h ~` and `quota -s` on the DGX), HIGH-1's OOM part, HIGH-2, MEDIUM-1 (`compare.py`, when results arrive), MEDIUM-3, LOW-1, LOW-2.

**Code fingerprint:**
- DGX jobs: `a3e96787…`.
- This PC copy: `3452cf32…`. The difference is only `evaluate.py` and `aitod_metric.py`; `pipeline.py`, `check_speedups.py` and `checks.py` are not in the fingerprint.

**Checked on the PC (no torch here):**
- all files compile; `bash -n`; LF endings;
- with mock objects: the `ProcessPoolExecutor` order equals pycocotools' order (up to 2,804 images × 8 classes and 20 classes), a killed worker falls back to the serial path with an identical result, and the worker limit is applied;
- `config.env` gives 4 / 8 / 8 for 64 GB / 128 GB / no Slurm.

**Decision 22:20 (user): NOT deployed.** All three jobs run the current DGX code; the only DGX change is the `AITOD_EVAL_PROCS` block of `config.env`. The folder, archive and `config.env` block below stay prepared as an option (the block does nothing while the folder does not exist on the DGX). **22:30 — prepared: the audit fixes for Jobs B and C only, without resubmitting:** a separate code folder on the DGX, `/home/ashutosh/BTPYOLOAITODV2_codeBC/YOLO-IOD`. It is this PC's `YOLO-IOD`: speed changes + audit fixes, fingerprint `3452cf32…`, archive `V2codeBC.tgz`. `config.env` (new block at its end) points `REPO_DIR` and `PYTHONPATH` to it **only** for Slurm jobs named `yoloaitod-dior_jobB` / `yoloaitod-dior_jobC`, and only if the folder exists. Job A (`yoloaitod-aitod_jobA`, running, also after a requeue) and smoke tests keep `BTPYOLOAITODV2/YOLO-IOD` (old code, fingerprint `a3e96787…`). Outputs, locks, weights and logs stay in `/home/ashutosh/BTPYOLOAITODV2`. B and C reuse steps only within their own jobs, so the two code versions never mix. Checked on the PC: the selection by job name, the fallback when the folder is missing, `bash -n`, LF. **Rollback before B or C starts:** rename the folder (`mv ~/BTPYOLOAITODV2_codeBC ~/BTPYOLOAITODV2_codeBC_off`). **On the DGX:** extract the archive, append the same block to `config.env`, run `check_speedups` in that folder, and optionally the `dior_1gpu` smoke test with `SLURM_JOB_NAME=yoloaitod-dior_jobC`. **Never copy these files into `BTPYOLOAITODV2/YOLO-IOD` while Job A runs.**

**To do before using these fixes in `BTPYOLOAITODV2/YOLO-IOD` itself** (after the current jobs):
1. Copy the files.
2. Run `bash run/check_speedups.sh`.
3. Run the smoke test `dior_1gpu`.
4. Submit new jobs.

# 1 Dec 2026 (afternoon) — speed changes (engineering only, same results)

Seven speed changes, from the review `claude/BTP_V2_SPEED_OPTIMIZATIONS_01DEC.md` (Project). **None changes training or the reported numbers.** Every new code path is compared bit for bit with the code it replaces by `aitod/check_speedups.py` (`bash run/check_speedups.sh`, CPU, also part of `run/check_ready.sh`). **Run it on the DGX before using this code.** Previous files: `_to_delete/before_speedups_20261201/`. The Google Cloud folders are not changed.

| # | Change | Files | Why it is safe | Switch-back |
|---|---|---|---|---|
| 1 | **No validation inside the trainings.** `HP['train_val']=False` → `val_begin = max_epochs + 1` in every generated `train_cfg`. Both loops also validate at the last epoch, so `val_interval` alone could not turn it off. | `common.py`, `gen_configs.py` | The validation was monitoring only: `best_*.pth` is never used (`use_best_for_next_stage=False`), and all numbers come from `s{t}_eval` / `joint/eval`. On AI-TOD the epoch-20 validation repeated `s{t}_eval` exactly. Validation runs in eval mode with EMA weights swapped in and out; train workers are re-seeded every epoch. | `HP['train_val']=True` |
| 2 | **Faster evaluation.** The detections go to `loadRes()` as an in-memory list built exactly like `results2json()` (no JSON written and read back). `COCOeval.evaluate()` runs its per-(image, class) work in forked processes: one task per (class, chunk of images), up to 16 processes, with results put back in pycocotools' order. `accumulate()` is unchanged. Falls back to the standard `evaluate()` on any error. | `yolo_world/evaluation/aitod_metric.py` | Same functions on the same data; only where they run changes. | `AITOD_EVAL_PROCS=1`, `AITOD_EVAL_JSON_FILE=1` |
| 3 | **Assigner: trimmed sub-batches.** Each image keeps its GT rows only up to its last real box (at least one). Consecutive images are grouped while sub-batch × rows × priors ≤ `AITOD_ASSIGN_MAX_ELEMENTS` (3e7, unchanged); an image above it is assigned alone, as before. Lower peak memory. | both assigner `utils.py` (mmyolo copy and `yolo_world`, identical) | Padded rows act only through masks; sums and maxima over rows are unchanged without trailing zero rows; `argmax` picks the first maximum, and real rows come first. **Not used with A3 (NWD)**, which gives padded rows a positive overlap. | `AITOD_ASSIGN_TRIM=0` |
| 4 | **Aligned GIoU** in the regression distillation (`loss_bbox_iou_kd`, normal and C3 paths): `aligned_generalized_box_iou(pb, gb)` instead of `generalized_box_iou(pb, gb).diag()`, which built a K × K matrix. | `yolo_world/models/detectors/yolo_iod.py` | Same operations in the same order per pair as torchvision 0.15.2; values and gradients equal. | — |
| 5 | **Checkpoint every 5 epochs** (`HP['save_epoch_intervals']=5`; the last epoch is always saved). The smoke test keeps 1 for its resume test. | `common.py`, `gen_configs.py`, `pipeline.py` | Saving does not touch training. Only a resume after a stop (2-day limit, crash) repeats up to 4 more epochs. | `HP['save_epoch_intervals']=1` |
| 6 | **IKS loop.** (a) The importance pass reads the finite-gradient test once per iteration, instead of 2 GPU syncs per parameter. (b) `ori_model` keeps exact copies of the trainable kernels only, instead of a deep copy of the whole model with teachers and CLIP: less GPU memory. (c) The mask restore uses a precomputed `ori × (1 − mask)` and two `_foreach` calls. | `yolo_world/engine/runner/gps_loops.py` | Same rule (a gradient with nan/inf is skipped), same values (mask is 0/1), same tensors. | — |
| 7 | **DDP without the unused-parameter search** (`find_unused_parameters=False`). The IKS freezing rules (`_freeze_all_linear`) are applied before DDP is built (`ResumableGPSRunner.wrap_model`); the loop applies them again (no-op). If DDP still reports a parameter without gradient, `step_train` repeats that training with `True` (stored in the step's `.batch.json`), resuming from its last checkpoint. | `train.py`, `gen_configs.py`, `pipeline.py` | Same parameters frozen, same optimizer, same averaged gradients (2-rank all-reduce). | `HP['find_unused_parameters']=True` |

Also changed:
- `check_v1_equivalence.py`: the three new config lines are listed as engineering-only differences.
- `checks.py`: new check `c_speedups`.
- `pipeline.py`:
  - the smoke check fails if a smoke training still validates;
  - `check_speedups.py` is excluded from the code fingerprint, like `checks.py`.
- New: `aitod/check_speedups.py`, `run/check_speedups.sh`.

**Reuse and code freeze.** The code fingerprint changes, so finished steps of runs made with the previous code are no longer reused by other experiments (they are retrained). Copy this code to the DGX only when no V2 job is running there.

Checked on the PC (no torch there): all files compile; LF line endings; the parallel-evaluate reassembly equals pycocotools' order (mock objects, 6 cases up to 2,804 images × 8 classes and 20 classes); the sub-batch grouping covers every image once, in order, within the budget (2,000 random batches). The torch, pycocotools and mmdet comparisons run only in the DGX venv: `run/check_speedups.sh`.

**Equality test result (1 Dec, 16:50):** `aitod/check_speedups.py` passed all 6 groups, **IDENTICAL on CPU and on GPU** (RTX 4060 laptop, WSL2, same pinned versions as the DGX: torch 2.0.1+cu118, torchvision 0.15.2, mmengine 0.10.3, mmcv 2.0.0, mmdet 3.0.0). Per-image evaluation was ~3× faster with 6 processes (32–35 s → 11 s). Two fixes to the test itself on the way, not to the project code: the loop's `runner` is a read-only property (`_runner` is set instead), and the IKS group uses deterministic cuDNN on a GPU, because it trains two model copies side by side. Still to do on the DGX: `run/check_ready.sh` and the smoke tests.

# 1 Dec 2026 — Google Cloud audit fixes brought into V2 (DGX backup)

The DGX jobs were still waiting in the queue, so they will start with this code. The method code is now **byte-identical to the Google Cloud copies** (`BTPGOOGLECLOUDJOBA/B/C/D`): code fingerprint `cbd4de34…` (was `30dcaa77…`). `common.py`, switches, experiments and configs are unchanged. The previous files are in `_to_delete/before_cloud_fixes_20261201/`.

| File | Change | Affects |
|---|---|---|
| `aitod/pipeline.py` | **Third audit MEDIUM-1:** `step_pseudo` labels only stage t's own images, also with C1 (labelling the memory images kept only their false detections and lowered C2's thresholds). **Fix C4:** `step_replay_new` gives the memory images exactly their own ground truth (no teacher labelling; now a CPU merge). The memory step is an input of `s{t}_replay_new`, not of `s{t}_pseudo`. The DGX messages (sbatch, `submit.sh`) are kept; no `BTP_GPUS_OVERRIDE`. | C1 runs only (`aitod2_A1A2_C1`, `aitod2_FULL_C1`) |
| `aitod/replay.py` | **Second audit CRITICAL-1:** memory boxes get `score` 1.0, every box of the training json must have a score (needed with fix C4; checked on a test json). | C1 runs only |
| `aitod/train.py` | Safeguard (fix C1 of the first audit): after the IKS importance pass every GPU loads GPU 0's masks. The masks were already identical; no change in results. | none |
| `yolo_world/engine/runner/gps_loops.py` | **Second audit HIGH-1:** only GPU 0 writes the importance file (atomic). Used only by B2 (off). | none |
| `run/experiments.sh` | **Tenth audit LOW-1:** lists named switch sets (`BEST_AITOD`, `BEST_COCO`) instead of crashing. | listing only |
| `config.env` | **Eleventh audit MEDIUM-1:** `export AITOD_DIST_TIMEOUT_S=5400` (90-min timeout between the GPUs inside every training; DGX validations kept the other GPU waiting 21–25 min of the default 30). | all runs (prevents timeouts) |

Checked on the PC: Python compiles, `bash -n`, LF endings, fingerprint recomputed (= the Google Cloud folders, 209 files), replay merge on a test json. Exemplar-free runs (FULL, A1A2, baselines, DIOR) train exactly as before apart from the longer timeout.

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
