---
title: "BTPYOLOAITODV2 — Code guide"
subtitle: "How the code works: files, data flow, switches, resume and requeue"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "24 November 2026"
---

# 1. The big picture

`BTPYOLOAITODV2` is the official YOLO-IOD code plus our own package `YOLO-IOD/aitod/`, which runs the whole incremental experiment step by step. It is a copy of `BTPYOLOAITOD` (now read-only), itself a copy of `BTPNEWYOLOTEST` (v1). Every improvement sits behind its own switch, and **all switches OFF = v1**. V2 adds the per-experiment lock, the DIOR-IOD dataset (STAR-IOD protocol) and the switches C1–C4; everything V2 adds is summarised in §11.

```
BTPYOLOAITOD/
  config.env              all paths; every script sources it
  CHANGES.md              what differs from BTPNEWYOLOTEST
  setup/                  environment (01), AI-TOD download (02, not needed: exists),
                          weights (03), COCO download (04), AI-TOD-v2 labels (05)
  run/                    check_ready.sh (CPU readiness check), gpu_free.sh and
                          smoke_test.sh (GPU smoke test, CUDA_VISIBLE_DEVICES, not
                          sbatch), run_all.sbatch (one or more experiments in one job, auto requeue),
                          submit.sh, status.sh, experiments.sh, mem_monitor.sh
  docs/                   these documents (Markdown + PDF)
  YOLO-IOD/
    aitod/                OUR pipeline (section 2)
    configs/aitod_base/   800-px base config (AI-TOD)
    configs/coco_base/    640-px base config (COCO, = released settings)
    data/texts/           vocabularies (COCO 270 names, aerial 82 names)
    yolo_world/           YOLO-IOD method + our patches and new modules (section 3)
    third_party/mmyolo/   vendored mmyolo; assigner patched (memory-safe, A3, A3b)
    script/               released scripts (the LoCo groups are read from here)
  outputs/<experiment>/   everything an experiment produces (section 5)
  logs/                   Slurm logs
```

# 2. The `aitod` package (our pipeline)

| File | What it does |
|---|---|
| `common.py` | Paths, classes, settings, hyper-parameters (`HP`), **switches** (`IMPROVE`, `IMPROVE_HP`), options, datasets (`DATASETS`), **experiments** (`EXPERIMENTS`), helpers. |
| `pipeline.py` | The driver. Runs all steps of an experiment in order, skips finished steps, resumes trainings, retries out-of-memory with a smaller batch, reuses identical steps of a reference experiment, writes the summary. |
| `direct_run.py` | The direct run (§7): runs experiments on 2 user-chosen GPUs while the job waits; watches GPU memory, stop requests and Ctrl+C; one runner at a time via a lock. Controls starting and stopping only. |
| `prepare_data.py` | Builds per-stage train / val (/ test) json files and class-text files for every setting; AI-TOD train→val, AI-TOD trainval→test, COCO. |
| `gen_configs.py` | Writes the mmengine training config of every training. Adds one marked block per improvement that is ON. |
| `cpr_unknown.py` | CPR for future classes: YOLO-World finds "unknown" objects, K-Means groups their names (A4: aerial vocabulary, synonym exclusion). |
| `pseudo_label.py` | CPR for old classes: the previous model labels old classes on new images (B1: per-class thresholds). |
| `merge_weights.py` | Puts the old model and the current-stage teacher into one start checkpoint for the incremental model. |
| `dior.py` (V2) | DIOR-IOD loaders (STAR-IOD release or official DIOR), class-name mapping, monitoring subset. |
| `check_dior_split.py` (V2) | Split check against STAR-IOD Table 1 (`run/check_dior_split.sh`). |
| `replay.py` (V2, C1) | Memory selection (`build`), memory images out of / back into the pseudo-labelled json (`split`, `merge`). |
| `interpolate_weights.py` (V2, C4) | Blends the old and the new checkpoint (model and EMA weights). |
| `train.py` | Resumable IKS training (importance pass, masks saved, resume with the same masks); atomic checkpoint saving. |
| `evaluate.py` | Evaluates a checkpoint with the AI-TOD or COCO protocol (optionally on the test set). |
| `calibrate_iks.py` | B2: computes the target importance coverage from the importance files of an all-OFF run. |
| `summarize.py` | Result tables of one experiment (`results/summary.md`, csv, json). |
| `compare.py` | Table of all experiments of a dataset, with differences to the baseline, v1 and the paper. |
| `check_v1_equivalence.py` | Rebuilds all v1 configs with this code and compares them with the v1 configs (all OFF must be identical). |
| `checks.py` | Readiness checks (`run/check_ready.sh`): environment, files, data, metric, improvement code, CPU dry runs of every model kind (all OFF and all ON). |

# 3. Changes inside `yolo_world` and `mmyolo`

Paths below are inside `YOLO-IOD/yolo_world/` unless they start with `mmyolo:` (= `YOLO-IOD/third_party/mmyolo/mmyolo/models/task_modules/assigners/`).

| File | Change | Switch |
|------------------------------------|----------------------------------------------|------|
| `engine/hooks/stage_warmup_hook.py` (new) | `StageWarmupParamSchedulerHook`: warm-up = min(v1 warm-up, 15 % of the stage) | A1 |
| `datasets/rfs_dataset.py` (new) | `RepeatFactorMultiModalDataset`: LVIS repeat-factor sampling of a stage | A2 |
| `models/assigner/utils.py` and `mmyolo: utils.py` (identical) | `nwd_overlaps`, `blend_nwd`, `add_tiny_candidates`, `AssignDiagnostics` | A3, A3b |
| `models/assigner/` `batch_task_aligned_assigner_v2.py` and `mmyolo:` `batch_task_aligned_assigner.py` | optional `nwd_cfg`, `tiny_cfg`; diagnostics logging | A3, A3b |
| `models/necks/p2_pafpn.py`, `models/backbones/p2_backbone.py` (new) | P2 level: the neck adds P2 after P3–P5; the backbone also returns stage 1 | A5 |
| `engine/runner/iks_adaptive.py` (new) | coverage of a ratio and the solver for the adaptive ratio (numpy) | B2 |
| `engine/runner/gps_loops.py` | `adaptive_iks` (B2) and `full_train_patterns` (A5: new layers fully trainable) | B2, A5 |
| `models/detectors/yolo_iod.py` | `scale_kd`: size weights in both distillation losses | B3 |
| `evaluation/aitod_metric.py` | `size_protocol='coco'`: the same metric code with COCO size ranges | COCO |
| `models/detectors/yolo_iod.py` | V2: `old_score_protect` in `kd_cfg` → `loss_old_score_protect()` (old model's forward first, its scores mapped onto each image's text order by `c3_soft_targets()`) | C3 |
| `models/dense_heads/yolo_world_cross_kd_head_score.py` | V2: if `c3_soft` is set, old-class channels at non-positive anchors get the old model's score as BCE target | C3 |

All new arguments have defaults that give the original behaviour (`None`, empty list).

# 4. How a switch reaches the code

```
common.py  IMPROVE (all False)  +  EXPERIMENTS[name]['improve'] (switches ON)
      |
pipeline.py  Pipeline(experiment) -> self.improve      (checked: implemented?)
      |                                \
      |  configs: gen_configs.write_config(..., improve=...)
      |     -> improvement_blocks(): one marked block per switch at the end
      |        of the config, e.g.
      |        # ===== BTPYOLOAITOD improvement A3 nwd =====
      |        model['train_cfg']['assigner']['nwd_cfg'] = dict(weight=0.5, ...)
      |                                 \
      |  command arguments: CPR (A4: --vocab, --exclude-names, thresholds),
      |                     pseudo-labels (B1: --adaptive)
      v
mmengine builds the hook / dataset / assigner / model from the config
```

| Switch | Config block (kinds) | Command argument |
|---|---|---|
| A1 `stage_warmup` | `default_hooks.param_scheduler` type (base, teacher, task, joint) | – |
| A2 `rfs` | `train_dataset` type (base, teacher, task, joint) | – |
| A3 `nwd` | `model.train_cfg.assigner.nwd_cfg` (all trainings) | – |
| A3b `tiny_assign` | `model.train_cfg.assigner.tiny_cfg` (all trainings) | – |
| A4 `aerial_vocab` | – | CPR: `--vocab`, `--exclude-names`, `--skip-scores 0.3`, `--score-threshold 0.3` |
| A5 `p2_head` | backbone, neck, head, prior generator (all trainings); `train_cfg.full_train_patterns` (base, teacher) | – |
| B1 `adaptive_pseudo` | – | pseudo-labels: `--adaptive 0.1,0.05,0.5` |
| B2 `adaptive_iks` | `train_cfg.adaptive_iks` with the calibrated target (base, teacher, task) | calibration step |
| B3 `scale_kd` | `model.kd_cfg.scale_kd` (task) | – |
| C1 `replay` | – | steps `s{t}_replay_mem` (`replay.py build`), pseudo-labels on train + memory, `s{t}_replay_new` (`split` → teacher `pseudo_label.py` → `merge`); task `train_ann` = `train_part{t}_ps_replay.json` |
| C2 `precise_pseudo` | – | pseudo-labels: `--kmeans 0.05,0.1,0.5,10` |
| C3 `old_score_protect` | `model.kd_cfg.old_score_protect` (task) | – |
| C4 `weight_interp` | – | steps `s{T-1}_interp_a{alpha}` after the last stage (evaluation only) |
| D1 `strong_base_teacher` | base: `gps_ratio` 0.8 in `train_cfg`; teacher: plain loop (`STD_LOOP`, as joint) + marker block | – (resume: the teacher needs no `iks_state.pth`) |

To see exactly what a switch changes in the configs:

```
cd YOLO-IOD && python -m aitod.check_v1_equivalence \
    --v1-run /home/ashutosh/BTPNEWYOLOTEST/outputs/main --improve nwd
```

# 5. Data flow of one incremental setting (example 4+4)

```
prepare_data         data/c4_4/train_part{0,1}.json, val_part{0,1}.json, texts_*.json,
                     manifest.json      (stage t: images with stage-t classes,
                                         only stage-t boxes; val: classes 0..t)
s0_cpr               YOLO-World + vocabulary -> unknown boxes -> K-Means clusters
                     -> data/c4_4/cpr/train_part0_cls_out.json (+ centres, texts)
s0_base              base model: stage-0 classes + unknown clusters, IKS (K=20 %)
                     -> work/c4_4/s0_base/epoch_20.pth (+ best_*.pth)
s0_eval              eval/c4_4/stage0.json
s1_pseudo            old model labels old classes on stage-1 images
                     -> data/c4_4/train_part1_ps.json (+ _stats.json)
s1_teacher           current-stage teacher: stage-1 classes only, from YOLO-World
s1_merge             old model + teacher -> work/c4_4/s1_task_init.pth
s1_task              incremental model: GT + pseudo-labels, CAKD with both teachers,
                     IKS (K=12 %) -> work/c4_4/s1_task/epoch_20.pth
s1_eval              eval/c4_4/stage1.json (all 8 classes)
summary              results/summary.md, csv, json
```

For more stages, `pseudo → teacher → merge → task → eval` repeats with the previous incremental model as the old model. Joint training is one plain training plus one evaluation.

**Datasets.** `aitod` and `coco` evaluate on their val parts. `aitod_test` holds out 3 % of trainval as the validation set (to pick `best`), and its evaluation steps use the stage's `test_part{t}.json` (`evaluate.py --test-ann`).

# 6. Folders of an experiment

```
outputs/<experiment>/
  experiment.json        switches, options, dataset; a resubmission must match
  data/                  prepared json files per setting (+ CPR, pseudo-labels)
  configs/<setting>/     generated configs (one per training)
  work/<setting>/<name>/ checkpoints (epoch_N.pth, best_*.pth), iks_state.pth,
                         importance files, mmengine logs
  eval/<setting>/        stage{t}.json metrics
  eval_work/             evaluation work files
  state/                 one .done file per finished step (with its signature),
                         .batch.json (per-GPU batch / accumulation per training)
  step_logs/             full log of every step
  results/               summary.md, final_models.csv, per_stage.csv,
                         per_class.csv, all_results.json
outputs/_shared/         B2 calibration files
outputs/_comparison/     compare.py tables
```

# 7. Resume, checkpoints and requeue

**Steps.** Every finished step writes `state/<step>.done`. A new submission skips finished steps.

**Trainings.**

- mmengine saves a checkpoint every epoch and keeps the last two, plus `best_coco_bbox_mAP_epoch_*.pth`, the better of the validations at epochs 10 and 20. Validation does not change training.
- Writes are atomic: `train.py` replaces mmengine's `save_checkpoint` with "write `<file>.tmp`, then rename".
- On a restart the pipeline finds the newest complete checkpoint (an incomplete one is renamed `.incomplete`) and resumes. The model, optimizer, EMA, epoch and iteration counters come from the checkpoint; the IKS masks come from `iks_state.pth`, so the importance pass is not repeated.
- The training resumes at an epoch boundary. A stop loses at most the epoch in progress.
- Data-loader order and augmentation draws after a resume are not bit-identical to an uninterrupted run (as in v1), so a resumed training matches an uninterrupted one only up to this randomness.

**Out of memory.** The pipeline retries with half the per-GPU batch and twice the accumulation (same effective batch), up to three times.

**Requeue (`run/run_all.sbatch`).**

- `#SBATCH --signal=B:USR1@900`: 15 minutes before the 2-day limit the batch script gets `USR1`.
- The script stops the pipeline (which stops its child process group), then calls `scontrol requeue $SLURM_JOB_ID`.
- With `--requeue` and `--open-mode=append` the job goes back into the queue with the same id and continues the same log files.
- When it starts again, `SLURM_RESTART_COUNT` is printed and the pipeline continues as above.
- After `scancel` there is no requeue; submitting again continues.

**Several experiments in one job (`run/run_all.sbatch`, `run/submit.sh`).** The batch script takes a list of experiments and runs `python -m aitod.pipeline --experiment <e>` for each in order. After a requeue it starts the list again; finished experiments pass through in seconds because all their steps are skipped. A failed experiment is recorded and the next one starts, except experiments whose `reuse_from` failed in this job (they are skipped, so they do not retrain steps they would normally reuse). `submit.sh` expands group names with `expand_experiments()` and checks every experiment before calling `sbatch`.

**Direct run (`aitod/direct_run.py`, `run/run_direct.sh`, `run/runner_lock.sh`).**

- *One runner at a time.* The sbatch job and the direct run both hold `outputs/_runner/runner.lock` (`flock`) while they work. The direct run passes the lock to the pipeline process, so the lock stays held even if the direct run itself dies; the pipeline's training processes do not hold it.
- *Two jobs.* If the lock holder (`current.txt`) is another of our Slurm jobs that `squeue` reports as running, the starting job does not touch it: it closes the lock file, calls `scontrol requeue` on itself and exits, so its GPUs are free at once. With the QOS `gpu_limited` (3 GPUs per user) this cannot happen; it is a guard. Because the logic lives in `runner_lock.sh`, which a job reads when it starts, it also applies to jobs submitted before the change (Slurm keeps their own copy of `run_all.sbatch`).
- *Handover.* At its start the job (`take_runner_lock` in `runner_lock.sh`) tries the lock; if a direct run holds it, the job writes `outputs/_runner/STOP_DIRECT` and waits (10 min, then it stops the direct run by its process ids - only ids whose command line still shows `aitod.direct_run` / `aitod.pipeline` - then 5 more min). The direct run checks for that file every 5 s, stops and exits; the job takes the lock and keeps it until it ends. A leftover `STOP_DIRECT` from a job that is no longer running is moved aside when a direct run starts.
- *Watching.* Every 5 s the direct run reads the free memory of its 2 GPUs (`nvidia-smi`, `CUDA_DEVICE_ORDER=PCI_BUS_ID` so the numbers match). Below 10 GB on either GPU it stops.
- *Stopping.* SIGTERM to the pipeline's process group; the pipeline's handler sends SIGTERM to the training's process group and waits until all its processes are gone (SIGKILL after 120 s), so the GPU memory is free when the direct run reports the stop. The pipeline writes the training's process group to `outputs/_runner/child.pgid` (blanked when the process ends); the direct run checks it after a stop and refuses to start while an earlier group is still alive.
- *Memory cap.* With `BTP_RUNNER=direct` the pipeline computes, before every command, cap = (least free memory of the two GPUs) − 10 GB − 3 GB, at most 48 GB (smoke test: 16 GB), and passes it as `AITOD_GPU_MEM_GB` (`apply_gpu_mem_cap()` in `common.py`, the same mechanism as the smoke test). A cap below 32 GB (smoke: 16 GB) stops the run. v1 used 20–24 GB per GPU during training; its ~64 GB peaks at the start of each training are cuDNN autotuning, which takes what is available.
- *Out of memory.* With `BTP_RUNNER=direct` there is no smaller-batch retry: the pipeline exits with code 75 and the direct run stops.
- *Ctrl+C / SIGTERM* stop the run; *SIGHUP* (closed ssh session) is ignored, so a run started without `screen` keeps going (its output still goes to the log file).
- *Record.* Every finished training stores `runner` (e.g. `slurm job 5301` or `direct run on GPUs 0,3`) and `gpus` in its `state/*.done` file and in its step log.
- *Tests.* `run/smoke_direct.sh` (via `bash run/smoke_test.sh direct`) runs the tiny pipeline through the direct run and checks lock, low-memory stop (simulated with `outputs/_runner_smoke/SIMULATE_LOW_MEMORY`), handover (`runner_lock.sh test-handover`), Ctrl+C and completion. Smoke tests use `outputs/_runner_smoke`, so they never block the real runs.

**Guard.** `experiment.json` stores the switches, options, dataset and hyper-parameter overrides. A submission with different values for the same folder stops at once.

# 8. Reuse of identical steps

**Code fingerprint.** The fingerprint covers every `.py` and `.json` file of `aitod`, `yolo_world`, `configs`, `data`, the vendored mmyolo and `script`, except the files that only control running, stopping and reporting (`FINGERPRINT_EXCLUDE` in `pipeline.py`: `pipeline.py`, `direct_run.py`, `checks.py`, `compare.py`, `check_v1_equivalence.py`). So a fix in how runs start or stop never makes finished steps of the reference experiment unusable for reuse. Anything that changes what a step computes is in the config text or command, which are part of each signature.


An ablation experiment names a reference (`reuse_from`, normally `aitod_baseline`). Before running a step the pipeline computes its **signature**: an md5 of

- the code fingerprint (all `.py` and `.json` files of `aitod`, `yolo_world`, `configs`, `data`, `script` and vendored mmyolo);
- the dataset;
- the generated config text with the run folder name replaced by `<RUN>`, or the command arguments;
- the signatures of all steps it depends on.

If the reference run finished the same step with the same signature, the step's outputs are **linked** (symbolic links) instead of computed again, and the step is marked done with the reference's information. Any difference (other switch, other code, other input) gives a different signature, and the step runs normally.

Examples (checked with a simulated run):

| Experiment | Reused from the baseline | Run again |
|---|---|---|
| B1 | CPR, base, base eval, teacher, merge | pseudo-labels, incremental model, eval |
| B3 | CPR, base, base eval, pseudo-labels, teacher, merge | incremental model, eval |
| A4 | teacher | everything that depends on CPR |
| A1, A2, A3, A3b, A5, B2 | CPR | all trainings |

**V2 per-experiment lock (replaces the project lock for sbatch jobs).** `run_all.sbatch` takes `outputs/<experiment>/runner.lock` (`take_experiment_lock` in `runner_lock.sh`, fd 8) before it starts an experiment and releases it when the experiment ends or the job requeues. If another of our jobs holds it, the experiment is skipped (`BUSY`) and listed at the end. Lock owner: `runner_current.txt`; history: `runner_history.log`. Two jobs can therefore run at the same time (QOS: 3 GPUs, 2 jobs) as long as they work on different experiments; reuse only links steps whose reference has written its `.done` file. The direct run and its project lock (above) belong to `BTPYOLOAITOD`; in V2 `run_direct.sh` is disabled.

**V2 GPU count.** `EXPERIMENTS[...]['gpus']` (default 2). `submit.sh` asks for that many GPUs and refuses a job whose experiments need different counts; `Pipeline.run()` stops if the visible GPUs differ (not in smoke tests). Because the per-GPU batch and accumulation enter each training's config, runs on different GPU counts never reuse each other's steps.

# 9. Checks

| Check | Where | What |
|---|---|---|
| `checks.py` (`run/check_ready.sh`) | CPU, no queue | environment, versions, weights, CLIP, AI-TOD files, line endings, memory-safe assigner, metric (AI-TOD and COCO protocols), improvement units (assigner options OFF are identical; NWD exact; tiny boxes get candidates; A1 lengths; A2 factors; B1, B2, B3 helpers), CPU dry runs with all switches OFF and ON |
| `check_v1_equivalence.py` | start of the smoke test (CPU) | all OFF regenerates the 29 v1 configs (only the documented best-checkpoint line differs) |
| smoke test (`run/smoke_test.sh`) | directly on free GPUs (`CUDA_VISIBLE_DEVICES`), not `sbatch` | the whole pipeline on a tiny subset with all switches OFF and ON, including resume after a stop and the out-of-memory retry; 16 GB cap per process; automatic restart after an outside kill |

The pipeline's smoke mode (`--smoke`) uses the tiny subset, 2 epochs per stage, and the settings joint, 4+4, 2+2+2+2 (COCO: joint, 40+40, 20-20).

# 10. How to add something

**A new setting** (same dataset): add it to `SETTINGS` in `common.py` (protocol, group sizes, class order, paper name, dataset). For a fixed LoCo grouping give `release_groups`.

**A new experiment:** add an entry to `EXPERIMENTS`: dataset, settings, switches ON, `joint_ref`, `reuse_from`, optional `hp_override`. To run it with others in one job, add it to a list in `EXPERIMENT_GROUPS` (put an experiment after the one it reuses).

**A new improvement:**

1. add a switch to `IMPROVE` (default `False`), an id to `IMPROVE_IDS` and parameters to `IMPROVE_HP`;
2. implement it so that the default (switch OFF) is the old code path;
3. add a config block in `gen_configs.improvement_blocks()` or a command argument in `pipeline.py`;
4. add a unit check in `checks.py`;
5. run `check_v1_equivalence` (all OFF must stay identical);
6. document it in `METHODS_EXPLAINED.md` and `CHANGES.md`.

**A new dataset:** add a loader branch in `prepare_data.load_dataset()` that returns COCO-style train / val (/ test) with category names, a `DATASETS` entry (base config, `max_dets`, size protocol, joint setting name, class names), its settings, and a quick-check settings list. (Example: `dior_iod`, §11.)

# 11. V2 additions in one place

| What | Where |
|---|---|
| DIOR-IOD data | `common.py` (`DIOR_NAMES`, `ORDER_DIOR_10_10`, `ORDER_DIOR_5X4`, `STAR_IOD_TABLE1`, settings `dior_*`, `DATASETS['dior_iod']`), `dior.py`, `prepare_data.py` branch, `check_dior_split.py` |
| DIOR evaluation | COCO metric, maxDets 100, every stage on `test_part{t}.json` (`evaluate.py --test-ann`); validation inside trainings on a fixed 500-image test subset, monitoring only |
| Switches C1–C4 | `IMPROVE`, `IMPROVE_IDS`, `IMPROVE_HP` in `common.py`; code as in the tables of §3 and §4 |
| Experiments, jobs | `aitod2_*`, `dior_*`; groups `dior_jobB` (2 GPUs), `aitod_jobA` (2 GPUs), `dior_jobC` (1 GPU) |
| Lock, GPU count | §7 (V2 paragraphs) |
| Smoke modes | `run/smoke_test.sh` modes `aitod_c`, `dior_off`, `dior_on`, `dior_1gpu`, `v2` |
| Data flow with C1 (stage t) | `s{t}_replay_mem` → `s{t}_pseudo` (on stage data + memory) → `s{t}_teacher` → `s{t}_merge` → `s{t}_replay_new` → `s{t}_task` (on `train_part{t}_ps_replay.json`) → `s{t}_eval` |
| Data flow with C4 | after the last `s{T-1}_eval`: `s{T-1}_interp_a0.2`, `s{T-1}_interp_a0.4` (blend on CPU → evaluation) → `eval_interp/`, `results/interp.md` |
