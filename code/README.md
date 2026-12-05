# BTPYOLOAITODV2 — YOLO-IOD with switchable improvements (AI-TOD, DIOR-IOD)

A copy of `BTPYOLOAITOD` (the AI-TOD ablation code, now read-only) with the same layout and conventions. Every improvement has its own on/off switch. **All switches OFF = v1** (the 29 v1 configs are reproduced exactly), and **A1 + A2 generate exactly the configs of `BTPYOLOAITOD`**. Plan: `../BTP_PLAN_TRACKAB_24NOV.md`.

New in V2 (24 Nov 2026):

- **DIOR-IOD** under the STAR-IOD protocol (their splits, class order, images per stage, test set, COCO mAP), with a split check against their Table 1;
- the forgetting fixes **C1–C4**;
- **one lock per experiment**, so a 2-GPU and a 1-GPU job can run at the same time;
- a fixed **GPU count per experiment** (compared runs use the same count).

## Documents (`docs/`, Markdown + PDF)
| Document | Content |
|---|---|
| `DGX_RUN_GUIDE` | every step on the DGX with exact commands: copy, environment (reused), weights, DIOR data (Baidu or official), split check, smoke tests, the three jobs, monitoring, results |
| `METHODS_EXPLAINED` | CPR, IKS, CAKD, A1–A5, A3b, B1–B3 and (Part 3b) C1–C4 and DIOR-IOD: problem, evidence, formula, references |
| `CODE_GUIDE` | file map, data flow, where each switch acts, lock, GPU count, resume, reuse (§11: all V2 additions) |
| `CHANGES` | Part A: V2 against `BTPYOLOAITOD`; Part B: `BTPYOLOAITOD` against v1 (also `CHANGES.md` here) |
| `FUTURE_PLAN_B` | plan only (from `BTPYOLOAITOD`) |

## Improvements (switches in `YOLO-IOD/aitod/common.py`, all OFF by default)
| Id | Switch | Change |
|---|---|---|
| A1 | `stage_warmup` | warm-up at most 15 % of the stage |
| A2 | `rfs` | repeat-factor sampling of rare classes (LVIS) |
| A3 | `nwd` | NWD blended with IoU in the label assigner |
| A3b | `tiny_assign` | positives for boxes smaller than a stride |
| A4 | `aerial_vocab` | aerial vocabulary for CPR (AI-TOD only) |
| A5 | `p2_head` | extra stride-4 detection level |
| B1 | `adaptive_pseudo` | class-adaptive pseudo-label thresholds |
| B2 | `adaptive_iks` | IKS ratio from the importance coverage |
| B3 | `scale_kd` | size-weighted distillation |
| C1 | `replay` | class-balanced exemplar replay, 5 % of old images, ≥ 20 per old class (**declared variant, not exemplar-free**) |
| C2 | `precise_pseudo` | precision-first pseudo-label thresholds (1-D k-means per old class, floor 0.1) |
| C3 | `old_score_protect` | old-class channels: old model's score as target instead of background |
| C4 | `weight_interp` | weight interpolation old/new, α 0.2 and 0.4 (evaluation only) |
| D1 | `strong_base_teacher` | base stage IKS ratio 0.8 (released value), current-stage teacher trained without IKS |

"Our method" = A1 + A2 (+ the C switches that help).

## Short version of the run steps (details: `docs/DGX_RUN_GUIDE`)
```
cd ~/BTPYOLOAITODV2
bash setup/01_create_env.sh              # checks the reused BTPYOLOAITOD venv
bash setup/03_download_weights.sh        # copies the weights from v1
bash run/check_ready.sh                  # CPU checks
bash setup/07_place_dior_dota_iod.sh DIOR   # STAR-IOD files copied from the PC
#   (fallback: bash setup/06_download_dior_official.sh + DIOR_SOURCE=official)
bash run/check_dior_split.sh             # must say DIOR SPLIT CHECK PASSED
bash run/gpu_free.sh                     # smoke tests directly on free GPUs (NOT sbatch)
export CUDA_VISIBLE_DEVICES=<2 ids> && bash run/smoke_test.sh v2
export CUDA_VISIBLE_DEVICES=<1 id>  && bash run/smoke_test.sh dior_1gpu
bash run/submit.sh dior_jobB             # 2 GPUs, first
bash run/submit.sh aitod_jobA            # 2 GPUs
bash run/submit.sh dior_jobC             # 1 GPU (runs beside the 2-GPU job)
bash run/status.sh dior_jobB             # progress; code is frozen from here
```

## Folder layout
```
config.env              all paths (project, datasets incl. DIOR-IOD, reused venv, v1 project)
CHANGES.md              differences from BTPYOLOAITOD (and its differences from v1)
docs/                   documents (Markdown + PDF) and the PDF build script
setup/                  env check, weights, COCO, AI-TOD-v2 labels, DIOR (official / STAR-IOD)
run/                    checks, DIOR split check, smoke tests, job script (auto requeue,
                        per-experiment lock), submit (GPU count per group), status
YOLO-IOD/               official code + our adaptation
  aitod/                pipeline: data (AI-TOD, COCO, DIOR-IOD), configs, CPR, pseudo labels,
                        replay (C1), resumable training, evaluation, interpolation (C4),
                        summaries, comparison, checks
weights/                YOLO-World X checkpoint + CLIP text model (copied from v1)
outputs/<experiment>/   data, configs, checkpoints, evaluations, results/, runner.lock
logs/                   Slurm .out/.err and setup/check logs
```

The datasets live next to this folder, in `$BTP_DATA_DIR` (default: the folder that contains `code/`, i.e. the repository root): `AITOD_dataset/`, `DIOR_IOD_dataset/` or `DIOR_dataset/`, ... All paths are set in `config.env` relative to its own location; override any of them by exporting it before sourcing. Paths such as `/home/ashutosh/...` in `CHANGES.md`, `README_FINAL_RUN.md` and `docs/` record where the original runs were made on the author's DGX.
