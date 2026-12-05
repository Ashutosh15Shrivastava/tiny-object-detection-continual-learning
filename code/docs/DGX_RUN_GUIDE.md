---

> **Paths in this guide** are the author's (PC `D:\Claude\BTP`, DGX `/home/ashutosh`). In a clone of the repository, `config.env` sets every path relative to the `code/` folder; see `code/README.md`.

title: "BTPYOLOAITODV2 — DGX run guide"
subtitle: "Every step from the PC to the results: AI-TOD forgetting fixes and DIOR-IOD (STAR-IOD protocol)"
author: "Ashutosh — B.Tech project, IIT Goa"
date: "24 November 2026"
---

# 0. Overview

| Item | Value |
|---|---|
| Project on the PC | `D:\Claude\BTP\BTPYOLOAITODV2` (master copy) |
| Project on the DGX | `/home/ashutosh/BTPYOLOAITODV2` |
| Python environment | `/home/ashutosh/venvs/BTPYOLOAITOD`, **reused read-only** (same stack, nothing installed) |
| AI-TOD | `/home/ashutosh/AITOD_dataset` (exists, shared, read-only) |
| DIOR-IOD (STAR-IOD release, Baidu) | `/home/ashutosh/DIOR_IOD_dataset` (new, §3.1) |
| Official DIOR (fallback) | `/home/ashutosh/DIOR_dataset` (new, §3.2) |
| DOTA-IOD (only if Baidu works) | `/home/ashutosh/DOTA_IOD_dataset` |
| Read-only projects | `BTPNEWYOLOTEST` (v1: weights, v1 configs for the equivalence check), `BTPYOLOAITOD` (ablations) |
| Long runs | `sbatch` only: Job B (2 GPUs), Job A (2 GPUs), Job C (1 GPU) |
| Smoke tests and checks | directly on free GPUs with `CUDA_VISIBLE_DEVICES`, never `sbatch` |
| Direct runs | **not used** (disabled in V2: outside-Slurm kills at every 10-minute mark, `CLAUDE.md` §4) |

**The order** (sections below):

1. copy the folder from the PC to the DGX;
2. environment (reuse) and weights;
3. dataset: DIOR-IOD from Baidu (PC → DGX), or the official DIOR on the DGX;
4. DIOR split check (CPU, login node);
5. smoke tests directly on free GPUs;
6. submit the three jobs (B, then A, then C);
7. monitoring, the 2-day limit;
8. results back to the PC.

**Rules.** The code is **frozen** once the jobs are submitted (a job reads the code when it *starts*; a change while jobs wait could break them, and it changes the code fingerprint so finished steps can no longer be reused). Any later change is announced first. Submit only after the smoke tests have passed.

# 1. Copy the folder from the PC to the DGX

**First time** (PowerShell on the PC; one archive, one `scp`):

```
cd D:\Claude\BTP
tar -czf BTPYOLOAITODV2.tgz --exclude=outputs --exclude=logs --exclude=__pycache__ --exclude=_to_delete BTPYOLOAITODV2
scp BTPYOLOAITODV2.tgz ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/
```

On the DGX:

```
ssh ashutosh@dgx.iitgoa.ac.in
cd ~ && tar -xzf BTPYOLOAITODV2.tgz && cd ~/BTPYOLOAITODV2
mkdir -p outputs logs
sed -i 's/\r$//' config.env run/*.sh run/*.sbatch setup/*.sh   # only if edited on Windows
ls    # CHANGES.md README.md YOLO-IOD config.env docs run setup weights ...
```

**Later code updates** (only before the jobs are submitted, or after announcing it): copy only the code (`YOLO-IOD`, `run`, `setup`, `config.env`); docs stay on the PC; never touch `outputs/` or `logs/` on the DGX:

```
cd D:\Claude\BTP\BTPYOLOAITODV2
tar -czf ..\V2code.tgz --exclude=__pycache__ YOLO-IOD run setup config.env
scp ..\V2code.tgz ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/
# on the DGX:
cd ~/BTPYOLOAITODV2 && tar -xzf ~/V2code.tgz
```

# 2. Environment and weights (login node, minutes)

```
cd ~/BTPYOLOAITODV2
bash setup/01_create_env.sh          # CHECKS the BTPYOLOAITOD venv, installs nothing
bash setup/03_download_weights.sh    # copies the weights from BTPNEWYOLOTEST/weights
bash run/check_ready.sh              # CPU readiness checks (10-25 min)
```

- `01_create_env.sh` must print `ENVIRONMENT OK (reused read-only)`. If it does not, stop and send the output: V2 never creates or changes an environment.
- `03_download_weights.sh` copies `x_stage1-62b674ad.pth` and the CLIP text model into `~/BTPYOLOAITODV2/weights` and ends with **WEIGHTS READY**.
- `check_ready.sh` must end with **RESULT: ALL CHECKS PASSED**. Its import check confirms that `mmyolo` comes from V2's own copy (`config.env` puts it first on `PYTHONPATH`; the reused venv also has BTPYOLOAITOD's copy installed). New in V2: the check *V2 improvement code* (C2 thresholds, C1 memory, C3 channel mapping, C4 blending, DIOR names) and the all-ON dry run now includes C3.

# 3. Dataset

## 3.1 DIOR-IOD / DOTA-IOD from Baidu (STAR-IOD release): PC → DGX

1. On the PC keep the downloaded files **unchanged** (no extracting, no renaming), e.g. in `D:\Claude\BTP\data_downloads\DIOR\` and `...\DOTA\`.
2. Write down their MD5 on the PC (PowerShell): `certutil -hashfile D:\Claude\BTP\data_downloads\DIOR\<file> MD5`
3. Make the target folders on the DGX: `ssh ashutosh@dgx.iitgoa.ac.in "mkdir -p ~/STAR_IOD_downloads/DIOR ~/STAR_IOD_downloads/DOTA"`
4. Copy **one file per command** (PowerShell):

```
scp D:\Claude\BTP\data_downloads\DIOR\<file1> ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/STAR_IOD_downloads/DIOR/
scp D:\Claude\BTP\data_downloads\DIOR\<file2> ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/STAR_IOD_downloads/DIOR/
```

5. On the DGX (login node):

```
cd ~/BTPYOLOAITODV2 && bash setup/07_place_dior_dota_iod.sh DIOR
```

It prints the MD5 of every archive (compare with step 2), extracts zip / tar / 7z sets at low priority into `/home/ashutosh/DIOR_IOD_dataset` and lists the folders, json files and image count. **Files must end up** as `/home/ashutosh/DIOR_IOD_dataset/.../annotations/*.json` plus the image folders (STAR-IOD layout `DIOR/{train,val,annotations}`; the exact depth does not matter, the loader searches). `.rar` files: extract them on the PC with 7-Zip and copy the extracted folder instead. DOTA-IOD: the same with `DOTA` (only used if its files arrive in time).

Keep `export DIOR_SOURCE=stariod` in `config.env` (the default).

## 3.2 Fallback: official DIOR on the DGX (only if Baidu fails)

```
cd ~/BTPYOLOAITODV2 && bash setup/06_download_dior_official.sh
```

- Downloads `DIOR-VOC.zip` (7.4 GB) from the Zenodo mirror (record 11213149) with `wget -c` (resumable: if it stops, run it again), checks the MD5 `fc722ffcfc4579fcb7acc111cb79b08d` and extracts it into `/home/ashutosh/DIOR_dataset`.
- It prints the number of xml and jpg files (official DIOR: 23,463 each) and the split lists found (`train.txt`, `val.txt`, `test.txt`).
- Then set in `config.env`: `export DIOR_SOURCE=official` (and `DIOR_OFFICIAL_TRAIN` only if the split check says so, §4).

# 4. DIOR split check (CPU, login node, 1–2 min)

```
cd ~/BTPYOLOAITODV2 && bash run/check_dior_split.sh
```

What it prints:

1. **Instances per class, ours / STAR-IOD Table 1**, for the training and the test set: 20 lines, each `OK` or `MISMATCH`. For the official DIOR it also tries `train`, `val` and `trainval` as the training split and marks the one that matches (set `DIOR_OFFICIAL_TRAIN` in `config.env` to it).
2. **Image files**: missing images and names found in more than one folder (both must be 0).
3. **Per stage** of 10+10 and 5+5+5+5 (STAR-IOD's class order): training images and boxes (only new + co-occurrence), test images and boxes, co-occurrence images per incremental stage. STAR-IOD reports 23.5 % co-occurrence for DIOR-IOD; their exact definition is not given, so this number is printed for comparison only.

**What must match:** all 40 class counts exactly, and no missing image. Then it ends with

```
 DIOR SPLIT CHECK PASSED (stariod): all 40 class counts equal STAR-IOD Table 1, every image found.
```

If it says **FAILED**, or stops with *could not identify exactly one training and one evaluation json*, do not run anything on DIOR; send the log (`logs/check_dior_split_*.log`): the loader is adapted to the real files first.

# 5. Smoke tests (directly on free GPUs, NOT sbatch)

Inside `screen` (a closed ssh window does not stop it): `screen -S smoke`, detach with Ctrl+A D, back with `screen -r smoke`.

```
cd ~/BTPYOLOAITODV2
bash run/gpu_free.sh                     # GPUs with free memory
export CUDA_VISIBLE_DEVICES=6,7          # two GPUs from that list
bash run/smoke_test.sh v2                # ~1.5-3 h: aitod_c, dior_off, dior_on
export CUDA_VISIBLE_DEVICES=6            # ONE GPU
bash run/smoke_test.sh dior_1gpu         # ~40-60 min: the 1-GPU job (Job C)
```

Single parts (e.g. to repeat one): `bash run/smoke_test.sh aitod_c` · `dior_off` · `dior_on` (2 GPUs) · `dior_1gpu` (1 GPU). Add `--continue` to keep a previous smoke run's finished steps.

| Mode | What it runs (tiny data, 2 epochs per stage) | Tests |
|---|---|---|
| (every V2 mode) | CPU, seconds | per-experiment lock: a second job on the same experiment is refused; all OFF reproduces the v1 configs |
| `aitod_c` | AI-TOD joint, 4+4, 2+2+2+2 with A1+A2 and **C1 C2 C3 C4 D1** ON | C1 memory + teacher labels → training json; C2 k-means thresholds used; C3 active (`[C3]` line in the task log); C4 evaluations of α = 0.2 and 0.4; resume after an interruption; out-of-memory retry |
| `dior_off` | DIOR joint, 10+10, 5+5+5+5, all OFF | DIOR data, COCO metric (maxDets 100), test-set evaluation of every stage, 4-stage chain |
| `dior_on` | the same with A1+A2+C2+C3+D1 | the switches of Jobs B and C on DIOR |
| `dior_1gpu` | `dior_on` on exactly one GPU | the 1-GPU job (same effective batch via accumulation) |

GPU processes outside Slurm were killed at 10-minute marks on 19 Nov; the smoke test restarts a killed step by itself (`[SMOKE] ... was killed from outside ... starting it again`), that is not a failure.

**What PASSED looks like** (end of the screen output and of `logs/smoke_test_<time>.log`):

```
PER-EXPERIMENT LOCK OK (second job refused, free after release)
RESULT: all switches OFF reproduce the v1 configs
...
SMOKE CHECKS: resume after interruption OK, OOM retry OK, all evaluations present
=====================================================================
 SMOKE TEST PASSED (v2)
```

(`SMOKE TEST PASSED (dior_1gpu)` for the second command.) Anything else, or `SMOKE TEST FAILED`: do not submit; send the log. The numbers of a smoke run mean nothing (tiny data, 2 epochs).

# 6. Submit the three jobs (in this order)

Only after **both** smoke commands passed and the split check passed:

```
cd ~/BTPYOLOAITODV2
bash run/experiments.sh                  # shows the groups and their switches
bash run/submit.sh dior_jobB             # 1st: 2 GPUs, DIOR joint + 10+10 (+C2C3)
bash run/submit.sh aitod_jobA            # 2nd: 2 GPUs, AI-TOD A1A2, +C1, +C2, +C2C3, C4, DIOR 10+10 baseline
bash run/submit.sh dior_jobC             # 3rd: 1 GPU, all DIOR 5+5+5+5 runs
squeue -u $USER
```

`submit.sh` prints `One job on N GPU(s), ...` and the experiment order. It asks Slurm for exactly the GPU count of the group (Job C: `--gres=gpu:1`, 16 CPUs, 64 GB). The pipeline refuses to run an experiment on another GPU count (runs that are compared use the same count).

| Job | GPUs | Experiments, in order of value | Estimated time |
|---|---|---|---|
| B `dior_jobB` | 2 | `dior_joint` → `dior_10_10_A1A2` → `dior_10_10_A1A2_C2C3` → `dior_10_10_A1A2_D1_C2C3` | ≈ 23–25 h |
| A `aitod_jobA` | 2 | `aitod2_A1A2` → `_C1` → `_C2C3` → `_D1` → `_C2` → `_C2C3_C4` → `_C1_C4` → `dior_10_10_baseline` | ≈ 43–47 h (+7 h baseline; crosses the 2-day limit once) |
| C `dior_jobC` | 1 | `dior_5x4_A1A2` → `dior_5x4_A1A2_C2C3` → `dior_5x4_baseline` | ≈ 58 h (crosses the 2-day limit in the last item) |

QOS `gpu_limited` allows 3 GPUs and 2 running jobs per user: Job B or A (2 GPUs) can run **beside** Job C (1 GPU); Jobs B and A run one after the other. Each experiment has its own lock (`outputs/<experiment>/runner.lock`), so two running jobs never work on the same experiment. Waiting jobs gain no priority with age, so submit as early as possible. Latest start dates for results by 2 Dec 18:00 are in `BTP_PLAN_TRACKAB_24NOV.md` §5.

**After submitting: the code is frozen** (see §0).

# 7. Monitoring, the 2-day limit

| Question | Command |
|---|---|
| Which jobs run or wait, and why? | `squeue -u $USER -o "%.10i %.28j %.8T %.12M %.4b %R"` |
| Steps of a job's experiments | `bash run/status.sh dior_jobB` (or `aitod_jobA`, `dior_jobC`, or one experiment) |
| Who works on an experiment | shown at the end of `status.sh` (`lock: WORKING NOW - slurm job ...`) |
| What the job does now | `tail -f logs/yoloaitod-dior_jobB-<jobid>.out` |
| Errors | `tail -n 50 logs/yoloaitod-<group>-<jobid>.err` |
| One step's full log | `outputs/<experiment>/step_logs/<setting>__<step>.log` |
| Past jobs | `sacct -u $USER --format=JobID,JobName%30,State,Elapsed,ExitCode -S 2026-11-24` |
| Stop a job | `scancel <jobid>` (finished epochs are kept; continue later with the same `bash run/submit.sh <group>`) |

**At the 2-day limit:** 15 minutes before it, the job stops the running step (finished epochs are saved), releases the experiment's lock and puts itself back into the queue (`scontrol requeue`, same job id, same log files). When it starts again, finished experiments and steps are skipped and the training continues from its last saved epoch. Job C will do this once (during `dior_5x4_baseline`). If Slurm refuses the requeue, the log says so: submit the same group again. An experiment another job is working on is skipped with `SKIP ... another of our jobs works on it` (a guard; the groups do not overlap).

# 8. Results back to the PC

| File | Content |
|---|---|
| `outputs/<experiment>/results/summary.md` | final AP, AP50, AP75, size APs, AP old (= STAR-IOD mAP^P) / new, gap to joint, per stage, per class; **GPU count** of the run |
| `outputs/<experiment>/results/interp.md` | C4: final AP for α = 0 / 0.2 / 0.4 |
| `outputs/<experiment>/data/<setting>/train_part*_ps_stats.json` | pseudo-label thresholds and counts (C2: `kmeans: true`) |
| `outputs/<experiment>/data/<setting>/train_part*_mem_stats.json` | C1 memory: images and boxes per old class |
| `python -m aitod.compare` (in `YOLO-IOD/`) | all experiments side by side (`outputs/_comparison/`) |

DIOR numbers are COCO mAP 0.5:0.95 (maxDets 100) on the **test** set after the last stage, the metric of STAR-IOD's tables (their 10+10: 48.6, 5+5+5+5: 36.9).

One archive (DGX, login node; no checkpoints):

```
cd ~/BTPYOLOAITODV2
tar czf ~/BTPYOLOAITODV2_results_$(date +%Y%m%d).tgz \
    --exclude='*.pth' --exclude='*.pt' --exclude='*.tmp' \
    --exclude='image_links' --exclude='*clean.json' \
    --exclude='*/data/*/train_part[0-9].json' \
    --exclude='*/data/*/train_part[0-9]_ps.json' \
    --exclude='*/data/*/train_part[0-9]_with_mem.json' \
    --exclude='*/data/*/train_part[0-9]_mem.json' \
    --exclude='*/data/*/train_part[0-9]_mem_ps.json' \
    --exclude='*/data/*/train_part[0-9]_mem_new.json' \
    --exclude='*/data/*/train_part[0-9]_ps_replay.json' \
    --exclude='*/data/*/train_all.json' \
    --exclude='*/data/*/val_*.json' --exclude='*/data/*/test_*.json' \
    --exclude='*/cpr/*_cls_out.json' --exclude='*/cpr/*pseudo*.json' \
    --exclude='interp_ckpt' outputs logs
ls -lh ~/BTPYOLOAITODV2_results_*.tgz
```

The small `*_stats.json` files (pseudo-label thresholds, C1 memory) stay in the archive; the large training jsons and all checkpoints are left out.

On the PC (PowerShell):

```
scp ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/BTPYOLOAITODV2_results_<date>.tgz D:\Claude\BTP\BTPYOLOAITODV2\logs\
```

**Every log or result brought back for V2 goes into `D:\Claude\BTP\BTPYOLOAITODV2\logs\`** (not the main BTP folder), e.g. a check log:

```
scp ashutosh@dgx.iitgoa.ac.in:/home/ashutosh/BTPYOLOAITODV2/logs/<file>.log D:\Claude\BTP\BTPYOLOAITODV2\logs\
```

# 9. Troubleshooting

| Message | Meaning / what to do |
|---|---|
| `ENVIRONMENT MISSING` / `ENVIRONMENT CHECK FAILED` | The BTPYOLOAITOD venv is not where `config.env` says, or its versions changed. Do not install anything; send the output. |
| `DIOR SPLIT CHECK FAILED` / `could not identify exactly one training and one evaluation json` | Send `logs/check_dior_split_*.log`; nothing runs on DIOR until it passes. |
| `experiment ... is defined for N GPU(s) but this job has M` | Submitted by hand with a wrong `--gres`: use `bash run/submit.sh <group>`. |
| `these experiments need different GPU counts` | 1-GPU and 2-GPU experiments in one submission: submit the groups separately. |
| `SKIP <experiment> for now: another of our jobs works on it` | Another of your jobs holds that experiment's lock; it is finished by that job. |
| `adaptive_pseudo (B1) and precise_pseudo (C2) both ...` | Only one of the two threshold switches may be ON. |
| `C3: old-model scores ... do not match the student targets` | Old and new model have different anchor grids (e.g. P2 head only in one): send the log. |
| `the old checkpoint has no EMA weights` (C4) | Send the log; C4 needs EMA weights in both checkpoints. |
| `experiment.json was written with ...` | The folder was started with other switches: never change an experiment's switches; use another name. |
| `CUDA out of memory`, then `retry 1/3 ...` | Handled automatically (same effective batch). |
| `SMOKE TEST FAILED` | Send `logs/smoke_test_*.log`. |
| `run_direct.sh is disabled` | Direct runs are not used in V2. |
