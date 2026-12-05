# Tiny Object Detection with Continual Learning

**B.Tech Project, Indian Institute of Technology Goa (2026)**
Ashutosh Shrivastava · Supervisor: Dr. Shitala Prasad

A detector has to learn new object classes **stage by stage** (continual / incremental learning), with labels only for the new classes, without forgetting the classes it learned before, and the objects are **tiny** (AI-TOD-v2: mean object size 12.8 pixels). We start from **YOLO-IOD** (AAAI 2026, built on YOLO-World), run it unchanged on AI-TOD-v2, measure where it fails, and add one switchable fix per failure. The combined, exemplar-free method is called **FULL**. Because no continual-learning results are published on AI-TOD, the same method is also run on **DIOR-IOD** under the exact protocol of the current state of the art, **STAR-IOD**.

| | | |
|---|---|---|
| 📄 **Report** (18 pages) | [`report/BTP REPORT UPDATED- ASHUTOSH SHRIVASTAVA.pdf`](report/BTP%20REPORT%20UPDATED-%20ASHUTOSH%20SHRIVASTAVA.pdf) | LaTeX source in [`report/latex/`](report/latex) |
| 📊 **Final presentation** (38 slides) | [`presentation/ASHUTOSH-Tiny Object Detection with Continual Learning — BTP updated.pptx`](presentation/ASHUTOSH-Tiny%20Object%20Detection%20with%20Continual%20Learning%20%E2%80%94%20BTP%20updated.pptx) | |
| 🖥️ **Demo, no install** | [`demo/BTP_Demo.html`](demo/BTP_Demo.html) (download and open in Chrome/Edge) | online: `https://ashutosh15shrivastava.github.io/tiny-object-detection-continual-learning/demo/BTP_Demo.html` (after GitHub Pages is on) |
| 🤖 **Demo, real models** | [`demo/live/`](demo/live) → [How to run](#2-live-demo-the-trained-models-on-your-computer) | 23 checkpoints on Hugging Face: `https://huggingface.co/Ashu5555511111/BTP-TinyOD-CL-models` |
| 🧠 **Code** (exact code of the final results) | [`code/`](code) | |
| 🏷️ **Annotations used** | [`annotations/`](annotations) | dataset download links below |
| 📈 **All result tables** | [`results/`](results) | |

---

## Results

Final AP after the last stage (AI-TOD: AP 0.50:0.95, maxDets 1500, val set; DIOR-IOD: COCO mAP 0.50:0.95, test set, STAR-IOD protocol).

| Benchmark | YOLO-IOD as released (our run) | **FULL (ours, exemplar-free)** | FULL + C1 (5 % replay) | Joint training (upper bound) | STAR-IOD (published) |
|---|---|---|---|---|---|
| AI-TOD-v2 4+4 | 16.6 | **22.5** | 25.2 | 26.9 | — |
| AI-TOD-v2 2+2+2+2 | 14.2 | **18.1** | 22.6 | 26.9 | — |
| DIOR-IOD 10+10 | 45.8 | **53.7** | — | 61.5 | 48.6 |
| DIOR-IOD 5+5+5+5 | 38.9 | **49.5** | — | 61.5 | 36.9 |

Honest notes (also stated in the report): our detector (YOLO-World-X) differs from STAR-IOD's (Grounding DINO); on the same detector our components add +7.9 (10+10) and +10.6 (5+5+5+5) mAP over YOLO-IOD. One run per configuration (noise about ±0.6 AP on AI-TOD). C1 stores images, so it is *not* exemplar-free and is never used in the STAR-IOD comparison. Per-class, per-stage and ablation tables: [`results/`](results).

### What FULL contains

| Id | Switch (in `code/YOLO-IOD/aitod/common.py`) | Problem it fixes |
|---|---|---|
| A1 | `stage_warmup` | short stages never finished the learning-rate warm-up |
| A2 | `rfs` | rare classes got almost no updates (repeat-factor sampling) |
| D1, D2 | `strong_base_teacher`, `full_base` | kernel selection (IKS) kept the base model from adapting to aerial images |
| C2 | `precise_pseudo` | most old-class pseudo-labels were wrong; per-class threshold from 1-D 2-means of the old model's scores (idea from STAR-IOD's CPG, **adapted**: different rule) |
| C3 | `old_score_protect` | **new:** old-class scores were pushed to background on almost every prediction; the old model's score is used as the target instead |
| E1, A6, E0 | `teacher_bn_eval`, `aerial_flip`, `kd_gpu_norm` | frozen teachers' BatchNorm drift; aerial flips; distillation scale independent of GPU count |
| C1 (variant) | `replay` | 5 % class-balanced replay memory (declared, not exemplar-free) |

Full explanation: [`code/docs/METHODS_EXPLAINED.md`](code/docs/METHODS_EXPLAINED.md) and the report.

---

## Repository map

```
.
├── README.md                    ← you are here
├── report/
│   ├── BTP REPORT UPDATED- ASHUTOSH SHRIVASTAVA.pdf   final report (18 pages)
│   └── latex/                   sn-article.tex + bibliography + photo figures (Springer Nature sn-jnl template, compile on Overleaf)
├── presentation/
│   └── ASHUTOSH-Tiny Object Detection with Continual Learning — BTP updated.pptx   final deck (38 slides)
├── code/                        EXACT code of the final DGX runs (jobs A 5478, B 5480, C 5481; fingerprint a3e96787…)
│   ├── README.md                switches, run steps, folder layout
│   ├── README_FINAL_RUN.md      how this copy relates to the runs
│   ├── config.env               all paths (edit these first)
│   ├── docs/                    DGX_RUN_GUIDE, METHODS_EXPLAINED, CODE_GUIDE, CHANGES (Markdown + PDF)
│   ├── setup/                   environment, weights, dataset download / placement scripts
│   ├── run/                     checks, smoke tests, Slurm job script, submit, status
│   └── YOLO-IOD/                official YOLO-IOD code + our adaptation
│       └── aitod/               ★ our pipeline: data (AI-TOD, DIOR-IOD), configs, switches,
│                                  pseudo-labels (C2), replay (C1), training, evaluation, summaries
├── demo/
│   ├── BTP_Demo.html            offline interactive demo (one file, no install)
│   ├── live/                    live demo server + pages (runs the real checkpoints)
│   │   ├── setup_demo.sh        one-time setup (env + model download)
│   │   ├── demo_server.py, live.html, gt.html, start_demo.sh, Start_Live_Demo.bat
│   │   ├── MODELS_REPO          Hugging Face repo id of the checkpoints
│   │   └── gt/                  ground truth used by the /gt page (AI-TOD-v2 val, DIOR-IOD test)
│   ├── figures/                 detections used in the report / slides (Fig. 8, slides 27 and 34)
│   ├── figures_src/             scripts that drew the slides' diagrams and the report figures
│   └── offline_build/           scripts + data that build BTP_Demo.html
├── annotations/
│   ├── AI-TOD-v2/annotations_v2.zip                     AI-TOD-v2 labels (train, val)
│   └── DIOR-IOD/DIOR-IOD_STAR-IOD_annotations.zip       STAR-IOD's DIOR-IOD splits (10+10, 5+5+5+5)
└── results/                     summary.md / per_class.csv / per_stage.csv of every final experiment
```

**Most important code files** (all under `code/YOLO-IOD/aitod/`): `common.py` (every switch, experiment and job definition), `pipeline.py` (runs one experiment stage by stage), `gen_configs.py` (writes the mmdet configs per stage, where most switches act), `prepare_data.py` and `dior.py` (dataset splits), the pseudo-label and replay modules, `evaluate.py`; the CAKD / C3 losses are in `code/YOLO-IOD/yolo_world/models/detectors/yolo_iod.py`. The map of every file: [`code/docs/CODE_GUIDE.md`](code/docs/CODE_GUIDE.md).

---

## 1. Offline demo (no install)

Download [`demo/BTP_Demo.html`](demo/BTP_Demo.html) (GitHub: open the file → *Download raw file*) and double-click it, or open the GitHub Pages link above. It works without internet. No model runs inside the page; everything shown is real output of the project.

| Tab (key) | What you see |
|---|---|
| 1 Tiny objects | AI-TOD-v2 images with ground truth, a magnifier, the size histogram of all 75,091 val objects |
| 2 Learning in stages | AP per class after each stage for the 4 benchmarks; press Play and watch old classes drop (YOLO-IOD vs FULL; joint AP and STAR-IOD marked) |
| 3 The old model's labels | the real pseudo-labels of the runs, checked against the hidden labels (green correct, red wrong, amber missed); `Q` `W` `E` switch the rule |
| 4 Our method | clickable pipeline diagram and the ablation ladder |
| 5 Results | the headline table with its caveats |

`←` / `→` step through images / stages, `Space` plays tab 2. More: [`demo/README.md`](demo/README.md).

## 2. Live demo: the trained models on your computer

Runs the final checkpoints (YOLO-IOD and FULL after every stage, FULL + C1, joint) on any image you drop in, or on AI-TOD-v2 val / DIOR-IOD test images next to their ground truth.

**You need:** Windows 10/11 with WSL (Ubuntu), or Ubuntu Linux; about **12 GB free disk** (6.9 GB models + ~3 GB Python packages); 8 GB RAM or more (16 GB recommended). **No GPU needed** (CPU: 5–20 s per image). An NVIDIA GPU is used automatically if WSL/Linux can see it.

**Step 0 (Windows only): install WSL.** In PowerShell *as administrator*: `wsl --install -d Ubuntu`, restart, open *Ubuntu* from the Start menu and choose a user name and password.

**Step 1: clone the repository** (inside the Ubuntu terminal):
```bash
sudo apt-get update && sudo apt-get install -y git curl
git clone https://github.com/Ashutosh15Shrivastava/tiny-object-detection-continual-learning.git
cd tiny-object-detection-continual-learning
```

**Step 2: one-time setup** (installs Python 3.10 with `uv`, PyTorch 2.0.1, mmcv 2.0.0, mmdet 3.0.0 into `~/btp_live/venv`, then downloads the 23 checkpoints, ~6.9 GB, from Hugging Face). Takes 15–40 min depending on the connection; safe to re-run if it stops.
```bash
bash demo/live/setup_demo.sh
```
It ends with `READY`. Log: `~/btp_live/setup_log.txt`.

**Step 3: start the demo**
```bash
bash ~/btp_live/start_demo.sh
```
then open **http://localhost:8765** in your browser (on Windows, the browser of Windows works). Windows shortcut: double-click `demo\live\Start_Live_Demo.bat` (it starts the server in WSL and opens the browser). Stop with `Ctrl+C`.

**Two pages**
- `http://localhost:8765/`: choose two models, then drop any image (or a sample, keys `1`–`9`); both models' detections are shown side by side.
- `http://localhost:8765/gt`: pick an AI-TOD-v2 val or DIOR-IOD test image; ground truth vs two models, every box marked correct / wrong / missed (score ≥ 0.3, IoU ≥ 0.5, same class). This page needs the dataset images (optional):
  ```bash
  mkdir -p ~/btp_live/data/AITOD ~/btp_live/data/DIOR/JPEGImages
  # AI-TOD val images (2.5 GB, read directly from the zip):
  wget -O ~/btp_live/data/AITOD/val.zip https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/main/val.zip
  # DIOR test images (3.5 GB): put all .jpg files directly in ~/btp_live/data/DIOR/JPEGImages
  wget -O /tmp/Images_test.zip https://huggingface.co/datasets/torchgeo/dior/resolve/main/Images_test.zip
  unzip -j -q /tmp/Images_test.zip '*.jpg' -d ~/btp_live/data/DIOR/JPEGImages
  ```
  (Other places: `bash ~/btp_live/start_demo.sh --aitod-zip <path to val.zip> --dior-dir <folder with the jpgs>`.)

**Models in the demo** (`<dataset><setting>_<method>_s<stage>`): AI-TOD 4+4 (YOLO-IOD s0, s1; FULL s0, s1; FULL+C1 s1; joint), AI-TOD 2+2+2+2 (YOLO-IOD s0–s3; FULL s0–s3; FULL+C1 s3), DIOR-IOD 10+10 (YOLO-IOD s0, s1; FULL s0, s1), DIOR-IOD 5+5+5+5 (YOLO-IOD s0, s3; FULL s3), DIOR joint. They are the student weights the AP numbers come from, without the frozen teachers; their boxes were checked against the original DGX models (scores within 0.004).

**Troubleshooting**
- `MODELS_REPO still holds the placeholder`: the repository owner has not filled in the Hugging Face id in `demo/live/MODELS_REPO`; put the id there (or run `python ~/btp_live/download_models.py --repo USER/NAME --dest ~/btp_live/live_pack` from the venv).
- `$'\r': command not found`: the scripts got Windows line endings (cloned on Windows). Clone inside Ubuntu as in Step 1.
- Page does not load: the server prints `open http://localhost:8765` when it is ready; the first two models load in the background (about 30 s).
- Port busy: `bash ~/btp_live/start_demo.sh --port 8766`.

---

## 3. Datasets (download links, no Baidu)

| Dataset | Used for | Download | Size | License |
|---|---|---|---|---|
| **AI-TOD-v2** (Xu et al., 2022) | main target: 4+4 and 2+2+2+2; train (11,214 images) → val (2,804 images) | Hugging Face: <https://huggingface.co/datasets/jwwangchn/AI-TOD> (`train.zip.part1-4`, `val.zip`, `annotations_v2.zip`; join parts with `cat train.zip.part* > train.zip`) | train 9.8 GB, val 2.5 GB, test 12.3 GB | CC BY-NC-SA 4.0 |
| **DIOR** images (Li et al., 2020) | DIOR-IOD 10+10 and 5+5+5+5 (STAR-IOD protocol) | Hugging Face: <https://huggingface.co/datasets/torchgeo/dior> (`Images_trainval.zip`, `Images_test.zip`)  ·  or Zenodo (full official release, VOC XML): <https://zenodo.org/records/11213149> (`DIOR-VOC.zip`, md5 `fc722ffcfc4579fcb7acc111cb79b08d`) | 7.4 GB | see source pages |
| **DIOR-IOD splits** (STAR-IOD) | which images and classes belong to each stage | **in this repository**: [`annotations/DIOR-IOD/`](annotations/DIOR-IOD) (originally only on Baidu Netdisk) | 12 MB | from the STAR-IOD release |
| YOLO-World-X weights | starting point of every model | <https://huggingface.co/wondervictor/YOLO-World-V2.1/resolve/main/x_stage1-62b674ad.pth> | | GPL-3.0 (YOLO-World) |
| CLIP ViT-B/32 text model | class-name embeddings | <https://huggingface.co/openai/clip-vit-base-patch32> | | MIT |

Details on the annotation files and how the code finds them: [`annotations/README.md`](annotations/README.md).

## 4. Reproducing the training (optional, needs big GPUs)

The final runs used 2 × A100 80 GB (DIOR 5+5+5+5 on 1 GPU) on a Slurm cluster (IIT Goa DGX). The scripts target Slurm; smoke tests also run directly on a GPU.

```bash
cd code
nano config.env                      # set PROJECT_ROOT (= this code folder), DATASET_ROOT (AI-TOD), DIOR_IOD_ROOT,
                                     # DIOR_IMAGE_ROOT, VENV_DIR, PYTHON310; also the #SBATCH paths in run/run_all.sbatch
bash setup/00_create_env_new_machine.sh   # creates the Python 3.10 venv with the pinned stack (setup/constraints.txt)
bash setup/01_create_env.sh          # checks the venv
bash setup/02_download_dataset.sh    # AI-TOD from Hugging Face into DATASET_ROOT
bash setup/03_download_weights.sh    # YOLO-World-X + CLIP into code/weights/ (downloads them when no earlier project folder exists)
#   DIOR-IOD: unzip annotations/DIOR-IOD/*.zip into DIOR_IOD_ROOT, all DIOR jpgs into DIOR_IMAGE_ROOT
bash run/check_ready.sh              # CPU checks
bash run/check_dior_split.sh stariod # must print DIOR SPLIT CHECK PASSED
bash run/smoke_test.sh v2            # short test on free GPUs
bash run/submit.sh aitod_jobA        # AI-TOD 4+4 and 2+2+2+2 (YOLO-IOD+A1A2, FULL, FULL+C1, ablations)
bash run/submit.sh dior_jobB         # DIOR-IOD joint + 10+10
bash run/submit.sh dior_jobC         # DIOR-IOD 5+5+5+5 (1 GPU)
bash run/status.sh aitod_jobA
bash run/experiments.sh              # list of every experiment and group
```
`setup/00_create_env_new_machine.sh` is the only file added to the final-run code (it is the environment-creation script of the earlier project folder; the final runs reused that environment). Every step with exact commands and expected output: [`code/docs/DGX_RUN_GUIDE.md`](code/docs/DGX_RUN_GUIDE.md).

---

## Acknowledgements and licenses

- [YOLO-IOD](https://arxiv.org/abs/2512.22973) (Zhang et al., AAAI 2026) and [YOLO-World](https://github.com/AILab-CVC/YOLO-World) (Cheng et al., CVPR 2024): the code in `code/YOLO-IOD/` (including `third_party/mmyolo`) keeps their **GPL-3.0** license (`code/YOLO-IOD/LICENSE`); our changes are under the same license.
- AI-TOD / AI-TOD-v2 (Wang et al., ICPR 2021; Xu et al., ISPRS 2022): annotations redistributed under CC BY-NC-SA 4.0, non-commercial use only.
- DIOR (Li et al., ISPRS 2020) and the DIOR-IOD splits of STAR-IOD (Zhang et al., arXiv:2605.20738).
- The work was run on the IIT Goa DGX.

If you use this work, please cite the report (see [`report/`](report)) and the papers above.
