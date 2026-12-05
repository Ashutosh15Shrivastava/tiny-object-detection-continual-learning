# Demo

Two demos. The step-by-step guide is in the main [README](../README.md#1-offline-demo-no-install).

## 1. `BTP_Demo.html`: offline, no install
One file (2.8 MB) with the data and images built in. Download it and open it in Chrome or Edge. No model runs in the page; every image, box, pseudo-label and AP value is a real output of the project runs.

| Tab (key) | Shows | Data source |
|---|---|---|
| 1 Tiny objects | 9 AI-TOD-v2 val images with ground truth; magnifier (scroll = zoom); size histogram of all 75,091 val objects | `aitod_val_v2.json`, `val.zip` |
| 2 Learning in stages | AP per class after each stage, 4 benchmarks; Play shows old classes dropping; joint AP = white tick, STAR-IOD = red ring | `stageN.json` of every final run |
| 3 The old model's labels | real stage-1 / stage-3 pseudo-labels (AI-TOD 2+2+2+2) for YOLO-IOD's rule (τ = 0.1), + C2, FULL; green correct, red wrong, amber missed; score histogram with C2's threshold | `train_part{1,3}_ps.json` of the runs |
| 4 Our method | clickable pipeline diagram (problem, rule, evidence per component) and ablation ladder | report, `results/` |
| 5 Results | headline table and chart with the caveats | `results/` |

Keys: `←` / `→` step, `Space` play (tab 2), `Q` `W` `E` switch the pseudo-label rule (tab 3).
Suggested 3-minute walk-through: tab 1 airport apron (hover airplane and car: 10–15 px) → tab 2 AI-TOD 2+2+2+2, YOLO-IOD only, Play, then add FULL → tab 3 harbour image, press `W` → tab 5.

Rebuilding (only if the data changes): `offline_build/build_data.py` collects the data (it reads the original project folders, so it does not run from this repository as is), `offline_build/build_html.py` embeds `demo_data.json` and `img/` into `template.html`.

## 2. `live/`: the trained models (WSL Ubuntu or Linux, CPU is enough)

| File | Role |
|---|---|
| `setup_demo.sh` | one-time setup: copies `code/YOLO-IOD` and these files to `~/btp_live`, builds the venv, downloads the models |
| `download_models.py`, `MODELS_REPO` | downloads the 23 checkpoints (~6.9 GB) from the Hugging Face repo named in `MODELS_REPO` |
| `start_demo.sh`, `Start_Live_Demo.bat` | start the server (Linux / Windows double-click); then open http://localhost:8765 |
| `demo_server.py` | HTTP server; runs the detectors on request (`--port`, `--cpu`, `--keep`, `--aitod-zip`, `--dior-dir`) |
| `live.html` (page `/`) | any image, two models side by side |
| `gt.html` (page `/gt`) | AI-TOD-v2 val / DIOR-IOD test image: ground truth vs two models, correct / wrong / missed |
| `gt/aitod_val.json`, `gt/dior_test.json` | the ground truth of those two evaluation sets |
| `pack_models.py`, `dgx_pack.sh` | how the checkpoints were packed on the DGX: student weights only (no teachers / optimizer), configs made stand-alone, boxes checked against the original models (scores within 0.004) |
| `make_figure_dets.py` | produced `../figures/dets.json` (report Fig. 8, slides 27 and 34) with these models |

## `figures/` and `figures_src/`
`figures/`: the two example images (AI-TOD val 02029, DIOR test 20279) with ground truth, YOLO-IOD and FULL detections (score ≥ 0.3, IoU ≥ 0.5 same class), and the raw detections `dets.json`. `figures_src/`: the scripts that drew the pipeline, flowchart and example slides and the report's TikZ flowcharts.
