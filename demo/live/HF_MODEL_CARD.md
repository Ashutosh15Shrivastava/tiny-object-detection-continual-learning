---
license: gpl-3.0
tags:
  - object-detection
  - continual-learning
  - incremental-object-detection
  - tiny-object-detection
  - remote-sensing
  - yolo-world
datasets:
  - jwwangchn/AI-TOD
---

# BTP: Tiny Object Detection with Continual Learning — checkpoints for the live demo

23 trained detectors from the B.Tech project *Tiny Object Detection with Continual Learning* (Ashutosh Shrivastava, IIT Goa, 2026).
Code, demo, report and slides: **https://github.com/Ashutosh15Shrivastava/tiny-object-detection-continual-learning**

Each `<name>.pth` is the student model of one stage (the weights the reported AP comes from), without the frozen teachers and optimizer state; `<name>.py` is its stand-alone mmdet config, `<name>.json` its label and classes, `*_unknown.pt` the base-stage "unknown" prototypes where needed. `clip-vit-base-patch32/` is the CLIP text model, `samples/` the demo's sample images (AI-TOD-v2 val, DIOR test), `_check/` the reference boxes of the original models used to verify the packed copies.

| Name | Benchmark | Method | After stage |
|---|---|---|---|
| `aitod44_yoloiod_s0/s1`, `aitod44_full_s0/s1`, `aitod44_fullc1_s1` | AI-TOD-v2 4+4 | YOLO-IOD / FULL / FULL + 5 % replay | 0, 1 |
| `aitod2222_yoloiod_s0..s3`, `aitod2222_full_s0..s3`, `aitod2222_fullc1_s3` | AI-TOD-v2 2+2+2+2 | YOLO-IOD / FULL / FULL + replay | 0–3 |
| `aitod_joint` | AI-TOD-v2, all 8 classes | joint training | – |
| `dior1010_yoloiod_s0/s1`, `dior1010_full_s0/s1` | DIOR-IOD 10+10 | YOLO-IOD / FULL | 0, 1 |
| `dior5x4_yoloiod_s0/s3`, `dior5x4_full_s3` | DIOR-IOD 5+5+5+5 | YOLO-IOD / FULL | 0, 3 |
| `dior_joint` | DIOR, all 20 classes | joint training | – |

Final AP: AI-TOD-v2 4+4 FULL 22.5 (YOLO-IOD 16.6), 2+2+2+2 18.1 (14.2); DIOR-IOD 10+10 FULL 53.7 (YOLO-IOD 45.8, STAR-IOD 48.6), 5+5+5+5 49.5 (38.9, 36.9).

Use: in the GitHub repository, `bash demo/live/setup_demo.sh` builds the environment and downloads these files; `bash ~/btp_live/start_demo.sh` then starts the demo at http://localhost:8765.
Built on YOLO-World-X / YOLO-IOD (GPL-3.0). Training data: AI-TOD-v2 (CC BY-NC-SA 4.0), DIOR with the STAR-IOD DIOR-IOD splits.
