# Results of the final runs

One folder per experiment, copied unchanged from the run outputs (DGX jobs of 1–3 Dec 2026). Each has:
`summary.md` (final AP per setting, AP after every stage, per-class AP), `final_models.csv`, `per_stage.csv`, `per_class.csv`, `all_results.json`.

| Folder | What |
|---|---|
| `aitod/v1_yoloiod_as_released/` | YOLO-IOD unchanged on AI-TOD-v2 (joint, 4+4, 7+1, 2+2+2+2, LoCo); the "YOLO-IOD as released" column |
| `aitod/aitod2_A1A2/` | A1 + A2 (reference) |
| `aitod/aitod2_A1A2_C2C3/`, `aitod2_A1A2_D1D2/`, `aitod2_A1A2_C1/` | ablations |
| `aitod/aitod2_FULL/` | **FULL** (exemplar-free) |
| `aitod/aitod2_FULL_C1/` | FULL + 5 % replay |
| `aitod/aitod2_FULL_C4/` | FULL + weight interpolation (α chosen on evaluation results: separate row only) |
| `dior/dior_joint/` | joint training on all 20 classes (upper bound) |
| `dior/dior_10_10_*`, `dior/dior_5x4_*` | DIOR-IOD 10+10 and 5+5+5+5: `baseline` (YOLO-IOD), `A1A2`, `A1A2_C2C3`, `FULL` |

`RESULTS_ALL.md` is the project's complete results log (all phases, including the earlier ablations; section V2 holds the final numbers). Paths inside it refer to the original project folders.

Metrics: AI-TOD protocol (AP 0.50:0.95, maxDets 1500; very tiny < 8 px, tiny 8–16, small 16–32, medium > 32) on the val set; DIOR-IOD: COCO mAP 0.50:0.95 (maxDets 100) on the test set. Old / New = AP over the classes of the first stage / of the later stages. One run per configuration (about ±0.6 AP noise on AI-TOD).
