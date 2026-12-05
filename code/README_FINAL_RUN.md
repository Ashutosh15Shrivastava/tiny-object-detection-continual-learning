# BTPYOLOAITODV2_FINAL_RUN_CODE — the exact code of the final results

This folder is the code that produced the final results of the project (`RESULTS.md` §V2): the three DGX jobs of 1–3 Dec 2026,
Job A `aitod_jobA` (Slurm 5478, AI-TOD 4+4 and 2+2+2+2), Job B `dior_jobB` (5480, DIOR-IOD 10+10) and Job C `dior_jobC` (5481, DIOR-IOD 5+5+5+5).
On the DGX they ran from `/home/ashutosh/BTPYOLOAITODV2`.

Made on 5 Dec 2026 as a copy of `BTPYOLOAITODV2/` (folders `YOLO-IOD/`, `run/`, `setup/`, `docs/` and `config.env`, `CHANGES.md`, `README.md`; no logs, weights, `_to_delete/` or `__pycache__`),
with the files that were changed on the PC after the jobs were submitted put back to the versions that ran.
**Keep this folder read-only.** Logs and results of the runs: `../BTPYOLOAITODV2/logs/dgx_jobA_5478/`, `dgx_jobB_5480_final/`, `dgx_jobC_5481/`. Checkpoints are on the DGX only.

## Code fingerprint
`a3e96787828cdcd5ce570fdb1b084c6f` (209 files), computed with `pipeline.code_fingerprint()`'s rule. This is the fingerprint the three jobs ran with.
(`BTPYOLOAITODV2/` on the PC is `3452cf32…`: it additionally holds the audit fixes of 1 Dec.)

## Differences from `BTPYOLOAITODV2/` (PC)
| File | Here | In `BTPYOLOAITODV2/` |
|---|---|---|
| `YOLO-IOD/aitod/evaluate.py` | version that ran | + 90-min distributed timeout (audit CRITICAL-2) |
| `YOLO-IOD/yolo_world/evaluation/aitod_metric.py` | version that ran | + killed-worker fallback, memory-based worker limit (audit CRITICAL-1) |
| `YOLO-IOD/aitod/pipeline.py` | version that ran | `find_unused` line left out of the reuse signature (audit HIGH-1) |
| `YOLO-IOD/aitod/check_speedups.py` | version that ran | tests for the two evaluation fixes |
| `run/run_all.sbatch` | version that was submitted | resubmit text via `submit.sh`, `trap '' TERM` (audit MEDIUM-2) |
| `config.env` | with the `AITOD_EVAL_PROCS` block (added on the DGX before the jobs started) | also has the `BTPYOLOAITODV2_codeBC` block, which was never deployed |

The originals came from `BTPYOLOAITODV2/_to_delete/before_audit_fixes_20261201/`. All the audit changes are engineering only: they affect error handling and timeouts, not training or scores.

One small uncertainty: `YOLO-IOD/aitod/checks.py` here has a labels-only fix of 1 Dec (18:55; a misplaced `@check` decorator in a dry-run check), and no earlier copy was kept. It is not part of the fingerprint and does not affect any training or result.
