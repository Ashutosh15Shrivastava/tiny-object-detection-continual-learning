#!/usr/bin/env bash
# =====================================================================
#  V2: the direct run is NOT used (decided 24 Nov 2026).
#  On 19 Nov all three smoke tests showed GPU processes outside Slurm being
#  killed at every 10-minute mark (CLAUDE.md section 4), and a direct run
#  stops at the first kill. Long runs go through sbatch only
#  (bash run/submit.sh <group>); smoke tests remain the only work outside
#  Slurm (bash run/smoke_test.sh ...). The direct-run code
#  (aitod/direct_run.py) is kept unchanged for reference.
# =====================================================================
echo "run_direct.sh is disabled in BTPYOLOAITODV2: use bash run/submit.sh <group>."
exit 1
