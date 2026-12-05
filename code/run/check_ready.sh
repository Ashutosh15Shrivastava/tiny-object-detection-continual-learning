#!/usr/bin/env bash
# =====================================================================
#  STEP 4 - readiness check (CPU only, no GPU, no queue), as in v1
#    cd ~/BTPYOLOAITODV2 && bash run/check_ready.sh
#  Checks environment, weights, dataset, line endings, the memory-safe
#  assigner, the metric (AI-TOD and COCO), the improvement code, and does
#  two full CPU dry runs (all model kinds built, losses computed once):
#  all switches OFF and all switches ON. ~10-25 minutes. Ends with
#     RESULT: ALL CHECKS PASSED   or   RESULT: n CHECK(S) FAILED -> NOT READY
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/check_ready_$(date +%Y%m%d_%H%M%S).log"
if [ ! -f "$VENV_DIR/.btp_env_complete" ]; then
    echo "Environment not ready -> run: bash setup/01_create_env.sh"; exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
cd "$REPO_DIR"
python -m aitod.checks 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo
echo "Log saved to: $LOG"
if [ "$rc" -eq 0 ]; then
    echo "NEXT: GPU smoke test ->  bash run/gpu_free.sh   then"
    echo "      export CUDA_VISIBLE_DEVICES=<free ids, e.g. 6,7>  &&  bash run/smoke_test.sh"
else
    echo "NOT READY - do not submit. Send $LOG for fixing."
fi
exit "$rc"
