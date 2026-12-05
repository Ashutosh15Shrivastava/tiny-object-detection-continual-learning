#!/usr/bin/env bash
# =====================================================================
#  Equality tests of the speed changes of 1 Dec 2026 (CPU only, no GPU,
#  no queue; a few minutes on the login node):
#    cd ~/BTPYOLOAITODV2 && bash run/check_speedups.sh
#  (optional, on a GPU:  ... bash run/check_speedups.sh --device cuda)
#  Every new code path must give EXACTLY the numbers of the code it
#  replaces. Ends with
#     RESULT: ALL SPEED CHANGES GIVE IDENTICAL RESULTS
#  (also run inside run/check_ready.sh)
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/check_speedups_$(date +%Y%m%d_%H%M%S).log"
if [ ! -f "$VENV_DIR/.btp_env_complete" ]; then
    echo "Environment not ready -> run: bash setup/01_create_env.sh"; exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
case " $* " in *" --device cuda"*) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
cd "$REPO_DIR"
python -m aitod.check_speedups "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "Log saved to: $LOG"
exit "$rc"
