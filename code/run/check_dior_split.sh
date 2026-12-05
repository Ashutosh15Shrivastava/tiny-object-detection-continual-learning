#!/usr/bin/env bash
# =====================================================================
#  STEP 4 (V2) - DIOR-IOD split check (CPU, on the LOGIN node, ~1-2 min)
#    cd ~/BTPYOLOAITODV2 && bash run/check_dior_split.sh [stariod|official]
#  Must end with "DIOR SPLIT CHECK PASSED" before any DIOR smoke test or
#  job. Output also goes to logs/check_dior_split_<time>.log.
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/check_dior_split_$(date +%Y%m%d_%H%M%S).log"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR" || exit 1
python -B -m aitod.check_dior_split --source "${1:-$DIOR_SOURCE}" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "log: $LOG"
exit "$rc"
