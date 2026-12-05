#!/usr/bin/env bash
# Show progress of the experiment (which steps are done) and your Slurm jobs.
#   bash run/status.sh <experiment or group>   # e.g. aitod_ablations
#   bash run/status.sh smoke_off      # a smoke-test run (smoke_off,
#                                     # smoke_on, smoke_coco_off/_on)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" 2>/dev/null
RUN="${1:-$RUN_NAME}"
if [[ "$RUN" == smoke* ]]; then
    cd "$REPO_DIR" && python -m aitod.pipeline --smoke --run-name "$RUN" --status
else
    # a group (e.g. aitod_ablations) shows every member experiment
    cd "$REPO_DIR" || exit 1
    MEMBERS=$(python -B -c "
import sys
from aitod.common import expand_experiments
print(' '.join(expand_experiments(sys.argv[1:])))" "$RUN") || exit 1
    for E in $MEMBERS; do
        echo "=== $E"
        python -m aitod.pipeline --experiment "$E" --status
    done
    RUN="${MEMBERS%% *}"
fi
echo
echo "Who works on each experiment (V2: one lock per experiment):"
for E in ${MEMBERS:-$RUN}; do
    echo "$E:"; bash "$PROJECT_ROOT/run/runner_lock.sh" exp-status "$PROJECT_ROOT/outputs/$E"
done
echo
echo "Your Slurm jobs:"
squeue -u "$USER" -o "%.10i %.20j %.8T %.12M %.12l %R" 2>/dev/null || true
LAST_OUT=$(ls -t "$LOG_DIR"/*.out 2>/dev/null | head -1)
if [ -n "$LAST_OUT" ]; then
    echo
    echo "Last lines of newest job log ($LAST_OUT):"
    tail -n 5 "$LAST_OUT"
fi
for f in "$PROJECT_ROOT/outputs/$RUN/state/LAST_FAILURE.txt" \
         "$PROJECT_ROOT/outputs/$RUN/state/COMPLETED.txt"; do
    [ -f "$f" ] && { echo; echo "$(basename "$f"):"; cat "$f"; }
done
