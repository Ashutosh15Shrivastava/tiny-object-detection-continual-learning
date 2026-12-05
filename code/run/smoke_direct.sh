#!/usr/bin/env bash
# =====================================================================
#  SMOKE TEST OF THE DIRECT RUN (run/run_direct.sh), directly on 2 free
#  GPUs like the normal smoke test (NOT through sbatch). Called by
#      bash run/smoke_test.sh direct
#  Runs the tiny all-OFF pipeline through aitod/direct_run.py (output
#  folder outputs/smoke_direct, lock folder outputs/_runner_smoke) and
#  checks, in this order:
#    1. a second direct run is refused while one is working (lock);
#    2. low GPU memory (simulated) stops the run during a training; its
#       processes are gone and the lock is free afterwards;
#    3. started again, it continues; the sbatch-job handover (the same
#       code the job runs at its start) stops it and takes the lock;
#    4. started again, Ctrl+C (SIGINT) stops it cleanly;
#    5. started again, it runs to the end and all evaluations exist.
#  Needs 2 GPUs with >= 29 GB free each. About 40-60 minutes.
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
LOG="${1:?usage: smoke_direct.sh <log file> [--continue]}"
CONT="${2:-}"
RUN=smoke_direct
RD="$PROJECT_ROOT/outputs/_runner_smoke"
OUT="$PROJECT_ROOT/outputs/$RUN"
EXP=aitod_baseline
FAILS=0
say()  { echo "[$(date '+%F %T')] [SMOKE-DIRECT] $*" | tee -a "$LOG"; }
ok()   { say "OK:   $*"; }
bad()  { say "FAIL: $*"; FAILS=$((FAILS + 1)); }

if [ -d "$OUT" ] && [ "$CONT" != "--continue" ]; then
    mv "$OUT" "$OUT.old_$(date +%Y%m%d_%H%M%S)"
    say "previous $RUN results moved aside"
fi
mkdir -p "$RD"
for f in SIMULATE_LOW_MEMORY STOP_DIRECT direct.pids current.txt; do
    [ -f "$RD/$f" ] && mv -f "$RD/$f" "$RD/$f.old_$(date +%s)"
done

RPID=""
start_runner() {
    python -m aitod.direct_run --smoke --run-name "$RUN" "$EXP" \
        --log "$LOG" > /dev/null 2>&1 &
    RPID=$!
    say "direct run started (pid $RPID)"
}
# wait for the runner to end (max $1 seconds); sets RRC
wait_runner() {
    local t=0
    while kill -0 "$RPID" 2>/dev/null && [ "$t" -lt "$1" ]; do
        sleep 5; t=$((t + 5))
    done
    if kill -0 "$RPID" 2>/dev/null; then
        bad "direct run (pid $RPID) did not end within $1 s -> stopping it"
        kill -TERM "$RPID" 2>/dev/null; sleep 60; kill -KILL "$RPID" 2>/dev/null
    fi
    wait "$RPID" 2>/dev/null; RRC=$?
}
# wait until $1 exists while the runner is alive (max $2 s)
wait_file() {
    local t=0
    while [ ! -e "$1" ] && [ "$t" -lt "$2" ]; do
        kill -0 "$RPID" 2>/dev/null || return 1
        sleep 3; t=$((t + 3))
    done
    [ -e "$1" ]
}
after_stop_checks() {
    sleep 5
    if pgrep -u "$USER" -f "outputs/$RUN/" > /dev/null; then
        sleep 30
    fi
    if pgrep -u "$USER" -f "outputs/$RUN/" > /dev/null; then
        bad "processes of the stopped run are still alive: $(pgrep -u "$USER" -f "outputs/$RUN/" | tr '\n' ' ')"
    else
        ok "no process of the stopped run is left (GPU memory released)"
    fi
    if flock -n "$RD/runner.lock" true; then
        ok "lock is free after the stop"
    else
        bad "lock still held after the stop"
    fi
}

say "== 1. lock: a second direct run must be refused"
start_runner
if wait_file "$RD/direct.pids" 120; then
    python -m aitod.direct_run --smoke --run-name "$RUN" "$EXP" \
        --log "$LOG" > /dev/null 2>&1
    rc=$?
    [ "$rc" -eq 3 ] && ok "second direct run refused (exit 3)" \
                    || bad "second direct run was not refused (exit $rc)"
else
    bad "first direct run did not start (see the log above)"
fi

say "== 2. low GPU memory (simulated) during the first training"
CK="$OUT/work/joint/joint/epoch_1.pth"
if wait_file "$CK" 1800; then
    touch "$RD/SIMULATE_LOW_MEMORY"
    wait_runner 300
    mv -f "$RD/SIMULATE_LOW_MEMORY" "$RD/SIMULATE_LOW_MEMORY.done"
    [ "$RRC" -eq 4 ] && ok "stopped for low memory (exit 4)" \
                     || bad "expected exit 4 (low memory), got $RRC"
    after_stop_checks
else
    bad "first training did not reach epoch 1 (see the log above)"
    wait_runner 600
fi

say "== 3. handover to the sbatch job"
start_runner
sleep 90
if kill -0 "$RPID" 2>/dev/null; then
    bash "$PROJECT_ROOT/run/runner_lock.sh" test-handover "$RD" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] && ok "handover code took the lock" \
                                 || bad "handover code could not take the lock"
    wait_runner 300
    [ "$RRC" -eq 5 ] && ok "direct run stopped for the handover (exit 5)" \
                     || bad "expected exit 5 (handover), got $RRC"
    after_stop_checks
else
    wait_runner 10
    bad "direct run ended early (exit $RRC) before the handover test"
fi

say "== 4. Ctrl+C"
start_runner
sleep 90
if kill -0 "$RPID" 2>/dev/null; then
    kill -INT "$RPID"
    wait_runner 300
    [ "$RRC" -eq 6 ] && ok "stopped by Ctrl+C (exit 6)" \
                     || bad "expected exit 6 (Ctrl+C), got $RRC"
    after_stop_checks
else
    wait_runner 10
    bad "direct run ended early (exit $RRC) before the Ctrl+C test"
fi

say "== 5. run to the end"
start_runner
wait_runner 5400
[ "$RRC" -eq 0 ] && ok "direct run finished (exit 0)" \
                 || bad "direct run did not finish (exit $RRC)"
[ -f "$OUT/state/COMPLETED.txt" ] && ok "pipeline COMPLETED (all evaluations present)" \
                                  || bad "outputs/$RUN/state/COMPLETED.txt missing"
if grep -lq "AITOD-RESUME" "$OUT"/step_logs/*.log 2>/dev/null; then
    ok "a training resumed from a saved epoch after a stop"
else
    say "note: no training needed to resume (the stops fell between epochs)"
fi
if grep -q "GPU memory cap" "$OUT"/step_logs/*.log "$LOG" 2>/dev/null; then
    ok "memory cap of the direct run was applied"
else
    bad "memory cap of the direct run not seen in the logs"
fi
say "== direct-run smoke test: $FAILS problem(s)"
[ "$FAILS" -eq 0 ]
