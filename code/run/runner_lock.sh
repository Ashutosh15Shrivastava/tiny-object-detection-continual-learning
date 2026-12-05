#!/usr/bin/env bash
# =====================================================================
#  One runner at a time per project: the sbatch job or a direct run
#  (aitod/direct_run.py). Both hold the lock <runner dir>/runner.lock
#  (flock) while they work. Runner dir: outputs/_runner (smoke tests:
#  outputs/_runner_smoke).
#
#  Sourced by run/run_all.sbatch:   take_runner_lock <runner dir> "<who>"
#    If a direct run holds the lock, it is asked to stop (file
#    STOP_DIRECT); it saves and exits, then the job takes the lock and
#    keeps it until the job ends (also over requeues: the restarted job
#    takes it again). If another of our Slurm jobs holds it (not possible
#    with the QOS gpu_limited, only a guard), this job requeues itself
#    at once and gives its GPUs back. Process ids from direct.pids are
#    killed only if they still belong to that direct run.
#
#  Also usable by hand:
#    bash run/runner_lock.sh status [<runner dir>]     who works on the project
#    bash run/runner_lock.sh test-handover <runner dir>
#         (smoke test: does what the sbatch job does at its start, holds the
#          lock 5 s, then releases it)
# =====================================================================

type both >/dev/null 2>&1 || both() { echo "$@"; }

# true if process $1 is alive and its command line contains $2
_pid_is() {
    [ -n "${1:-}" ] && [ -r "/proc/$1/cmdline" ] && \
        tr '\0' ' ' < "/proc/$1/cmdline" | grep -q -- "$2"
}

# The lock is held by another of our Slurm jobs that is still running:
# give the GPUs back and wait in the queue again (requeue this job).
# (With the QOS gpu_limited - 3 GPUs per user - two 2-GPU jobs cannot run
#  at once, so this is only a guard.)
_yield_to_job() {
    local dir="$1" other="$2" me="${SLURM_JOB_ID:-}"
    both "[$(date)] Your Slurm job $other is already working on this project."
    both "  -> this job gives its GPUs back and waits in the queue again;"
    both "     it continues the experiments after job $other has stopped."
    echo "$(date '+%F %T') slurm job ${me:-?}: requeued itself, job $other was working" \
        >> "$dir/history.log"
    exec 9>&-
    if [ -n "$me" ] && scontrol requeue "$me"; then
        exit 0
    fi
    both "JOB STOPPED: the automatic requeue was refused. Nothing is lost;"
    both "submit the same command again later."
    exit 1
}

take_runner_lock() {
    local dir="$1" who="$2" waited=0 holder other st
    mkdir -p "$dir"
    exec 9>>"$dir/runner.lock"
    if ! flock -n 9; then
        holder="$(cat "$dir/current.txt" 2>/dev/null)"
        other="$(echo "$holder" | grep -oE '^slurm job [0-9]+' | grep -oE '[0-9]+')"
        if [ -n "$other" ] && [ "$other" != "${SLURM_JOB_ID:-}" ]; then
            st="$(squeue -h -j "$other" -o %T 2>/dev/null)"
            case "$st" in
                RUNNING|CONFIGURING|COMPLETING|SUSPENDED)
                    _yield_to_job "$dir" "$other" ;;
            esac
        fi
        echo "$who" > "$dir/STOP_DIRECT"
        both "[$(date)] A direct run is working on this project:"
        both "    $holder"
        both "  -> asked it to stop (it saves and exits within a few minutes)."
        if ! flock -w 600 9; then
            both "[$(date)] The direct run did not stop within 10 minutes -> stopping it."
            if [ -f "$dir/direct.pids" ]; then
                read -r RPID PPID_ < "$dir/direct.pids"
                # only processes that really are that direct run
                _pid_is "${RPID:-}" "aitod.direct_run" && kill -TERM "$RPID" 2>/dev/null
                _pid_is "${PPID_:-}" "aitod.pipeline" && kill -TERM -- "-$PPID_" 2>/dev/null
            fi
            if ! flock -w 300 9; then
                both "JOB FAILED: could not take over from the direct run. Stop it"
                both "by hand (Ctrl+C in its screen) and submit again."
                return 1
            fi
        fi
        waited=1
    fi
    [ -f "$dir/STOP_DIRECT" ] && mv -f "$dir/STOP_DIRECT" "$dir/STOP_DIRECT.done"
    echo "$who, since $(date '+%F %T')" > "$dir/current.txt.tmp" && \
        mv -f "$dir/current.txt.tmp" "$dir/current.txt"
    echo "$(date '+%F %T') $who: took over the project$([ $waited -eq 1 ] && echo ' from a direct run')" \
        >> "$dir/history.log"
    both "[$(date)] $who works on the project now (lock taken)."
    return 0
}

# =====================================================================
#  V2: ONE LOCK PER EXPERIMENT (24 Nov 2026)
#  run_all.sbatch takes outputs/<experiment>/runner.lock (flock) before it
#  runs an experiment and releases it when the experiment ends. Two Slurm
#  jobs (e.g. a 2-GPU job and a 1-GPU job, QOS gpu_limited allows both)
#  can then work on the same project at the same time, but never on the
#  same experiment. Experiments write only into their own folder; a reused
#  step is only linked once its reference has written its .done file, so
#  nothing half-finished is ever shared. The project-wide lock above
#  (take_runner_lock) is kept for the smoke test of the old direct run.
#    take_experiment_lock <experiment dir> "<who>"
#        0 = lock taken (held on fd 8 until release_experiment_lock)
#        1 = another of our jobs works on this experiment -> skip it
# =====================================================================
take_experiment_lock() {
    local dir="$1" who="$2" holder
    mkdir -p "$dir"
    exec 8>>"$dir/runner.lock"
    if ! flock -n 8; then
        holder="$(cat "$dir/runner_current.txt" 2>/dev/null)"
        exec 8>&-
        both "[$(date)] $(basename "$dir") is being run by: ${holder:-another job}"
        echo "$(date '+%F %T') $who: skipped, busy (${holder:-?})" >> "$dir/runner_history.log"
        return 1
    fi
    echo "$who, since $(date '+%F %T')" > "$dir/runner_current.txt.tmp" && \
        mv -f "$dir/runner_current.txt.tmp" "$dir/runner_current.txt"
    echo "$(date '+%F %T') $who: started" >> "$dir/runner_history.log"
    return 0
}

release_experiment_lock() {
    local dir="$1" who="$2" what="${3:-ended}"
    echo "$(date '+%F %T') $who: $what" >> "$dir/runner_history.log" 2>/dev/null
    : > "$dir/runner_current.txt" 2>/dev/null
    exec 8>&- 2>/dev/null
    return 0
}

experiment_lock_status() {
    local dir="$1"
    if [ ! -f "$dir/runner.lock" ]; then
        echo "  lock: never run"
    elif flock -n "$dir/runner.lock" true 2>/dev/null; then
        echo "  lock: free (last: $(tail -n 1 "$dir/runner_history.log" 2>/dev/null))"
    else
        echo "  lock: WORKING NOW - $(cat "$dir/runner_current.txt" 2>/dev/null)"
    fi
}

runner_status() {
    local dir="$1"
    if [ ! -f "$dir/runner.lock" ]; then
        echo "No run has worked on this project yet."
        return 0
    fi
    if flock -n "$dir/runner.lock" true 2>/dev/null; then
        echo "No run is working on this project now (lock free)."
    else
        echo "Working now: $(cat "$dir/current.txt" 2>/dev/null)"
    fi
    if [ -f "$dir/history.log" ]; then
        echo "Last events:"
        tail -n 5 "$dir/history.log" | sed 's/^/  /'
    fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    source "$HERE/config.env"
    case "${1:-status}" in
        status)
            runner_status "${2:-$PROJECT_ROOT/outputs/_runner}" ;;
        exp-status)
            experiment_lock_status "${2:?usage: bash run/runner_lock.sh exp-status <experiment dir>}" ;;
        test-exp-lock)
            # smoke check of the per-experiment lock: take it, try a second
            # (must be refused), release, take again
            D="${2:?usage: bash run/runner_lock.sh test-exp-lock <dir>}"
            take_experiment_lock "$D" "lock test A (pid $$)" || { echo "FAIL: first lock refused"; exit 1; }
            if bash -c "source '$HERE/run/runner_lock.sh'; take_experiment_lock '$D' 'lock test B'"; then
                echo "FAIL: second lock on the same experiment was NOT refused"; exit 1
            fi
            release_experiment_lock "$D" "lock test A (pid $$)" "released"
            bash -c "source '$HERE/run/runner_lock.sh'; take_experiment_lock '$D' 'lock test C'" || { echo "FAIL: lock not free after release"; exit 1; }
            echo "PER-EXPERIMENT LOCK OK (second job refused, free after release)" ;;
        test-handover)
            DIR="${2:?usage: bash run/runner_lock.sh test-handover <runner dir>}"
            take_runner_lock "$DIR" "smoke handover test (pid $$)" || exit 1
            sleep 5
            exec 9>&-
            echo "handover test: lock taken and released" ;;
        *)
            echo "usage: bash run/runner_lock.sh [status [<dir>] | test-handover <dir> | exp-status <dir> | test-exp-lock <dir>]"
            exit 1 ;;
    esac
fi
