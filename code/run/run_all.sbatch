#!/usr/bin/env bash
# =====================================================================
#  THE REAL JOB - one or more experiments (aitod/common.py EXPERIMENTS),
#  run one after another inside this ONE job (no queue wait between them),
#  all steps of each experiment in series. Submit it with run/submit.sh,
#  which also expands groups such as aitod_ablations:
#
#    cd <this project folder> && bash run/submit.sh aitod_ablations
#    (or directly, FROM the project folder: sbatch run/run_all.sbatch <experiment> ...)
#    (list of experiments and groups: bash run/experiments.sh)
#
#  Time limit: 15 minutes before the 2-day limit Slurm sends USR1. The job
#  then stops the running step (every finished epoch is saved) and puts
#  ITSELF back into the queue (scontrol requeue, allowed by the cluster:
#  JobRequeue=1). When it starts again, finished experiments and steps are
#  skipped and the training continues from its last saved epoch.
#  V2: each experiment has its own lock (outputs/<experiment>/runner.lock),
#  so a 2-GPU job and a 1-GPU job can run at the same time on different
#  experiments. An experiment another job is working on is skipped.
#  The GPU count of a job comes from run/submit.sh (group setting, see
#  EXPERIMENT_GROUP_GPUS in aitod/common.py); the pipeline refuses to run an
#  experiment on another GPU count than it is defined for.
#  If one experiment fails, the job goes on with the next ones (except
#  those that reuse steps of the failed one) and lists the failures at the
#  end. If the job stops for another reason (scancel), submit the same
#  command again: it continues from the same point.
#  Logs: logs/<job name>-<jobid>.out (progress) and .err (errors); after a
#  requeue the same files are continued (--open-mode=append).
#  NOTE: Slurm cannot read variables in #SBATCH lines, so the log paths below
#  are relative to the folder the job is submitted from: always submit from
#  the project folder (run/submit.sh does this). On the author's DGX this
#  folder was /home/ashutosh/BTPYOLOAITODV2.
# =====================================================================
#SBATCH --job-name=btp-yoloaitod
#SBATCH --partition=gpu
#SBATCH --account=users
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append

set -uo pipefail
source ./config.env
if [ $# -gt 0 ]; then EXPERIMENTS=("$@"); else EXPERIMENTS=("$RUN_NAME"); fi
RESTART="${SLURM_RESTART_COUNT:-0}"
RESUBMIT="cd $PROJECT_ROOT && sbatch -J ${SLURM_JOB_NAME:-btp-yoloaitod} run/run_all.sbatch ${EXPERIMENTS[*]}"

both() { echo "$@"; echo "$@" >&2; }   # message to .out AND .err

both "==================================================================="
both " JOB ${SLURM_JOB_ID:-?} START $(date)  node=$(hostname)  restart #$RESTART"
both " experiments (in order) = ${EXPERIMENTS[*]}"
both " project = $PROJECT_ROOT"
both "==================================================================="

if [ ! -f "$VENV_DIR/.btp_env_complete" ]; then
    both "JOB FAILED: environment $VENV_DIR is not ready (run setup/01_create_env.sh)"
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
# V2: one lock PER EXPERIMENT (run/runner_lock.sh take_experiment_lock),
# taken in the loop below. Two of our jobs (2-GPU + 1-GPU) may work on the
# project at the same time, never on the same experiment. (No direct runs
# in V2: run/run_direct.sh is disabled.)
source ./run/runner_lock.sh
WHO="slurm job ${SLURM_JOB_ID:-?} (${SLURM_JOB_NAME:-?}, $(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .) GPU)"
export BTP_RUNNER=slurm BTP_RUNNER_DESC="slurm job ${SLURM_JOB_ID:-?}"
nvidia-smi
cd "$REPO_DIR" || { both "JOB FAILED: $REPO_DIR missing"; exit 1; }

PID=""
REQUEUE=0
on_usr1() {
    both "[$(date)] The 2-day time limit is reached in ~15 minutes."
    both "  Stopping the running step now (finished epochs are saved) and"
    both "  putting this job back into the queue; it continues automatically."
    REQUEUE=1
    [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null
}
on_term() {
    both "[$(date)] Job is being stopped by Slurm (time limit or scancel)."
    if [ -n "$PID" ]; then kill -TERM "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; fi
    both "JOB STOPPED. Progress is saved."
    both "To continue:  $RESUBMIT"
    exit 143
}
trap on_usr1 USR1
trap on_term TERM

DONE=(); FAILED=(); SKIPPED=(); BUSY=()
for EXPERIMENT in "${EXPERIMENTS[@]}"; do
    # skip an experiment that reuses steps of one that failed in this job
    REUSE=$(python -B -c "
import sys
from aitod.common import get_experiment
print(get_experiment(sys.argv[1]).get('reuse_from') or '')" "$EXPERIMENT")
    if [ -n "$REUSE" ] && [[ " ${FAILED[*]} " == *" $REUSE "* ]]; then
        both "[$(date)] SKIP $EXPERIMENT: it reuses $REUSE, which failed."
        SKIPPED+=("$EXPERIMENT"); continue
    fi
    EXP_DIR="$PROJECT_ROOT/outputs/$EXPERIMENT"
    if ! take_experiment_lock "$EXP_DIR" "$WHO"; then
        both "[$(date)] SKIP $EXPERIMENT for now: another of our jobs works on it."
        BUSY+=("$EXPERIMENT"); continue
    fi
    both "-------------------------------------------------------------------"
    both "[$(date)] EXPERIMENT $EXPERIMENT starts"
    both "-------------------------------------------------------------------"
    python -m aitod.pipeline --experiment "$EXPERIMENT" &
    PID=$!
    # wait for the pipeline (wait returns early when a signal arrives -> loop)
    wait "$PID"
    rc=$?
    while kill -0 "$PID" 2>/dev/null; do
        wait "$PID"
        rc=$?
    done
    PID=""
    if [ "$REQUEUE" -eq 1 ]; then
        release_experiment_lock "$EXP_DIR" "$WHO" "stopped at the time limit (requeue)"
        break
    fi
    release_experiment_lock "$EXP_DIR" "$WHO" "ended (exit code $rc)"
    if [ "$rc" -eq 0 ]; then
        both "[$(date)] EXPERIMENT $EXPERIMENT FINISHED."
        both "  Results: $PROJECT_ROOT/outputs/$EXPERIMENT/results/summary.md"
        DONE+=("$EXPERIMENT")
    else
        both "[$(date)] EXPERIMENT $EXPERIMENT FAILED (exit code $rc)."
        both "  Its failing step and last log lines are printed above in the"
        both "  .err file. Going on with the next experiment."
        FAILED+=("$EXPERIMENT")
    fi
done

if [ "$REQUEUE" -eq 1 ]; then
    both "[$(date)] requeueing job ${SLURM_JOB_ID} (restart #$((RESTART + 1)))"
    if scontrol requeue "${SLURM_JOB_ID}"; then
        both " JOB REQUEUED: it will continue from the last saved epoch."
        exit 0
    fi
    both " Automatic requeue was refused by Slurm (e.g. the requeue limit"
    both " MaxBatchRequeue was reached). Progress is saved; continue with:"
    both "     $RESUBMIT"
    exit 143
fi

both "==================================================================="
both " JOB ENDED $(date)"
both " finished: ${DONE[*]:-none}"
[ ${#FAILED[@]} -gt 0 ] && both " FAILED:   ${FAILED[*]}"
[ ${#SKIPPED[@]} -gt 0 ] && both " skipped (reuse a failed experiment): ${SKIPPED[*]}"
[ ${#BUSY[@]} -gt 0 ] && both " skipped (another of our jobs worked on them): ${BUSY[*]}"
if [ ${#FAILED[@]} -eq 0 ] && [ ${#SKIPPED[@]} -eq 0 ] && [ ${#BUSY[@]} -eq 0 ]; then
    both " ALL EXPERIMENTS FINISHED SUCCESSFULLY."
    both " Comparison table: python -m aitod.compare  (see DGX_RUN_GUIDE)"
    rc=0
else
    both " Send the .err file for fixing. After the fix, submit the same"
    both " command again: finished experiments and steps are skipped."
    both "     $RESUBMIT"
    rc=1
fi
both "==================================================================="
exit "$rc"
