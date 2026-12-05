#!/usr/bin/env bash
# =====================================================================
#  STEP 5 - GPU smoke test, run directly on free GPU(s) (NOT through sbatch,
#  as in v1: a small test must not wait days in the queue)
#
#    bash run/gpu_free.sh                    # GPUs with the most free memory
#    export CUDA_VISIBLE_DEVICES=6,7         # 2 GPUs (1 also works)
#    bash run/smoke_test.sh                  # all switches OFF, then ON
#
#  What to test (first argument, default "all"):
#    off       all improvement switches OFF (= v1 behaviour)   ~30-60 min
#    on        ALL improvement switches ON                     ~30-60 min
#    all       off, then on
#    coco_off / coco_on   tiny COCO subset (after setup/04_download_coco.sh)
#    direct    (BTPYOLOAITOD only; the direct run is disabled in V2)
#  V2 (BTPYOLOAITODV2, 24 Nov 2026):
#    aitod_c   AI-TOD, A1+A2 with C1 C2 C3 C4 D1 ON (replay, precise pseudo-
#              labels, old-class score protection, interpolation, stronger
#              base + teacher)                                     2 GPUs
#    dior_off  DIOR-IOD all OFF (joint, 10+10, 5+5+5+5)            2 GPUs
#    dior_on   DIOR-IOD A1+A2+C2+C3+D1 (what Jobs B and C run)     2 GPUs
#    dior_1gpu DIOR-IOD A1+A2+C2+C3+D1 on exactly ONE GPU (Job C)  1 GPU
#    v2        aitod_c, dior_off, dior_on (2 GPUs), ~1.5-3 h; then dior_1gpu
#              separately with one GPU
#    (DIOR modes need the DIOR split check PASSED: run/check_dior_split.sh)
#  Every V2 mode also tests the per-experiment lock (CPU, seconds).
#  Before the runs (once, CPU): all switches OFF must reproduce the v1
#  configs, and the B2 calibration is computed from the v1 importance files.
#
#  The GPUs may be shared with jobs that are already running, so the smoke
#  test keeps its footprint small: every process is capped at 16 GB of GPU
#  memory (SMOKE_HP['gpu_mem_gb'] in aitod/common.py), it uses only images
#  with few objects, and each step runs only a minute or two.
#  Runs the COMPLETE pipeline on a tiny subset of AI-TOD (~25 train images,
#  2 epochs per stage) for: joint training, 4+4 (2 stages) and 2+2+2+2
#  (4 stages, tests multi-step CAKD with a previous incremental model).
#  It also deliberately
#    * stops the 4+4 base training after epoch 1 and checks it RESUMES, and
#    * fakes a CUDA out-of-memory error in the 4+4 teacher training and
#      checks the automatic retry with a smaller per-GPU batch.
#  Ends with "SMOKE TEST PASSED" or "SMOKE TEST FAILED".
#  Use inside screen/tmux so a closed terminal does not stop it.
#  Options:  --continue   keep results of a previous smoke run and continue
#            (second argument, e.g.  bash run/smoke_test.sh on --continue)
# =====================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/smoke_test_$(date +%Y%m%d_%H%M%S).log"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "Set the GPU(s) first, e.g.:  export CUDA_VISIBLE_DEVICES=6,7"
    echo "(see: bash run/gpu_free.sh)"; exit 1
fi
if [ ! -f "$VENV_DIR/.btp_env_complete" ]; then
    echo "Environment not ready -> bash setup/01_create_env.sh"; exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
WHAT="${1:-all}"
CONT="${2:-}"
[ "$WHAT" = "--continue" ] && { WHAT=all; CONT=--continue; }
ALL_ON="stage_warmup,rfs,nwd,tiny_assign,aerial_vocab,p2_head,adaptive_pseudo,adaptive_iks,scale_kd"
COCO_ON="stage_warmup,adaptive_pseudo,adaptive_iks,scale_kd"
case "$WHAT" in
    off)      RUNS="smoke_off" ;;
    on)       RUNS="smoke_on" ;;
    all)      RUNS="smoke_off smoke_on" ;;
    coco_off) RUNS="smoke_coco_off" ;;
    coco_on)  RUNS="smoke_coco_on" ;;
    direct)   echo "The direct run is disabled in BTPYOLOAITODV2 (run/run_direct.sh)."; exit 1 ;;
    aitod_c)  RUNS="smoke_aitod_c" ;;
    dior_off) RUNS="smoke_dior_off" ;;
    dior_on)  RUNS="smoke_dior_on" ;;
    dior_1gpu) RUNS="smoke_dior_1gpu" ;;
    v2)       RUNS="smoke_aitod_c smoke_dior_off smoke_dior_on" ;;
    *) echo "usage: bash run/smoke_test.sh [off|on|all|coco_off|coco_on|aitod_c|dior_off|dior_on|dior_1gpu|v2] [--continue]"; exit 1 ;;
esac
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
if [ "$WHAT" = "dior_1gpu" ] && [ "$NGPU" -ne 1 ]; then
    echo "dior_1gpu tests the 1-GPU job: set exactly ONE GPU, e.g. export CUDA_VISIBLE_DEVICES=5"; exit 1
fi
if [[ "$WHAT" == dior* || "$WHAT" == v2 ]] && [ "$WHAT" != "dior_1gpu" ] && [ "$NGPU" -ne 2 ]; then
    echo "this mode tests the 2-GPU jobs: set exactly TWO GPUs, e.g. export CUDA_VISIBLE_DEVICES=6,7"; exit 1
fi
for R in $RUNS; do
    SMOKE_DIR="$PROJECT_ROOT/outputs/$R"
    if [ -d "$SMOKE_DIR" ] && [ "$CONT" != "--continue" ]; then
        OLD="$SMOKE_DIR.old_$(date +%Y%m%d_%H%M%S)"
        echo "Previous smoke results moved to $OLD"
        mv "$SMOKE_DIR" "$OLD"
    fi
done
SMOKE_DIR="$PROJECT_ROOT/outputs"
cd "$REPO_DIR"
{
  echo "== SMOKE TEST  $(date)  host=$(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total --format=csv
} 2>&1 | tee -a "$LOG"
MEMLOG="${LOG%.log}_mem.log"
bash "$PROJECT_ROOT/run/mem_monitor.sh" "$MEMLOG" 5 &
MON_PID=$!
echo "host-RAM monitor -> $MEMLOG" | tee -a "$LOG"
rc=0
case "$WHAT" in aitod_c|dior_off|dior_on|dior_1gpu|v2)
    echo "== V2 per-experiment lock (CPU)" | tee -a "$LOG"
    rm -rf "$PROJECT_ROOT/outputs/_lock_test"
    bash "$PROJECT_ROOT/run/runner_lock.sh" test-exp-lock "$PROJECT_ROOT/outputs/_lock_test/exp" 2>&1 | tail -n 1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1 ;;
esac
if [[ "$WHAT" != coco* ]]; then
    echo "== all switches OFF must reproduce the v1 configs (CPU)" | tee -a "$LOG"
    python -m aitod.check_v1_equivalence \
        --v1-run "$V1_PROJECT_ROOT/outputs/main" 2>&1 | tail -n 3 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
    CAL="$PROJECT_ROOT/outputs/_shared/iks_calibration_aitod.json"
    if [ ! -f "$CAL" ]; then
        echo "== B2 calibration from the v1 importance files (CPU, ~1 min)" | tee -a "$LOG"
        python -m aitod.calibrate_iks --v1-work "$V1_PROJECT_ROOT/outputs/main/work" \
            --out "$CAL" 2>&1 | tail -n 4 | tee -a "$LOG"
        [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
    fi
fi
for R in $RUNS; do
    case "$R" in
        smoke_off)      ARGS="--experiment aitod_baseline" ;;
        smoke_on)       ARGS="--experiment aitod_baseline --improve $ALL_ON" ;;
        smoke_coco_off) ARGS="--experiment coco_yoloiod_40_40" ;;
        smoke_coco_on)  ARGS="--experiment coco_yoloiod_40_40 --improve $COCO_ON" ;;
        smoke_aitod_c)  ARGS="--experiment aitod2_A1A2 --improve replay,precise_pseudo,old_score_protect,weight_interp,strong_base_teacher,full_base,teacher_bn_eval,aerial_flip" ;;
        smoke_dior_off) ARGS="--experiment dior_10_10_baseline" ;;
        smoke_dior_on|smoke_dior_1gpu) ARGS="--experiment dior_10_10_A1A2 --improve precise_pseudo,old_score_protect,strong_base_teacher,full_base,teacher_bn_eval,aerial_flip" ;;
    esac
    echo "== smoke run $R ($ARGS)" | tee -a "$LOG"
    # shellcheck disable=SC2086
    python -m aitod.pipeline --smoke --run-name "$R" $ARGS 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
done
if [ "$WHAT" = "direct" ]; then
    echo "== smoke test of the direct run" | tee -a "$LOG"
    bash "$PROJECT_ROOT/run/smoke_direct.sh" "$LOG" "$CONT" || rc=1
fi
kill "$MON_PID" 2>/dev/null
echo | tee -a "$LOG"
if [ "$rc" -ne 0 ]; then
  {
    echo "----- diagnostics after failure -----"
    echo "-- host RAM now:"; free -g
    echo "-- host RAM during the last minute (from $MEMLOG):"; tail -n 14 "$MEMLOG"
    echo "-- peak 'my python RSS' during the run:"
    awk -F'py ' 'BEGIN {m=-1} NF>1 {split($2,a," "); if (a[1]+0 > m) {m=a[1]+0; l=$0}} END {print "   " m " GiB  at: " l}' "$MEMLOG"
    cg="/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null)/memory.events"
    [ -r "$cg" ] && { echo "-- cgroup memory.events:"; cat "$cg"; }
    echo "-- kernel messages about killed processes (may be not permitted):"
    dmesg -T 2>&1 | grep -iE "killed process|out of memory|oom" | tail -n 10
    echo "-------------------------------------"
  } 2>&1 | tee -a "$LOG"
fi
if [ "$rc" -eq 0 ]; then
    cat <<EOF | tee -a "$LOG"
=====================================================================
 SMOKE TEST PASSED ($WHAT)
EOF
    if [ "$WHAT" = "direct" ]; then
        cat <<EOF | tee -a "$LOG"
 The direct run works: refused a second run, stopped on low GPU memory,
 handed over to the sbatch job, stopped on Ctrl+C, continued to the end.
 While the sbatch job waits, you can use (inside screen):
     export CUDA_VISIBLE_DEVICES=<2 GPUs, >= 45 GB free each>
     cd $PROJECT_ROOT && bash run/run_direct.sh aitod_ablations
 (the numbers of the smoke run are meaningless: tiny data, 2 epochs)
 Log: $LOG
=====================================================================
EOF
    else
        cat <<EOF | tee -a "$LOG"
 Everything ran on GPU end to end (data, CPR, base/teacher/incremental
 training, resume after interruption, OOM retry, evaluation, summary).
 V2: when ALL V2 smoke tests have passed (v2 on 2 GPUs AND dior_1gpu on
 1 GPU), submit in this order (docs/DGX_RUN_GUIDE.md section 6):
     cd $PROJECT_ROOT && bash run/submit.sh dior_jobB    # 2 GPUs, first
     cd $PROJECT_ROOT && bash run/submit.sh aitod_jobA   # 2 GPUs
     cd $PROJECT_ROOT && bash run/submit.sh dior_jobC    # 1 GPU
 (BTPYOLOAITOD's group aitod_ablations is not part of V2's plan)
 (the numbers of the smoke run are meaningless: tiny data, 2 epochs)
 Log: $LOG
=====================================================================
EOF
    fi
else
    NEXT="DO NOT SUBMIT."
    [ "$WHAT" = "direct" ] && NEXT="DO NOT USE run/run_direct.sh (the sbatch job is not affected)."
    cat <<EOF | tee -a "$LOG"
=====================================================================
 SMOKE TEST FAILED (exit code $rc)  ->  $NEXT
 Send this log for fixing:  $LOG
 (step logs: $SMOKE_DIR/smoke_*/step_logs/)
=====================================================================
EOF
fi
exit "$rc"
