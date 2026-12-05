#!/usr/bin/env bash
# Submit experiments as ONE Slurm job. The job runs them one after another,
# so there is no queue wait between experiments.
#   bash run/submit.sh <experiment or group> [more ...] [extra sbatch options]
#   e.g. bash run/submit.sh aitod_ablations      (group: baseline + all
#                                                 ablations, in one job)
#        bash run/submit.sh aitod_baseline       (one experiment)
#        bash run/submit.sh aitod_A3_nwd aitod_B3_scale_kd   (a custom list)
#   bash run/experiments.sh                      (list of experiments/groups)
# Extra sbatch options start with '-' and come after the names.
# The log files are logs/yoloaitod-<name>-<jobid>.out / .err.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config.env"
NAMES=()
while [ $# -gt 0 ] && [[ "$1" != -* ]]; do NAMES+=("$1"); shift; done
if [ ${#NAMES[@]} -eq 0 ]; then
    echo "usage: bash run/submit.sh <experiment or group> [more ...] [sbatch options]"
    echo "       (list: bash run/experiments.sh)"
    exit 1
fi
cd "$REPO_DIR"
# expand groups, check every name, print the run order
# V2: every experiment has a fixed GPU count (EXPERIMENTS[...]['gpus'],
# default 2); all experiments of one job must have the same count, and the
# job asks Slurm for exactly that many GPUs (1-GPU job: half the CPUs/RAM)
LIST=$(python3 -B -c "
import sys
from aitod.common import expand_experiments, get_experiment, experiment_gpus
names = expand_experiments(sys.argv[1:])
g = sorted({experiment_gpus(n) for n in names})
for n in names:
    get_experiment(n)
if len(g) != 1:
    sys.exit('these experiments need different GPU counts ' + str(
        {n: experiment_gpus(n) for n in names}) + ': submit them as separate jobs')
print(g[0], ' '.join(names))" "${NAMES[@]}")
read -r NGPU LIST <<< "$LIST"
read -r -a EXPS <<< "$LIST"
if [ "$NGPU" = "1" ]; then
    RES=(--gres=gpu:1 --cpus-per-task=16 --mem=64G)
else
    RES=(--gres=gpu:"$NGPU")
fi
if [ ${#NAMES[@]} -eq 1 ]; then
    JOBNAME="yoloaitod-${NAMES[0]}"
else
    JOBNAME="yoloaitod-${EXPS[0]}-plus$(( ${#EXPS[@]} - 1 ))"
fi
echo "One job on $NGPU GPU(s), ${#EXPS[@]} experiment(s), run in this order:"
i=1; for e in "${EXPS[@]}"; do echo "  $i. $e"; i=$((i + 1)); done
mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"
sbatch -J "$JOBNAME" "${RES[@]}" "$@" run/run_all.sbatch "${EXPS[@]}"
echo "submitted as job name $JOBNAME."
echo "Progress: bash run/status.sh ${NAMES[0]}   Queue: squeue -u \$USER"
