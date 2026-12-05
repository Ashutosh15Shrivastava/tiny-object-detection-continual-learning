#!/usr/bin/env bash
# Show GPU usage and the GPUs with the most free memory.
#   bash run/gpu_free.sh
# The smoke test needs at most 16 GB per GPU, so a GPU that is busy with
# another job is fine as long as it has more than ~20 GB free.
# A direct run (run/run_direct.sh) needs 2 GPUs with at least 45 GB free each
# (the direct-run smoke test: 29 GB). Free memory decides whether a run fits;
# "busy" (utilisation) decides how fast it runs on a shared GPU.
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
    --format=csv
echo
echo "GPUs with more than 20 GB free memory (most free first):"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits | \
    awk -F', ' '{free = $3 - $2; if (free > 20480) printf "%d %s %d %s\n", free, $1, $2, $4}' | \
    sort -rn | \
    awk '{printf "  GPU %s  (%d GB free, %s%% busy)\n", $2, $1/1024, $4; if (n < 2) ids = ids (ids ? "," : "") $2; n++}
         END {if (ids) print "\nexample:  export CUDA_VISIBLE_DEVICES=" ids;
              else print "  none right now - try again later"}'
echo
echo "For a direct run (2 GPUs, >= 45 GB free each, least busy first):"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits | \
    awk -F', ' '{free = $3 - $2; if (free >= 46080) printf "%s %d %s\n", $4, free, $1}' | \
    sort -n | \
    awk '{printf "  GPU %s  (%d GB free, %s%% busy)\n", $3, $2/1024, $1; if (n < 2) ids = ids (ids ? "," : "") $3; n++}
         END {if (n >= 2) print "\nexample:  export CUDA_VISIBLE_DEVICES=" ids "   then  bash run/run_direct.sh aitod_ablations";
              else print "  fewer than 2 such GPUs right now - try again later"}'
echo
echo "GPUs held by running Slurm jobs (IDX = GPU number):"
scontrol show job -d 2>/dev/null | awk '
    match($0, /JobId=[0-9]+/) {job = substr($0, RSTART + 6, RLENGTH - 6)}
    match($0, /IDX:[0-9,-]+/) {print "  job " job ": GPU " substr($0, RSTART + 4, RLENGTH - 4)}' || true
