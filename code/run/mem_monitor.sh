#!/usr/bin/env bash
# Host-RAM monitor (diagnostics only; does not change training).
#   bash run/mem_monitor.sh <out_file> [interval_s]
# Every <interval_s> seconds appends one line:
#   time | node RAM used/total/available (GiB) | swap used | total RSS of my
#   python processes | the 3 largest of them (pid:RSS GiB)
# Stops by itself when the parent script ends (or with kill).
OUT="${1:?usage: mem_monitor.sh <out_file> [interval_s]}"
IV="${2:-5}"
PARENT=$PPID
{
  echo "== host RAM monitor  $(date)  host=$(hostname)  user=$(id -un)"
  echo "-- limits (ulimit -a):"; ulimit -a
  echo "-- my cgroup: $(cat /proc/self/cgroup 2>/dev/null | tr '\n' ' ')"
  for f in memory.max memory.high memory.events; do
      p="/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null)/$f"
      [ -r "$p" ] && echo "-- $f: $(tr '\n' ' ' < "$p")"
  done
  echo "-- columns: time | RAM used/total avail GiB | swap used GiB | my python RSS GiB (n procs) | top 3 pid:GiB"
} >> "$OUT" 2>&1
while kill -0 "$PARENT" 2>/dev/null; do
    mem=$(free -g | awk '/^Mem:/{printf "%s/%s avail %s", $3, $2, $7} /^Swap:/{printf " | swap %s", $3}')
    py=$(ps -u "$(id -u)" -o pid=,rss=,comm= 2>/dev/null | awk '$3 ~ /python/ {s+=$2; n++} END {printf "%.1f (%d)", s/1048576, n}')
    top=$(ps -u "$(id -u)" -o pid=,rss=,comm= --sort=-rss 2>/dev/null | awk '$3 ~ /python/ && n<3 {printf "%s:%.1f ", $1, $2/1048576; n++}')
    echo "$(date +%H:%M:%S) | $mem | py $py | $top" >> "$OUT"
    sleep "$IV"
done
