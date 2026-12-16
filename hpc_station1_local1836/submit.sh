#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export STATION1_BUNDLE="$PWD"
export BUTOOLS_PATH="${BUTOOLS_PATH:-/scratch200/davidfine/butools2/Python}"
: "${PYTHON_BIN:?Set PYTHON_BIN to the activated environment}"
start=${1:-0}
count=${2:-5}
[[ "$start" =~ ^[0-9]+$ && "$count" =~ ^[0-9]+$ ]] || exit 1
(( start>=0 && count>0 && start+count<=1836 )) || exit 1
exec 9>.submission.lock
flock -n 9 || { echo 'Another submission is active'; exit 1; }
"$PYTHON_BIN" run_pipeline.py --prepare
mkdir -p logs
touch submitted_jobs.tsv
for ((index=start;index<start+count;index++)); do
    if awk -F '\t' -v i="$index" '$1==i {found=1} END {exit !found}' submitted_jobs.tsv; then
        echo "Already submitted index $index; skipped"
        continue
    fi
    job=$(sbatch --parsable --export="ALL,MANUAL_JOB_INDEX=$index" \
      --output="$PWD/logs/queue_${index}_%j.out" --error="$PWD/logs/queue_${index}_%j.err" run.sbatch)
    printf '%s\t%s\n' "$index" "$job" | tee -a submitted_jobs.tsv
    sleep 0.2
done
