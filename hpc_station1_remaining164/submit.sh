#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export STATION1_BUNDLE="$PWD"
export BUTOOLS_PATH="${BUTOOLS_PATH:-/scratch200/davidfine/butools2/Python}"
"${PYTHON_BIN:-python}" run_queue.py --prepare
mkdir -p logs
if [[ -e submitted_jobs.tsv ]]; then
    echo 'A submission ledger already exists. Inspect it before submitting again.' >&2
    exit 1
fi
(set -o noclobber; : > submitted_jobs.tsv)
for index in $(seq 0 163); do
    job=$(sbatch --parsable --export="ALL,MANUAL_JOB_INDEX=$index" \
        --output="$PWD/logs/queue_${index}_%j.out" \
        --error="$PWD/logs/queue_${index}_%j.err" run.sbatch)
    printf '%s\t%s\n' "$index" "$job" | tee -a submitted_jobs.tsv
    sleep 0.2
done
