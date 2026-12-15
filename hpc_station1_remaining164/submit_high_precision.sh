#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export STATION1_BUNDLE="$PWD"
: "${PYTHON_BIN:?Activate the Python environment and set PYTHON_BIN}"
"$PYTHON_BIN" -c 'import numpy; from flint import arb_mat; print("Export dependencies OK")'
mkdir -p logs
(set -o noclobber; : > submitted_high_precision.tsv)
for index in $(seq 0 163); do
    job=$(sbatch --parsable --export="ALL,MANUAL_JOB_INDEX=$index" \
      --output="$PWD/logs/hp_${index}_%j.out" --error="$PWD/logs/hp_${index}_%j.err" export_high_precision.sbatch)
    printf '%s\t%s\n' "$index" "$job" | tee -a submitted_high_precision.tsv
    sleep 0.2
done
