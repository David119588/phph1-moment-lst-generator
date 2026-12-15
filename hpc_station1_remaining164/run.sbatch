#!/bin/bash
#SBATCH --job-name=ph1_remaining
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --mem=16G
#SBATCH --time=24:00:00

set -euo pipefail
cd "${STATION1_BUNDLE:?Set STATION1_BUNDLE to the absolute bundle directory}"
: "${MANUAL_JOB_INDEX:?Set MANUAL_JOB_INDEX}"
export BUTOOLS_PATH="${BUTOOLS_PATH:-/scratch200/davidfine/butools2/Python}"
echo "Job ${SLURM_JOB_ID}; host $(hostname); frozen queue index ${MANUAL_JOB_INDEX}"
"${PYTHON_BIN:-python}" -u run_queue.py --index "$MANUAL_JOB_INDEX"
