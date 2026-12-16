#!/bin/bash
#SBATCH --job-name=ph1_full_hp
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
set -euo pipefail
cd "${STATION1_BUNDLE:?Set STATION1_BUNDLE}"
export BUTOOLS_PATH="${BUTOOLS_PATH:-/scratch200/davidfine/butools2/Python}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLBACKEND=Agg
"${PYTHON_BIN:?Set PYTHON_BIN}" -u run_pipeline.py --index "${MANUAL_JOB_INDEX:?Set MANUAL_JOB_INDEX}"
