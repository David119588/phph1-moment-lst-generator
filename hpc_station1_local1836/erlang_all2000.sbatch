#!/bin/bash
#SBATCH --job-name=ph1_erlang_k21
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
index=$((ERLANG_OFFSET + SLURM_ARRAY_TASK_ID))
"${PYTHON_BIN:?Set PYTHON_BIN}" -u erlang_all2000.py --queue "$index"
