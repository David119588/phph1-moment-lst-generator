#!/bin/bash
#SBATCH --job-name=ph1_k3extension
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=k3extension_%j.out
#SBATCH --error=k3extension_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"${PYTHON_BIN:?Set PYTHON_BIN}" -u test_failed_k3_extension.py --require-all
