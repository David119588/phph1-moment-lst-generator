#!/bin/bash
#SBATCH --job-name=ph1_merge2000
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=merge2000_%j.out
#SBATCH --error=merge2000_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLBACKEND=Agg
"${PYTHON_BIN:?Set PYTHON_BIN to the project virtual environment}" -u merge_plot_2000.py
