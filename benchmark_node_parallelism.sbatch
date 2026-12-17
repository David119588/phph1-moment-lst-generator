#!/bin/bash
#SBATCH --job-name=phph1_bench
#SBATCH --partition=power-general-shared-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=benchmark_node_%j.out
#SBATCH --error=benchmark_node_%j.err

set -euo pipefail
cd /scratch200/davidfine/phph1
module load python/python-3.11_torch-2.2.2
export BUTOOLS_PATH=/scratch200/davidfine/butools2/Python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/scratch200/davidfine/phph1_hpc_env/bin/python -u benchmark_node_parallelism.py \
  --source-campaign /scratch200/davidfine/phph1_unique_200000_v1 \
  --output "/scratch200/davidfine/phph1_benchmark_${SLURM_JOB_ID}" \
  --samples 12 --repeats 2 --processes 1 2 4 8
