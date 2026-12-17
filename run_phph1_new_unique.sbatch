#!/bin/bash
#SBATCH --job-name=phph1_new_unique
#SBATCH --partition=power-general-shared-pool
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=phph1_new_unique_%A_%a.out
#SBATCH --error=phph1_new_unique_%A_%a.err

set -euo pipefail
cd /scratch200/davidfine/phph1
module load python/python-3.11_torch-2.2.2
export BUTOOLS_PATH=/scratch200/davidfine/butools2/Python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REFERENCE="${REFERENCE:-/scratch200/davidfine/local_six_content_reference.json.gz}"
test -s "$REFERENCE"
/scratch200/davidfine/phph1_hpc_env/bin/python -u generate_phph1_sojourn_moments.py \
  --output-dir /scratch200/davidfine/phph1_new_unique_v1 \
  --dedup-reference "$REFERENCE" \
  --num-examples "${NUM_EXAMPLES:-1000}" \
  --job-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --resume 1 --random-service-mean 1 \
  --service-mean-min 0.3 --service-mean-max 0.99 --payload-format tuple
