#!/bin/bash
set -euo pipefail
module load python/python-3.11_torch-2.2.2
export BUTOOLS_PATH=/scratch200/davidfine/butools2/Python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/scratch200/davidfine/phph1_hpc_env/bin/python -u \
  generate_unique_campaign.py worker --root "$CAMPAIGN_DIR"
