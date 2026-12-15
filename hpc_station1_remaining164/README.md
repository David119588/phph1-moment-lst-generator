# Remaining 164 station-1 queues

This bundle freezes exactly the pending cases from the stopped 2,000-queue
experiment (1,836 completed locally). Each independent Slurm job requests one
exclusive node and calculates one pending queue. Slurm determines how many
jobs can actually run together; exclusivity depends on cluster policy.

The generator is byte-for-byte unchanged (checksum in manifest.json):
MAPMAP1, float64 moments, original MEFromMoments, K=1,3,...,21,
200 Laplace points on [0,20], rho in [0.3,0.95]. No Pade, precision changes,
or adaptive-order recovery. Frozen PH pools and the original plan rows are
used rather than regenerating inputs. The result is not promised bitwise
identical across operating systems or numerical-library versions.

Four pending cases use the existing task_10/task_11 pools. The other 160
cases belong to tasks that had not started locally: their pools were
materialized with the unchanged original sampler and the assigned original
seeds before packaging. They are now frozen too. The original experiment
directories and its 1,836 completed cases were not changed.

On the cluster, with the existing Python/BuTools environment activated:

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
cd hpc_station1_remaining164
# Adjust BUTOOLS_PATH/PYTHON_BIN if the cluster environment uses other paths.
export BUTOOLS_PATH=/scratch200/davidfine/butools2/Python
bash submit.sh
```

Python 3.10 or newer is required. requirements.txt records the numerical
package versions used locally; install them only into a suitable virtual
environment, not into a shared cluster environment. BuTools must already be
available at BUTOOLS_PATH. Pickled NumPy 2 arrays require a compatible NumPy
installation. Preflight imports alone do not prove identical BLAS behavior.

Before submitting, check that the partition in run.sbatch allows exclusive
nodes with the requested CPU, memory and wall-time allocation. No node names
are hard-coded. This is 164 separate jobs, not a job array.

The preflight extracts and checks the frozen inputs and checks Python imports.
Results go to results/queue_NNNN/, with the original example ID inside each
file. Never mix directories blindly with the local completed-case outputs;
manifest.json maps every result to its original group/task/example.

submitted_jobs.tsv records index and Slurm job ID. The submission script
refuses a second invocation if this file exists, to avoid duplicate jobs.
If submission stops midway, use this ledger to identify unsubmitted indices.
An individual job can be safely retried using its original index (0..163):

```bash
export STATION1_BUNDLE="$PWD"
sbatch --export=ALL,MANUAL_JOB_INDEX=0 --output="$PWD/logs/retry_%j.out" \
  --error="$PWD/logs/retry_%j.err" run.sbatch
squeue -u "$USER"
```

Existing completed result files are resumed; an OS file lock blocks two jobs
from writing the same queue simultaneously. The local completed outputs
and old experiment scripts are not modified.
