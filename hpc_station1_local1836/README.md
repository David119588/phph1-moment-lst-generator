# Frozen local 1,836 queues on HPC

The frozen PH pools and original plan rows define exactly the 1,836 queues
completed locally. They exclude all 164 original HPC queues. No new queues
are sampled. Outputs are separate from every previous experiment.

Each job requests one exclusive node and:
1. Runs the byte-identical original float64 generator on ONE frozen plan row.
2. Extracts moments at >=270 certified bits conditional on the saved matrix.
3. Reconstructs the LST with Appie/MEFromMoments at 80/120 decimal digits.
4. If needed, uses a smaller valid Appie order ONLY after verifying ALL K
   requested moments with relative error <=1e-8. No Pade or replacements.

The reference is the analytic float64 queue solution, not a simulation.
The normalized time is T/E[T], with 200 points on [0,20], K=1,3,...,21.
Matching counts and grid checks are not a proof of global density positivity.
Numerics.py freezes the tested original recurrence and evaluation functions;
build_bundle.py mechanically extracts their ASTs without numerical edits.

The existing hpc_station1_remaining164 directory in this Git checkout is a
required code dependency. Do not copy this directory alone to another repo.
Requires the existing Python >=3.10 environment, numpy/pandas/scipy/matplotlib/
tqdm/BuTools plus mpmath and python-flint. Do not install in a shared environment.

Allow roughly 50 GiB for newly computed PKLs (plus other outputs and free
space). The small frozen archive does not contain those generated matrices.
Do not assume filesystem free space equals the user's available quota.

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
module load python/python-3.11_torch-2.2.2
export PYTHON_BIN=/scratch200/davidfine/phph1_hpc_env/bin/python
"$PYTHON_BIN" -m pip install mpmath python-flint
cd hpc_station1_local1836
bash submit.sh 0 5
```

Default submission is a FIVE-JOB PILOT, not the whole batch. Check its logs,
completed result JSON files and sacct exit codes first. Then submit the rest:

```bash
bash submit.sh 5 1831
```

The ledger blocks duplicate index submissions and is safe to resume after a
partial submission. A failed job must be explicitly retried using sbatch and
its same MANUAL_JOB_INDEX; retry does not replace its frozen inputs. Allocation
limits, partition policy, memory and walltime must be checked on the cluster.

After all jobs finish, including any retained reconstruction failures:

```bash
"$PYTHON_BIN" run_pipeline.py --pack
```

Download station1_local1836_precision_results.tar.gz and combine it with the
separate 164-case high-precision archive locally, verifying the disjoint cohort.
Packing checks all indices and K rows; it does NOT require every reconstruction
to pass. Final plots must use a fixed successful cohort and disclose failures.

## Standalone job limit reached

If TAU rejects further standalone jobs at its 1,000-job limit, do not cancel
existing jobs or erase the ledger. Submit only unrecorded cases as an array:

```bash
"$PYTHON_BIN" submit_remaining_array.py --dry-run
"$PYTHON_BIN" submit_remaining_array.py --concurrency 25
```

The same per-task one-node/exclusive/CPU/memory/walltime requests apply.
An immutable index map starts the array at task zero, independent of original
queue indices. Array IDs are appended to the same submitted_jobs.tsv ledger,
so the previous status commands still address the recorded tasks. Submission
receipts repair an interrupted ledger update without resubmitting the array.
Site limits still apply to arrays; the script does not bypass scheduler policy.
