# Frozen local 1,836 queues on HPC

## Separate three-moment extension experiment

three_moment_extension.py implements high-precision APH construction following
the two Bobbio/Horvath/Telek structures used by BuTools APHFrom3Moments. This is
NOT the original MEFromMoments/Appie algorithm. Only three moments are accepted
by the fitting API. Phase count can grow to 100; input moments are never clamped
to feasibility bounds. Polynomial seeds use float64, then roots/parameters are
refined at 80 and 120 digits and certified against original moments with Arb.
The first feasible representation is selected without a reference curve.
It never changes the existing fits or figures.

After merged_2000_l2 exists, run the separate failed-K3 audit on all HPC inputs:

```bash
sbatch --export=ALL k3_extension.sbatch
```

Uses existing PYTHON_BIN/module as above. Output k3_extension_audit.tar.gz
contains every model, status, precision check, L2 and paired comparison table.
Only original K3 failures are selected. The saved analytic LST is used AFTER
model selection for error measurement. No higher moments or Pade are used.
Missing inputs fail the full-cohort job explicitly; all cases remain logged.
Successful matching does not guarantee a small LST error. Do not combine the
new method with old fixed-cohort plots without disclosing the method change.

## Final merge and figures on SLURM

After both cohorts have finished, from this directory:

```bash
module load python/python-3.11_torch-2.2.2
export PYTHON_BIN=/scratch200/davidfine/phph1_hpc_env/bin/python
sbatch --export=ALL merge_plot.sbatch
```

This reuses all saved local1836 fits and high-precision inputs. The 164-case
bundle has exported moments but no matching adaptive fits, so the job computes
only those missing small reconstructions, using the identical run_pipeline
function. It does not solve any queue again or change the numerical method.
Completed 164 fits are cached for restart. Run only one merge job at a time.
The job checks 1836+164 unique identities, all 11 K rows, grids, moment precision
and residuals. Missing local1836 outputs cause a visible failure, not omission.

Output: merged_2000_l2.tar.gz (CSV tables, provenance report and four PNG/PDF
figures). No titles are placed on the figures. All plotted K points use the
same complete cohort; the report lists its IDs. Counts at each K and all failed
fits are retained separately. If no case passes all K, no figure is produced.
Zero errors are omitted only from logarithmic rendering, never from tables.
The normalized variable is T1/E[T1]; the reference remains float64 analytic.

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
