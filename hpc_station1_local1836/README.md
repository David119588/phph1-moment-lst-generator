# Frozen local 1,836 queues on HPC

## Full 2000-case Erlang extension through K=21 (separate experiment)

```bash
module load python/python-3.11_torch-2.2.2
export PYTHON_BIN=/scratch200/davidfine/phph1_hpc_env/bin/python
"$PYTHON_BIN" submit_erlang_all2000.py
```

Validates all original 1836+164 inputs and submits TWO arrays of 1000 tasks,
each limited to 25 concurrent tasks (50 total, subject to site limits).
Every task processes one queue at all K=1,3,...,21, using only its first K
moments in the Erlang extension. No old Appie fits, lower-K fallback or Pade
are used. Queue solutions and moment extraction are NOT recomputed.
Each queue task requests one exclusive whole node and all node memory
(--nodes=1 --exclusive --mem=0), subject to partition policy. The numeric
process remains single-threaded; this reservation does not itself speed up
the algorithm and may increase queue wait time. Up to 50 such nodes can be
requested concurrently. The lightweight merge job still uses shared resources.
Source hashes and algorithm hashes prevent accidental reuse across versions.
Repeat submission reads a receipt and does not duplicate recorded arrays.
Failed numerical fits are retained, never replaced or silently omitted.

A dependent merge job runs after both arrays terminate (including failures).
It requires all 2000 outputs, then generates mean/max L2 in linear/log scales,
PNG/PDF, without titles. Every K uses the same all-K-successful cohort; if all
2000 succeed, all are plotted. Otherwise report.json explicitly lists the
successful cohort and failure counts remain in fits_all_2000.csv.
Missing task outputs cause visible failure, not a partial-data graph.
The old graphs/results are untouched; paired existing-error CSV uses matched
queue IDs and K values. New method curves must be labeled separately.

Download erlang_all2000_k21.tar.gz after the dependent merge COMPLETES.
It includes all fitted mixture models and provenance, four figures, tables,
and report. Logs: erlang_all2000_k21/logs. Submission IDs are in
erlang_all2000_k21/submission.json. Preview validation without submission:
`"$PYTHON_BIN" submit_erlang_all2000.py --dry-run`.

If task jobs fail operationally, diagnose logs and rerun only the affected
queue IDs using erlang_all2000.py --queue ID inside an appropriate batch job.
Do not erase the receipt or submit duplicate arrays. Retry only the merge
with `sbatch --export=ALL erlang_all2000_merge.sbatch` after repairs.

## Separate K=5,7,9 common-order Erlang mixture experiment

erlang_moment_extension.py accepts an odd list of K moments (up to 21).
It implements a positive common-order Erlang mixture construction related to
Johnson and Taaffe (1989), DOI 10.1080/15326348908807131, with Gaussian quadrature
on the latent moment sequence. For shape n, the latent j-th moment is the
normalized input moment divided by (n)_j/n^j. Cholesky/eigsy produce positive
nodes and weights. The first feasible n in 1,2,4,...,65536 is selected solely
from the K moments. All input moments are checked, never moved to bounds.
This is a DIFFERENT reconstruction method from Appie and from the special
three-moment APH extension. It uses neither Pade nor reference-LST selection.

Construction at 80/120 decimal digits must agree on the 200-point LST grid
within 1e-12. Independent Arb verification requires every moment residual
<=1e-8, and weights/rates are positive. The PH density is globally nonnegative
by its positive Erlang mixture construction, not merely a density grid check.
Shape*branches is the formal PH state count. These counts can be large;
no dense PH matrices are allocated. The finite shape limit is NOT a guarantee
of success for arbitrary moment sequences.

After the original merged_2000_l2 exists, run a separate full failure audit:

```bash
sbatch --export=ALL k579_extension.sbatch
```

Output k579_extension_audit.tar.gz contains fitted models, all failure statuses,
per-K counts/L2 and paired comparisons on identical queue IDs. Only the saved
K=5,7,9 failures are selected; no existing fits or figures are overwritten.
Missing input cases fail the full-cohort audit visibly. No queue is solved again.
The original LST is used only AFTER model selection. Different recovered
cohorts at each K must not be presented as a fixed-cohort convergence curve.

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
