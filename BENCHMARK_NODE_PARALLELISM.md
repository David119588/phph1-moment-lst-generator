# Isolated node parallelism pilot

This adds only new files. Production generator, campaign controller and shared
store remain unchanged; existing campaign algorithm hashes remain valid. Do not
cancel, restart, or reconfigure the 200,000-sample run for this pilot.

## Submit

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
sbatch benchmark_node_parallelism.sbatch
```

One exclusive node, eight allocated CPU cores and all node memory are requested
for up to two hours. The benchmark compares 1, 2, 4 and 8 worker processes in
randomized order, twice, on the SAME node. Each configuration processes exactly
the same 12 slot IDs drawn reproducibly across the production target, with the
same production master seed and retry seeds. No PH sizes, families, SCV bands,
service mean range, moment solver or precision are changed. BLAS/OpenMP remain
one thread per worker. Each worker pool reuses Python processes across samples.

The production campaign config is read only. Benchmark datasets, receipts, locks
and logs live in /scratch200/davidfine/phph1_benchmark_JOBID, never production.
These repeated benchmark samples must NOT be merged into training datasets.
The pilot uses one extra node and can temporarily compete with production jobs
for cluster resources. Node availability and queue waiting are not part of the
timed throughput; this pilot measures processing throughput after allocation.

## Results

```bash
squeue -u "$USER" -n phph1_bench
tail -n 20 benchmark_node_JOBID.out
cat /scratch200/davidfine/phph1_benchmark_JOBID/report.json
```

Use the actual submitted job number in place of JOBID. summary.csv records
wall seconds, successfully saved samples/hour, failures, peak sampled summed RSS
and numerical comparison with the one-process baseline. Timings include process
pool startup, imports, generation and saving; one-off empty-index bootstrap is
excluded. Per-sample times/logs remain available. RSS samples include parent plus
workers every 0.25 s; shared pages may be overcounted and short peaks missed.
It is an approximate memory diagnostic, not a guaranteed upper bound or Slurm
memory accounting. Confirm headroom before larger production concurrency.

A configuration is eligible only if every sample succeeds in BOTH repeats,
the retry attempt is the same, and all stored input/output log moments agree
with baseline (rtol=1e-10, atol=1e-12). Exact signature equality is also reported.
report.json selects the largest median successful samples/hour among eligible
configurations; it does not change production. If the baseline or any comparison
fails, inspect individual task logs; never silently count failures as speedup.

This is a small pilot, not a proof that the same speedup holds across 200,000
samples or other node hardware. Only counts 1/2/4/8 are compared, not all possible
settings. If results are close/noisy, or memory use is high, run a larger pilot
before choosing. The 2-hour limit or OOM may interrupt the pilot; tasks.json and
runs.json preserve partial observations but no final recommendation is published.
No result has been measured on SLURM until the user submits this job.
