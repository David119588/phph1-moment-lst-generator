# Ordinary job loop, 1,000 slots per JOB

This workflow replaces one-job-per-sample scheduling at the user's request.
It uses ordinary sbatch calls separated by one second, passing MANUAL_JOB_INDEX,
as in the supplied shell loop. Each JOB now computes up to 1,000 samples serially
on one exclusive node. It is NOT a separate node allocation for each sample.
Python and the PH generator are imported once per JOB, not once per sample.
The total target remains 200,000 INCLUDING the preserved old samples, not
200,000 additional samples. There are at most 200 standalone jobs, fewer when
whole batches already exist, rather than the image's 1,000x1,000 attempts.

## Stop and preserve

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
module load python/python-3.11_torch-2.2.2
PY=/scratch200/davidfine/phph1_hpc_env/bin/python
"$PY" -u batched_campaign.py stop \
  --root /scratch200/davidfine/phph1_unique_200000_v1
```

The command verifies the controller owner/host/command/root, stops that
controller, identifies only phph1_200k arrays whose StdOut matches this campaign,
cancels those arrays and waits for them to leave squeue. It never cancels the
benchmark or other campaigns and never removes PKLs. Up to 180 seconds are
allowed for completing tasks. A failure means stop and inspect, not proceed.
Data published atomically before cancellation are retained. Incomplete temporary
files, old slot locks and the possibly stale old index are never reused/deleted.

## Submit ordinary JOBs

Only after stop succeeds:

```bash
nohup "$PY" -u batched_campaign.py submit \
  --existing-root /scratch200/davidfine/phph1_unique_200000_v1 \
  --root /scratch200/davidfine/phph1_batched_200000_v1 \
  > campaign_200000_batched.log 2>&1 < /dev/null &
tail -f campaign_200000_batched.log
```

This is a finite submission loop, not a continuously running scheduler. It
prints every JOB number and journals it. No fixed global concurrency cap is
imposed by the loop; site resource/priority limits determine how many of up to
200 jobs run together. All requested nodes are exclusive; each process remains
single-threaded. Submission does not guarantee better throughput: measure it.

The new campaign has a fresh OS-entropy master seed, deterministic distinct
per-slot/per-attempt seed streams and unchanged original PH sampling, ranges,
fallback, solver and log-moment format. An identical complete numeric sample
is rejected and retried, not merely renamed. Accepted retries condition on
success/uniqueness, as in the earlier unique-sample campaign. Numerical near
duplicates are not exact duplicates. No historical local-six exclusion is used.

Existing files are read-only in phph1_unique_200000_v1/data. New-only PKLs go in
phph1_batched_200000_v1/data. Slots already present in either tree are validated
and skipped; remaining IDs fill the union up to 200,000. On the first compute
JOB, a NEW shared content index scans both trees while others wait. This avoids
using the old writer lock after cancellation. Do not restart old controllers or
modify either data tree while new jobs are writing. Shared filesystem atomic
mkdir/rename support is required, as for the original content store.

Each slot gets up to 30 attempts; exhausted slots are recorded and the job exits
nonzero after working through its other slots. After all jobs finish, rerunning
submit skips successful slots/active jobs and retries missing batches, at most
three submissions per batch. Do not claim completion until final verification
reads the entire union successfully. Interrupted JOBs can leave batch/slot/index
locks: verify no live owner before recovery; never remove a live lock. No script
silently steals locks, overwrites old samples or promises solver success.

## Monitor

```bash
squeue -u "$USER" -n phph1_batch200k -o "%.20i %.12T %.12M %N %R"
find /scratch200/davidfine/phph1_unique_200000_v1/data /scratch200/davidfine/phph1_batched_200000_v1/data -maxdepth 1 -type f -name '*.pkl' | wc -l
```

## Final verification on a compute node

```bash
sbatch --partition=power-general-shared-pool --cpus-per-task=1 --mem=2G \
  --time=02:00:00 --output=verify_batched_%j.out \
  --wrap='module load python/python-3.11_torch-2.2.2 && cd /scratch200/davidfine/phph1 && /scratch200/davidfine/phph1_hpc_env/bin/python batched_campaign.py verify --root /scratch200/davidfine/phph1_batched_200000_v1'
```

Verification requires one file per ID and distinct finite numeric content
throughout all 200,000 slots. After verification, download the new data tree and
keep both server datasets until the local union is verified. Do not download or
merge the benchmark output. Local historical-six deduplication remains separate.
