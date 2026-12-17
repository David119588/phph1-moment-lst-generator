# 200,000 unique new samples

This campaign targets 200,000 successfully stored, exact-content-unique samples,
not 200,000 attempts. It does not exclude the six local historical datasets:
deduplicate against them after download, as requested. That final merge can
therefore add fewer than 200,000 new-to-history examples.

The original generator's PH families, SCV bands, sizes, utilization range and
analytic moment solver are unchanged. A rejected duplicate or numerical failure
is retried using a new deterministic sub-seed. Conditioning on successful
generation can affect the final sampling distribution; receipts log retries.
Stored tuples remain 20 input log moments and 20 output log moments.

## Stop the previous run

The agent cannot cancel remote jobs without authenticated access. Run:

```bash
scancel 24177724 24177725 24177726 24177727 24177729 24177730 24177731 24177732 24177733 24177734
```

## Submit

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
module load python/python-3.11_torch-2.2.2
PY=/scratch200/davidfine/phph1_hpc_env/bin/python
nohup "$PY" -u generate_unique_campaign.py submit \
  --root /scratch200/davidfine/phph1_unique_200000_v1 \
  --target 200000 --concurrency 100 \
  > campaign_200000.log 2>&1 < /dev/null &
echo "Submission controller PID: $!"
tail -n 20 campaign_200000.log
```

The controller performs only light scheduler/metadata operations on the login
host; generation runs exclusively on compute nodes. Confirm site permission for
a persistent scheduler-only controller. It submits one array of at most 1,000
tasks, waits for it to leave squeue, verifies all slots, then submits the next.
The concurrency setting is an upper bound; site policies may allocate fewer.
Each task generates one accepted sample, with its own exclusive node and all
node memory. Computation remains one process/one BLAS thread.

Do not launch another controller while this one is running. Preserve
campaign.json, submission.json, the content index and slots/receipts. Re-running
the same command resumes verified slots, but does not make new seeds for them.
A new independent campaign needs a new empty root. No bulk source PKL changes
are performed. All participating generator files are pinned by content hash.

## Progress

```bash
tail -f /scratch200/davidfine/phph1/campaign_200000.log
squeue -r -u "$USER" -n phph1_200k -o "%.22i %.10T %.12M %N %R"
find /scratch200/davidfine/phph1_unique_200000_v1/data -maxdepth 1 -name '*.pkl' | wc -l
```

The campaign does not claim success unless all 200,000 slots exist. Each task
tries up to 30 numerical/duplicate rejections. The controller allows three array
rounds per batch and stops visibly if slots remain missing. Infrastructure
failures do not silently count as samples. Inspect failed logs/receipts before
retrying; exhaustion is not a guarantee of eventual success. Known deterministic
solver errors will need diagnosis, not unlimited automatic retries.

Shared dedup and per-slot locks fail closed on abrupt termination. Before
recovering a stale lock, stop the controller and all its arrays, confirm no
owners are alive, and inspect files/index consistency. Never remove a live lock.
Do not submit a second overlapping campaign in the same root. A file already
published before a lost receipt is validated and reused, never regenerated.

## Final verification (compute node)

After the controller reports COMPLETE:

```bash
sbatch --partition=power-general-shared-pool --cpus-per-task=1 --mem=2G \
  --time=02:00:00 --output=verify_200000_%j.out \
  --wrap='module load python/python-3.11_torch-2.2.2 && cd /scratch200/davidfine/phph1 && /scratch200/davidfine/phph1_hpc_env/bin/python generate_unique_campaign.py verify --root /scratch200/davidfine/phph1_unique_200000_v1'
```

Verification reads all stored tuples, validates finite moment arrays and ensures
exactly 200,000 distinct numeric signatures. Only then is verified.json written.
