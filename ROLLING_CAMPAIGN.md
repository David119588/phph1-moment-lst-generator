# Rolling submission, preserving the active 200,000-sample campaign

Only a new controller is added. generate_unique_campaign.py, its worker script,
the PH sampler and content store are NOT edited. Existing campaign hashes,
seeds, IDs, PKLs, locks and receipts remain valid. No SLURM task is cancelled.

## Handoff on the same login host

```bash
cd /scratch200/davidfine/phph1
git pull --ff-only origin main
module load python/python-3.11_torch-2.2.2
PY=/scratch200/davidfine/phph1_hpc_env/bin/python
"$PY" -u rolling_campaign.py handoff \
  --root /scratch200/davidfine/phph1_unique_200000_v1
```

Handoff checks the owner PID, host and full original-controller command. It
freezes just that controller, waits for its scheduler subprocesses to finish,
then terminates the controller only. Running and pending SLURM worker tasks
remain in place. After confirming the process exited, it clears only the old
controller lock and adopts submission.json into rolling_submission.json. The
original journal is retained. It checks for unjournaled active arrays and stops
for diagnosis if found rather than risk double submission. Workers and the
dedup-index locks are never stopped or removed by handoff.

If handoff prints an error, do not launch the rolling controller. Send the error
for diagnosis. In particular, ownership on a different login host or an unknown
array is not automatically bypassed. Do not rerun the old submit command after
handoff: its journal is now archival, not the live submission state.

After successful handoff:

```bash
nohup "$PY" -u rolling_campaign.py run \
  --root /scratch200/davidfine/phph1_unique_200000_v1 \
  --window 2 --concurrency 100 \
  > campaign_200000_rolling.log 2>&1 < /dev/null &
tail -n 20 campaign_200000_rolling.log
```

The login process only performs lightweight scheduler and metadata operations;
site permission for persistent submission-only controllers still applies.

## Behavior

Two arrays of at most 1,000 samples are kept submitted, even when one array has
slow remaining tasks. Each sample still requests its own exclusive whole node,
one CPU/BLAS thread and all node memory. The campaign total remains 200,000.

The global concurrency budget remains 100. Shares are redistributed according
to remaining queued/running tasks: a tail of 39 plus a full array receives caps
39 and 61, not 100 each. scontrol ArrayTaskThrottle updates affect only how many
new tasks may start; they do not stop running tasks. During each rebalance the
controller first lowers existing throttles, refreshes task states, and raises
caps/submits only when existing occupancy permits the combined budget. It can
wait briefly for existing running tasks to drain; it never kills them to fit.
SLURM policy can provide fewer nodes and the controller cannot bypass priority.
An scontrol array update may partly succeed and report "Job has already finished"
for completed elements. These terminal-job races are ignored and states are
refreshed; permission/resource/mixed errors still stop the controller explicitly.

Failures remain missing slots and are retried up to the original three array
rounds per batch. Successful files are preserved. There is no silent success
unless all batches have filled every slot. Final content verification remains
the same as in UNIQUE_200000_SLURM.md.

The actual speedup is not measured yet; this removes the all-1,000-complete
submission barrier but does not accelerate an individual PH/PH/1 calculation.

## Progress

```bash
tail -f /scratch200/davidfine/phph1/campaign_200000_rolling.log
squeue -r -u "$USER" -n phph1_200k -o "%.24i %.12T %.12M %N %R"
```

The stored-data directory is unchanged. finished_batches_slots counts only
fully completed batches, so use the existing find/wc command for all PKLs,
including those in partially completed arrays.
