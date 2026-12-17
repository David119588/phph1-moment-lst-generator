# Shared content deduplication

## New SLURM samples excluding the six local historical folders

No historical PKLs need uploading. On the local machine run:

```powershell
& 'C:\Users\osamb\AppData\Local\Programs\Python\Python310\python.exe' export_local_phph1_reference.py
```

This scans ALL PKLs in the six folders, without old training filters or applying
log a second time. It writes local_six_content_reference.json.gz containing only
unique SHA-256 signatures plus inventory counts. It does not change source PKLs.
Missing folders, unreadable PKLs or invalid moment arrays stop export explicitly;
no incomplete reference is published. Use only trusted pickle files.

Upload that file to /scratch200/davidfine/local_six_content_reference.json.gz.
On SLURM, after git pull, submit from /scratch200/davidfine/phph1:

```bash
sbatch --array=0-9%10 run_phph1_new_unique.sbatch
```

This makes 10,000 attempts, not a guarantee of 10,000 saved examples. All tasks
write into /scratch200/davidfine/phph1_new_unique_v1, excluding reference hashes
and any previously saved content there. Download that output directory later;
keep the original six folders unchanged. Reference identity is pinned in the
shared index: omitting/changing it fails closed. Use a new output/index version
if the historical corpus changes. Float64-near-equality is not exact equality;
split future train/validation/test groups to prevent feature-level leakage too.

The reference is not committed to Git: it must be built from the actual six
folders. Git contains exporter, shared store, tests and batch launcher only.

The generator now checks numeric content before saving each PKL. Sampling,
PH fallback construction, queue solution and moment calculations are unchanged.
Duplicates are skipped, not redrawn. A batch of N attempts can save fewer than N
unique examples. CSV manifests record saved, retained_path and content_sha256.

The signature is SHA-256 of the 20 stored input log moments and 20 stored target
log moments, canonicalized to little-endian float64, flattened, with signed zero
normalized. Tuple and dictionary formats share the same signature. Seeds, names
and metadata are excluded. This is exact numeric equality, not float32 rounding
or an approximate distance test. Numerically close reruns may still be distinct.

## SLURM

All cooperating jobs must use the SAME shared output directory and index on a
filesystem supporting atomic mkdir and same-directory rename (verify this with
the cluster administrator). Default index: OUTPUT_DIR/.content_index. No SQLite
or network-database locking is required. The supplied batch script automatically
uses this default. Do not mix old unprotected writers with updated writers.

At first startup, one task recursively indexes existing PKLs while other tasks
wait. Later startups reuse the index without rescanning millions of files. This
initial scan must run on a compute node, not the login node. The lock timeout is
24 hours. Extra historical trees can be included from the first invocation:

```bash
python generate_phph1_sojourn_moments.py \
  --output-dir /scratch200/davidfine/phph1_data \
  --dedup-existing-root /scratch200/davidfine/another_existing_dataset \
  --num-examples 1000 --payload-format tuple
```

Use the same extra-root arguments in every job. Only trusted generator PKLs
should be indexed: pickle can execute code. Invalid or unsupported PKLs abort
initialization instead of silently permitting duplicates. Archives are not
scanned; extract trusted historical datasets first. Existing duplicates are
indexed but never deleted. The signature checks all 20+20 moments, not just the
14 features selected later by a neural network.

## Failure and maintenance

The shared mkdir lock covers initialization, duplicate check, atomic PKL write
and index update. Only one cooperating writer can publish identical content.
Temporary files are fsynced and renamed atomically. Abrupt termination leaves
the lock in place intentionally: jobs fail closed, never steal a potentially
live writer's lock. Inspect writer.lock/owner.json and SLURM state.

After any crash during writing, or external addition/deletion/modification of
PKLs, stop all writers and rebuild using a NEW empty index directory supplied
with --dedup-index-dir to ALL jobs. Never remove a live lock. A fresh index
rescans complete PKLs, including any published just before a crash. Do not reuse
an old index after external changes. --clean-output is rejected to prevent stale
index entries and concurrent deletions. Use a new output tree instead.

This does not remove training/test overlap automatically: group/split datasets
by content separately, particularly when combining older archives. No production
PKLs are generated, removed, or rewritten by the unit tests.
