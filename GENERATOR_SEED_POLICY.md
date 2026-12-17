# Generation seed policy

PH sampling and analytic moment calculation are unchanged. Omitting --seed
now selects a fresh 128-bit seed from OS entropy for each invocation. The
seed is printed, recorded in generation_run_<uuid>.json, included in generated
filenames, dictionary payloads and CSV manifests. Tuple payloads retain their
two-array format and logarithmic targets; provenance is in filenames/sidecars.

Resume applies only to the matching seed-prefixed filenames. To continue an
interrupted invocation, supply its saved --seed and the same generation
arguments. A new invocation without --seed starts a new random stream instead
of silently skipping files from another stream. Explicitly repeating a seed,
example ID and settings still intentionally reproduces a sample.

Existing unprefixed files are left untouched. Existing batch scripts omit
--seed and therefore automatically receive fresh independent invocation seeds.
Different streams do not mathematically guarantee different distributions;
archive overlap can still duplicate files. Keep content checks and group-based
train/validation/test splitting. Targets are already logs, not raw moments.
