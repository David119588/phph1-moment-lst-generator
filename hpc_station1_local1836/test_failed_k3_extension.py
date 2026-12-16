"""Separate audit: exactly-three-moment extension on saved K=3 failures."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from flint import arb, ctx
from three_moment_extension import fit_three
from numerics import evaluate

HERE = Path(__file__).resolve().parent


def certify(model, moments):
    ctx.dps = 120
    p, lam, mu = (arb(v) for v in (model.p, model.lam, model.mu))
    if not (p >= 0 and p <= 1 and lam > 0 and mu > 0):
        raise ValueError('PH parameter interval verification failed')
    e = [arb(1)] + [arb(math.factorial(k))/lam**k for k in (1, 2, 3)]
    g = [arb(1)]
    for k in (1, 2, 3):
        product = math.prod(range(model.phases-1, model.phases-1+k))
        g.append(arb(product)/mu**k)
    if model.structure == 'exponential':
        predicted = e[1:]
    else:
        if model.structure == 'optional_erlang_then_exp':
            g = [g[0]] + [p*v for v in g[1:]]
        else:
            e = [e[0]] + [p*v for v in e[1:]]
        predicted = [sum((arb(math.comb(k, j))*e[j]*g[k-j] for j in range(k+1)), arb(0))
                     for k in (1, 2, 3)]
    residuals = [abs(a/arb(b)-1) for a, b in zip(predicted, moments)]
    if not all(v <= arb('1e-8') for v in residuals):
        raise ValueError('Original moments not certified at 1e-8')
    return max(float(v.upper()) for v in residuals)


def run(args):
    fits = pd.read_csv(args.fits)
    failures = fits[(fits.K == 3) & ~fits.valid].sort_values('queue_index')
    args.output.mkdir(parents=True, exist_ok=True)
    exact = {}
    if args.archive and args.archive.exists():
        with tarfile.open(args.archive) as handle:
            for member in handle.getmembers():
                if member.name.startswith('high_precision_inputs/') and member.name.endswith('.json'):
                    row = json.load(handle.extractfile(member))
                    exact[row['queue_index']] = row
    results, models, missing = [], [], []
    grid = np.linspace(0, 20, 200)
    for old in failures.itertuples():
        index = int(old.queue_index)
        row = dict(queue_index=index, valid=False, original_status=old.direct_status)
        saved = exact.get(index)
        origin = 'exact_HPC_164_archive'
        if saved is None:
            for directory in args.inputs:
                source = directory/f'queue_{index:04d}.json'
                if source.exists():
                    saved = json.loads(source.read_text())
                    origin = str(source)
                    break
        if saved is None:
            missing.append(index)
            continue
        row['source'] = origin
        try:
            if saved['queue_index'] != index or saved['certified_moment_accuracy_bits'] < 270:
                raise ValueError('Input identity or moment precision failed')
            moments = list(saved['normalized_moments'][:3])
            baseline = None
            try:
                baseline, _ = evaluate(moments, 3, 120)
                row['baseline_current_input_valid'] = True
                row['baseline_current_input_status'] = 'ok'
            except Exception as exc:
                row['baseline_current_input_valid'] = False
                row['baseline_current_input_status'] = f'{type(exc).__name__}: {exc}'
            # Neither higher moments nor a reference is passed into fitting.
            first = fit_three(moments, digits=80, max_phases=args.max_phases)
            model = fit_three(moments, digits=120, max_phases=args.max_phases)
            residual = certify(model, moments)
            curve80, curve = first.lst(grid, 80), model.lst(grid, 120)
            delta = float(np.max(abs(curve80-curve)))
            if delta > 1e-12:
                raise ValueError('80/120-digit curve disagreement')
            # The reference becomes visible only after a model has been selected.
            reference = np.array(saved['reference_lst'])
            if not np.array_equal(grid, saved['grid']) or reference.shape != (200,) or not np.isfinite(reference).all():
                raise ValueError('Invalid reference grid')
            row.update(valid=True, phases=model.phases, structure=model.structure,
                       moment_residual=residual, precision_delta=delta,
                       l2=float(np.sqrt(np.trapezoid((curve-reference)**2, grid))))
            if baseline is not None:
                row['baseline_current_input_l2'] = float(np.sqrt(np.trapezoid((baseline-reference)**2, grid)))
            models.append(dict(queue_index=index, three_moments=moments, model=asdict(model),
                               input_sha256=hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()))
        except Exception as exc:
            row['failure'] = f'{type(exc).__name__}: {exc}'
        results.append(row)
        if len(results) % 100 == 0:
            print('Checked', len(results), 'available failed cases', flush=True)
    if not results:
        raise ValueError('No failed-case moment inputs available in the requested directories')
    result = pd.DataFrame(results)
    result.to_csv(args.output/'extension_results.csv', index=False)
    (args.output/'models.json').write_text(json.dumps(models, indent=2))
    passed = result[result.valid]
    comparisons = []
    for k in (3, 5, 7, 15, 21):
        old = fits[(fits.K == k) & fits.valid][['queue_index', 'l2']]
        pairs = passed[['queue_index', 'l2']].merge(old, on='queue_index', suffixes=('_new_K3', '_existing'))
        comparisons.append(dict(existing_K=k, paired_cases=len(pairs),
            new_K3_mean=float(pairs.l2_new_K3.mean()) if len(pairs) else None,
            existing_mean=float(pairs.l2_existing.mean()) if len(pairs) else None,
            new_K3_max=float(pairs.l2_new_K3.max()) if len(pairs) else None,
            existing_max=float(pairs.l2_existing.max()) if len(pairs) else None))
    pd.DataFrame(comparisons).to_csv(args.output/'paired_comparison.csv', index=False)
    report = dict(eligible_failures=len(failures), tested=len(result), missing_inputs=missing,
                  passed=int(result.valid.sum()), failed=int((~result.valid).sum()),
                  old_K3_successes=int(((fits.K == 3) & fits.valid).sum()),
                  baseline_current_input_failures=int((result.baseline_current_input_valid == False).sum()),
                  exact_hpc_cases=int((result.source == 'exact_HPC_164_archive').sum()),
                  method='High-precision three-moment APH extension; no Pade; no moment clamping; first feasible phase count',
                  construction_inputs='Exactly moments 1,2,3; reference used only for post-fit L2',
                  limitation='Local Windows caches are not assumed bit-identical to HPC Linux inputs. Use HPC inputs for definitive full-cohort comparison.',
                  source_precision='>=270 bits conditional on float64 queue matrices',
                  paired_comparisons=comparisons)
    if len(passed):
        report.update(mean_l2=float(passed.l2.mean()), max_l2=float(passed.l2.max()),
                      max_moment_residual=float(passed.moment_residual.max()),
                      max_precision_delta=float(passed.precision_delta.max()),
                      min_phases=int(passed.phases.min()), max_phases=int(passed.phases.max()))
    exact_passed = passed[passed.source == 'exact_HPC_164_archive']
    exact_pairs = exact_passed[['queue_index', 'l2']].merge(
        fits[(fits.K == 21) & fits.valid][['queue_index', 'l2']], on='queue_index',
        suffixes=('_new3', '_old21'))
    if len(exact_pairs):
        report['exact_HPC_paired_K21'] = dict(cases=len(exact_pairs),
            new3_mean=float(exact_pairs.l2_new3.mean()), old21_mean=float(exact_pairs.l2_old21.mean()),
            new3_max=float(exact_pairs.l2_new3.max()), old21_max=float(exact_pairs.l2_old21.max()))
    (args.output/'report.json').write_text(json.dumps(report, indent=2))
    if args.require_all and missing:
        raise RuntimeError(f'{len(missing)} required inputs missing; see report.json')
    with tarfile.open(args.output.with_suffix('.tar.gz'), 'w:gz') as handle:
        for name in ('report.json', 'models.json', 'extension_results.csv', 'paired_comparison.csv'):
            handle.add(args.output/name, arcname=name)
    print(json.dumps({k:v for k,v in report.items() if k != 'missing_inputs'}, indent=2))
    print('Unavailable inputs:', len(missing), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, default=HERE/'merged_2000_l2/fits_all_2000.csv')
    parser.add_argument('--inputs', type=Path, nargs='+', default=[HERE/'high_precision_inputs', HERE.parent/'hpc_station1_remaining164/high_precision_inputs'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path, default=HERE/'k3_extension_audit')
    parser.add_argument('--max-phases', type=int, default=100)
    parser.add_argument('--require-all', action='store_true')
    run(parser.parse_args())
