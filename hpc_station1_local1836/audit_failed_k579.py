"""Isolated pilot/full audit of original K=5,7,9 failures; no queue solves."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from erlang_moment_extension import fit_moments, certify

HERE = Path(__file__).resolve().parent


def main(args):
    existing = pd.read_csv(args.fits)
    if existing.duplicated(['queue_index', 'K']).any():
        raise ValueError('Duplicate existing case/K pairs')
    failed = existing[existing.K.isin([5, 7, 9]) & ~existing.valid].sort_values(['K', 'queue_index'])
    exact = {}
    if args.archive:
        with tarfile.open(args.archive) as handle:
            for member in handle.getmembers():
                if member.name.startswith('high_precision_inputs/') and member.name.endswith('.json'):
                    row = json.load(handle.extractfile(member))
                    exact[row['queue_index']] = row
    args.output.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0, 20, 200)
    results, models, missing = [], [], []
    for old in failed.itertuples():
        index, k = int(old.queue_index), int(old.K)
        saved = exact.get(index)
        origin = 'exact_HPC_164_archive'
        if saved is None:
            for directory in args.inputs:
                path = directory/f'queue_{index:04d}.json'
                if path.exists():
                    saved = json.loads(path.read_text())
                    origin = str(path)
                    break
        if saved is None:
            missing.append(dict(queue_index=index, K=k))
            continue
        row = dict(queue_index=index, K=k, valid=False, source=origin,
                   old_direct_status=old.direct_status)
        try:
            if saved['queue_index'] != index or saved['certified_moment_accuracy_bits'] < 270:
                raise ValueError('Input identity or precision mismatch')
            moments = list(saved['normalized_moments'][:k])
            if len(moments) != k:
                raise ValueError('Missing input moments')
            # The fitter never receives a reference or moments above K.
            first = fit_moments(moments, digits=80, max_shape=args.max_shape)
            model = fit_moments(moments, digits=120, max_shape=args.max_shape)
            residual = certify(model, moments)
            curve80, curve = first.lst(grid, 80), model.lst(grid, 120)
            delta = float(np.max(abs(curve80-curve)))
            if delta > 1e-12:
                raise ValueError('80/120-digit LST disagreement')
            if (not np.isfinite(curve).all() or np.min(curve) < 0 or np.max(curve) > 1+1e-12
                    or np.max(np.diff(curve)) > 1e-12 or abs(curve[0]-1) > 1e-12):
                raise ValueError('LST screening failed')
            # Reference is inspected only AFTER the model has been fixed.
            reference = np.asarray(saved['reference_lst'])
            if not np.array_equal(saved['grid'], grid) or reference.shape != (200,) or not np.isfinite(reference).all():
                raise ValueError('Invalid reference')
            row.update(valid=True, shape=model.shape, branches=len(model.weights), phases=model.phases,
                       moment_residual=residual, precision_delta=delta,
                       l2=float(np.sqrt(np.trapezoid((curve-reference)**2, grid))))
            models.append(dict(queue_index=index, K=k, input_moments=moments,
                               model=asdict(model),
                               input_sha256=hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()))
        except Exception as exc:
            row['failure'] = f'{type(exc).__name__}: {exc}'
        results.append(row)
        if len(results) % 25 == 0:
            print('Processed failed case/K pairs:', len(results), flush=True)
    if not results:
        raise ValueError('No failed cases have moment inputs in the supplied sources')
    result = pd.DataFrame(results)
    result.to_csv(args.output/'extension_results.csv', index=False)
    (args.output/'models.json').write_text(json.dumps(models, indent=2))
    summary, paired = [], []
    for k in (5, 7, 9):
        tested = result[result.K == k]
        good = tested[tested.valid]
        row = dict(K=k, total_original_failures=int((failed.K == k).sum()), tested=len(tested),
                   recovered=len(good), failed=len(tested)-len(good))
        if len(good):
            row.update(mean_l2=float(good.l2.mean()), max_l2=float(good.l2.max()),
                       max_moment_residual=float(good.moment_residual.max()),
                       max_precision_delta=float(good.precision_delta.max()),
                       min_shape=int(good['shape'].min()), max_shape=int(good['shape'].max()),
                       min_phases=int(good.phases.min()), max_phases=int(good.phases.max()))
        summary.append(row)
        for other_k in (3, 5, 7, 9, 15, 21):
            reference_rows = existing[(existing.K == other_k) & existing.valid][['queue_index', 'l2']]
            pairs = good[['queue_index', 'l2']].merge(reference_rows, on='queue_index', suffixes=('_new', '_old')) if len(good) else pd.DataFrame()
            if len(pairs):
                paired.append(dict(new_K=k, existing_K=other_k, paired_cases=len(pairs),
                    new_mean_l2=float(pairs.l2_new.mean()), old_mean_l2=float(pairs.l2_old.mean()),
                    new_max_l2=float(pairs.l2_new.max()), old_max_l2=float(pairs.l2_old.max())))
    pd.DataFrame(summary).to_csv(args.output/'summary.csv', index=False)
    pd.DataFrame(paired).to_csv(args.output/'paired_comparison.csv', index=False)
    report = dict(method='High-precision common-order Erlang mixture, Gaussian quadrature on deconvolved moments',
                  construction='Exactly K moments; first feasible power-of-two shape; no Pade; no reference-based selection; no moment clamping',
                  tested_case_K_pairs=len(result), tested_unique_queues=int(result.queue_index.nunique()),
                  recovered=int(result.valid.sum()), summary=summary, missing_inputs=missing,
                  limitation='Reference and original queue matrices remain float64. Large formal PH orders are stored as compact Erlang mixtures.',
                  source_scope='Exact HPC archive only' if not args.inputs else 'See source column; local caches may differ from HPC Linux outputs')
    (args.output/'report.json').write_text(json.dumps(report, indent=2))
    if args.require_all and missing:
        raise RuntimeError(f'{len(missing)} missing case/K inputs; see report.json')
    with tarfile.open(args.output.with_suffix('.tar.gz'), 'w:gz') as handle:
        for name in ('extension_results.csv', 'models.json', 'summary.csv', 'paired_comparison.csv', 'report.json'):
            handle.add(args.output/name, arcname=name)
    print(json.dumps({k:v for k,v in report.items() if k != 'missing_inputs'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, default=HERE/'merged_2000_l2/fits_all_2000.csv')
    parser.add_argument('--inputs', type=Path, nargs='*', default=[HERE/'high_precision_inputs', HERE.parent/'hpc_station1_remaining164/high_precision_inputs'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path, default=HERE/'k579_extension_audit')
    parser.add_argument('--max-shape', type=int, default=65536)
    parser.add_argument('--require-all', action='store_true')
    main(parser.parse_args())
