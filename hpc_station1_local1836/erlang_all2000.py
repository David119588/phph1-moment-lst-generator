"""Independent all-2000, all-K positive Erlang moment reconstruction run."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from erlang_moment_extension import fit_moments, certify

HERE = Path(__file__).resolve().parent
OUT = HERE/'erlang_all2000_k21'
KS = tuple(range(1, 22, 2))
GRID = np.linspace(0, 20, 200)


def read(path):
    return json.loads(path.read_text())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def algorithm_id():
    digest = hashlib.sha256()
    for path in (Path(__file__), HERE/'erlang_moment_extension.py'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare(out=OUT, roots=None):
    roots = roots or [HERE, HERE.parent/'hpc_station1_remaining164']
    entries = []
    for root, count in zip(roots, (1836, 164)):
        manifest = read(root/'manifest.json')
        if len(manifest['jobs']) != count:
            raise ValueError('Unexpected source cohort size')
        for job in manifest['jobs']:
            index = job['queue_index']
            path = root/'high_precision_inputs'/f'queue_{index:04d}.json'
            saved = read(path)
            for field in ('queue_index', 'group', 'task'):
                if saved[field] != job[field]:
                    raise ValueError(f'Input identity mismatch: {path}')
            if saved['example_id'] != int(job['plan']['example_id']):
                raise ValueError(f'Example mismatch: {path}')
            if (saved['certified_moment_accuracy_bits'] < 270
                    or len(saved['normalized_moments']) != 21
                    or not np.array_equal(saved['grid'], GRID)
                    or np.asarray(saved['reference_lst']).shape != (200,)
                    or not np.isfinite(saved['reference_lst']).all()):
                raise ValueError(f'Input precision/grid check failed: {path}')
            entries.append(dict(queue_index=index, path=str(path.resolve()),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    entries.sort(key=lambda r: r['queue_index'])
    if [r['queue_index'] for r in entries] != list(range(2000)):
        raise ValueError('Require exactly the original disjoint 2000 queue IDs')
    data = dict(algorithm_sha256=algorithm_id(), K=list(KS), max_shape=65536,
                digits=[80, 120], entries=entries)
    path = out/'input_index.json'
    if path.exists() and read(path) != data:
        raise ValueError('Existing run configuration differs. Use a separate output directory.')
    atomic(path, data)
    print('Verified original 2000 inputs; no queues sampled or solved.', flush=True)
    return data


def fit_case(saved, ks=KS):
    fits = []
    for k in ks:
        row = dict(K=k, valid=False, status='not_run', l2=None)
        try:
            moments = list(saved['normalized_moments'][:k])
            if len(moments) != k:
                raise ValueError('Missing moments')
            # The only construction inputs are these K moment strings.
            first = fit_moments(moments, digits=80)
            model = fit_moments(moments, digits=120)
            residual = certify(model, moments)
            low, curve = first.lst(GRID, 80), model.lst(GRID, 120)
            delta = float(np.max(abs(low-curve)))
            if delta > 1e-12:
                raise ValueError('80/120-digit curve disagreement')
            if (not np.isfinite(curve).all() or np.min(curve) < 0
                    or np.max(curve) > 1+1e-12 or np.max(np.diff(curve)) > 1e-12
                    or abs(curve[0]-1) > 1e-12):
                raise ValueError('LST grid checks failed')
            # No reference access occurs before the model has been fixed.
            reference = np.asarray(saved['reference_lst'])
            if reference.shape != (200,) or not np.isfinite(reference).all():
                raise ValueError('Invalid reference')
            row.update(valid=True, status='ok', model=asdict(model), phases=model.phases,
                       branches=len(model.weights), shape=model.shape,
                       moment_residual=residual, precision_delta=delta,
                       l2=float(np.sqrt(np.trapezoid((curve-reference)**2, GRID))))
        except Exception as exc:
            row['status'] = f'{type(exc).__name__}: {exc}'
        fits.append(row)
    return dict(queue_index=saved['queue_index'], fits=fits,
                complete_all_K=all(r['valid'] for r in fits))


def run_queue(index, out=OUT):
    import fcntl
    config = read(out/'input_index.json')
    if config['algorithm_sha256'] != algorithm_id():
        raise ValueError('Code changed after submission')
    if not 0 <= index < 2000:
        raise ValueError('Queue index out of range')
    entry = config['entries'][index]
    target = out/'queues'/f'queue_{index:04d}.json'
    locks = out/'locks'
    locks.mkdir(parents=True, exist_ok=True)
    with (locks/f'{index}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if target.exists():
            row = read(target)
            if row['input_sha256'] != entry['sha256'] or row['algorithm_sha256'] != config['algorithm_sha256']:
                raise ValueError('Existing result provenance mismatch')
            print('Already saved:', index, flush=True)
            return
        source = Path(entry['path'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Input changed after submission')
        saved = read(source)
        if saved['queue_index'] != index:
            raise ValueError('Input queue mismatch')
        row = fit_case(saved)
        row.update(input_sha256=entry['sha256'], algorithm_sha256=config['algorithm_sha256'])
        atomic(target, row)
        print(json.dumps(dict(queue=index, complete_all_K=row['complete_all_K'])), flush=True)


def merge(out=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config = read(out/'input_index.json')
    if config['algorithm_sha256'] != algorithm_id():
        raise ValueError('Code changed after submission')
    rows, missing = [], []
    for entry in config['entries']:
        path = out/'queues'/f'queue_{entry["queue_index"]:04d}.json'
        if not path.exists():
            missing.append(entry['queue_index'])
            continue
        row = read(path)
        if (row['queue_index'] != entry['queue_index'] or row['input_sha256'] != entry['sha256']
                or row['algorithm_sha256'] != config['algorithm_sha256']
                or [r['K'] for r in row['fits']] != list(KS)):
            raise ValueError(f'Result identity/K mismatch: {path}')
        if row['complete_all_K'] != all(f['valid'] for f in row['fits']):
            raise ValueError('Complete-case flag mismatch')
        for fit in row['fits']:
            if fit['valid']:
                if (not np.isfinite(fit['l2']) or fit['l2'] < 0
                        or not np.isfinite(fit['moment_residual']) or not 0 <= fit['moment_residual'] <= 1e-8):
                    raise ValueError('Invalid accepted fit')
        rows.append(row)
    if missing:
        atomic(out/'missing_queues.json', missing)
        raise ValueError(f'{len(missing)} task outputs missing; no partial-cohort plots produced')
    atomic(out/'missing_queues.json', [])
    if len(rows) != 2000:
        raise ValueError('Require 2000 result files')
    complete = [r for r in rows if r['complete_all_K']]
    flat = [dict(queue_index=r['queue_index'], **{k:v for k,v in f.items() if k != 'model'})
            for r in rows for f in r['fits']]
    frame = pd.DataFrame(flat)
    frame.to_csv(out/'fits_all_2000.csv', index=False)
    summary = []
    for i, k in enumerate(KS):
        errors = [r['fits'][i]['l2'] for r in complete]
        summary.append(dict(K=k, total=2000, valid_at_K=int(frame[frame.K == k].valid.sum()),
            fixed_cohort=len(complete), mean_l2=float(np.mean(errors)) if errors else None,
            max_l2=float(np.max(errors)) if errors else None))
    pd.DataFrame(summary).to_csv(out/'summary_by_K.csv', index=False)
    old_path = HERE/'merged_2000_l2/fits_all_2000.csv'
    if old_path.exists():
        old = pd.read_csv(old_path)
        pairs = frame[frame.valid][['queue_index', 'K', 'l2']].merge(
            old[old.valid][['queue_index', 'K', 'l2']], on=['queue_index', 'K'], suffixes=('_new', '_old'))
        pairs.to_csv(out/'paired_existing_comparison.csv', index=False)
    report = dict(total=2000, complete_all_K=len(complete), incomplete=2000-len(complete),
        fixed_cohort_indices=[r['queue_index'] for r in complete],
        algorithm_sha256=config['algorithm_sha256'],
        method='Positive common-order Erlang mixture from exactly first K moments; 80/120 digits; no Pade',
        selection='First feasible shape from moments only; no reference-based selection',
        normalization='Z=T1/E[T1]; 200 LST points on [0,20]',
        limitation='Original float64 queue solver/reference; finite shape limit; formal phase counts may be large')
    atomic(out/'report.json', report)
    if complete:
        for metric in ('mean', 'max'):
            values = np.array([r[f'{metric}_l2'] for r in summary])
            for scale in ('linear', 'log'):
                fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
                y = np.ma.masked_less_equal(values, 0) if scale == 'log' else values
                ax.plot(KS, y, 'o-', color='#2166ac', linewidth=1.5, markersize=4)
                ax.set(xlabel='Number of moments, K', xticks=KS, yscale=scale,
                       ylabel=('Mean' if metric == 'mean' else 'Maximum')+r' $L_2$ error')
                if scale == 'linear':
                    ax.set_ylim(bottom=0)
                ax.grid(True, alpha=.25)
                for extension in ('png', 'pdf'):
                    fig.savefig(out/f'{metric}_l2_{scale}.{extension}', dpi=220)
                plt.close(fig)
    archive = out.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.suffix in ('.csv', '.json', '.png', '.pdf'):
                handle.add(path, arcname=path.name)
        for path in sorted((out/'queues').glob('*.json')):
            handle.add(path, arcname='queues/'+path.name)
    print(json.dumps({k:report[k] for k in ('total', 'complete_all_K', 'incomplete')}, indent=2), flush=True)
    print('Download:', archive, flush=True)
    if not complete:
        raise ValueError('No complete cohort; no graphs produced')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=int)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
    elif args.merge:
        merge(args.output)
    elif args.queue is not None:
        run_queue(args.queue, args.output)
    else:
        parser.error('Use --prepare, --queue, or --merge')
