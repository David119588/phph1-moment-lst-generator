"""Validate the fixed cohort, finish missing 164 fits, and plot saved errors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
KS = list(range(1, 22, 2))


def read(path):
    return json.loads(path.read_text())


def validate_fit(row, job):
    for key in ('queue_index', 'group', 'task'):
        if row[key] != job[key]:
            raise ValueError(f'Identity mismatch: {key}, queue {job["queue_index"]}')
    if row['example_id'] != int(job['plan']['example_id']):
        raise ValueError('Example identity mismatch')
    fits = row['fits']
    if [f['K'] for f in fits] != KS:
        raise ValueError('Missing, duplicate, or unordered K rows')
    for fit in fits:
        if fit['valid']:
            if fit['used_K'] not in KS or fit['used_K'] > fit['K']:
                raise ValueError('Invalid reconstruction order')
            if not np.isfinite(fit['l2']) or fit['l2'] < 0:
                raise ValueError('Invalid L2')
            residual = fit['moment_relative_residual']
            if not np.isfinite(residual) or not 0 <= residual <= 1e-8:
                raise ValueError('Invalid moment residual')
    if row['complete_all_K'] != all(f['valid'] for f in fits):
        raise ValueError('Inconsistent complete-case flag')


def summarize(rows):
    complete = [r for r in rows if r['complete_all_K']]
    summary = []
    for i, k in enumerate(KS):
        errors = np.array([r['fits'][i]['l2'] for r in complete], dtype=float)
        summary.append(dict(K=k, total=len(rows),
                            valid_at_K=sum(r['fits'][i]['valid'] for r in rows),
                            direct_valid_at_K=sum(r['fits'][i]['direct_valid'] for r in rows),
                            fixed_cohort=len(complete),
                            mean_l2=float(errors.mean()) if len(errors) else None,
                            max_l2=float(errors.max()) if len(errors) else None))
    return complete, summary


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    from run_pipeline import reconstruct
    roots = [args.local.resolve(), args.remaining.resolve()]
    manifests = [read(root/'manifest.json') for root in roots]
    sizes = [len(m['jobs']) for m in manifests]
    indices = [j['queue_index'] for m in manifests for j in m['jobs']]
    if sizes != [1836, 164] or len(set(indices)) != 2000 or set(indices) != set(range(2000)):
        raise ValueError('Expected disjoint 1836 + 164 cases covering indices 0..1999')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], []
    for bundle, (root, manifest) in enumerate(zip(roots, manifests)):
        for index, job in enumerate(manifest['jobs']):
            name = f'queue_{job["queue_index"]:04d}.json'
            source = root/'high_precision_inputs'/name
            saved = read(source)
            for key in ('queue_index', 'group', 'task'):
                if saved[key] != job[key]:
                    raise ValueError(f'Input identity mismatch: {source}')
            if saved['example_id'] != int(job['plan']['example_id']):
                raise ValueError(f'Input example mismatch: {source}')
            if (saved['certified_moment_accuracy_bits'] < 270
                    or len(saved['normalized_moments']) != 21
                    or not np.array_equal(saved['grid'], np.linspace(0, 20, 200))
                    or not np.all(np.isfinite(saved['reference_lst']))
                    or len(saved['reference_lst']) != 200):
                raise ValueError(f'Invalid precision or reference: {source}')
            target = root/'adaptive_results'/name if bundle == 0 else out/'remaining164_fits'/name
            if not target.exists():
                if bundle == 0:
                    raise FileNotFoundError(f'Missing completed 1836-case result: {target}')
                reconstruct(index, data=manifest, input_dir=root/'high_precision_inputs',
                            output_dir=out/'remaining164_fits')
            row = read(target)
            validate_fit(row, job)
            rows.append(row)
            provenance.append(dict(queue_index=job['queue_index'],
                                   input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                   result_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    rows.sort(key=lambda r: r['queue_index'])
    complete, summary = summarize(rows)
    write_csv(out/'summary_by_K.csv', summary)
    write_csv(out/'fits_all_2000.csv', [dict(queue_index=r['queue_index'], **f)
                                      for r in rows for f in r['fits']])
    write_csv(out/'cohort_all_2000.csv', [dict(queue_index=r['queue_index'],
              complete_all_K=r['complete_all_K'], group=r['group'], task=r['task'],
              example_id=r['example_id']) for r in rows])
    report = dict(total=2000, complete_all_K=len(complete),
                  incomplete=2000-len(complete),
                  fixed_cohort_indices=[r['queue_index'] for r in complete],
                  method='80/120-digit MEFromMoments/Appie; all-K-verified adaptive order; no Pade',
                  grid='200 equally spaced points on [0,20]',
                  normalization='Z=T1/E[T1]; L_Z(s)=L_T(s/E[T1])',
                  l2='sqrt(trapezoid((fitted-reference)^2, grid))',
                  limitation='Original float64 queue solver and analytic reference; density checks only on a finite grid',
                  provenance=provenance)
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if complete:
        for metric in ('mean', 'max'):
            values = np.array([s[f'{metric}_l2'] for s in summary])
            for scale in ('linear', 'log'):
                fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
                # Zero errors cannot be displayed on a logarithmic axis.
                plotted = np.ma.masked_less_equal(values, 0) if scale == 'log' else values
                ax.plot(KS, plotted, 'o-', color='#2166ac', linewidth=1.5, markersize=4)
                ax.set(xlabel='Number of available moments, K',
                       ylabel=('Mean' if metric == 'mean' else 'Maximum') + r' $L_2$ error',
                       xticks=KS, yscale=scale)
                ax.grid(True, alpha=.25)
                if scale == 'linear':
                    ax.set_ylim(bottom=0)
                for ext in ('png', 'pdf'):
                    fig.savefig(out/f'{metric}_l2_{scale}.{ext}', dpi=220)
                plt.close(fig)
    archive = out.parent/(out.name+'.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.suffix in ('.csv', '.json', '.png', '.pdf'):
                handle.add(path, arcname=path.name)
    print(json.dumps({k: report[k] for k in ('total', 'complete_all_K', 'incomplete')}, indent=2))
    print('Download:', archive, flush=True)
    if not complete:
        raise RuntimeError('No fixed complete cohort; tables saved but no plots produced')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path, default=HERE)
    parser.add_argument('--remaining', type=Path, default=HERE.parent/'hpc_station1_remaining164')
    parser.add_argument('--output', type=Path, default=HERE/'merged_2000_l2')
    main(parser.parse_args())
