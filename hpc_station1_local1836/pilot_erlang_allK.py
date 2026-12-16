"""Small read-only all-K pilot on five SCV-spaced exact HPC inputs."""
import argparse
import json
from pathlib import Path
import tarfile

from erlang_all2000 import fit_case, atomic


def main(archive, output):
    rows = []
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            if member.name.startswith('high_precision_inputs/') and member.name.endswith('.json'):
                rows.append(json.load(handle.extractfile(member)))
    rows.sort(key=lambda r: float(r['normalized_moments'][1])/float(r['normalized_moments'][0])**2-1)
    if len(rows) < 5:
        raise ValueError('At least five pilot inputs required')
    selected = [rows[round(i*(len(rows)-1)/4)] for i in range(5)]
    results = []
    for saved in selected:
        result = fit_case(saved)
        atomic(output/f'queue_{saved["queue_index"]:04d}.json', result)
        results.append(result)
        print(json.dumps(dict(queue_index=saved['queue_index'], complete_all_K=result['complete_all_K'])), flush=True)
    report = dict(pilot_cases=5, successful_pairs=sum(f['valid'] for r in results for f in r['fits']),
                  total_pairs=55, complete_cases=sum(r['complete_all_K'] for r in results),
                  queue_ids=[r['queue_index'] for r in results],
                  max_phases=max(f['phases'] for r in results for f in r['fits'] if f['valid']),
                  warning='Pilot only, not the full 2000-case result')
    atomic(output/'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.output)
