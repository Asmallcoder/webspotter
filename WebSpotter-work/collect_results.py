"""Collect localization results, keeping smoke and formal experiments separate."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('--include-smoke', action='store_true')
args = parser.parse_args()
here = Path(__file__).resolve().parent
rows = []
pattern = re.compile(r'Precision: ([\d.eE+-]+), Recall: ([\d.eE+-]+), F1 Score: ([\d.eE+-]+), Acc: ([\d.eE+-]+), Hamming: ([\d.eE+-]+), Jaccard Index: ([\d.eE+-]+)')
for log in sorted((here / 'runs').glob('*/localize-*-rate*.log')):
    mode = log.parent.name.split('-det')[0]
    if mode != 'full' and not args.include_smoke:
        continue
    text = log.read_text()
    match = pattern.search(text)
    if not match:
        continue
    dataset = 'FPAD-OOD' if log.name.startswith('localize-ood') else 'FPAD'
    rate = log.stem.split('-rate')[-1]
    manifest = json.loads((log.parent / f'manifest-rate{rate}.json').read_text())
    result_path = log.parent / ('localization-ood' if dataset == 'FPAD-OOD' else 'localization') / f'rate-{float(rate):g}' / 'evaluation_data.txt'
    scored_path = log.parent / ('scores/ood/test.jsonl_withscore' if dataset == 'FPAD-OOD' else 'scores/test/test.jsonl_withscore')
    evaluated = sum(line.startswith('Request ') and line.endswith(' Evaluation') for line in result_path.read_text().splitlines())
    expected = sum('importance_scores' in json.loads(line) for line in scored_path.read_text().splitlines())
    row = dict(mode=mode, dataset=dataset, detector_seed=manifest['detector_seed'],
               localization_seed=manifest['localization_seed'], sample_rate=float(rate),
               commit=manifest['commit'], evaluated=evaluated, expected=expected,
               coverage_ok=evaluated == expected and evaluated > 0 and 'Error processing item' not in text)
    row.update(zip(['precision', 'recall', 'f1', 'accuracy', 'hamming', 'jaccard'], map(float, match.groups())))
    rows.append(row)
if not rows:
    print('No completed formal localization results. Use --include-smoke only for pipeline checks.')
    raise SystemExit(0)
filename = 'results-including-smoke.csv' if args.include_smoke else 'results.csv'
with (here / filename).open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
groups = {}
for row in rows:
    if row['coverage_ok']:
        groups.setdefault((row['mode'], row['dataset'], row['sample_rate']), []).append(row)
summary = []
for (mode, dataset, rate), items in groups.items():
    entry = dict(mode=mode, dataset=dataset, sample_rate=rate, runs=len(items))
    for metric in ['precision', 'recall', 'f1', 'jaccard']:
        values = [item[metric] for item in items]
        entry[metric + '_mean'] = statistics.mean(values)
        entry[metric + '_std'] = statistics.stdev(values) if len(values) > 1 else None
    summary.append(entry)
summary_name = 'summary-including-smoke.json' if args.include_smoke else 'summary.json'
(here / summary_name).write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print('Saved:', here / filename)
