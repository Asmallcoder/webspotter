"""Reproducible FPAD pipeline. Smoke results are NOT paper reproduction results."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from project_paths import upstream_revision
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'WebSpotter-reproduction'
os.environ.setdefault('HF_HOME', str(HERE / 'cache' / 'huggingface'))
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'cache' / 'matplotlib'))
os.environ.setdefault('PYTHONPYCACHEPREFIX', str(HERE / 'cache' / 'pycache'))
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
parser.add_argument('--stage', choices=['all', 'train', 'attribute', 'localize', 'ood'], default='all')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--localization-seed', type=int, default=888)
parser.add_argument('--sample-rate', type=float)
args = parser.parse_args()
OUT = HERE / 'runs' / f'{args.mode}-det{args.seed}-loc{args.localization_seed}'
OUT.mkdir(parents=True, exist_ok=True)
MODEL = OUT / 'models' / 'textcnn-700-FPAD-512-None-42.pth'
rate = args.sample_rate if args.sample_rate is not None else (0.1 if args.mode == 'smoke' else 0.01)
if not 0 < rate <= 1:
    parser.error('--sample-rate must be in (0, 1]')

def data_path(split, ood=False):
    source = REPO / 'datasets' / ('FPAD-OOD' if ood else 'FPAD') / f'{split}.jsonl'
    if args.mode == 'full':
        return source
    destination = OUT / 'data' / ('FPAD-OOD' if ood else 'FPAD') / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    buckets = collections.defaultdict(list)
    for line in source.read_text().splitlines():
        item = json.loads(line)
        buckets[item['label']].append(item)
    rng = random.Random(42)
    selected = []
    for label, items in sorted(buckets.items()):
        selected.extend(rng.sample(items, min(len(items), 100 if split == 'train' else 10)))
    rng.shuffle(selected)
    destination.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in selected))
    return destination

def run(name, script, *params):
    command = [sys.executable, '-u', str(HERE / 'launch.py'), script] + [str(p) for p in params]
    log = OUT / f'{name}.log'
    print(f'[{name}] Log: {log}', flush=True)
    started = time.time()
    with log.open('w') as stream:
        stream.write(json.dumps(command, ensure_ascii=False) + '\n')
        stream.flush()
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    print(log.read_text()[-3500:], flush=True)
    with (OUT / 'stages.jsonl').open('a') as stream:
        stream.write(json.dumps({'stage': name, 'command': command, 'returncode': result.returncode,
                                 'seconds': time.time() - started}) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)
    if name.startswith('localize'):
        if 'Error processing item' in log.read_text():
            raise SystemExit('Upstream skipped evaluation samples; inspect the log before reporting metrics.')
        is_ood = name.startswith('localize-ood')
        score_file = OUT / ('scores/ood/test.jsonl_withscore' if is_ood else 'scores/test/test.jsonl_withscore')
        expected = sum('importance_scores' in json.loads(line) for line in score_file.read_text().splitlines())
        evaluation = OUT / ('localization-ood' if is_ood else 'localization') / f'rate-{rate:g}' / 'evaluation_data.txt'
        actual = sum(line.startswith('Request ') and line.endswith(' Evaluation') for line in evaluation.read_text().splitlines())
        if actual != expected or actual == 0:
            raise SystemExit(f'Evaluation coverage mismatch: expected {expected}, evaluated {actual}')
        print(f'Evaluation coverage verified: {actual}/{expected}', flush=True)

def audit_label_budget():
    source = OUT / 'scores/train/train.jsonl_withscore'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    eligible = [index for index, row in enumerate(rows) if 'importance_scores' in row]
    if rate == 1.0:
        selected = eligible
    else:
        candidates = []
        for index, row in enumerate(rows):
            scores = sorted([entry[1] for entry in row.get('importance_scores', [])
                             if isinstance(entry, list) and len(entry) == 2], reverse=True)
            if len(scores) > 1 and scores[0] >= scores[1] * 2:
                candidates.append(index)
        size = int(len(rows) * rate)
        rng = random.Random(args.localization_seed)
        if len(candidates) >= size:
            selected = rng.sample(candidates, size)
        else:
            remaining = list(set(range(len(rows))) - set(candidates))
            selected = candidates + rng.sample(remaining, min(size - len(candidates), len(remaining)))
    valid = [index for index in selected if 'importance_scores' in rows[index]]
    report = {'total_requests': len(rows), 'eligible_scored_requests': len(eligible),
              'requested_sample_rate': rate, 'selected_requests': len(selected),
              'selected_scored_requests': len(valid),
              'fraction_of_scored_requests': len(valid) / len(eligible) if eligible else None,
              'selected_indices': selected, 'note': 'Reconstructed upstream request selection before feature generation; inspect training for later skipped MSUs.'}
    (OUT / f'label-budget-rate{rate:g}.json').write_text(json.dumps(report, indent=2))
    print(f'Label budget: {len(valid)} scored requests / {len(eligible)} eligible requests', flush=True)

train = data_path('train')
test = data_path('test')
manifest = {'mode': args.mode, 'detector_seed': args.seed, 'localization_seed': args.localization_seed,
            'sample_rate': rate, 'python': sys.version, 'paper_result': False,
            'commit': upstream_revision(REPO),
            'data': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [train, test]}}
(OUT / f'manifest-rate{rate:g}.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
if args.stage in ['all', 'train']:
    run('train', 'classification/run.py', '--tmp_dir', train.parent, '--tmp_model', MODEL.parent,
        '--dataset', 'fpad', '--max_len', 700, '--seed', args.seed, '--num_workers', 0,
        '--num_epochs', 1 if args.mode == 'smoke' else 10)
if args.stage in ['all', 'attribute']:
    for split, path in [('train', train), ('test', test)]:
        run(f'attribute-{split}', 'localization/post_explain/run_explain.py', '--model_path', MODEL,
            '--dataset', 'fpad', '--test_path', path, '--outputdir', OUT / 'scores' / split)
if args.stage in ['all', 'localize']:
    audit_label_budget()
    run(f'localize-fpad-rate{rate:g}', 'localization/binary_based/run.py', '--feature_method', 'score_sort_with_textemb',
        '--dataset', 'fpad', '--train_path', OUT / 'scores/train/train.jsonl_withscore',
        '--test_path', OUT / 'scores/test/test.jsonl_withscore', '--output_path', OUT / 'localization' / f'rate-{rate:g}',
        '--sample_rate', rate, '--seed', args.localization_seed)
if args.stage == 'ood':
    audit_label_budget()
    ood = data_path('test', ood=True)
    run('attribute-ood', 'localization/post_explain/run_explain.py', '--model_path', MODEL,
        '--dataset', 'fpad-ood', '--test_path', ood, '--outputdir', OUT / 'scores/ood')
    run(f'localize-ood-rate{rate:g}', 'localization/binary_based/run.py', '--feature_method', 'score_sort_with_textemb',
        '--dataset', 'fpad-ood', '--train_path', OUT / 'scores/train/train.jsonl_withscore',
        '--test_path', OUT / 'scores/ood/test.jsonl_withscore', '--output_path', OUT / 'localization-ood' / f'rate-{rate:g}',
        '--sample_rate', rate, '--seed', args.localization_seed)
