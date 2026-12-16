"""Validate the published sample/result identities without ML dependencies."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'WebSpotter-work'
ANALYSIS = WORK / 'analysis/trace-ablation'
manifest = json.loads((ANALYSIS / 'manifest.json').read_text())
identities = json.loads((ANALYSIS / 'sample_identities.json').read_text())
rows = list(csv.DictReader((ANALYSIS / 'ablation.csv').open()))
assert len(rows) == 9
assert {row['method'] for row in rows} == {'score_sort', 'textemb', 'score_sort_with_textemb'}
assert {int(row['seed']) for row in rows} == {888, 889, 890}
assert all(int(row['evaluated_requests']) == manifest['test_requests'] == 40 for row in rows)
assert len(identities['balanced_train_keys']) == 126
assert identities['train_label_counts'] == {'0': 63, '1': 63}
assert hashlib.sha256(json.dumps(identities['balanced_train_keys']).encode()).hexdigest() == manifest['balanced_sample_identity_sha256']
assert hashlib.sha256(json.dumps(identities['test_keys']).encode()).hexdigest() == manifest['test_identity_sha256']
for relative, expected in manifest['source_scored_data_sha256'].items():
    path = ROOT / relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
checkpoint = WORK / 'runs/smoke-det0-loc888/models/textcnn-700-FPAD-512-None-42.pth'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest['detector_checkpoint_sha256']
traces = json.loads((ANALYSIS / 'traces.json').read_text())
assert len(traces) == 4
for trace in traces:
    assert trace['ig']['cached_msu_max_error'] < 2e-5
    assert trace['ig']['reconstruction_max_error'] < 2e-6
    assert trace['msus']
    assert set(trace['metrics']) == {'score_sort', 'textemb', 'score_sort_with_textemb'}
datasets = json.loads((ROOT / 'datasets-manifest.json').read_text())
for relative, info in datasets.items():
    path = ROOT / 'WebSpotter-reproduction' / relative
    assert path.stat().st_size == info['bytes'], relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256'], relative
assert manifest['baseline_differences']['f1'] == 0.0
print('Verified: all 9 original datasets; checkpoint and scored-data hashes; fixed sample identities; 9 ablation runs; 4 numerical traces.')
