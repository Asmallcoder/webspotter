"""Audit official FPAD files without ML dependencies or printing payloads."""
import collections
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent / 'WebSpotter-reproduction' / 'datasets'
report, request_hashes = {}, {}
for relative in ['FPAD/train.jsonl', 'FPAD/test.jsonl', 'FPAD-OOD/test.jsonl']:
    path = root / relative
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    hashes = [hashlib.sha256(json.dumps({key: row.get(key) for key in ['method', 'url', 'body']},
                                      sort_keys=True).encode()).hexdigest() for row in rows]
    request_hashes[relative] = set(hashes)
    report[relative] = {
        'requests': len(rows), 'labels': dict(collections.Counter(str(row['label']) for row in rows)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'duplicate_request_bodies': len(hashes) - len(set(hashes)),
        'attack_without_location': sum(row['label'] != 0 and not row.get('location')
                                       and not row.get('attacks') for row in rows)}
report['request_body_overlap'] = {
    relative: len(request_hashes['FPAD/train.jsonl'] & request_hashes[relative])
    for relative in ['FPAD/test.jsonl', 'FPAD-OOD/test.jsonl']}
(here / 'data-audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
