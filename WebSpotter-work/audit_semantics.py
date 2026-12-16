"""Validate protocol alignment, location labels and 700-character truncation."""
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
repo = here.parent / 'WebSpotter-reproduction'
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'localization/post_explain'))
from core.inputter import RequestInfo
from explain import initialize_tokenizer, get_location_ground_truth

tokenizer = initialize_tokenizer('fpad', 'char')
report = {}
for relative in ['FPAD/train.jsonl', 'FPAD/test.jsonl', 'FPAD-OOD/test.jsonl']:
    stats = dict(requests=0, attacks=0, alignment_length_mismatch=0, ground_truth_length_mismatch=0,
                 attack_without_malicious_msu=0, truncated_requests=0, attacks_with_fully_truncated_malicious_msu=0,
                 malicious_method_labels=0)
    for line in (repo / 'datasets' / relative).read_text().splitlines():
        row = json.loads(line)
        tokens, alignment = tokenizer(RequestInfo(**row))
        parts = [part for part, chars in alignment]
        lengths = [len(chars) for part, chars in alignment]
        stats['requests'] += 1
        stats['alignment_length_mismatch'] += len(tokens) != sum(lengths)
        stats['truncated_requests'] += len(tokens) > 700
        if row['label'] != 0:
            stats['attacks'] += 1
            truth = get_location_ground_truth('fpad', row, parts)
            stats['ground_truth_length_mismatch'] += len(truth) != len(parts)
            stats['attack_without_malicious_msu'] += not any(truth)
            stats['malicious_method_labels'] += bool(truth and truth[0])
            offset = 0
            hidden = False
            for label, length in zip(truth, lengths):
                hidden = hidden or bool(label and offset >= 700)
                offset += length
            stats['attacks_with_fully_truncated_malicious_msu'] += hidden
    report[relative] = stats
    print(relative, stats, flush=True)
(here / 'semantic-audit.json').write_text(json.dumps(report, indent=2))
