"""Download the upstream Nomic model and check its output dimension."""
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(here / 'cache/huggingface'))
os.environ.setdefault('MPLCONFIGDIR', str(here / 'cache/matplotlib'))
sys.path.insert(0, str(here.parent / 'WebSpotter-reproduction/localization/binary_based'))
import torch
torch.set_num_threads(4)
from local_embedding import Sentence_embedding

embedding = Sentence_embedding('nomic-v1.5', dim=256, device='cpu', prefix='classification: ')
vector = embedding('field=value')
assert len(vector) == 256, len(vector)
snapshots = here / 'cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots'
revisions = sorted(path.name for path in snapshots.iterdir()) if snapshots.exists() else []
result = {'model': 'nomic-ai/nomic-embed-text-v1.5', 'dimension': len(vector), 'cached_revisions': revisions}
(here / 'embedding-check.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
