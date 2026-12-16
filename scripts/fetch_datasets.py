"""Download pinned official datasets atomically and verify SHA256."""
import argparse
import hashlib
import json
from pathlib import Path
import ssl
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'datasets-manifest.json').read_text())
UPSTREAM = json.loads((ROOT / 'UPSTREAM.json').read_text())

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def fetch(groups, dry_run=False, source_directory=None):
    aliases = {'fpad': ['FPAD', 'FPAD-OOD'], 'csic': ['CSIC'], 'pkdd': ['PKDD'], 'cve': ['CVE']}
    selected = {group for key in groups for group in (sum(aliases.values(), []) if key == 'all' else aliases[key])}
    files = {name: info for name, info in MANIFEST.items() if name.split('/')[1] in selected}
    if dry_run:
        print(json.dumps(files, indent=2))
        return
    for relative, info in files.items():
        destination = ROOT / 'WebSpotter-reproduction' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and digest(destination) == info['sha256']:
            print('Verified existing:', relative, flush=True)
            continue
        temporary = destination.with_suffix(destination.suffix + '.part')
        try:
            if source_directory is not None:
                source = Path(source_directory) / relative
                with source.open('rb') as incoming, temporary.open('wb') as outgoing:
                    for block in iter(lambda: incoming.read(1024 * 1024), b''):
                        outgoing.write(block)
            else:
                url = f"https://raw.githubusercontent.com/Sec-AI-research/WebSpotter/{UPSTREAM['commit']}/{relative}"
                request = urllib.request.Request(url, headers={'User-Agent': 'WebSpotter-Reproduction'})
                with urllib.request.urlopen(request, timeout=120, context=ssl.create_default_context()) as incoming, temporary.open('wb') as outgoing:
                    for block in iter(lambda: incoming.read(1024 * 1024), b''):
                        outgoing.write(block)
            if temporary.stat().st_size != info['bytes'] or digest(temporary) != info['sha256']:
                raise RuntimeError(f'Checksum or size mismatch: {relative}; existing file kept unchanged')
            temporary.replace(destination)
            print('Downloaded and verified:', relative, flush=True)
        finally:
            if temporary.exists():
                temporary.unlink()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['fpad', 'csic', 'pkdd', 'cve', 'all'], default=['fpad'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--from-local', type=Path, help='Optional existing official checkout; still verifies every file')
    args = parser.parse_args()
    fetch(args.datasets, args.dry_run, args.from_local)
