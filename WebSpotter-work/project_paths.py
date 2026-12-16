from pathlib import Path
import json
import subprocess

def upstream_revision(source_directory):
    metadata = Path(source_directory).parent / 'UPSTREAM.json'
    if metadata.exists():
        return json.loads(metadata.read_text())['commit']
    return subprocess.check_output(['git', '-C', str(source_directory), 'rev-parse', 'HEAD'], text=True).strip()
