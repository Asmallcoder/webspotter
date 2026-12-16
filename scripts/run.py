"""Convenience entry points; use --python to select an existing environment."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'WebSpotter-work'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('command', choices=['verify', 'prepare-model', 'analysis', 'report', 'smoke', 'full', 'ood', 'audit'])
parser.add_argument('--python', type=Path)
args = parser.parse_args()
python = args.python or WORK / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if args.command == 'verify':
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_snapshot.py')], cwd=ROOT, check=True)
    raise SystemExit(0)
if not python.is_file():
    raise SystemExit('Environment not found. Run python3.9 scripts/setup.py --device cpu --model first.')
commands = {
    'prepare-model': [('prepare_embedding.py', [])],
    'analysis': [('trace_ablation.py', []), ('make_trace_report.py', [])],
    'report': [('make_trace_report.py', [])],
    'smoke': [('reproduce.py', ['--mode', 'smoke'])],
    'full': [('reproduce.py', ['--mode', 'full'])],
    'ood': [('reproduce.py', ['--mode', 'full', '--stage', 'ood'])],
    'audit': [('audit_data.py', []), ('audit_semantics.py', [])],
}
env = dict(os.environ)
env.setdefault('PYTHONPYCACHEPREFIX', str(WORK / 'cache/pycache'))
env.setdefault('TOKENIZERS_PARALLELISM', 'false')
for filename, parameters in commands[args.command]:
    subprocess.run([str(python), str(WORK / filename), *parameters], cwd=ROOT, env=env, check=True)
