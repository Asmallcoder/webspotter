"""Create the isolated Python 3.9 environment; optional data/model downloads."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'WebSpotter-work'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
parser.add_argument('--datasets', nargs='+', choices=['fpad', 'csic', 'pkdd', 'cve', 'all'])
parser.add_argument('--model', action='store_true', help='Download/check the Nomic model required for analysis')
args = parser.parse_args()
if sys.version_info[:2] != (3, 9):
    raise SystemExit('Use Python 3.9: python3.9 scripts/setup.py --device cpu --model')
if args.device == 'cuda' and sys.platform != 'linux':
    raise SystemExit('The CUDA environment is supported here on Linux only.')
environment = WORK / '.venv'
python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if not python.exists():
    venv.EnvBuilder(with_pip=True).create(environment)
def run(*command):
    subprocess.run([str(x) for x in command], cwd=ROOT, check=True)
run(python, '-m', 'pip', 'install', '--upgrade', 'pip')
if args.device == 'cpu' and sys.platform != 'darwin':
    run(python, '-m', 'pip', 'install', 'torch==2.7.1', '--index-url', 'https://download.pytorch.org/whl/cpu')
requirements = WORK / 'requirements-macos.txt' if args.device == 'cpu' else ROOT / 'WebSpotter-reproduction/requirements.txt'
run(python, '-m', 'pip', 'install', '-r', requirements)
run(python, '-m', 'pip', 'check')
if args.device == 'cuda':
    run(python, '-c', 'import torch; assert torch.cuda.is_available(), "CUDA unavailable; check NVIDIA driver"; print(torch.cuda.get_device_name(0))')
if args.datasets:
    run(python, ROOT / 'scripts/fetch_datasets.py', '--datasets', *args.datasets)
if args.model:
    run(python, WORK / 'prepare_embedding.py')
print('Ready. See README.md for the quick analysis and optional training commands.')
