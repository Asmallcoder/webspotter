"""Run upstream scripts with bounded CPU threads; do not alter model math."""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import torch
torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name='__main__')
