"""cut_ml_seed.py -- shim kept for old drivers: runs cut_ml.py (next to this file) with the same arguments. cut_ml.py itself reads
random_state from the SEED environment variable (default 0), e.g.  SEED=3 python cut_ml_seed.py --contigs ... --out-dir ..."""
import os, runpy, sys
_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, "cut_ml.py")
if not os.path.exists(_target):   # e.g. only this file is symlinked: fall back to the real (repo) location
    _target = os.path.join(os.path.dirname(os.path.realpath(__file__)), "cut_ml.py")
sys.argv[0] = _target
runpy.run_path(_target, run_name="__main__")
