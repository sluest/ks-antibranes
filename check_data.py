"""Check the solution files in data/: each is rebuilt from its stored settings and inserted into the equations.

  python3 check_data.py --workers 4
  python3 check_data.py --family ks1

For every file the residual of the boundary value problem is recomputed: the solution is integrated piece by piece
from the stored states, and the mismatch at the cut points and at the cutoff is measured (ksthroat/multishoot.py).
A file passes if this residual is below --limit and the stored last term of the tip series is below 1e-8 (not
required for the solutions with singular tip, whose series is matched at a fixed point).
"""
import os, glob, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--family', default=None, help='only this family (default: all folders in data/)')
ap.add_argument('--limit', type=float, default=1e-8, help='largest accepted residual (default 1e-8)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat import bvp_io

data = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
folders = [args.family] if args.family else sorted(os.listdir(data))
bad = 0
for folder in folders:
    files = sorted(glob.glob(os.path.join(data, folder, '*.json')))
    worst = 0.0
    for f in files:
        ms, d = bvp_io.load(f)
        res = float(np.linalg.norm(ms.residual(d['x'])))
        worst = max(worst, res)
        ok = res < args.limit and d['status'] == 'converged' and (d['tip_type'] == 'singular' or d['tip_tail'] <= 1e-8)
        if not ok:
            bad += 1
            print('  FAILED %s: residual %.1e, status %s, tip series %.1e' % (f, res, d['status'], d['tip_tail']), flush=True)
    print('%s: %d files, largest residual %.1e' % (folder, len(files), worst), flush=True)
print('all files passed' if bad == 0 else '%d files failed' % bad)
