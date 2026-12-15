"""Test of the solver: D3 branes smeared over the tip of KS, for which the exact solution is known.

  python3 test_d3.py --nu 0.005

For n > 0 branes the solution follows from KS by a constant shift of f and k, with the warp factor evaluated for the
shifted five-form flux (ksthroat/branes.py). The boundary value problem with the D3 tip is solved with solve_bvp.py,
started from KS with the leading brane term (not from the exact solution), and compared with it. A constant shift
of A, i.e. a rescaling of the four-dimensional coordinates, is removed before the comparison.
"""
import os, sys, argparse, subprocess, tempfile
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--nu', type=float, default=0.005, help='N_D3 / (g_s M^2) (default 0.005)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()

from ksthroat import bvp_io, branes, conventions as conv
from ksthroat.pt_odes import UNK

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(tempfile.mkdtemp(), 'd3.json')
run = subprocess.run([sys.executable, os.path.join(here, 'solve_bvp.py'), '--tip', 'd3', '--nu', repr(args.nu), '--out', out,
                      '--workers', str(args.workers)], capture_output=True, text=True)
if not os.path.exists(out):
    raise SystemExit('solve_bvp.py failed:\n' + run.stdout[-2000:] + run.stderr[-2000:])
ms, d = bvp_io.load(out)
print('solved: status %s, |residual| = %.1e, tau1 = %.8f' % (d['status'], d['residual'], d['KT']['tau1']))
n = conv.n_from_nu(args.nu, +1)
ts, ys = ms.dense(d['x'], npts=30)
exact = np.array([branes.bps_d3_state(t, conv.GS, conv.M, n) for t in ts])
diff = ys - exact
iA = UNK.index('A')
shift = np.mean(diff[:, iA])
diff[:, iA] -= shift
print('constant shift of A removed: %.3e' % shift)
print('largest difference to the exact solution on %.3g <= tau <= %g:' % (ts[0], ts[-1]))
for i, name in enumerate(UNK):
    if name in ('g', 'chi'):                 # fixed by the Z2 symmetry (g follows from a, chi = 0)
        continue
    print('  %-4s %.1e   derivative %.1e' % (name, np.max(np.abs(diff[:, i])), np.max(np.abs(diff[:, 10 + i]))))
worst = np.max(np.abs(diff))
print('test %s (largest difference %.1e)' % ('passed' if worst < 1e-6 else 'FAILED', worst))
