"""Energy of the anti-D3 solutions on the first branch of a family, compared with probe anti-branes.

  python3 energy.py --family ks

For every solution computed at fixed nu in data/<family>/ (the first branch, see make_family.py) this prints
    E        energy of the solution per unit four-dimensional volume, minus that of the regular solution of the family
    E_probe  energy of the same number of probe anti-branes at the tip of the regular solution
and their ratio. For nu -> 0 the ratio tends to 1; backreaction lowers it.

Definitions (normalisation of the paper, P = 1; only the ratio is used in the paper):
    E = V(solution) - V(regular),   V = -I~ e^{4 (1/3 - A_s - tau1/3)},
with I~ the on-shell action including the boundary term W/2 (ksthroat/action.py). The exponential normalises the
four-dimensional coordinates of every solution as for KS, where A_s + tau1/3 = 1/3 (A_s, tau1: parameters of the
Klebanov-Tseytlin region).
    E_probe = (1/2) |n| e^{4 A_w(0)},
with n = 4 pi nu the brane charge and e^{-4 A_w(0)} the warp factor
at the tip of the regular solution, in the same normalisation of the coordinates. This is twice the tension of
the anti-branes times their number, redshifted to the tip.
"""
import os, glob, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--family', default='ks', help='family in data/ (default ks)')
args = ap.parse_args()

from ksthroat import bvp_io, conventions as conv
from ksthroat.action import action_full


def energy(path):
    ms, d = bvp_io.load(path)
    I = d['KT']['As'] + d['KT']['tau1'] / 3
    return d, -action_full(ms, d['x']) * np.exp(4 * (1 / 3 - I))


folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', args.family)
reg, V_reg = energy(os.path.join(folder, 'regular.json'))
# warp factor at the regular tip: A_w = A + p - x/2 -> A0 + 5 p0 / 2 (tip parameters), shifted to A_s + tau1/3 = 1/3
Aw0 = reg['tip']['A0'] + 2.5 * reg['tip']['p0'] + 1 / 3 - (reg['KT']['As'] + reg['KT']['tau1'] / 3)
print('regular solution: V = %.6e, e^{4 A_w(0)} = %.6f' % (V_reg, np.exp(4 * Aw0)))
print('%12s %12s %14s %14s %10s' % ('nu', 'Phi0', 'E', 'E_probe', 'ratio'))
files = [f for f in glob.glob(os.path.join(folder, 'antid3_Phi0_*.json')) if 'p0' in bvp_io.read(f)['fixed_tip']]
for f in sorted(files, key=lambda f: bvp_io.read(f)['paper']['nu']):
    d, V = energy(f)
    n = conv.n_from_nu(d['paper']['nu'], -1)
    E, E_probe = V - V_reg, 0.5 * abs(n) * np.exp(4 * Aw0)
    print('%12.6g %+12.6f %14.6e %14.6e %10.4f' % (d['paper']['nu'], d['paper']['Phi0'], E, E_probe, E / E_probe), flush=True)
