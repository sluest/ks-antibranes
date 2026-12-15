"""Overlap between the lightest scalar modes of two solutions.

  python3 mode_overlap.py --a data/ks/antid3_Phi0_+0.0046.json --b data/ks/antid3_Phi0_+0.3200.json

For each solution the --nmodes lightest modes are computed as in spectrum.py. A mode is a profile a(tau) of the seven
scalars (x, y, p, f, k, F, Phi) in the gauge in which the fluctuation of A vanishes. The inner product on solution a is
    <u, v> = int dtau e^{2A - 4p} Gt_ab u^a v^b,     Gt = e^{-4p - 4A} G,
with G the metric of the one-dimensional action; this is the weight of the m^2 term, for which the modes of one
solution are orthogonal. Printed:
    C_ij = <mode i of a, mode j of b> / (|mode i| |mode j|),   evaluated with the weight of solution a,
and for each mode j of b the sum over i of C_ij^2, the fraction of it that the computed modes of a capture.
Signs of the modes are arbitrary. m^2 in the units of spectrum.py.
"""
import os, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--a', required=True, help='first solution (its weight defines the inner product)')
ap.add_argument('--b', required=True, help='second solution')
ap.add_argument('--nmodes', type=int, default=5, help='number of lightest modes of each solution (default 5)')
ap.add_argument('--range', type=float, nargs=3, default=[-10.0, 20.0, 0.05], metavar=('LOW', 'HIGH', 'STEP'),
                help='grid of m^2 searched for eigenvalues (default -10 20 0.05)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat import bvp_io, modes
from ksthroat.modes import ModeShoot, mass_unit, find_modes


def setup(path):
    """the lightest modes of a solution: masses, profiles (nmodes x 7 x N) on the points ts"""
    ms, d = bvp_io.load(path)
    md = ModeShoot(ms, d['x'])
    found = find_modes(md, mass_unit(d), *args.range, nmax=args.nmodes)
    prof = []
    for m2, u in found:
        ts, Y, jumps = md.profile(u, m2 / mass_unit(d), npts=200)
        prof.append(Y[:7])
    ts = np.asarray(ts)
    order = np.argsort(ts); ts = ts[order]
    keep = np.concatenate([[True], np.diff(ts) > 0])
    print('%s: nu = %.6g, m^2 = %s' % (path, d['paper']['nu'], ', '.join('%.4f' % m for m, u in found)), flush=True)
    return dict(md=md, m2=[m for m, u in found], ts=ts[keep], a=np.array([p[:, order][:, keep] for p in prof]))


def weight(md, ts):
    """e^{2A - 4p} Gt (7 x N) of the solution of md at the points ts"""
    out = np.zeros((7, len(ts)))
    for j, t in enumerate(ts):
        k = max(min(np.searchsorted(md.nodes, t, side='right') - 1, len(md.nodes) - 2), 0)
        bd = modes.background(md.ms.to_pt(md.bg_sol[k].sol(t)), md.P, md.gs)
        out[:, j] = np.exp(2 * bd['A'] - 4 * bd['p']) * np.array(modes.f_G(bd['ph7'], bd['PB']), float)
    return out


def product(ts, w, u, v):
    f = np.sum(w * u * v, axis=0)
    return np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(ts))


X, Y = setup(args.a), setup(args.b)
lo, hi = max(X['ts'][0], Y['ts'][0]), min(X['ts'][-1], Y['ts'][-1])       # common range of tau
sel = (X['ts'] >= lo) & (X['ts'] <= hi)
ts = X['ts'][sel]
w = weight(X['md'], ts)
xa = X['a'][:, :, sel]
ya = np.array([[np.interp(np.log(ts), np.log(Y['ts']), Y['a'][j, c]) for c in range(7)] for j in range(len(Y['a']))])
nx = [np.sqrt(product(ts, w, u, u)) for u in xa]
ny = [np.sqrt(product(ts, w, v, v)) for v in ya]
C = np.array([[product(ts, w, xa[i], ya[j]) / nx[i] / ny[j] for j in range(len(ya))] for i in range(len(xa))])
gram = np.array([[product(ts, w, xa[i], xa[k]) / nx[i] / nx[k] for k in range(len(xa))] for i in range(len(xa))])
print('orthogonality of the modes of a (largest off-diagonal element of their products): %.1e' % np.max(np.abs(gram - np.eye(len(xa)))))
print('C_ij on %.3g <= tau <= %.3g; rows: modes of a, columns: modes of b' % (lo, hi))
print('%14s' % 'm^2' + ''.join('%9.4f' % m for m in Y['m2']))
for i in range(len(xa)):
    print('%14.4f' % X['m2'][i] + ''.join('%+9.3f' % v for v in C[i]))
print('%14s' % 'captured' + ''.join('%9.3f' % v for v in (C ** 2).sum(0)))
