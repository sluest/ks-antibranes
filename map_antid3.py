"""Anti-D3 solution on KS_{k+1} from an anti-D3 solution on KS_k (k >= 1), using the scaling symmetry.

  python3 map_antid3.py --anti data/ks1/antid3_Phi0_-2.7162.json --base data/ks2/regular.json --nu 6.65e-5 --out first.json

The tip regions of successive KS_k are related, up to small corrections, by the scaling symmetry of the equations of
motion (appendix of the paper) with lambda = -pi/2; it maps nu -> e^{-pi} nu and Phi0 -> Phi0 - pi.
Starting guess: the solution --anti mapped by the symmetry for tau < --tau-c, the regular solution --base (KS_{k+1})
for tau >= --tau-c. The boundary value problem is then solved at fixed nu (--nu; default: the mapped value
e^{-pi} nu), with the cutoff T of --base.

If --anti is a solution with singular tip, the result is the singular solution of the family on KS_{k+1} (nu is then
an unknown and --nu is not used).
"""
import os, argparse, time
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--anti', required=True, help='anti-D3 (or singular-tip) solution on KS_k')
ap.add_argument('--base', required=True, help='regular solution KS_{k+1}')
ap.add_argument('--out', required=True, help='output file')
ap.add_argument('--nu', type=float, default=None, help='nu of the new solution (default: e^{-pi} times that of --anti)')
ap.add_argument('--tau-c', type=float, default=3.0, help='point where the two parts of the starting guess are joined (default 3)')
ap.add_argument('--tol', type=float, default=1e-10, help="tolerance of Newton's method (default 1e-10)")
ap.add_argument('--rcond', type=float, default=1e-11, help='as in solve_bvp.py (default 1e-11)')
ap.add_argument('--maxit', type=int, default=25, help='maximum number of Newton iterations (default 25)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat import bvp_io, conventions as conv
from ksthroat.multishoot import MultiShoot
from ksthroat.pt_odes import UNK

(ma, da), (mb, db) = bvp_io.load(args.anti), bvp_io.load(args.base)
singular = da['tip_type'] == 'singular'
if da['tip_type'] not in ('antid3', 'singular') or db['tip_type'] != 'regular':
    raise SystemExit('--anti must be an anti-D3 or singular-tip solution, --base a regular solution')
# the symmetry in the PT variables of the code, with tau unchanged in the tip region
D, u = np.pi * np.sqrt(2), np.sqrt(2) / 2
shift = {'A': -2 * u / 3 * D, 'p': u / 6 * D, 'X': -u / 2 * D, 'Phi': -u * D}
scale = np.exp(-u * D)                                  # = e^{-pi}: B2 and the brane charge
ta, ya = ma.dense(da['x'], npts=80)
tb, yb = mb.dense(db['x'], npts=80)
ia = {k: UNK.index(k) for k in UNK}
interp = lambda t, ts, ys: np.array([np.interp(np.log(t), np.log(ts), ys[:, i]) for i in range(20)])


def mapped(t):
    y = interp(t, ta, ya)
    for k, v in shift.items():
        y[ia[k]] += v
    for k in ('h1', 'h2'):
        y[ia[k]] *= scale; y[10 + ia[k]] *= scale
    return y


# a constant shift of A is a symmetry: A of the mapped part is shifted to match that of --base at tau_c
dA = interp(args.tau_c, tb, yb)[ia['A']] - mapped(args.tau_c)[ia['A']]


def state(t):
    if t < args.tau_c:
        y = mapped(t); y[ia['A']] += dA
        return y
    return interp(t, tb, yb)


n = conv.n_from_nu(args.nu if args.nu is not None else scale * da['paper']['nu'], -1)
tip = dict(da['tip'])
tip['A0'] += shift['A'] + dA; tip['Phi0'] += shift['Phi']; tip['p0'] = -np.log(abs(n)) / 6
for k in (('k0', 's2') if singular else ('h20', 'h1_1', 'f2')):      # coefficients of B2 scale with e^{-pi}
    tip[k] *= scale
fixed = {'A0': tip['A0'], 'a_2': 0.5}
if not singular:
    fixed['p0'] = tip['p0']
sa, sb = da['settings'], db['settings']
ms = MultiShoot(conv.P_PT, conv.GS, T=sb['T'], delta=sa['delta'], fixed_tip=fixed, kt_ref=db['kt_ref'], tol=args.tol,
                uv_basis=False, tip='singular' if singular else 'linear', tip_type='antid3',
                tip_nodes=[t for t in da['nodes'] if sa['delta'] < t < sa['dt']])
ms.W, ms.ndec = mb.W, mb.W.shape[1]                    # cutoff and reference of --base: its basis of decaying deviations
x0 = ms.initial_guess(tip, state, (db['KT']['tau1'], db['KT']['As']))
print('nu: %.6g -> %.6g; unknown tip parameters: %s' % (da['paper']['nu'], conv.nu_from_n(n), ms.unknown_tip), flush=True)
t0 = time.time()
x, res = ms.solve(x0, maxit=args.maxit, rcond=args.rcond)
ms.states(x)
tail = ms.tip.tail(ms.delta)[0]
d = bvp_io.save(args.out, ms, x, {'residual': float(res), 'status': ms.status, 'tip_tail': float(tail)})
print('|residual| = %.2e, status: %s; last kept term of the tip series: %.1e' % (res, ms.status, tail))
print('finished in %.0f s: nu = %.9g, tau1 = %.8f' % (time.time() - t0, d['paper']['nu'], d['paper']['tau1']))
if ms.status != 'converged':
    print('WARNING: not converged to --tol %.0e; the saved result is not a solution.' % args.tol)
print('saved', args.out)
