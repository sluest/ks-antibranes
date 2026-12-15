"""Solution ending in the singular tip: the endpoint of a family of anti-D3 solutions (spiral centre, nu = nu_*).

  python3 solve_singular.py --start data/ks/antid3_Phi0_+1.9400.json --out data/ks/singular.json

At the singular tip the fields behave as in eq. (singulartip) of the paper (series: ksthroat/tip_singular.py). This tip
has one free parameter less than the anti-D3 tip, so nu is an unknown of the problem and comes out as nu_*.

--start: an anti-D3 solution deep inside the spiral. Outside its small anti-D3 core it is close to the singular
solution; it provides the starting guess, and its fields at tau = --tau-m give the leading constants of the series.
"""
import os, argparse, time
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--start', required=True, help='anti-D3 solution deep inside the spiral')
ap.add_argument('--out', required=True, help='output file')
ap.add_argument('--delta', type=float, default=2e-3, help='point where the tip series is matched (default 2e-3)')
ap.add_argument('--tau-m', type=float, default=1e-2,
                help='point of the start solution, outside its anti-D3 core, where the leading constants are read off (default 1e-2)')
ap.add_argument('--tol', type=float, default=1e-9, help="tolerance of Newton's method (default 1e-9)")
ap.add_argument('--maxit', type=int, default=25, help='maximum number of Newton iterations (default 25)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat import bvp_io, conventions as conv
from ksthroat.multishoot import MultiShoot
from ksthroat.pt_odes import UNK

ms0, d0 = bvp_io.load(args.start)
if d0['tip_type'] != 'antid3':
    raise SystemExit('--start must be an anti-D3 solution')
s0 = d0['settings']
ts, ys = ms0.dense(d0['x'], npts=80)
state = lambda t: np.array([np.interp(np.log(t), np.log(ts), ys[:, i]) for i in range(20)])
# leading constants of the singular tip from the start solution at tau_m (PT variables -> those of the series)
v = dict(zip(UNK, state(args.tau_m)[:10]))
Phi0 = (v['Phi'] - np.log(conv.GS)) + np.log(args.tau_m) / 5
k0 = (v['h1'] + v['h2']) / np.sqrt(conv.GS)
A0 = v['A'] - 0.6 * np.log(args.tau_m)
p0 = d0['tip']['p0']
print('start: nu = %.8g; read off at tau = %g: Phi0 %.4f, k0 %.5f, A0 %.4f' % (d0['paper']['nu'], args.tau_m, Phi0, k0, A0))

nodes, t = [], 3 * args.delta
while t < 0.7:
    nodes.append(t); t *= 3
ms = MultiShoot(conv.P_PT, conv.GS, T=s0['T'], delta=args.delta, fixed_tip={'A0': A0, 'a_2': 0.5}, kt_ref=d0['kt_ref'],
                tol=args.tol, uv_basis=False, tip='singular', tip_nodes=nodes)
ms.W, ms.ndec = ms0.W, ms0.W.shape[1]           # same cutoff and reference: same basis of decaying deviations
tip0 = dict(A0=A0, p0=p0, Phi0=Phi0, k0=k0, s1=0.0, s2=0.0, s3=0.0, a_2=0.5)
x0 = ms.initial_guess(tip0, state, (d0['KT']['tau1'], d0['KT']['As']))
print('unknown tip parameters: %s' % ms.unknown_tip, flush=True)
t0 = time.time()
x, res = ms.solve(x0, maxit=args.maxit)
tail = ms.tip.tail(ms.delta)[0]
d = bvp_io.save(args.out, ms, x, {'residual': float(res), 'status': ms.status, 'tip_tail': float(tail)})
print('|residual| = %.2e, status: %s; last kept term of the tip series: %.1e' % (res, ms.status, tail))
print('finished in %.0f s: nu_* = %.9g, tau1 = %.8f' % (time.time() - t0, d['paper']['nu'], d['paper']['tau1']))
if ms.status != 'converged':
    print('WARNING: not converged to --tol %.0e; the saved result is not a solution.' % args.tol)
print('saved', args.out)
