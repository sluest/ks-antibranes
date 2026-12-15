"""Solve the boundary value problem between the tip (tau = 0) and the cutoff (tau = T).

At the tip the solution is one of the series of the paper (regular tip, or smeared anti-D3 / D3 branes); at the
cutoff it is the Klebanov-Tseytlin solution plus normalizable modes. Unknowns and equations: ksthroat/multishoot.py.

  python3 solve_bvp.py --out ks.json                                       regular tip, started from KS
  python3 solve_bvp.py --tip antid3 --nu 0.001 --start ks.json --out a.json  anti-D3 branes, nu held fixed
  python3 solve_bvp.py --tip antid3 --phi0 0.35 --start a.json --out b.json  tip dilaton held fixed, nu free
  python3 solve_bvp.py --tip d3 --nu 0.005 --out d3.json                    D3 branes (exact solution known)

nu = |N_D3| / (g_s M^2) and the tip dilaton Phi0 are in the conventions of the paper. Holding nu fixed fails at a
turning point of nu along a family of solutions; holding Phi0 fixed does not, but converges badly close to nu = 0.

--start: a solution file used as starting guess. With the same tip type it is taken as it is. A regular solution
given for a brane tip gets the leading brane term added to its warp factor. Without --start the analytic KS solution
is used in the same way (for the regular tip its tip parameters and tau1 are first changed by --perturb, so that
the result does not rest on the analytic solution).

Held fixed: A at the tip (a rescaling of the four-dimensional coordinates), and for brane tips either nu or Phi0.
"""
import os, argparse, time
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--tip', default='regular', choices=['regular', 'antid3', 'd3'], help='tip type (default regular)')
ap.add_argument('--nu', type=float, default=None, help='brane tips: |N_D3| / (g_s M^2), held fixed')
ap.add_argument('--phi0', type=float, default=None, help='brane tips: tip dilaton, held fixed (nu is then an unknown)')
ap.add_argument('--start', default=None, help='solution file used as starting guess (default: analytic KS)')
ap.add_argument('--out', required=True, help='output file')
ap.add_argument('--T', type=float, default=None, help='cutoff (default: that of --start, otherwise 10)')
ap.add_argument('--delta', type=float, default=None,
                help='point where the tip series is matched to the numerical solution (default: that of --start; '
                     'otherwise 0.03 for the regular tip and 0.03 times the brane scale for brane tips)')
ap.add_argument('--tail', type=float, default=1e-8,
                help='delta is halved and the problem solved again until the last kept term of the tip series is '
                     'below this value (default 1e-8)')
ap.add_argument('--tol', type=float, default=1e-10,
                help="Newton's method stops when the pieces of the solution join to within tol (default 1e-10)")
ap.add_argument('--rcond', type=float, default=1e-11,
                help='Newton steps: singular values of the Jacobian below rcond times the largest are dropped '
                     '(default 1e-11; solutions deep inside a spiral on KS_2, KS_3 need 1e-14)')
ap.add_argument('--maxit', type=int, default=25, help="maximum number of Newton iterations (default 25)")
ap.add_argument('--perturb', type=float, default=1e-4,
                help='regular tip without --start: relative random change of the KS tip parameters and of tau1 in '
                     'the starting guess (default 1e-4)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat.multishoot import MultiShoot
from ksthroat import bvp_io, branes, conventions as conv
from ksthroat.ks_analytic import ks_state, ks_tip, ks_kt

GS, M = conv.GS, conv.M
brane = args.tip != 'regular'
if brane and (args.nu is None) == (args.phi0 is None):
    raise SystemExit('--tip %s needs exactly one of --nu and --phi0' % args.tip)
if not brane and (args.nu is not None or args.phi0 is not None):
    raise SystemExit('--nu and --phi0 are for brane tips')
start = bvp_io.load(args.start) if args.start else None
same_type = start is not None and start[1]['tip_type'] == args.tip
if start is not None and not same_type and start[1]['tip_type'] != 'regular':
    raise SystemExit('--start must be a solution with tip type %s or regular' % args.tip)
if args.phi0 is not None and not same_type:
    raise SystemExit('--phi0 needs a --start solution with tip type %s' % args.tip)
T = args.T if args.T is not None else (start[1]['settings']['T'] if start else 10.0)
n = conv.n_from_nu(args.nu, +1 if args.tip == 'd3' else -1) if args.nu is not None else None
print('settings:', vars(args), flush=True)

# ---- starting guess: tip parameters tip0, state_fn(tau), KT parameters ktp0 = (tau1, A_s) -------------------------
perturb, tau_star, W = 0.0, None, None
if same_type:                                   # continuation from a solution of the same tip type
    ms_old, d_old = start
    tip0, kt_ref, delta0 = dict(d_old['tip']), d_old['kt_ref'], d_old['settings']['delta']
    ts_old, ys_old = ms_old.dense(d_old['x'], npts=60)
    state_fn = lambda t: np.array([np.interp(t, ts_old, ys_old[:, i]) for i in range(20)]) if t <= ts_old[-1] \
        else ms_old.to_pt(ms_old.flow(ms_old.red(ys_old[-1]), ts_old[-1], t))
    ktp0 = (d_old['KT']['tau1'], d_old['KT']['As'])
    if d_old['settings']['T'] == T:
        W = ms_old.W                            # same cutoff and reference: same basis of decaying deviations
elif start is not None:                         # brane tip on a regular solution: leading brane term added
    ms_on, d_on = start
    x_on = np.asarray(d_on['x'], float)
    state_fn, tip0, ktp0, kt_ref = branes.model_on_solution(ms_on, x_on, n)
    tau_star = branes.tau_star_on(ms_on, x_on, n)
elif brane:                                     # brane tip on analytic KS
    kt_ref = ks_kt(GS, M); ktp0 = kt_ref[1:]
    model = branes.model_tip(GS, M, n)
    tip0, tau_star = {k: v for k, v in model.items() if not k.startswith('_')}, model['_tau_star']
    state_fn = lambda t: branes.model_state(t, GS, M, n)
else:                                           # regular tip from analytic KS, perturbed
    kt_ref = ks_kt(GS, M); ktp0 = kt_ref[1:]
    tip0, delta0, perturb = ks_tip(GS, M), 0.03, args.perturb
    state_fn = lambda t: ks_state(t, GS, M)
if tau_star is not None:
    delta0 = 0.03 * tau_star
delta = args.delta if args.delta is not None else delta0

fixed = {'A0': tip0['A0'], 'a_2': 0.5}          # a_2 = 1/2: the Z2-symmetric truncation
if n is not None:
    fixed['p0'] = tip0['p0'] = -np.log(abs(n)) / 6
elif args.phi0 is not None:
    fixed['Phi0'] = tip0['Phi0'] = conv.phi_pt(args.phi0)
elif brane:
    fixed['p0'] = tip0['p0']
tip0['a_2'] = 0.5


def problem(delta):
    """the multiple-shooting problem with the tip series matched at delta; brane tips get cut points delta 3^k below
    tau = 0.7 (the solution varies on the brane scale near the tip)"""
    nodes, t = [], 3 * delta
    while brane and t < 0.7:
        nodes.append(t); t *= 3
    ms = MultiShoot(conv.P_PT, GS, T=T, delta=delta, fixed_tip=fixed, kt_ref=kt_ref, tol=args.tol,
                    uv_basis=W is None, tip='linear', tip_type=args.tip, tip_nodes=nodes)
    if W is not None:
        ms.W, ms.ndec = W, W.shape[1]
    return ms


t0 = time.time()
while True:
    ms = problem(delta)
    print('tip series matched at delta = %.4g; cut points: %s' % (delta, ' '.join('%.3g' % t for t in ms.nodes[1:-1])))
    print('unknown tip parameters: %s; fixed: %s' % (ms.unknown_tip, {k: float(v) for k, v in ms.fixed_tip.items()}), flush=True)
    if perturb > 0:
        rng = np.random.default_rng(2)
        change = lambda v: v + perturb * rng.standard_normal() * max(abs(v), 0.05)
        tip_p = {k: (v if k in fixed else change(v)) for k, v in tip0.items()}
        x0 = ms.guess_from_boundaries(tip_p, tuple(change(v) for v in ktp0), state_fn)
    else:
        x0 = ms.initial_guess(tip0, state_fn, ktp0)
    x, res = ms.solve(x0, maxit=args.maxit, rcond=args.rcond)
    ms.states(x)
    tail, where = ms.tip.tail(ms.delta)
    print('|residual| = %.2e, status: %s; last kept term of the tip series: %.1e (%s)' % (res, ms.status, tail, where), flush=True)
    if ms.status != 'converged' or tail <= args.tail:
        break
    # tip series not accurate enough at this delta: continue from the solution just found with delta halved
    tp, S, c, ktp = ms.unpack(x)
    ts_c, ys_c = ms.dense(x, npts=60)
    tip0 = {k: float(v) for k, v in tp.items()}
    state_fn = lambda t, ts_c=ts_c, ys_c=ys_c: np.array([np.interp(t, ts_c, ys_c[:, i]) for i in range(20)])
    ktp0, perturb, W, delta = (float(ktp[0]), float(ktp[1])), 0.0, ms.W, delta / 2

d = bvp_io.save(args.out, ms, x, {'residual': float(res), 'status': ms.status, 'tip_tail': float(tail)})
print('finished in %.0f s: nu = %.9g, Phi0 = %.8f, tau1 = %.8f' % (time.time() - t0, d['paper']['nu'], d['paper']['Phi0'], d['paper']['tau1']))
if ms.status != 'converged':
    print('WARNING: not converged to --tol %.0e; the saved result is not a solution.' % args.tol)
print('saved', args.out)
