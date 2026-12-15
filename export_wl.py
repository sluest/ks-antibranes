"""
Solutions for Mathematica, in the simplest form.

  python3 export_wl.py --files data/ks/regular.json=ks data/ks/antid3_Phi0_+0.3200.json=antiD3_Phi0_0.32
      -> mathematica/functions/<name>.wl : one solution each (to be used with mathematica/pt_equations.wl, see
         mathematica/README.md)

A solution file evaluates to a list of rules {A -> f_A, p -> f_p, ..., chi -> f_chi, P -> ..., Q -> 0}, where f_A ...
are numerical functions of t = tau on delta <= t <= T, with derivatives (f_A'[t], f_A''[t]), in the variables of the
Papadopoulos-Tseytlin ansatz (dictionary to the fields of the paper: ksthroat/bgh.py). Each is one quintic
Hermite interpolation (values, first and second derivatives on --npts points, uniform in log t) per piece of the
solver's grid; the piece is chosen by t. Values and derivatives come from integrating each piece from the solver's
cut-point state with the solver's own equations (in the fields of the paper); f'' is the solver's second
derivative at each point. (One interpolation across all pieces would turn the solver's mismatch at the cut
points, ~1e-10, into errors ~1e-10/h^2 in f'' on the interval next to each cut point.)
"""
import os, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--files', nargs='+', required=True, help='saved solutions as PATH=NAME')
ap.add_argument('--out-dir', default=os.path.join('mathematica', 'functions'))
ap.add_argument('--npts', type=int, default=160, help='points per piece (uniform in log t; default 160)')
ap.add_argument('--rtol', type=float, default=1e-12, help='integration tolerance')
args = ap.parse_args()

FUNCS = ['A', 'p', 'X', 'g', 'a', 'Phi', 'b', 'h1', 'h2', 'chi']

def wl(x):
    x = float(x)
    s = repr(x)
    if 'e' in s:
        m, e = s.split('e')
        s = '%s*^%d' % (m, int(e))
    return s


def pt_full(u, du, ddu, P, gs):
    """BGH (phi, phi', phi'') -> PT f, f', f'' (a = tanh y, g = -log cosh y, chi = 0)"""
    x, y, p, A, f, k, F, Ph = u
    dx, dy, dp, dA, df, dk, dF, dPh = du
    ddx, ddy, ddp, ddA, ddf, ddk, ddF, ddPh = ddu
    sg = np.sqrt(gs)
    e = np.exp(-2 * abs(y))
    a = np.tanh(y)
    s = 4 * e / (1 + e)**2                                       # sech^2 y = 1 - a^2, without cancellation
    g = -(abs(y) + np.log1p(e) - np.log(2))
    vals = [A, p, x, g, a, Ph + np.log(gs), -F / (sg * P) - 1, sg * (k + f) / 2, sg * (k - f) / 2, 0.0]
    d1 = [dA, dp, dx, -a * dy, s * dy, dPh, -dF / (sg * P), sg * (dk + df) / 2, sg * (dk - df) / 2, 0.0]
    d2 = [ddA, ddp, ddx, -(s * dy**2 + a * ddy), s * ddy - 2 * a * s * dy**2, ddPh, -ddF / (sg * P),
          sg * (ddk + ddf) / 2, sg * (ddk - ddf) / 2, 0.0]
    return np.array(vals), np.array(d1), np.array(d2)


def export(spec):
    from scipy.integrate import solve_ivp
    from ksthroat import bvp_io
    path, name = spec.split('=') if '=' in spec else (spec, os.path.splitext(os.path.basename(spec))[0])
    ms, d = bvp_io.load(path)
    x = np.asarray(d['x'], float)
    P, gs = float(ms.P), float(ms.gs)
    res = float(np.max(np.abs(ms.residual(x))))
    st = ms.states(x)
    tp = {k: float(v) for k, v in d['tip'].items()}
    tp.update({k: float(v) for k, v in d['fixed_tip'].items()})
    pieces = []
    for k in range(ms.K):
        rows = []
        a_, b_ = ms.nodes[k], ms.nodes[k + 1]
        z0 = ms.to_z(st[k], a_)

        def rhs(s_, z):
            t = np.exp(s_)
            d2 = ms.sys.rhs(t, z / ms.zscale(t))[8:]
            return np.concatenate([z[8:], z[8:] + t * t * d2])
        sol = solve_ivp(rhs, (np.log(a_), np.log(b_)), z0, method='DOP853', rtol=args.rtol,
                        atol=args.rtol * 1e-2 * max(1.0, float(np.max(np.abs(z0)))), dense_output=True)
        for s_ in np.linspace(np.log(a_), np.log(b_), args.npts):
            t = np.exp(s_)
            u = sol.sol(s_) / ms.zscale(t)
            du = ms.sys.rhs(t, u)
            rows.append((t,) + pt_full(u[:8], du[:8], du[8:], P, gs))
        pieces.append(rows)
    kind = 'regular tip (no branes)' if d['tip_type'] == 'regular' else \
        '%s tip, nu = |N_D3|/(gs M^2) = %.10g' % (d['tip_type'], d['paper']['nu'])
    hdr = ['(* %s: %s' % (name, kind),
           '   gs = %g, M = %g (P = %g, Q = 0); valid for %.6g <= t <= %g (delta = %.6g, T = %g)'
           % (gs, -4 * P, P, ms.delta, ms.T, ms.delta, ms.T),
           '   tau1 = %.10g, A_s = %.10g (KT at T: r0 = %.10g)' % (d['KT']['tau1'], d['KT']['As'], ms.r0),
           '   tip parameters: ' + ', '.join('%s = %.10g' % kv for kv in tp.items()),
           '   source: %s (multiple-shooting mismatch %.1e), exported by export_wl.py' % (path, res),
           '   Usage:  sol = Get["%s.wl"];  Plot[Phi[t] /. sol, {t, %.6g, %g}];  ptExpr["E00"] /. sol /. t -> 1.' % (name, ms.delta, ms.T),
           '   Data: one list per piece of the solver grid (cut points %s), each of rows' % ', '.join('%.6g' % v for v in ms.nodes),
           '   {t, values, first derivatives, second derivatives} of A, p, X, g, a, Phi, b, h1, h2, chi. *)']
    L = hdr + ['Module[{pieces = {']
    L.append(',\n'.join('{' + ',\n'.join('{%s, {%s}, {%s}, {%s}}' % (wl(t), ', '.join(map(wl, f)), ', '.join(map(wl, f1)),
                                                                    ', '.join(map(wl, f2))) for t, f, f1, f2 in rows) + '}'
                         for rows in pieces))
    L.append('}, ends, ips, k, mk},')
    L.append('  ends = pieces[[All, -1, 1]];')
    L.append('  k[x_] := Min[Length[ends], 1 + LengthWhile[ends, # < x &]];      (* piece containing x *)')
    L.append('  ips = Table[Interpolation[{{#[[1]]}, #[[2, i]], #[[3, i]], #[[4, i]]} & /@ pc, InterpolationOrder -> 5],')
    L.append('    {i, 10}, {pc, pieces}];')
    L.append('  mk[i_] := Module[{f, d},')
    L.append('    d[n_, x_?NumericQ] := Derivative[n][ips[[i, k[x]]]][x];')
    L.append('    f[x_?NumericQ] := d[0, x];')
    L.append('    f /: Derivative[n_Integer?Positive][f] := Function[x, d[n, x]];')
    L.append('    f];')
    L.append('  {A -> mk[1], p -> mk[2], X -> mk[3], g -> mk[4], a -> mk[5], Phi -> mk[6], b -> mk[7], h1 -> mk[8],')
    L.append('   h2 -> mk[9], chi -> mk[10], P -> %s, Q -> 0}]' % wl(P))
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, name + '.wl')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('%s -> %s: %s, %d pieces, mismatch %.1e' % (path, out, kind, len(pieces), res))


for spec in args.files:
    export(spec)
