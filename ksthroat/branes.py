"""
Branes at the tip of KS.

Charge n: the F5 flux function K = Q + 2P(h1 + b h2) changes by n at every tau. In KS, K > 0; D3-branes
(positive tension, same orientation as the charge dissolved in the flux) have n > 0, anti-D3-branes n < 0.

BPS D3-branes smeared on the S^3 at tau = 0 (exact): KS with h1 -> h1 + n/(2P) (an equal shift of BGH's f and k)
and the warp-factor integral I(tau) -> I + dI, all other PT functions unchanged. Since I' is proportional to
K in KS (the flux sources the warp factor),
    dI(tau) = -n int_tau^infty I'_KS / K_KS  > 0,       dI ~ 1/tau at small tau (smeared D3s on S^3).
(n < 0 in this formula gives negative tension, not anti-D3-branes.)
BGH's constant: Y7 = n / (2 P sqrt(g_s)) (shift of f and k).
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad
from . import ks_analytic as ka
from .pt_odes import UNK

_dt = [sp.lambdify((ka.t, ka.I_, ka.gs_, ka.M_), sp.diff(ka._E[n], ka.t), 'numpy') for n in UNK]
_dI = [sp.lambdify((ka.t, ka.I_, ka.gs_, ka.M_), sp.diff(ka._E[n], ka.I_), 'numpy') for n in UNK]
_Ip = sp.lambdify(ka.t, ka._Iprime, 'numpy')
_K = sp.lambdify((ka.t, ka.gs_, ka.M_), 2 * (-ka.M_ / 4) * (ka._E['h1'] + ka._E['b'] * ka._E['h2']), 'numpy')


def _ratio(t, gs, M):
    if t > 30:                      # I'/K ~ e^{-4t/3}: negligible
        return 0.0
    return _Ip(t) / _K(t, gs, M)


def dI_per_n(t, gs, M):
    """dI / n at tau = t and its tau-derivative"""
    val = -(quad(_ratio, t, t + 5, args=(gs, M), epsabs=1e-15, epsrel=1e-12, limit=200)[0]
                    + quad(_ratio, t + 5, 40, args=(gs, M), epsabs=1e-15, epsrel=1e-12, limit=200)[0])
    return val, _ratio(t, gs, M)


def bps_d3_state(t, gs, M, n):
    """exact 20-component PT state of KS + smeared BPS D3-branes of charge n"""
    d, dp = dI_per_n(t, gs, M)
    Iv, Ipv = ka.I(t) + n * d, _Ip(t) + n * dp
    v = np.array([float(f(t, Iv, gs, M)) for f in ka._val])
    der = np.array([float(a(t, Iv, gs, M) + b(t, Iv, gs, M) * Ipv) for a, b in zip(_dt, _dI)])
    v[UNK.index('h1')] += n / (2 * (-M / 4))
    return np.concatenate([v, der])


def bps_d3_mode(t, gs, M, h=1e-6):
    """linear BPS D3 perturbation of KS at tau = t, per unit n (central difference of the exact family)"""
    return (bps_d3_state(t, gs, M, h) - bps_d3_state(t, gs, M, -h)) / (2 * h)


def d3_coefficients(K, gs, M, n, t_d=1e-3):
    """tip coefficients c<f><k> (k <= K) of exact KS + BPS D3-branes of charge n > 0, in the D3-tip ansatz
        f = L_f log tau + sum_k c<f><k> tau^k,   L = 1/2, 0, 1/2, 1 for A, p, X, g
    (for tests of the brane tip expansion). Series in sympy; two nonlocal constants numerically:
    I0 = I(0) of KS, and d = constant term of dI/n,  dI/n = -r/tau + d + O(tau)."""
    t = ka.t
    P = -sp.Rational(M).limit_denominator(1000) / 4 if not isinstance(M, sp.Basic) else -M / 4
    gsr, Mr = sp.nsimplify(gs), sp.nsimplify(M)
    Kks = 2 * (-Mr / 4) * (ka._E['h1'] + ka._E['b'] * ka._E['h2'])
    ratio = sp.series(ka._Iprime / Kks.subs({ka.gs_: gsr, ka.M_: Mr}), t, 0, K + 2).removeO()
    rm2 = ratio.coeff(t, -2)
    assert ratio.coeff(t, -1) == 0, 'log term in dI'
    reg = sp.expand(ratio - rm2 / t**2)
    Ireg = sp.integrate(reg, t)                                  # int_0^t of the regular part
    d = dI_per_n(t_d, gs, M)[0] + float(rm2) / t_d - float(Ireg.subs(t, t_d))
    I0 = ka.I(0.0)
    Iks = sp.Float(I0, 20) + sp.integrate(sp.series(ka._Iprime, t, 0, K + 2).removeO(), t)
    Itot = Iks + sp.nsimplify(n) * (-rm2 / t + sp.Float(d, 20) + Ireg)
    L = {'A': sp.Rational(1, 2), 'p': 0, 'X': sp.Rational(1, 2), 'g': 1}
    out = {}
    for f, e in ka._E.items():
        e = e.subs({ka.gs_: gsr, ka.M_: Mr, ka.I_: Itot})
        s = sp.series(e - L.get(f, 0) * sp.log(t), t, 0, K + 1).removeO()
        for k in range(K + 1):
            out['c%s%d' % (f, k)] = float(s.coeff(t, k))
    out['ch10'] += float(n) / (2 * float(-Mr / 4))
    out['cQ0'] = 0.0
    out['_d'], out['_r'] = d, float(rm2)
    return out


# ---- model (starting guess, not a solution) ------------------------------------------------------------
C_D3 = 4 * 12**(2 / 3)       # warp factor of smeared D3-branes at the tip: h -> h + C_D3 n / tau + O(1)


def model_state(t, gs, M, n):
    """Starting guess for brane tips (not a solution). n = brane charge: n > 0 D3, n < 0 anti-D3 (tension |n|).
    KS with the leading brane term added to the warp factor, h = h_KS + C_D3 |n| / tau (i.e. I -> I + dI with
    dI = C_D3 |n| / (2^(2/3) gs M^2 tau)), and the charge in h1 (h1 -> h1 + n/(2P)); all other functions are
    those of KS. For D3 the exact BPS solution adds the whole n dI(tau); the model keeps only its 1/tau term, so
    it differs from it by O(n) away from the tip."""
    norm = 2**(2 / 3) * gs * M**2
    Iv = ka.I(t) + C_D3 * abs(n) / (norm * t)
    Ipv = float(_Ip(t)) - C_D3 * abs(n) / (norm * t**2)
    v = np.array([float(f(t, Iv, gs, M)) for f in ka._val])
    der = np.array([float(a(t, Iv, gs, M) + b(t, Iv, gs, M) * Ipv) for a, b in zip(_dt, _dI)])
    v[UNK.index('h1')] += n / (2 * (-M / 4))
    return np.concatenate([v, der])


def model_tip(gs, M, n):
    """tip parameters of the D3 / anti-D3 tip (names of TipSolverLinear.free_names('d3'), same for 'antid3') for
    model_state: KS values, and
    from log h = log(C n / tau) + tau/tau* - (tau/tau*)^2/2 + ...,  tau* = C n / h0 (h0 = KS warp factor at
    tau = 0):  p_1 = -1/(6 tau*) (KS: p = -log(h)/6 - log(tau)/6 + ...); a_2 = 1/2 as in KS"""
    h0 = 2**(2 / 3) * gs * M**2 * ka.I(0.0)
    ts = C_D3 * abs(n) / h0
    t = 1e-7
    y = model_state(t, gs, M, n)
    return {'A0': y[UNK.index('A')] - 0.5 * np.log(t), 'p0': -np.log(abs(n)) / 6, 'Phi0': float(np.log(gs)),
            'h20': 0.0, 'h1_1': -gs * M / 12, 'p_1': -1 / (6 * ts), 'f2': 0.0, 'g_2': -1 / 3,
            'a_2': 0.5, '_tau_star': ts}


# ---- model on a numerical regular solution (starting guess, not a solution) ----------------------------------
def _on_solution_data(ms, x):
    """regular-tip solution x of ms: y(t) (20-vector; tip series below ms.delta, the dense pieces above, the flow of
    the equations beyond T) and the regular part of the warp factor at the tip, A_w(0) = A0 + 5 p0/2"""
    from .action import dense
    tp = ms.unpack(x)[0]
    ms.tip.solve(tp, tol=1e-14)
    sols = dense(ms, x)
    yT = sols[-1].sol(ms.T)

    def y_of(t):
        if t < ms.delta:
            return np.asarray(ms.tip.y_at(t), float)
        if t <= ms.T:
            k = min(max(int(np.searchsorted(ms.nodes, t, side='right')) - 1, 0), ms.K - 1)
            return np.asarray(ms.to_pt(sols[k].sol(t)), float)
        return np.asarray(ms.to_pt(ms.flow(yT, ms.T, t)), float)
    return y_of, float(tp['A0']) + 2.5 * float(tp['p0']), tp


def tau_star_on(ms, x, n):
    """tau* = C_D3 |n| / h0 with h0 = e^{-4 A_w(0)} of the regular solution x (as model_tip, with the solution's
    tip warp factor instead of that of analytic KS; the normalisation of A is the solution's)"""
    return C_D3 * abs(n) * np.exp(4 * _on_solution_data(ms, x)[1])


def model_on_solution(ms, x, n, cut=None):
    """Starting guess for a brane tip on a numerical regular solution x of ms (e.g. KS_1), as model_state
    does on analytic KS: the brane term added to the warp factor, h -> h + C_D3 |n| / tau, with h = e^{-4 A_w}
    (A_w = A + p - X/2) of the solution, i.e. log h -> log h + delta:  A += delta/6, p -= delta/6, X += delta/2
    (from the KS form of the PT functions), and the charge in h1 (h1 += n/(2P)); everything else is the solution's.
    Tip parameters: those of model_tip, with Phi0 and h1_1 of the solution, A0 from the model state at tau = 1e-7,
    p0 = -log|n|/6 and p_1 = -1/(6 tau*), tau* = tau_star_on.  cut: the brane term is multiplied by e^{-tau/cut}
    (the bare C|n|/tau dominates the warp factor in the UV, where h ~ tau e^{-4 tau/3}, and makes a poor guess at large
    T; None: no cut, as model_state). Returns (state_fn, tip parameters, (tau1, A_s), kt_ref)."""
    y_of, Aw0, tp = _on_solution_data(ms, x)
    P, gs, M = ms.P, ms.gs, -4 * ms.P
    ih1 = UNK.index('h1')

    def state(t):
        y = y_of(t).copy()
        Aw, dAw = y[0] + y[1] - y[2] / 2, y[10] + y[11] - y[12] / 2
        h, dh = np.exp(-4 * Aw), -4 * dAw * np.exp(-4 * Aw)
        w, dw = (1.0, 0.0) if cut is None else (np.exp(-t / cut), -np.exp(-t / cut) / cut)
        br = C_D3 * abs(n) / t * w
        dbr = C_D3 * abs(n) * (dw / t - w / t ** 2)
        dl, ddl = np.log1p(br / h), (dh + dbr) / (h + br) - dh / h
        y[0] += dl / 6; y[1] -= dl / 6; y[2] += dl / 2
        y[10] += ddl / 6; y[11] -= ddl / 6; y[12] += ddl / 2
        y[ih1] += n / (2 * P)
        return y

    ts = C_D3 * abs(n) * np.exp(4 * Aw0)
    tip = {k: v for k, v in model_tip(gs, M, n).items() if not k.startswith('_')}
    t = 1e-7
    tip.update({'A0': state(t)[0] - 0.5 * np.log(t), 'p0': -np.log(abs(n)) / 6, 'Phi0': float(tp['Phi0']),
                'h1_1': float(tp['h1_1']), 'p_1': -1 / (6 * ts)})
    ktp = ms.unpack(x)[3]
    return state, tip, (float(ktp[0]), float(ktp[1])), ms.kt_ref
