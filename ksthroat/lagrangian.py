"""
1d action of the Z2-truncated PT system in BGH variables (bgh.py), its equations of motion (BGHSystem: the
right-hand side integrated by multishoot.MultiShoot), and the conversions between the PT and the BGH state.

  phi = (x, y, p, A, f, k, F, Phi_B),   I = - int dtau [ (1/2N) G_ab phi'^a phi'^b + N V ],   V = (1/8) G^ab dW_a dW_b
  E_a = dI/dphi^a = (G_ab phi'^b)' - (1/2) d_a G_bc phi'^b phi'^c - d_a V          (N = 1)
  E_N = dI/dN     = (1/2) G_ab phi'^a phi'^b - V
Identity: E_N' = phi'^a E_a.  A source E_a = lam J_a means  phi''^a = (on-shell value) + lam G^ab J_b.

Dictionary (bgh.py): x = X, y = artanh a, f = (h1 - h2)/sqrt(gs), k = (h1 + h2)/sqrt(gs), F = -sqrt(gs) P (1 + b),
Phi_B = Phi - log gs, P_B = -sqrt(gs) P.

States: PT y = (f, f') of the 10 PT functions (20 numbers; g and chi follow from the Z2 relations), BGH
u = (phi, phi') (16 numbers). The equations are integrated in BGH form: in the PT form, terms of size tau^-4 cancel
to O(1) near a = +-1 (tau^2 Phi'' is wrong by 2e-8 at tau = 1e-4 and 4e-5 at 1e-6 in double precision), whereas
the BGH form (exponentials of y) is exact to 1e-15 at every tau.
"""
import numpy as np
import sympy as sp
from . import bgh
from .pt_odes import UNK

_s = bgh._s
_PB = bgh._P
_Gd = bgh._Gd
_V = sum(sp.diff(bgh._W, s)**2 / g for s, g in zip(_s, _Gd)) / 8
_G = sp.lambdify((_s, _PB), _Gd, 'numpy')
_dG = sp.lambdify((_s, _PB), [[sp.diff(g, s) for g in _Gd] for s in _s], 'numpy')     # _dG[a][b] = d_a G_bb
_dV = sp.lambdify((_s, _PB), [sp.diff(_V, s) for s in _s], 'numpy')
_Vf = sp.lambdify((_s, _PB), _V, 'numpy')
I = {n: UNK.index(n) for n in UNK}
NAMES = bgh.NAMES


def pt_to_bgh(y, P, gs, one_plus_a=None):
    """PT state y (20) -> BGH state u = (phi, phi') (16). one_plus_a: 1 + a computed without cancellation (a tip
    series without its constant term), used for y = artanh a = (log(1 + a) - log(1 - a))/2 near a = -1."""
    y = np.asarray(y)
    v, d = y[:10], y[10:]
    sg = np.sqrt(gs)
    a, da = v[I['a']], d[I['a']]
    if one_plus_a is None:
        yv = np.arctanh(a)
        dy = da / (1 - a * a)
    else:
        yv = (np.log(one_plus_a) - np.log(2 - one_plus_a)) / 2
        dy = da / (one_plus_a * (2 - one_plus_a))
    return np.array([v[I['X']], yv, v[I['p']], v[I['A']], (v[I['h1']] - v[I['h2']]) / sg,
                     (v[I['h1']] + v[I['h2']]) / sg, -sg * P * (1 + v[I['b']]), v[I['Phi']] - np.log(gs),
                     d[I['X']], dy, d[I['p']], d[I['A']], (d[I['h1']] - d[I['h2']]) / sg,
                     (d[I['h1']] + d[I['h2']]) / sg, -sg * P * d[I['b']], d[I['Phi']]])


def bgh_to_pt(u, P, gs):
    """BGH state u = (phi, phi') (16) -> PT state (20): a = tanh y, g = -log cosh y, chi = 0. Complex u allowed."""
    u = np.asarray(u)
    x, y, p, A, f, k, F, Ph = u[:8]
    dx, dy, dp, dA, df, dk, dF, dPh = u[8:]
    sg = np.sqrt(gs)
    a = np.tanh(y); da = (1 - a * a) * dy
    g = -(abs(y.real) + np.log1p(np.exp(-2 * abs(y.real))) - np.log(2)) if np.isrealobj(u) else -np.log(np.cosh(y))
    dg = -a * dy
    b = -F / (sg * P) - 1; db = -dF / (sg * P)
    h1 = sg * (k + f) / 2; dh1 = sg * (dk + df) / 2
    h2 = sg * (k - f) / 2; dh2 = sg * (dk - df) / 2
    return np.array([A, p, x, g, a, Ph + np.log(gs), b, h1, h2, 0 * a, dA, dp, dx, dg, da, dPh, db, dh1, dh2, 0 * a])


class BGHSystem:
    """Equations of motion in BGH variables as a first-order system for u = (phi, phi') (16):
        phi'' = G^-1 [ d_a V + (1/2) d_a G_bc phi'^b phi'^c - d_c G_ab phi'^c phi'^b + extra_a ],
    extra: an optional source J-vector (E_a = extra_a), see the module docstring. Complex u allowed (complex-step
    derivatives). EN(u) is the Hamiltonian constraint E_N (zero on solutions)."""

    def __init__(self, P, gs):
        self.P, self.gs = P, gs
        self.PB = -np.sqrt(gs) * P

    def ddphi(self, phi, dphi, extra=None):
        dt = np.result_type(phi, dphi, float)
        G = np.array(_G(phi, self.PB), dt)
        dG = np.array(_dG(phi, self.PB), dt)                   # dG[c, b] = d_c G_bb
        r = np.array(_dV(phi, self.PB), dt) + 0.5 * dG @ (dphi**2) - (dG.T @ dphi) * dphi
        if extra is not None:
            r = r + extra
        return r / G

    def rhs(self, t, u):
        return np.concatenate([u[8:], self.ddphi(u[:8], u[8:])])

    def EN(self, u):
        phi, dphi = u[:8], u[8:]
        return 0.5 * np.array(_G(phi, self.PB), np.result_type(u, float)) @ dphi**2 - _Vf(phi, self.PB)


def to_bgh(y, ypp, P, gs):
    """PT state y = (f, f') (20) and f'' (10) -> phi, phi', phi'' (BGH), P_B"""
    v = y[:10]; d = y[10:]; dd = ypp
    sg = np.sqrt(gs)
    a, da, dda = v[I['a']], d[I['a']], dd[I['a']]
    out = []
    for w, ww in ((v, 0), (d, 1), (dd, 2)):
        h1, h2, b, X, p, A, Ph = (w[I[n]] for n in ('h1', 'h2', 'b', 'X', 'p', 'A', 'Phi'))
        if ww == 0:
            yv = np.arctanh(a)
        elif ww == 1:
            yv = da / (1 - a * a)
        else:
            yv = dda / (1 - a * a) + 2 * a * da**2 / (1 - a * a)**2
        F = -sg * P * ((1 if ww == 0 else 0) + b)
        Ph_B = Ph - np.log(gs) if ww == 0 else Ph
        out.append(np.array([X, yv, p, A, (h1 - h2) / sg, (h1 + h2) / sg, F, Ph_B]))
    return out[0], out[1], out[2], -sg * P


def E(phi, dphi, ddphi, PB):
    """E_a (8) and E_N"""
    G = np.array(_G(phi, PB), float)
    dG = np.array(_dG(phi, PB), float)          # dG[c, b] = d_c G_bb
    Ea = dG.T @ dphi * dphi + G * ddphi - 0.5 * dG @ (dphi**2) - np.array(_dV(phi, PB), float)
    EN = 0.5 * G @ dphi**2 - float(_Vf(phi, PB))
    return Ea, EN


def G_diag(phi, PB):
    return np.array(_G(phi, PB), float)


def source_to_pt(s, y, P, gs):
    """shift s^a of phi''^a (BGH) -> shift of the PT second derivatives (10; g and chi: 0, the Z2 solver
    reconstructs them)"""
    a = y[I['a']]
    sg = np.sqrt(gs)
    out = np.zeros(10, np.result_type(np.asarray(s), np.asarray(y), float))
    out[I['X']] = s[0]
    out[I['a']] = (1 - a * a) * s[1]
    out[I['p']] = s[2]
    out[I['A']] = s[3]
    out[I['h1']] = sg * (s[4] + s[5]) / 2
    out[I['h2']] = sg * (s[5] - s[4]) / 2
    out[I['b']] = -s[6] / (sg * P)
    out[I['Phi']] = s[7]
    return out


def ypp_lagrangian(y, P, gs, extra=None):
    """PT second derivatives (10) from the Euler-Lagrange equations E_a = extra_a (extra: BGH J-vector, default 0),
    i.e.  phi'' = G^-1 (d_a V + (1/2) d_a G_bc phi'^b phi'^c - d_c G_ab phi'^c phi'^b + extra_a);
    g and chi follow the Z2 relations (a^2 + e^{2g} = 1, chi = 0). Works for complex y (complex-step derivatives).
    Differs from the PT equations only where E_N != 0."""
    v, d = y[:10], y[10:]
    sg = np.sqrt(gs)
    a, da = v[I['a']], d[I['a']]
    yv, dy = np.arctanh(a), da / (1 - a * a)
    phi = [v[I['X']], yv, v[I['p']], v[I['A']], (v[I['h1']] - v[I['h2']]) / sg, (v[I['h1']] + v[I['h2']]) / sg,
           -sg * P * (1 + v[I['b']]), v[I['Phi']] - np.log(gs)]
    dphi = np.array([d[I['X']], dy, d[I['p']], d[I['A']], (d[I['h1']] - d[I['h2']]) / sg,
                     (d[I['h1']] + d[I['h2']]) / sg, -sg * P * d[I['b']], d[I['Phi']]])
    PB = -sg * P
    G = np.array(_G(phi, PB))
    dG = np.array(_dG(phi, PB))                     # dG[c, b] = d_c G_bb
    rhs = np.array(_dV(phi, PB)) + 0.5 * dG @ (dphi**2) - (dG.T @ dphi) * dphi
    if extra is not None:
        rhs = rhs + extra
    s = rhs / G                                     # phi''
    out = np.zeros(10, dtype=s.dtype)
    out[I['X']] = s[0]
    out[I['a']] = (1 - a * a) * s[1] - 2 * a * da**2 / (1 - a * a)
    out[I['p']] = s[2]
    out[I['A']] = s[3]
    out[I['h1']] = sg * (s[4] + s[5]) / 2
    out[I['h2']] = sg * (s[5] - s[4]) / 2
    out[I['b']] = -s[6] / (sg * P)
    out[I['Phi']] = s[7]
    g, dg = v[I['g']], d[I['g']]
    # Z2: e^{2g} = 1 - a^2  ->  g'' from differentiating twice
    out[I['g']] = -(a * out[I['a']] + da**2) / (1 - a * a) - 2 * (a * da)**2 / (1 - a * a)**2
    return out
