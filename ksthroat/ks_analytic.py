"""
Analytic KS in PT variables for general g_s and M (alpha' = 1, epsilon = 1), numerical evaluation.

  ks_state(t, gs, M)  -> 20-vector (values and first derivatives of A, p, X, g, a, Phi, b, h1, h2, chi)
  ks_tip(gs, M)       -> KS values of the tip parameters (of tip_linear.TipSolverLinear.FREE)
  ks_kt(gs, M)        -> (r0, tau1, A_s) of the KT solution that KS approaches at large tau
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad
from .pt_odes import UNK

t, gs_, M_, I_, Ip_ = sp.symbols('tau g_s M I Iprime', positive=True)


def _expressions():
    K = (sp.sinh(2 * t) - 2 * t)**sp.Rational(1, 3) / (2**sp.Rational(1, 3) * sp.sinh(t))
    C = K / 2
    h = gs_ * M_**2 * 2**sp.Rational(2, 3) * I_
    L4 = -sp.log(h) / 2
    Ltt = sp.log(h) / 2 + sp.log(C / (3 * K**3))
    Lm = sp.log(h) / 2 + sp.log(C * sp.cosh(t) / 2)
    Lp = sp.log(h) / 2 + sp.log(C * sp.sinh(t)**2 / (2 * sp.cosh(t)))
    X = (Lm + Lp) / 2
    g = (Lp - Lm) / 2
    p = -(Ltt + X) / 6
    A = (L4 - 2 * p + X) / 2
    f = (t * sp.coth(t) - 1) * (sp.cosh(t) - 1) / (2 * sp.sinh(t))
    k = (t * sp.coth(t) - 1) * (sp.cosh(t) + 1) / (2 * sp.sinh(t))
    return {'A': A, 'p': p, 'X': X, 'g': g, 'a': -1 / sp.cosh(t), 'Phi': sp.log(gs_), 'b': -t / sp.sinh(t),
            'h1': -gs_ * M_ * (f + k) / 4, 'h2': -gs_ * M_ * (k - f) / 4, 'chi': sp.Integer(0)}


_E = _expressions()
_Iprime = -(t * sp.coth(t) - 1) / sp.sinh(t)**2 * (sp.sinh(2 * t) - 2 * t)**sp.Rational(1, 3)
_val = [sp.lambdify((t, I_, gs_, M_), _E[n], 'numpy') for n in UNK]
_der = [sp.lambdify((t, I_, gs_, M_), sp.diff(_E[n], t) + sp.diff(_E[n], I_) * _Iprime, 'numpy') for n in UNK]


def _integrand(x):
    if x > 20:
        return 4 * 2**(-1 / 3) * (x - 1) * np.exp(-4 * x / 3)
    return (x / np.tanh(x) - 1) / np.sinh(x)**2 * (np.sinh(2 * x) - 2 * x)**(1 / 3)


def I(x):
    return (quad(_integrand, x, x + 20, epsabs=1e-15, epsrel=1e-13, limit=200)[0]
            + quad(_integrand, x + 20, np.inf, limit=200)[0])


def ks_state(x, gs, M):
    Iv = I(x)
    return np.array([float(f(x, Iv, gs, M)) for f in _val] + [float(f(x, Iv, gs, M)) for f in _der])


def ks_warp(x, gs, M):
    return 2**(2 / 3) * gs * M**2 * I(x)


def ks_tip(gs, M):
    I0 = I(0.0)
    A0 = sp.limit(_E['A'] - sp.Rational(2, 3) * sp.log(t), t, 0)
    p0 = sp.limit(_E['p'] + sp.log(t) / 6, t, 0)
    sub = {I_: I0, gs_: gs, M_: M}
    return {'A0': float(A0.subs(sub)), 'p0': float(p0.subs(sub)), 'Phi0': float(np.log(gs)),
            'h1_1': -gs * M / 12,  # h1 = -g_s M (f+k)/4 with f+k = tau/3 + O(tau^3)
            'a_2': 0.5, 'b_2': 1 / 6, 'Phi_2': 0.0, 'g_2': -1 / 3,
            # tip_linear: k = h1 + h2, f = h1 - h2;  h1 = -gs M (tau/12 + tau^3/45 ..), h2 = -gs M (tau/12 - 7 tau^3/360 ..)
            'k3': -gs * M / 360, 'f3': -gs * M / 24}


def ks_kt(gs, M):
    return (float(np.sqrt(3 / 2**(5 / 3))), 1.0, 0.0)
