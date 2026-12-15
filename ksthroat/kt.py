"""
Klebanov-Tseytlin solution in PT variables (exact), alpha'=1:
  r = r0 e^{tau/3},  h = h_inf + 54 gs P^2 (tau - tau1 + 3/4) e^{-4 tau/3} / r0^4
  e^X = h^{1/2} r^2/6,  e^{-6p-X} = h^{1/2} r^2/9,  e^{2A+2p-X} = h^{-1/2} e^{2 As}
  h1 = gs P (tau - tau1),  a = b = g = h2 = chi = 0,  Phi = log gs,   Q = 0
"""
import numpy as np
import sympy as sp
tau = sp.Symbol('tau', real=True)
r0, tau1, hinf, As, gs, P = sp.symbols('r0 tau1 h_inf A_s g_s P', real=True)


def kt_functions(r0=r0, tau1=tau1, hinf=hinf, As=As, gs=gs, P=P):
    r = r0 * sp.exp(tau / 3)
    h = hinf + 54 * gs * P**2 * (tau - tau1 + sp.Rational(3, 4)) * sp.exp(-4 * tau / 3) / r0**4
    X = sp.log(h) / 2 + sp.log(r**2 / 6)
    p = -(sp.log(h) / 2 + sp.log(r**2 / 9) + X) / 6
    A = (-sp.log(h) / 2 + 2 * As - 2 * p + X) / 2
    z = sp.Integer(0)
    return {'A': A, 'p': p, 'X': X, 'g': z, 'a': z, 'b': z, 'h1': gs * P * (tau - tau1),
            'h2': z, 'chi': z, 'Phi': sp.log(gs)}



class KTRef:
    """fast numerical KT (values and first derivatives of the PT functions) with fixed P, gs, h_inf = 0"""

    def __init__(self, P, gs):
        from .pt_odes import UNK
        f = kt_functions(r0=r0, tau1=tau1, hinf=0, As=As, gs=gs, P=P)
        ex = [f[n] for n in UNK] + [sp.diff(f[n], tau) for n in UNK]
        self.y = sp.lambdify((tau, r0, tau1, As), ex, 'numpy')

    def __call__(self, t, r0, tau1, As):
        return np.array([float(np.broadcast_to(v, ())) for v in self.y(t, r0, tau1, As)])


if __name__ == '__main__':
    import mpmath as mp
    from .pt_odes import PTSystem, UNK
    mp.mp.dps = 40
    vals = dict(r0=sp.Rational(7, 5), tau1=sp.Rational(1, 3), hinf=sp.Rational(0), As=sp.Rational(1, 7),
                gs=sp.Rational(3, 10), P=sp.Rational(-1, 2))
    f = kt_functions(**vals)
    S = PTSystem(mp.mpf(-0.5), mp.mpf(0), module='mpmath')
    for t0 in [2, 5, 9]:
        F = [mp.mpf(sp.N(f[n].subs(tau, t0), 45)) for n in UNK]
        Fp = [mp.mpf(sp.N(sp.diff(f[n], tau).subs(tau, t0), 45)) for n in UNK]
        Fpp = [mp.mpf(sp.N(sp.diff(f[n], tau, 2).subs(tau, t0), 45)) for n in UNK]
        res = S.residuals(F, Fp, Fpp)
        print('tau=%d max residual %s' % (t0, mp.nstr(max(abs(x) for x in res.values()), 3)))
    vals['hinf'] = sp.Rational(1, 3)
    f = kt_functions(**vals)
    t0 = 3
    F = [mp.mpf(sp.N(f[n].subs(tau, t0), 45)) for n in UNK]
    Fp = [mp.mpf(sp.N(sp.diff(f[n], tau).subs(tau, t0), 45)) for n in UNK]
    Fpp = [mp.mpf(sp.N(sp.diff(f[n], tau, 2).subs(tau, t0), 45)) for n in UNK]
    print('with h_inf != 0: max residual', mp.nstr(max(abs(x) for x in S.residuals(F, Fp, Fpp).values()), 3))
