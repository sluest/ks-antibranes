"""
Numerical form of the PT radial system.

Unknowns (10): A, p, X, g, a, Phi, b, h1, h2, chi.   K = Q + 2P(h1 + b h2) (F5 Bianchi, integrated).
Second-order equations used to solve for y'':
   E00, E55, E77, E99, E57 (metric), dil, F3eom, three H3eoms
Constraints (first order, must stay zero):
   Ham  = -4 E00 - E44 + 2 E55 + 2 E77 + E99
   H3c  = H3eom01235678
"""
import os
import json
import numpy as np
import sympy as sp

UNK = ['A', 'p', 'X', 'g', 'a', 'Phi', 'b', 'h1', 'h2', 'chi']
SECOND = ['E00', 'E55', 'E77', 'E99', 'E57', 'dil', 'F3eom01234689',
          'H3eom01234569', 'H3eom01234589', 'H3eom01234789']

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pt_numeric.json')   # written by derive/build_numeric.py


def load_equations():
    """the radial equations as sympy expressions (stored as text): 'M', 'rhs' (second-order equations M y'' = rhs),
    'Ham', 'H3c' (constraints), 'all' (every radial equation), in the symbols 'args' (values, first derivatives, P, Q)
    and 'sec' (second derivatives)"""
    with open(CACHE) as fh:
        o = json.load(fh)
    syms = {n: sp.Symbol(n) for n in o['args'] + o['sec']}
    expr = lambda e: sp.sympify(e, locals=syms)
    return {'args': [syms[n] for n in o['args']], 'sec': [syms[n] for n in o['sec']],
            'M': sp.Matrix([[expr(e) for e in row] for row in o['M']]), 'rhs': sp.Matrix([expr(e) for e in o['rhs']]),
            'Ham': expr(o['Ham']), 'H3c': expr(o['H3c']), 'all': {k: expr(v) for k, v in o['all'].items()}}

v0 = {n: sp.Symbol(n + '_0') for n in UNK}
v1 = {n: sp.Symbol(n + '_1') for n in UNK}
v2 = {n: sp.Symbol(n + '_2') for n in UNK}


class PTSystem:
    def __init__(self, P, Q, module='numpy'):
        data = load_equations()
        self.data = data
        self.P, self.Q = P, Q
        args = data['args']
        self._M = sp.lambdify(args, data['M'], module)
        self._rhs = sp.lambdify(args, data['rhs'], module)
        self._Ham = sp.lambdify(args, data['Ham'], module)
        self._H3c = sp.lambdify(args, data['H3c'], module)
        self._all = {k: sp.lambdify(args + data['sec'], v, module) for k, v in data['all'].items()}

    def rhs(self, t, y):
        """y = (f, f') for the 10 unknowns -> y'"""
        f, fp = y[:10], y[10:]
        dt = complex if np.iscomplexobj(y) else float      # complex y: complex-step derivatives (MultiShoot.jacobian)
        M = np.array(self._M(*f, *fp, self.P, self.Q), dtype=dt)
        r = np.array(self._rhs(*f, *fp, self.P, self.Q), dtype=dt).ravel()
        fpp = np.linalg.solve(M, r)
        return np.concatenate([fp, fpp])

    def constraints(self, y):
        f, fp = y[:10], y[10:]
        return (self._Ham(*f, *fp, self.P, self.Q), self._H3c(*f, *fp, self.P, self.Q))

    def residuals(self, f, fp, fpp):
        return {k: fn(*f, *fp, self.P, self.Q, *fpp) for k, fn in self._all.items()}
