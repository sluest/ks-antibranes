"""Last step of the derivation: the radial equations in numerical form.

Reads pt_radial.pkl (extract_odes.py) and pt_constraint.pkl (constraint.py) and writes ksthroat/pt_numeric.json, which the
solver loads (ksthroat/pt_odes.py): the second-order equations as M y'' = rhs, the zero-energy constraint Ham and
the first-order H3 constraint, as expressions (text) in the values and first derivatives of the ten functions.
"""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
import sympy as sp
import ptansatz as pt

UNK = ['A', 'p', 'X', 'g', 'a', 'Phi', 'b', 'h1', 'h2', 'chi']
SECOND = ['E00', 'E55', 'E77', 'E99', 'E57', 'dil', 'F3eom01234689',
          'H3eom01234569', 'H3eom01234589', 'H3eom01234789']
v0 = {n: sp.Symbol(n + '_0') for n in UNK}
v1 = {n: sp.Symbol(n + '_1') for n in UNK}
v2 = {n: sp.Symbol(n + '_2') for n in UNK}


def to_symbols(expr):
    tau, F = pt.tau, pt.F
    Kexpr = pt.Q + 2 * pt.P * (F['h1'] + F['b'] * F['h2'])
    e = expr.subs(F['K'], Kexpr).doit()
    e = e.xreplace({sp.Derivative(F[n], (tau, 2)): v2[n] for n in UNK})
    e = e.xreplace({sp.Derivative(F[n], tau): v1[n] for n in UNK})
    return e.xreplace({F[n]: v0[n] for n in UNK})


red = pickle.load(open('pt_radial.pkl', 'rb'))['red']
con = pickle.load(open('pt_constraint.pkl', 'rb'))
eqs = [to_symbols(red[k]) for k in SECOND]
sec = [v2[n] for n in UNK]
data = {'args': [v0[n] for n in UNK] + [v1[n] for n in UNK] + [pt.P, pt.Q],
        'M': sp.Matrix([[sp.diff(e, s) for s in sec] for e in eqs]),
        'rhs': sp.Matrix([-e.subs({s: 0 for s in sec}) for e in eqs]),
        'Ham': to_symbols(con['Ham']), 'H3c': to_symbols(red['H3eom01235678']),
        'all': {k: to_symbols(v) for k, v in red.items()}, 'sec': sec}
text = {'args': [str(a) for a in data['args']], 'sec': [str(a) for a in data['sec']],
        'M': [[str(e) for e in row] for row in data['M'].tolist()], 'rhs': [str(e) for e in data['rhs']],
        'Ham': str(data['Ham']), 'H3c': str(data['H3c']), 'all': {k: str(v) for k, v in data['all'].items()}}
out = os.path.join(HERE, '..', 'ksthroat', 'pt_numeric.json')
with open(out, 'w') as fh:
    json.dump(text, fh, indent=1)
print('written', os.path.normpath(out))
