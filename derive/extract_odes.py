"""
Reduce the 10d IIB equations on the PT ansatz to radial ODEs.

All equations are written as frame components (angle independent).
Convention fixed by the KS check:
  d(e^Phi *F3) = + F5^H3,  d(e^-Phi *H3) = - F5^F3,  dF5 = H3^F3.
Output: dict of named radial equations (expressions that must vanish), pickled.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # intermediate files are written next to the scripts
sys.path.insert(0, HERE); os.chdir(HERE)
import pickle, random
import sympy as sp
import ptansatz as pt
from forms import add, scale

geo = pt.build_geometry()
out = pickle.load(open('pt_equations.pkl', 'rb'))

special = {pt.th1: sp.pi / 3, pt.ph1: sp.Rational(1, 5), pt.th2: sp.pi / 4,
           pt.ph2: sp.Rational(2, 7), pt.psi: sp.pi / 6}


def frame_eq(form):
    return geo.to_frame(form)


eqs = {}
# Einstein: E_ab = R_ab - T_ab
for i in range(10):
    for j in range(i, 10):
        e = out['Ric'][i, j] - out['Tm'][i, j]
        eqs['E%d%d' % (i, j)] = e
eqs['dil'] = out['dil']
for name, L, R, sgn in [('F3eom', 'dstarF3', 'F5H3', 1), ('H3eom', 'dstarH3', 'F5F3', -1),
                        ('F5bianchi', 'dF5', 'H3F3', 1)]:
    res = add(out[L], scale(-sgn, out[R]))
    fr = frame_eq(res)
    for k, v in fr.items():
        eqs['%s%s' % (name, ''.join(map(str, k)))] = v

# evaluate at special angles and simplify
print('simplifying %d components ...' % len(eqs), flush=True)
red = {}
for k, v in eqs.items():
    w = sp.simplify(sp.expand(v.subs(special)))
    if w != 0:
        red[k] = w

# check angle independence numerically with random function values
random.seed(7)
fsubs = {}
for n in pt.names:
    for kder in range(3, 0, -1):
        fsubs[sp.Derivative(pt.F[n], (pt.tau, kder))] = sp.Float(random.uniform(-1, 1), 30)
    fsubs[pt.F[n]] = sp.Float(random.uniform(-1, 1), 30)
fsubs[pt.P] = sp.Float(0.37, 30)
bad = []
for k, w in red.items():
    a1 = sp.N(eqs[k].xreplace(fsubs).subs(special), 25)
    rnd = {s: sp.Float(random.uniform(0.3, 2.8), 30) for s in special}
    a2 = sp.N(eqs[k].xreplace(fsubs).subs(rnd), 25)
    if abs(a1 - a2) > 1e-15 * (1 + abs(a1)):
        bad.append((k, a1, a2))
print('angle-dependent components:', bad)

# group identical / proportional equations
uniq = []
for k, w in red.items():
    found = False
    for u in uniq:
        r = sp.simplify(w / red[u[0]])
        if r.is_number:
            u.append(k)
            found = True
            break
    if not found:
        uniq.append([k])
print('independent components:')
for u in uniq:
    print('  ', u)
pickle.dump({'red': red, 'groups': uniq}, open('pt_radial.pkl', 'wb'))
