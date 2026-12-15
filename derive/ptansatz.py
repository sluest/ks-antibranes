"""
Papadopoulos-Tseytlin ansatz in 10d IIB (Einstein frame) and the IIB equations on it.

Coordinates: x0..x3, tau, th1, ph1, th2, ph2, psi
Metric (Einstein frame):
  ds^2 = e^{2A+2p-X} dx^2 + e^{-6p-X} (dtau^2 + g5^2) + e^{X+g} (e1^2+e2^2)
         + e^{X-g} ((eps1 - a e1)^2 + (eps2 - a e2)^2)
Fluxes:
  B2 = h1 (eps1^eps2 + e1^e2) + chi (eps1^eps2 - e1^e2) + h2 (eps1^e2 - eps2^e1)
  F3 = P [ g5^(eps1^eps2 + e1^e2 - b (eps1^e2 - eps2^e1)) + b' dtau^(eps1^e1 + eps2^e2) ]
  F5 = (1+*) K e1^e2^eps1^eps2^g5
  Phi = dilaton
Equations (signs s1, s2 of the Chern-Simons terms are left as parameters):
  Einstein: R_ab = 1/2 dPhi dPhi + e^{-Phi}/4 (HH_ab - 1/12 eta H^2)
                   + e^{Phi}/4 (FF_ab - 1/12 eta F^2) + 1/96 F5F5_ab
  Dilaton : box Phi = e^{Phi}/12 F3^2 - e^{-Phi}/12 H^2
  F3 eom  : d(e^{Phi} *F3) = s1 F5 ^ H3
  H3 eom  : d(e^{-Phi} *H3) = s2 F5 ^ F3
  Bianchi : dF3 = 0,  dF5 = H3 ^ F3
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # intermediate files are written next to the scripts
sys.path.insert(0, HERE); os.chdir(HERE)
import pickle
import sympy as sp
from forms import Geometry, d, wedge, one_form, add, scale

tau = sp.Symbol('tau', real=True)
th1, ph1, th2, ph2, psi = sp.symbols('theta1 phi1 theta2 phi2 psi', real=True)
xs = sp.symbols('x0:4', real=True)
coords = list(xs) + [tau, th1, ph1, th2, ph2, psi]
P, Q = sp.symbols('P Q', real=True)

names = ['A', 'p', 'X', 'g', 'a', 'b', 'h1', 'h2', 'chi', 'Phi', 'K']
F = {n: sp.Function(n)(tau) for n in names}
A, p, X, g, a, b, h1, h2, chi, Phi, K = [F[n] for n in names]

# coordinate one-forms (indices into coords)
T, TH1, PH1, TH2, PH2, PSI = 4, 5, 6, 7, 8, 9
e1 = {TH1: 1}
e2 = {PH1: -sp.sin(th1)}
ep1 = {PH2: sp.sin(psi) * sp.sin(th2), TH2: sp.cos(psi)}
ep2 = {PH2: sp.cos(psi) * sp.sin(th2), TH2: -sp.sin(psi)}
g5 = {PSI: 1, PH1: sp.cos(th1), PH2: sp.cos(th2)}


def comb(*pairs):
    out = {}
    for c, f in pairs:
        for k, v in f.items():
            out[k] = out.get(k, 0) + c * v
    return out


def row(f):
    r = [0] * 10
    for k, v in f.items():
        r[k] = v
    return r


def build_geometry():
    E = []
    for mu in range(4):
        r = [0] * 10
        r[mu] = sp.exp(A + p - X / 2)
        E.append(r)
    r = [0] * 10
    r[T] = sp.exp(-3 * p - X / 2)
    E.append(r)
    E.append(row(comb((sp.exp((X + g) / 2), e1))))
    E.append(row(comb((sp.exp((X + g) / 2), e2))))
    E.append(row(comb((sp.exp((X - g) / 2), ep1), (-a * sp.exp((X - g) / 2), e1))))
    E.append(row(comb((sp.exp((X - g) / 2), ep2), (-a * sp.exp((X - g) / 2), e2))))
    E.append(row(comb((sp.exp(-3 * p - X / 2), g5))))
    return Geometry(coords, E, [-1, 1, 1, 1, 1, 1, 1, 1, 1, 1])


def of(f):
    return one_form(f)


def fluxes():
    E1, E2, P1, P2, G5 = of(e1), of(e2), of(ep1), of(ep2), of(g5)
    dT = {(T,): 1}
    w_a = add(wedge(P1, P2), wedge(E1, E2))           # eps1^eps2 + e1^e2
    w_b = add(wedge(P1, P2), scale(-1, wedge(E1, E2)))  # eps1^eps2 - e1^e2
    w_c = add(wedge(P1, E2), scale(-1, wedge(P2, E1)))  # eps1^e2 - eps2^e1
    w_d = add(wedge(P1, E1), wedge(P2, E2))           # eps1^e1 + eps2^e2
    B2 = add(scale(h1, w_a), scale(chi, w_b), scale(h2, w_c))
    H3 = d(B2, coords)
    F3 = scale(P, add(wedge(G5, add(w_a, scale(-b, w_c))), wedge(dT, scale(sp.diff(b, tau), w_d))))
    vol5 = wedge(E1, E2, P1, P2, G5)
    return B2, H3, F3, vol5


def build_equations():
    geo = build_geometry()
    B2, H3, F3, vol5 = fluxes()
    F5int = scale(K, vol5)
    F5 = add(F5int, geo.star(F5int))
    out = {'B2': B2, 'H3': H3, 'F3': F3, 'F5': F5}

    print('Ricci ...', flush=True)
    Ric = geo.ricci()
    print('fluxes in frame ...', flush=True)
    H3f, F3f, F5f = geo.to_frame(H3), geo.to_frame(F3), geo.to_frame(F5)
    HH, H2 = geo.FF(H3f)
    FFm, F2 = geo.FF(F3f)
    F5F5, _ = geo.FF(F5f)
    dPhi = [geo.Ed(i, Phi) for i in range(10)]
    eta = sp.diag(*geo.eta)
    Tm = sp.zeros(10, 10)
    for i in range(10):
        for j in range(10):
            Tm[i, j] = (sp.Rational(1, 2) * dPhi[i] * dPhi[j]
                        + sp.exp(-Phi) / 4 * (HH[i, j] - eta[i, j] * H2 / 12)
                        + sp.exp(Phi) / 4 * (FFm[i, j] - eta[i, j] * F2 / 12)
                        + F5F5[i, j] / 96)
    out['Ric'], out['Tm'] = Ric, Tm

    print('dilaton ...', flush=True)
    sqrtg = sp.exp(4 * (A + p - X / 2)) * sp.exp(2 * (-3 * p - X / 2)) * sp.exp(2 * X)  # times angular factor
    gtt = sp.exp(6 * p + X)
    box = sp.diff(sqrtg * gtt * sp.diff(Phi, tau), tau) / sqrtg
    out['dil'] = box - (sp.exp(Phi) / 12 * F2 - sp.exp(-Phi) / 12 * H2)

    print('form equations ...', flush=True)
    out['dstarF3'] = d(scale(sp.exp(Phi), geo.star(F3)), coords)
    out['F5H3'] = wedge(F5, H3)
    out['dstarH3'] = d(scale(sp.exp(-Phi), geo.star(H3)), coords)
    out['F5F3'] = wedge(F5, F3)
    out['dF3'] = d(F3, coords)
    out['dF5'] = d(F5, coords)
    out['H3F3'] = wedge(H3, F3)
    return geo, out


if __name__ == '__main__':
    import time
    t0 = time.time()
    geo, out = build_equations()
    print('done in %.1f s' % (time.time() - t0))
    with open('pt_equations.pkl', 'wb') as fh:
        pickle.dump(out, fh)
