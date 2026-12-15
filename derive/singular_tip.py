"""Singular tip: its leading behaviour and the exponents of perturbations around it.

  python3 derive/singular_tip.py        (about 10 seconds)

The singular tip is the endpoint of each family of anti-D3 solutions (eq. (singulartip) of the paper). With u = log tau,
    x = u/2 + x0,  y = u + y0,  p = p0,  A = (3/5) u + A0,  Phi = -(1/5) u + Phi0,
    f = f0 + C tau^(7/5),  k = k0,  F = F1 tau^(6/5),
    e^(-12 p0 - 4 x0) = 42/25,  e^(-2 y0) = 168/25,  4 P^2 f0^2 e^(-4 x0) = 42/25,
    C^2 (7/5)^2 e^(-Phi0 - 2 x0 - 2 y0) / 4 = 7/50.
This script
  1. inserts this ansatz into the equations of motion of the one-dimensional action (ksthroat/bgh.py) and prints the
     leading order of each equation and of the zero-energy constraint, which must vanish;
  2. linearises around it with perturbations proportional to tau^lambda and prints the determinant of the resulting
     matrix M(lambda) in factorised form, with its roots;
  3. evaluates the linearised zero-energy constraint on the null vectors of M; a root whose null vector violates
     it (lambda = -2/5) is not a perturbation of a solution.
The roots (-7 + sqrt(385))/10, (-13 + sqrt(673))/10 and (-7 + sqrt(1057))/10 are the exponents of the free modes of the
tip series (ksthroat/tip_singular.py). The complex pair (-7 +- i sqrt(119))/10 gives the spiral of the families of
anti-D3 solutions: |nu - nu_*| shrinks by e^(-7 pi / sqrt(119)) = 0.1332 from one turning point to the next.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sympy as sp
from ksthroat import bgh

R = sp.Rational
cA, cP = R(3, 5), R(-1, 5)                 # coefficients of log tau in A and Phi
beta = 4 + cP - 4 * cA                     # f - f0 ~ tau^beta, beta = 7/5
gF = 1 - cP                                # F ~ tau^(6/5)
# the constants; p0, Phi0 and P can be chosen freely (the results do not depend on them)
p0, Phi0, P = R(1), R(0), R(2739, 10000)
x0 = -(sp.log(R(42, 25)) + 12 * p0) / 4
y0 = -sp.log(R(168, 25)) / 2
f0 = -sp.sqrt(R(42, 25) * sp.exp(4 * x0)) / (2 * P)          # K(0) = -2 P f0 < 0: anti-D3 charge
k0 = -f0 / 2                                                  # any constant
C = sp.sqrt(4 * R(7, 50) * sp.exp(Phi0 + 2 * x0 + 2 * y0)) / beta

x_, y_, p_, A_, f_, k_, F_, Ph_ = fields = list(bgh._s)
G, W = bgh._Gd, bgh._W
V = sum(sp.diff(W, s) ** 2 / g for s, g in zip(fields, G)) / 8
u, eps, lam, F1 = sp.symbols('u epsilon lambda F1')
v = sp.symbols('v_x v_y v_p v_A v_f v_k v_F v_Phi')
E = sp.exp


def ansatz(F1_value, perturbed):
    e = eps if perturbed else 0
    return {x_: u / 2 + x0 + e * v[0] * E(lam * u), y_: u + y0 + e * v[1] * E(lam * u), p_: p0 + e * v[2] * E(lam * u),
            A_: cA * u + e * v[3] * E(lam * u), f_: f0 + C * E(beta * u) + e * v[4] * E((beta + lam) * u),
            k_: k0 + e * v[5] * E(lam * u), F_: F1_value * E(gF * u) + e * v[6] * E((gF + lam) * u),
            Ph_: cP * u + Phi0 + e * v[7] * E(lam * u)}


def derivatives(phi):
    """first and second derivatives with respect to tau of the ansatz, written in u = log tau"""
    d1 = {s: E(-u) * sp.diff(phi[s], u) for s in fields}
    d2 = {s: E(-2 * u) * (sp.diff(phi[s], u, 2) - sp.diff(phi[s], u)) for s in fields}
    return d1, d2


def equation(s, phi):
    """equation of motion of the field s: (G_s s')' - (1/2) d_s G_b b'^2 - d_s V"""
    d1, d2 = derivatives(phi)
    a = fields.index(s)
    kin = (sum(sp.diff(G[a], c) * d1[c] for c in fields) * d1[s] + G[a] * d2[s]
           - R(1, 2) * sum(sp.diff(G[b], s) * d1[fields[b]] ** 2 for b in range(8)))
    return (kin - sp.diff(V, s)).subs(bgh._P, P).subs(phi)


def constraint(phi):
    """zero-energy constraint (1/2) G_b b'^2 - V"""
    d1, _ = derivatives(phi)
    return (R(1, 2) * sum(G[b] * d1[fields[b]] ** 2 for b in range(8)) - V).subs(bgh._P, P).subs(phi)


def leading(expr, power):
    """coefficient of tau^power in expr; also the powers of tau below it that occur (there should be none)"""
    expr = sp.powsimp(sp.expand((expr * E(-power * u)).rewrite(sp.exp)), combine='exp')
    keep, lower = [], set()
    for term in sp.Add.make_args(sp.expand(expr)):
        ex = sp.simplify(sum((sp.diff(fac.args[0], u) for fac in sp.Mul.make_args(term) if fac.func == sp.exp), sp.Integer(0)))
        if ex == 0:
            keep.append(term)
        elif sp.re(sp.N(ex.subs(lam, 0))) < -1e-12:
            lower.add(ex)
    return sp.Add(*keep), lower


# leading power of tau of each equation
power = {x_: 4 * cA - 2, y_: 4 * cA - 2, p_: 4 * cA - 2, A_: 4 * cA - 2, Ph_: 4 * cA - 2,
         f_: 4 * cA - 2 + beta - cP - 3, k_: 4 * cA - cP - 1, F_: 4 * cA - 2}

# ---- 1. the ansatz solves the equations at leading order ----------------------------------------------------------
lead, lower = leading(equation(F_, ansatz(F1, False)), power[F_])
F1_value = sp.solve(sp.simplify(lead), F1)[0]
print('1. leading order of the equations (coefficient of the leading power of tau; must vanish)')
print('   F equation fixes F1 = %s' % sp.nsimplify(sp.simplify(F1_value)))
background = ansatz(F1_value, False)
for s in fields:
    lead, lower = leading(equation(s, background), power[s])
    print('   %-4s %s%s' % (s, sp.simplify(lead), '   lower powers present: %s' % lower if lower else ''))
lead, lower = leading(constraint(background), 4 * cA - 2)
print('   zero-energy constraint: %s' % sp.simplify(lead))

# ---- 2. perturbations proportional to tau^lambda -------------------------------------------------------------------
phi = ansatz(F1_value, True)
rows = []
for s in fields:
    lin, lower = leading(sp.diff(equation(s, phi), eps).subs(eps, 0), power[s] + lam)
    rows.append([sp.diff(lin, vi) for vi in v])
M = sp.Matrix(rows).applyfunc(lambda z: sp.nsimplify(sp.simplify(z)))
det = sp.factor(sp.simplify(M.det()))
print('2. det M(lambda) = %s' % det)
roots = []
for factor, multiplicity in sp.factor_list(det)[1]:
    if factor.has(lam):
        for r in sp.solve(factor, lam):
            roots.append(r)
            print('   %-28s = %-22s multiplicity %d' % (r, complex(sp.N(r)), multiplicity))

# ---- 3. zero-energy constraint on the null vectors -----------------------------------------------------------------
lin, lower = leading(sp.diff(constraint(phi), eps).subs(eps, 0), 4 * cA - 2 + lam)
row = [sp.diff(lin, vi) for vi in v]
print('3. linearised zero-energy constraint on the null vector(s) of M(lambda)')
for r in roots:
    Mn = np.array(M.subs(lam, r).evalf(30), complex)
    _, sv, Vh = np.linalg.svd(Mn)
    null = [Vh[-1 - i].conj() for i in range(int(np.sum(sv < 1e-9 * sv[0])))]
    rn = np.array([complex(sp.N(c.subs(lam, r), 30)) for c in row])
    values = [abs(rn @ n) for n in null]
    print('   lambda = %-42s %s%s' % (complex(sp.N(r)), ', '.join('%.1e' % val for val in values),
                                       '   violated' if max(values) > 1e-6 else ''))
print('e^(-7 pi / sqrt(119)) = %.4f' % np.exp(-7 * np.pi / np.sqrt(119)))
