"""
Singular tip (the endpoint of a family of anti-D3 solutions, eq. (singulartip) of the paper): series
solution of the BGH equations near tau = 0 and the tip interface used by multishoot.MultiShoot (tip='singular').
The leading order and the exponents L1, L2, L3 below are derived in derive/singular_tip.py.

Leading order (BGH fields x, y, p, A, f, k, F, Phi):
    x = log(tau)/2 + x0, y = log(tau) + y0, p = p0, A = (3/5) log(tau) + A0, Phi = -(1/5) log(tau) + Phi0,
    f = f0 + C tau^(7/5), k = k0, F = F1 tau^(6/5),
with e^(-12 p0 - 4 x0) = 42/25, e^(-2 y0) = 168/25, K0 = -2 P_B f0 = -e^(-6 p0) = n (anti-D3),
C^2 (7/5)^2 e^(-Phi0 - 2 x0 - 2 y0) / 4 = 7/50 (C < 0), F1 from the F equation.
Corrections: sum over exponents e = m/5 + k1 L1 + k2 L2 + k3 L3 (L1 = (-7 + sqrt385)/10 = 1.262, L2 = (-13 + sqrt673)/10
= 1.294, L3 = (-7 + sqrt1057)/10 = 2.551, the free modes), solved order by order: at weighted order e the coefficients
(x, y, p, A, Phi, k at tau^e, f at tau^(7/5 + e), F at tau^(6/5 + e)) solve M(e) c = -(residual), with M the
linearised operator (built here by unit perturbations); at e = L1, L2, L3 M is singular and c = amplitude s_j times
its null vector. Truncated at e <= EMAX.
Tip parameters: A0, p0 (n = -e^(-6 p0)), Phi0, k0, s1, s2, s3 (and a_2 = 1/2, the Z2 truncation, for multishoot.MultiShoot).
A0 enters only as an overall factor e^(4 A0) of the equations (the coefficients do not depend on it).
"""
import numpy as np
from .lagrangian import bgh_to_pt as _bgh_to_pt
from fractions import Fraction as Fr

L = np.array([(-7 + np.sqrt(385)) / 10, (-13 + np.sqrt(673)) / 10, (-7 + np.sqrt(1057)) / 10])
NAMES = ['x', 'y', 'p', 'A', 'f', 'k', 'F', 'Phi']
CLOG = [Fr(1, 2), Fr(1), Fr(0), Fr(3, 5), Fr(0), Fr(0), Fr(0), Fr(-1, 5)]     # coefficients of log(tau)
BETA = Fr(7, 5)                       # f - f0 ~ tau^(7/5)
OFF = {4: 7, 6: 6}                    # weighted order 0 of f at key 7/5 (in fifths: 7), F series offset 6/5 (6)
S_EQ = [2, 2, 2, 2, -5, 8, 2, 2]      # leading order of each equation (fifths): 4cA-2 = 2/5; f: -1; k: 8/5
# log G_a = 4p + 4A + LG[a] . fields, G_a = GC[a] e^(...)
GC = [1.0, 0.5, 6.0, -6.0, 0.25, 0.25, 0.5, 0.25]
LG = np.zeros((8, 8))
LG[:, 2] += 4; LG[:, 3] += 4
LG[4, [7, 0, 1]] += [-1, -2, -2]
LG[5, [7, 0, 1]] += [-1, -2, 2]
LG[6, [7, 0]] += [1, -2]


class Keys:
    """exponent keys (m, k1, k2, k3): value m * unit + k.L, all keys with value <= emax.
    kind 'log': series in powers tau^e with c log(tau) terms (unit 1/5, singular tip);
    kind 'exp': series in e^(e tau) with c tau terms , derivatives in tau"""

    def __init__(self, emax, unit=0.2, L=L, kind='log'):
        self.emax, self.unit, self.L, self.kind = emax, float(unit), np.asarray(L, float), kind
        L_ = self.L
        ks = []
        for k1 in range(int(emax / L_[0]) + 1):
            for k2 in range(int(emax / L_[1]) + 1):
                for k3 in range(int(emax / L_[2]) + 1):
                    base = k1 * L_[0] + k2 * L_[1] + k3 * L_[2]
                    if base > emax + 1e-12:
                        continue
                    for m in range(int((emax - base) / self.unit + 1e-9) + 1):
                        ks.append((m, k1, k2, k3))
        ks.sort(key=self.value)
        self.keys = ks
        self.idx = {k: i for i, k in enumerate(ks)}
        self.val = np.array([self.value(k) for k in ks])
        self.N = len(ks)
        I, J, K = [], [], []
        for i, a in enumerate(ks):
            for j, b in enumerate(ks):
                s = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])
                if s in self.idx:
                    I.append(i); J.append(j); K.append(self.idx[s])
        self.I, self.J, self.K = np.array(I), np.array(J), np.array(K)
        self._shift = {}

    def value(self, k):
        return k[0] * self.unit + k[1] * self.L[0] + k[2] * self.L[1] + k[3] * self.L[2]

    def shift(self, d):
        """index map for adding d fifths to every key (-1: dropped)"""
        if d not in self._shift:
            self._shift[d] = np.array([self.idx.get((k[0] + d, k[1], k[2], k[3]), -1) for k in self.keys])
        return self._shift[d]


class Ser:
    """sum_k v_k tau^(off/5 + value(key_k))"""
    __slots__ = ('K', 'off', 'v')

    def __init__(self, K, off, v):
        self.K, self.off, self.v = K, off, v

    @staticmethod
    def const(K, c, off=0):
        v = np.zeros(K.N); v[0] = c
        return Ser(K, off, v)

    def _align(self, o):
        if not isinstance(o, Ser):
            o = Ser.const(self.K, o)
        if self.off == o.off:
            return self.off, self.v, o.v
        lo, hi = (self, o) if self.off < o.off else (o, self)
        m = self.K.shift(hi.off - lo.off)
        w = np.zeros(self.K.N); ok = m >= 0
        w[m[ok]] = hi.v[ok]
        return (lo.off, lo.v, w) if lo is self else (lo.off, w, lo.v)

    def __add__(self, o):
        off, a, b = self._align(o)
        return Ser(self.K, off, a + b)
    __radd__ = __add__

    def __sub__(self, o):
        off, a, b = self._align(o)
        return Ser(self.K, off, a - b)

    def __rsub__(self, o):
        return (-1) * self + o

    def __neg__(self):
        return Ser(self.K, self.off, -self.v)

    def __mul__(self, o):
        if not isinstance(o, Ser):
            return Ser(self.K, self.off, self.v * o)
        K = self.K
        v = np.bincount(K.K, weights=self.v[K.I] * o.v[K.J], minlength=K.N)
        return Ser(K, self.off + o.off, v).compact()
    __rmul__ = __mul__

    def compact(self):
        """move the offset up to the smallest rational part m of the nonzero coefficients (keeps offsets tight, so
        that truncation at emax is relative to the true leading order)"""
        nz = np.nonzero(self.v)[0]
        if nz.size == 0:
            return self
        d = min(self.K.keys[i][0] for i in nz)
        if d == 0:
            return self
        m = self.K.shift(-d)
        w = np.zeros(self.K.N); ok = m >= 0
        w[m[ok]] = self.v[ok]
        return Ser(self.K, self.off + d, w)

    def at(self, off_target):
        """coefficient of tau^(off_target/5) (rational part only, keys (m, 0, 0, 0)) -- see coef"""
        return self.coef((off_target - self.off, 0, 0, 0))

    def coef(self, key):
        if key[0] < 0:
            return 0.0
        i = self.K.idx.get(key)
        return 0.0 if i is None else self.v[i]


def sexp(K, S0):
    """exp of a series with offset 0: e^(v0) sum_j (S - v0)^j / j!"""
    v0 = S0.v[0]
    R = Ser(K, 0, S0.v.copy()); R.v[0] = 0.0
    out = Ser.const(K, 1.0)
    term = Ser.const(K, 1.0)
    nz = K.val[R.v != 0]
    minpos = nz.min() if nz.size else np.inf
    for j in range(1, int(K.emax / max(minpos, 1e-9)) + 2):
        term = term * R * (1.0 / j)
        if not np.any(term.v):
            break
        out = out + term
    return out * np.exp(v0)


class Field:
    """kind 'log': c log(tau) + S (S with offset 0, or 6/5 for F); kind 'exp': c tau + S.
    c is given in lattice units (log coefficient = c * K.unit); the offset of S in units."""

    def __init__(self, c, S):
        self.c, self.S = Fr(c), S

    def d1(self):
        K = self.K = self.S.K
        e = K.val + self.S.off * K.unit
        if K.kind == 'exp':
            v = self.S.v * e
            if self.S.off == 0:
                v[0] += float(self.c) * K.unit
            return Ser(K, self.S.off, v).compact()
        d = int(round(1 / K.unit))
        v = self.S.v * e
        if self.S.off == 0:
            v[0] = float(self.c) * K.unit
        return Ser(K, self.S.off - d, v).compact()

    def d2(self):
        K = self.S.K
        e = K.val + self.S.off * K.unit
        if K.kind == 'exp':
            return Ser(K, self.S.off, self.S.v * e * e).compact()
        d = int(round(1 / K.unit))
        v = self.S.v * e * (e - 1)
        if self.S.off == 0:
            v[0] = -float(self.c) * K.unit
        return Ser(K, self.S.off - 2 * d, v).compact()


def expcomb(K, F, coef):
    """exp(sum_i coef_i phi_i) for the log-type fields (x, y, p, A, Phi): Ser with offset sum coef_i c_i"""
    c = sum(Fr(coef[i]).limit_denominator(100) * F[i].c for i in (0, 1, 2, 3, 7) if coef[i] != 0)
    S = Ser.const(K, 0.0)
    for i in (0, 1, 2, 3, 7):
        if coef[i] != 0:
            S = S + F[i].S * float(coef[i])
    off = c                                   # lattice units
    assert off.denominator == 1, off
    E = sexp(K, S)
    return Ser(K, int(off), E.v)


def equations(F, PB, want_N=False):
    """E_a (8 Ser, BGH order x y p A f k F Phi) and optionally E_N, for fields F (list of Field)"""
    K = F[0].S.K
    d1 = [f.d1() for f in F]
    d2 = [f.d2() for f in F]
    G, Gi = [], []
    cache = {}
    for a in range(8):
        key = tuple(LG[a])
        if key not in cache:
            cache[key] = (expcomb(K, F, LG[a]), expcomb(K, F, -LG[a]))
        e, ei = cache[key]
        G.append(e * GC[a]); Gi.append(ei * (1.0 / GC[a]))
    kin = []
    for a in range(8):
        s = Ser.const(K, 0.0, d1[a].off)
        for c in range(8):
            if LG[a][c]:
                s = s + d1[c] * LG[a][c]
        t = s * G[a] * d1[a] + G[a] * d2[a]
        for b in range(8):
            if LG[b][a]:
                t = t - (G[b] * d1[b] * d1[b]) * (0.5 * LG[b][a])
        kin.append(t)
    f, k, Fl = F[4].S, F[5].S, F[6].S
    # W = sum over terms coef * exp(Lw . fields)
    Q = f * (2 * PB) - f * Fl + k * Fl
    terms = []
    for Lw, coef, dcoef, ddcoef in (
            ({3: 4, 2: -2, 0: -2}, Ser.const(K, 1.0), {}, {}),
            ({3: 4, 2: 4, 1: 1}, Ser.const(K, 0.5), {}, {}),
            ({3: 4, 2: 4, 1: -1}, Ser.const(K, 0.5), {}, {}),
            ({3: 4, 2: 4, 0: -2}, Q * 0.5, {4: (Fl * (-1) + 2 * PB) * 0.5, 5: Fl * 0.5, 6: (k - f) * 0.5},
             {(4, 6): -0.5, (6, 4): -0.5, (5, 6): 0.5, (6, 5): 0.5})):
        lw = np.zeros(8)
        for i, v in Lw.items():
            lw[i] = v
        terms.append((lw, expcomb(K, F, lw), coef, dcoef, ddcoef))
    dW = []
    for b in range(8):
        s = None
        for lw, ex, coef, dcoef, dd in terms:
            c = coef * lw[b] if lw[b] else None
            if b in dcoef:
                c = dcoef[b] if c is None else c + dcoef[b]
            if c is not None:
                s = c * ex if s is None else s + c * ex
        dW.append(s)
    ddW = [[None] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(8):
            s = None
            for lw, ex, coef, dcoef, dd in terms:
                parts = []
                if (a, b) in dd:
                    parts.append(Ser.const(K, dd[(a, b)]))
                if b in dcoef and lw[a]:
                    parts.append(dcoef[b] * lw[a])
                if a in dcoef and lw[b]:
                    parts.append(dcoef[a] * lw[b])
                if lw[a] and lw[b]:
                    parts.append(coef * (lw[a] * lw[b]))
                if parts:
                    c = parts[0]
                    for p_ in parts[1:]:
                        c = c + p_
                    s = c * ex if s is None else s + c * ex
            ddW[a][b] = s
    E = []
    for a in range(8):
        dV = None
        for b in range(8):
            if dW[b] is None:
                continue
            t = None
            if ddW[a][b] is not None:
                t = dW[b] * ddW[a][b] * 2.0
            if LG[b][a]:
                u = dW[b] * dW[b] * (-LG[b][a])
                t = u if t is None else t + u
            if t is not None:
                t = t * Gi[b] * 0.125
                dV = t if dV is None else dV + t
        E.append(kin[a] - dV if dV is not None else kin[a])
    if not want_N:
        return E
    V = None
    T = None
    for b in range(8):
        if dW[b] is not None:
            t = dW[b] * dW[b] * Gi[b] * 0.125
            V = t if V is None else V + t
        t = G[b] * d1[b] * d1[b] * 0.5
        T = t if T is None else T + t
    return E, T - V


class SingularSeries:
    MODES = {(0, 1, 0, 0): 0, (0, 0, 1, 0): 1, (0, 0, 0, 1): 2}      # key -> amplitude index (or list of indices)

    def __init__(self, PB, p0, Phi0, k0, s=(0.0, 0.0, 0.0), emax=3.6, K=None, Mcache=None):
        self.K = K = K or Keys(emax + 1.41)           # (f's coefficients reach 7/5 beyond the truncation)
        # M(e) depends only on the leading order (p0, Phi0, k0), not on s or on the other coefficients: cached
        self.Mcache = {} if Mcache is None else Mcache
        self.bkey = (float(p0), float(Phi0), float(k0))
        self.emax, self.PB = emax, PB
        x0 = -(np.log(42 / 25) + 12 * p0) / 4
        y0 = -np.log(168 / 25) / 2
        K0 = -np.exp(-6 * p0)
        f0 = -K0 / (2 * PB)
        b = float(BETA)
        C = -np.sqrt(4 * (7 / 50) * np.exp(Phi0 + 2 * x0 + 2 * y0)) / b
        S = [Ser.const(K, v) for v in (x0, y0, p0, 0.0, f0, k0)] + [Ser.const(K, 0.0, 6), Ser.const(K, Phi0)]
        S[4].v[K.idx[(7, 0, 0, 0)]] = C
        self.S = S
        self.n = K0
        self._F1()
        self._orders(np.asarray(s, float))

    def fields(self):
        return [Field(CLOG[i] * 5, self.S[i]) for i in range(8)]

    def _res(self, e):
        """residuals of the 8 equations at weighted order e (key)"""
        E = equations(self.fields(), self.PB)
        return np.array([E[a].coef((S_EQ[a] + e[0] - E[a].off, e[1], e[2], e[3])) for a in range(8)]), E

    def _slot(self, i, e):
        """(series index, key) of the coefficient of field i at weighted order e"""
        return i, ((e[0] + OFF.get(i, 0) if i == 4 else e[0]), e[1], e[2], e[3])

    def _set(self, i, e, val):
        j, key = self._slot(i, e)
        self.S[j].v[self.K.idx[key]] = val

    def _get(self, i, e):
        j, key = self._slot(i, e)
        return self.S[j].v[self.K.idx[key]]

    def _F1(self):
        e = (0, 0, 0, 0)
        r0 = self._res(e)[0][6]
        self._set(6, e, 1.0)
        r1 = self._res(e)[0][6]
        self._set(6, e, -r0 / (r1 - r0))
        self.res0 = self._res(e)[0]                  # leading-order residuals (should vanish)

    def _M(self, e):
        key = self.bkey + (e,)
        if key not in self.Mcache:
            self.Mcache[key] = self.matrix(e)[0]
        return self.Mcache[key]

    def matrix(self, e):
        r0, _ = self._res(e)
        M = np.zeros((8, 8))
        for i in range(8):
            old = self._get(i, e)
            self._set(i, e, old + 1.0)
            M[:, i] = self._res(e)[0] - r0
            self._set(i, e, old)
        return M, r0

    def _orders(self, s):
        K = self.K
        self.free_modes = {}
        self.log = []
        modes = self.MODES
        for e in K.keys[1:]:
            ev = K.value(e)
            if ev > self.emax + 1e-12:
                break
            # keys reachable for f must exist
            if (e[0] + 7, e[1], e[2], e[3]) not in K.idx:
                continue
            r, _ = self._res(e)
            scale = np.max(np.abs(self.res_scale())) if not hasattr(self, '_sc') else self._sc
            self._sc = scale
            if e in modes:
                M = self._M(e)
                U, sv, Vh = np.linalg.svd(M)
                idx = modes[e] if isinstance(modes[e], (list, tuple)) else [modes[e]]
                c = np.zeros(8)
                for j, ia in enumerate(idx):                 # null vectors: the last len(idx) rows of Vh
                    nv = Vh[-1 - j] / Vh[-1 - j][np.argmax(np.abs(Vh[-1 - j]))]
                    c += s[ia] * nv
                self.free_modes[e] = (Vh[-len(idx):], sv[-len(idx)] / sv[0], np.max(np.abs(r)) / scale)
            elif np.max(np.abs(r)) <= 1e-15 * scale:
                continue
            else:
                M = self._M(e)
                c = np.linalg.solve(M, -r)
            for i in range(8):
                self._set(i, e, self._get(i, e) + c[i])
            self.log.append((e, ev, np.max(np.abs(r)) / scale))

    def res_scale(self):
        E = equations(self.fields(), self.PB)
        return np.array([np.max(np.abs(E[a].v)) for a in range(8)])

    # ---- evaluation ----
    def value(self, i, t):
        """field i and its tau-derivative at t (A without A0)"""
        return series_value(self.K, self.S[i], float(self.fields()[i].c) * self.K.unit, t)

    def tail(self, t, width=0.8):
        return series_tail(self.K, self.S, self.emax, t, width)


def series_value(K, S, c, t):
    """c log(t) + sum v t^e (kind 'log') or c t + sum v e^(e t) (kind 'exp'), and the t-derivative"""
    e = K.val + S.off * K.unit
    if K.kind == 'exp':
        ex = np.exp(e * t)
        return c * t + S.v @ ex, c + (S.v * e) @ ex
    tp = t ** e
    return c * np.log(t) + S.v @ tp, c / t + (S.v * e) @ (tp / t)


def series_tail(K, Slist, emax, t, width=0.8):
    """largest term with exponent within `width` of the truncation (estimate of the truncation error)"""
    sel = (K.val > emax - width) & (K.val <= emax + 1e-12)
    out = 0.0
    for S in Slist:
        e = K.val + S.off * K.unit
        term = np.exp(e[sel] * t) if K.kind == 'exp' else t ** e[sel]
        out = max(out, np.max(np.abs(S.v[sel]) * term * np.maximum(1, np.abs(e[sel]))))
    return out


def bgh_to_pt(vals, ders, P, gs):
    """BGH (x, y, p, A, f, k, F, Phi_B) values and tau-derivatives -> PT 20-state (lagrangian.bgh_to_pt)"""
    return _bgh_to_pt(np.concatenate([np.asarray(vals), np.asarray(ders)]), P, gs)


def dy_dpar_from_dphi(tip, t):
    """d(PT 20-state)/d(FREE) from a tip's phi_at/dphi_dpar (complex step through the conversion)"""
    u0 = tip.phi_at(t); D = tip.dphi_dpar(t); h = 1e-30
    return np.array([_bgh_to_pt(u0 + 1j * h * D[:, j], tip.P, tip.gs).imag / h for j in range(D.shape[1])]).T


_PFUNC = None


def _pcall(task):
    return _PFUNC(task)


def _pmap(f, tasks):
    """[f(t) for t in tasks] in PTKS_WORKERS forked processes (serial if 1)"""
    import os
    w = int(os.environ.get('PTKS_WORKERS', '1'))
    if w <= 1 or len(tasks) < 2:
        return [f(t) for t in tasks]
    import multiprocessing as mpr
    global _PFUNC
    _PFUNC = f
    try:
        with mpr.get_context('fork').Pool(min(w, len(tasks))) as pool:
            return pool.map(_pcall, tasks, chunksize=1)
    finally:
        _PFUNC = None


class TipSingular:
    """multishoot.MultiShoot tip interface: FREE, solve(par), phi_at(delta), dphi_dpar(delta) (BGH state; y_at, dy_dpar: PT),
    tail(delta), res, last"""
    FREE = ['A0', 'p0', 'Phi0', 'k0', 's1', 's2', 's3', 'a_2']

    def __init__(self, P, gs, emax=3.6):
        self.P, self.gs, self.PB = float(P), float(gs), -np.sqrt(gs) * float(P)
        self.emax = emax
        self.K = Keys(emax + 1.41)
        self.res, self.last = 0.0, None
        self._cache = {}
        self._Mcache = {}
        self._D = None

    def _series(self, par):
        key = tuple(float(par[k]) for k in ('p0', 'Phi0', 'k0', 's1', 's2', 's3'))
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            if len(self._Mcache) > 4000:
                self._Mcache.clear()
            self._cache[key] = SingularSeries(self.PB, *key[:3], s=key[3:], emax=self.emax, K=self.K,
                                              Mcache=self._Mcache)
        return self._cache[key]

    def solve(self, par, tol=None, verbose=False):
        self.par = {k: float(v) for k, v in par.items()}
        self.ser = self._series(self.par)
        self.res = 0.0
        self.last = dict(self.par)
        return self.ser

    def phi_at(self, t, par=None):
        """BGH state (phi, phi') (16) of the series at tau = t"""
        par = self.par if par is None else par
        ser = self._series(par)
        vals, ders = zip(*[ser.value(i, t) for i in range(8)])
        vals = list(vals); vals[3] += par['A0']
        return np.array(list(vals) + list(ders), float)

    def y_at(self, t, par=None):
        """PT 20-state at tau = t"""
        u = self.phi_at(t, par)
        return bgh_to_pt(u[:8], u[8:], self.P, self.gs)

    def dphi_dpar(self, t, h=1e-6):
        """d(BGH state at t)/d(FREE) by central differences in the tip parameters; the 2 x 7 series builds run in
        parallel (PTKS_WORKERS forked processes, as multishoot.MultiShoot.pmap); the last result is reused for the same
        parameters and t"""
        key = (tuple(sorted(self.par.items())), t, h)
        if self._D is not None and self._D[0] == key:
            return self._D[1].copy()
        tasks = []
        for j, name in enumerate(self.FREE):
            if name == 'a_2':
                continue
            for sgn in (1, -1):
                pp = dict(self.par); pp[name] += sgn * h
                tasks.append((j, sgn, pp))
        us = _pmap(lambda task: self.phi_at(t, task[2]), tasks)
        D = np.zeros((16, len(self.FREE)))
        for (j, sgn, _), u in zip(tasks, us):
            D[:, j] += sgn * u / (2 * h)
        self._D = (key, D.copy())
        return D

    def dy_dpar(self, t):
        return dy_dpar_from_dphi(self, t)

    def tail(self, t):
        return self.ser.tail(t), 'singular series'
