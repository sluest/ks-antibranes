"""
Minimal exterior-calculus / Cartan-frame engine (sympy).

Forms are dicts {sorted tuple of indices: sympy expr}.
Coordinate-basis forms use coordinate indices; frame-basis forms use frame indices.
Geometry is given by a vielbein E[a, mu] (theta^a = E[a,mu] dx^mu) and a diagonal eta.
"""
import itertools
import sympy as sp


def _sort_sign(idx):
    """Sort a tuple of indices; return (sign, sorted_tuple) or (0, None) if repeated."""
    idx = list(idx)
    if len(set(idx)) < len(idx):
        return 0, None
    sign = 1
    # bubble sort to count transpositions
    for i in range(len(idx)):
        for j in range(len(idx) - 1 - i):
            if idx[j] > idx[j + 1]:
                idx[j], idx[j + 1] = idx[j + 1], idx[j]
                sign = -sign
    return sign, tuple(idx)


def add(*forms):
    out = {}
    for F in forms:
        for k, v in F.items():
            out[k] = out.get(k, 0) + v
    return clean(out)


def scale(c, F):
    return clean({k: c * v for k, v in F.items()})


def clean(F):
    return {k: v for k, v in F.items() if v != 0}


def wedge(*forms):
    out = forms[0]
    for B in forms[1:]:
        res = {}
        for I, a in out.items():
            for J, b in B.items():
                s, K = _sort_sign(I + J)
                if s == 0:
                    continue
                res[K] = res.get(K, 0) + s * a * b
        out = clean(res)
    return out


def d(F, coords):
    """Exterior derivative of a coordinate-basis form."""
    res = {}
    for I, f in F.items():
        for mu, x in enumerate(coords):
            if mu in I:
                continue
            df = sp.diff(f, x)
            if df == 0:
                continue
            s, K = _sort_sign((mu,) + I)
            res[K] = res.get(K, 0) + s * df
    return clean(res)


def one_form(coeffs):
    """coeffs: dict {coord index: expr} -> 1-form"""
    return clean({(k,): v for k, v in coeffs.items()})


class Geometry:
    def __init__(self, coords, E, eta):
        self.coords = list(coords)
        self.n = len(coords)
        self.E = sp.Matrix(E)            # E[a, mu]
        self.Einv = self.E.inv()          # Einv[mu, a]  (dx^mu = Einv[mu,a] theta^a)
        self.Einv = self.Einv.applyfunc(sp.simplify)
        self.eta = list(eta)
        # frame 1-forms in coordinates and coordinate 1-forms in frame
        self.theta = [one_form({mu: self.E[a, mu] for mu in range(self.n) if self.E[a, mu] != 0})
                      for a in range(self.n)]
        self.dx_frame = [clean({(a,): self.Einv[mu, a] for a in range(self.n)})
                         for mu in range(self.n)]
        self.dtheta_coord = [clean({(mu,): self.Einv[mu, a] for mu in range(self.n)})
                             for a in range(self.n)]  # unused helper

    # --- basis changes -------------------------------------------------
    def to_frame(self, F):
        res = {}
        for I, f in F.items():
            w = {(): 1}
            for mu in I:
                w = wedge(w, self.dx_frame[mu])
            for K, v in w.items():
                res[K] = res.get(K, 0) + f * v
        return clean(res)

    def from_frame(self, F):
        res = {}
        for A, f in F.items():
            w = {(): 1}
            for a in A:
                w = wedge(w, self.theta[a])
            for K, v in w.items():
                res[K] = res.get(K, 0) + f * v
        return clean(res)

    # --- Hodge star ----------------------------------------------------
    def star_frame(self, F):
        """(*w)_{B} = (1/p!) w^{A} eps_{A B}, eps_{0..n-1} = +1."""
        res = {}
        full = set(range(self.n))
        for A, f in F.items():
            B = tuple(sorted(full - set(A)))
            s, _ = _sort_sign(A + B)
            etaf = 1
            for a in A:
                etaf *= self.eta[a]
            res[B] = res.get(B, 0) + s * etaf * f
        return clean(res)

    def star(self, F):
        return self.from_frame(self.star_frame(self.to_frame(F)))

    # --- frame derivative ------------------------------------------------
    def Ed(self, a, f):
        return sum(self.Einv[mu, a] * sp.diff(f, self.coords[mu]) for mu in range(self.n)
                   if self.Einv[mu, a] != 0)

    # --- curvature -----------------------------------------------------
    def structure(self):
        n = self.n
        C = [[[0] * n for _ in range(n)] for _ in range(n)]  # C[a][b][c] = C^a_{bc}
        for a in range(n):
            dth = self.to_frame(d(self.theta[a], self.coords))
            for (b, c), v in dth.items():
                C[a][b][c] = v
                C[a][c][b] = -v
        self.C = C
        return C

    def connection(self):
        n = self.n
        C = self.C
        Cl = lambda a, b, c: self.eta[a] * C[a][b][c]
        om = [[[0] * n for _ in range(n)] for _ in range(n)]  # om[a][b][c] = omega^a_{bc}
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    w = sp.Rational(1, 2) * (Cl(a, b, c) + Cl(b, c, a) - Cl(c, a, b))
                    om[a][b][c] = self.eta[a] * w
        self.om = om
        return om

    def ricci(self):
        """R_{bd} = R^a_{bad},
        R^a_{bcd} = E_c(om^a_{bd}) - E_d(om^a_{bc}) + om^a_{ec} om^e_{bd}
                    - om^a_{ed} om^e_{bc} + om^a_{be} C^e_{cd}"""
        self.structure()
        self.connection()
        n, om, C = self.n, self.om, self.C
        Ric = sp.zeros(n, n)
        for b in range(n):
            for dd in range(b, n):
                tot = 0
                for a in range(n):
                    c = a
                    t = self.Ed(c, om[a][b][dd]) - self.Ed(dd, om[a][b][c])
                    for e in range(n):
                        t += om[a][e][c] * om[e][b][dd] - om[a][e][dd] * om[e][b][c] \
                             + om[a][b][e] * C[e][c][dd]
                    tot += t
                Ric[b, dd] = tot
                Ric[dd, b] = tot
        self.Ric = Ric
        return Ric

    # --- contractions of frame-basis forms -------------------------------
    def FF(self, F):
        """For a frame p-form F returns (T, F2) with
        T[a,b] = F_{a P..} F_b^{P..} (sum over all orderings of P..),  F2 = F_{A} F^{A} (all orderings)."""
        n = self.n
        T = sp.zeros(n, n)
        F2 = 0
        p = None
        for A, f in F.items():
            p = len(A)
            etaf = 1
            for x in A:
                etaf *= self.eta[x]
            F2 += etaf * f * f
        if p is None:
            return T, 0
        F2 *= sp.factorial(p)
        # T_ab = (p-1)! * sum over sorted rest R of F_{aR} F_{bR} eta^R
        for A, f in F.items():
            for i, a in enumerate(A):
                R = A[:i] + A[i + 1:]
                sa = (-1) ** i
                etaR = 1
                for x in R:
                    etaR *= self.eta[x]
                for B, g in F.items():
                    for j, b in enumerate(B):
                        if B[:j] + B[j + 1:] != R:
                            continue
                        sb = (-1) ** j
                        T[a, b] += sa * sb * etaR * f * g
        T *= sp.factorial(p - 1)
        return T, F2
