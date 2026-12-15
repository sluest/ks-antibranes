"""
Arithmetic of truncated series in t with rational exponents, for inserting the tip ansatz into the PT
equations numerically (exact up to rounding; no sampling, no fit).

Ser: a sum of terms c_m t^(off + m) for each offset class off in [0, 1) (rational), m = lo, lo+1, ... The
coefficients are known for m < top (top = index of the first unknown coefficient; the ansatz is cut at t^K, so
products and exponentials are known only up to a computable power: a product is known up to
min(top1 + lo2, top2 + lo1), with lo the lowest stored power; leading coefficients that are exactly zero are
dropped when a series is built from given coefficients). Coefficient arrays have a leading batch
axis (shape (B, n)), so several coefficient sets (e.g. complex-step directions) are evaluated in one pass.

LogSer: L log t + S (S a Ser with powers >= 0), for A, p, X, g. Only linear combinations and exp are allowed;
exp(L log t + S) = t^L exp(S).

Supported: +, -, * (with numbers, Ser, LogSer as allowed), integer powers >= 0, exp. This is all the PT
equations use (checked: only exp occurs, no division except through exp(-x)).
"""
from fractions import Fraction
from math import floor
import numpy as np


class Ser:
    def __init__(self, comps, cap):
        """comps: {off: (lo, arr (B, n), top)} with n = top - lo; cap: highest power kept"""
        self.c = comps
        self.cap = cap

    # ---- construction ----
    @staticmethod
    def const(x, cap):
        a = np.atleast_1d(np.asarray(x))[:, None] if np.ndim(x) else np.array([[x]])
        return Ser({Fraction(0): (0, a, _mcap(Fraction(0), cap) + 1)}, cap)

    @staticmethod
    def poly(coefs, lo, top, cap, off=Fraction(0)):
        """coefficients (B, n) of powers off + lo ... ; known up to index top (exclusive)"""
        top = min(top, _mcap(off, cap) + 1)
        return Ser({off: _strip(lo, coefs[:, :max(top - lo, 0)], top)}, cap)

    # ---- arithmetic ----
    def __add__(self, o):
        if isinstance(o, LogSer):
            return o + self
        o = _as_ser(o, self.cap)
        out = dict(self.c)
        for off, (lo2, a2, t2) in o.c.items():
            if off not in out:
                out[off] = (lo2, a2, t2)
                continue
            lo1, a1, t1 = out[off]
            lo, top = min(lo1, lo2), min(t1, t2)
            B = max(a1.shape[0], a2.shape[0])
            a = np.zeros((B, max(top - lo, 0)), np.result_type(a1, a2))
            for (l, x) in ((lo1, a1), (lo2, a2)):
                n = min(x.shape[1], top - l)
                if n > 0:
                    a[:, l - lo:l - lo + n] += x[:, :n]
            out[off] = (lo, a, top)
        return Ser(out, self.cap)

    __radd__ = __add__

    def __neg__(self):
        return Ser({k: (lo, -a, t) for k, (lo, a, t) in self.c.items()}, self.cap)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, (int, float, complex, np.number)):
            return Ser({k: (lo, a * o, t) for k, (lo, a, t) in self.c.items()}, self.cap)
        if isinstance(o, LogSer):
            raise TypeError('product with a log term')
        o = _as_ser(o, self.cap)
        out = Ser({}, self.cap)
        for o1, (lo1, a1, t1) in self.c.items():
            for o2, (lo2, a2, t2) in o.c.items():
                s = o1 + o2
                off, sh = s - floor(s), floor(s)
                lo = lo1 + lo2 + sh
                top = min(t1 + lo2, t2 + lo1) + sh
                top = min(top, _mcap(off, self.cap) + 1)
                n = max(top - lo, 0)
                B = max(a1.shape[0], a2.shape[0])
                a = np.zeros((B, n), np.result_type(a1, a2))
                for i in range(min(a1.shape[1], n)):
                    m = min(a2.shape[1], n - i)
                    if m > 0:
                        a[:, i:i + m] += a1[:, i:i + 1] * a2[:, :m]
                out = out + Ser({off: (lo, a, top)}, self.cap)
        return out

    __rmul__ = __mul__

    def __pow__(self, k):
        if not (isinstance(k, int) or (isinstance(k, float) and k.is_integer())) or k < 0:
            raise TypeError('only integer powers >= 0: %r' % k)
        r = Ser.const(1.0, self.cap)
        for _ in range(int(k)):
            r = r * self
        return r

    # ---- output ----
    def terms(self):
        """[(power (Fraction), coefficient array (B,))] for all known coefficients"""
        out = []
        for off, (lo, a, top) in self.c.items():
            for i in range(a.shape[1]):
                out.append((off + lo + i, a[:, i]))
        return sorted(out, key=lambda x: x[0])


class LogSer:
    """L log t + S"""
    def __init__(self, L, S):
        self.L, self.S = Fraction(L), S

    def __add__(self, o):
        if isinstance(o, LogSer):
            return LogSer(self.L + o.L, self.S + o.S)
        return LogSer(self.L, self.S + o)

    __radd__ = __add__

    def __neg__(self):
        return LogSer(-self.L, -self.S)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, (int, float, np.number)):
            return LogSer(Fraction(o).limit_denominator(10**6) * self.L, self.S * o)
        raise TypeError('log term multiplied by a series')

    __rmul__ = __mul__


def exp(x):
    """exp of a Ser with powers >= 0 (class 0 only), or of a LogSer"""
    L = Fraction(0)
    if isinstance(x, LogSer):
        L, x = x.L, x.S
    if isinstance(x, (int, float, complex, np.number)):
        return np.exp(x)
    if set(x.c) - {Fraction(0)}:
        raise ValueError('exp of a series with fractional powers')
    if Fraction(0) not in x.c:
        x = Ser.const(0.0, x.cap)
    lo, a, top = x.c[Fraction(0)]
    if lo < 0:
        raise ValueError('exp of a series with negative powers')
    n = top                                    # coefficients 0 .. top-1 of the argument known
    g = np.zeros((a.shape[0], n), a.dtype)
    g[:, lo:lo + a.shape[1]] = a[:, :n - lo]
    f = np.zeros_like(g)
    f[:, 0] = np.exp(g[:, 0])
    for m in range(1, n):                      # f' = g' f:  m f_m = sum_k k g_k f_(m-k)
        f[:, m] = sum(k * g[:, k] * f[:, m - k] for k in range(1, m + 1)) / m
    off, sh = L - floor(L), floor(L)
    return Ser.poly(f, sh, n + sh, x.cap, off)


def _strip(lo, a, top):
    """drop leading coefficients that are exactly zero for every batch entry. Used only when a series is built
    from given coefficients (imposed zeros, derivatives of functions without log term), where zeros are exact;
    after arithmetic, structural cancellations can leave rounding residues, so no stripping there. Stripping only
    extends how far products are known."""
    i = 0
    while i < a.shape[1] and not np.any(a[:, i]):
        i += 1
    return (lo + i, a[:, i:], top) if i else (lo, a, top)


def _mcap(off, cap):
    """largest m with off + m <= cap"""
    return floor(Fraction(cap) - off)


def _as_ser(o, cap):
    if isinstance(o, Ser):
        return o
    return Ser.const(o, cap)
