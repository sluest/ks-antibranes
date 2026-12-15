"""
Tip expansion of the PT system, solved level by level.

Input, per tip type: tips/<type>.json (log coefficients, relations imposed in the ansatz, cut K of the
ansatz, highest power nmax of the conditions, default free coefficients).

Conditions (the coefficients of the powers of t in the radial equations): the ansatz is inserted numerically into
the radial equations (pt_numeric.json) with the truncated-series arithmetic of series_arith.py. This is exact up
to rounding; only conditions that do not depend on the cut at t^K are kept.
Evaluation in double precision, batched (several coefficient sets at once); derivatives by complex step,
dR/du = Im R(u + i eps e_u) / eps (exact to double precision).

Unknowns: the coefficients c<f><k> (not imposed); for the B2 functions, wherever both h1_k and h2_k are
unknowns, the combinations
    k_k = h1_k + h2_k,   f_k = h1_k - h2_k
(at a given order, h1 and h2 separately are not fixed at one power; these combinations are).
Q (the constant in K = Q + 2P(h1 + b h2)) is the coefficient cQ0.

Level n = the conditions at t^n. The unknowns that first appear at t^n enter those conditions linearly
so each level is one linear least-squares solve. If a level does not fix all its
unknowns (rank deficient), its conditions and unknowns are kept in a block with the following levels, which is
solved by Newton's method until it has full rank (combinations not fixed at one level can enter the next ones
nonlinearly, e.g. at the BPS D3 point, where the coefficient f2 that enters quadratically vanishes).
"""
import os, re, json, pickle
from fractions import Fraction
import numpy as np
from .lagrangian import pt_to_bgh

ROOT = os.path.dirname(os.path.abspath(__file__))
FUNCS = ['A', 'p', 'X', 'g', 'a', 'Phi', 'b', 'h1', 'h2', 'chi']      # = pt_odes.UNK
UNK_INDEX = {n: i for i, n in enumerate(FUNCS)}
SYM = re.compile(r'\bc(A|p|X|g|a|Phi|b|h1|h2|chi|Q)(\d+)\b')
# independent radial equations (the others are equal to these up to sign, combinations of them, or zero)
EQS = ['E00', 'E44', 'E55', 'E57', 'E77', 'E99', 'dil', 'F3eom01234689', 'H3eom01235678', 'H3eom01234569',
       'H3eom01234589', 'H3eom01234789']


def split(name):
    """'cA2' -> ('A', 2); also for the combinations 'ck3', 'cf3'"""
    m = re.fullmatch(r'c(A|p|X|g|a|Phi|b|h1|h2|chi|Q|k|f)(\d+)', name)
    return m.group(1), int(m.group(2))


def tip_file(tip):
    return os.path.join(ROOT, 'tips', tip + '.json')


_EQ_FUNC = None


def _equations():
    """the radial equations as one function of (values, first derivatives, P, Q, second derivatives), built
    for series arguments (exp -> series_arith.exp)"""
    global _EQ_FUNC
    if _EQ_FUNC is None:
        import sympy as sp
        from . import series_arith
        from .pt_odes import load_equations
        d = load_equations()
        E = dict(d['all'])
        _EQ_FUNC = sp.lambdify(d['args'] + d['sec'], [E[n] for n in EQS],
                               modules=[{'exp': series_arith.exp}], cse=True)
    return _EQ_FUNC


class Conditions:
    def __init__(self, tip='regular'):
        self.cfg = json.load(open(tip_file(tip)))
        self.logc = {f: Fraction(v) for f, v in self.cfg['log'].items()}
        env = {'E': np.e}
        # imposed relations: name -> function of the dict of coefficient values (P may appear: d['P'])
        self.impose = {n: eval('lambda d: ' + re.sub(r'\bP\b', "d['P']", SYM.sub(lambda m: "d['%s']" % m.group(0), e))
                               .replace('^', '**'), env) for n, e in self.cfg['impose'].items()}
        self.impose_deps = {n: {m.group(0) for m in SYM.finditer(e)} for n, e in self.cfg['impose'].items()}
        self._load_series()
        self.nrows = len(self.power)
        orig, idx = self.orig, {n: i for i, n in enumerate(self.orig)}
        # variables: (k, f) wherever both h1_k and h2_k are unknowns
        pairs = {split(n)[1] for n in orig if split(n)[0] == 'h1' and 'ch2%d' % split(n)[1] in idx}
        self.vars = sorted([n for n in orig if not (split(n)[0] in ('h1', 'h2') and split(n)[1] in pairs)]
                           + ['ck%d' % k for k in pairs] + ['cf%d' % k for k in pairs], key=lambda n: (split(n)[1], n))
        self.vidx = {n: i for i, n in enumerate(self.vars)}
        T = np.zeros((len(orig), len(self.vars)))          # original coefficients = T @ variables
        for i, n in enumerate(orig):
            fn, k = split(n)
            if fn in ('h1', 'h2') and k in pairs:
                T[i, self.vidx['ck%d' % k]] = 0.5
                T[i, self.vidx['cf%d' % k]] = 0.5 if fn == 'h1' else -0.5
            else:
                T[i, self.vidx[n]] = 1
        self.T = T

    # ---- conditions from series arithmetic ----
    def _load_series(self, tol=1e-12):
        # no cut while computing: products are kept as far as they are known (fixed by K); powers above nmax
        # are dropped at the end
        K, nmax, cap = self.cfg['K'], Fraction(self.cfg['nmax']), Fraction(10**6)
        self.K = K
        allc = ['c%s%d' % (f, k) for f in FUNCS for k in range(K + 1)] + ['cQ0']
        self.orig = sorted([n for n in allc if n not in self.impose], key=lambda n: (split(n)[1], n))
        oidx = {n: i for i, n in enumerate(self.orig)}

        def evaluate(C, P):
            """C: (norig, B) -> list over equations of Ser"""
            from .series_arith import Ser, LogSer
            d = {n: C[i] for i, n in enumerate(self.orig)}
            d = self._resolve(d, P)
            B = C.shape[1]
            val, d1, d2 = [], [], []
            for f in FUNCS:
                c = np.array([np.broadcast_to(d['c%s%d' % (f, k)], (B,)) for k in range(K + 1)]).T     # (B, K+1)
                L = self.logc.get(f, Fraction(0))
                S = Ser.poly(c, 0, K + 1, cap)
                val.append(LogSer(L, S) if f in self.logc else S)
                k = np.arange(K + 1)
                c1 = np.concatenate([np.full((B, 1), float(L), c.dtype), (k[1:] * c[:, 1:])], axis=1)
                d1.append(Ser.poly(c1, -1, K, cap))
                c2 = np.concatenate([np.full((B, 1), -float(L), c.dtype), np.zeros((B, 1), c.dtype),
                                     (k[2:] * (k[2:] - 1) * c[:, 2:])], axis=1)
                d2.append(Ser.poly(c2, -2, K - 1, cap))
            Q = Ser.const(np.broadcast_to(d['cQ0'], (B,)), cap)
            return _equations()(*val, *d1, P, Q, *d2)

        # row structure (which powers of which equation are known and not identically zero): two random points
        rng = np.random.default_rng(12345)
        out = []
        for trial in range(2):
            C = rng.uniform(-0.5, 0.5, (len(self.orig), 1))
            out.append([dict((pw, a[0]) for pw, a in e.terms()) for e in evaluate(C, -0.75)])
        rows = []
        for j, name in enumerate(EQS):
            scale = max(max([abs(x) for x in o[j].values()] + [0]) for o in out)
            for pw in sorted(out[0][j]):
                if pw <= nmax and max(abs(o[j][pw]) for o in out) > tol * scale:
                    rows.append((name, pw))
        self.name = [r[0] for r in rows]
        self.power = [r[1] for r in rows]
        key = {r: i for i, r in enumerate(rows)}

        def Rb(C, P):
            res = evaluate(C, P)
            R = np.zeros((len(rows), C.shape[1]), np.result_type(C, float))
            for j, name in enumerate(EQS):
                for pw, a in res[j].terms():
                    i = key.get((name, pw))
                    if i is not None:
                        R[i] = a
            return R
        self._Rb = Rb

    def _resolve(self, d, P):
        """add the imposed coefficients to the dict d (name -> value)"""
        d = dict(d)
        d['P'] = P
        todo = dict(self.impose)
        while todo:
            ready = [n for n in todo if self.impose_deps[n] <= set(d)]
            if not ready:
                raise ValueError('imposed relations refer to unknown coefficients: %s' % sorted(todo))
            for n in ready:
                d[n] = todo.pop(n)(d)
        d.pop('P')
        return d

    # ---- evaluation ----
    def R(self, v, P, rows=None):
        """conditions at the variables v; v may be complex"""
        r = self._Rb((self.T @ np.asarray(v))[:, None], P)[:, 0]
        return r if rows is None else r[list(rows)]

    def Rmany(self, V, P, rows=None):
        """conditions for several variable vectors (columns of V)"""
        r = self._Rb(self.T @ V, P)
        return r if rows is None else r[list(rows)]

    def J(self, v, P, rows=None, cols=None, eps=1e-30):
        """dR/dv by complex step (all directions in one batched evaluation)"""
        cols = list(range(len(self.vars)) if cols is None else cols)
        V = np.array(v, complex)[:, None] + np.zeros((1, len(cols)))
        V[cols, range(len(cols))] += 1j * eps
        return self.Rmany(V, P, rows).imag / eps

    def coefficients(self, v, given, P):
        """all coefficients as a dict name -> value: those in the conditions (from v), the given ones (free
        coefficients that do not appear in the conditions, e.g. cA0), and the imposed ones"""
        d = dict(zip(self.orig, self.T @ v))
        d.update(given)
        return self._resolve(d, P)

    def state(self, t, kmax, v, given, P, one_plus_a=False):
        """values and first derivatives of the 10 functions at t; series of f up to t^kmax[f].
        one_plus_a=True: also returns 1 + a as the series of a without its constant term (a0 = -1 at every tip type),
        free of the cancellation in a + 1 ~ t^2 (used for the BGH variable y = artanh a)."""
        d = self.coefficients(v, given, P)
        c = {f: {} for f in FUNCS}
        for n, x in d.items():
            fn, k = split(n)
            if fn in c:
                c[fn][k] = x
        f, f1 = [], []
        for n in FUNCS:
            L = float(self.logc.get(n, 0))
            km = kmax[n] if isinstance(kmax, dict) else kmax
            f.append(L * np.log(t) + sum(x * t**k for k, x in c[n].items() if k <= km))
            f1.append(L / t + sum(k * x * t**(k - 1) for k, x in c[n].items() if 1 <= k <= km))
        y = np.array(f + f1)
        if not one_plus_a:
            return y
        km = kmax['a'] if isinstance(kmax, dict) else kmax
        if abs(c['a'].get(0, 0) + 1) > 1e-14:
            raise ValueError('tip expansion with a0 != -1')
        return y, sum(x * t**k for k, x in c['a'].items() if 1 <= k <= km)


class TipLinear(Conditions):
    """Tip expansion solved level by level. free: coefficient names (default: config 'free'); those that do not
    appear in the conditions (e.g. cA0) are 'given': they only enter the series."""

    def __init__(self, tip='regular', free=None):
        super().__init__(tip)
        self.FREE = list(free if free is not None else self.cfg['free'])
        self.given_names = [n for n in self.FREE if n not in self.vidx]
        # first power at which each variable appears (structure of the expressions: random point)
        rng = np.random.default_rng(0)
        v = rng.uniform(-0.5, 0.5, len(self.vars))
        J = self.J(v, -0.75)
        dep = np.abs(J) > 1e-12 * np.abs(J).max(axis=1)[:, None]
        self.first = {}
        for j, n in enumerate(self.vars):
            ps = [self.power[i] for i in range(self.nrows) if dep[i, j]]
            self.first[n] = min(ps) if ps else None
        self.levels = sorted(set(self.power))

    def _colscale(self, par, rho=None, rho_f=None):
        """typical size of each unknown: coefficients of the functions in the config's 'scale_functions' grow like
        rho^k with the order k (brane tips: the warp factor varies on the scale tau* ~ 1/rho); rho is estimated
        from the free coefficients of these functions, rho = max(1, |c_k|^(1/k)). rho_f: growth rate of each
        function's coefficients from a previous solution (see growth); used where larger."""
        fs = self.cfg.get('scale_functions', [])
        if rho is None:
            rho = 1.0
            for n in self.FREE:
                f, k = split(n)
                if f in fs and k >= 1 and n in par and par[n] != 0:
                    rho = max(rho, abs(par[n]) ** (1 / k))
        self.rho = rho
        rho_f = rho_f or {}
        r = lambda f: max(rho if f in fs else 1.0, rho_f.get(f, 1.0))
        return np.array([r(split(n)[0]) ** split(n)[1] for n in self.vars])

    def growth(self, v):
        """growth rate of each function's solved coefficients, rho_f = max(1, max_k |c_k|^(1/k)) (k >= 1, fixed
        coefficients only): away from the BPS point other functions than A, p, X can develop short scales too"""
        undet = set(self.undetermined())
        out = {}
        for n, x in zip(self.vars, v):
            f, k = split(n)
            if k >= 1 and n not in undet and self.first[n] is not None and x != 0:
                out[f] = max(out.get(f, 1.0), abs(float(x)) ** (1 / k))
        return out

    @staticmethod
    def _lsq(M, r, s, powers=None):
        """least-squares step for M x = -r in scaled unknowns (x = s * x~) with equilibrated rows; returns x, the
        scaled matrix and the row weights. powers: the power of t of each row (see below)."""
        Ms = M * s[None, :]
        rmax = np.abs(Ms).max(axis=1) if Ms.size else np.zeros(len(r))
        # rows whose entries are only rounding noise (conditions that do not depend on these unknowns) are not
        # scaled up: lower bound 1e-8 of the largest row. With powers given, the bound is taken per power of t:
        # real rows of different powers differ by ~ rho^(power difference), which exceeds 1e8 for deep brane cores
        # (rho ~ 600 at Phi0 = 0.3 on the anti-D3 branch 3), so a global bound left the low powers unsolved
        if powers is None or not rmax.size:
            floor = np.full(len(rmax), 1e-8 * max(rmax.max() if rmax.size else 0, 1e-300))
        else:
            powers = np.asarray([float(p) for p in powers])
            floor = np.empty(len(rmax))
            for p in set(powers):
                m = powers == p
                floor[m] = 1e-8 * max(rmax[m].max(), 1e-300)
        w = 1 / np.maximum(rmax, floor)
        A = Ms * w[:, None]
        x, *_ = np.linalg.lstsq(A, -r * w, rcond=1e-12)
        return x * s, A, w

    def _dirJ(self, v, P, rows, D, eps=1e-30):
        """derivative of the conditions `rows` along the columns of D (complex step)"""
        return self.Rmany(np.asarray(v, complex)[:, None] + 1j * eps * D, P, rows).imag / eps

    def solve(self, par, P, verbose=False, tol=1e-12):
        """par: values of the free coefficients. Returns the variable vector; self.open = directions not fixed.
        With 'scale_functions' in the config: the growth rate rho of the coefficients is first estimated from the
        free coefficients; if the solved coefficients grow clearly faster, the solve is repeated with that rate."""
        rho = getattr(self, 'rho_last', None)          # growth rate found in the previous solve, if any
        rho_f = getattr(self, 'rho_f_last', None)
        for attempt in range(3):
            v = self._solve(par, P, verbose, tol, rho, rho_f)
            fs = self.cfg.get('scale_functions', [])
            undet = set(self.undetermined())
            grown = [abs(x) ** (1 / split(n)[1]) for n, x in zip(self.vars, v)
                     if split(n)[0] in fs and split(n)[1] >= 1 and n not in undet and x != 0]
            rho_new = max(grown + [1.0])
            gf = self.growth(v)
            used = rho_f or {}
            f_ok = all(gf[f] < 2 * max(used.get(f, 1.0), self.rho if f in fs else 1.0) for f in gf)
            if rho_new < 2 * self.rho and (rho is None or rho_new > self.rho / 4) and f_ok:
                break
            if verbose:
                print('  coefficients grow like %.3g^k, not %.3g^k (per function: %s): solving again'
                      % (rho_new, self.rho, {f: round(x, 1) for f, x in gf.items()}))
            rho, rho_f = rho_new, gf
        self.rho_last = max(rho_new, 1.0) if self.cfg.get('scale_functions') else None
        self.rho_f_last = self.growth(v)
        self.cs = self._colscale(par, self.rho, self.rho_f_last)      # (used by implicit differentiation)
        return v

    def _solve(self, par, P, verbose, tol, rho, rho_f=None):
        v = np.zeros(len(self.vars))
        for n in self.FREE:
            if n in self.vidx:
                v[self.vidx[n]] = par[n]
        self.given = {n: par[n] for n in self.given_names}
        cs = self.cs = self._colscale(par, rho, rho_f)
        self.log = []
        brows, bcols = [], []             # current block: conditions and unknowns of levels not yet fully solved
        for p in self.levels:
            rows = [i for i in range(self.nrows) if self.power[i] == p]
            new = [self.vidx[n] for n in self.vars if self.first[n] == p and n not in self.FREE]
            brows, bcols = brows + rows, bcols + new
            # the new unknowns enter linearly, so at a generic point one step solves the block; Newton steps are
            # needed only when the block contains combinations carried from a rank-deficient level
            r = self.R(v, P, brows)
            pw = [self.power[i] for i in brows]
            w_in = self._lsq(self.J(v, P, brows, bcols), r, cs[bcols], pw)[2]
            r_in = max(np.abs(r * w_in).max(), 1e-300)
            for it in range(20):
                M = self.J(v, P, brows, bcols)
                x, A, w = self._lsq(M, r, cs[bcols], pw)
                lam = 1.0
                while True:
                    vt = v.copy(); vt[bcols] += lam * x
                    rt = self.R(vt, P, brows)
                    if np.linalg.norm(rt * w) <= np.linalg.norm(r * w) or lam < 1e-4:
                        break
                    lam /= 2
                progress = np.linalg.norm(rt * w) < 0.5 * np.linalg.norm(r * w)
                v, r = vt, rt
                res = np.abs(r * w).max() / r_in                 # (row-weighted) residual relative to that before the level
                if res < tol or np.abs(r * w).max() < 1e-14 or not progress:   # solved, or at the rounding level
                    break
            A = self._lsq(self.J(v, P, brows, bcols), r, cs[bcols], pw)[1]
            sv = np.linalg.svd(A, compute_uv=False)
            rank = int(np.sum(sv > 1e-10 * sv[0])) if sv.size else 0
            self.log.append((p, len(brows), len(bcols), rank, it + 1, res))
            if verbose:
                print('  t^%-4s  block of %2d conditions, %2d unknowns (%d new), rank %2d, %d step(s), residual / initial %.0e'
                      % (p, len(brows), len(bcols), len(new), rank, it + 1, res))
            if rank == len(bcols):
                brows, bcols = [], []        # all unknowns so far fixed: next block starts fresh
        # directions not fixed at the end (unknowns of the last, rank-deficient block)
        if bcols:
            A = self._lsq(self.J(v, P, brows, bcols), self.R(v, P, brows), cs[bcols], [self.power[i] for i in brows])[1]
            U, sv, Vt = np.linalg.svd(A)
            rank = int(np.sum(sv > 1e-10 * sv[0]))
            carried = np.zeros((len(self.vars), len(bcols) - rank))
            carried[bcols] = cs[bcols][:, None] * Vt[rank:].T
        else:
            carried = np.zeros((len(self.vars), 0))
        # at special points (e.g. where a coefficient that enters quadratically vanishes) a level can be rank
        # deficient and the combination carried on enters nonlinearly; then finish with Newton's method on all
        # conditions at once (the level solution is the starting point)
        v, self.res_full, self.newton = self._newton(v, P, tol, verbose)
        self.v, self.open = v, carried
        return v

    def _newton(self, v, P, tol, verbose, maxit=30):
        """Newton's method on all conditions at once from v (free coefficients already set, column scale self.cs).
        Returns v, max |R_i| w_i (each condition relative to its own size: w_i = 1 / largest entry of its row of the
        Jacobian in scaled unknowns, see _lsq), number of steps."""
        unk = [j for j, n in enumerate(self.vars) if self.first[n] is not None and n not in self.FREE]
        r = self.R(v, P)
        J = self.J(v, P, cols=unk)
        x, A, w = self._lsq(J, r, self.cs[unk], self.power)
        it = 0
        while np.abs(r * w).max() > tol and it < maxit:
            if it > 0:
                J = self.J(v, P, cols=unk)
                x, A, w = self._lsq(J, r, self.cs[unk], self.power)
            lam = 1.0
            while True:
                vt = v.copy(); vt[unk] += lam * x
                rt = self.R(vt, P)
                if np.linalg.norm(rt * w) < np.linalg.norm(r * w) or lam < 1e-4:
                    break
                lam /= 2
            progress = np.linalg.norm(rt * w) < 0.5 * np.linalg.norm(r * w)
            v, r = vt, rt
            it += 1
            if verbose:
                print('  full Newton %d: max|R_i| w_i = %.1e (step %.3g)' % (it, np.abs(r * w).max(), lam))
            if (not progress and lam == 1.0) or lam < 1e-4:     # full step without halving the residual: rounding
                break                                          # level; or no step reduces it: stuck
        return v, np.abs(r * w).max(), it

    def solve_from(self, par, P, par0, v0, rho0, rho_f0=None, tol=1e-12, verbose=False, maxit=6):
        """Continuation from a known solution v0 at the free coefficients par0 (growth rate rho0): Newton's method
        on all conditions, started at v0 with the free coefficients set to par. If it does not converge within maxit
        steps, the path par0 -> par is cut into smaller steps (down to 1/64). Returns the solution, or None (then
        use solve()). Much faster than solve() for nearby parameters, and it follows the solution continuously."""
        self.given = {n: par[n] for n in self.given_names}
        self.cs = self._colscale(par, rho0, rho_f0 if rho_f0 is not None else self.growth(v0))
        idx = [(self.vidx[n], par0[n], par[n]) for n in self.FREE if n in self.vidx]
        v, s, h = v0.copy(), 0.0, 1.0
        while s < 1:
            st = min(1.0, s + h)
            w = v.copy()
            for j, a, b in idx:
                w[j] = a + st * (b - a)
            w, res, it = self._newton(w, P, tol, verbose, maxit)
            if res <= max(1e2 * tol, 1e-8):      # 1e-8: rounding level of the conditions at small brane charge
                v, s = w, st
                h = min(2 * h, 1.0) if it <= 3 else h
            else:
                h /= 2
                if h < 1 / 64:
                    return None
        self.v, self.res_full, self.newton = v, res, it
        self.rho_last = rho0 if self.cfg.get('scale_functions') else None
        self.rho_f_last = self.growth(v)
        self.cs = self._colscale(par, rho0, self.rho_f_last)
        return v

    def undetermined(self, tol=1e-8):
        """variables not fixed after solve(): in no condition, or with a component in the directions left open at
        the last level"""
        return [n for j, n in enumerate(self.vars) if n not in self.FREE and (self.first[n] is None or
                (self.open.shape[1] and np.abs(self.open[j]).max() > tol))]

    def orders(self):
        """for each function, the highest order up to which all its coefficients are fixed (level structure at a
        generic point)"""
        keep = getattr(self, 'v', None), getattr(self, 'open', None), getattr(self, 'given', None)
        self.solve({n: 0.3 for n in self.FREE}, -0.75)
        undet = set(self.undetermined())
        self.v, self.open, self.given = keep
        oidx = {n: i for i, n in enumerate(self.orig)}
        known = {n for n in self.orig if all(self.vars[j] not in undet for j in np.nonzero(self.T[oidx[n]])[0])}
        known |= set(self.given_names)
        todo = dict(self.impose_deps)
        while True:
            ready = [n for n, deps in todo.items() if deps <= known]
            if not ready:
                break
            for n in ready:
                known.add(n); todo.pop(n)
        out = {}
        for f in FUNCS:
            k = 0
            while 'c%s%d' % (f, k) in known:
                k += 1
            out[f] = k - 1
        return out


def public_name(n):
    """config name -> name used by ms / solve_bvp: cA0 -> A0, ch11 -> h1_1, ck3 -> k3, ca2 -> a_2"""
    f, k = split(n)
    return '%s%d' % (f, k) if k == 0 or f in ('k', 'f') else '%s_%d' % (f, k)


class TipSolverLinear:
    """Interface used by ms.MultiShoot: solve(par), phi_at(delta), dphi_dpar(delta) (BGH state), y_at, dy_dpar (PT).

    Tip parameters (FREE): the config's free coefficients under their public names, without chi0 (a constant
    shift of chi, held at 0). Regular tip: A0, Phi0, p0, h1_1, k3, f3, a_2, b_2 (k = h1 + h2, f = h1 - h2).
    Each function's series is used up to the highest order at which all its coefficients are fixed.
    """
    _shared = {}                         # conditions are loaded once per process and tip type

    @staticmethod
    def free_names(tip='regular'):
        """the tip parameters (public names), from the config alone"""
        return list(TipSolverLinear.free_map(tip))

    @staticmethod
    def free_map(tip='regular'):
        """public name -> coefficient name, for the tip parameters of the config"""
        cfg = json.load(open(tip_file(tip)))
        return {public_name(n): n for n in cfg['free'] if n != 'cchi0'}

    def __init__(self, P, tip='regular', gs=1.0):
        if tip not in TipSolverLinear._shared:
            TipSolverLinear._shared[tip] = TipLinear(tip)
        self.S = TipSolverLinear._shared[tip]
        self.cnames = [n for n in self.S.FREE if n != 'cchi0']
        self.FREE = [public_name(n) for n in self.cnames]          # = free_names(tip)
        self.P, self.gs = float(P), float(gs)                     # gs: for the BGH state (phi_at)
        self.kmax = self.S.orders()
        self.last = None                 # (free coefficients, solution, growth rate) of the last good solve

    def _cpar(self, par):
        d = {c: float(par[p]) for c, p in zip(self.cnames, self.FREE)}
        if 'cchi0' in self.S.FREE:
            d['cchi0'] = 0.0
        return d

    def solve(self, par, tol=None, verbose=False):
        """tip conditions for the tip parameters par: by continuation from the last solution if there is one
        (fast, and stays on the same solution), otherwise (or if that fails) level by level from scratch"""
        self.cp = self._cpar(par)
        v = None
        if self.last is not None:
            v = self.S.solve_from(self.cp, self.P, *self.last, verbose=verbose)
        if v is None:
            self.S.solve(self.cp, self.P, verbose=verbose)
        self.v, self.given = self.S.v.copy(), dict(self.S.given)
        self.res = self.S.res_full
        if self.res < 1e-8:          # (rounding level of the tip conditions: ~1e-12 at n ~ 0.01, ~5e-9 at n ~ 1e-4)
            self.last = (self.cp, self.v.copy(), self.S.rho, dict(self.S.rho_f_last))
        return self.v

    def tail(self, delta):
        """size of the last term kept in the tip series at tau = delta (estimate of its truncation error):
        max over functions of |c_k| delta^k and k |c_k| delta^k (value and tau F'), k = highest order used.
        Returns (size, 'function k')."""
        worst = (0.0, '')
        for f, k in self.kmax.items():
            names = ['c%s%d' % (f, k)] + (['ck%d' % k, 'cf%d' % k] if f in ('h1', 'h2') else [])
            for nm in names:
                if nm in self.S.vidx and k >= 1:
                    val = max(1, k) * abs(float(self.v[self.S.vidx[nm]])) * delta ** k
                    if val > worst[0]:
                        worst = (val, '%s %d' % (f, k))
        return worst

    def y_at(self, delta, v=None, given=None):
        """PT 20-state of the series at tau = delta"""
        return self.S.state(delta, self.kmax, self.v if v is None else v, self.given if given is None else given, self.P)

    def phi_at(self, delta, v=None, given=None):
        """BGH state (phi, phi') (16) of the series at tau = delta; y = artanh a from the series of 1 + a"""
        y, s = self.S.state(delta, self.kmax, self.v if v is None else v, self.given if given is None else given,
                            self.P, one_plus_a=True)
        return pt_to_bgh(y, self.P, self.gs, one_plus_a=s)

    def _dpar(self, fn, delta, eps=1e-30):
        """d fn(delta, v, given) / d (FREE), by implicit differentiation of all conditions at the solution;
        derivatives of the series by complex step"""
        S = self.S
        free_v = [S.vidx[c] for c in self.cnames if c in S.vidx]
        unk = [j for j, n in enumerate(S.vars) if j not in free_v and S.first[n] is not None]
        J = S.J(self.v, self.P)
        _, A, w = S._lsq(J[:, unk], np.zeros(J.shape[0]), S.cs[unk], S.power)   # scaled unknowns, equilibrated rows
        dudp = -S.cs[unk][:, None] * np.linalg.lstsq(A, J[:, free_v] * w[:, None], rcond=1e-12)[0]
        cols = []
        for i, c in enumerate(self.cnames):
            if c in S.vidx:
                dv = np.zeros(len(S.vars)); dv[S.vidx[c]] = 1.0
                dv[unk] = dudp[:, free_v.index(S.vidx[c])]
                cols.append(fn(delta, self.v + 1j * eps * dv).imag / eps)
            else:
                g = dict(self.given); g[c] = g[c] + 1j * eps
                cols.append(fn(delta, self.v.astype(complex), g).imag / eps)
        return np.array(cols).T

    def dy_dpar(self, delta, eps=1e-30):
        """d (PT state at delta) / d (FREE)"""
        return self._dpar(self.y_at, delta, eps)

    def dphi_dpar(self, delta, eps=1e-30):
        """d (BGH state at delta) / d (FREE)"""
        return self._dpar(self.phi_at, delta, eps)
