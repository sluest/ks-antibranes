"""
Multiple shooting for the PT radial system (boundary value problem between the tip and tau = T).

The pieces are integrated in BGH variables (lagrangian.BGHSystem: u = (phi, phi'), 16 numbers, phi = (x, y, p, A,
f, k, F, Phi_B)); the PT form of the equations loses 8 digits near a = +-1 (see lagrangian.py). Inside this class
"y" is the BGH state u (16); PT 20-states appear only at the interfaces (tip expansions, KT, analytic KS, dense
output), converted with lagrangian.pt_to_bgh / bgh_to_pt.

Interval [delta, T] is cut at the points tau = dt, 2 dt, ... < T. Unknowns:
  * free tip parameters (those of tip.FREE that are not fixed)   -> state u(delta) from the tip expansion
    tip expansion: tip_linear.TipSolverLinear (regular and brane tips; conditions solved level by level) or
    tip_singular.TipSingular; chosen with tip='linear' / 'singular'
  * the state at every cut point (16 numbers), as z = (phi, tau phi'): pieces are integrated in log tau
    (see zscale, flow)
  * coefficients c_1..c_n of the decaying directions at tau = T
  * KT parameters tau1, A_s   (r0 is held at its reference value: r0 -> lam r0, A_s -> A_s - log lam
                                leaves the KT state unchanged, so r0 and A_s are redundant)
Equations: integrating each piece from its starting state must give the starting state of the next piece;
at tau = T the state must equal  y_KT(T; r0_ref, tau1, A_s) + sum_i c_i w_i  (in PT variables, converted).

Decaying directions w_i: orthonormal basis of the subspace of the linearised equations (matrix
J = dF/dy at the reference KT state at tau = T) belonging to eigenvalues with real part < decay_cut,
from an ordered real Schur decomposition of J. (Eigenvectors are not used: J has repeated eigenvalues
and is not diagonalisable, so its eigenvectors do not span the decaying subspace.)

Z2-symmetric truncation: the extra Z2 of KS (used by Bena-Grana-Halmagyi, 0912.3519), in PT variables
    chi = 0,   a^2 + e^{2g} = 1,
is built into the BGH variables (a = tanh y, e^g = 1/cosh y). At the tip it requires a_2 = 1/2 (no other tip
parameter breaks it), so a_2 is held at 1/2. The decaying directions at large tau are computed from the PT
system (KT is given in PT variables): J splits into a Z2-even block (16 directions, the BGH modes) and an odd
block (4 directions: chi shift, an r^-2 pair, the H3-constraint violation); only even directions are used, and
the end state is converted to BGH variables.
"""
import os
import numpy as np
import mpmath as mp
import scipy.linalg as sl
from scipy.integrate import solve_ivp
from .pt_odes import PTSystem, UNK
from .lagrangian import BGHSystem, pt_to_bgh, bgh_to_pt, NAMES
from .kt import KTRef

KT_UNKNOWN = ['tau1', 'As']
ODD_FUNCS = ['g', 'chi']           # PT functions reconstructed from the others in the Z2 truncation
PENALTY = 1e6          # residual entry used for a piece whose integration failed
NU = 16                # numbers per BGH state (phi, phi')


class _IntegrationAbort(Exception):
    pass


_PMAP_FUNC = None     # function evaluated by the worker processes of MultiShoot.pmap (inherited through fork)


def _pmap_call(task):
    return _PMAP_FUNC(task)


class MultiShoot:
    def __init__(self, P, gs, T=10.0, delta=0.03, dt=1.0, fixed_tip=None, kt_ref=(1.0, 1.0, 0.0),
                 tol=1e-10, rtol=None, decay_cut=-0.5, uv_basis=True, uv_length=24.0, tip='linear',
                 tip_type='regular', tip_nodes=()):
        """fixed_tip: dict {name: value} of tip parameters held fixed (names from self.tip.FREE)
           tip      : 'linear' (tip_linear.TipSolverLinear) or 'singular' (tip_singular)
           tip_type : for tip='linear': the tip type, tips/<tip_type>.json (regular, d3, antid3)
           tip_nodes: additional cut points between delta and dt (brane tips: the solution changes on the scale
                      tau* << 1 near the tip)
           kt_ref   : (r0, tau1, A_s) of the reference KT state used for the decaying directions
           decay_cut: deviations from KT allowed at tau = T are those with Re(lambda) < decay_cut.
                      Slowly decaying directions (-0.5 < Re(lambda) < 0 at T = 10, tending to -1/3)
                      are excluded: they behave like sources of relevant operators, not vevs.
           tol      : Newton's method stops when |residual| < tol (how well the pieces join)
           rtol     : relative tolerance of the ODE integration (default: from tol, see below)
           uv_basis : True: decaying subspace at T from the linearised equations around KT, integrated inward
                      from T + uv_length (propagated_basis, about 25 s). False: skip this and use the
                      eigen-directions of J at T (only for loading a saved solution, whose basis is restored)"""
        self.P, self.gs, self.T, self.delta, self.dt = P, gs, T, delta, dt
        self.decay_cut = decay_cut
        self.uv_basis, self.uv_length = uv_basis, uv_length
        self.set_accuracy(tol, rtol)
        self.nodes = np.concatenate([[delta], sorted(x for x in tip_nodes if delta < x < dt),
                                     np.arange(dt, T - 1e-9, dt), [T]])
        self.K = len(self.nodes) - 1
        self.sys = BGHSystem(P, gs)          # integrated (pieces, dense output)
        self.pt = PTSystem(P, 0.0)           # linearisation around KT (decaying directions at large tau)
        # processes for the piece integrations in jacobian/residual (pmap); default from the environment variable
        # PTKS_WORKERS (unset: 1, serial)
        self.workers = int(os.environ.get('PTKS_WORKERS', '1'))
        if tip == 'linear':
            from .tip_linear import TipSolverLinear
            self.tip = TipSolverLinear(P, tip_type, gs)
        elif tip == 'singular':                 # singular anti-D3 tip (centre of the anti-D3 spirals)
            from .tip_singular import TipSingular
            self.tip = TipSingular(P, gs)
        else:
            raise ValueError('tip must be linear or singular')
        self.tip_kind, self.tip_type = tip, tip_type
        FREE = self.tip.FREE
        self.kt = KTRef(P, gs)
        odd = [UNK.index(n) for n in ODD_FUNCS]
        self.keep = np.array([i for i in range(20) if i % 10 not in odd])   # Z2-even PT numbers (UV side)
        self.n = NU                          # numbers per state
        self.fixed_tip = {k: mp.mpf(v) for k, v in (fixed_tip or {}).items()}
        if 'a_2' not in self.tip.FREE:
            raise ValueError('the Z2 truncation is imposed through a_2 = 1/2, which is not a parameter of tip '
                             'type %s' % tip_type)
        if 'a_2' in self.fixed_tip and abs(self.fixed_tip['a_2'] - mp.mpf(1) / 2) > 1e-14:
            raise ValueError('the Z2 truncation requires a_2 = 1/2')
        self.fixed_tip['a_2'] = mp.mpf(1) / 2
        self.unknown_tip = [k for k in FREE if k not in self.fixed_tip]
        self.kt_ref = np.array(kt_ref, float)
        self.r0 = self.kt_ref[0]
        self.set_uv_basis()

    # ---- states --------------------------------------------------------------
    # Internal states are BGH u = (phi, phi') (16). PT 20-vectors are accepted by red/pack/initial_guess and
    # converted; the reduced PT vectors (Z2-even numbers, red_pt/emb_pt) are used only on the KT side (W, c, sources).
    def red(self, y):
        """state as used internally: a PT 20-vector is converted to BGH, a BGH 16-vector is returned as is"""
        y = np.asarray(y)
        return pt_to_bgh(y, self.P, self.gs) if len(y) == 20 else y

    def emb(self, z):
        """(kept for symmetry with red: the internal state is the BGH 16-vector itself)"""
        return np.asarray(z)

    def red_pt(self, y):
        """PT 20-vector -> its 16 Z2-even numbers"""
        return np.asarray(y)[self.keep]

    def emb_pt(self, z):
        """16 Z2-even PT numbers -> PT 20-vector (g = log(1-a^2)/2, chi = 0); complex z allowed"""
        dt = np.result_type(np.asarray(z), float)
        y = np.zeros(20, dt)
        y[self.keep] = z
        ia, ig = UNK.index('a'), UNK.index('g')
        a, da = y[ia], y[10 + ia]
        with np.errstate(all='ignore'):
            y[ig] = 0.5 * np.log(1 - a * a) if abs(a) < 1 else np.nan
            y[10 + ig] = -a * da / (1 - a * a)
        return y

    def to_pt(self, y):
        """internal (BGH) state -> PT 20-vector"""
        return bgh_to_pt(y, self.P, self.gs)

    @staticmethod
    def zscale(t):
        """Cut-point unknowns: z = (phi, tau phi') instead of u = (phi, phi') (tau phi' stays of order 1 near the
        tip, where phi' ~ 1/tau). The pieces are integrated in log tau (flow), the cut-point unknowns are z, and
        the mismatches are measured in z. Everything else (states, flow, the tip, KT) uses u."""
        return np.concatenate([np.ones(NU // 2), np.full(NU // 2, float(t))])

    def to_z(self, y, t):
        return np.asarray(y) * self.zscale(t)

    def to_y(self, z, t):
        return np.asarray(z) / self.zscale(t)

    def end_state_pt(self, c, ktp):
        """PT 20-state at tau = T: KT plus decaying deviations; complex c allowed"""
        z = self.red_pt(self.kt_state(ktp)) + self.W @ c
        return self.emb_pt(z)

    def end_state(self, c, ktp):
        """internal (BGH) state at tau = T"""
        return pt_to_bgh(self.end_state_pt(c, ktp), self.P, self.gs)

    def tip_state(self, t, par=None):
        """internal (BGH) state of the tip expansion at tau = t (tip.phi_at where the tip provides it)"""
        if hasattr(self.tip, 'phi_at'):
            return self.tip.phi_at(t) if par is None else self.tip.phi_at(t, par)
        return pt_to_bgh(self.tip.y_at(t) if par is None else self.tip.y_at(t, par), self.P, self.gs)

    def tip_derivs(self, t):
        """d(tip state at t)/d(tip.FREE), internal variables (16 x len(FREE))"""
        if hasattr(self.tip, 'dphi_dpar'):
            return self.tip.dphi_dpar(t)
        D = self.tip.dy_dpar(t)
        y0 = self.tip.y_at(t)
        h = 1e-30
        return np.array([pt_to_bgh(y0 + 1j * h * D[:, j], self.P, self.gs).imag / h for j in range(D.shape[1])]).T

    def set_accuracy(self, tol, rtol=None):
        """All accuracy settings follow from the target tol unless rtol is given:
             integration rtol = tol/100 (between 1e-13 and 1e-6), atol = rtol/100,
             finite-difference step = sqrt(rtol)/10, tip conditions solved to tol*1e-6 (at most 1e-12)."""
        self.tol = tol
        self.rtol = rtol if rtol else float(np.clip(tol * 1e-2, 1e-13, 1e-6))
        self.atol = self.rtol * 1e-2
        self.fd = max(1e-9, np.sqrt(self.rtol) / 10)
        self.tip_tol = min(1e-12, tol * 1e-6)

    # ---- large-tau directions ---------------------------------------------
    def jac_rhs(self, y, t):
        """Jacobian of the PT right-hand side at the PT state y (used around KT only)"""
        J = np.zeros((20, 20))
        for i in range(20):
            dy = np.zeros(20); dy[i] = 1e-7 * max(1, abs(y[i]))
            J[:, i] = (self.pt.rhs(t, y + dy) - self.pt.rhs(t, y - dy)) / (2 * dy[i])
        return J

    def set_uv_basis(self):
        y = self.kt(self.T, *self.kt_ref)
        J = self.jac_rhs(y, self.T)
        self.eig_T_full = np.sort_complex(np.linalg.eigvals(J))
        J = J[np.ix_(self.keep, self.keep)]       # Z2: the even block (J does not mix even and odd)
        self.eig_T = np.sort_complex(np.linalg.eigvals(J))
        self.W = self.frozen_basis(self.T)
        self.ndec = self.W.shape[1]
        if self.uv_basis:
            self.W = self.propagated_basis(self.ndec)    # orthonormal basis of the allowed decaying subspace

    def frozen_basis(self, t):
        """eigen-directions of J at tau = t with Re(lambda) < decay_cut (ordered real Schur decomposition);
        only approximately decaying solutions, see propagated_basis"""
        J = self.jac_rhs(self.kt(t, *self.kt_ref), t)[np.ix_(self.keep, self.keep)]
        cut = self.decay_cut
        Tm, Z, sdim = sl.schur(J, output='real', sort=lambda re, im: re < cut)
        return Z[:, :sdim]

    def propagated_basis(self, n, step=0.5):
        """Decaying subspace at tau = T from the linearised equations around the reference KT solution.

        The eigen-directions of J frozen at tau = T are only approximately decaying solutions: the KT
        background depends on tau (h ~ tau e^{-4 tau/3}), which shifts them by O(1/T). Instead, n vectors
        (started from the frozen basis at T + uv_length) are integrated inward with d/dtau v = J(tau) v,
        re-orthonormalised every `step`. Their span converges to the n-dimensional subspace that grows
        fastest inward, i.e. the n fastest-decaying solutions; the slowest excluded direction (r^-1) is
        suppressed by about exp(-(2/3) uv_length) relative to the slowest allowed one (r^-3)."""
        T1 = self.T + self.uv_length
        Q = self.frozen_basis(T1)[:, :n]
        m = len(self.keep)

        def rhs(t, u):
            J = self.jac_rhs(self.kt(t, *self.kt_ref), t)[np.ix_(self.keep, self.keep)]
            return (J @ u.reshape(m, n)).ravel()
        grid = np.linspace(T1, self.T, int(round(self.uv_length / step)) + 1)
        for a, b in zip(grid[:-1], grid[1:]):
            sol = solve_ivp(rhs, (a, b), Q.ravel(), method='DOP853', rtol=1e-10, atol=1e-12)
            Q, _ = np.linalg.qr(sol.y[:, -1].reshape(m, n))
        return Q

    def kt_state(self, ktp):
        tau1, As = ktp
        return self.kt(self.T, self.r0, tau1, As)

    # ---- unknown vector layout ------------------------------------------
    def pack(self, tip_par, S, c, ktp, kind='y'):
        """S: states at the cut points. kind='y': PT 20-vectors or BGH 16-vectors (phi, phi'), converted to the
        internal variables z; kind='z': z-vectors as returned by unpack."""
        if kind == 'y':
            S = [self.to_z(self.red(s), t) for s, t in zip(S, self.nodes[1:-1])]
        return np.concatenate([[float(tip_par[k]) for k in self.unknown_tip], np.concatenate(S), c, ktp])

    def unpack(self, x):
        nt = len(self.unknown_tip)
        tp = dict(self.fixed_tip)
        for i, k in enumerate(self.unknown_tip):
            tp[k] = mp.mpf(x[i])
        n = self.n
        S = [x[nt + n * i: nt + n * (i + 1)] for i in range(self.K - 1)]       # reduced z-vectors
        o = nt + n * (self.K - 1)
        return tp, S, x[o:o + self.ndec], x[o + self.ndec:o + self.ndec + 2]

    def initial_guess(self, tip_par, state_fn, ktp):
        """tip_par: dict of all tip parameters; state_fn(t) -> PT 20-vector (or BGH 16-vector); ktp = (tau1, A_s)"""
        S = [state_fn(t) for t in self.nodes[1:-1]]
        c = self.W.T @ self.red_pt(self._pt(state_fn(self.T)) - self.kt_state(ktp))
        return self.pack(tip_par, S, c, np.array(ktp, float))

    def guess_from_boundaries(self, tip_par, ktp, ref_fn, thr=0.5, verbose=True):
        """Starting guess whose cut-point states follow the equations from both ends.

        tip_par : all 8 tip parameters (possibly changed from the reference)
        ktp     : (tau1, A_s) at tau = T (possibly changed)
        ref_fn  : reference solution, ref_fn(t) -> PT 20-vector or BGH 16-vector (analytic KS or a saved solution)

        From the tip: integrate piece by piece from the tip state given by tip_par, as long as every
        piece integrates and the state stays within thr (relative) of the reference.
        From tau = T: start at y_KT(T; ktp) + reference's decaying deviation, integrate inward the same way.
        Cut points reached from neither side get the reference plus a deviation interpolated linearly
        between the last states reached from the two sides."""
        nodes = self.nodes
        ref = [self.red(ref_fn(t)) for t in nodes]
        far = lambda y, k: np.max(np.abs(y - ref[k]) / np.maximum(1.0, np.abs(ref[k]))) > thr

        self.tip.solve({k: mp.mpf(v) for k, v in tip_par.items()}, tol=self.tip_tol)
        fwd = {0: self.tip_state(self.delta)}
        k = 0
        while k < self.K - 1:
            y = self.flow(fwd[k], nodes[k], nodes[k + 1])
            if y is None or far(y, k + 1):
                break
            fwd[k + 1] = y
            k += 1
        c = self.W.T @ self.red_pt(self.to_pt(ref[-1]) - self.kt_state(ktp))
        bwd = {self.K: self.end_state(c, ktp)}
        k = self.K
        while k > 1:
            y = self.flow(bwd[k], nodes[k], nodes[k - 1])
            if y is None or far(y, k - 1):
                break
            bwd[k - 1] = y
            k -= 1
        kf, kb = max(fwd), min(bwd)
        S = []
        for k in range(1, self.K):
            if k in fwd and (k not in bwd or k <= (kf + kb) // 2):
                S.append(fwd[k])
            elif k in bwd:
                S.append(bwd[k])
            else:                                   # gap: interpolate the deviation from the reference
                w = (nodes[k] - nodes[kf]) / (nodes[kb] - nodes[kf])
                dev = (1 - w) * (fwd[kf] - ref[kf]) + w * (bwd[kb] - ref[kb])
                S.append(ref[k] + dev)
        # every piece must integrate from its starting state: a state reached from the tip can still be one
        # from which the next piece runs away (growing modes). Replace such states by the interpolated
        # deviation, or else by the reference itself.
        def interp(k):
            w = (nodes[k] - nodes[kf]) / (nodes[kb] - nodes[kf]) if kb > kf else 0.0
            return ref[k] + (1 - w) * (fwd[kf] - ref[kf]) + w * (bwd[kb] - ref[kb])
        replaced = []
        for k in range(1, self.K):
            if self.flow(S[k - 1], nodes[k], nodes[k + 1]) is None:
                for cand, how in [(interp(k), 'interpolated'), (ref[k], 'reference')]:
                    if self.flow(cand, nodes[k], nodes[k + 1]) is not None:
                        S[k - 1] = cand
                        replaced.append('%g (%s)' % (nodes[k], how))
                        break
        if verbose:
            print('starting guess: from the tip up to tau = %g, from tau = T down to tau = %g%s'
                  % (nodes[kf], nodes[kb], '' if kb <= kf + 1 else ', interpolated in between'), flush=True)
            if replaced:
                print('  replaced states from which the next piece does not integrate, at tau = '
                      + ', '.join(replaced), flush=True)
        return self.pack(tip_par, S, c, np.array(ktp, float))

    # ---- equations -------------------------------------------------------
    def _atol(self, s):
        """absolute tolerance of a piece, scaled with the size of its initial state: near a brane tip the state
        has components of size ~1/tau (e.g. 400), so the right-hand side has rounding errors ~1e-16 * 400 and a
        fixed atol of 1e-14 cannot be met by components passing near zero (step size collapses)."""
        return self.atol * max(1.0, float(np.max(np.abs(s))))

    def pmap(self, f, tasks):
        """[f(t) for t in tasks], with self.workers > 1 in that many forked processes. f may be a closure: the
        workers are forked at every call, so they see the current state of self (right-hand side, lam, ...);
        only the tasks and the results are transferred. Results are identical to the serial evaluation."""
        tasks = list(tasks)
        if self.workers <= 1 or len(tasks) < 2:
            return [f(t) for t in tasks]
        import multiprocessing as mpr
        global _PMAP_FUNC
        _PMAP_FUNC = f
        try:
            with mpr.get_context('fork').Pool(min(self.workers, len(tasks))) as pool:
                return pool.map(_pmap_call, tasks, chunksize=1)
        finally:
            _PMAP_FUNC = None

    def flow(self, s, a, b, ymax=1e4, max_evals=50000):
        """Integrate one piece from the (BGH) state s at tau=a to tau=b; returns the state at b. Integrated in
        u = log tau with z = (phi, tau phi'):  dphi/du = tau phi',  d(tau phi')/du = tau phi' + tau^2 phi''.
        Returns None if the integration fails: a component of z exceeds ymax in size, the right-hand side cannot
        be evaluated (overflow, singular matrix), or more than max_evals evaluations are needed."""
        if not np.all(np.isfinite(s)):
            return None
        count = [0]
        z0 = self.to_z(s, a)

        def rhs(u, z):
            count[0] += 1
            if count[0] > max_evals:
                raise _IntegrationAbort
            t = np.exp(u)
            d2 = self.sys.rhs(t, z / self.zscale(t))[NU // 2:]        # complex z: see jacobian
            return np.concatenate([z[NU // 2:], z[NU // 2:] + t * t * d2])

        def runaway(u, z):
            return ymax - np.max(np.abs(z))
        runaway.terminal = True
        try:
            with np.errstate(all='ignore'):
                sol = solve_ivp(rhs, (np.log(a), np.log(b)), z0, method='DOP853', rtol=self.rtol,
                                atol=self._atol(z0), events=runaway)
        except (_IntegrationAbort, ValueError, np.linalg.LinAlgError, OverflowError):
            return None
        if sol.status != 0 or not np.all(np.isfinite(sol.y[:, -1])):
            return None
        return self.to_y(sol.y[:, -1], b)

    def states(self, x, tip_data=None):
        tp, S, c, ktp = self.unpack(x)
        self.tip_failed = False
        if tip_data is None:
            try:
                self.tip.solve(tp, tol=self.tip_tol)
                tip_data = self.tip_state(self.delta)
                self.tip_failed = (self.tip.res > max(1e-6, 1e3 * self.tip_tol)
                                   or not np.all(np.isfinite(tip_data)))
            except (ZeroDivisionError, ValueError, OverflowError, np.linalg.LinAlgError):
                self.tip_failed = True
                tip_data = np.full(NU, np.nan)
        return ([tip_data] + [self.to_y(s, t) for s, t in zip(S, self.nodes[1:-1])]
                + [self.end_state(c, ktp)])

    def residual(self, x, tip_data=None):
        """mismatch at the end of every piece; pieces whose integration failed get PENALTY entries and
        are listed in self.failed (piece k runs from nodes[k] to nodes[k+1]; 'tip' = tip conditions)"""
        st = self.states(x, tip_data)
        self.failed = ['tip'] if self.tip_failed else []
        out = []
        ends = self.pmap(lambda k: None if (k == 0 and self.tip_failed) else
                         self.flow(st[k], self.nodes[k], self.nodes[k + 1]), range(self.K))
        for k in range(self.K):
            y = ends[k]
            if y is None:
                if k not in self.failed:
                    self.failed.append(k)
                out.append(np.full(self.n, PENALTY))
            else:
                out.append((y - st[k + 1]) * self.zscale(self.nodes[k + 1]))
        return np.concatenate(out)

    def describe_failures(self):
        parts = []
        for f in self.failed:
            parts.append('tip conditions not solved' if f == 'tip'
                         else 'piece %g-%g' % (self.nodes[f], self.nodes[f + 1]))
        return ', '.join(parts)

    def jacobian(self, x):
        nt = len(self.unknown_tip)
        st = self.states(x)
        Dtip = self.tip_derivs(self.delta)
        n = self.n
        M = np.zeros((n * self.K, len(x)))
        # derivatives of each piece by complex step: the piece is integrated from (start + i eps v) and the
        # imaginary part of the result / eps is the derivative along v (the step sequence of the integrator does
        # not depend on the imaginary part, so this is the exact derivative of the computed flow; no step size
        # to choose: finite differences were either nonlinear (fast-growing directions near a brane tip) or
        # dominated by the integration error). First piece: only the directions in which the tip data can change
        # (a full 20x20 derivative there is dominated by modes that are singular at the tip). One task per
        # column, evaluated by pmap (in parallel if self.workers > 1).
        eps = 1e-30
        tasks = [(0, j) for j in range(nt)] + [(k, i) for k in range(1, self.K) for i in range(n)]

        def column(task):
            k, i = task
            a, b = self.nodes[k], self.nodes[k + 1]
            if k == 0:
                d = Dtip[:, self.tip.FREE.index(self.unknown_tip[i])]
                y = self.flow(st[0] + 1j * eps * d, a, b)
            else:
                e = np.zeros(n); e[i] = eps
                y = self.flow(self.to_y(self.to_z(st[k], a) + 1j * e, a), a, b)
            return None if y is None else y.imag * self.zscale(b) / eps

        fails = self.pmap(lambda k: self.flow(st[k], self.nodes[k], self.nodes[k + 1]) is None, range(self.K))
        if any(fails):
            k = fails.index(True)
            raise RuntimeError('derivatives requested at a point where piece %g-%g fails' % (self.nodes[k], self.nodes[k + 1]))
        for (k, i), c in zip(tasks, self.pmap(column, tasks)):
            col = i if k == 0 else nt + n * (k - 1) + i
            M[n * k:n * (k + 1), col] = 0.0 if c is None else c
        for k in range(self.K - 1):
            M[n * k:n * (k + 1), nt + n * k: nt + n * (k + 1)] -= np.eye(n)
        o = nt + n * (self.K - 1)
        tp, S, c, ktp = self.unpack(x)
        rows = slice(n * (self.K - 1), n * self.K)
        M[rows, o:o + self.ndec + 2] = -self.end_derivs(c, ktp)
        return M

    def end_derivs(self, c, ktp, h=1e-30):
        """d z(T) / d(c, tau1, A_s) (16 x (ndec + 2)): the decaying directions by complex step through the
        conversion to BGH variables, tau1 and A_s by finite differences of the KT state"""
        zT = self.zscale(self.T)
        D = np.zeros((NU, self.ndec + 2))
        c = np.asarray(c, float)
        for j in range(self.ndec):
            e = np.zeros(self.ndec, complex); e[j] = 1j * h
            D[:, j] = zT * self.end_state(c + e, ktp).imag / h
        y0 = self.end_state(c, ktp)
        for j in range(2):
            kp = np.array(ktp, float); hh = 1e-6 * max(1, abs(kp[j])); kp[j] += hh
            D[:, self.ndec + j] = zT * (self.end_state(c, kp) - y0) / hh
        return D

    def tip_linear(self, x, xref, s0ref, Dtip):
        dp = np.array([x[i] - xref[i] for i in range(len(self.unknown_tip))])
        cols = [self.tip.FREE.index(k) for k in self.unknown_tip]
        return s0ref + Dtip[:, cols] @ dp

    # ---- Newton's method ---------------------------------------------------
    def solve(self, x0, maxit=25, tol=None, verbose=True, rcond=1e-9, lam_min=1e-4):
        """Newton's method; linear steps solved by least squares (SVD pseudo-inverse of the Jacobian with columns
        scaled to unit norm), which never moves along directions in which the equations do not change.
        A step is accepted only if every piece integrates and |residual| decreases; otherwise it is
        halved, down to lam_min. Sets self.status to 'converged', 'start failed', 'stalled' or 'maxit'."""
        tol = self.tol if tol is None else tol
        x = x0.copy()
        self.history = []
        r = self.residual(x)
        nr = np.linalg.norm(r)
        if self.failed:
            self.status = 'start failed'
            if verbose:
                print("  starting guess unusable: %s. Use a smaller --perturb or a better start."
                      % self.describe_failures(), flush=True)
            self.x = x
            return x, nr
        self.status = 'maxit'
        best, since = (nr, x), 0
        for it in range(maxit):
            self.history.append(nr)
            if verbose:
                print("  Newton %2d: |residual| = %.3e" % (it, nr), flush=True)
            if nr < tol:
                self.status = 'converged'
                break
            best, since = ((nr, x), 0) if nr < best[0] else (best, since + 1)
            if since >= 4 and best[0] < 1e4 * tol:   # no improvement in 4 steps near tol: rounding level reached
                self.status = 'stalled'
                if verbose:
                    print("  Newton stopped: no improvement in 4 steps (rounding level of the residual?)", flush=True)
                break
            s0ref = self.tip_state(self.delta)
            M = self.jacobian(x)
            Dtip = self.tip_derivs(self.delta)
            # columns scaled to unit norm first: some unknowns (e.g. tau^2 tip coefficients, whose effect at the
            # tip point is ~ delta^2) have tiny columns, which would otherwise fall below rcond
            cn = np.linalg.norm(M, axis=0)
            cn[cn == 0] = 1.0
            U, s, Vt = np.linalg.svd(M / cn, full_matrices=False)
            keep = s > rcond * s[0]
            if verbose and not keep.all():
                print('        %d direction(s) below rcond = %.0e dropped (smallest singular value / largest %.1e)'
                      % ((~keep).sum(), rcond, s[-1] / s[0]), flush=True)
            step = -(Vt[keep].T @ ((U[:, keep].T @ r) / s[keep])) / cn
            lam, accepted, nfail = 1.0, False, 0
            while lam >= lam_min:
                xt = x + lam * step
                rt = self.residual(xt, self.tip_linear(xt, x, s0ref, Dtip))
                if self.failed:
                    nfail += 1
                elif np.linalg.norm(rt) < nr:
                    accepted = True
                    break
                lam /= 2
            if not accepted:
                self.status = 'stalled'
                if verbose:
                    print("  Newton stalled: no step down to %.0e of the full step reduces the residual"
                          % lam_min + (" (%d trial steps had failing pieces)" % nfail if nfail else ""), flush=True)
                break
            if verbose and lam < 1:
                print("        step shortened to %.3g of the full step%s" % (
                    lam, " (%d trial steps had failing pieces)" % nfail if nfail else ""), flush=True)
            x = xt
            r = self.residual(x)          # with the full tip solution
            nr = np.linalg.norm(r)
            if self.failed:               # linearised tip data passed, full tip data fails
                self.status = 'stalled'
                if verbose:
                    print("  Newton stopped: %s after the step" % self.describe_failures(), flush=True)
                break
        else:
            self.history.append(nr)
        if best[0] < nr:                  # return the best iterate
            nr, x = best
            if verbose:
                print("  returning the best iterate, |residual| = %.3e" % nr, flush=True)
        self.x = x
        return x, nr

    # ---- counting ---------------------------------------------------------

    def dense(self, x, npts=40, bgh=False):
        """solution on npts points per piece: (tau, states), PT 20-vectors (bgh=False) or BGH 16-vectors"""
        st = self.states(x)
        ts, ys = [], []
        for k in range(self.K):
            a, b = self.nodes[k], self.nodes[k + 1]
            sol = solve_ivp(self.sys.rhs, (a, b), st[k], method='DOP853', rtol=self.rtol, atol=self._atol(st[k]),
                            dense_output=True)
            tt = np.linspace(a, b, npts, endpoint=(k == self.K - 1))
            ts.append(tt); ys.append(sol.sol(tt).T)
        ys = np.vstack(ys)
        return np.concatenate(ts), ys if bgh else np.array([self.to_pt(u) for u in ys])

    def _pt(self, y):
        """PT 20-vector from a PT 20-vector or a BGH 16-vector"""
        y = np.asarray(y)
        return y if len(y) == 20 else self.to_pt(y)
