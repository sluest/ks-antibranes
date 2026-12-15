"""
Spin-0 fluctuations (4d momentum k, m^2 = -k^2) around a solution of our radial system, in the gauge-invariant form
of Berg-Haack-Muck (hep-th/0507285, sec. 3, "fake supergravity"), solved with the multiple-shooting set-up of
multishoot.MultiShoot (its cut points, its tip expansion, its UV directions).

1. Our system as BHM's 5d sigma model (d = 4).
   Our 1d action I = -int dtau [ (1/2N) G_ab phi'^a phi'^b + N V ] (lagrangian.py, BGH fields with A) is the
   reduction of  S5 = int sqrt(g5) [ -R/4 + (1/2) Gt_ab dphi^a dphi^b + Vt ]  on  ds5^2 = e^{2A} dx^2 + dr^2 with
     5d warp factor = our A,   proper radial distance  dr = e^{-4p} dtau,
     scalars phi^a = (x, y, p, f, k, F, Phi) (7),  Gt_ab = e^{-4p-4A} G_ab  (constant in A, p),  Vt = e^{4p-4A} V.
   (Check: BGH's flow phi' = (1/2) G^-1 dW becomes BHM's  phi_r^a = Gt^ab d_b Wt,  A_r = -(2/3) Wt  with
    Wt = (1/2) e^{-4A} W_BGH, and V = e^{4A-4p} [ (1/2) Wt_a Wt^a - (4/3) Wt^2 ]: BHM's relations for d = 4.)

2. Fluctuation equations (BHM eqs. eqa1, eqc, eqbd; derived for general backgrounds: below W^a := phi_r^a and
   W := -(3/2) A_r are background data, no first-order flow is used):
     [D_r^2 + 4 A_r D_r + e^{-2A} Box] a^a - (V^a_|c - R^a_bcd W^b W^d) a^c - W^a (c + b_r) - 2 V^a b = 0
     -4 W c + 4 W_a D_r a^a - 4 V_a a^a - 8 V b = 0           (normal Einstein equation)
     b = -W_a a^a / W                                      (mixed Einstein equations, k != 0)
   a^a: gauge-invariant scalar fluctuation (= delta phi^a in the gauge delta A = 0), b: lapse, c: shift part.
   D_r a^a = a^a_r + Gamma^a_bc W^b a^c; indices with Gt; V^a_|c covariant Hessian, R Riemann tensor of Gt.
   Box -> m^2 for e^{ik.x}, k^2 = -m^2. m^2 is in units of our A (m^2_BHM = 0.298721 m^2 on KS).

3. First-order form: Y = (a, D_r a) (14 numbers), dY/dtau = L(tau, m^2) Y = (L0 + m^2 L1) Y.
"""
import numpy as np
import sympy as sp
from . import bgh
from . import lagrangian as lg

IDX = [0, 1, 2, 4, 5, 6, 7]                       # the 7 scalars in the BGH ordering (without A)
_s8 = bgh._s
_A, _p = _s8[3], _s8[2]
_s7 = [_s8[i] for i in IDX]
_PB = bgh._P
_Gt = [sp.simplify(bgh._Gd[i] * sp.exp(-4 * _p - 4 * _A)) for i in IDX]
_Vt = sp.simplify(sp.expand(lg._V * sp.exp(4 * _p - 4 * _A)))


def _geometry():
    n = 7
    g = _Gt
    Gam = [[[0] * n for _ in range(n)] for _ in range(n)]          # Gam[a][b][c] = Gamma^a_bc (diagonal metric)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                t = 0
                if a == b:
                    t += sp.diff(g[a], _s7[c])
                if a == c:
                    t += sp.diff(g[a], _s7[b])
                if b == c:
                    t -= sp.diff(g[b], _s7[a])
                Gam[a][b][c] = sp.simplify(t / (2 * g[a]))
    # R^a_bcd = d_c Gam^a_bd - d_d Gam^a_bc + Gam^a_ce Gam^e_bd - Gam^a_de Gam^e_bc
    Rie = [[[[0] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    t = sp.diff(Gam[a][b][d], _s7[c]) - sp.diff(Gam[a][b][c], _s7[d])
                    t += sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(n))
                    Rie[a][b][c][d] = sp.simplify(t)
    dV = [sp.diff(_Vt, s) for s in _s7]
    # covariant Hessian V_{|ac} = d_a d_c V - Gam^e_ac d_e V (lower indices)
    HV = [[sp.diff(dV[a], _s7[c]) - sum(Gam[e][a][c] * dV[e] for e in range(n)) for c in range(n)] for a in range(n)]
    return Gam, Rie, dV, HV


_Gam, _Rie, _dVt, _HV = _geometry()
_args = (_s7, _PB)
f_G = sp.lambdify(_args, _Gt, 'numpy')
f_Gam = sp.lambdify(_args, _Gam, 'numpy')
f_Rie = sp.lambdify(_args, _Rie, 'numpy')
f_V = sp.lambdify(_args, _Vt, 'numpy')
f_dV = sp.lambdify(_args, _dVt, 'numpy')
f_HV = sp.lambdify(_args, _HV, 'numpy')


# ---- background data and the first-order system ---------------------------------------------------------------
def background(y, P, gs):
    """quantities of the 5d sigma model at the PT state y (20): dict with phi7, W^a = phi_r, A, A_r, A_rr,
    D_r phi_r (vector), p, p_tau, A_tau, phi_tau, phi_tautau (8 BGH components), P_B"""
    y = np.asarray(y, float)
    ypp = lg.ypp_lagrangian(y, P, gs)
    phi, dphi, ddphi, PB = lg.to_bgh(y, ypp, P, gs)
    p, A, pt, At = phi[2], phi[3], dphi[2], dphi[3]
    e4 = np.exp(4 * p)
    ph7, d7, dd7 = phi[IDX], dphi[IDX], ddphi[IDX]
    Wa = e4 * d7                                       # phi_r^a
    Ar = e4 * At
    Arr = e4 * e4 * (ddphi[3] + 4 * pt * At)
    prr = e4 * e4 * (dd7 + 4 * pt * d7)
    Gam = np.array(f_Gam(ph7, PB), float)
    Dphi = prr + np.einsum('abc,b,c->a', Gam, Wa, Wa)
    return dict(phi=phi, dphi=dphi, ddphi=ddphi, PB=PB, ph7=ph7, Wa=Wa, A=A, Ar=Ar, Arr=Arr, Dphi=Dphi, Gam=Gam,
                p=p, e4=e4)


def system(bd):
    """(L0, L1): dY/dtau = (L0 + m^2 L1) Y, Y = (a, D_r a), from the background data bd (see module docstring)"""
    ph7, PB = bd['ph7'], bd['PB']
    G = np.array(f_G(ph7, PB), float)
    Rie = np.array(f_Rie(ph7, PB), float)
    V = float(f_V(ph7, PB)); dVl = np.array(f_dV(ph7, PB), float); HV = np.array(f_HV(ph7, PB), float)
    Wa, Ar, Arr, Dphi, Gam = bd['Wa'], bd['Ar'], bd['Arr'], bd['Dphi'], bd['Gam']
    W = -1.5 * Ar
    Wl = G * Wa
    Vu = dVl / G
    Mpot = HV / G[:, None] - np.einsum('abcd,b,d->ac', Rie, Wa, Wa)
    bv = -Wl / W                                       # lapse  b = bv . a
    Dbv = -(G * Dphi) / W + Wl * (-1.5 * Arr) / W**2    # D_r bv
    # c + d_r b = [ -V_a/W - 2 V bv_a / W + Dbv_a ] a^a   (the D_r a terms cancel: W_a/W + bv_a = 0)
    Ca = Mpot + np.outer(Wa, -dVl / W - 2 * V * bv / W + Dbv) + 2 * np.outer(Vu, bv)
    Cd = -4 * Ar * np.eye(7)
    GW = np.einsum('abc,b->ac', Gam, Wa)
    L0 = bd['e4'] ** -1 * np.block([[-GW, np.eye(7)], [Ca, Cd - GW]])
    L1 = np.zeros((14, 14)); L1[7:, :7] = -np.exp(-2 * bd['A']) / bd['e4'] * np.eye(7)
    return L0, L1


def to_Y(y, dy, P, gs, bd=None):
    """PT perturbation dy (20, at the state y) -> Y = (a, D_r a): a = delta phi in the gauge delta A = 0"""
    y = np.asarray(y, float)
    bd = bd or background(y, P, gs)
    h = 1e-30
    c1 = lg.to_bgh(y + 1j * h * np.asarray(dy), np.zeros(10), P, gs)
    d0, d1 = c1[0].imag / h, c1[1].imag / h          # delta phi, (delta phi)_tau   (8 BGH components)
    dphi, ddphi = bd['dphi'], bd['ddphi']
    xi = -d0[3] / dphi[3]
    dxi = -d1[3] / dphi[3] + d0[3] * ddphi[3] / dphi[3] ** 2
    a8 = d0 + xi * dphi
    da8 = d1 + dxi * dphi + xi * ddphi
    a, a_t = a8[IDX], da8[IDX]
    return np.concatenate([a, bd['e4'] * a_t + np.einsum('abc,b,c->a', bd['Gam'], bd['Wa'], a)])


# ---- multiple shooting on the solver's cut points ------------------------------------------------------------
RANK_TOL = 1e-9       # relative size below which a direction of the tip or UV basis counts as dependent on the others


class ModeShoot:
    """Eigenvalue problem for the spin-0 fluctuations around the solution x of the MultiShoot ms, on ms's cut points.

    Unknowns: alpha (tip: combinations of the tip-series perturbations), the states Y at the inner cut points,
    beta (UV: combinations of ms's allowed decaying directions at T), and m^2.
    Equations: on every piece k (cut point t_k to t_{k+1}),  Phi_k(m^2) Y_k - Y_{k+1} = 0,  Y_0 = Tip alpha,
    Y_K = UV beta, plus one normalisation.  Phi_k = transfer matrix of dY/dtau = (L0 + m^2 L1) Y over piece k.
      tip: the static perturbations of ms's tip expansion (ms.tip.dy_dpar) with the brane charge fixed (p0 held for
           brane tips), restricted to the Z2-even ones (chi, a^2 + e^{2g} unchanged); A0 is free.
      UV : the decaying directions ms.W of the solver (deviations from KT allowed at T; tau1, A_s not changed).
    The m^2 dependence of the tip and UV conditions is neglected (the m^2 term is O(m^2 delta^2) at the tip, and
    the cutoff condition at T is the solver's static one)."""

    def __init__(self, ms, x, npts=160, rtol=1e-11):
        from scipy.interpolate import CubicSpline
        from scipy.integrate import solve_ivp
        self.ms, self.P, self.gs, self.rtol = ms, ms.P, ms.gs, rtol
        self.nodes = np.asarray(ms.nodes, float)
        st = ms.states(x)                            # BGH states; this module works with PT 20-states
        self.st = [ms.to_pt(u) for u in st]
        # background on each piece, and L0, L1 tabulated in u = log tau
        self.pieces, self.bg_sol = [], []
        for k in range(ms.K):
            a_, b_ = self.nodes[k], self.nodes[k + 1]
            sol = solve_ivp(ms.sys.rhs, (a_, b_), st[k], method='DOP853', rtol=1e-12, atol=1e-13, dense_output=True)
            us = np.linspace(np.log(a_), np.log(b_), npts)
            L0s, L1s = [], []
            for u in us:
                l0, l1 = system(background(ms.to_pt(sol.sol(np.exp(u))), self.P, self.gs))
                L0s.append(l0); L1s.append(l1)
            self.pieces.append((CubicSpline(us, np.array(L0s)), CubicSpline(us, np.array(L1s))))
            self.bg_sol.append(sol)
        self.info = {}
        self.tip = self._tip_basis()
        self.uv = self._uv_basis()

    # boundary conditions
    def _z2_even(self, V, y0):
        """columns of V (20 x m, perturbations at the state y0) -> basis of their Z2-even combinations"""
        from .pt_odes import UNK
        ia, ig, ic = UNK.index('a'), UNK.index('g'), UNK.index('chi')
        a, g, da, dg = y0[ia], y0[ig], y0[10 + ia], y0[10 + ig]
        cons = np.zeros((4, 20))
        cons[0, ic] = 1; cons[1, 10 + ic] = 1
        cons[2, ia] = 2 * a; cons[2, ig] = 2 * np.exp(2 * g)
        cons[3, ia] = 2 * da; cons[3, 10 + ia] = 2 * a
        cons[3, ig] = 4 * np.exp(2 * g) * dg; cons[3, 10 + ig] = 2 * np.exp(2 * g)
        nrm = np.linalg.norm(V, axis=0); nrm[nrm == 0] = 1
        _, s, Vt = np.linalg.svd(cons @ (V / nrm))
        # (columns normalised: Z2-odd directions violate the conditions at order 1; the solver's UV directions are
        #  those of the reference KT state, Z2-even there, and violate them at the actual state at T by ~ a(T))
        rank = int(np.sum(s > 1e-3))
        return (V / nrm) @ Vt[rank:].T

    def _Ybasis(self, y0, V, label):
        Y = np.array([to_Y(y0, V[:, j], self.P, self.gs) for j in range(V.shape[1])]).T
        U, s, _ = np.linalg.svd(Y / np.linalg.norm(Y, axis=0), full_matrices=False)
        rank = int(np.sum(s > RANK_TOL * s[0]))
        self.info[label] = (V.shape[1], rank, s)
        return U[:, :rank]

    def _tip_basis(self):
        ms = self.ms
        D = ms.tip.dy_dpar(ms.delta)
        held = ['p0'] if ms.tip_type != 'regular' else []
        cols = [D[:, j] for j, k in enumerate(ms.tip.FREE) if k not in held]
        y0 = np.asarray(self.st[0], float)
        return self._Ybasis(y0, self._z2_even(np.array(cols).T, y0), 'tip')

    def _uv_basis(self):
        ms = self.ms
        yT = np.asarray(self.st[-1], float)
        zT = ms.red_pt(yT)
        h = 1e-30
        V = np.array([ms.emb_pt(zT + 1j * h * ms.W[:, j]).imag / h for j in range(ms.W.shape[1])]).T
        V = self._z2_even(V, yT)
        # the solver's decaying directions include one that violates the Hamiltonian constraint (its coefficient
        # vanishes in any solution that starts at the tip): keep the combinations with delta E_N = 0
        dEN = np.array([self._dEN(yT, V[:, j]) for j in range(V.shape[1])])
        _, s, Vt = np.linalg.svd(dEN[None, :] / np.linalg.norm(dEN))
        self.info['uv E_N'] = dEN
        return self._Ybasis(yT, V @ Vt[1:].T, 'uv')

    def _dEN(self, y, dy):
        """linearised Hamiltonian constraint E_N = (1/2) G phi' phi' - V along dy (complex step)"""
        h = 1e-30
        phi, dphi, _, PB = lg.to_bgh(np.asarray(y, float) + 1j * h * np.asarray(dy), np.zeros(10), self.P, self.gs)
        G = np.array(lg._G(phi, PB))
        return (0.5 * G @ dphi ** 2 - lg._Vf(phi, PB)).imag / h

    # transfer matrices
    def transfer(self, k, m2, deriv=True):
        """Phi_k(m2) and d Phi_k / d m2 over piece k"""
        from scipy.integrate import solve_ivp
        L0, L1 = self.pieces[k]

        def rhs(u, z):
            t = np.exp(u)
            l0, l1 = L0(u), L1(u)
            Z = z.reshape(14, -1)
            P_ = (l0 + m2 * l1) @ Z[:, :14]
            if not deriv:
                return (t * P_).ravel()
            D_ = (l0 + m2 * l1) @ Z[:, 14:] + l1 @ Z[:, :14]
            return (t * np.hstack([P_, D_])).ravel()
        z0 = np.hstack([np.eye(14), np.zeros((14, 14))]) if deriv else np.eye(14)
        a_, b_ = np.log(self.nodes[k]), np.log(self.nodes[k + 1])
        sol = solve_ivp(rhs, (a_, b_), z0.ravel(), method='DOP853', rtol=self.rtol, atol=1e-14)
        Z = sol.y[:, -1].reshape(14, -1)
        return (Z[:, :14], Z[:, 14:]) if deriv else (Z, None)

    def matrix(self, m2, deriv=True):
        """the multiple-shooting matrix J(m2) (14K x 14K) acting on (alpha, Y_1 .. Y_{K-1}, beta), and dJ/dm2"""
        K = len(self.nodes) - 1
        tip = self.tip
        nt, nu = tip.shape[1], self.uv.shape[1]
        n = nt + 14 * (K - 1) + nu
        J = np.zeros((14 * K, n)); dJ = np.zeros((14 * K, n))
        col = lambda k: slice(nt + 14 * (k - 1), nt + 14 * k)
        for k in range(K):
            Ph, dPh = self.transfer(k, m2, deriv)
            rows = slice(14 * k, 14 * (k + 1))
            if k == 0:
                J[rows, :nt] = Ph @ tip
                if deriv: dJ[rows, :nt] = dPh @ tip
            else:
                J[rows, col(k)] = Ph
                if deriv: dJ[rows, col(k)] = dPh
            if k < K - 1:
                J[rows, col(k + 1)] = -np.eye(14)
            else:
                J[rows, n - nu:] = -self.uv
        return J, dJ

    def sign_det(self, m2):
        """sign and log|det| of J(m2): the sign changes at each (simple) eigenvalue; J is square when the tip and UV
        conditions each give 7 directions"""
        J, _ = self.matrix(m2, deriv=False)
        return np.linalg.slogdet(J)

    def smin(self, m2):
        J, _ = self.matrix(m2, deriv=False)
        cn = np.linalg.norm(J, axis=0)
        return np.linalg.svd(J / cn, compute_uv=False)[-1]

    def eigen(self, m2, tol=1e-9, maxit=30, verbose=False):
        """Newton's method for (u, m2): J(m2) u = 0 with the normalisation  e . u = 1  (e: the starting null
        direction); returns m2, u and the final residual"""
        J, _ = self.matrix(m2, deriv=False)
        cn = np.linalg.norm(J, axis=0)
        e = np.linalg.svd(J / cn)[2][-1] / cn
        u = e / (e @ e)
        for it in range(maxit):
            J, dJ = self.matrix(m2)
            r = np.concatenate([J @ u, [e @ u - 1]])
            res = np.linalg.norm(r[:-1]) / np.linalg.norm(J @ np.abs(u) + 1e-300)
            if verbose:
                print('  eigen %2d: m2 %.10f  residual %.2e' % (it, m2, res))
            if res < tol:
                break
            Jb = np.zeros((J.shape[0] + 1, J.shape[1] + 1))
            Jb[:-1, :-1] = J; Jb[:-1, -1] = dJ @ u; Jb[-1, :-1] = e
            du = np.linalg.solve(Jb, -r)
            u, m2 = u + du[:-1], m2 + du[-1]
        self.u, self.m2 = u, m2
        return m2, u, res

    def profile(self, u=None, m2=None, npts=40):
        """tau and Y(tau) (14 x N) of the mode u on all pieces (piece k started from its own Y_k)"""
        from scipy.integrate import solve_ivp
        u = self.u if u is None else u
        m2 = self.m2 if m2 is None else m2
        K = len(self.nodes) - 1
        tip = self.tip
        nt = tip.shape[1]
        states = [tip @ u[:nt]] + [u[nt + 14 * (k - 1): nt + 14 * k] for k in range(1, K)]
        ts, Ys, jumps = [], [], []
        for k in range(K):
            L0, L1 = self.pieces[k]
            a_, b_ = np.log(self.nodes[k]), np.log(self.nodes[k + 1])
            sol = solve_ivp(lambda uu, z: np.exp(uu) * (L0(uu) + m2 * L1(uu)) @ z, (a_, b_), states[k],
                            method='DOP853', rtol=self.rtol, atol=1e-16, dense_output=True)
            uu = np.linspace(a_, b_, npts, endpoint=(k == K - 1))
            ts.append(np.exp(uu)); Ys.append(sol.sol(uu))
            end = sol.y[:, -1]
            nxt = states[k + 1] if k < K - 1 else self.uv @ u[-self.uv.shape[1]:]
            jumps.append(np.linalg.norm(end - nxt) / max(np.linalg.norm(nxt), 1e-300))
        return np.concatenate(ts), np.hstack(Ys), np.array(jumps)



def mass_unit(d):
    """Factor between m^2 of this module, which is in units set by the solution's own normalisation of A, and m^2 in
    units of 1 / (h(0)^{1/2} g_s M alpha') with h(0) the warp factor at the tip of KS and the four-dimensional
    coordinates normalised as for KS (A_s + tau1/3 = 1/3). d: dictionary of the solution file."""
    from .ks_analytic import ks_warp
    gs, M = d['settings']['gs'], d['settings']['M']
    I = d['KT']['As'] + d['KT']['tau1'] / 3
    return M * np.sqrt(gs * ks_warp(0.0, gs, M)) * np.exp(-2 * (I - 1 / 3))


def check_square(md):
    """Stop with an explanation if the matching problem is not square. This happens for solutions deep inside a
    spiral, where the tip series at the small matching point no longer resolves all tip directions."""
    nt, nu = md.info['tip'][1], md.info['uv'][1]
    if nt + nu != 14:
        raise SystemExit('The fluctuation problem of this solution cannot be set up: %d independent directions at the '
                         'tip and %d at the cutoff were found, 14 are needed. This occurs deep inside a spiral.' % (nt, nu))


def find_modes(md, unit, lo, hi, step, nmax=None):
    """Eigenvalues of the fluctuation problem md (ModeShoot) between lo and hi (in the units of mass_unit), located by
    sign changes of the determinant of the matching conditions on a grid of spacing step, then bisection and Newton's
    method. Returns a list of (m^2 in these units, eigenvector of the matching problem). Two eigenvalues inside one
    grid step are missed."""
    check_square(md)
    grid = np.arange(lo, hi + 1e-9, step)
    found = []
    sa = md.sign_det(grid[0] / unit)[0]
    for i in range(len(grid) - 1):
        sb = md.sign_det(grid[i + 1] / unit)[0]
        if sa != sb:
            a, b = grid[i], grid[i + 1]
            while b - a > 1e-3 * step:
                c = 0.5 * (a + b)
                if md.sign_det(c / unit)[0] == sa:
                    a = c
                else:
                    b = c
            m2, u, res = md.eigen(0.5 * (a + b) / unit)
            found.append((m2 * unit, u))
            if nmax is not None and len(found) == nmax:
                break
        sa = sb
    return found
