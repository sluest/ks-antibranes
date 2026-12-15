"""On-shell action of a solution.

    I~ = I_bulk + [W/2]_0^T = -(1/2) int_0^T dtau G_ab (phi'^a - G^ac d_c W / 2)(phi'^b - G^bd d_d W / 2)

with G_ab and W of the one-dimensional action (bgh.py, lagrangian.py). I~ vanishes on solutions of the first-order
equations (KS, KT) and is negative otherwise. For solutions with the same UV data, -I~ is the energy per unit
four-dimensional volume above KS (see energy.py).
"""
import numpy as np
from scipy.integrate import solve_ivp
from . import lagrangian as lg


class _LogPiece:
    """dense solution of one piece integrated in u = log tau with z = (phi, tau phi') (as ms.flow), BGH states (16);
    sol(tau) -> u = (phi, phi')"""

    def __init__(self, ms, s0, a, b, f, rtol):
        def g(u, z):
            t = np.exp(u)
            d2 = f(t, z / np.concatenate([np.ones(8), np.full(8, t)]))[8:]
            return np.concatenate([z[8:], z[8:] + t * t * d2])
        z0 = np.asarray(s0) * np.concatenate([np.ones(8), np.full(8, a)])
        self.s = solve_ivp(g, (np.log(a), np.log(b)), z0, method='DOP853', rtol=rtol,
                           atol=1e-13 * max(1.0, float(np.max(np.abs(z0)))), dense_output=True)

    def sol(self, tt):
        z = self.s.sol(np.log(tt))
        tt = np.asarray(tt, float)
        return z / (np.concatenate([np.ones(8), np.full(8, float(tt))]) if tt.ndim == 0
                    else np.vstack([np.ones((8, tt.size)), np.tile(tt, (8, 1))]))


def dense(ms, x, rhs=None, rtol=1e-12):
    """piecewise dense solution of the MultiShoot solution x on ms.nodes (each piece integrated in log tau, as the
    solver does: near a brane tip, integrating in tau needs very small steps); list of objects with sol(tau) -> u
    (BGH state (phi, phi'), 16)"""
    st = ms.states(x)
    f = rhs or ms.sys.rhs
    return [_LogPiece(ms, st[k], ms.nodes[k], ms.nodes[k + 1], f, rtol) for k in range(ms.K)]


def _dW():
    """d(W/2)/d phi times 2 (lambdified once)"""
    if not hasattr(_dW, 'f'):
        from . import bgh
        import sympy as sp
        _dW.f = sp.lambdify((bgh._s, bgh._P), [sp.diff(bgh.SIGN_W * bgh._W, v) for v in bgh._s], 'numpy')
    return _dW.f


def action_tilde(ms, x, rhs=None, ngl=60):
    """I~ = I_bulk + [W/2]_delta^T = -(1/2) int_delta^T G (phi' - G^-1 dW/2)^2 dtau along the configuration x
    (Gauss-Legendre per piece, the first pieces in log tau); as constrained.action_tilde, for the right-hand side rhs
    (default ms.sys.rhs)"""
    action_tilde.dW = _dW()
    rhs = rhs or ms.sys.rhs
    xg, wg = np.polynomial.legendre.leggauss(ngl)
    total = 0.0
    for k, sol in enumerate(dense(ms, x, rhs)):
        lo, hi = ms.nodes[k], ms.nodes[k + 1]
        if hi <= 1.0:
            u = 0.5 * (np.log(hi) - np.log(lo)) * xg + 0.5 * (np.log(hi) + np.log(lo))
            t = np.exp(u); w = 0.5 * (np.log(hi) - np.log(lo)) * wg * t
        else:
            t = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo); w = 0.5 * (hi - lo) * wg
        PB = -np.sqrt(ms.gs) * ms.P
        for tt, ww in zip(t, w):
            u = sol.sol(tt); phi, dphi = u[:8], u[8:]
            G = lg.G_diag(phi, PB)
            dev = dphi - 0.5 * np.array(action_tilde.dW(phi, PB), float) / G
            total += -0.5 * ww * (G @ dev ** 2)
    return total


def action_tip(ms, tp, tmin=1e-6, ngl=80):
    """I~ on [0, delta] from the tip series of ms with tip parameters tp: Gauss-Legendre in log tau on [tmin, delta],
    plus [0, tmin] = tmin * density(tmin). Brane tips: the density per unit tau tends to a constant at the tip (each
    decade of tau contributes 10 times less than the next). The piece [0, 1e-6] is ~2e-8 and differs between branch 1
    and 2 at |n| = 0.01014 by ~2e-9 (5% of the barrier)."""
    dW = _dW()
    ms.tip.solve(tp, tol=1e-14)
    PB = -np.sqrt(ms.gs) * ms.P

    def density(t):
        u = np.asarray(ms.tip_state(t), float); phi, dphi = u[:8], u[8:]
        G = lg.G_diag(phi, PB)
        dev = dphi - 0.5 * np.array(dW(phi, PB), float) / G
        return -0.5 * (G @ dev ** 2)

    xg, wg = np.polynomial.legendre.leggauss(ngl)
    if getattr(ms, 'tip_kind', '') == 'singular':     # density ~ tau^(2/5): [0, tmin] = tmin density(tmin) / 1.4
        tmin = 1e-4
        tail = tmin * density(tmin) / 1.4
    else:
        tail = tmin * density(tmin)
    a, b = np.log(tmin), np.log(ms.delta)
    tot = tail
    for u, w in zip(0.5 * (b - a) * xg + 0.5 * (b + a), 0.5 * (b - a) * wg):
        tot += w * np.exp(u) * density(np.exp(u))
    return tot


def action_full(ms, x, rhs=None):
    """I~ over the whole interval [0, T] for the configuration x of ms (action_tilde + action_tip)"""
    return action_tilde(ms, x, rhs) + action_tip(ms, ms.unpack(x)[0])
