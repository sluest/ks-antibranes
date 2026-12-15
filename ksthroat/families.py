"""Reading the families of solutions in data/ and locating their turning points.

A family is a regular solution (KS or KS_k) with the anti-D3 solutions on it, see make_family.py. Each solution is
represented by its values in the conventions of the paper: nu = |N_D3| / (g_s M^2), the tip dilaton Phi0 and the
parameter tau1 of the Klebanov-Tseytlin region.
"""
import os, glob, json
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
NAMES = ['ks', 'ks1', 'ks2', 'ks3']
TACHYONS = {'ks': 0, 'ks1': 1, 'ks2': 2, 'ks3': 3}      # number of tachyonic directions of the regular solution KS_k


def _paper(path):
    with open(path) as fh:
        d = json.load(fh)
    return dict(d['paper'], file=path)


def load(name):
    """dict with 'regular', 'singular' (None if not computed) and 'curve': the regular solution followed by the
    anti-D3 solutions in the order of increasing tip dilaton, i.e. along the family"""
    folder = os.path.join(DATA, name)
    regular = _paper(os.path.join(folder, 'regular.json'))
    anti = sorted((_paper(f) for f in glob.glob(os.path.join(folder, 'antid3_Phi0_*.json'))), key=lambda e: e['Phi0'])
    sing = os.path.join(folder, 'singular.json')
    return dict(name=name, regular=regular, curve=[regular] + anti, singular=_paper(sing) if os.path.exists(sing) else None)


def branches(curve):
    """the pieces of a family on which nu is monotonic: list of (number, solutions), numbered from 1; neighbouring
    branches share the solution closest to the turning point"""
    out, cur, sign = [], [curve[0]], 0
    for a, b in zip(curve[:-1], curve[1:]):
        s = np.sign(b['nu'] - a['nu'])
        if sign and s and s != sign:
            out.append(cur); cur = [a]
        sign = s or sign
        cur.append(b)
    out.append(cur)
    return list(enumerate(out, 1))


def tachyons(name, branch):
    """number of tachyonic directions on a branch: that of the regular solution plus one per turning point passed (a
    mode crosses zero at each turning point of nu). Computed directly with spectrum.py on the regular solutions and on
    the first branches; see the README."""
    return TACHYONS[name] + branch - 1


def turning_points(curve):
    """the extrema of nu along a family, from a cubic spline of nu(Phi0) through the solutions: list of dicts with
    Phi0, nu and tau1 (spline of tau1(Phi0) at the same point)"""
    from scipy.interpolate import CubicSpline
    P = np.array([e['Phi0'] for e in curve]); nu = np.array([e['nu'] for e in curve]); t1 = np.array([e['tau1'] for e in curve])
    spline, spline_t1 = CubicSpline(P, nu), CubicSpline(P, t1)
    d = np.diff(nu)
    out = []
    for k in np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0] + 1:        # sampled extrema, refined on the spline
        g = np.linspace(P[k - 1], P[k + 1], 20001); v = spline(g)
        i = np.argmax(v) if nu[k] > nu[k - 1] else np.argmin(v)
        out.append(dict(Phi0=float(g[i]), nu=float(v[i]), tau1=float(spline_t1(g[i]))))
    return out
