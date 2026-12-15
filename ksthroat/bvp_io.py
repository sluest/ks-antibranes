"""Solution files: a solution of the boundary value problem together with every setting used to compute it.

A file is a JSON dictionary (numbers are written with full double precision):
    tip_type     'regular', 'd3', 'antid3' or 'singular'
    settings     T (cutoff), delta (matching point of the tip series), dt (spacing of the cut points), tol, rtol,
                 decay_cut, gs, M
    tip          all tip parameters (names of the tip expansion); fixed_tip, unknown_tip: which were held fixed
    KT           tau1 and A_s of the Klebanov-Tseytlin asymptotics; kt_ref: the reference KT state of the basis W
    nodes, x     cut points and the vector of unknowns of the multiple-shooting problem
    W            basis of the allowed (decaying) deviations from KT at tau = T
    residual, status, tip_tail   how well the pieces join, how Newton's method ended, last kept term of the tip series
    paper        nu = |N_D3| / (g_s M^2), Phi0 (tip dilaton) and tau1 in the conventions of the paper
    command      the command line that produced the file
"""
import sys
import json
import numpy as np
from .multishoot import MultiShoot
from . import conventions as conv

SIGN = {'d3': +1, 'antid3': -1, 'singular': -1}       # sign of the brane charge n = sign e^{-6 p0}


def tip_name(ms):
    return ms.tip_type if ms.tip_kind == 'linear' else ms.tip_kind


def charge(tip_type, tip):
    """the code's brane charge n of a solution with tip parameters tip (0 without branes)"""
    return SIGN[tip_type] * float(np.exp(-6 * float(tip['p0']))) if tip_type in SIGN else 0.0


def save(path, ms, x, extra=None):
    tp, S, c, ktp = ms.unpack(x)
    name = tip_name(ms)
    tip = {k: float(v) for k, v in tp.items()}
    # tip dilaton: a parameter of the regular and brane tips; at the singular tip it diverges
    Phi0 = float(conv.phi_paper(tip['Phi0'])) if ms.tip_kind == 'linear' else None
    data = {'tip_type': name,
            'settings': {'T': float(ms.T), 'delta': float(ms.delta), 'dt': float(ms.dt), 'tol': float(ms.tol),
                         'rtol': float(ms.rtol), 'decay_cut': float(ms.decay_cut), 'gs': float(ms.gs),
                         'M': float(-4 * ms.P)},
            'fixed_tip': {k: float(v) for k, v in ms.fixed_tip.items()},
            'unknown_tip': list(ms.unknown_tip), 'tip': tip,
            'kt_ref': ms.kt_ref.tolist(), 'KT': {'tau1': float(ktp[0]), 'As': float(ktp[1])},
            'nodes': ms.nodes.tolist(), 'W': np.asarray(ms.W).tolist(), 'x': np.asarray(x, float).tolist(),
            'paper': {'nu': float(conv.nu_from_n(charge(name, tip))), 'Phi0': Phi0, 'tau1': float(ktp[0])},
            'command': ' '.join(sys.argv)}
    data.update(extra or {})
    with open(path, 'w') as fh:
        json.dump(data, fh, indent=1)
    return read(path)


def read(path):
    """the saved dictionary (x and W as numpy arrays), without rebuilding the solver"""
    with open(path) as fh:
        d = json.load(fh)
    d['x'], d['W'] = np.array(d['x'], float), np.array(d['W'], float)
    return d


def load(path, release=(), fix=None):
    """(MultiShoot rebuilt with the saved settings, saved dictionary).
    release: tip parameters that were held fixed in the saved solve and are unknowns of the rebuilt problem;
    fix: {name: value} of tip parameters held fixed in addition (the saved x is then not a valid vector of unknowns:
    use ms.pack with the saved tip parameters)."""
    d = read(path)
    s = d['settings']
    if (s['gs'], s['M']) != (conv.GS, conv.M):
        raise SystemExit('%s was computed with g_s = %g, M = %g, but ksthroat/conventions.py has g_s = %g, M = %g.'
                         % (path, s['gs'], s['M'], conv.GS, conv.M))
    fixed = {k: v for k, v in d['fixed_tip'].items() if k not in release}
    fixed.update(fix or {})
    linear = d['tip_type'] in ('regular', 'd3', 'antid3')
    ms = MultiShoot(-s['M'] / 4, s['gs'], T=s['T'], delta=s['delta'], dt=s['dt'], fixed_tip=fixed, kt_ref=d['kt_ref'],
                    tol=s['tol'], rtol=s['rtol'], decay_cut=s['decay_cut'], uv_basis=False,
                    tip='linear' if linear else d['tip_type'], tip_type=d['tip_type'] if linear else 'regular',
                    tip_nodes=[t for t in d['nodes'] if s['delta'] < t < s['dt']])
    ms.W = d['W']                           # the basis used in the solve (a numerical basis is not unique)
    ms.ndec = ms.W.shape[1]
    return ms, d
