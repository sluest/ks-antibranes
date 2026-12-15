"""Figure 2 of the paper: the spirals of anti-D3 solutions against the analytic prediction.

  python3 plot_spiral_scaling.py

Near the singular solution of a family (nu = nu_*), linear perturbations behave as tau^lambda with
lambda = (-7 +- i sqrt(119)) / 10, and the size of the anti-D3 region at the tip scales as e^{-5 Phi0}. This gives
    nu - nu_* = c e^{-(7/2) Phi0} cos((sqrt(119)/2) Phi0 + const.)
deep inside the spiral. Plotted for the families on KS and KS_1, against x = Phi0 - Phi0~:
    e^{7 x / 2} (nu - nu_*) / |nu~ - nu_*|,
where (Phi0~, nu~) is the third turning point of nu, from a cubic spline through the solutions, and nu_* is taken
from the solution with singular tip. Dashed: the prediction cos((sqrt(119)/2) x + phi) / cos(phi), with
tan(phi) = -7 / sqrt(119) so that nu is stationary at x = 0; it has no free parameter.
Writes figures/spiral_scaling.pdf.
"""
import os, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--format', default='pdf', choices=['pdf', 'png', 'svg'], help='file format (default pdf)')
ap.add_argument('--out-dir', default='figures', help='folder for the figure (default figures)')
args = ap.parse_args()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from ksthroat import families as fam

DECAY, FREQUENCY = 7 / 2, np.sqrt(119) / 2
PHASE = -np.arctan(DECAY / FREQUENCY)
TURNING_POINT = 3                                 # the reference turning point
SHOWN = {'ks': ('KS', '#2a78d6'), 'ks1': (r'KS$_1$', '#eb6834')}
DPI = 160
INK = '#222222'

matplotlib.rcParams.update({'axes.labelpad': 1.0, 'ytick.major.pad': 1.5, 'ytick.minor.pad': 1.5,
                            'figure.constrained_layout.w_pad': 1 / 72, 'figure.constrained_layout.h_pad': 1 / 72})
fig, ax = plt.subplots(figsize=(600 / DPI, 300 / DPI), constrained_layout=True)
xs = []
for name, (label, colour) in SHOWN.items():
    f = fam.load(name)
    tp = fam.turning_points(f['curve'])[TURNING_POINT - 1]
    nu_star = f['singular']['nu']
    x = np.array([e['Phi0'] for e in f['curve']]) - tp['Phi0']
    y = np.exp(DECAY * x) * (np.array([e['nu'] for e in f['curve']]) - nu_star) / abs(tp['nu'] - nu_star)
    ax.plot(x, y, '-', color=colour, lw=1.6, label=label)
    ax.plot(x, y, 'o', color=colour, ms=2.2, mew=0)
    xs.append(x)
    print('%-4s turning point %d: Phi0 = %.4f, nu = %.8f; nu_* = %.8f' % (name, TURNING_POINT, tp['Phi0'], tp['nu'], nu_star))
g = np.linspace(min(x.min() for x in xs), max(x.max() for x in xs), 2000)
ax.plot(g, np.cos(FREQUENCY * g + PHASE) / np.cos(PHASE), '--', color=INK, lw=1.0, label='prediction', zorder=0)
ax.set_ylim(-1.35, 1.35)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
ax.spines[['top', 'right']].set_visible(False); ax.tick_params(colors=INK, labelsize=8)
ax.set_xlabel(r'$\Phi_0 - \tilde\Phi_0$', color=INK)
ax.set_ylabel(r'$e^{7(\Phi_0 - \tilde\Phi_0)/2}\,\dfrac{\nu - \nu_{\ast}}{|\tilde\nu - \nu_{\ast}|}$', color=INK)
ax.legend(frameon=False, fontsize=7.5, loc='lower right', handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, 'spiral_scaling.' + args.format)
fig.savefig(out, dpi=DPI)
print('written', out)
