"""Figure 1 of the paper: all families of solutions, tip dilaton Phi0 and KT parameter tau1 against nu.

  python3 plot_families.py

Reads data/ks, data/ks1, data/ks2, data/ks3 (make_family.py) and writes figures/families_Phi0.pdf and
figures/families_tau1.pdf. Each family is drawn as a line through its solutions, coloured by the number of tachyonic
directions (ksthroat/families.py); dots at nu = 0: the regular solutions KS and KS_k; black dots (tau1 panel): the
solutions with singular tip. The insets show the part of each family beyond its first turning point.
"""
import os, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--format', default='pdf', choices=['pdf', 'png', 'svg'], help='file format (default pdf)')
ap.add_argument('--out-dir', default='figures', help='folder for the figures (default figures)')
args = ap.parse_args()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from ksthroat import families as fam

DPI = 160
SIZE = (410 / DPI, 550 / DPI)                    # inches
COLOUR = {0: '#2a9d5c', 1: '#2a78d6', 2: '#7b4fc9', 3: '#c43c3c', 4: '#e08a00', 5: '#8c5a3c', 6: '#c2399b', 7: '#3a9aa0'}   # by number of tachyons
INK, GRID = '#222222', '#e6e6e6'
YLABEL = {'Phi0': r'$\Phi_0$', 'tau1': r'$\tau_1$'}
# insets: position (x0, y0, width, height) in fractions of the panel; 'below': families whose factor 10^k of the nu axis
# is written below the tick labels instead of to their right
INSETS = {'Phi0': dict(ks=(0.7, 0.575, 0.27, 0.19), ks1=(0.33, 0.53, 0.27, 0.19), ks2=(0.17, 0.29, 0.25, 0.18),
                       ks3=(0.17, 0.05, 0.25, 0.18), below=('ks', 'ks1')),
          'tau1': dict(ks=(0.63, 0.18, 0.35, 0.3), ks1=(0.24, 0.14, 0.25, 0.17), ks2=(0.21, 0.5, 0.25, 0.17),
                       ks3=(0.21, 0.79, 0.25, 0.17), below=('ks', 'ks1', 'ks2', 'ks3'))}
MARGIN = 0.08                                    # margin of the inset windows, in units of their width

matplotlib.rcParams.update({'axes.labelpad': 1.0, 'ytick.major.pad': 1.5, 'ytick.minor.pad': 1.5,
                            'figure.constrained_layout.w_pad': 1 / 72, 'figure.constrained_layout.h_pad': 1 / 72,
                            'figure.constrained_layout.wspace': 0.01, 'figure.constrained_layout.hspace': 0.01})
data = {name: fam.load(name) for name in fam.NAMES if os.path.exists(os.path.join(fam.DATA, name, 'regular.json'))}


def curve(ax, f, y):
    """one line per branch of the family, coloured by its number of tachyonic directions"""
    for b, sols in fam.branches(f['curve']):
        ax.plot([e['nu'] for e in sols], [e[y] for e in sols], '-', color=COLOUR[fam.tachyons(f['name'], b)], lw=1.8, solid_capstyle='round')


def window(f, y):
    """window of an inset: nu range of the solutions beyond the first turning point and of the singular solution;
    y range of the whole family inside that nu range; both widened by MARGIN"""
    br = fam.branches(f['curve'])
    sing = f['singular']
    xs = [e['nu'] for b, sols in br if b > 1 for e in sols] + ([sing['nu']] if sing else [])
    x0, x1 = min(xs), max(xs)
    ys = [e[y] for e in f['curve'] if x0 <= e['nu'] <= x1] + ([sing[y]] if sing and y != 'Phi0' else [])
    for a, b in zip(f['curve'][:-1], f['curve'][1:]):          # where the curve enters the nu range (linear interpolation)
        if (a['nu'] - x0) * (b['nu'] - x0) < 0:
            ys.append(a[y] + (b[y] - a[y]) * (x0 - a['nu']) / (b['nu'] - a['nu']))
    y0, y1 = min(ys), max(ys)
    return (x0 - MARGIN * (x1 - x0), x1 + MARGIN * (x1 - x0)), (y0 - MARGIN * (y1 - y0), y1 + MARGIN * (y1 - y0))


os.makedirs(args.out_dir, exist_ok=True)
for y in ('Phi0', 'tau1'):
    fig = plt.figure(figsize=SIZE, constrained_layout=True)
    ax = fig.add_subplot()
    for f in data.values():
        curve(ax, f, y)
        ax.plot(0, f['regular'][y], 'o', color=COLOUR[fam.TACHYONS[f['name']]], ms=4.8, mew=0, zorder=5)
        if f['singular'] and y != 'Phi0':            # the tip dilaton diverges at the singular tip
            ax.plot(f['singular']['nu'], f['singular'][y], 'o', color=INK, ms=3.6, mew=0, zorder=6)
    ax.set_xlim(-0.0003, 0.0114)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % round(v / 1e-2, 6)))
    ax.annotate(r'$\times 10^{-2}$', xy=(1, 0), xycoords='axes fraction', xytext=(0, -17), textcoords='offset points',
                ha='right', va='top', fontsize=8, color=INK).set_in_layout(False)
    if y == 'Phi0':
        counts = sorted({fam.tachyons(f['name'], b) for f in data.values() for b, _ in fam.branches(f['curve'])})
        lg = ax.legend(handles=[Line2D([], [], color=COLOUR[c], lw=1.8, label='%d' % c) for c in counts], frameon=False,
                       fontsize=8.5, title='# tachyons', title_fontsize=8.5, loc='best')
        lg._legend_box.align = 'left'
    ax.grid(color=GRID, lw=0.8); ax.spines[['top', 'right']].set_visible(False); ax.tick_params(colors=INK, labelsize=8)
    ax.set_xlabel(r'$\nu$', color=INK); ax.set_ylabel(YLABEL[y], color=INK)
    for name, f in data.items():
        (wx0, wx1), (wy0, wy1) = window(f, y)
        ai = ax.inset_axes(INSETS[y][name])
        curve(ai, f, y)
        if f['singular'] and y != 'Phi0':
            ai.plot(f['singular']['nu'], f['singular'][y], 'o', color=INK, ms=3.0, mew=0, zorder=6)
        ai.set_xlim(wx0, wx1); ai.set_ylim(wy0, wy1)
        ai.tick_params(colors=INK, labelsize=6.5, length=2, pad=1.5); ai.grid(color=GRID, lw=0.6)
        ai.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3)); ai.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ai.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useOffset=False))
        k = int(np.floor(np.log10(max(abs(wx0), abs(wx1)))))       # nu ticks as mantissas with a common factor 10^k
        ai.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, k=k: '%g' % round(v / 10**k, 6)))
        where = dict(xytext=(0, -10), ha='right', va='top') if name in INSETS[y]['below'] else dict(xytext=(1.5, -3.5), ha='left', va='top')
        ai.annotate(r'$\times 10^{%d}$' % k, xy=(1, 0), xycoords='axes fraction', textcoords='offset points', fontsize=6.5,
                    color=INK, **where).set_in_layout(False)
    ax.yaxis.labelpad = -3.0
    out = os.path.join(args.out_dir, 'families_%s.%s' % (y, args.format))
    fig.savefig(out, dpi=DPI)
    print('written', out)
