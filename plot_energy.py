"""Energy of the anti-D3 solutions on the first branch of KS, relative to probe anti-branes.

  python3 plot_energy.py

For every solution on the first branch of the family on KS (data/ks/), plots E / E_probe against nu / nu_c, with
    E = V(solution) - V(KS),   V = -I~ e^{4 (1/3 - A_s - tau1/3)},
    E_probe = (1/2) |n| e^{4 A_w(0)} = 2 pi nu e^{4 A_w(0)},
as in energy.py (E_probe: probe anti-branes at the tip of KS, e^{4 A_w(0)} its warp factor squared at the tip),
and nu_c the first turning point of nu. The line starts at the probe limit E / E_probe = 1 at nu = 0; markers are
the computed solutions. Dashed: the probe value E / E_probe = 1.
Writes figures/energy.pdf.
"""
import os, argparse
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--format', default='pdf', choices=['pdf', 'png', 'svg'], help='file format (default pdf)')
ap.add_argument('--out-dir', default='figures', help='folder for the figure (default figures)')
ap.add_argument('--size', type=float, nargs=2, default=[600, 300], metavar=('WIDTH', 'HEIGHT'),
                help='size of the figure in pixels at 160 dpi (default 600 300, i.e. 3.75 x 1.875 inches)')
args = ap.parse_args()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ksthroat import bvp_io, conventions as conv, families as fam
from ksthroat.action import action_full

COLOUR, INK, DPI = '#2a78d6', '#222222', 160


def energy(path):
    ms, d = bvp_io.load(path)
    I = d['KT']['As'] + d['KT']['tau1'] / 3
    return d, -action_full(ms, d['x']) * np.exp(4 * (1 / 3 - I))


f = fam.load('ks')
nu_c = fam.turning_points(f['curve'])[0]['nu']
reg, V_reg = energy(f['regular']['file'])
Aw0 = reg['tip']['A0'] + 2.5 * reg['tip']['p0'] + 1 / 3 - (reg['KT']['As'] + reg['KT']['tau1'] / 3)
first = [e for e in dict(fam.branches(f['curve']))[1] if e['nu'] > 0]
x, y = [], []
for e in first:
    d, V = energy(e['file'])
    E_probe = 0.5 * abs(conv.n_from_nu(d['paper']['nu'], -1)) * np.exp(4 * Aw0)
    x.append(d['paper']['nu'] / nu_c); y.append((V - V_reg) / E_probe)
    print('nu/nu_c = %.6f   E/E_probe = %.4f' % (x[-1], y[-1]), flush=True)

matplotlib.rcParams.update({'axes.labelpad': 1.0, 'ytick.major.pad': 1.5, 'ytick.minor.pad': 1.5,
                            'figure.constrained_layout.w_pad': 1 / 72, 'figure.constrained_layout.h_pad': 1 / 72})
fig, ax = plt.subplots(figsize=(args.size[0] / DPI, args.size[1] / DPI), constrained_layout=True)
ax.axhline(1, ls='--', color=INK, lw=1.0, zorder=0)
ax.plot([0] + x, [1] + y, '-', color=COLOUR, lw=1.6)
ax.plot(x, y, 'o', color=COLOUR, ms=2.2, mew=0)
ax.set_xlim(0, 1.02); ax.set_ylim(0.75, 1.02)
ax.spines[['top', 'right']].set_visible(False); ax.tick_params(colors=INK, labelsize=8)
ax.set_xlabel(r'$\nu / \nu_c$', color=INK)
ax.set_ylabel(r'$E / E_\mathrm{probe}$', color=INK)
os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, 'energy.' + args.format)
fig.savefig(out, dpi=DPI)
print('written', out)
