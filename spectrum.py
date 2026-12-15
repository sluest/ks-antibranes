"""Spectrum of scalar fluctuations around a solution, and its number of tachyonic directions.

  python3 spectrum.py --solution data/ks1/regular.json
  python3 spectrum.py --solution data/ks/antid3_Phi0_+0.9000.json --range -400 2 1

The fluctuations are those of the seven scalars of the ansatz with four-dimensional momentum, m^2 = -k^2, in the
gauge-invariant formulation of Berg, Haack and Mueck (hep-th/0507285); see ksthroat/modes.py. Boundary conditions: the
tip series of the solution with nu held fixed, and normalizable modes at the cutoff.

Units: m^2 is given in units of 1 / (h(0)^{1/2} g_s M alpha'), where h(0) is the warp factor at the tip of KS, with
the four-dimensional coordinates normalised as for KS (A_s + tau1/3 = 1/3 in the Klebanov-Tseytlin region). In these
units the lightest modes of KS are 0.79, 1.84, 3.6, ...; the masses of Berg, Haack and Mueck are smaller by the
factor 4.289.

Method: eigenvalues are the zeros of the determinant of the matching conditions. They are located by sign changes on
the grid --range LOW HIGH STEP and refined. Two eigenvalues inside one grid step are missed: with a step of 0.5 this
happens for the regular solutions KS_1, KS_2 and KS_3, hence the default 0.05. Eigenvalues outside the range are not
found: beyond the first turning point of a family the tachyons become very negative (m^2 = -65 at Phi0 = 0.9 on KS),
and LOW has to be lowered (a coarser step is then sufficient).
"""
import os, argparse, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--solution', required=True, help='solution file')
ap.add_argument('--range', type=float, nargs=3, default=[-40.0, 8.0, 0.05], metavar=('LOW', 'HIGH', 'STEP'),
                help='grid of m^2 searched for eigenvalues (default -40 8 0.05)')
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
args = ap.parse_args()
os.environ['PTKS_WORKERS'] = str(args.workers)

from ksthroat import bvp_io
from ksthroat.modes import ModeShoot, mass_unit, find_modes

ms, d = bvp_io.load(args.solution)
t0 = time.time()
lo, hi, step = args.range
eig = [m2 for m2, u in find_modes(ModeShoot(ms, d['x']), mass_unit(d), lo, hi, step)]
print('%s: nu = %.8g, tau1 = %.6f  (%.0f s)' % (args.solution, d['paper']['nu'], d['paper']['tau1'], time.time() - t0))
print('eigenvalues m^2 in [%g, %g]: %s' % (lo, hi, ', '.join('%.4f' % m for m in eig) or 'none'))
print('number of tachyonic directions (m^2 < 0) in this range: %d' % sum(m < 0 for m in eig))
