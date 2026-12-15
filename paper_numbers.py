"""The numbers quoted in the paper, computed from the solutions in data/.

  python3 paper_numbers.py

For each family (KS, KS_1, KS_2, KS_3): the regular solution, the turning points of nu along the family (extrema of a
cubic spline of nu(Phi0) through the solutions), the first of which is the critical value nu_c, the solution with
singular tip (nu_*), and the ratios of |nu - nu_*| at successive turning points, to be compared with
e^{-7 pi / sqrt(119)} = 0.1332. Then the ratios between successive families, to be compared with e^{-pi} = 0.0432.
"""
import os, argparse
import numpy as np

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
from ksthroat import families as fam

found = {}
for name in fam.NAMES:
    if not os.path.exists(os.path.join(fam.DATA, name, 'regular.json')):
        continue
    f = fam.load(name)
    tps = fam.turning_points(f['curve'])
    found[name] = (f, tps)
    print('%s: %d anti-D3 solutions' % (name.upper(), len(f['curve']) - 1))
    print('  regular solution:  tau1 = %.5f   Phi0 = %+.5f' % (f['regular']['tau1'], f['regular']['Phi0']))
    for i, tp in enumerate(tps, 1):
        note = '   (nu_c; bound g_s M^2 > %.1f |N_D3|)' % (1 / tp['nu']) if i == 1 else ''
        print('  turning point %d:   nu = %.8g   Phi0 = %+.4f   tau1 = %.5f%s' % (i, tp['nu'], tp['Phi0'], tp['tau1'], note))
    if f['singular']:
        s = f['singular']['nu']
        print('  singular tip:      nu_* = %.8g   tau1 = %.5f' % (s, f['singular']['tau1']))
        d = [abs(tp['nu'] - s) for tp in tps]
        if len(d) > 1:
            print('  |nu - nu_*| at successive turning points, ratios: ' + ', '.join('%.4f' % (b / a) for a, b in zip(d[:-1], d[1:])))
names = list(found)
print('\nprediction for the ratios above: %.4f' % np.exp(-7 * np.pi / np.sqrt(119)))
for a, b in zip(names[:-1], names[1:]):
    (fa, ta), (fb, tb) = found[a], found[b]
    line = '%s -> %s:  tau1 of the regular solutions differs by %.4f' % (a.upper(), b.upper(), fb['regular']['tau1'] - fa['regular']['tau1'])
    line += ';  Phi0 by %.4f' % (fb['regular']['Phi0'] - fa['regular']['Phi0'])
    if ta and tb:
        line += ';  ratio of nu_c: %.4f' % (tb[0]['nu'] / ta[0]['nu'])
    if fa['singular'] and fb['singular']:
        line += ';  of nu_*: %.4f' % (fb['singular']['nu'] / fa['singular']['nu'])
    print(line)
print('predictions: tau1 differs by pi sqrt(2) = %.4f, Phi0 by -pi = %.4f, ratios e^{-pi} = %.4f' % (np.pi * np.sqrt(2), -np.pi, np.exp(-np.pi)))
