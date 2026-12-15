"""Compute one family of solutions: a regular solution (KS or KS_k) and the anti-D3 solutions on it.

  python3 make_family.py --family ks --workers 4

The files are written to data/<family>/:
    regular.json                  the regular solution (nu = 0)
    antid3_Phi0_<value>.json      anti-D3 solutions, labelled by their tip dilaton Phi0 (conventions of the paper)
    singular.json                 the solution with singular tip, the endpoint of the family (nu = nu_*)
Every file is the result of one run of solve_bvp.py, map_antid3.py or solve_singular.py, started from a file computed
before; the command is stored in the file and printed. Files that exist are not computed again, so an interrupted run
can be continued with the same command.

Steps:
  1. Regular solution. KS: from scratch. KS_1, KS_2, KS_3: from the seed in seeds/.
  2. First anti-D3 solution. KS: brane term added to the regular solution. KS_1: from the seed. KS_2, KS_3: one
     solution of the previous family (which must exist), mapped with the scaling symmetry (map_antid3.py).
  3. First branch at fixed nu = |N_D3| / (g_s M^2), on the grid NU_GRID in units of the family's critical value.
  4. Beyond the first branch at fixed tip dilaton Phi0 (nu is then an unknown), in steps of --phi0-step, through
     the turning points of nu up to PHI0_END. A step is halved if the solve does not converge or if the tip
     parameters jump, i.e. do not continue those of the two previous solutions.
  5. Solution with singular tip. KS, KS_1: started from the last solution of step 4. KS_2, KS_3: the singular
     solution of the previous family, mapped with the scaling symmetry (their step 4 does not reach deep enough
     into the spiral to serve as a starting point).
"""
import os, sys, glob, json, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# T: cutoff. nu_c: approximate critical value of nu, used only to place the grid of step 3.
# phi0_end: last tip dilaton of step 4. first: fraction of nu_c of the first anti-D3 solution. rcond: see solve_bvp.py
FAMILIES = {
    'ks':  dict(T=10, nu_c=1.0766e-2, phi0_end=1.94,  first=0.1, rcond=1e-11, previous=None),
    'ks1': dict(T=14, nu_c=2.349e-3,  phi0_end=-0.90, first=0.6, rcond=1e-11, previous=None),
    'ks2': dict(T=18, nu_c=1.108e-4,  phi0_end=-4.50, first=0.6, rcond=1e-14, previous='ks1'),
    'ks3': dict(T=20, nu_c=4.81e-6,   phi0_end=-7.86, first=0.6, rcond=1e-14, previous='ks2'),
}
TOL = 1e-9          # tolerance of Newton's method (see solve_bvp.py). 1e-10 is not reachable everywhere: for the regular KS_3 and in the
                    # inner part of the spirals rounding keeps the residual between 1e-10 and 1e-9.
NU_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985]      # nu / nu_c of step 3
TIP_PARAMETERS = ['p0', 'h20', 'h1_1', 'p_1', 'f2', 'g_2']                      # checked for jumps in step 4

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--family', required=True, choices=sorted(FAMILIES))
ap.add_argument('--workers', type=int, default=1, help='processes used for the integrations (default 1)')
ap.add_argument('--phi0-step', type=float, default=0.02, help='step of the tip dilaton in step 4 (default 0.02)')
ap.add_argument('--min-step', type=float, default=0.0025, help='step 4 stops when the step falls below this (default 0.0025)')
ap.add_argument('--jump', type=float, default=5.0,
                help='step 4: a tip parameter may differ from its linear extrapolation through the two previous '
                     'solutions by at most this factor times the larger of its change over the step and a tenth '
                     'of its size (default 5)')
ap.add_argument('--phi0-end', type=float, default=None, help='last tip dilaton of step 4 (default: see FAMILIES)')
args = ap.parse_args()
missing = []
for module in ('numpy', 'scipy', 'sympy', 'mpmath'):
    try:
        __import__(module)
    except ImportError:
        missing.append(module)
if missing:
    raise SystemExit('This Python (%s) lacks the module(s): %s.\nInstall them with\n  %s -m pip install %s\n'
                     'or start this script with a Python that has them.' % (sys.executable, ', '.join(missing), sys.executable, ' '.join(missing)))
fam = FAMILIES[args.family]
out_dir = os.path.join('data', args.family)
os.chdir(HERE)
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join('logs', args.family), exist_ok=True)
load = lambda f: json.load(open(f))
name = lambda phi0: os.path.join(out_dir, 'antid3_Phi0_%+.4f.json' % phi0)


def run(script, options, out):
    """one run of a script; its output goes to logs/<family>/. Returns the saved dictionary or None."""
    cmd = [sys.executable, script] + options + ['--out', out, '--workers', str(args.workers)]
    print('  ' + ' '.join(['python3'] + cmd[1:]), flush=True)
    log = os.path.join('logs', args.family, os.path.basename(out)[:-5] + '.log')
    if os.path.exists(out):
        os.remove(out)
    with open(log, 'w') as fh:
        code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if code != 0 or not os.path.exists(out):                   # the script failed: show the end of its output
        print('    %s ended with an error. Last lines of %s:' % (script, log))
        for line in open(log).read().splitlines()[-6:]:
            print('      | ' + line)
        raise SystemExit(1)
    return load(out)


def keep(tmp, d):
    """rename a finished anti-D3 solution to its final name (the stored command is adapted)"""
    final = name(d['paper']['Phi0'])
    d['command'] = d['command'].replace(tmp, final)
    with open(final, 'w') as fh:
        json.dump(d, fh, indent=1)
    os.remove(tmp)
    print('    nu = %.9g  Phi0 = %+.6f  tau1 = %.7f  residual %.0e  ->  %s' % (d['paper']['nu'], d['paper']['Phi0'], d['paper']['tau1'], d['residual'], final), flush=True)
    return final


def existing():
    """the anti-D3 solutions computed so far: (file, dictionary), ordered by Phi0"""
    sols = [(f, load(f)) for f in glob.glob(os.path.join(out_dir, 'antid3_Phi0_*.json'))]
    return sorted(sols, key=lambda s: s[1]['paper']['Phi0'])


def at_nu(nu):
    """the solution of step 3 computed at this nu, if it exists"""
    for f, d in existing():
        if 'p0' in d['fixed_tip'] and abs(d['paper']['nu'] - nu) < 1e-9 * nu:
            return f
    return None


tmp = os.path.join(out_dir, 'tmp.json')
common = ['--tol', repr(TOL), '--rcond', repr(fam['rcond'])]

# ---- 1. regular solution ------------------------------------------------------------------------------------------
regular = os.path.join(out_dir, 'regular.json')
print('1. regular solution')
if not os.path.exists(regular):
    seed = os.path.join('seeds', args.family + '_regular.json')
    d = run('solve_bvp.py', ['--T', repr(float(fam['T']))] + (['--start', seed] if args.family != 'ks' else []) + ['--tol', repr(TOL)], regular)
    if d is None or d['status'] != 'converged':
        raise SystemExit('the regular solution did not converge (see logs/%s/regular.log)' % args.family)
d = load(regular)
print('    Phi0 = %+.6f  tau1 = %.7f' % (d['paper']['Phi0'], d['paper']['tau1']))

# ---- 2. first anti-D3 solution ------------------------------------------------------------------------------------
nu_first = fam['first'] * fam['nu_c']
print('2. first anti-D3 solution, nu = %.6g' % nu_first)
if at_nu(nu_first) is None:
    if args.family == 'ks':
        d = run('solve_bvp.py', ['--tip', 'antid3', '--nu', repr(nu_first), '--start', regular] + common, tmp)
    elif fam['previous'] is None:
        d = run('solve_bvp.py', ['--tip', 'antid3', '--nu', repr(nu_first), '--start', os.path.join('seeds', args.family + '_antid3.json')] + common, tmp)
    else:                                         # the solution of the previous family at the same nu / nu_c, mapped
        prev = FAMILIES[fam['previous']]
        source = [f for f, e in [(f, load(f)) for f in glob.glob(os.path.join('data', fam['previous'], 'antid3_Phi0_*.json'))]
                  if 'p0' in e['fixed_tip'] and abs(e['paper']['nu'] - prev['first'] * prev['nu_c']) < 1e-9 * prev['nu_c']]
        if not source:
            raise SystemExit('run "make_family.py --family %s" first: its solution at nu = %.6g is the starting point'
                             % (fam['previous'], prev['first'] * prev['nu_c']))
        d = run('map_antid3.py', ['--anti', source[0], '--base', regular, '--nu', repr(nu_first)] + common, tmp)
    if d is None or d['status'] != 'converged':
        raise SystemExit('the first anti-D3 solution did not converge (see logs/%s/tmp.log)' % args.family)
    keep(tmp, d)

# ---- 3. first branch at fixed nu ----------------------------------------------------------------------------------
print('3. first branch at fixed nu')
i0 = NU_GRID.index(fam['first'])
for chain in (NU_GRID[i0 + 1:], NU_GRID[:i0][::-1]):          # upwards, then downwards, each from its neighbour
    prev = at_nu(nu_first)
    for frac in chain:
        nu = frac * fam['nu_c']
        done = at_nu(nu)
        if done is None:
            d = run('solve_bvp.py', ['--tip', 'antid3', '--nu', repr(nu), '--start', prev] + common, tmp)
            if d is None or d['status'] != 'converged':
                raise SystemExit('nu = %.6g did not converge (see logs/%s/tmp.log)' % (nu, args.family))
            done = keep(tmp, d)
        prev = done

# ---- 4. beyond the first branch at fixed tip dilaton --------------------------------------------------------------
phi0_end = args.phi0_end if args.phi0_end is not None else fam['phi0_end']
print('4. fixed tip dilaton, up to Phi0 = %g' % phi0_end)
sols = existing()
h = args.phi0_step
while sols[-1][1]['paper']['Phi0'] < phi0_end - 1e-9:
    (f2, d2), (f1, d1) = sols[-2], sols[-1]
    phi_old = d1['paper']['Phi0']
    k = round(phi_old / args.phi0_step)                        # next point: on the grid of multiples of --phi0-step
    grid = (k + 1) * args.phi0_step if (k + 1) * args.phi0_step - phi_old > 0.5 * args.phi0_step else (k + 2) * args.phi0_step
    phi_new = min(grid if h >= args.phi0_step else phi_old + h, phi0_end)
    d = run('solve_bvp.py', ['--tip', 'antid3', '--phi0', '%.6f' % phi_new, '--start', f1] + common, tmp)
    ok = d is not None and d['status'] == 'converged'
    why = 'not converged'
    if ok:                                                     # continuity of the tip parameters
        s = (phi_new - phi_old) / (phi_old - d2['paper']['Phi0'])
        a, b, c = d2['tip'], d1['tip'], d['tip']
        dev = {p: abs(c[p] - (b[p] + s * (b[p] - a[p]))) / max(abs(s * (b[p] - a[p])), 0.1 * abs(b[p]), 1e-300) for p in TIP_PARAMETERS}
        worst = max(dev, key=dev.get)
        ok = dev[worst] <= args.jump
        why = 'jump: %s is off its extrapolation by %.1f times the allowed scale' % (worst, dev[worst] / args.jump)
    if ok:
        sols.append((keep(tmp, d), d))
        h = min(args.phi0_step, 2 * h)
    else:
        if os.path.exists(tmp):
            os.remove(tmp)
        h /= 2
        print('    Phi0 = %+.6f rejected (%s); step -> %g' % (phi_new, why, h), flush=True)
        if h < args.min_step:
            raise SystemExit('stopped: step below --min-step')

# ---- 5. singular tip ----------------------------------------------------------------------------------------------
singular = os.path.join(out_dir, 'singular.json')
print('5. solution with singular tip')
if not os.path.exists(singular):
    if fam['previous'] is None:
        d = run('solve_singular.py', ['--start', sols[-1][0]], singular)
    else:
        source = os.path.join('data', fam['previous'], 'singular.json')
        if not os.path.exists(source):
            raise SystemExit('run "make_family.py --family %s" to its end first: its singular solution is the starting point' % fam['previous'])
        d = run('map_antid3.py', ['--anti', source, '--base', regular, '--rcond', repr(fam['rcond'])], singular)
    if d is None or d['status'] != 'converged':
        raise SystemExit('the singular-tip solution did not converge (see logs/%s/singular.log)' % args.family)
d = load(singular)
print('    nu_* = %.9g  tau1 = %.7f' % (d['paper']['nu'], d['paper']['tau1']))
print('done: %d anti-D3 solutions in %s' % (len(existing()), out_dir))
