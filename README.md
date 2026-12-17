# Anti-D3 branes in the Klebanov-Strassler throat

Code and data for the paper

> S. Lüst, *How Many Anti-Branes Fit in a Klebanov-Strassler Throat?*, [arXiv:2612.25294](https://arxiv.org/abs/2612.25294)

It solves the equations of type IIB supergravity for anti-D3 branes smeared over the tip of the
Klebanov-Strassler (KS) throat, as a boundary value problem between the tip and a cutoff in the
asymptotic Klebanov-Tseytlin region. The repository contains the solver, all solutions shown in
the paper, and the scripts that turn them into the figures and numbers of the paper.

## Requirements

Python 3 with numpy, scipy, sympy, mpmath and matplotlib:

    pip install -r requirements.txt

## Reproducing the paper

From the solutions in `data/`, these commands produce, in this order, Fig. 1, Fig. 2, Fig. 3, and the
critical values, turning points and ratios quoted in the paper:

    python3 plot_families.py
    python3 plot_spiral_scaling.py
    python3 plot_energy.py
    python3 paper_numbers.py

The figures are written to `figures/`, which also holds the versions used in the paper.

Table I (spin-0 masses and number of tachyonic directions), one command per row, in the order of the
table:

    python3 spectrum.py --solution data/ks/regular.json
    python3 spectrum.py --solution data/ks/antid3_Phi0_+0.0046.json
    python3 spectrum.py --solution data/ks/antid3_Phi0_+0.3200.json
    python3 spectrum.py --solution data/ks/antid3_Phi0_+0.3400.json
    python3 spectrum.py --solution data/ks1/regular.json
    python3 spectrum.py --solution data/ks1/antid3_Phi0_-2.7162.json
    python3 spectrum.py --solution data/ks2/regular.json

Table II (overlaps between the modes of two solutions):

    python3 mode_overlap.py --a data/ks/antid3_Phi0_+0.0046.json --b data/ks/antid3_Phi0_+0.3200.json

The energy compared with probe anti-branes, as a table:

    python3 energy.py --family ks

## Computing solutions

A single solution, here anti-branes on KS with $\nu = \lvert N\rvert/(g_s M^2) = 0.005$:

    python3 solve_bvp.py --out ks.json
    python3 solve_bvp.py --tip antid3 --nu 0.005 --start ks.json --out antid3.json

A whole family, i.e. a regular solution and all anti-D3 solutions on it (this is how `data/` was made;
about an hour per family):

    python3 make_family.py --family ks --workers 4

A test of the solver against the exact solution for D3 branes:

    python3 test_d3.py

Every script explains itself and its options with `--help`.

## Data

`data/ks`, `data/ks1`, `data/ks2`, `data/ks3` hold the families on KS and on the excited solutions
$\mathrm{KS}_1$, $\mathrm{KS}_2$, $\mathrm{KS}_3$:

| File | Content |
|---|---|
| `regular.json` | the regular solution ($\nu = 0$) |
| `antid3_Phi0_<value>.json` | anti-D3 solutions, labelled by the tip value $\Phi_0$ of the dilaton |
| `singular.json` | the solution with singular tip, the endpoint of the family |

Each file contains the solution, all settings and the command that produced it. Its entry `paper`
gives $\nu$, $\Phi_0$ and $\tau_1$ in the conventions of the paper.

KS and its family are computed from scratch. The regular solutions $\mathrm{KS}_1$, $\mathrm{KS}_2$, $\mathrm{KS}_3$ and one anti-D3
solution on $\mathrm{KS}_1$ are started from the files in `seeds/`, which were found with a search that is not
part of this repository; the solver confirms them as solutions.

## Conventions

The paper factors $`P = \sqrt{g_s}\, M \alpha'/4`$ out of the fields, so that neither $g_s$ nor $M$ appears in the
equations and the solutions depend only on $\nu = \lvert N_{\mathrm{D3}}\rvert/(g_s M^2)$. The code works in the same
normalisation: its fields $x, y, p, A, f, k, F, \Phi$ are those of the paper, and $\Phi \to 0$ in the UV.

Details are in `ksthroat/conventions.py` and `ksthroat/bgh.py`. The equations of motion are derived
from the ten-dimensional ansatz by the scripts in `derive/`; `derive/singular_tip.py` derives the
singular tip and the exponents of the perturbations around it.

The equations and any solution can also be loaded into Mathematica, see `mathematica/README.md`.

Tachyon numbers in Fig. 1 follow the rule "number of the regular solution plus one per turning point
passed". They were computed directly with `spectrum.py` for the four regular solutions and on the first
two branches of the families on KS and $\mathrm{KS}_1$. Deep inside a spiral `spectrum.py` cannot set up the
fluctuation problem and says so.

## License

Code: GNU General Public License, version 3 or later (see `LICENSE`). Data in `data/` and `seeds/`:
Creative Commons Attribution 4.0.

The code was written with the assistance of Claude (Anthropic).
