# Equations and solutions in Mathematica

Export a solution (in the main folder; writes `mathematica/functions/antiD3.wl`):

    python3 export_wl.py --files data/ks/antid3_Phi0_+0.3200.json=antiD3

Then in Mathematica:

    SetDirectory["<this folder>"];
    Get["pt_equations.wl"];                       (* ptEquations, ptExpr, ptSecondOrder, ptConstraints *)
    sol = Get["functions/antiD3.wl"];

    Plot[Phi[t] /. sol, {t, 0.0005, 10}]                      (* a function *)
    ptEquations["E00"] /. sol /. t -> 1.5                      (* an equation (gives True/False) *)
    ptExpr["E00"] /. sol /. t -> 1.5                           (* its left-hand side: the residual *)
    LogLogPlot[Evaluate[ptRelative /@ {"E00", "E44", "dil"} /. sol], {t, 0.0005, 10}]   (* relative residuals *)

The residual ptExpr itself grows near the tip, because the terms of the equations grow there; `ptRelative[name]`
divides by the sum of the absolute values of the terms.

- `pt_equations.wl`: the radial equations as Mathematica equations in A[t], p[t], X[t], g[t], a[t], Phi[t], b[t],
  h1[t], h2[t], chi[t] (t = τ) and the constants P, Q. The header gives the ansatz and the meaning of the names.
  These are the variables of the Papadopoulos-Tseytlin ansatz, in which the equations are derived (`derive/`); the
  dictionary to the fields of the paper is in `ksthroat/bgh.py`.
- `functions/<name>.wl`: one solution each. `Get` returns the rules `{A -> f_A, ..., chi -> f_chi, P -> -1, Q -> 0}`;
  f_A etc. are numerical functions of t with first and second derivatives, valid for δ ≤ t ≤ T (header of each file).
  The header also gives ν, τ1 and the tip parameters.

## Size of the residuals

Relative residual = |E| / (sum of the absolute values of the terms of E).

- Plugged in with machine numbers (as above): up to ~10⁻⁹. This is rounding in evaluating the equations (their terms
  cancel to about 10⁻⁶), not the accuracy of the solutions.
- Evaluated with 30 digits from the same numbers (at the data points): 4·10⁻¹⁴ for the anti-D3 solution above,
  6·10⁻¹² for KS. To do this in Mathematica:

      fs = {A, p, X, g, a, Phi, b, h1, h2, chi};
      at[t0_] := Join[Flatten[Table[Thread[Through[(Derivative[k] /@ fs)[t]] ->
           SetPrecision[Through[(Derivative[k] /@ fs)[t0]] /. sol, 30]], {k, 0, 2}]], {P -> -1, Q -> 0}];
      ptExpr["E00"] /. at[1.5]

Between the data points the interpolation adds up to ~5·10⁻⁹ (in the long first piece δ … 1 of the regular
solutions), elsewhere ~10⁻¹⁰.

How the functions are made (`export_wl.py`): each piece of the solver's grid is integrated from the solver's
cut-point state with the solver's own equations (in the fields of the paper, not the PT equations above); values,
first and second derivatives at 160 points per piece are interpolated (quintic Hermite), one interpolation per piece.
