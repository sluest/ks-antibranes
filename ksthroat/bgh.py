"""
The fields of the paper and the metric G and superpotential W of the one-dimensional action (appendix of the paper).

Fields  phi = (x, y, p, A, f, k, F, Phi),  constant P_B = sqrt(g_s) M / 4,  dilaton normalised to Phi = 0 at large tau:
  ds^2 = e^{2A+2p-x} dx^2 + e^{-6p-x}(dtau^2 + g5^2) + e^{x+y}(g1^2 + g2^2) + e^{x-y}(g3^2 + g4^2)
  B2 = f g1^g2 + k g3^g4,   F3 = F g1^g2^g5 + (2P_B - F) g3^g4^g5 + F' dtau^(g1^g3 + g2^g4)
  W  = -[ e^{4A-2p-2x} + e^{4A+4p} cosh y + (1/2) e^{4A+4p-2x} (f (2P_B - F) + k F) ]
  G  = diag(1, 1/2, 6, -6, e^{-Phi-2x-2y}/4, e^{-Phi-2x+2y}/4, e^{Phi-2x}/2, 1/4) * e^{4p+4A}
These are the variables of Bena, Grana and Halmagyi (arXiv:0912.3519), called "BGH variables" in this code. The paper
in addition divides the metric and the fluxes by powers of P_B; the code is run at P_B = 1 (ksthroat/conventions.py),
where the two agree.

The equations of motion were derived in the ten functions of the Papadopoulos-Tseytlin ansatz ("PT variables",
derive/ptansatz.py, pt_odes.py). Dictionary (Z2-symmetric truncation chi = 0, a^2 + e^{2g} = 1; g_s = e^{Phi} at
large tau), with g^{1,2} = (e^{2,1} - eps^{2,1})/sqrt2, g^{3,4} = (e^{2,1} + eps^{2,1})/sqrt2:
  x = X,  p = p,  A = A,  a = tanh y  (e^g = 1/cosh y),
  f = (h1 - h2)/sqrt(g_s),  k = (h1 + h2)/sqrt(g_s),  F = -sqrt(g_s) P (1 + b),  P_B = -sqrt(g_s) P,
  Phi = Phi_PT - log g_s.
"""
import sympy as sp

NAMES = ['x', 'y', 'p', 'A', 'f', 'k', 'F', 'Phi']
_s = sp.symbols('x y p A f k F Phi')
_P = sp.Symbol('P_B')
x_, y_, p_, A_, f_, k_, F_, Ph_ = _s
_E = sp.exp(4 * p_ + 4 * A_)
_Gd = [_E, _E / 2, 6 * _E, -6 * _E, _E * sp.exp(-Ph_ - 2 * x_ - 2 * y_) / 4, _E * sp.exp(-Ph_ - 2 * x_ + 2 * y_) / 4,
       _E * sp.exp(Ph_ - 2 * x_) / 2, _E / 4]
_W = (sp.exp(4 * A_ - 2 * p_ - 2 * x_) + sp.exp(4 * A_ + 4 * p_) * sp.cosh(y_)
      + sp.exp(4 * A_ + 4 * p_ - 2 * x_) * (f_ * (2 * _P - F_) + k_ * F_) / 2)
SIGN_W = -1     # with the dictionary above, KS solves phi' = (1/2) G^{-1} d(SIGN_W W)
