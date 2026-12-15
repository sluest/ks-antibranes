"""Normalisation of the fields: the conventions of the paper.

The paper factors P = sqrt(g_s) M alpha' / 4 out of the metric and the fluxes (P^{-1} ds^2, P^{-1} B_2, P^{-1} F_3,
P^{-2} F_5) and normalises the dilaton to Phi -> 0 in the UV. The equations of motion then contain neither g_s nor M,
and the solutions depend only on nu = |N_D3| / (g_s M^2).

The equations of this code were derived with g_s and M explicit (derive/, ksthroat/bgh.py). They are evaluated at
g_s = 1 and M = 4 (alpha' = 1), for which P = 1 and log g_s = 0, so that all fields of the code are the fields of the
paper: x, y, p, A, f, k, F, Phi, the five-form flux K, and the brane charge n = K(0) with nu = |n| / (4 pi).
Any other choice gives the same solutions up to the rescaling by P.
"""
import numpy as np

GS = 1.0                          # with M = 4: P = sqrt(g_s) M / 4 = 1
M = 4.0
P_PT = -M / 4                     # the constant P of the Papadopoulos-Tseytlin ansatz in the code's sign convention


def nu_from_n(n):
    """nu = |N_D3| / (g_s M^2) from the brane charge n = K(0):  |n| / (4 pi)"""
    return 4 * abs(n) / (np.pi * GS * M**2)


def n_from_nu(nu, sign):
    """brane charge n from nu; sign = +1 for D3-branes, -1 for anti-D3-branes"""
    return sign * nu * np.pi * GS * M**2 / 4


def phi_paper(phi):
    """dilaton normalised to 0 in the UV (the identity for g_s = 1)"""
    return phi - np.log(GS)


def phi_pt(phi):
    return phi + np.log(GS)
