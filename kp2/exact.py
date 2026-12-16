"""Exact line-soliton solutions of KP-II (tau functions), in the normalization

    d_x (u_t + 6 u u_x + u_xxx) + 3 u_yy = 0.

u = 2 d_x^2 log tau,  tau = sum_I c_I prod_{i<j in I}(kappa_j - kappa_i) exp(theta_I),
theta_i = kappa_i x + kappa_i^2 y - 4 kappa_i^3 t      (Kodama's tau functions,
with his time rescaled by -4 to match this normalization).

A line soliton [i, j] (kappa_i < kappa_j) is

    u = A sech^2( sqrt(A/2) (x + tan(psi) y - c t) ),
    A = (kappa_j - kappa_i)^2 / 2,  tan(psi) = kappa_i + kappa_j,
    c = 2A + 3 tan(psi)^2.

Resonant (Y) and O-type (X) interactions are tau functions built on 3 and 4
parameters kappa.
"""
from __future__ import annotations

import itertools

import numpy as np


def _theta(k, x, y, t):
    return k * x + k ** 2 * y - 4 * k ** 3 * t


def tau_solution(kappas, A, x, y, t):
    """u = 2 (log tau)_xx for the Grassmannian point given by the k x N matrix A
    (rows: functions f_r = sum_i A[r, i] exp(theta_i)); tau = Wronskian of the
    f_r = sum over k-subsets I of det(A_I) * Vandermonde(kappa_I) * exp(theta_I).
    Evaluated with log-sum-exp so that it is stable for large |x|, |y|."""
    kappas = np.asarray(kappas, float)
    A = np.atleast_2d(np.asarray(A, float))
    k, N = A.shape
    terms = []
    for I in itertools.combinations(range(N), k):
        dA = np.linalg.det(A[:, I])
        if abs(dA) < 1e-14:
            continue
        kI = kappas[list(I)]
        vdm = np.prod([kI[b] - kI[a] for a in range(k) for b in range(a + 1, k)]) if k > 1 else 1.0
        coef = dA * vdm
        if coef <= 0:
            raise ValueError("tau must be positive: choose a totally nonnegative A")
        th = sum(_theta(kk, x, y, t) for kk in kI)
        terms.append((np.log(coef) + th, kI.sum()))
    L = np.stack([tt for tt, _ in terms])
    K = np.array([kk for _, kk in terms]).reshape(-1, *([1] * (L.ndim - 1)))
    m = L.max(axis=0)
    w = np.exp(L - m)
    S0 = w.sum(0)
    S1 = (w * K).sum(0)
    S2 = (w * K ** 2).sum(0)
    # (log tau)_xx = tau_xx / tau - (tau_x / tau)^2
    return 2 * (S2 / S0 - (S1 / S0) ** 2)


def line_soliton(A_amp, tan_psi, x, y, t, x0=0.0):
    k = np.sqrt(A_amp / 2)
    c = 2 * A_amp + 3 * tan_psi ** 2
    return A_amp / np.cosh(k * (x + tan_psi * y - c * t - x0)) ** 2


def kappas_line(A_amp, tan_psi):
    s = np.sqrt(2 * A_amp)
    return (tan_psi - s) / 2, (tan_psi + s) / 2


def y_soliton(A_amp, tan_psi):
    """Miles resonance for a V of half angle psi, kappa = tan(psi)/sqrt(2A) <= 1:
    incident [2,3] (amplitude A, slope tan psi), stem [1,3] (slope 0),
    reflected [1,2]. Returns kappas (k1 < k2 < k3) and A = [[1, 1, 1]]."""
    s = np.sqrt(2 * A_amp)
    k3 = (tan_psi + s) / 2
    k2 = (tan_psi - s) / 2
    k1 = -k3
    return np.array([k1, k2, k3]), np.array([[1.0, 1.0, 1.0]])


def o_soliton(A_amp, tan_psi, shift=0.0):
    """O-type (X) interaction of two line solitons of amplitude A and slopes
    -+ tan psi, kappa = tan(psi)/sqrt(2A) > 1: [1,2] and [3,4] with
    k4 = -k1 = (tan psi + s)/2, k3 = -k2 = (tan psi - s)/2."""
    s = np.sqrt(2 * A_amp)
    k4 = (tan_psi + s) / 2
    k3 = (tan_psi - s) / 2
    kap = np.array([-k4, -k3, k3, k4])
    # A = [[1, a, 0, -b], [0, 0, 1, c]] with a, b, c > 0 gives the O-type element
    e = np.exp(shift)
    A = np.array([[1.0, e, 0.0, 0.0], [0.0, 0.0, 1.0, e]])
    return kap, A


# ---------------------------------------------------------------- Miles theory
def miles_stem_amplification(kappa):
    """Mach stem amplitude / incident amplitude (kappa < 1) and the peak
    amplitude at the crossing of the regular (O-type) interaction (kappa > 1),
    from the exact solutions:  (1 + kappa)^2  and  4 / (1 + sqrt(1 - kappa^-2))."""
    kappa = np.asarray(kappa, float)
    out = np.where(kappa <= 1, (1 + kappa) ** 2,
                   4 / (1 + np.sqrt(np.clip(1 - 1 / np.maximum(kappa, 1e-12) ** 2, 0, None))))
    return out
