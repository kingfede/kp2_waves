"""Quick checks (about a minute in total on a laptop CPU): python -m pytest -q"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kp2.solver import Box, KP, lax_invariants, hamiltonian  # noqa: E402
from kp2 import exact  # noqa: E402
from kp2.mach import smooth_triangle, v_initial  # noqa: E402
from kp2.scattering import asymmetric_bump  # noqa: E402


def test_omega_superadditive():
    """Three-wave resonances are empty: omega(k1) + omega(k2) < omega(k1 + k2) for xi > 0
    (here Phi = omega1 + omega2 - omega12 < 0), with or without the fifth-order term."""
    rng = np.random.default_rng(0)
    for gamma in (0.0, 0.1):
        w = lambda xi, eta: xi ** 3 + gamma * xi ** 5 - 3 * eta ** 2 / xi
        xi1, xi2 = rng.uniform(0.05, 3, (2, 10000))
        eta1, eta2 = rng.normal(0, 3, (2, 10000))
        phi = w(xi1, eta1) + w(xi2, eta2) - w(xi1 + xi2, eta1 + eta2)
        assert phi.max() < 0


def test_exact_line_soliton_matches_tau():
    x = np.linspace(-10, 10, 101)[None, :]
    y = np.linspace(-5, 5, 51)[:, None]
    A, tp = 1.3, 0.4
    u1 = exact.line_soliton(A, tp, x, y, 0.7)
    u2 = exact.tau_solution(np.array(exact.kappas_line(A, tp)),np.array([[1.0, 1.0]]), x, y, 0.7)
    assert np.abs(u1 - u2).max() < 1e-12
    assert abs(u1.max() - A) < 1e-2


@pytest.mark.parametrize("kappa", [1.2, 2.0])
def test_o_type_peak(kappa):
    """Peak of the exact O-type (X) soliton vs Miles' regular-reflection formula."""
    A = 1.0
    tp = kappa * math.sqrt(2 * A)
    kap, M = exact.o_soliton(A, tp)
    x = np.linspace(-6, 6, 601)[None, :]
    y = np.linspace(-1, 1, 201)[:, None]
    u = exact.tau_solution(kap, M, x, y, 0.0)
    assert abs(u.max() / A - exact.miles_stem_amplification(kappa)) < 2e-3


def test_solver_oblique_soliton_and_invariants():
    box = Box(40, 80, 128, 128)
    A, tp = 1.0, 0.5
    X, Y = box.X.numpy(), box.Y.numpy()
    # periodized in x; on the torus the soliton must also be periodic in y:
    # tan(psi) * Ly = Lx * integer
    assert abs(tp * box.Ly / box.Lx - round(tp * box.Ly / box.Lx)) < 1e-12
    u0 = torch.from_numpy(sum(exact.line_soliton(A, tp, X + m * box.Lx, Y, 0.0) for m in range(-4, 5)))
    # (the periodic images are far apart: no Doppler shift from the x-mean)
    c = 2 * A + 3 * tp ** 2
    I0 = lax_invariants(box, u0)
    H0 = hamiltonian(box, u0)
    r = KP(box, c=c).run(u0, 2.0, 0.01)
    err = (r["u"] - u0).abs().max().item()
    assert err < 1e-4
    I1 = lax_invariants(box, r["u"])
    for m in (1, 3, 4, 5, 6):
        assert abs(I1[m] - I0[m]) <= 1e-5 * max(1.0, abs(I0[m]))
    assert abs(hamiltonian(box, r["u"]) - H0) < 1e-5 * abs(H0)


def test_v_initial_has_constant_x_mean():
    box = Box(64, 64, 128, 128)
    u0 = v_initial(box, 1.0, 0.8, x0=-10)
    m = u0.mean(dim=1)
    assert (m.max() - m.min()).item() < 1e-10
    d = smooth_triangle(box.y.numpy(), box.Ly, 2.0)
    assert abs(d[np.argmin(np.abs(box.y.numpy() - 20))] - 20) < 0.05


def test_interaction_picture_linear_is_trivial():
    """With the nonlinearity switched off, v(t) = W(-t) u(t) is constant."""
    box = Box(40, 40, 64, 64)
    u0 = asymmetric_bump(box, 1.0)
    eq = KP(box, nonlinear=0.0)
    r = eq.run(u0, 1.0, 0.05, v_out=True)
    U0 = box.fft(u0).to(r["V"].dtype)
    assert (r["V"] - U0).abs().max().item() < 1e-9 * U0.abs().max().item()


def test_tau_functions_solve_kp_symbolically():
    """u = 2 (log tau)_xx with tau = sum of exp(theta_i), theta = k x + k^2 y - 4 k^3 t,
    solves d_x(u_t + 6 u u_x + u_xxx) + 3 u_yy = 0 (one soliton and the Y-junction)."""
    sp = pytest.importorskip("sympy")
    x, y, t = sp.symbols("x y t", real=True)
    th = lambda k: k * x + k ** 2 * y - 4 * k ** 3 * t
    rng = np.random.default_rng(1)
    for ks in ([sp.Rational(-1, 2), sp.Rational(3, 4)], [sp.Rational(-6, 5), sp.Rational(1, 5), sp.Rational(6, 5)]):
        tau = sum(sp.exp(th(k)) for k in ks)
        u = 2 * sp.diff(sp.log(tau), x, 2)
        res = sp.diff(sp.diff(u, t) + 6 * u * sp.diff(u, x) + sp.diff(u, x, 3), x) + 3 * sp.diff(u, y, 2)
        f = sp.lambdify((x, y, t), res, "numpy")
        pts = rng.uniform(-2, 2, (3, 50))
        assert np.abs(f(*pts)).max() < 1e-8
