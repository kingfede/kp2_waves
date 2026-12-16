"""A numerical look at the scattering operator (Theorem 1.1 of the paper).

Interaction picture: v(t) = W(-t) u(t), with W(t) = exp(i t omega(D)) the linear
flow. For small data, v(t) -> v_+ as t -> +inf and v(t) -> v_- as t -> -inf, and
the scattering operator is S: v_- -> v_+. The paper shows that the classical
S-matrix of KP-II is the identity at orders 2 and 3 (and at all orders under
an assumption (R)): to the orders it controls, v_+ = v_-.

The experiment: start from a localized, asymmetric datum u0 at t = 0, run the
equation forwards to +T and backwards to -T, and compare v(+T) with v(-T).

* KP-II (gamma = 0): the theorem predicts |v(+T) - v(-T)| << |v(t) - u0|,
  i.e. the solution is changed while the waves interact but comes out of the
  interaction as if nothing had happened.
* fifth-order KP (gamma != 0, not integrable): the three-wave resonances are
  still empty, so the order-2 term of S still vanishes, but the order-3 term
  does not: |v(+T) - v(-T)| ~ eps^3 for data of size eps.

Caveat: this runs on a torus, where linear waves do not disperse forever; we
take a box large enough and T short enough that u has spread out and
the nonlinearity has become small, and we report how small it got.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .solver import Box, KP, CT, lax_invariants


def asymmetric_bump(box: Box, eps: float):
    """eps * d_x^2 of a sum of two tilted Gaussians: zero x-mean on every line
    y = const (so d_x^{-1} is harmless), no symmetry in x or y, max |u0| = eps."""
    X, Y = box.X, box.Y
    phi = (torch.exp(-((X - 1.0) ** 2 + 0.5 * (Y - 0.6 * X) ** 2) / 2.0)
           + 0.7 * torch.exp(-((X + 1.5) ** 2 / 1.0 + (Y + 1.2) ** 2 / 3.0)))
    u = box.dx_(phi, 2)
    return eps * u / u.abs().max()


def l2(box: Box, F):
    """L^2 norm of the function whose FFT is F (Parseval)."""
    return math.sqrt(float((F.abs() ** 2).sum()) * box.cell / (box.Nx * box.Ny))


def interaction_run(box: Box, u0, T, dt, gamma=0.0, every=0.25):
    """Run from 0 to +T and from 0 to -T. Returns times, |v(t) - u0^| (L^2),
    the final interaction variables, and the L^inf norm of u along the way."""
    U0 = box.fft(u0).to(CT)
    out = {}
    for sign in (+1, -1):
        eq = KP(box, gamma=gamma)
        ts, dist, sup, Vs = [0.0], [0.0], [float(u0.abs().max())], [U0]
        k_every = max(1, int(round(every / dt)))

        def cb(k, t, U, eq=eq, ts=ts, dist=dist, sup=sup, Vs=Vs):
            if k % k_every == 0:
                V = torch.exp(-1j * t * eq.w) * U
                ts.append(t)
                dist.append(l2(box, V - U0))
                sup.append(float(box.ifft(U).abs().max()))
                Vs.append(V)

        r = eq.run(u0, sign * T, dt, callback=cb, v_out=True)
        out[sign] = dict(t=np.array(ts), dist=np.array(dist), sup=np.array(sup),
                         V=r["V"], u=r["u"], Vs=Vs)
    # |v(T') - v(-T')| for every sampled T' in (0, T]
    n_s = min(len(out[1]["Vs"]), len(out[-1]["Vs"]))
    T_grid = out[1]["t"][:n_s]
    S_of_T = np.array([l2(box, out[1]["Vs"][i] - out[-1]["Vs"][i]) for i in range(n_s)])
    t = np.concatenate([out[-1]["t"][::-1], out[+1]["t"][1:]])
    dist = np.concatenate([out[-1]["dist"][::-1], out[+1]["dist"][1:]])
    sup = np.concatenate([out[-1]["sup"][::-1], out[+1]["sup"][1:]])
    Vp, Vm = out[+1]["V"], out[-1]["V"]
    n0 = l2(box, U0)
    return dict(t=t, dist=dist / n0, sup=sup, S_minus_id=l2(box, Vp - Vm) / n0,
                T_grid=T_grid, S_of_T=S_of_T / n0,
                D_list=[out[1]["Vs"][i] - out[-1]["Vs"][i] for i in range(n_s)],
                Vp=Vp, Vm=Vm, u_plus=out[+1]["u"], u_minus=out[-1]["u"], norm0=n0)


def invariant_drift(box: Box, u_a, u_b, ms=(3, 5, 6)):
    """Relative change of the Lax invariants I_m between two states."""
    Ia, Ib = lax_invariants(box, u_a), lax_invariants(box, u_b)
    return {m: (Ib[m] - Ia[m]) / abs(Ia[m]) for m in ms}


def order_split(box: Box, f, eps, T, dt, gamma=0.0, every=0.5):
    """Separate the orders of D(eps) = v(+T) - v(-T) for the datum u0 = eps f.

    D is even in eps at order eps^2 and odd at order eps^3, so running with
    +eps and -eps gives
        D_even = (D(eps) + D(-eps)) / 2 = eps^2 D_2 + O(eps^4),
        D_odd  = (D(eps) - D(-eps)) / 2 = eps^3 D_3 + O(eps^5).
    D_2 is a finite-time effect (the order-2 term of S vanishes for both
    equations: no three-wave resonances); D_3 tends, as T grows, to the
    order-3 term R_3 of the S-matrix, which the paper proves is 0 for KP-II.
    Returns T, |D_2| and |D_3| (L^2, divided by |f|)."""
    rp = interaction_run(box, eps * f, T, dt, gamma=gamma, every=every)
    rm = interaction_run(box, -eps * f, T, dt, gamma=gamma, every=every)
    nf = l2(box, box.fft(f).to(CT))
    d2 = np.array([l2(box, (a + b) / 2) for a, b in zip(rp["D_list"], rm["D_list"])]) / (eps ** 2 * nf)
    d3 = np.array([l2(box, (a - b) / 2) for a, b in zip(rp["D_list"], rm["D_list"])]) / (eps ** 3 * nf)
    return dict(T=rp["T_grid"], D2=d2, D3=d3, run_plus=rp, run_minus=rm)
