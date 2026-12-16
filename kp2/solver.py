"""Pseudo-spectral solver for the KP-II equation in the normalization of
F. Ferri, "On the scattering operator of the Kadomtsev-Petviashvili equation":

    d_x (u_t + 6 u u_x + u_xxx) + 3 u_yy = 0,
    i.e.  u_t = -6 u u_x - u_xxx - 3 d_x^{-1} u_yy,

on a periodic box [-Lx/2, Lx/2) x [-Ly/2, Ly/2). In Fourier variables

    d_t u^ = i omega(xi, eta) u^ + N^,   omega = xi^3 - 3 eta^2 / xi,

(the linear flow W(t) = exp(i t omega(D)) of the paper). Options:

* gamma: adds + gamma d_x^5 u (a fifth-order, non-integrable "Kawahara-KP"
  equation); omega -> xi^3 + gamma xi^5 - 3 eta^2/xi, still strictly
  superadditive on {xi > 0}, so the three-wave resonances stay empty.
* c: comoving frame x -> x - c t (adds c u_x).
* sponge: a damping rate sigma(x, y) >= 0, adds -sigma u.

The xi = 0 modes: d_x^{-1} is the multiplier 1/(i xi), set to 0 at xi = 0, so
the x-average of u is a constant of motion of the discrete dynamics (it is
the "mass constraint" of KP on a torus).

Time stepping: integrating factor + classical RK4 in the interaction variable
v^ = exp(-i t omega) u^ (the linear part is integrated exactly), 2/3
dealiasing of the quadratic term. Double precision throughout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DT = torch.float64
CT = torch.complex128


@dataclass
class Box:
    Lx: float
    Ly: float
    Nx: int
    Ny: int

    def __post_init__(self):
        self.dx, self.dy = self.Lx / self.Nx, self.Ly / self.Ny
        self.x = -self.Lx / 2 + self.dx * torch.arange(self.Nx, dtype=DT)
        self.y = -self.Ly / 2 + self.dy * torch.arange(self.Ny, dtype=DT)
        # arrays indexed [iy, ix]
        self.Y, self.X = torch.meshgrid(self.y, self.x, indexing="ij")
        kx = 2 * math.pi * torch.fft.fftfreq(self.Nx, d=self.dx).to(DT)
        ky = 2 * math.pi * torch.fft.fftfreq(self.Ny, d=self.dy).to(DT)
        self.KY, self.KX = torch.meshgrid(ky, kx, indexing="ij")
        self.inv_kx = torch.where(self.KX != 0, 1.0 / torch.where(self.KX != 0, self.KX, 1.0),
                                  torch.zeros_like(self.KX))
        kxm, kym = self.KX.abs().max(), self.KY.abs().max()
        self.dealias = ((self.KX.abs() < 2 / 3 * kxm) & (self.KY.abs() < 2 / 3 * kym)).to(DT)

    @property
    def cell(self):
        return self.dx * self.dy

    def integrate(self, f):
        return float(f.sum() * self.cell)

    # spectral operators
    def fft(self, f):
        return torch.fft.fft2(f)

    def ifft(self, F):
        return torch.fft.ifft2(F).real

    def dx_(self, f, n=1):
        return self.ifft((1j * self.KX) ** n * self.fft(f))

    def dxinv(self, f):
        return self.ifft(-1j * self.inv_kx * self.fft(f))

    def dy_(self, f, n=1):
        return self.ifft((1j * self.KY) ** n * self.fft(f))


def omega(box: Box, gamma: float = 0.0, c: float = 0.0):
    """Dispersion relation of the linear part (0 on the xi = 0 modes)."""
    KX, KY = box.KX, box.KY
    w = KX ** 3 + gamma * KX ** 5 - 3 * KY ** 2 * box.inv_kx + c * KX
    return torch.where(KX != 0, w, torch.zeros_like(w))


class KP:
    """u_t = -6 u u_x - u_xxx + gamma u_xxxxx - 3 d_x^{-1} u_yy + c u_x - sigma u."""

    def __init__(self, box: Box, gamma=0.0, c=0.0, sponge=None, nonlinear=1.0):
        self.box, self.gamma, self.c = box, gamma, c
        self.w = omega(box, gamma, c)
        self.sponge = sponge
        self.nl = nonlinear

    def N_hat(self, U):
        """Fourier transform of the nonlinear (and sponge) term at u = ifft(U)."""
        b = self.box
        u = b.ifft(U)
        out = -3.0 * self.nl * (1j * b.KX) * b.fft(u * u) * b.dealias
        if self.sponge is not None:
            out = out - b.fft(self.sponge * u)
        return out

    def linear(self, U, t):
        return torch.exp(1j * t * self.w) * U

    def run(self, u0, T, dt, *, store_every=None, store_times=(), callback=None,
            v_out=False):
        """Integrate from t = 0 to t = T (T may be negative). Returns dict with
        the final u, stored (t, u) snapshots, and if v_out the interaction
        variable v^(T) = exp(-i T omega) u^(T)."""
        b = self.box
        n = max(1, int(round(abs(T) / dt)))
        h = T / n
        E_half = torch.exp(0.5j * h * self.w)
        U = b.fft(u0).to(CT)
        store_steps = {int(round(ts / h)): ts for ts in store_times} if store_times else {}
        snaps = []
        if store_every or 0 in store_steps:
            snaps.append((0.0, u0.clone()))
        for k in range(1, n + 1):
            k1 = self.N_hat(U)
            Ua = E_half * (U + 0.5 * h * k1)
            k2 = self.N_hat(Ua)
            Ub = E_half * U + 0.5 * h * k2
            k3 = self.N_hat(Ub)
            Uc = E_half * (E_half * U + h * k3)
            k4 = self.N_hat(Uc)
            U = E_half * E_half * U + h / 6 * (E_half * E_half * k1 + 2 * E_half * (k2 + k3) + k4)
            t = k * h
            if (store_every and k % store_every == 0) or k in store_steps:
                snaps.append((t, b.ifft(U)))
            if callback is not None:
                callback(k, t, U)
        out = {"u": b.ifft(U), "snaps": snaps, "U": U}
        if v_out:
            out["V"] = torch.exp(-1j * T * self.w) * U
        return out


# ---------------------------------------------------------------- invariants
def lax_invariants(box: Box, u: torch.Tensor, m_max: int = 7):
    """I_m = int chi_m dx dy, m = 1..m_max, from the recursion of the paper
    (Prop. 3.6):  chi_1 = u,  chi_{m+1} = sum_{j=1}^{m-1} chi_j chi_{m-j} + P chi_m,
    P = d_x - d_x^{-1} d_y. On the torus int P f = 0, so
    I_{m+1} = int sum_j chi_j chi_{m-j}  for m >= 1 (and I_2 = 0).
    The products are computed without dealiasing on a grid that resolves u."""
    # symbol of P = d_x - d_x^{-1} d_y:  i xi - (i eta)/(i xi) = i xi - eta/xi
    P = lambda F: (1j * box.KX - box.KY * box.inv_kx) * F
    chi = [None, u]
    I = [None, box.integrate(u)]
    for m in range(1, m_max):
        prod = sum(chi[j] * chi[m - j] for j in range(1, m)) if m >= 2 else torch.zeros_like(u)
        nxt = prod + box.ifft(P(box.fft(chi[m])))
        chi.append(nxt)
        I.append(box.integrate(prod))
    return {m: I[m] for m in range(1, m_max + 1)}


def hamiltonian(box: Box, u, gamma=0.0):
    """H(u) = int 1/2 u_x^2 - u^3 - 3/2 (d_x^{-1} u_y)^2  (- gamma/2 u_xx^2 for the
    fifth-order equation), the Hamiltonian of the paper."""
    ux = box.dx_(u)
    w = box.dxinv(box.dy_(u))
    h = 0.5 * ux ** 2 - u ** 3 - 1.5 * w ** 2
    if gamma:
        h = h - 0.5 * gamma * box.dx_(u, 2) ** 2
    return box.integrate(h)
