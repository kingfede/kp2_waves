"""A small Fourier Neural Operator (Li et al., ICLR 2021) as a fast surrogate
of the KP-II flow map u(t) -> u(t + dt_model), and the Lax invariants of the
paper as a physics check (and, optionally, as a training penalty).

The point of the experiment: a surrogate can have a small one-step error and
still drift off the manifold of solutions during a rollout. The invariants
I_3 (mass), I_5 (energy) and I_6 are conserved exactly by KP-II and are cheap
to compute, so they detect this drift without knowing the true solution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .solver import Box, KP, DT


# ---------------------------------------------------------------- data
def random_datum(box: Box, gen: torch.Generator, n_bumps=(2, 4), amp=(0.5, 1.5)):
    """Sum of x-second-derivatives of random Gaussians (zero x-mean on each line)."""
    X, Y = box.X, box.Y
    phi = torch.zeros_like(X)
    nb = int(torch.randint(n_bumps[0], n_bumps[1] + 1, (1,), generator=gen))
    for _ in range(nb):
        x0, y0 = (torch.rand(2, generator=gen, dtype=DT) - 0.5) * torch.tensor([box.Lx, box.Ly], dtype=DT) * 0.6
        sx, sy = 1.0 + 1.5 * torch.rand(2, generator=gen, dtype=DT)
        s = torch.where(torch.rand(1, generator=gen) < 0.5, -1.0, 1.0).to(DT)
        a = amp[0] + (amp[1] - amp[0]) * torch.rand(1, generator=gen, dtype=DT)
        phi = phi - s * a * sx ** 2 * torch.exp(-((X - x0) / sx) ** 2 / 2 - ((Y - y0) / sy) ** 2 / 2)
    return box.dx_(phi, 2)


def make_trajectories(box: Box, n_traj, n_steps, dt_model, dt_solver=0.005, seed=0):
    """Tensor [n_traj, n_steps + 1, Ny, Nx] of solver states every dt_model."""
    gen = torch.Generator().manual_seed(seed)
    eq = KP(box)
    out = torch.empty(n_traj, n_steps + 1, box.Ny, box.Nx, dtype=torch.float32)
    for i in range(n_traj):
        u0 = random_datum(box, gen)
        r = eq.run(u0, n_steps * dt_model, dt_solver,
                   store_times=[k * dt_model for k in range(n_steps + 1)])
        out[i] = torch.stack([s for _, s in r["snaps"]]).float()
    return out


# ---------------------------------------------------------------- invariants (batched, differentiable)
def batch_invariants(box: Box, u: torch.Tensor, ms=(3, 5, 6)):
    """I_m for a batch u[..., Ny, Nx] (same recursion as solver.lax_invariants)."""
    KX = box.KX.to(u.device)
    sym = (1j * KX - box.KY.to(u.device) * box.inv_kx.to(u.device))
    if u.dtype == torch.float32:
        sym = sym.to(torch.complex64)
    P = lambda f: torch.fft.ifft2(sym * torch.fft.fft2(f)).real
    chi = [None, u]
    I = {}
    for m in range(1, max(ms)):
        prod = sum(chi[j] * chi[m - j] for j in range(1, m)) if m >= 2 else torch.zeros_like(u)
        chi.append(prod + P(chi[m]))
        if m + 1 in ms:
            I[m + 1] = prod.sum(dim=(-1, -2)) * box.cell
    return I


# ---------------------------------------------------------------- model
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        scale = 1 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :self.m1, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], self.w1)
        out[:, :, -self.m1:, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))


class FNO2d(nn.Module):
    """Input: u [B, H, W]; output: u at the next model time (residual form)."""

    def __init__(self, modes=12, width=32, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(3, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))

    def correction(self, u):
        B, H, W = u.shape
        gy, gx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
        x = torch.stack([u, gx.expand(B, H, W), gy.expand(B, H, W)], 1)
        x = self.lift(x)
        for k, (s, p) in enumerate(zip(self.spec, self.pw)):
            x = s(x) + p(x)
            if k < len(self.spec) - 1:
                x = nn.functional.gelu(x)
        du = self.proj(x)[:, 0]
        return du - du.mean(dim=-1, keepdim=True)  # keep the zero x-mean of KP on the torus

    def forward(self, u):
        return u + self.correction(u)


class LinearExactFNO(FNO2d):
    """Same network, but the dispersive (linear) part of the step is exact:
        u(t + dt) = W(dt) [ u + N_theta(u) ],   W(dt) = exp(i dt omega(D)),
    so the network only learns the nonlinear interaction, i.e. the step of
    the interaction-picture variable v = W(-t) u of the paper."""

    def __init__(self, box: Box, dt_model: float, **kw):
        super().__init__(**kw)
        from .solver import omega
        self.register_buffer("E", torch.exp(1j * dt_model * omega(box)).to(torch.complex64))

    def forward(self, u):
        return torch.fft.ifft2(self.E * torch.fft.fft2(u + self.correction(u))).real


def rel_l2(a, b):
    return ((a - b).pow(2).sum(dim=(-1, -2)) / b.pow(2).sum(dim=(-1, -2))).sqrt()


def train(model, data, box, epochs=30, lr=2e-3, batch=32, lam_inv=0.0, rollout=2, seed=0,
          log=print):
    """data [n_traj, n_steps+1, H, W]. Loss: relative L2 over a short rollout
    (+ lam_inv * relative change of I_3, I_5 along it)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_traj, n_t = data.shape[:2]
    starts = [(i, k) for i in range(n_traj) for k in range(n_t - rollout)]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(len(starts) / batch))
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(starts))
        tot = 0.0
        for b0 in range(0, len(starts), batch):
            idx = [starts[j] for j in perm[b0:b0 + batch]]
            u = torch.stack([data[i, k] for i, k in idx])
            loss = 0.0
            I0 = batch_invariants(box, u, ms=(3, 5)) if lam_inv else None
            for r in range(1, rollout + 1):
                u = model(u)
                tgt = torch.stack([data[i, k + r] for i, k in idx])
                loss = loss + rel_l2(u, tgt).mean()
                if lam_inv:
                    Ir = batch_invariants(box, u, ms=(3, 5))
                    for m in (3, 5):
                        loss = loss + lam_inv * ((Ir[m] - I0[m]) / I0[m].abs()).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(starts))
        if log and (ep % 5 == 0 or ep == epochs - 1):
            log(f"epoch {ep:3d}  loss {hist[-1]:.4e}")
    return hist


@torch.no_grad()
def rollout(model, u0, n):
    us = [u0]
    for _ in range(n):
        us.append(model(us[-1]))
    return torch.stack(us, 1)
