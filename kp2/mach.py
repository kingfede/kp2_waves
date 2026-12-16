"""V-shaped initial waves and Mach reflection.

A V-shaped wave  u0 = A sech^2( sqrt(A/2) (x - tan(psi) |y|) )  travelling in
+x (its arms ahead of its corner) is, by symmetry, a line soliton of amplitude
A hitting a straight wall (y = 0) at the angle psi. (With the opposite sign,
the corner ahead, the arms move apart and no stem forms; Kodama-Oikawa-Tsuji
2009 write x + tan(psi)|y| because in their normalization waves move in -x.) Miles' theory, made exact by the KP-II line
solitons (exact.py), predicts with  kappa = tan(psi) / sqrt(2A):

* kappa < 1: Mach reflection: a stem perpendicular to the wall, of amplitude
  A (1 + kappa)^2 (up to 4A at kappa = 1), whose length grows linearly in time;
* kappa > 1: regular reflection: an X-shaped (O-type) crossing whose peak is
  4A / (1 + sqrt(1 - kappa^-2)).

In physical shallow-water variables kappa = tan(psi) / sqrt(3 a / h)
(a: amplitude, h: depth).

Numerics: doubly periodic box. In y the profile |y| is replaced by a
smoothed triangle wave (a corner at y = 0, the opposite corner at y = +-Ly/2, far
from the region of interest); in x the soliton is periodized (the arms of
the V may wrap around the box, which is harmless: at each y there is one
soliton per period, and the x-average of u0 does not depend on y, as the
mass constraint of KP on the torus requires). The frame moves with the
incident solitons, c = 2A + 3 tan(psi)^2.
"""
from __future__ import annotations

import numpy as np
import torch

from .solver import Box, KP, DT


def smooth_triangle(y, Ly, width):
    """Periodic triangle wave equal to |y| near 0 (period Ly), corners smoothed
    by a Gaussian of the given width (spectrally)."""
    n = y.shape[0]
    tri = np.minimum(np.abs(y), Ly - np.abs(y))
    tri = np.where(np.abs(y) <= Ly / 2, np.abs(y), tri)
    k = 2 * np.pi * np.fft.fftfreq(n, d=Ly / n)
    return np.real(np.fft.ifft(np.fft.fft(tri) * np.exp(-0.5 * (k * width) ** 2)))


def v_initial(box: Box, A, tan_psi, x0=0.0, corner=2.0, n_images=6):
    y = box.y.numpy()
    d = smooth_triangle(y, box.Ly, corner)
    k = np.sqrt(A / 2)
    X = box.X.numpy()
    shift = (x0 + tan_psi * d)[:, None]
    u = np.zeros_like(X)
    # periodic images in x (enough to cover the shift of the arms)
    m_max = int(np.ceil(np.abs(tan_psi * d).max() / box.Lx)) + n_images
    for m in range(-m_max, m_max + 1):
        z = np.abs(k * (X - shift + m * box.Lx))
        e = np.exp(-2 * np.minimum(z, 300))
        u += 4 * A * e / (1 + e) ** 2
    return torch.from_numpy(u)


def run_v(A, kappa, *, Lx=128.0, Ly=128.0, Nx=512, Ny=512, T=40.0, dt=0.01,
          store_times=(), x0=0.0, corner=2.0):
    tan_psi = kappa * np.sqrt(2 * A)
    box = Box(Lx, Ly, Nx, Ny)
    u0 = v_initial(box, A, tan_psi, x0=x0, corner=corner)
    c = 2 * A + 3 * tan_psi ** 2
    eq = KP(box, c=c)
    j0 = int(np.argmin(np.abs(box.y.numpy())))
    hist_t, hist_stem = [0.0], [float(u0[j0].max())]
    every = max(1, int(round(0.5 / dt)))

    def cb(k, t, U):
        if k % every == 0:
            u = box.ifft(U)
            hist_t.append(t)
            hist_stem.append(float(u[j0].max()))

    out = eq.run(u0, T, dt, store_times=store_times, callback=cb)
    return dict(box=box, u0=u0, u=out["u"], snaps=out["snaps"], t=np.array(hist_t),
                stem=np.array(hist_stem), A=A, kappa=kappa, tan_psi=tan_psi, c=c)
