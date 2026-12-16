"""Reproduce every experiment and figure of the repository.

    python scripts/run_all.py            # everything (about an hour on 2 CPU cores)
    python scripts/run_all.py --quick    # smaller boxes and fewer runs (a few minutes)
    python scripts/run_all.py --only mach|scattering|fno

Results go to data/ (npz files) and figures/ (png, gif).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kp2 import exact, fno as F, mach as M, scattering as SC  # noqa: E402
from kp2.solver import Box  # noqa: E402

DATA, FIG = ROOT / "data", ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def mach(quick):
    kappas = [0.4, 0.8, 1.3] if quick else [0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.3, 1.5, 1.8]
    Ly, Ny = (128, 512) if quick else (256, 1024)
    for kap in kappas:
        t0 = time.time()
        r = M.run_v(1.0, kap, Lx=96, Ly=Ly, Nx=384, Ny=Ny, T=16.0, dt=0.01, x0=-30,
                    store_times=[4, 8, 12, 16])
        snaps = np.stack([s.numpy()[::2, ::2] for _, s in r["snaps"]]).astype(np.float32)
        np.savez(DATA / f"mach_k{kap:.2f}.npz", t=r["t"], stem=r["stem"], snaps=snaps,
                 snap_t=np.array([t for t, _ in r["snaps"]]), Lx=96, Ly=Ly, tan_psi=r["tan_psi"])
        print(f"mach kappa={kap}: {time.time() - t0:.0f} s, Miles {exact.miles_stem_amplification(kap):.3f}")
    if not quick:
        r = M.run_v(1.0, 0.6, Lx=96, Ly=256, Nx=384, Ny=1024, T=14.0, dt=0.01, x0=-30,
                    store_times=[0.5 * k for k in range(29)])
        sn = np.stack([s.numpy()[384:640, :] for _, s in r["snaps"]]).astype(np.float32)
        np.savez(DATA / "mach_movie.npz", snaps=sn, t=np.array([t for t, _ in r["snaps"]]))


def scattering(quick):
    small = Box(80, 80, 256, 256)
    f = SC.asymmetric_bump(small, 1.0)
    out = {}
    for g in (0.0, 0.1):
        for eps in ((0.5,) if quick else (0.25, 0.5)):
            o = SC.order_split(small, f, eps, 10.0, 0.01, gamma=g)
            for k in ("T", "D2", "D3"):
                out[f"{k}_{g}_{eps}"] = o[k]
            print(f"small box gamma={g} eps={eps}: D3(T=10) = {o['D3'][-1]:.4f}")
    np.savez(DATA / "split_small.npz", **out)
    if quick:
        return
    big = Box(160, 160, 512, 512)
    f = SC.asymmetric_bump(big, 1.0)
    out, dist = {}, {}
    for g in (0.0, 0.1):
        o = SC.order_split(big, f, 0.5, 10.0, 0.01, gamma=g)
        for k in ("T", "D2", "D3"):
            out[f"{k}_{g}"] = o[k]
        dist[f"t_{g}"], dist[f"d_{g}"] = o["run_plus"]["t"], o["run_plus"]["dist"]
        print(f"big box gamma={g}: D3(T=10) = {o['D3'][-1]:.4f}")
    np.savez(DATA / "split_big.npz", **out)
    np.savez(DATA / "dist_big.npz", **dist)


def fno(quick):
    box = Box(32, 32, 64, 64)
    n_train, epochs = (24, 3) if quick else (96, 15)
    train = F.make_trajectories(box, 240, 20, 0.1, seed=1)[:n_train]
    test = F.make_trajectories(box, 16, 40, 0.1, seed=99)
    torch.save({"train": train, "test": test}, DATA / "fno_data.pt")
    for name, lam in (("plain", 0.0), ("linexact", 0.0)):
        torch.manual_seed(0)
        if name == "linexact":
            model = F.LinearExactFNO(box, 0.1, modes=12, width=24, layers=4)
        else:
            model = F.FNO2d(modes=12, width=24, layers=4)
        hist = F.train(model, train, box, epochs=epochs, batch=32, lam_inv=lam)
        torch.save({"state": model.state_dict(), "hist": hist}, DATA / f"fno_{name}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["mach", "scattering", "fno"])
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for name, fn in (("mach", mach), ("scattering", scattering), ("fno", fno)):
        if a.only in (None, name):
            fn(a.quick)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_figures  # noqa: E402  (same folder)
    make_figures.main()
