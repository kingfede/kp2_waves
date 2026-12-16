"""Draw the figures in figures/ from the results in data/ (see run_all.py)."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kp2 import exact, fno as F  # noqa: E402
from kp2.solver import Box  # noqa: E402

DATA = Path(os.environ.get("KP2_DATA", ROOT / "data"))
FIG = Path(os.environ.get("KP2_FIGURES", ROOT / "figures"))
FIG.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
C_KP, C_5, C_SIM = "#1565c0", "#e65100", "#c2185b"


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# ------------------------------------------------------------------ Mach reflection
def plateau(d):
    """Median and quartiles of the wall peak while the box is still clean."""
    tp = float(d["tan_psi"])
    t_end = min(12.0, 0.4 * float(d["Ly"]) / (6 * tp))
    st = d["stem"][(d["t"] >= 3) & (d["t"] <= t_end)]
    return np.median(st), *np.percentile(st, [25, 75])


def fig_mach():
    files = sorted(glob.glob(str(DATA / "mach_k*.npz")))
    if not files:
        return
    ds = {float(f.split("_k")[1][:-4]): np.load(f) for f in files}
    ks = np.array(sorted(ds))
    pl = np.array([plateau(ds[k]) for k in ks])
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.15, 1], hspace=0.55, wspace=0.12)
    k_low = 0.6 if 0.6 in ds else ks[0]
    k_high = 1.5 if 1.5 in ds else ks[-1]
    Lx, Ly = float(ds[k_low]["Lx"]), float(ds[k_low]["Ly"])
    ext = [-Lx / 2, Lx / 2, -Ly / 2, Ly / 2]
    panels = [(k_low, 0), (k_low, 1), (k_low, 2), (k_high, 0)]
    axs = []
    for j, (k, i) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        axs.append(ax)
        im = ax.imshow(ds[k]["snaps"][i], origin="lower", extent=ext, aspect="auto", cmap="magma", vmin=0, vmax=3.2)
        ax.set_ylim(-60, 60)
        ax.set_title(f"κ = {k}, t = {ds[k]['snap_t'][i]:.0f}")
        ax.set_xlabel("x − ct")
        if j == 0:
            ax.set_ylabel("y  (wall at y = 0)")
        else:
            ax.set_yticklabels([])
    fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02).set_label("u / A")
    letter(axs[0], "a", -0.42)

    ax = fig.add_subplot(gs[1, :2])
    kk = np.linspace(0.02, 2.0, 400)
    ax.plot(kk, [exact.miles_stem_amplification(k) for k in kk], color="0.3", lw=1.2, label="exact solitons (Miles)")
    ax.errorbar(ks, pl[:, 0], yerr=[pl[:, 0] - pl[:, 1], pl[:, 2] - pl[:, 0]], fmt="o", ms=4, color=C_SIM,
                capsize=2, label="simulation")
    ax.axvline(1, color="0.7", lw=0.8, ls=":")
    ax.text(0.45, 1.12, "Mach\nreflection", ha="center", fontsize=7, color="0.35")
    ax.text(1.55, 1.12, "regular\nreflection", ha="center", fontsize=7, color="0.35")
    ax.set_xlabel("Miles parameter κ = tan ψ / √(2A)")
    ax.set_ylabel("peak at the wall / A")
    ax.set_ylim(1, 4.3)
    ax.legend(loc="upper left")
    ax.set_title("Peak at the wall vs Miles' theory")
    letter(ax, "b", -0.2)

    ax = fig.add_subplot(gs[1, 2:])
    cols = {0.2: "#9e9e9e", 0.6: C_SIM, 1.0: C_KP, 1.5: "#2e7d32"}
    lab_y = {0.2: 1.68, 0.6: 2.45, 1.0: 1.2, 1.5: 0.45}
    for k, cl in cols.items():
        if k not in ds:
            continue
        ax.plot(ds[k]["t"], ds[k]["stem"], color=cl, lw=1.2)
        ax.axhline(exact.miles_stem_amplification(k), color=cl, lw=0.7, ls="--")
        ax.text(16.4, lab_y[k], f"κ = {k}", color=cl, fontsize=7, va="center")
    ax.set_xlim(0, 19.8)
    ax.set_ylim(0, 4.3)
    ax.set_xlabel("t")
    ax.set_ylabel("peak at the wall / A")
    ax.set_title("Plateau at the theory (dashed), then box effects")
    letter(ax, "c", -0.2)
    fig.savefig(FIG / "mach_reflection.png")
    plt.close(fig)


def gif_mach():
    p = DATA / "mach_movie.npz"
    if not p.exists():
        return
    from PIL import Image
    mv = np.load(p)
    frames = []
    for s, t in zip(mv["snaps"], mv["t"]):
        fig, ax = plt.subplots(figsize=(4.2, 2.9), dpi=200)
        ax.imshow(s, origin="lower", extent=[-48, 48, -32, 32], aspect="auto", cmap="magma", vmin=0, vmax=2.8)
        ax.axhline(0, color="w", lw=0.4, ls=":")
        ax.set_xlabel("x − ct")
        ax.set_ylabel("y")
        ax.set_title(f"V-shaped soliton, κ = 0.6:  peak {s.max():.2f}   t = {t:4.1f}", fontsize=8)
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.17, top=0.9)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(FIG / "mach_stem.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 6,
                   duration=180, loop=0)


# ------------------------------------------------------------------ scattering operator
def fig_scattering():
    if not (DATA / "split_small.npz").exists():
        return
    ss = np.load(DATA / "split_small.npz")
    sb = np.load(DATA / "split_big.npz") if (DATA / "split_big.npz").exists() else None
    db = np.load(DATA / "dist_big.npz") if (DATA / "dist_big.npz").exists() else None
    eps_s = sorted({k.split("_")[-1] for k in ss.files})[0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    if db is not None:
        ax.plot(db["t_0.0"], db["d_0.0"], color=C_KP, lw=1.3, label="KP-II")
        ax.plot(db["t_0.1"], db["d_0.1"], color=C_5, lw=1.3, label="5th-order KP")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08))
    ax.set_xlabel("t")
    ax.set_ylabel("|v(t) − u₀| / |u₀|")
    ax.set_title("The waves do interact")
    letter(ax, "a")
    for ax, key, ttl in [(axs[1], "D3", "Order ε³: → 0 only for KP-II"), (axs[2], "D2", "Order ε²: box-limited")]:
        if sb is not None:
            ax.plot(sb["T_0.0"], sb[f"{key}_0.0"], color=C_KP, lw=1.3)
            ax.plot(sb["T_0.1"], sb[f"{key}_0.1"], color=C_5, lw=1.3)
        ax.plot(ss[f"T_0.0_{eps_s}"], ss[f"{key}_0.0_{eps_s}"], color=C_KP, lw=0.9, ls=":")
        ax.plot(ss[f"T_0.1_{eps_s}"], ss[f"{key}_0.1_{eps_s}"], color=C_5, lw=0.9, ls=":")
        ax.set_xlabel("T")
        ax.set_title(ttl)
        ax.set_ylim(0, None)
        ax.set_xlim(0, 10.3)
    axs[1].set_ylabel("|order-3 part of v(T) − v(−T)|")
    axs[2].set_ylabel("|order-2 part of v(T) − v(−T)|")
    axs[1].text(9.8, 0.003, "solid: 160×160 box\ndotted: 80×80 box", ha="right", va="bottom", fontsize=7, color="0.35")
    letter(axs[1], "b")
    letter(axs[2], "c")
    fig.savefig(FIG / "scattering_operator.png")
    plt.close(fig)


# ------------------------------------------------------------------ neural surrogate
MODELS = (("plain", "FNO", C_5), ("linexact", "FNO with exact dispersion", C_KP))


def load_model(name, box):
    ck = torch.load(DATA / f"fno_{name}.pt")
    if name == "linexact":
        model = F.LinearExactFNO(box, 0.1, modes=12, width=24, layers=4)
    else:
        model = F.FNO2d(modes=12, width=24, layers=4)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, np.array(ck["hist"])


def fno_eval():
    """Roll the surrogates out on the test trajectories; errors and invariant drifts."""
    box = Box(32, 32, 64, 64)
    test = torch.load(DATA / "fno_data.pt")["test"]
    n = test.shape[1] - 1
    It = F.batch_invariants(box, test.double())
    res = {"test": test,
           "ref": {m: ((It[m] - It[m][:, :1]) / It[m][:, :1].abs()).abs().numpy() for m in (3, 5)}}
    for name, _, _ in MODELS:
        if not (DATA / f"fno_{name}.pt").exists():
            continue
        model, hist = load_model(name, box)
        pred = F.rollout(model, test[:, 0], n)
        Ip = F.batch_invariants(box, pred.double())
        res[name] = dict(err=F.rel_l2(pred, test).numpy(), pred=pred, hist=hist,
                         drift={m: ((Ip[m] - Ip[m][:, :1]) / Ip[m][:, :1].abs()).abs().numpy() for m in (3, 5)})
    return res


def fig_fno():
    if not (DATA / "fno_plain.pt").exists():
        return
    r = fno_eval()
    test = r["test"]
    t = 0.1 * np.arange(test.shape[1])
    names = [m for m in MODELS if m[0] in r]
    fig = plt.figure(figsize=(7.2, 5.0))
    gtop = GridSpec(1, 3, figure=fig, left=0.06, right=0.94, top=0.94, bottom=0.6, wspace=0.08)
    gs = GridSpec(1, 2, figure=fig, left=0.09, right=0.97, top=0.44, bottom=0.09, wspace=0.35)
    i, k = 0, test.shape[1] - 1
    vm = float(test[i, k].abs().max())
    imgs = [(test[i, k], f"solver (reference), t = {t[k]:.0f}")] + [(r[nm]["pred"][i, k], lab) for nm, lab, _ in names]
    for j, (img, ttl) in enumerate(imgs[:3]):
        ax = fig.add_subplot(gtop[0, j])
        ax.imshow(img.numpy(), origin="lower", extent=[-16, 16, -16, 16], cmap="RdBu_r", vmin=-vm, vmax=vm)
        ax.set_title(ttl)
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            letter(ax, "a", -0.08)
    ax = fig.add_subplot(gs[0, 0])
    for nm, lab, cl in names:
        e = r[nm]["err"]
        ax.plot(t, np.median(e, 0), color=cl, lw=1.4, label=lab)
        ax.fill_between(t, *np.percentile(e, [25, 75], 0), color=cl, alpha=0.18, lw=0)
    ax.axvline(2.0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("t  (rollout of steps 0.1)")
    ax.set_ylabel("relative L² error vs solver")
    ax.set_title("Rollout error (training data: t ≤ 2)")
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.05, 0.1, 0.2])
    ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.legend(loc="lower right")
    letter(ax, "b", -0.2)
    ax = fig.add_subplot(gs[0, 1])
    for nm, lab, cl in names:
        ax.semilogy(t[1:], np.median(r[nm]["drift"][5], 0)[1:], color=cl, lw=1.4)
    ax.semilogy(t[1:], np.median(r["ref"][5], 0)[1:], color="0.4", lw=1.0)
    ax.text(t[-1], np.median(r["ref"][5], 0)[-1] * 2.5, "solver data", ha="right", fontsize=7, color="0.4")
    ax.set_xlabel("t")
    ax.set_ylabel("relative drift of the energy I₅")
    ax.set_title("Invariant drift, no reference needed")
    letter(ax, "c", -0.2)
    fig.savefig(FIG / "fno_surrogate.png")
    plt.close(fig)
    return r


def main():
    fig_mach()
    gif_mach()
    fig_scattering()
    fig_fno()


if __name__ == "__main__":
    main()
