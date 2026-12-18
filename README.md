# KP-II waves: Mach reflection, a numerical scattering operator and a neural surrogate

Numerical experiments on the Kadomtsev–Petviashvili (KP-II) equation, the standard model for weakly two-dimensional shallow-water waves, built around

> F. Ferri, [*On the Scattering Operator of the Kadomtsev_Petviashvili Equation*]([INDIRIZZO](https://arxiv.org/pdf/2612.26745)).

The repository contains a PyTorch pseudo-spectral solver and three experiments:

1. **Mach reflection** (the "beach" part): an oblique wave hitting a wall makes a *Mach stem*, up to four times higher than the incoming wave. Its height is checked against the exact soliton theory over the whole range of angles.
2. **The scattering operator**: a numerical test of the paper's main theorem (the classical S-matrix of KP-II is the identity at orders 2 and 3), compared with a non-integrable equation where it fails.
3. **A neural surrogate**: a Fourier Neural Operator (FNO) trained on the solver. Treating the dispersion exactly, as in the paper's interaction picture, makes it three times more accurate, and the conserved quantities of the paper serve as a label-free check of its rollouts.

![Mach stem](figures/mach_stem.gif)

*A V-shaped soliton travelling to the right. By symmetry the line y = 0 acts as a wall. The corner turns into a stem perpendicular to the wall, 2.56 times higher than the incoming wave (κ = 0.6), and the stem grows linearly in time.*

## The equation

In the normalization of the paper,

$$
\partial_x\big(u_t + 6uu_x + u_{xxx}\big) + 3u_{yy} = 0,
\qquad\text{i.e.}\qquad
u_t = -6uu_x - u_{xxx} - 3\,\partial_x^{-1}u_{yy}.
$$

In Fourier variables $(\xi,\eta)$ the linear part is $\hat u_t = i\omega\hat u$, with $\omega(\xi,\eta) = \xi^3 - 3\eta^2/\xi$. The equation is Hamiltonian, with $H = \int \tfrac12u_x^2 - u^3 - \tfrac32(\partial_x^{-1}u_y)^2$. It is integrable: the Lax pair $L = \partial_x^2 + u$ gives infinitely many conserved quantities $I_m = \int\chi_m$, with $\chi_1 = u$ and $\chi_{m+1} = \sum_{j=1}^{m-1}\chi_j\chi_{m-j} + P\chi_m$, where $P = \partial_x - \partial_x^{-1}\partial_y$. Their quadratic parts are mass ($I_3$), momentum ($I_4$), energy ($I_5$) and so on.

## 1. Mach reflection of a line soliton

A line soliton of amplitude $A$ at angle $\psi$ is $u = A\,\mathrm{sech}^2\big(\sqrt{A/2}\,(x + \tan\psi\,y - ct)\big)$, with $c = 2A + 3\tan^2\psi$. The initial wave $A\,\mathrm{sech}^2\big(\sqrt{A/2}\,(x - \tan\psi|y|)\big)$ is symmetric in $y$, so it is the same as one soliton hitting a straight wall at $y=0$. Miles' theory, made exact by the Y- and O-type solitons of KP-II (Kodama and collaborators), depends only on the **Miles parameter** $\kappa = \tan\psi/\sqrt{2A}$:

- **$\kappa < 1$, Mach reflection.** The incident wave, a reflected wave and a stem meet in a Y. The stem has amplitude $A(1+\kappa)^2$, up to $4A$ at $\kappa = 1$.
- **$\kappa > 1$, regular reflection.** The two waves cross in an X, whose peak is $4A/\big(1+\sqrt{1-\kappa^{-2}}\big)$.

In physical shallow-water units (depth $h$, wave height $a$), $\kappa = \tan\psi/\sqrt{3a/h}$, so grazing waves on a beach (small angle, relatively high waves) are in the Mach regime. `kp2/exact.py` builds the exact τ-functions in this normalization. The test suite checks symbolically that they solve the equation, and checks both formulas against them.

![Mach reflection](figures/mach_reflection.png)

*(a) The stem forms and lengthens (κ = 0.6). For κ = 1.5 the waves cross in an X instead. (b) Peak at the wall against the Miles parameter: simulation (median and interquartile range over the time window before the finite box interferes) and exact theory. (c) The peak over time: it settles on the theoretical value, then disturbances coming from the far corner of the periodic box arrive.*

| κ | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 | 1.0 | 1.1 | 1.3 | 1.5 | 1.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| simulation | 1.43 | 1.95 | 2.54 | 3.22 | 3.50 | 3.37 | 2.80 | 2.40 | 2.24 | 2.14 |
| theory | 1.44 | 1.96 | 2.56 | 3.24 | 3.61 | 4.00 | 2.82 | 2.44 | 2.29 | 2.18 |

The agreement is within about 3% away from κ = 1. At κ = 1 the stem approaches $4A$ only very slowly, a known feature of this transition, and the time window of the simulation is too short to reach it.

## 2. The scattering operator: is S the identity?

Small solutions of KP-II scatter: they behave like solutions of the linear equation as $t\to\pm\infty$. In the interaction picture $v(t) = W(-t)u(t)$, where $W(t) = e^{it\omega(D)}$ is the linear flow, this means $v(t)\to v_\pm$. The scattering operator is $S: v_-\mapsto v_+$. The paper shows that the classical S-matrix of KP-II is $S = \mathrm{Id} + \sum_N R_N$ with $R_2 = R_3 = 0$ (and all $R_N = 0$ under an extra assumption). The two ingredients are:

- three-wave resonances are empty, because $\omega$ is strictly superadditive, so $R_2 = 0$;
- the effective four-wave coefficient vanishes on the resonant set, so $R_3 = 0$.

For comparison, `gamma` adds a fifth-order term $\gamma\,\partial_x^5u$. The resulting equation is not integrable, but its dispersion $\xi^3 + \gamma\xi^5 - 3\eta^2/\xi$ is still superadditive, so its $R_2$ also vanishes. Only the order-3 term can tell the two equations apart.

**The experiment.** Take an asymmetric localized datum $u_0 = \varepsilon f$, run the equation forwards to $+T$ and backwards to $-T$, and compare $v(T)$ with $v(-T)$. Running with $+\varepsilon$ and $-\varepsilon$ splits the difference exactly into its even and odd parts. These are its order-$\varepsilon^2$ and order-$\varepsilon^3$ components: in the smaller box the rescaled curves for ε = 0.25 and ε = 0.5 coincide to three digits.

![Scattering operator](figures/scattering_operator.png)

*(a) The solution is changed by the interaction, by 8% in the interaction picture for ε = 0.5, so the wave operators are not trivial. (b) Yet for KP-II the order-3 part of $v(T) - v(-T)$ keeps decreasing as $T$ grows (0.075 → 0.018 at T = 10 in the large box), as $R_3 = 0$ predicts. For the fifth-order equation it does not (0.057 at T = 10, and growing). (c) The order-2 part is a finite-time effect. It decays for KP-II, but the fifth-order waves are faster and wrap around the periodic box sooner, which leaves a floor that halves when the box side is doubled.*

**Caveats.** On a torus, waves never disperse completely. Doubling the box side lowers the KP-II curves (dotted → solid), so the remaining KP-II signal is a box effect. The fifth-order plateau is lower in the larger box too, so its value is not a measurement of $R_3$. What distinguishes the two equations is the trend in T. This is numerical evidence that fits Theorem 1.1. It is not a proof, and it does not test the all-orders statement.

## 3. A neural surrogate checked by conservation laws

A Fourier Neural Operator (Li et al., 2021) is trained to advance KP-II by Δt = 0.1 on a 64×64 periodic grid, from 96 solver trajectories (random localized data, up to t = 2). Two versions are compared:

- **FNO**: the network predicts $u(t+\Delta t)$ from $u(t)$.
- **FNO with exact dispersion**: $u(t+\Delta t) = W(\Delta t)\big[u + N_\theta(u)\big]$. The linear flow $W$ is applied exactly in Fourier space, and the network only learns the nonlinear interaction. This is the interaction picture $v = W(-t)u$ of the paper, used as an architecture.

![FNO surrogate](figures/fno_surrogate.png)

*(a) One test trajectory at t = 4, twice the training horizon. (b) Rollout error on 16 new trajectories (median and interquartile range). (c) Relative drift of the energy $I_5$ along the same rollouts. The solver keeps it to $10^{-6}$.*

| | one step | t = 2 | t = 4 | drift of $I_5$ at t = 4 |
|---|---|---|---|---|
| FNO | 5.0% | 14% | 25% | 9.8% |
| FNO with exact dispersion | 2.0% | 5.4% | 7.4% | 2.7% |

Treating the dispersion exactly makes the surrogate three times more accurate with the same network and training budget. KP dispersion is stiff ($\omega\sim\xi^3$), and a network that has to learn it spends most of its capacity on phases that are known in closed form. The invariant drift ranks the two models correctly without any reference solution, so it can serve as a cheap check of a surrogate in production. Per trajectory, though, its correlation with the actual error is only moderate (correlation of the logarithms 0.64 and 0.37 at t = 4), so it is a warning light rather than an error estimate. On this small grid the speed-up over the spectral solver is modest (about 2 ms against 9 ms per sample and step, on CPU); surrogates pay off on larger grids and when many runs are needed.

An attempt to add the drift of $I_3$, $I_5$ to the training loss as a penalty was unstable (`lam_inv` in `kp2/fno.py`) and is not shown.

## Numerical method

- **Solver** (`kp2/solver.py`): pseudo-spectral in both directions on a periodic box. The linear part is integrated exactly (integrating factor) and the nonlinear term with classical RK4. The quadratic term uses 2/3 dealiasing; $\partial_x^{-1}$ is the multiplier $1/(i\xi)$, set to 0 at $\xi = 0$ (the mass constraint of KP on a torus). Everything is in double precision. An oblique soliton is reproduced to $10^{-5}$ after 200 steps, and $I_1,\dots,I_7$ and $H$ are conserved to $2\cdot10^{-7}$ relative at 256² resolution.
- **Comoving frame and periodicity**: the Mach runs use a frame moving with the incident soliton and a smoothed periodic triangle profile in $y$. The opposite corner sits at $y = \pm L_y/2$ ($L_y = 256$), far from the wall.
- **Invariants** (`lax_invariants`): the recursion above, with $\int P f = 0$ on the torus.

## Repository layout

```
kp2/
  solver.py      KP-II / fifth-order KP solver, Lax invariants, Hamiltonian
  exact.py       tau functions: line, Y- and O-type solitons, Miles' formulas
  mach.py        V-shaped initial data and Mach reflection runs
  scattering.py  interaction picture, v(T) - v(-T), splitting into orders
  fno.py         Fourier Neural Operator, exact-dispersion variant, batched invariants
scripts/
  run_all.py     all experiments (--quick for a few minutes, --only for one part)
  make_figures.py
tests/           solver accuracy, conservation, exact solutions (symbolic), superadditivity
figures/
```

## Running

```bash
pip install -r requirements.txt
python -m pytest -q                     # about 10 s
python scripts/run_all.py --quick       # a few minutes, smaller boxes
python scripts/run_all.py               # everything, about an hour on 2 CPU cores
```

## References

- F. Ferri, *On the scattering operator of the Kadomtsev–Petviashvili equation*, preprint.
- J. W. Miles, Resonantly interacting solitary waves, *J. Fluid Mech.* 79 (1977).
- Y. Kodama, M. Oikawa, H. Tsuji, Soliton solutions of the KP equation with V-shape initial waves, *J. Phys. A* 42 (2009).
- M. J. Ablowitz, D. E. Baldwin, Nonlinear shallow ocean-wave soliton interactions on flat beaches, *Phys. Rev. E* 86 (2012).
- M. Hadac, S. Herr, H. Koch, Well-posedness and scattering for the KP-II equation in a critical space, *Ann. IHP (C)* 26 (2009).
- Z. Li et al., Fourier Neural Operator for parametric partial differential equations, *ICLR* 2021.

## License

MIT
