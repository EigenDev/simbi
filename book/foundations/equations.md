# Governing equations

Every regime in SIMBI is a system of balance laws,

$$\partial_t U + \nabla\cdot F(U) = S(U),$$

for a vector of conserved densities $U$, their fluxes $F$, and sources $S$. This chapter states,
for each regime, exactly which $U$, $F$, and $S$ the code evolves, which primitive variables it
recovers, and in which basis vectors are stored. The physics lives in `symbi-hydro`; the metrics
and coordinate geometry live in `symbi-geometry`.

## Conventions

- **The face normal.** A flux is evaluated for a unit face normal $\hat n$, never for an axis
  index. The type is `Normalized<Physical>` on flat regimes and `Normalized<Covariant>` on the GR
  regimes, so a flux cannot be called with the wrong kind of normal. Below, $v_n = \mathbf v\cdot
  \hat n$ and $B_n = \mathbf B\cdot\hat n$.
- **Units.** Newtonian runs are dimensionless in the user's units. Relativistic regimes set
  $c = 1$. GR additionally sets $G = 1$; the black hole mass $M$ is the run parameter
  `schwarzschild_mass` and the spin is $a = J/M$ (`kerr_spin`) with $|a| \le M$.
- **Magnetic units.** Fields are in Heaviside-Lorentz-type units with no $4\pi$: the magnetic
  pressure is $\tfrac12 B^2$ throughout.
- **State types.** Conserved states are `ConsG<S, D, E, X>` with components `den`, `mom`, `nrg`, and
  `chi`; primitive states are `PrimG<S, D, E>` with `rho`, `vel`, and `pre`. The energy model `E`
  and the dye model `X` are type parameters. An isothermal state has a zero-sized energy slot and
  an undyed state a zero-sized `chi`, so a missing quantity takes no memory and cannot be read by
  mistake. MHD states add `mag`.
- **On disk**, primitives are `rho`, `v1..vD`, `pre`, and cell magnetic field `b1..b3`; conserved
  variables are `den`, `m1..mD`, `nrg`, `b1..b3`; face fields are `B1..B3`
  (`symbi-io/src/field_layout.rs`).

## Newtonian hydrodynamics (`newtonian`)

Primitives $(\rho, \mathbf v, p)$; conserved variables and flux

$$U = \begin{pmatrix}\rho\\ \rho\mathbf v\\ E\end{pmatrix},\qquad
F = \begin{pmatrix}\rho v_n\\ \rho\mathbf v\,v_n + p\,\hat n\\ (E + p)\,v_n\end{pmatrix},\qquad
E = \rho e + \tfrac12\rho v^2 .$$

The signal speeds are $v_n \pm a$ with $a^2 = \gamma p/\rho$ for the ideal gas. The velocity carries
$D$ components, or three when an out-of-plane swirl is carried on a two-axis grid.

## Isothermal hydrodynamics (`isothermal`)

There is no energy equation: $U = (\rho, \rho\mathbf v)$ and $p = c_s^2\rho$. The sound speed is
either one constant or a field $c_s^2(\mathbf x)$ fixed at initialization (a locally isothermal
disk, for example). In the second case the initial-condition generator supplies a pressure, and
$c_s^2 = p/\rho$ is computed once per cell and stored as the field `cs2`. Ghost cells continue
$c_s^2$ from the interior. With no contact wave in the system, the isothermal regimes use HLLE.

## Newtonian MHD (`nmhd`)

Primitives $(\rho, \mathbf v, p, \mathbf B)$, with velocity and field always three-vectors. With the
total pressure $p_{\rm tot} = p + \tfrac12 B^2$ and $E = p/(\gamma - 1) + \tfrac12\rho v^2 +
\tfrac12 B^2$,

$$F = \begin{pmatrix}\rho v_n\\ \rho\mathbf v\,v_n + p_{\rm tot}\hat n - B_n\mathbf B\\
(E + p_{\rm tot})\,v_n - B_n(\mathbf v\cdot\mathbf B)\\ v_n\mathbf B - B_n\mathbf v\end{pmatrix}.$$

The fast magnetosonic speed is

$$c_f^2 = \tfrac12\left[a^2 + c_A^2 + \sqrt{(a^2 + c_A^2)^2 - 4a^2 c_{A,n}^2}\right],\qquad
c_A^2 = \frac{B^2}{\rho},\quad c_{A,n}^2 = \frac{B_n^2}{\rho},$$

and the signal speeds are $v_n \pm c_f$. The induction row is evolved by
[constrained transport](constrained-transport.md), not by the cell flux.

## Isothermal MHD (`imhd`)

$U = (\rho, \rho\mathbf v, \mathbf B)$ with $p_{\rm tot} = c_s^2\rho + \tfrac12 B^2$. The flux is the
NMHD flux without the energy row. The Riemann solver is the isothermal HLLD of Mignone (2007).

## Special-relativistic hydrodynamics (`rhd` on Minkowski)

The primitive velocity is the three-velocity $\mathbf v$, with Lorentz factor $W = (1 - v^2)^{-1/2}$
and specific enthalpy $h = 1 + e + p/\rho$. The conserved variables are

$$D = \rho W,\qquad \mathbf S = \rho h W^2\mathbf v,\qquad \tau = \rho h W^2 - p - D,$$

so the energy variable is the total energy with the rest mass removed. The flux is

$$F = \begin{pmatrix}D v_n\\ \mathbf S\,v_n + p\,\hat n\\ S_n - D v_n\end{pmatrix}.$$

The relativistic sound speed is $c_s^2 = a^2/h$, where $a^2$ is the closure's
`sound_speed_sq`. The signal speeds follow Mignone & Bodo (2005). With $W_n^2 = 1/(1 - v_n^2)$ and
$\sigma = c_s^2/\big(W_n^2(1 - c_s^2)\big)$,

$$\lambda_\pm = \frac{v_n \pm\sqrt{\sigma\,(1 - v_n^2 + \sigma)}}{1 + \sigma}.$$

The HLL fan is always widened to contain zero.

## Special-relativistic MHD (`rmhd` on Minkowski)

The magnetic four-vector in terms of the lab-frame field $\mathbf B$ is

$$b^0 = W(\mathbf v\cdot\mathbf B),\qquad \mathbf b = \frac{\mathbf B}{W} + W\mathbf v\,
(\mathbf v\cdot\mathbf B),\qquad b^2 = \frac{B^2}{W^2} + (\mathbf v\cdot\mathbf B)^2,$$

with $p_{\rm tot} = p + \tfrac12 b^2$. The conserved variables are

$$D = \rho W,\qquad \mathbf S = (\rho h W^2 + B^2)\,\mathbf v - (\mathbf v\cdot\mathbf B)\,
\mathbf B,\qquad \tau = \rho h W^2 + B^2 - p_{\rm tot} - D,$$

and the flux is

$$F = \begin{pmatrix}D v_n\\ \mathbf S\,v_n + p_{\rm tot}\hat n - \mathbf b\,B_n/W\\ S_n - D v_n
\\ v_n\mathbf B - B_n\mathbf v\end{pmatrix}.$$

The fast speeds are the roots of the magnetosonic quartic. They are expensive, so a separate
wave-speed pass computes them once per cell and stores them for the flux and the edge electric
field (the `WaveSpeeds` phase).

## Equations of state

| Closure | Pressure | Sound speed | Used by |
|---|---|---|---|
| `IdealGas { gamma }` | $p = (\gamma - 1)\rho e$ | $a^2 = \gamma p/\rho$ | every adiabatic regime |
| `Isothermal { cs }` | $p = c_s^2\rho$ | $c_s^2$ | `isothermal`, `imhd` |
| `TaubMathews` | $p = \rho e(e + 2)/\big(3(e + 1)\big)$ | see below | `rhd` on Minkowski, option `eos="synge"` |

For the ideal gas, $h = 1 + \gamma p/\big((\gamma - 1)\rho\big)$.

The Taub-Mathews closure (Mignone, Plewa & Bodo 2005) approximates the Synge relativistic perfect
gas. With $\Theta = p/\rho$,

$$h = \tfrac52\Theta + \sqrt{\tfrac94\Theta^2 + 1},$$

which satisfies $(h - \Theta)(h - 4\Theta) = 1$. The specific internal energy $e = h - 1 - \Theta$
is evaluated in the conjugate form $e = \tfrac32\Theta + x^2/(\sqrt{x^2 + 1} + 1)$ with
$x^2 = \tfrac94\Theta^2$, which keeps full precision in cold gas. The closure's
$a^2 = \Theta(5h - 8\Theta)/\big(3(h - \Theta)\big)$, so $c_s^2 = a^2/h$ tends to $\tfrac13$ in hot gas
and $\tfrac53\Theta$ in cold gas. The effective adiabatic index runs from $5/3$ to $4/3$ with no free
parameter. Admission restricts it to `rhd` on Minkowski. The RMHD recovery and the GR geodesic
source assume a gamma law, and this restriction keeps the closure away from them.

Pairing a closure with a state is checked at compile time: an isothermal closure cannot be used
with an energy-evolving state, and an ideal gas cannot be used with an isothermal one.

## General relativity

### The 3+1 split

The relativistic regimes evolve on a stationary background written in 3+1 (ADM) form,

$$ds^2 = -\alpha^2 dt^2 + \gamma_{ij}\,(dx^i + \beta^i dt)(dx^j + \beta^j dt),$$

with lapse $\alpha$, shift $\beta^i$, and spatial metric $\gamma_{ij}$. The `Metric` trait in
`symbi-geometry/src/metric.rs` supplies $\alpha$, $\beta^i$, $\gamma_{ij}$, $\gamma^{ij}$, and
$\sqrt\gamma$. Derivatives of the metric come from evaluating it with the dual-number carrier, one
pass per coordinate. An axis the metric does not depend on gets an identically zero source, which
keeps the conjugate momentum exactly conserved.

### GR hydrodynamics (`rhd` on a Kerr-Schild spacetime)

The state is fully densitized (Gammie, McKinney & Tóth 2003):

$$U = \sqrt{-g}\begin{pmatrix}\rho u^t\\ T^t{}_i\\ -(T^t{}_t + \rho u^t)\end{pmatrix},\qquad
F^j = \sqrt{-g}\begin{pmatrix}\rho u^j\\ T^j{}_i\\ -(T^j{}_t + \rho u^j)\end{pmatrix},\qquad
S = \sqrt{-g}\begin{pmatrix}0\\ \tfrac12\,T^{ab}\,\partial_i g_{ab}\\ 0\end{pmatrix},$$

with $\sqrt{-g} = \alpha\sqrt\gamma$ and $T^{ab} = \rho h\,u^a u^b + p\,g^{ab}$. In 3+1 variables
this is $U = \sqrt\gamma\,(D,\ S_i,\ \hat e)$ with

$$D = \rho W,\qquad S_i = \rho h W^2\gamma_{ij}v^j,\qquad \hat e = \alpha\tau + (\alpha - 1)D -
\beta^i S_i,$$

where $v^i$ is the velocity measured by the Eulerian observer and $\tau$ is the Valencia energy.
The energy variable $\hat e$ is the conserved energy of the time-translation Killing vector.
On a stationary metric it has no source at all, so the total energy changes only by what crosses
the boundaries.

The flux uses the transport velocity $\tilde v^n = \alpha v^n - \beta^n$. The divergence is
plain coordinate differencing of the densitized fluxes. The pressure part of the momentum source,
$p\,\partial_i\sqrt{-g}$, is discretized as $p\,(\sqrt{-g}_{\rm hi} - \sqrt{-g}_{\rm lo})/\Delta x$, the
same face difference as the flux, so a uniform pressure is balanced exactly. The remainder of the
source is evaluated with $p = 0$.

The signal speeds follow Banyuls et al. (1997) in the form of Font (2008), eq. 37:

$$\lambda_\pm = \alpha\,\frac{v^n(1 - c_s^2) \pm c_s\sqrt{(1 - v^2)\left[\gamma^{nn}(1 - v^2c_s^2) -
(v^n)^2(1 - c_s^2)\right]}}{1 - v^2 c_s^2} - \beta^n,\qquad v^2 = \gamma_{ij}v^iv^j .$$

### GR MHD (`rmhd` on a Kerr-Schild spacetime)

The state is undensitized Valencia: $D$, $S_i = (\rho h W^2 + B^2)v_i - (\mathbf v\cdot\mathbf
B)B_i$, the Killing energy $\hat e$ formed as above, and $B^i$. The energy flux is the same linear
recombination of the Valencia fluxes,

$$F_{\hat e}/\alpha = \alpha F_\tau + (\alpha - 1)F_D - \beta^i F_{S_i}.$$

The update multiplies the flux divergence and the sources by the cell lapse. The shift enters
the HLLD fan as a moving-face speed $\beta^n/\alpha$. Face speeds come from the exact quartic in
a local orthonormal frame, and the timestep uses the bound $c_{ms}^2 = c_s^2 + v_A^2 - c_s^2v_A^2$.
The geometric source is $\tfrac12 T^{ab}\partial_i g_{ab}$ with
$T^{ab} = (\rho h + b^2)u^au^b + (p + \tfrac12 b^2)g^{ab} - b^ab^b$.

The two GR regimes densitize differently. A checkpoint records which convention it holds in the
root attribute `conserved_densitization` (`"sqrt_minus_g"` for GR hydrodynamics, absent for
undensitized storage).

### The Kerr-Schild metrics

Kerr-Schild coordinates are horizon-penetrating: gas crosses the horizon in finite coordinate time
and the metric stays regular there.

| Chart | $\alpha$ | $\beta^r$ | $\gamma_{ij}$ | $\sqrt\gamma$ |
|---|---|---|---|---|
| Schwarzschild, $(r,\theta,\phi)$ | $1/\sqrt{1 + 2M/r}$ | $\dfrac{2M}{r + 2M}$ | $\mathrm{diag}(1 + 2M/r,\ r^2,\ r^2\sin^2\theta)$ | $r^2\sin\theta\sqrt{1 + 2M/r}$ |
| Kerr, $(r,\theta,\phi)$ | $1/\sqrt{1 + b}$ | $\dfrac{b}{1 + b}$ | $\gamma_{rr} = 1 + b$, $\gamma_{r\phi} = -a\sin^2\theta(1 + b)$, $\gamma_{\theta\theta} = \Sigma$, $\gamma_{\phi\phi} = \sin^2\theta\left[\Sigma + a^2\sin^2\theta(1 + b)\right]$ | $\Sigma\sin\theta\sqrt{1 + b}$ |

Here $\Sigma = r^2 + a^2\cos^2\theta$ and $b = 2Mr/\Sigma$. In both, $\alpha\sqrt\gamma$ equals the flat
measure ($r^2\sin\theta$ or $\Sigma\sin\theta$).

The Cartesian forms write the metric as $\gamma_{ij} = \delta_{ij} + 2H\,l_il_j$, with
$\alpha = 1/\sqrt{1 + 2H}$, $\beta^i = \tfrac{2H}{1 + 2H}\,l^i$, and $\alpha\sqrt\gamma = 1$.
For Schwarzschild $H = M/r$ and $l_i = x_i/r$. For Kerr, spinning about $z$, the Kerr-Schild
radius solves

$$r^2 = \frac{R^2 - a^2}{2} + \sqrt{\left(\frac{R^2 - a^2}{2}\right)^2 + a^2z^2},$$

with $2H = 2Mr^3/(r^4 + a^2z^2)$ and $l = \big((rx + ay)/(r^2 + a^2),\ (ry - ax)/(r^2 + a^2),\
z/r\big)$. Cylindrical forms put the Kerr-Schild structure in the $(R, z)$ block.

**The metric guard.** The Cartesian and cylindrical forms clamp the Kerr-Schild radius to
$r \ge M/2$. Inside the clamp $|l| < 1$, and every closed form uses the measured $|l|^2$ (the
determinant $1 + 2H|l|^2$ and a Sherman-Morrison inverse), so the metric stays positive definite
and $\alpha\sqrt\gamma = 1$ still holds. Outside the clamp the forms reduce exactly to the
unclamped ones.

**Horizons and excision.** The horizon is at $r = 2M$ for Schwarzschild and $r_+ = M + \sqrt{M^2 -
a^2}$ for Kerr. A cell whose Kerr-Schild radius is below the excision radius (a sphere at $a = 0$,
an oblate spheroid otherwise) is set each step to a cold vacuum,
$\rho = 10^{-10}\rho_{\rm scale}$, $\mathbf v = 0$, $p = 10^{-12}p_{\rm scale}$, and its conserved
state is rebuilt with the local metric. The excision radius must lie between the guard at $M/2$
and $r_+$. The scales are recorded in the checkpoint (`excision_rho_scale`,
`excision_pre_scale`). Staggered magnetic faces are left alone, so $\nabla\cdot\mathbf B$ is
unaffected.

## The stored vector basis

Which components a stored vector holds depends on the spacetime, through
`Spacetime::component_basis`:

| Spacetime | Velocity and field | Momentum |
|---|---|---|
| Minkowski (every flat run) | orthonormal physical components $V_{\hat a} = h_a v^a$ | orthonormal |
| Schwarzschild-KS, Kerr-KS | contravariant Valencia $v^i$, $B^i$ | covariant $S_i$ |

This matters at the boundaries. Across a polar axis, the azimuthal component of an orthonormal
vector changes sign, while the contravariant coordinate component does not. The `AXIS` boundary
applies the right parity for each basis. The Python reader treats stored relativistic velocities
as the Valencia three-velocity when it builds four-velocities (`simbi/reader/frames.py`). The
Rust type `Valencia<T>` marks GR-frame states, so flat and GR states cannot be mixed.

On a two-axis grid the velocity layout is compact when the component count equals the number of
axes (an $(r, z)$ grid stores $(v_r, v_z)$) and full when three components are carried
($(v_r, v_\phi, v_z)$).

## Geometric sources on flat curvilinear charts

On a flat curvilinear chart the momentum equation picks up the connection terms
$-\Gamma^i{}_{jk}T^{jk}$. The energy equation has none. SIMBI assembles the momentum source from
three pieces (`symbi-discretize/src/gv/sources.rs`).

1. **Pressure.** $p_{\rm tot}\,(A_{\rm hi} - A_{\rm lo})/V$ on each gridded coordinate, with the
   same face areas as the flux divergence. A uniform pressure at rest is balanced to the last bit.
2. **Inertia.** The connection contracted with the momentum and velocity. In spherical
   coordinates,
   $$\left(\frac{m_\theta v_\theta + m_\phi v_\phi}{r},\ \frac{m_\phi v_\phi\cot\theta - m_r
   v_\theta}{r},\ -\frac{m_\phi(v_r + v_\theta\cot\theta)}{r}\right),$$
   and in cylindrical $(R, \phi, z)$, $(m_\phi v_\phi/R,\ -m_R v_\phi/R,\ 0)$. The momentum is $\rho\mathbf
   v$ for Newtonian gas and $\rho hW^2\mathbf v$ for relativistic gas.
3. **Magnetic tension.** The same form evaluated on the field ($\mathbf B$, or $b^\mu$ in RMHD) with
   the opposite sign.

On an axisymmetric plane that carries the azimuthal velocity (spherical $(r, \theta)$, or
cylindrical $(R, z)$ with swirl), the azimuthal momentum is updated in torque form,

$$\partial_t(\rho v_\phi) = -\frac{1}{V R_c}\sum_{\rm faces}\left(F A R\right)_{\rm hi} - \left(F A
R\right)_{\rm lo},$$

so the total angular momentum $\sum V R_c\,\rho v_\phi$ telescopes and is conserved to round-off.

The point where a source is evaluated is chosen to match the exact cell average where that matters.
The spherical polar slot uses the face midpoint, where $\cot\theta$ equals its cell average. The
radial slot uses $r = \tfrac23(r_l^2 + r_lr_h + r_h^2)/(r_l + r_h)$, the reciprocal of the shell
average of $1/r$. Other slots use the volume centroid.

## Cells, faces, and volumes

Volumes and face areas are exact integrals over the cell (`symbi-discretize/src/gv/geometry/cell.rs`):

| Chart | Volume $V$ | Face areas |
|---|---|---|
| Cartesian | $\prod\Delta x_i$ | $\prod_{j\ne d}\Delta x_j$ |
| Spherical | $\tfrac13(r_h^3 - r_l^3)(\cos\theta_l - \cos\theta_h)\Delta\phi$ | $A_r = r_f^2(\cos\theta_l - \cos\theta_h)\Delta\phi$, $A_\theta = \sin\theta_f\,\tfrac12(r_h^2 - r_l^2)\Delta\phi$, $A_\phi = \tfrac12(r_h^2 - r_l^2)\Delta\theta$ |
| Cylindrical | $\tfrac12(R_h^2 - R_l^2)\Delta\phi\,\Delta z$ | $A_R = R_f\Delta\phi\,\Delta z$, $A_z = \tfrac12(R_h^2 - R_l^2)\Delta\phi$, $A_\phi = \Delta R\,\Delta z$ |

An ungridded direction contributes its full range ($2$ for $\cos\theta$, $2\pi$ for $\phi$, or 1 for
a planar thickness). On curved charts the face weights integrate $\alpha\sqrt\gamma$ instead, with
Kerr adding $a^2\cos^2\theta$ moments. The divergence is
$\frac1V\sum_d\left(F_{\rm hi}A_{\rm hi} - F_{\rm lo}A_{\rm lo}\right)$.

Coordinate systems are `cartesian`, `spherical`, `cylindrical`, `axis_cylindrical`, and
`planar_cylindrical`. The three cylindrical names share one metric. `planar_cylindrical` is the
$(R, \phi)$ disk plane; the other two are the $(R, z)$ meridional plane, the default.

Mesh spacing is per axis: `linear` ($x_i = x_0 + i\Delta x$), `log` ($x_i = x_0\,10^{is}$ with
$s = \log_{10}(x_{\rm end}/x_0)/n$, requiring $x_0 > 0$), or `geometric` (widths $w\,q^i$).

## The passive scalar

A passive scalar $\chi$ (the "dye") is carried as the conserved density $\rho\chi$ in the same state
as the gas, so every operation that changes mass updates it. Its face flux is donor-cell upwind on
the mass flux,

$$F_{\rho\chi} = F_\rho\,\chi_{\rm donor},$$

which carries a uniform $\chi$ exactly. When flux correction replaces a mass flux, the dye flux is
recomputed from the corrected mass flux and the stage-entry concentrations, since the donor cell
can change.

## Recovery of the primitives

Each stage ends by recovering primitives from the updated conserved state. Recovery applies no
density or pressure floor in any regime. It either returns a state, or reports why it failed:
`RecoveryIssues` is a closed set of bits (`NEGATIVE_DENSITY`, `NEGATIVE_PRESSURE`, `NON_FINITE`,
`SUPERLUMINAL`, `MAX_ITER`, `NEGATIVE_ENERGY`, `INVALID_PRIMITIVE`). The kernel writes a per-cell
status, 0 for an accepted state and `INVALID_PRIMITIVE` otherwise. A recovered state is accepted
when its density is finite and positive, its pressure (where energy is evolved) is finite and
positive, all components are finite, and, for relativistic regimes, $\gamma_{ij}v^iv^j < 1$. What
happens to a rejected cell is the job of [flux correction and the step
transaction](discretization.md#first-order-flux-correction).

| Regime | Method |
|---|---|
| Newtonian, NMHD | algebraic: $\rho = D$, $\mathbf v = \mathbf m/\rho$, $p = (\gamma - 1)(E - \tfrac12\rho v^2 - \tfrac12B^2)$ |
| Isothermal, IMHD | algebraic, with $p = c_s^2\rho$ from the `cs2` field |
| RHD | Newton-Raphson on the pressure |
| RMHD | the bracketed one-dimensional root of Kastaun, Kalinani & Ciolfi (2021) |

**RHD.** The iteration starts from $p_0 = \big||S| - D - \tau\big|$ with $|S|^2 = \gamma^{ij}S_iS_j$. Each
step forms

$$v^2 = \min\!\left(\frac{|S|^2}{(\tau + D + p)^2},\ v_{\lim}^2\right),\quad \rho = \frac DW,\quad
e = \frac{\tau + (1 - W)D + (1 - W^2)p}{DW},$$

and updates $p$ by Newton's method on $f(p) = p_{\rm EOS}(\rho, e) - p$ with $f'(p) = c_s^2v^2 - 1$.
It stops when $|\Delta p| \le 10^{-12}\max(|p_{\rm prev}|, |p|)$, at most 100 iterations. The
velocity is limited by $v_{\lim}^2 = r^2/(1 + r^2)$, $r = |S|/D$. A state outside the admissible cone
(Wu 2017), $\tau/D + 1 - \sqrt{1 + r^2} \le 0$, is given a negative pressure so it fails visibly.
The closure enters only through its pressure and sound speed, so the same iteration serves
Taub-Mathews. On a curved spacetime the state is undensitized, $\tau$ is recovered from the Killing
energy, $\tau = (\hat e + (1 - \alpha)D + \beta^iS_i)/\alpha$, and the same iteration runs with the
metric.

**RMHD.** With $q = \tau/D$, $r_i = S_i/D$, and $h^i = B^i/\sqrt D$, the recovery solves for one scalar
$\mu$. An upper bracket $\mu_+$ is found first (the root of eq. 49 of the paper, on $[0, 1]$,
tolerance $10^{-12}$, at most 54 iterations). The master equation is then solved on $[0, \mu_+]$ by
false position with Illinois damping to $10^{-12}$, at most 100 iterations. The method is guaranteed
to bracket the root for any admissible state, which is why it is used. The pressure uses the gamma
law.

## The governing equations in code

| What | Where |
|---|---|
| The `Regime` trait: conversions, flux, speeds | `symbi-hydro/src/regime.rs` |
| Each regime | `symbi-hydro/src/{newtonian, isothermal, newtonian_mhd, isothermal_mhd, rhd, rmhd}.rs` |
| GR regimes | `symbi-hydro/src/rhd/gr.rs`, `symbi-hydro/src/rmhd/gr.rs` |
| Closures | `symbi-hydro/src/eos.rs` |
| Recovery | `symbi-hydro/src/rhd/cons.rs`, `symbi-hydro/src/rmhd/cons.rs`, `symbi-hydro/src/recovery.rs` |
| Metrics and charts | `symbi-geometry/src/metric.rs`, `symbi-geometry/src/metric/` |
| Covariant sources | `symbi-geometry/src/grhd_source.rs` |
| Flat geometric sources | `symbi-discretize/src/gv/sources.rs` |
| Cell geometry | `symbi-discretize/src/gv/geometry/` |
| Excision | `symbi-ib/src/excise.rs`, `symbi-discretize/src/gv_excise.rs` |
