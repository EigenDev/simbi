# The discretization

SIMBI is a Godunov-type finite-volume code. Cell averages are updated by the fluxes through their
faces. Each face flux comes from an approximate Riemann solver applied to states reconstructed from
neighboring cell averages. The stages are combined by a strong-stability-preserving Runge-Kutta
scheme. A cell whose high-order update leaves the physical state space is redone at first order.
This chapter states each piece as the code implements it.

The physics is written once over a generic scalar `S` in `symbi-hydro` and traced into kernels by
`symbi-discretize`. Because generic code cannot branch on a value, conditionals are selects that
evaluate both arms, or lazy `cond` regions that evaluate only the taken arm. Every arm of a select
must stay finite even when it is discarded, which explains the many guarded denominators in the
solvers.

## The stage update

A step of size $\Delta t$ runs $s$ stages. Stage $i$ forms

$$U^{(i)} = a_{0,i}\,U^n + a_{c,i}\left[U^{(i-1)} - \Delta t\,\mathcal D\big(F(U^{(i-1)})\big) +
\Delta t\,S\big(U^{(i-1)}\big)\right],$$

where $U^n$ is the state at the start of the step and $\mathcal D$ the discrete divergence. The
coefficients $(a_0, a_c)$ are the Shu-Osher form of each scheme, with $a_0 + a_c = 1$ on every row:

| `timestepping` | Rows $(a_0, a_c)$ | Stage clocks (units of $\Delta t$) |
|---|---|---|
| `RK1` (forward Euler) | $(0, 1)$ | 0 |
| `RK2` (SSP, default) | $(0, 1),\ (\tfrac12, \tfrac12)$ | 0, 1 |
| `RK3` (SSP, Shu & Osher 1988) | $(0, 1),\ (\tfrac34, \tfrac14),\ (\tfrac13, \tfrac23)$ | 0, 1, $\tfrac12$ |

Constrained transport advances the faces with the same [stage weights](constrained-transport.md#stage-weights).
Ordinary RK3 with CT runs on flat Cartesian CPU grids in 2D and 3D. The
[coupled RMHD predictor](constrained-transport.md#coupled-prediction) has its own CPU and GPU paths.

Each stage is a convex combination of forward-Euler steps, so any property a forward-Euler step
preserves under the CFL limit (positivity, a maximum principle) the whole scheme preserves. One
Godunov kernel serves every scheme, with $a_0$ and $a_c$ as runtime scalars. The stage clock
advances as $t_{\rm out} = a_c(t_{\rm in} + 1)$ in units of $\Delta t$.

Two derived quantities recur. The weight with which stage $i$'s flux reaches the accepted step is

$$w_i = a_{c,i}\prod_{k > i} a_{c,k},$$

which for RK3 gives $\tfrac16, \tfrac16, \tfrac23$ and always sums to 1. Flux registers in refinement and
the boundary-flux ledgers use it. Second, a scheme with more than one stage needs the snapshot
$U^n$; forward Euler skips the copy.

User and body sources enter after the combination as $a_c\,\Delta t\,S_s$. A kernel with the source
fused in is bit-identical to the plain update followed by a separate source pass.

On a moving (homologous) mesh with scale factor $a(t)$, the face velocity is
$v_{\rm face} = \dot a\,x_{\rm face}$ plus any translation. Solvers return $F - v_{\rm face}U$, and the update adds the
dilution $-\Delta t\,n_{\rm dim}(\dot a/a)\,U$. In spherical geometry,
$\nabla\cdot(\rho v_{\rm face}) = 3H\rho$ cancels the dilution exactly.

### The divergence

| Case | $\mathcal D(F)$ |
|---|---|
| Cartesian, uniform | $\sum_d (F_{d,\rm hi} - F_{d,\rm lo})/\Delta x_d$ |
| Curvilinear (flat), and GR MHD | $V^{-1}\sum_d\left(A_{d,\rm hi}F_{d,\rm hi} - A_{d,\rm lo}F_{d,\rm lo}\right)$ |
| GR hydrodynamics (densitized) | $\sum_d (F_{\rm hi} - F_{\rm lo})/\Delta x^d$ in coordinates |

Areas and volumes are the exact integrals listed in [Governing
equations](equations.md#cells-faces-and-volumes). On the undensitized GR path, the divergence
and the sources are multiplied by the cell lapse.

## Reconstruction

Reconstruction turns cell averages into the left and right states at each face. It acts on
**primitive** variables, component by component, in storage order: $(\rho, v_k, p)$ for gas, and
$(\rho, \mathbf v, p, B_t)$ for MHD. The normal magnetic field at a face is the staggered face value,
the same on both sides. The velocity is the stored one: physical components on flat charts,
contravariant $v^i$ on curved ones. Relativistic runs reconstruct the three-velocity.

The options are `reconstruction` (`PCM`, `PLM` (default), or `PPM`), `limiter` (`MINMOD` (default)
or `VAN_LEER`), and `plm_theta` (default 1.5, in $(0, 2]$). The shorthand `--order 1/2/3` pairs PCM,
PLM, and PPM with RK1, RK2, and RK3. PCM is the PLM kernel at $\theta = 0$.

Stencils are written in index space. On log and geometric axes the slope formulas use uniform
differences of the cell averages.

### PLM

With the one-sided differences $a = q_j - q_{j-1}$ and $b = q_{j+1} - q_j$, the limited slope is

$$\sigma_j = \begin{cases}\operatorname{minmod}\!\left(\theta a,\ \tfrac12(a + b),\ \theta b\right) &
\text{minmod family}\\[4pt] \dfrac{2ab}{a + b}\ \text{ if } ab > 0,\ \text{ else } 0 & \text{van Leer}
\end{cases}$$

and the face states are $q_L = q_{j-1} + \tfrac12\sigma_{j-1}$ and $q_R = q_j - \tfrac12\sigma_j$. In the
minmod family, $\theta = 0$ is first order, $\theta = 1$ is minmod, and $\theta = 2$ is the
monotonized central limiter. The value of $\theta$ is a runtime scalar. The CPU kernel is compiled
twice, once for each branch of the $\theta < 0$ test (van Leer is encoded as $\theta < 0$), and
dispatches once per call.

### PPM

The evolution PPM is the parabola of Colella & Woodward (1984) with the extremum-preserving
limiter of Colella & Sekora (2008), $C = 1.25$:

1. Interface values $u_{j+1/2} = \left[7(a_j + a_{j+1}) - (a_{j-1} + a_{j+2})\right]/12$.
2. An interface value outside the range of its two cells is replaced by
   $\tfrac12(a_j + a_{j+1}) - d_{2,\lim}/6$, where $d_{2,\lim}$ is the limited second difference: the
   smallest of $|d_2|$ and $C$ times the neighboring second differences when all share a sign, and
   zero otherwise.
3. At an extremum, detected when $(u_R - a)(a - u_L) \le 0$ or $(a_{j+1} - a)(a - a_{j-1}) \le 0$,
   the parabola is scaled toward the cell average by the ratio of the limited to the raw second
   derivative instead of being flattened. Smooth extrema keep their accuracy.
4. Away from extrema, the usual Colella-Woodward overshoot correction applies:
   with $\Delta = u_R - u_L$ and $c = 6\left(a - \tfrac12(u_L + u_R)\right)$, set $u_L = 3a - 2u_R$ when
   $\Delta c > \Delta^2$, and $u_R = 3a - 2u_L$ when $\Delta c < -\Delta^2$.

The original Colella-Woodward variant, which flattens extrema, is used for coarse-fine transfer.

**Compression flattener.** In sustained smooth compression, such as gas falling onto a sink,
the dispersive error of the parabola paired with small face jumps can steadily destroy entropy.
PPM therefore has an optional flattener gated on convergence. Per cell,

$$c = \frac{\max\!\left(0,\ -\tfrac12(v_{+1} - v_{-1})\right)}{\sqrt{p/\rho}},\qquad
f = \operatorname{clamp}\!\left(\frac{c - c_{\rm onset}}{c_{\rm full} - c_{\rm onset}},\ 0,\ 1\right),$$

using the normal velocity. Each face takes the largest $f$ of the cells around it and blends its
values toward the cell average, $q \leftarrow q + (\bar q - q)f$. The onset and full thresholds
default to zero, which passes the parabola through unchanged. Gas at rest has $f = 0$, so
equilibria are unaffected.

### Well-balanced reconstruction

With `wb_reconstruction`, Newtonian gas in the potential $\phi$ of the immersed bodies reconstructs
its departure from hydrostatic equilibrium (Käppeli & Mishra 2016). Only the pressure changes. For a
face side anchored at cell $i$ (cell $-1$ for the left state, cell 0 for the right), the local
equilibrium is

$$p_{\rm eq}(x) = p_i - \int_{x_i}^{x}\rho\,d\phi,$$

with the density piecewise constant. The departures $p_k - p_{\rm eq}(x_k)$ are reconstructed by the
ordinary PLM or PPM operator, and $p_{\rm eq}$ at the face is added back. With a uniform potential the
result is bit-identical to plain reconstruction.

At rest the two reconstructed face pressures agree in discrete equilibrium. The densities can
still differ. HLLC resolves this stationary contact with zero mass flux. For wave speeds
$s_L < 0 < s_R$, HLLE gives a mass flux of

$$F_\rho = \frac{s_L s_R}{s_R-s_L}(\rho_R-\rho_L).$$

The flux points from high to low density. Even with reflecting walls and conserved total mass,
a cell that gains density at fixed pressure has a smaller $p/\rho^\gamma$. The same diffusion
can occur on faces recomputed with balanced HLLE during first-order correction.

The reconstruction fades back to the plain one where the equilibrium is not meaningful. The weight
is 1 while $\rho\,\Delta\phi/p \le 1$ across the stencil and falls to 0 at 2, so a near-vacuum column
uses plain reconstruction. Near a body surface the weight also hands over smoothly. The same
segment sums define the gravity source, the reflecting-wall ghosts, the first-order correction, and
the coarse-fine transfer.

## Riemann solvers

Every solver takes the unit normal $\hat n$ and the face velocity, so one solver serves every
direction, dimension, and chart. The options are `HLLE` (default), `HLLC`, `HLLC_PLUS`, and `HLLD`.
On a curved spacetime, gas runs use HLLE, because the star states of the contact-resolving
solvers assume a flat background; any other choice is refused with that reason.

### Signal speeds

The fan is bounded by the Davis estimate,

$$S_L = \min(\lambda^-_L, \lambda^-_R),\qquad S_R = \max(\lambda^+_L, \lambda^+_R),$$

with the per-regime speeds of [Governing equations](equations.md). For relativistic regimes the
fan is widened to contain zero. RMHD solves the full magnetosonic quartic of Mignone & Del Zanna
through a resolvent cubic, with fast paths for a fluid at rest ($v^2 < 10^{-14}$, a quadratic in
$\lambda^2$) and for a vanishing normal field (a quadratic in $\lambda$). The quartic is computed once per
cell in the wave-speed pass, and each face takes the extremes over its two cells.

### HLLE

With $b^- = \min(S_L - v_f, 0)$ and $b^+ = \max(S_R - v_f, 0)$,

$$F = \frac{b^+(F_L - v_fU_L) - b^-(F_R - v_fU_R) + b^+b^-(U_R - U_L)}{b^+ - b^-}.$$

The single branch-free form reduces to the upwind flux outside the fan and vectorizes well.
When $b^+ = b^- = 0$ it returns $F_L - v_fU_L$.

### HLLC

HLLC restores the contact wave (Toro, Spruce & Speares 1994). The pressure estimate follows Toro
§9.5.2. The linearized estimate

$$p_{\rm pvrs} = \tfrac12(p_L + p_R) - \tfrac12(u_R - u_L)\,\bar\rho\,\bar c$$

is used when $p_{\max}/p_{\min} \le 2$ and it lies between them. Otherwise the two-rarefaction
estimate (Toro eq. 9.41) or the two-shock estimate (eq. 9.42) is used. Those are lazy regions, so
smooth faces pay only for the linear estimate. The signal speeds are $S_L = u_L - c_Lq_L$ and
$S_R = u_R + c_Rq_R$, with $q_K = \sqrt{1 + \tfrac{\gamma + 1}{2\gamma}(p_*/p_K - 1)}$ when $p_* > p_K$ and
1 otherwise. The contact speed is

$$S_* = \frac{p_R - p_L + \rho_Lu_L(S_L - u_L) - \rho_Ru_R(S_R - u_R)}{\rho_L(S_L - u_L) - \rho_R(S_R -
u_R)},$$

and the star states are

$$\rho_{*K} = \rho_K\frac{S_K - u_K}{S_K - S_*},\qquad E_{*K} = \rho_{*K}\left[\frac{E_K}{\rho_K} + (S_* -
u_K)\left(S_* + \frac{p_K}{\rho_K(S_K - u_K)}\right)\right].$$

The flux is $F_K + S_K(U_{*K} - U_K) - v_fU_{*K}$ on the side containing the face.

Relativistic and magnetized variants:

- **RHD** (Mignone & Bodo 2005): the contact speed is the root of a quadratic built from the HLL
  state and flux, evaluated in the numerically stable form.
- **RMHD** (Mignone & Bodo 2006): four outcomes. The flux is upwind outside the fan, or the
  three-wave flux for a vanishing normal field, or the normal-field three-wave flux when the
  intermediate state is subluminal. Otherwise it falls back to HLL for every component.
- **NMHD**: the HLLC of Li (2005) and Gurski (2004), with the transverse field HLL-averaged and an
  HLLE fallback for an unphysical star state.

### HLLC+

`HLLC_PLUS` adds the two corrections of Chen, Lin, Li & Yan (2020) inside the subsonic fan. The
signal speeds, contact speed, and star states stay classical. With
$\chi_K = \rho_K(S_K - u_K)$:

- **Low-Mach normal correction.** With $g = \min\big(1, \max(|v_L|/c_L, |v_R|/c_R)\big)$, raised to 1
  at shocked faces,
  $$\Delta F = (g - 1)\,P_d\,(0,\ \hat n,\ S_*),\qquad P_d = \frac{\chi_L\chi_R}{\chi_R - \chi_L}(u_R - u_L).$$
  In the unmodified scheme the pressure dissipation scales with the sound speed and produces
  $O(\mathrm{Ma})$ pressure fluctuations instead of the $O(\mathrm{Ma}^2)$ of the continuous equations
  (Guillard & Viozat 1999). The correction restores the right scaling.
- **Transverse anti-carbuncle correction.** Shear dissipation is added near grid-aligned shocks,
  $$\Delta F_{\rm mom} = \frac{\chi_L\chi_R}{\chi_R - \chi_L}\cdot\frac{S_K}{S_K - S_*}\cdot s\cdot\left(1 -
  h^{g}\right)\Delta v_\perp,$$
  with $S_K$ the upwind speed. The sensor $s \in \{0, 1\}$ is 1 where a characteristic speed $u \pm a$
  changes from positive to negative between neighboring cells, which identifies a shock rather than
  a steep hydrostatic gradient. The sensor $h$ is the smallest pressure ratio $\min(p_a, p_b)/\max(p_a,
  p_b)$ across the sweep and transverse neighbors.

Newtonian hydrodynamics uses both corrections. RHD uses the transverse correction, with the
relativistic inertia $e + p$ in place of the density.

### HLLD

- **NMHD** (Miyoshi & Kusano 2005): five waves, with one normal field $B_n = \tfrac12(B_{n,L} +
  B_{n,R})$ imposed on both states. Near an Alfven resonance, where
  $\rho_K(S_K - u_K)(S_K - S_M) - B_n^2$ is small relative to its terms (tolerance $10^{-3}$), the solver
  switches to the limit with no field rotation. It falls back to HLLE when a star density or the
  star total pressure is not positive.
- **IMHD** (Mignone 2007): three states and four waves (no contact). The star density is the HLL
  average, which makes positivity reduce to $\rho > 0$.
- **RMHD** (Mignone, Ugliano & Bodo 2009): a secant iteration on the total pressure, 15 fixed steps
  that freeze once converged to $10^{-12}$. The initial guess is the total pressure of the HLL
  average state, or a low-field quadratic estimate when $B_n^2/p < 0.01$. HLLE is computed alongside
  and selected wherever the iteration fails. On a curved spacetime the flat solver runs in a local
  orthonormal frame and the result is mapped back to coordinates.

## The timestep

Each cell contributes the rate

$$\lambda = \max_d\frac{\max\left(|\lambda^-_d|, |\lambda^+_d|\right)}{h_d\,\Delta x_d},$$

with the physical cell width $h_d\Delta x_d$ read from the axis map, so graded and log meshes are
priced correctly. The timestep is $\Delta t = C/\max\lambda$ with the Courant number $C$
(`cfl_number`), default **0.1**. The axes combine by maximum. With $C = 0.1$ the sum of directional
Courant numbers stays at 0.3 in 3D, which keeps the scheme inside its linear stability region at
rest (a sum of 1 for Euler and RK2, 1.256 for RK3).

For RMHD the rate uses a cheap upper bound on the quartic instead of the quartic itself. With
$v_A^2 = b^2/(\rho h + b^2)$ and $c_f^2 = 1 - (1 - c_s^2)(1 - v_A^2)$,

$$\lambda_\pm = \frac{v_n(1 - c_f^2) \pm\sqrt{(1 - v^2)\,c_f^2}}{1 - v^2c_f^2},$$

about 25 times cheaper than the roots.

Other limits enter as separate, labeled candidates, and the smallest wins:

| Candidate | Value |
|---|---|
| viscosity | $0.1\,\Delta x_{\min}^2/\nu_{\max}$ |
| resistivity and viscosity (MHD) | added to the rate as $2D\eta/w_{\min}^2$ and $2D\nu/w_{\min}^2$ |
| body gravity | the positive root of $A\,\Delta t^2 + T\,\Delta t = C$, with $T = C/\Delta t_{\rm hydro}$ and $A = g_{\max}/w_{\min}$ |
| thermal depletion | records or limits $\Delta t$ against $1/\lambda_{\rm th}$, $\lambda_{\rm th} = \Lambda/e$ |
| user cap | `max_dt`, when positive |
| end of run | the remaining time |

The gravity candidate bounds the distance gas falls in one step. For softening length $\epsilon$,
the peak acceleration is $2M/(3\sqrt3\,\epsilon^2)$ for Plummer softening and $5\sqrt5\,M/(9\epsilon^2)$ for
compact softening.

The depletion condition is $\Delta t < 1/\lambda_{\rm th}$, strict, for every SSP table. The bound comes from the
first stage: at $\Delta t = 1/\lambda_{\rm th}$, an explicit stage spends all the thermal energy and the
recovery fails on zero pressure. By default the condition is only recorded. A run can opt in to
limiting the step to a fraction of the depletion time.

A non-finite or non-positive candidate is a failure. The first invalid candidate is reported, before
any reduction can hide it.

### Agreement and retry

Every participant in a run (the tiles of a process, the worker processes, the levels of a
hierarchy) must take the same step. Within a process, the candidates of every tile are reduced
together. Worker processes first agree that every candidate is valid, then take the minimum.
Positive IEEE doubles order like their bit patterns, so the minimum is an integer reduction over
the bits. A refinement level that subcycles $2^l$ times contributes its limit scaled by $2^l$.

An attempted step can be rejected, for example when a stage leaves a cell outside the admissible
set that correction cannot repair. A rejected attempt restores the state at the start of the step
and retries at half the timestep. The retry halts if half the step would no longer advance the
clock ($t + \Delta t$ must be finite and greater than $t$). A retry guard bounds the process:
at most 20 rejections in a step, and at most 8 consecutive steps accepted at less than 1/16 of their
candidate. [How a step runs](stepping.md#the-step-transaction) describes the transaction in full.

## First-order flux correction

FOFC is an a posteriori fallback. After a stage's high-order update and recovery:

1. A cell is **troubled** when its recovery reported it unphysical or non-finite. Cells inside an
   excision radius are excluded. The flags are filled across boundaries and cuts so a face takes one
   decision from both its cells. A stage with no troubled cell skips the rest.
2. The high-order fluxes are saved, and the state is restored to the stage input.
3. Fluxes are recomputed at first order: PCM with HLLE on flat backgrounds, the balanced HLLE when
   well-balancing is on, and Rusanov with light-cone speeds $\pm\alpha\sqrt{\gamma^{nn}} - \beta^n$ on curved
   spacetimes.
4. Fluxes are spliced face by face: first order where either adjacent cell is troubled, the saved
   high-order flux elsewhere. Every face still carries one flux, so the update stays conservative.
5. One conservative update from the spliced fluxes, with sources reapplied, and recovery again.
6. A cell that is still unphysical is **frozen** at its stage input. That is a single-cell
   conservation waiver, and the run counts it.
7. A frozen cell outside the admissible set requests a retry of the whole step. Sixteen consecutive
   substages with freezes halt the run.

GR hydrodynamics projects the state onto the admissible boundary before recovery. GR MHD scales the
geometric source to the largest fraction that keeps the state in the admissible set of Wu & Tang,
and rejects the step if that is not enough.

With constrained transport the correction also saves the high-order induction fluxes and edge
fields, recomputes the edge field at first order, splices edges the same way, restores the faces to
the stage input, and re-applies the curl. Flagged regions receive a first-order field while
$\nabla\cdot\mathbf B$ stays at machine zero.

On tiles, the stage splits at the mark. Flags cross the cuts before the correction. A tile with a
troubled neighbor across a cut runs the correction even with a clean interior, so both copies of the
shared face take the same flux.

## Viscosity

The shear stress is

$$\tau_{ij} = \rho\nu\left(\partial_iv_j + \partial_jv_i - \tfrac23\delta_{ij}\,\nabla\cdot\mathbf v\right),$$

with no bulk viscosity. It is evaluated at faces: the normal gradient across the face, transverse
gradients averaged over the two adjacent cells. The face density is the harmonic mean, so it vanishes
next to an empty cell, and the face $\nu$ is the arithmetic mean. Momentum changes by
$\Delta t\,\nabla\cdot\tau$; with an energy equation the energy changes by $\Delta t\,\nabla\cdot(\tau\cdot\mathbf v)$, so the
heating $\tau : \nabla\mathbf v$ is non-negative. Curvilinear stencils use physical components, so rigid
rotation produces no stress.

Viscosity is operator-split: one forward-Euler step over the full $\Delta t$ after the Runge-Kutta
stages. The alpha-disk law is $\nu = \alpha c_s^2/\Omega_K$ with $\Omega_K = \sqrt{GM/r^3}$ about the central
body.

Ohmic resistivity adds $\eta\mathbf J$ to the edge electric field, with $\mathbf J$ from the face fields on the
stencil adjoint to the curl, so $\nabla\times(\eta\nabla\times\mathbf B)$ is a negative-definite discrete
Laplacian.

## Refinement

Refinement is static: each level refines one box fixed at the start, with a ratio of 2, and every
level shares one absolute index space.

- **Subcycling** (Berger & Colella 1989). Level $l + 1$ takes two substeps of $\Delta t/2$ for each step
  of level $l$. Before each fine stage, the coarse-fine ghost cells are prolonged from the coarse
  state interpolated in time to that stage's clock. After the substeps, the fine state is
  restricted onto the covered coarse cells and the coarse cells next to the patch are refluxed.
- **Prolongation** runs one order above the interior reconstruction (PCM to PLM, PLM to PPM, PPM to
  a quartic). A check before every root step enforces that pairing. It acts on primitives. The
  quartic is the exact degree-4 fit to five cell averages, falling back to monotone PPM where second
  differences change sign. Staggered magnetic faces are prolonged divergence-free with the
  polynomials of Balsara (2001).
- **Restriction** averages the conserved variables of the $2^D$ children, and the coincident fine
  faces for the staggered field.
- **Flux registers** correct the coarse update at the coarse-fine interface. The register
  accumulates $-F_cA_cw$ from the coarse step and $+A_fw\sum F_f$ from the fine substeps, with the
  stage weights $w_i$ above, and applies $\pm R/V$ to the adjacent coarse cell. The composite grid
  then conserves to round-off.
- **EMF registers** do the same for the edge electric field. The mismatch between the time-integrated
  fine and coarse edge fields corrects the adjacent coarse faces, which keeps
  $\nabla\cdot\mathbf B$ at machine zero across the level jump.

## Where it lives

| Piece | Code |
|---|---|
| Shu-Osher tables | `symbi-sim/src/state/workspace.rs` (`Timestepping::stages`), `symbi-march/src/step.rs` |
| Stage update and divergence | `symbi-discretize/src/gv/godunov/update.rs`, `symbi-discretize/src/gv/geometry/divergence.rs` |
| Reconstruction | `symbi-discretize/src/reconstruction.rs`, `symbi-discretize/src/gv/flux/gas.rs` |
| Hydrostatic reconstruction | `symbi-discretize/src/gv/flux.rs`, `symbi-hydro/src/hydrostatic.rs` |
| Riemann solvers | `symbi-hydro/src/riemann/` |
| Signal speeds | `symbi-hydro/src/regime.rs`, `symbi-hydro/src/{rhd,rmhd}/wave_speeds.rs`, `symbi-hydro/src/mhd_state.rs` |
| CFL kernels and candidates | `symbi-discretize/src/gv/wavespeed.rs`, `symbi-substrate/src/regimes/substrate_kernels/dispatch/cfl.rs` |
| Timestep agreement | `symbi-march/src/timestep.rs` |
| Flux correction | `symbi-substrate/src/regimes/fofc.rs`, `symbi-substrate/src/regimes/fofc/` |
| Viscosity | `symbi-hydro/src/viscous.rs`, `symbi-discretize/src/gv_viscous.rs` |
| Refinement | `symbi-refinement/src/refinement/`, `symbi-discretize/src/gv_refinement.rs` |
