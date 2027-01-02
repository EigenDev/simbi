# Numerical methods

## Riemann solvers

- `HLLE` uses a two-wave fan and a branch-free closed form that vectorizes well.
- `HLLC` adds a contact wave to HLL following [Toro, Spruce & Speares
  (1994)](https://doi.org/10.1007/BF01414629). Toro's adaptive pressure estimate is evaluated only in cells
  that need the shock estimate. The MHD regimes use HLLC fluxes with HLL edge EMFs. The isothermal
  regimes use `HLLE`, since their wave structure has no thermal contact.
- `HLLC_PLUS` implements the corrections from [Chen et al. (2020)](https://doi.org/10.1137/18M119032X).
  The corrections act on the normal and transverse velocity jumps without changing the signal
  speeds, contact speed, or star states. They depend on the local flow, vanish at the sonic point,
  and do not require a reference Mach number.
  - The **normal** correction reduces excessive dissipation at low Mach number. In the unmodified
    scheme, this term scales with the sound speed and produces `O(Ma)` pressure fluctuations rather
    than the `O(Ma^2)` behavior of the continuous Euler equations. [Guillard & Viozat
    (1999)](https://doi.org/10.1016/S0045-7930%2898%2900017-6) gives the asymptotic analysis, and
    [Chen et al. (2022)](https://doi.org/10.1016/j.jcp.2022.111027) presents the correction in a
    form that applies to several Godunov fluxes.
  - The **transverse** correction adds shear dissipation near grid-aligned shocks to suppress the
    carbuncle instability. It is activated by a characteristic-speed reversal between neighboring
    cells, which distinguishes a shock from a steep hydrostatic pressure gradient.

  Newtonian hydrodynamics uses both corrections. RHD uses the transverse correction with the
  relativistic enthalpy density `rho h W^2 = e + p` in place of mass density. For stratified
  problems, use `HLLC_PLUS` with `wb_reconstruction`; otherwise the reduced low-Mach dissipation
  allows the hydrostatic truncation residual to produce a non-convergent entropy deficit.
- `HLLD` uses [Miyoshi & Kusano (2005)](https://doi.org/10.1016/j.jcp.2005.02.017) for Newtonian
  MHD, [Mignone (2007)](https://doi.org/10.1016/j.jcp.2006.12.031) for isothermal MHD, and
  [Mignone, Ugliano & Bodo (2009)](https://doi.org/10.1111/j.1365-2966.2008.14221.x) for RMHD.

## Well-balanced reconstruction


With `wb_reconstruction=True`, the scheme reconstructs each cell's departure from its local
hydrostatic equilibrium ([Käppeli & Mishra 2016](https://doi.org/10.1051/0004-6361/201527815)),
including equilibria with arbitrary entropy stratification,
and writes the gravity source as an equilibrium-pressure difference at the cell faces.

Use `HLLC` to hold a stratified column initialized in this discrete equilibrium. It resolves
the stationary contact between equal-pressure states of different densities. `HLLE` can move
mass across that face even when the pressure force balances gravity. In a sealed column this
redistributes mass and can lower the local entropy. First-order flux correction uses balanced
`HLLE` on the faces it recomputes, including in an `HLLC` or `HLLC_PLUS` run.

This is available for Newtonian gamma-law hydrodynamics on Cartesian, cylindrical, and spherical
grids with `HLLE`, `HLLC`, or `HLLC_PLUS`. It requires an immersed gravitating body. On curvilinear
grids, the area-weighted pressure difference balances the geometric pressure source and flux
divergence. The extra work is about 1.4x in the flux stage and less over a complete step.

## Grid spacing

- `LINEAR`, uniform spacing
- `LOG`, log spacing, handy for spherical setups
- `GEOMETRIC`, a graded mesh in which each cell is a fixed ratio larger than the previous one. This
  concentrates resolution near one or both boundaries. Set the
  growth per axis with `x1_spacing_ratio` / `x2_spacing_ratio` / `x3_spacing_ratio` (and pick the
  spacing itself with `x1_spacing` and friends); see `geometric_boundaries.py` for the shape of it.

## Boundary conditions

- `PERIODIC`, wrap around
- `REFLECTING`, mirror symmetry: a wall, where the normal velocity and field mirror and every tangential component copies
- `AXIS`, the polar axis of a spherical grid (theta = 0 or theta = pi) or the R = 0 line of a cylindrical grid: crossing it is a half-turn, so the normal component mirrors, the remaining in-plane component and the scalars continue, and the azimuthal component mirrors when stored as a physical component (Newtonian and flat relativistic runs) and continues when stored as a contravariant coordinate component (curved-spacetime runs). In 2.5D the azimuth is out of plane and the fill is the mirror. With the azimuth gridded (3D spherical (r, theta, phi), cylindrical (R, phi, z)) the fill also rotates its source half a period along phi, which needs a periodic, uniformly spaced azimuth spanning 2 pi with an even cell count. With the azimuth cut across GPUs, the schedule carries antipodal legs that fill each tile's polar band from the tiles half a period away, uneven cuts included.
- `OUTFLOW`, zero gradient
- `DYNAMIC`, user-defined expressions

There are also two dataclass boundaries you can drop into the per-face list alongside those:
`Neumann` (prescribed gradient) and `Robin` (mixed `a*U + b*dU/dn = c`), per primitive variable.

## Time integration

- `RK1`, forward Euler (`EULER` also parses, as an alias)
- `RK2`, second-order SSP Runge-Kutta ([Shu 1988](https://doi.org/10.1137/0909073)); refinement
  levels use Berger-Colella subcycling
- `RK3`, third-order SSP Runge-Kutta ([Shu 1988](https://doi.org/10.1137/0909073))

For ordinary RK3 with constrained transport, use a flat, uniformly spaced 2D or 3D Cartesian
grid on the CPU. The relativistic solver also needs the energy transport described below.
To pair RK3 with PLM, specify `--timestepping rk3 --reconstruction plm`. The shortcut
`--order 3` selects PPM along with RK3.

## Constrained transport (MHD)

- `CONTACT`, the edge-EMF construction of [Gardiner & Stone
  (2005)](https://doi.org/10.1016/j.jcp.2004.11.016) (default)
- `UCT`, the upwind constrained-transport method of [Mignone & Del Zanna
  (2021)](https://doi.org/10.1016/j.jcp.2020.109748)

Both methods preserve the initial discrete divergence to roundoff. Start with a divergence-free
face field. The curl update preserves an initial divergence error, too.

On the CPU, the relativistic magnetic blast uses the CT electric field for both induction
and electromagnetic energy transport. At each stage, the solver combines the electric fields
along the face edges with the magnetic field sampled by the Riemann solver. A first-order
correction rebuilds the energy flux from the selected faces and edges.

SIMBI selects this [Poynting flux](foundations/constrained-transport.md#energy-transport-through-the-edge-field)
for eligible RMHD runs with Euler, RK2, or RK3. The same selection applies on one CPU grid,
host tiles, and launched CPU workers, including fixed refinement. It supports single and double
precision. RK3 requires this flux in RMHD. Euler and RK2 use the Riemann energy flux outside
the selection, including on GPUs.

## Coupled RK3

For a periodic RMHD problem, you can request a joint prediction of the gas, face fields, and
edge work over a timestep. Set `timestepping="rk3"` and `coupled_rk3=True` in Python, or pass
`--timestepping rk3 --coupled-rk3`. Selecting RK3 alone uses the ordinary stage driver.

The [coupled predictor](foundations/constrained-transport.md#coupled-prediction) uses HLLE,
PLM with `plm_theta=1.5`, and contact CT on a square 2D grid. It evolves all three components
of velocity and magnetic field. Both CPU and GPU implementations use Poynting transport.
For a partitioned problem, use [`simbi launch`](parallel.md#multi-process-runs).

Check the `coupled_rk3` and `poynting_energy_flux` attributes in `metadata` before restarting.
A restart must preserve both choices. A missing flag reads as false.

## A few extras

- `reconstruction` picks `PCM`, `PLM`, or [PPM from Colella & Woodward
  (1984)](https://doi.org/10.1016/0021-9991(84)90143-8). The shorthand `--order 1/2/3` pairs each one with
  its corresponding time integrator: PCM+RK1, PLM+RK2, or PPM+RK3. PPM includes a
  convergence-gated flattener for spurious entropy loss in smooth sustained compression, such as
  gravitational infall onto a sink, while retaining its formal order.
- `plm_theta`, the PLM limiter parameter (0 < theta <= 2, default 1.5; theta = 2 is the sharpest). `limiter` picks `MINMOD` or `VAN_LEER` (van Leer is the smooth harmonic one and ignores `plm_theta`); `Limiter` lives at `simbi.types.input`
- First-order flux correction (FOFC): if a high-order update drives a cell unphysical, that cell is redone at first order, and the run reports how often that happened — per window while it runs, and again in the exit summary
- Prolongation at refinement boundaries runs one order above the interior reconstruction, which preserves the scheme's accuracy across level edges

## Non-ideal transport

Two dissipative terms sit on top of the ideal solvers, both off by default (coefficient zero):

- `viscosity` — a Navier-Stokes shear viscosity. Give it a constant, or set `viscosity_alpha` for the alpha-disk law (nu ~ alpha c_s H) in accretion-disk setups. The coefficient is spelled `viscosity_alpha` rather than `alpha` so it cannot be confused with a problem's own quantity of that name
- `resistivity` — Ohmic resistivity for the MHD regimes; the field diffuses while constrained transport keeps div B at machine zero

---

[Previous · Regimes, spacetimes, and coordinates](physics.md)  |  [Next · Static mesh refinement](refinement.md)
