# Regimes, spacetimes, and coordinates

## Regimes

| Regime | Description | Use cases |
|--------|-------------|-----------|
| `NEWTONIAN` | Classical hydrodynamics | Stellar winds, ISM dynamics, classical turbulence |
| `ISOTHERMAL` | Classical hydro with a fixed (optionally position-dependent) sound speed | Disks, locally-isothermal setups |
| `RHD` | Relativistic hydrodynamics | Gamma-ray bursts, relativistic shocks, stellar explosions |
| `NMHD` | Newtonian magnetohydrodynamics | Classical MHD turbulence, blast waves |
| `IMHD` | Isothermal MHD | Magnetized disks |
| `RMHD` | Relativistic magnetohydrodynamics | AGN jets, pulsar wind nebulae, magnetic reconnection |

The relativistic regimes also take an equation-of-state choice. `eos="synge"` uses the
[Taub–Mathews closure of Mignone, Plewa & Bodo (2005)](https://doi.org/10.1086/430905) to the
Synge relativistic perfect gas in place of the constant-gamma law. Its
effective adiabatic index varies from 5/3 in cold gas to 4/3 in hot gas, which is useful for flows
that cross the transrelativistic temperature range, such as a blast wave decelerating into the
Newtonian regime. It has no free adiabatic index.

The `Spacetime` axis sets a run's relativity: `RHD`/`RMHD` on Minkowski are special-relativistic, on a curved spacetime general-relativistic. Checkpoints and configs written under the legacy `srhd`/`srmhd` slugs still load (mapped to `rhd`/`rmhd`).

## Spacetimes

Relativity in SIMBI lives in the *spacetime*: you select it by layering a `Spacetime` under a
relativistic regime, and the geometry supplies the metric the fluid evolves on:

- `MINKOWSKI` — flat, i.e. plain special relativity
- `SCHWARZSCHILD_KS` — nonspinning Schwarzschild in horizon-penetrating
  Kerr-Schild coordinates; gas can cross r = 2M
- `KERR_KS` — spinning Kerr in horizon-penetrating Kerr-Schild coordinates

For example, GR hydrodynamics around a Kerr black hole uses the `RHD` regime with the `KERR_KS`
spacetime.

## Horizon excision

Horizon-penetrating charts (`SCHWARZSCHILD_KS` and `KERR_KS`) support excision inside a black
hole. Set `excision_radius` inside the horizon and above the metric guard at M/2 (roughly 0.7 r_+).
At each step, cells inside that radius are set to a cold vacuum floor and their conserved state is
rebuilt using the local metric. The exterior flow can cross the horizon while the computational
domain remains regular. Excision works with hydro and MHD, including spinning `KERR_KS` horizons,
GPU runs, and multi-GPU decomposition. In MHD, constrained transport continues to own the
staggered magnetic faces.

## Coordinate systems

- `CARTESIAN`, the usual x, y, z
- `SPHERICAL`, r, theta, phi
- `CYLINDRICAL` and `AXIS_CYLINDRICAL`, which both use the r-z plane in 2D; r-z is the default plane
- `PLANAR_CYLINDRICAL`, the r-phi plane

## What runs where

Feature coverage varies by chart and regime. SIMBI validates these combinations at startup:

| Feature | Where it works |
|---|---|
| `HLLC` / `HLLC_PLUS` | Newtonian hydro, RHD, and both MHD regimes (the ones carrying a contact wave). `HLLC_PLUS` is Newtonian (both corrections) + RHD (the shear half) |
| `HLLD` | the MHD regimes |
| `wb_reconstruction` | Newtonian gamma-law hydro on cartesian, cylindrical, and spherical charts with `LINEAR`, `LOG`, or geometrically graded spacing, with `HLLE`/`HLLC`/`HLLC_PLUS`; carries through refinement and needs a gravitating immersed body |
| viscosity | adiabatic and isothermal, on every chart: cartesian, cylindrical, and spherical, in 2D, 2.5D (3-component on a 2-axis grid), and 3D. Viscosity is not implemented for `RHD`; its coefficient is currently accepted but ignored |
| alpha-disk viscosity | the same charts as constant-nu viscosity, and it needs a central immersed body |
| resistivity | every MHD chart: cartesian, cylindrical, and spherical, in 2.5D (r-z, r-phi, r-theta) and 3D |
| refinement | cartesian with `LINEAR` spacing. MHD refinement is 3D cartesian only, and runs on its own — immersed bodies and mesh motion are separate paths |
| passive scalar | Newtonian and isothermal, cartesian. carries through refinement, immersed bodies, mesh motion, and multi-GPU |
| tracers | flat cartesian (refinement is fine) |
| magnetized sinks | an immersed-body drain under MHD relaxes each cell at its local Alfven rate on 3D cartesian and 2.5D x-y grids, through multi-GPU decomposition and refinement; any other chart is refused at startup |
| horizon excision | 3D cartesian, or 1D/2D spherical. 2D cartesian is unsupported because the slice represents a black string and the staircased excision circle seeds a growing m = 4 mode |

For a GR run you'll also want `schwarzschild_mass` and, on Kerr, `kerr_spin` (with `|a| <= M`).
`excision_radius` comes from your own subclass — declare it there, and keep it between `M/2`
and `r_+`.

---

[Previous · Source terms, immersed bodies, and moving meshes](sources.md)  |  [Next · Numerical methods](numerics.md)
