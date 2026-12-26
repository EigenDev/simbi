# Example configurations

You'll find the example configs under `simbi_configs/examples/`, sorted into `newtonian/`,
`srhd/`, `srmhd/`, `isothermal/`, `grhd/`, `grmhd/`, and `ibm/`. A sampler:

The `Run with` column is the slug you pass to `simbi run` (the file stem with underscores swapped
for dashes; underscores also work). The CLI finds it by name, wherever it lives.

| Example | Run with | What it is |
|---------|----------|------------|
| `newtonian/sod.py` | `sod` | Newtonian shock tube |
| `srhd/marti_muller.py` | `marti-muller` | SRHD shock tube (1D and 3D variants) |
| `newtonian/kh.py` | `kh` | Kelvin-Helmholtz instability |
| `newtonian/rt.py` | `rt` | Rayleigh-Taylor instability (with gravity) |
| `newtonian/sedov.py` | `sedov` | Sedov-Taylor explosion (spherical) |
| `newtonian/linear_wave.py` | `linear-wave` | Linear wave convergence — the benchmark behind the [throughput numbers](symbi.md#performance) |
| `srhd/thermal_bomb.py` | `thermal-bomb` | Thermal bomb (2D and 3D variants) |
| `srmhd/magnetic_blast.py` | `magnetic-blast` | MHD blast wave |
| `srmhd/magnetic_shock_tube.py` | `magnetic-shock-tube` | 1D MHD shock |
| `srmhd/rmhd_orszag_tang.py` | `rmhd-orszag-tang` | SRMHD Orszag-Tang vortex (Newtonian, isothermal, and resistive variants also ship) |
| `newtonian/field_loop.py` | `field-loop` | Advected field loop — the constrained-transport regression |
| `newtonian/quirk.py` | `quirk` | Odd-even decoupling — run it with `--solver hllc` and `hllc_plus` and diff |
| `isothermal/kepler.py` | `kepler` | Keplerian disk with a central mass |
| `newtonian/bondi.py` | `bondi` | 3D Bondi accretion onto a sink, with a sponge zone and optional refinement |
| `newtonian/refined_blast.py` | `refined-blast` | Static mesh refinement on a blast wave |
| `newtonian/traced_kh.py` | `traced-kh` | Lagrangian tracer particles riding a KH billow |
| `newtonian/dyed_kh.py` | `dyed-kh` | Passive scalar (dye) advection |
| `newtonian/viscous_shear.py` | `viscous-shear` | Navier-Stokes shear viscosity |
| `newtonian/resistive_orszag_tang.py` | `resistive-orszag-tang` | Ohmic resistivity in MHD |
| `ibm/tumbling_body.py` | `tumbling-body` | Two-way coupled rigid body: tumbles and precesses |
| `ibm/rubble_wind.py` | `rubble-wind` | Bonded rubble-pile fragments in a wind |
| `ibm/magnetized_sink.py` | `magnetized-sink` | Accreting sink with Ohmic magnetic coupling |
| `isothermal/dittmann_single_disk.py` | `dittmann-single-disk` | Torque-free sink in a disk |
| `newtonian/uniform_sphere.py` | `uniform-sphere` | Uniform sphere with homologous mesh expansion |
| `srhd/quad_shocktube.py` | `quad-shocktube` | 2D multi-region shock |
| `newtonian/ordered_sources.py` | `ordered-sources` | Ordered density, momentum, and energy source composition |
| `newtonian/rotating_sponge.py` | `rotating-sponge` | Rotating-frame forces composed with an outer sponge |
| `newtonian/tabulated_source_1d.py` | `tabulated-source-1d` | Piecewise-linear tabulated energy source |
| `newtonian/geometric_boundaries.py` | `geometric-boundaries` | Graded (geometric) mesh concentrating cells at a boundary |
| `newtonian/decomposed_tabulated_geometric.py` | `decomposed-tabulated-geometric` | Geometric mesh and tabulated source on one or several devices |
| `grhd/gr_fishbone_moncrief.py` | `gr-fishbone-moncrief` | GRHD Fishbone-Moncrief torus over nearly the full meridional domain |
| `grhd/gr_fishbone_moncrief_cartesian.py` | `gr-fishbone-moncrief-cartesian` | Pole-free 3D Cartesian Kerr-Schild torus |
| `grmhd/gr_fishbone_moncrief_mhd.py` | `gr-fishbone-moncrief-mhd` | Spinning-hole GRMHD torus with a divergence-free MRI seed field |
| `grmhd/gr_kerr_dragging.py` | `gr-kerr-dragging` | Kerr frame dragging of a weak magnetic field |

Run any of them:

```bash
uv run --no-sync simbi run sedov --mode gpu
uv run --no-sync simbi run kepler --mode cpu --resolution 128,128
```

---

[Previous · Running a simulation](running.md)  |  [Next · Writing your own problem](configuration.md)
