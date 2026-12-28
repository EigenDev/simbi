# symbi-discretize

This turns the physics in `symbi-hydro` into stencil graphs. It evaluates the
generic physics code at `S = Gv`, recording the operations for `symbi-ir` to
lower and turn into code.

    symbi-hydro       physics, generic over S: Scalar
         |
         |            evaluate at S = Gv in symbi-discretize
         v
    symbi-ir          stencil graph
         |
         |            lower and generate code
         v
    CPU Rust, CUDA, HIP

All production kernels are traced here: conserved-to-primitive inversion, face
fluxes, wave speeds, Godunov updates, ghost filling, constrained-transport curls,
refinement transfer, viscous terms, and immersed-boundary penalization.

## Dependencies

Uses hydro, geometry, immersed bodies, and the IR. `symbi-aot` builds the kernel
library from these graphs.

## Start here

`gv/flux.rs` is a useful example because a face flux brings together
reconstruction, a Riemann solve, and geometry. `coords.rs` passes the chart and
spacing into the trace. `kernel_slug.rs` builds a kernel's name from its
configuration.

## Building a Godunov stage

Start with [`gv::GodunovStage`](src/gv/godunov/update.rs). The chart
and axis map tell the stage how to take a divergence. The regime supplies
the stress and determines which conserved fields to update.

Use `stage.trace(&sources)` for every combination of admitted sources
and immersed bodies. Set `n_bodies` to the number of body slots.
With no local rates, pass `&AdmittedSources::none()`. The plain
`godunov_stage_gv` convenience function builds that case with zero bodies.

Order matters. The geometric source enters the forward Euler update.
The stage then combines that result with the snapshot, adds the admitted
rates at weight `ac * dt`, and applies the body kick and drain. The
rates all read the stage input. This order keeps a fused update bitwise
equal to the separate passes.

For GRMHD replay, `weighted_geo_source` binds a per-cell weight for the
metric source alone. Independently, `mag_from_bcell` selects the cell
field for the stress when sharing inputs with the magnetic predictor.

## Connecting curved face and cell kernels

Build one [curved stage](src/gv/godunov/curved.rs) per chart. Its type
selects the flux convention and its axis map sets the sweep directions.

```rust
use symbi_discretize::{Coords, GrMhdFan, GrMhdStage, Spacetime, Spacing, rmhd_flux_gr_gv};

let disk = GrMhdStage::new(
    Coords::Cylindrical, Spacetime::SchwarzschildKS,
    &[Spacing::Uniform; 2], &[0, 1],
);
let radial = rmhd_flux_gr_gv(&disk, 0, GrMhdFan::Hlle);
let azimuthal = rmhd_flux_gr_gv(&disk, 1, GrMhdFan::Hlle);
let update = disk.trace();
let replay = disk.replay();
```

For hydro, construct `GrHydroStage` with the momentum count after the
axes. Pass it to `rhd_flux_gr_gv(&stage, direction, rusanov)`. The face
builder takes its momentum count from the stage, including any swirl
component. Swapping the hydro and MHD stages fails at compile time.
Once lowered, each program uses the existing named buffers. The
[flux test](tests/finite_volume.rs) checks their values on both sides
of that boundary.

## Following a face flux into a cell

[`FacePair`](src/finite_volume.rs) holds the low and high samples along
one axis. Both point in the direction of increasing coordinate. The
high face of one cell is the low face of its neighbor.

- For a flux per unit coordinate area, `flux.divergence(width)` gives
  the directional divergence.
- For a flux that needs a face measure, `flux.weighted(area).difference()`
  gives the net outward transfer per unit time. Sum the transfers over
  all axes and divide once by the cell volume.
- For samples that already carry the metric, load
  `WeightedFaces::new(low, high)`. Curved hydro uses the difference
  divided by the coordinate width. The weighted type can only take
  a difference, so applying another face weight fails to compile.

The [trace](src/gv/geometry/divergence.rs) loads the two faces and
accumulates the directions in grid order. The physical quantity determines
which measure applies. On a cylindrical R-z grid, mass crosses the walls
of a shell. The azimuthal magnetic field crosses the perimeter of a
meridional rectangle. [The graded mesh test](tests/finite_volume.rs)
checks both updates against the transport through the outer boundary.

## Following constrained transport

[ct_emf.rs](src/gv/ct_emf.rs) exports the builders. The
[contact](src/gv/ct_emf/contact.rs) and [UCT](src/gv/ct_emf/reconstruction.rs)
paths produce edge electric fields. [Curl](src/gv/ct_emf/curl.rs) updates
the staggered face fields. [Cell field](src/gv/ct_emf/cell_field.rs) contains
the face-to-cell interpolation and the RMHD energy transfer builder.

[CellFieldStage](src/gv/godunov/induction.rs) evolves the magnetic
components perpendicular to the grid. Call
`trace(coords, spacetime, spacing, ncomp, axes)` on the selected stage.
`Euler` reads the live field. `Rk2` averages the Euler result with the
step snapshot. `Blend` uses the gas coefficients `a0` and `ac` for the
two later SSP-RK3 stages. The axis map gives the grid dimension.

## Notes

Kernel names encode their configuration. If you add a configuration option that
changes the name, update both generation and runtime dispatch. Otherwise, a run
can ask for a kernel that wasn't built. CI checks kernel coverage.

Grid spacing is a runtime property. The runtime `map_kind_d` determines the map;
the build-time `spacing` doesn't select it.

For refactors that should preserve behavior, compare generated kernels before and
after as well as running the tests.
