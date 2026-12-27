# symbi

The Rust interface for setting up and running a simulation. It re-exports the
core crates and provides the builder and evolution driver. A program looks
roughly like this:

    let mut sim = SimState::build(Newtonian, eos, Cartesian)
        .cells([n]).spacing([dx]).boundaries(BoundaryType::Outflow)
        .allocate()?.set_initial(|x| prim_at(x)).build();
    let sub = sim.substrate();
    evolve(&mut sim, &sub, t_final)?;

## Sharing an edge in constrained transport

Can two tiles each preserve magnetic divergence and still disagree
about the flux on their common face? Yes. Give their copies of an
edge different electric fields. Each tile still sees a closed loop.

Here is Faraday's law on one face pointing along positive z. Supply
the electric line integral over the stage for each edge. The face
sets the direction in which to walk its boundary.

```rust
use symbi::constrained_transport::{Axis::{X, Y, Z}, EdgeIntegral, Face, Flux, advance};

let face = Face { normal: Z, at: [0; 3] };
let next = advance(face, Flux(10.0_f64), |edge| {
    EdgeIntegral(match edge.along {
        X => [1., 4.][edge.at[1]], // south, north
        Y => [2., 9.][edge.at[0]], // west, east
        Z => unreachable!(),
    })
});
assert_eq!(next, Flux(6.0));
```

Use `EdgeIntegral::midpoint(line_average, length, dt)` to include
the length and time interval once. Each incident face must read the
same integral. The [types](src/constrained_transport.rs) distinguish
that integral from magnetic flux. The executor owns the shared value
and its lifetime. A corrected edge reaches every incident face, even
when two corrections cancel on the face that triggered them.

Run `cargo run -p symbi --example constrained_transport` from `src/`.
The [example](examples/constrained_transport.rs) translates a rotating
field through a rectangular box. Reversing every edge sign preserves
net flux and sends the field the wrong way. Checking all six faces
against the translated wave catches it. The [kernel test](examples/constrained_transport/production.rs)
uses those same edge samples in SIMBI's Cartesian curl and compatible
energy transport.

## Transporting mass on a curved disk

At radius one, a missing factor of radius is invisible. At radius
eight, it can slow the azimuthal evolution of a disk by a factor of
eight. Summing the mass around the ring catches neither error.

Take a cell on the equator of a Schwarzschild black hole in ingoing
Kerr-Schild coordinates. Its radial faces are at 7 and 9. On the
azimuthal face, the coordinate current still needs the factor of
radius that comes from the metric. A densitized current includes it.

```rust
use symbi::disk::{CoordinatePhi, DensitizedPhi, Ring};

let ring = Ring { mass: 1.0_f64, inner: 7.0, outer: 9.0, angle: 0.1 };
let coordinate = CoordinatePhi(0.25);
let dense = DensitizedPhi(2.0);

assert_eq!(ring.weight(coordinate).0, dense.0);
assert_eq!(dense.0 * (ring.outer - ring.inner), 4.0);
```

SIMBI's relativistic MHD flux supplies the coordinate current here.
The relativistic gas flux supplies the densitized one. Label each
value at its producer. Rust then catches a missing or repeated
conversion at the [cell update](src/disk.rs). A wrong label on a
raw number still needs a numerical check.

Run `cargo run -p symbi --example disk` from `src/`. The
[example](examples/disk.rs) uses the existing metric, cell centroid
and vector bases. It changes the units of length and time together
and differentiates the update with respect to that change. At unit
radius, the two values agree and their derivatives part ways.

The [geometry test](examples/disk/production.rs) feeds coordinate
currents through the production face weights on uniform and graded
annuli. The example assumes a fixed grid, positive ordered radii and
subluminal velocities measured by the normal observer. It covers
mass transport and pointwise hydrostatic balance on the equator.

## Dependencies

This brings together most of the Rust workspace. `symbi-py` exposes it to Python.

## Start here

`prelude.rs` lists the main imports. `sim/` has the builder and evolution driver.
