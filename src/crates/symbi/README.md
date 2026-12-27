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

## Dependencies

This brings together most of the Rust workspace. `symbi-py` exposes it to Python.

## Start here

`prelude.rs` lists the main imports. `sim/` has the builder and evolution driver.
