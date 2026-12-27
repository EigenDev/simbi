# symbi

The Rust interface for setting up and running a simulation. It re-exports the
core crates and provides the builder and evolution driver. A program looks
roughly like this:

    let mut sim = SimState::build(Newtonian, eos, Cartesian)
        .cells([n]).spacing([dx]).boundaries(BoundaryType::Outflow)
        .allocate()?.set_initial(|x| prim_at(x)).build();
    let sub = sim.substrate();
    evolve(&mut sim, &sub, t_final)?;

## Where does my equation run?

If you want to add a force or cool the gas, start with
[the gas on a line](#cooling-a-gas-on-a-line). `realize` binds your laws
once. The solver evaluates them on the gas at each Runge-Kutta stage.
That interface runs a one-dimensional Newtonian ideal gas on the CPU.

The examples below also let you work on one piece of the calculation
at a time. From `src/`, run `cargo run -p symbi --example NAME`.

| Example | Who advances the state? |
| --- | --- |
| [logistic](#growing-a-population), [two_temperature](#exchanging-heat-between-ions-and-electrons) | You supply the timestep. The local RK2 update advances a scalar or parcel. |
| [diffusion](#spreading-a-quantity-across-a-line), [reaction_diffusion](#combining-growth-and-diffusion), [conduction](#conducting-heat-along-a-field) | A host stencil reads neighboring cells. The line can store or recompute the predictor. |
| [poisson](#solving-poissons-equation-on-a-periodic-line), [self_gravity](#moving-mass-under-its-own-gravity) | A periodic solve spans all the host partitions. For gravity you supply the mass that crossed each face during the step. |

The local and stencil examples use the gas solver's RK2 coefficients.
Their callers own the clock. To keep the same tiles across many steps,
build a [periodic plan](src/periodic.rs) once.

## Running on more than one tile

Cut a periodic line in two. Solve for the potential, then diffuse that
field for one step. Both operations see the two halves as one ring.

```rust
use symbi::periodic::Plan;
use symbi::poisson::Method;

let mut left = [1., 0.];
let mut right = [-1., 0.];
let plan = Plan::for_parts(&[&left, &right])?;
let mut run = plan.local()?;
let mut tiles = [&mut left[..], &mut right[..]];
let stats = run.solve(&mut tiles, 1., 1e-10, Method::TwoScans)?;
assert_eq!(stats.residual, 0.);
assert_eq!(run.halo_exchanges(), 1);
let calls = run.collectives();
assert_eq!((calls.inclusive, calls.exclusive), (1, 1));
assert_eq!((calls.means, calls.maxima), (3, 2));
run.diffuse(&mut tiles, 1., 1., 0.25)?;
assert_eq!(run.halo_exchanges(), 3);
assert_eq!(left, [-0.3125, 0.]);
assert_eq!(right, [0.3125, 0.]);
```

The slice lengths set the cuts. SYMBI traces each operator to find the
farthest neighbor it reads. That distance sets `plan.halo_width()`.
The first reader of a field exchanges its boundary cells with adjacent
tiles. Further readers can reuse them until a write changes the field.

In this example the Poisson residual accounts for one exchange. Diffusion
reads the potential and then its predictor, adding two more. A gravity
trial keeps the potential inside the solve, so its face gradients share
the final residual's exchange. Each public call can take new input slices.
A numerical refusal leaves them intact.

The [periodic equation](src/periodic/equation.rs) describes the direct
solve as two centered integrals. The first ends at the cell's right
face and includes the cell. The second ends at its left face and excludes
it. SYMBI turns those reads into ordered prefix scans. Each scan must
succeed on every worker before the next operation reads its output.

The compatibility check needs the mean and peak magnitude of the source.
Each integral needs a mean to remove its constant offset. The final check
needs the largest absolute residual and reuses the source peak. Jacobi
uses that same peak for the whole solve, with a fresh residual maximum
for each iterate. `run.collectives()` counts these operations across calls,
including on a single host. One global operation can send many messages.

For multiple CPU processes, give each worker the same partition and
placement. Build `Plan::line` or `Plan::plane`, then open a session with
`plan.launch(&launch, deadline)`. Pass only the tiles from `run.tiles()`,
in that order, with x varying fastest. Every worker calls the same
operations in sequence and ends with `run.finish()?`. The
[three-worker test](tests/periodic_workers.rs) shows the complete setup.

* On a line, `diffuse` and `react_diffuse` can exchange the predictor
  or recompute it from two layers of neighbors. Recomputing requires at
  least two cells per tile. On a plane, `conduct` exchanges the corners
  as well as the sides.
* On the same line, `solve`, `gravity_field` and `gravity_trial` agree on
  the mean and residual across workers. Supply each cell's right-face
  mass transfer to `gravity_trial`.
* For independent cells, `ParcelPlan::advance` takes a local rate and
  an admissibility check. Give each distinct formula and check a unique
  name and pass its parameters in the coefficient array. Workers agree
  on the name, parameters and timestep before they advance any parcels.

These sessions use f64 on uniform Cartesian grids. The caller decides
when to accept a gravity trial or retry a failed step.

## Growing a population

Suppose a population grows at rate `r` until it approaches the carrying
capacity `k`. Write its rate as a function of the population `y`.

```rust
use symbi::reaction::rk2;

let (r, k) = (2.0_f64, 8.0);
let growth = |y| r * y * (1.0 - y / k);
let step = rk2(growth);

assert_eq!(step(2.0, 0.5), 3.734375);
```

`step(y, dt)` advances one scalar by the timestep you supply. For this
law, positive `k` and `0 <= r * dt <= 1` keep a population between zero
and capacity in that interval. Each law has its own timestep requirements.
To apply two simultaneous rates, use `rk2(|y| gain(y) - loss(y))`. Both
terms see the same population at each stage.

The [logistic example](examples/logistic.rs) uses the shared
[`reaction::logistic`](src/reaction.rs) function. It evaluates the
population, differentiates the step with respect to its initial value,
and compiles the step for the CPU.
`compile_cpu` traces once. Pass a new population, growth rate, capacity
and timestep on each call to the resulting function. The compiled path
uses `f64`.

Run the convergence study and its tests from `src/`.

```sh
cargo run -p symbi --example logistic
cargo test -p symbi --example logistic
```

## Spreading a quantity across a line

Put one unit of material in the first cell of a periodic line. After
one diffusion step, some of it should appear at the other end.

```rust
use symbi::stencil::{PeriodicLine, Schedule};

let mut line = PeriodicLine::new(&[1.0, 0.0, 0.0, 0.0, 0.0])?;
let (k, dx, dt) = (1.0, 1.0, 0.25);
line.diffuse(k, dx, dt, Schedule::Fused)?;
assert_eq!(line.values(), [0.6875, 0.125, 0.03125, 0.03125, 0.125]);
```

The line holds at least two cells and reuses its storage on every
step. For constant diffusion, `diffuse` checks that `k` is nonnegative,
`dx` and `dt` are positive, all three are finite and
`k dt / dx^2 <= 1/2`. Right at the limit, alternating high and low
values survive a full RK2 step. Choose a smaller step to damp that wave.

To write your own transport law, give the flux through one face.
Positive flux moves material to the right. This is the law inside
[`diffusion`](src/stencil.rs).

```rust
use symbi::stencil::flux_difference;

let flux = |left, right| -k * ((right - left) / dx);
let rate = flux_difference(dx, flux);
line.step(rate, dt, Schedule::Staged)?;
```

`flux_difference` subtracts the outgoing flux from the incoming flux
and divides by the cell width. For a custom rate you choose a stable
timestep. Keep the rate pure, since the schedule determines how often
each cell is evaluated.

| RK2 schedule | Values needed on each side | Where predictions live |
| --- | --- | --- |
| `Staged` | One initial value, then one prediction | A shared scratch buffer |
| `Fused` | Two initial values | Recomputed locally for each output |

The [diffusion example](examples/diffusion.rs) checks both schedules
at every step and compares a wave with the discrete and continuum
solutions. Run `cargo run -p symbi --example diffusion` from `src/`.

## Combining growth and diffusion

Can a population grow in a cell that started empty? Put one unit in
the cell to its left. Add the two rates and take one step.

```rust
use symbi::reaction::logistic;
use symbi::stencil::{diffusion, rk2_stencil};

let grow = logistic(2.0_f64, 2.0);
let spread = diffusion(1.0, 1.0);
let rate = |cells: [f64; 3]| grow(cells[1]) + spread(cells);
let step = rk2_stencil(rate, 0.125);

assert_eq!(step([0.0, 1.0, 0.0, 0.0, 0.0]), 119.0 / 1024.0);
```

Diffusion brings `1/8` into the center cell during prediction. Both
rates read that prediction, so growth contributes during correction.
Running a full growth step followed by a diffusion step would miss it.

The [traveling front example](examples/reaction_diffusion.rs) checks
`dt * (r + 2 * D / dx^2) <= 1` before stepping. For nonnegative growth
rate `r` and diffusivity `D`, positive capacity and spacing, this keeps
the population between zero and capacity if it starts there. The
application checks the combined bound. `PeriodicLine::step` takes a
custom rate and a timestep you supply.

Run `cargo run -p symbi --example reaction_diffusion` from `src/` to
compare the computed front with its exact profile at four resolutions.

## Conducting heat along a field

Can heat flow between two cells at the same temperature? Give the
material a preferred direction and try a face with identical columns
on either side. Temperature increases from south to north.

```rust
use symbi::stencil::{Conduction, face_gradient};

let heat = Conduction::new(6.0, 1.0, [3.0, 4.0])?;
let column = [1.0, 2.25, 3.5];
let gradient = face_gradient([0.5, 0.25], column, column);

assert_eq!(gradient, [0.0, 5.0]);
assert_eq!(heat.flux(gradient), [-12.0, -21.0]);
```

The conductivities are 6 along the field and 1 across it. The field
points northeast, so the northward gradient sends 12 units of heat
per unit area per unit time to the left. Reversing the field gives
the same flux.

Advance a periodic temperature field with unit heat capacity per unit
volume. Supply the shape and cell widths in x, y order. The x index
varies fastest in memory.

```rust
use symbi::stencil::PeriodicPlane;

let mut plane = PeriodicPlane::new([3, 2], &[1.0, 2.0, 3.0, 4.0, 3.0, 2.0])?;
let spacing = [0.5, 0.25];
let dt = 0.5 * heat.timestep_limit(spacing)?;
plane.conduct(heat, spacing, dt)?;
```

To supply a different flux law, pass a function of the temperature
gradient to [`transport_2d`](src/stencil.rs). Both its input and
output use x, y order. The stencil handles face orientation and the
signed difference. Choose a stable step for the new law.

```rust
use symbi::stencil::transport_2d;

let flux = |[gx, gy]: [f64; 2]| [-2.0 * gx, -0.5 * gy];
let rate = transport_2d(spacing, flux);
plane.step(rate, dt)?;
```

The centered stencil conserves the periodic sum. Its stability limit
allows **negative temperatures near sharp gradients**. Use it for
smooth fields where that limitation is acceptable. The
[conduction example](examples/conduction.rs) checks the undershoot
beside a hot spot and compares the decay of two oblique waves.
Run `cargo run -p symbi --example conduction` from `src/`.

## Exchanging heat between ions and electrons

An electron gains energy from the ions and loses some to radiation.
How much energy leaves the gas?

Take a parcel at rest and hold its volume fixed. The thermal energy
density already includes the electrons, so the ions get the difference
`total - electrons`. Track the energy that escapes in a separate field.

```rust
use symbi::reaction::try_rk2;
use symbi::reaction::two_temperature::{Budget, Thermal, rates};

let entry = Budget {
    gas: Thermal { total: 12.0, electrons: 1.0 },
    escaped: 0.0,
};

let (ce, ci, conductance) = (1.0, 3.0, 0.75);
let cooling_time = 1.0;
let loss = |electrons| electrons / cooling_time;
let step = try_rk2(rates(ce, ci, conductance, loss), Budget::admissible);
let next = step(entry, 0.5).unwrap();

assert_eq!(next.gas.electrons, 1.21875);
assert_eq!(next.gas.ions(), 10.15625);
assert_eq!(next.escaped, 0.625);
assert_eq!(next.gas.total + next.escaped, entry.gas.total);
```

The ions gave up 0.84375. The electrons kept 0.21875 and radiated
0.625. Only the radiation reduced the gas total. The [law](src/reaction/two_temperature.rs)
computes the two powers once per stage. The parcel specifies which
fields each transfer changes. The same RK2 integrator advances a
single population or the whole parcel.

Supply positive heat capacities per volume, nonnegative conductance
and a nonnegative loss law. The host function `try_rk2` checks the
timestep and applies the supplied state predicate at entry, after
prediction and at the endpoint. If the predictor fails, the trial
ends before the loss law sees that state. Keep the rate free of side
effects. Commit the returned budgets only after all cells accept the
interval.

Run `cargo run -p symbi --example two_temperature` from `src/`. The
[example](examples/two_temperature.rs) compares the solution with an
exact cooling curve, retries a rejected step and restores the three
columns from memory with a different partition boundary. It covers
local energy exchange at fixed volume. Transport and compression are
separate problems.

## Solving Poisson's equation on a periodic line

Suppose you own five cells. The source is zero in all five. Can you
set the field to zero and go home?

```rust
use symbi::poisson::{Method, periodic_parts};

let left = [0.0; 5];
let mut right = [0.0; 11];
right[0] = 1.0;
right[8] = -1.0;

let result = periodic_parts(&[&left, &right], 1.0, 1e-10, Method::TwoScans)?;
assert_eq!(result.field[0], [0.5, 0.0, -0.5, -1.0, -1.5]);
assert_eq!(result.residual, 0.0);
```

Zero source gives you a constant slope. The rest of the line sets
that slope to `-0.5`. Applying the Laplacian reads one neighbor on
either side. Solving for the field takes information from every part.

Use `periodic(&rhs, dx, rtol, method)` for a single slice or pass
nonempty slices in spatial order to `periodic_parts`. Both solve
`laplacian(u) = rhs` on at least three uniformly spaced cells.
The source must average to zero for a periodic solution to exist.
The solver checks this across the full line, then fixes the additive
constant by setting the mean potential to zero.

* `Method::TwoScans` integrates the source to face slopes and the
  slopes to cell values. A tree of partial sums supplies each
  partition with the contribution from all preceding cells.
* `Method::DampedJacobi { max_sweeps }` relaxes from zero. Each
  sweep reads the neighboring endpoints of the same iterate.
  The slowest waves take more sweeps as the grid gets finer.

Both methods return a field only when the largest absolute residual
is at most `rtol` times the largest absolute source. A failed solve
returns a reason, including the achieved residual if the budget ran
out. The [solver](src/periodic/solve.rs) exchanges tile totals for the
scans and neighboring cells for Jacobi. The [cell residual](src/poisson.rs)
uses the same scalar arithmetic as diffusion.

Run `cargo run -p symbi --example poisson` from `src/` to compare
both methods against the discrete and continuum solutions of a
cosine on a ring.

## Moving mass under its own gravity

Four cells each contain two units of mass. Move one unit across the
periodic join from the last cell into the first. How much work did
gravity do? The initial field gives zero. The final field gives 3/4.
The change in binding energy calls for 3/8.

```rust
use symbi::poisson::Method;
use symbi::self_gravity::{CrossedMass, PeriodicGravity};

let gravity = PeriodicGravity {
    dx: 1.0,
    four_pi_g: 1.0,
    method: Method::TwoScans,
    rtol: 1e-10,
};

let density = [2.0; 4];
let crossed = [0.0, 0.0, 0.0, 1.0].map(CrossedMass);
let trial = gravity.couple(&density, &crossed, 1.0)?;

assert_eq!(trial.density, [3.0, 2.0, 2.0, 1.0]);
assert_eq!(trial.midpoint.right[3], 3.0 / 8.0);
assert_eq!(trial.deposits[3].work, 3.0 / 16.0);
assert_eq!(trial.deposits[0].work, 3.0 / 16.0);
```

Each cell owns its right face. Give it the signed mass per area that
actually crossed that face during the step. Positive means toward
increasing x. For a constant flux, write `CrossedMass(dt * flux)`.
For several stages, supply the weighted integral of the accepted fluxes.

That one crossing changes density and pays for gravitational work.
The [coupling](src/self_gravity.rs) solves Poisson's equation once for
the density contrast averaged over the two endpoints. Linearity gives
the average of the endpoint fields. Each cell receives half the work
on each adjacent face. The impulse uses the interval length, and the
work already includes it through the crossing.

On a partitioned line, pass matching slices in spatial order to
`gravity.couple_parts(&densities, &crossings, dt)`. One global mean and
one residual check cover all parts. A failure leaves the inputs intact.
Keep the trial density, impulse and work together when accepting a step.

Run `cargo run -p symbi --example self_gravity` from `src/`. The
[example](examples/self_gravity.rs) checks the force on a cosine and
lets gravity drive a linear pressureless perturbation from rest.
The work balances the change in binding energy to roundoff. The
kinetic gain approaches that work at second order in time. This is a
standalone periodic line on the CPU. The gas solver still supplies
its own transport and time integration.

## What crosses a face?

Put a stationary gas on either side of a face. Give both sides the
same pressure and different densities. How much mass crosses the face?
The physical answer is zero. Now ask HLLE.

```rust
use symbi::prelude::{Density, IdealGas, Newtonian, Pressure, Prim, Tensor};
use symbi::{FaceNormal, Normalized, reconstruction::plm, riemann::hlle};

let gas = IdealGas { gamma: 2.0 };
let at_rest = |rho| Prim::adiabatic(Density(rho), Tensor::new([0.0]), Pressure(6.0));
let (left, right) = plm([1.0, 2.0, 5.0, 6.0], 2.0);
let normal = Normalized::axis(0);
let flux = hlle(&Newtonian, &gas, &at_rest(left), &at_rest(right), &normal, 0.0);

assert_eq!((left, right), (3.0, 4.0));
assert_eq!([flux.den(), flux.mom()[0], flux.nrg()], [-1.0, 6.0, 0.0]);
```

The first four numbers are cell averages in order along the sweep.
PLM reconstructs the two states at the middle face. HLLE spreads the
density jump, so mass flows toward the less dense gas. Reverse the
four averages and the mass flux changes sign.

The [face test](tests/reconstructed_face.rs) runs these operators
against the serial and parallel CPU kernels. For PPM, pass six cell
averages to `symbi::reconstruction::ppm`. The face lies between the
third and fourth cells.

In MHD, both states get the same normal magnetic field from the face.
On an (R, z) grid, z is the second grid axis and the third component
of (R, phi, z). The [magnetic stress test](../symbi-discretize/tests/magnetic_face.rs)
checks that distinction with eight Riemann solver configurations.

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

## Writing a cooling law

Suppose your gas radiates energy at a rate proportional to density times
pressure. Inside `Problem::sources`, write the power lost per unit volume
per unit time.

```rust
use symbi::problem::Source;

fn two_body(coefficient: f64) -> Source {
    Source::cooling("two-body", coefficient, |gas, c| {
        let rho = gas.density();
        let p = gas.pressure();
        c * rho * p
    })
}
```

Return `vec![two_body(16.0)]` from `sources`. SYMBI subtracts that power
from total energy and uses it to calculate how fast the cell would lose
its thermal energy. Change the last line to `c * rho * (rho * p).sqrt()`
and both calculations follow the new law.

The [formula](src/problem/law.rs) can be a function or a noncapturing
closure. Rust checks that it produces a power. Start each term with the
coefficient, multiply by factors built from density, pressure, products
and square roots, and add powers with `+`. You supply the units of the
coefficient. `realize` checks that it is finite and nonnegative and
records the arithmetic once. Each stage evaluates the resulting program
on its own gas state.

## Cooling a gas on a line

How much can you tell about a cooling law from its first timestep limit?
Try two laws on the same periodic line. Both start with the same pressure
and the same fractional energy loss. The gas is uniform and at rest, so
you can check the answer without solving a transport problem.

```rust
use symbi::problem::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, Regime, Source, realize,
};

struct Line(Vec<Source>);

impl Problem for Line {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.25)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, _: Cell) -> GasState {
        GasState::at_rest(1.0, 1.0)
    }
    fn sources(&self) -> Vec<Source> {
        self.0.clone()
    }
}

fn main() {
    let linear = Source::LinearCooling { rate: 16.0 };
    let squared = Source::PressureSquaredCooling { coefficient: 64.0 };
    let gravity = Source::acceleration("gravity", -8.0, |_, g| g);

    let two_body = Source::cooling("two-body", 64.0, |gas, c| c * gas.density() * gas.pressure());
    for line in [
        Line(vec![linear]),
        Line(vec![squared]),
        Line(vec![two_body]),
        Line(vec![gravity, linear, squared]),
    ] {
        let mut gas = realize(&line).unwrap();
        gas.advance_to(1.0 / 512.0).unwrap();
        let step = gas.timesteps().last().unwrap();
        let cell = gas.state()[0];
        println!("{:?}  v = {}  p = {}", step.conditions.as_slice(), cell.velocity, cell.pressure);
    }
}
```

The first two runs report `Below(0.0625)` at step entry. They even predict the same
pressure at the first stage. At the second stage the gas has cooled, so the
two losses differ. The linear law finishes at `0.96923828125` and the
pressure-squared law at `0.9697113037109375`.

The third run matches the linear law because density stays at one.
Try `GasState::at_rest(2.0, 1.0)` in the initial state. The two-body
rate doubles and its bound drops to `0.03125`. Both pressure laws keep
their original bounds.

## One acceleration, two conserved quantities

Write the acceleration once. SYMBI traces the formula at realization and
uses it for both momentum and mechanical work. For example, a restoring
force pulls gas toward the origin, while drag opposes its motion.

```rust
use symbi::problem::Source;

fn forces(omega_squared: f64, drag_rate: f64) -> Vec<Source> {
    vec![
        Source::acceleration("harmonic", omega_squared, |flow, k| -k * flow.position()),
        Source::acceleration("drag", drag_rate, |flow, k| -k * flow.velocity()),
    ]
}
```

Return `forces(4.0, 0.5)` from `Problem::sources`. Each formula gets its
own finite, signed coefficient. The [local inputs](src/problem/law/force.rs)
are the physical cell center, velocity, density and pressure. The author
chooses the coefficient's units.

At each stage the solver adds `rho * a` to the momentum rate and
`rho * (a * v)` to the total energy rate. The corrector uses the predicted
velocity for both drag and work. This drag law transfers mechanical energy
out of the gas. A model that deposits the lost energy as heat would need
a different energy law.

## Combining gravity and cooling

The last run in the [line example](#cooling-a-gas-on-a-line) falls and
radiates. Its velocity reaches `-0.015625`.
Both cooling laws draw on the same thermal energy, so the initial loss
rate doubles and the step condition becomes `Below(0.03125)`.

Every law in `Problem::sources()` reads the same gas at each Runge-Kutta
stage. SYMBI adds the contributions in declaration order for each field.
The gravity term supplies both momentum and work. The energy update
includes the work, while the thermal limit counts only radiative losses.
Each law keeps its own coefficients, even if the same law appears twice.

This Rust interface supports a one-dimensional Newtonian ideal gas on a
Cartesian line with CPU execution in f64. The host evaluator accepts up
to 32 scalar inputs per target, counting shared fields once and each
coefficient separately. `realize` rejects a larger target before stepping.

The default records the condition. To have the integrator limit the step,
call `gas.limit_thermal_steps(fraction, max_steps)` before `advance_to`.
Choose a fraction strictly between zero and one. The step budget applies
to each call.

The [pressure laws](src/problem/cooling.rs) take a typed pressure and
return an energy loss per volume per time. The adapter applies the cooling
sign and binds the coefficient to the gas. The [timestep calculation](src/problem/drains.rs)
sums the fractional rates directly for linear cooling. With any state-dependent
law it sums the admitted cooling powers at each cell, divides
by the local thermal energy, and takes the largest result.

## Dependencies

This brings together most of the Rust workspace. `symbi-py` exposes it to Python.

## Start here

`prelude.rs` lists the main imports. `sim/` has the builder and evolution driver.
