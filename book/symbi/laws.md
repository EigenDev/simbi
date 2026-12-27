# A gas that cools

Give two boxes of gas the same initial pressure and the same initial cooling rate. Wait one cooling time. What pressure should each box have?

I like starting here because we can do the calculation on paper and we can run the actual solver. Make the gas uniform, put it at rest and wrap the ends of the box. The flux entering any cell equals the flux leaving it. All the pressure change comes from the cooling law.

## Try it

From the repository root, run

```sh
cd src
cargo run --profile sci -p symbi --example cooling_line
```

Here is the entire [Rust example](https://github.com/EigenDev/simbi/blob/develop/src/crates/symbi/examples/cooling_line.rs).

```rust,no_run
{{#include ../../src/crates/symbi/examples/cooling_line.rs}}
```

The `Problem` describes the gas, domain, boundaries, initial condition and source. `realize` checks the inputs, allocates the fields and connects the law to the integrator. The same call to `advance_to` evolves either box.

## Predict the result

For an ideal gas with `gamma = 1.5`, the thermal energy per volume is twice the pressure. Both boxes start at unit pressure. The first loses eight times its thermal energy per unit time. The second loses sixteen times the square of its pressure per unit time.

| Law | Pressure at time t | Pressure at t = 1/8 |
|---|---|---|
| Linear | `exp(-8 t)` | 0.3678794 |
| Pressure squared | `1 / (1 + 8 t)` | 0.5000000 |

Initially both boxes lose 16 units of energy per volume per unit time. At half pressure the linear loss has fallen to 8 and the quadratic loss to 4. The quadratic box stays warmer. A test of the initial rate alone would miss a switch between the two laws.

The example prints a numerical pressure alongside each prediction. It checks all 16 cells, the final time, mass and velocity. Try halving the fraction passed to `limit_thermal_steps`. Watch the error and the step count together.

## Follow the law into the solver

Start in `src/crates/symbi/src/problem.rs`. Follow a cooling variant into `problem/cooling.rs`, then look at `problem/drains.rs`. These answer three different questions.

- Which gas quantities can the law read, and where does the contribution go?
- How does the coefficient in the problem translate into a loss of energy per volume per time?
- How much of the available thermal energy can a stage consume?

A pressure law reads pressure and its coefficient. Its loss enters the energy equation with a minus sign. Density and momentum keep their values in this example. An implementation that cools total energy can pass a test at rest. The translating lines in `symbi/tests/problem_slice.rs` carry kinetic energy as well, so they discriminate between the two choices.

[Previous · SYMBI](../symbi.md) | [Next · From cells to faces](operators.md)
