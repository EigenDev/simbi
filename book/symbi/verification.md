# Checking an extension

Suppose the linear cooling law already works and you want pressure-squared cooling. I would start with the two boxes in [A gas that cools](laws.md). They tell me what I expect the second law to change, and what it should leave alone.

## Work from the public call inward

1. State the law and the units of its coefficient. In this example the coefficient times pressure squared has units of energy per volume per time.
2. Write a small example using the intended public call. Start both boxes at the same pressure and compare them at one cooling time.
3. Declare the permitted reads, the bound parameters and the conserved quantity receiving the contribution. Check negative and nonfinite coefficients at admission.
4. Trace the loss and use it to compute the thermal depletion rate. For a pressure-squared loss the fractional rate follows the local pressure. Test two cells with different pressures so a calculation that always reads the first cell fails.
5. Check the unconstrained update at several step sizes. Test the step limit separately on a run with strong cooling. Check the pressure, velocity, rejected attempts and freezes.

For the implemented example, follow `Source::PressureSquaredCooling` from `symbi/src/problem.rs` and run the translating-line test.

```sh
cargo test --profile sci -p symbi --test problem_slice \
    pressure_squared_cooling_decays_the_pressure_of_a_translating_line_at_second_order
```

## Make each check earn its keep

| If this went wrong | What would reveal it? |
|---|---|
| The energy source has the wrong sign | Pressure rises on the uniform line. |
| The law cools kinetic energy too | The translating line misses the pressure solution. |
| The step spends exactly the thermal energy available | The first predictor reaches zero pressure. |
| A face changes donor during correction | The measured dye flux disagrees with the new signed mass flux times its donor concentration. |
| A cache entry ignores the launch origin | Move the lower corner while preserving the shape and inspect the selected plan. |
| A worker silently uses separate kernels | The field comparison passes but the dispatch count stays high. |

For a new operator, choose a failure that would leave a plausible answer. Demonstrate that your test catches it. A conservation test and a decomposition comparison answer different questions. Keep both when both are relevant.

[Previous · Execution plans](execution.md) | [Next · Further reading](../reading.md)
