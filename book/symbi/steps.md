# A step that can fail

A cooling time tells you how long the gas could sustain its present loss at its present energy. The law determines the loss. The numerical method determines what happens inside the step. The integrator chooses a step size.

## The first stage counts

Return to the [two boxes](laws.md). At the start of the linear run the thermal energy is 2 and the loss is 16. Try taking the entire cooling time, 1/8, in one explicit step. The predictor spends all the thermal energy. Its pressure is zero, and recovery requires positive pressure.

Checking the final RK2 formula alone would miss the problem. The second stage needs a physical state from the first stage. At the exact boundary the thermal condition is already violated.

On the Rust problem surface, the default policy records the depletion condition. In the example, `limit_thermal_steps(0.05, 100)` asks for at most five percent of the entry depletion time and sets a budget of 100 accepted steps per call to `advance_to`. It leaves the wave-speed limit in force. The fraction is a choice for this example. Accuracy still has to be checked against a solution or a convergence study.

When you inspect a run, look at the final clock, accepted steps, rejected attempts and frozen cells by stage. A step-count limit tells you where the run stopped. Compare two solutions at the same physical time.

## What survives a retry?

Follow `take_root_step_report` in `symbi-sim/src/step_transaction.rs`. The driver supplies the operation that can capture, run and restore an attempt. A distributed execution also needs agreement among the participants. If one tile discovers a failure after another has finished its local work, they must still agree on the state and clock from which to try again.

There are two useful comparisons.

1. Begin with identical fields. Force a rejection in one run. Compare its accepted state with a run that took the smaller step from the start.
2. Check the history separately. The rejected attempt belongs in the retry count. Its frozen cells must stay out of the accepted stage's count.

A step-start copy and a rollback can share storage. Their callers are different. Test the copy on its own as well as through a march. An earlier rollback copy can populate the same buffer and conceal a component missing from the ordinary RK snapshot.

```sh
cargo test --profile sci -p symbi --test problem_slice --test guard_ledger_transaction
cargo test --profile sci -p symbi --test stage_pipeline_law
```

[Previous · The computation graph](graph.md) | [Next · Execution plans](execution.md)
