# symbi-py

The Python extension module. It reads the frontend's configuration dictionary,
collects the initial-condition generator into a typed buffer, releases the Python
interpreter lock, and starts the run with the selected regime, dimension,
geometry, and equation of state.

`symbi_sim::checkpoint` writes checkpoints in the layout expected by the Python
reader, so results can be loaded with `simbi.reader` and plotted with `simbi.viz`.

## Dependencies

Uses `symbi` and several other crates directly for configuration and
post-processing.

## Start here

[lib.rs](src/lib.rs) registers the extension and exposes the Python entry points.
To follow a configuration field, start with [parse.rs](src/parse.rs) and then
choose the check that owns the decision.

| Question | Module |
| --- | --- |
| Which checks do validation and execution share? | [validation](src/validation.rs) |
| Which mesh and velocity layouts are valid? | [mesh checks](src/mesh_checks.rs), [row layout](src/row_layout.rs) |
| Can this operator run with this driver and field precision? | [run checks](src/run_checks.rs), [precision](src/precision.rs) |
| How do workers agree on seed values? | [seed agreement](src/seed_agreement.rs), [initial data](src/initial_data.rs) |
| Where does a launched worker start? | [launch](src/launch.rs), [launch checks](src/launch_checks.rs), [device scope](src/device_scope.rs) |

## Notes

Validate configuration here, before it reaches the solver. A misread field can
change the physics without causing a runtime error. Add validation when exposing
a new option.

Retired option names raise an explanatory error. Silently ignoring one could
leave a run using a default solver the user didn't ask for.
