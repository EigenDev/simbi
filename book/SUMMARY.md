# The SIMBI Book

# Getting started

- [What can I do with SIMBI?](overview.md)
- [Installation](installation.md)
- [Running a simulation](running.md)
- [Example configurations](examples.md)

# Setting up the physics

- [Writing your own problem](configuration.md)
- [Source terms, immersed bodies, and moving meshes](sources.md)
- [Regimes, spacetimes, and coordinates](physics.md)
- [Numerical methods](numerics.md)
- [Static mesh refinement](refinement.md)

# Running and analyzing simulations

- [Parallel runs](parallel.md)
- [Checkpoints, restarts, and the live view](checkpoints.md)
- [Profiles, tracers, and offline analysis](diagnostics.md)
- [Plots and movies](visualization.md)
- [Afterglow analysis](afterglow.md)

# Under the hood

- [SYMBI and the Rust backend](symbi.md)
  - [A gas that cools](symbi/laws.md)
  - [From cells to faces](symbi/operators.md)
  - [The computation graph](symbi/graph.md)
  - [A step that can fail](symbi/steps.md)
  - [Execution plans](symbi/execution.md)
  - [Checking an extension](symbi/verification.md)
- [Further reading on physics and numerical methods](reading.md)
- [Troubleshooting](support.md)

# The design reference

- [Coming back to SIMBI](foundations/returning.md)
- [Why Rust](foundations/why-rust.md)
- [Why a graph](foundations/why-graph.md)
- [Glossary](foundations/glossary.md)
- [The workspace](foundations/workspace.md)
- [Governing equations](foundations/equations.md)
- [The discretization](foundations/discretization.md)
- [Constrained transport](foundations/constrained-transport.md)
- [The compiler](foundations/compiler.md)
- [How a step runs](foundations/stepping.md)
- [The checkpoint format](foundations/checkpoint-format.md)
- [Verification](foundations/verification.md)
