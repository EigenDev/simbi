# What can I do with SIMBI?

SIMBI is a finite-volume code for astrophysical fluid simulations. If you want to put relativistic jets, shock tubes, stellar explosions, accretion flows, or magnetized turbulence on a grid and see what happens, this is the tool. Results from SIMBI have appeared in *The Astrophysical Journal* and *The Astrophysical Journal Letters*.

If you want to jump right in, [install SIMBI](installation.md) and pick a [problem](examples.md). If you're wondering whether you can run your particular problem, start with [what runs where](physics.md#what-runs-where).

## What you get

- Six fluid regimes in one code: Newtonian hydro, relativistic hydro (RHD), Newtonian and relativistic MHD, plus isothermal variants of both
- Spacetime as its own axis: hand the relativistic regimes a Minkowski or horizon-penetrating Kerr-Schild metric (nonspinning or Kerr) the same way you would pick a coordinate system
- GPU acceleration on NVIDIA CUDA and AMD ROCm/HIP devices, with kernels compiled on the fly for the active accelerator
- High-resolution shock capturing with HLLE, HLLC, HLLC+ (a low-Mach, shock-stable variant; see [Chen et al. 2020](https://doi.org/10.1137/18M119032X)), and HLLD Riemann solvers. First-order flux correction handles failed high-order updates and records troubled and frozen cell counts.
- Constrained-transport MHD (contact [Gardiner & Stone](https://arxiv.org/abs/0712.2634) or UCT ([Mignone & DelZanna (2021)](https://arxiv.org/abs/2004.10542)) edge EMFs) that keeps div B at machine zero by construction
- Physical transport when you want it: Navier-Stokes viscosity (constant or alpha-disk) and Ohmic resistivity, layered on top of the ideal solvers
- Immersed bodies with point-mass gravity, masked accretors for problems such as Bondi-Hoyle flow, and rigid walls built from constructive solid geometry (CSG). The surface coupling uses volume penalization in the spirit of [Angot, Bruneau & Fabrie (1999)](https://doi.org/10.1007/s002110050401). Bodies support prescribed motion or two-way coupling, including translation, rotation, gas–body energy exchange, and force, torque, and accretion diagnostics. This part of SIMBI grew out of a class I took with [Chuck Peskin](https://en.wikipedia.org/wiki/Charles_S._Peskin) as a graduate student at NYU. I loved the subject and wanted to bring some of those ideas into the code.
- Horizon excision for GR accretion: on a horizon-penetrating Kerr-Schild chart, cells inside the horizon are held at a cold vacuum floor while the exterior flow remains regular
- Block-based static mesh refinement with [Berger-Colella](https://www.sciencedirect.com/science/article/pii/0021999189900351) subcycling
- Single-node **multi-GPU domain decomposition** — use `--ngpus N` to split the domain across CUDA or HIP devices, with halo exchange, partition-independent checkpoints, and one process driving the run. See [Multi-GPU runs](parallel.md#multi-gpu-runs) for setup and usage
- In-situ binned reductions (a "census") for shell profiles, scaling laws, and other summary quantities
- Flux-based [Monte Carlo tracers from Genel et al. (2013)](https://doi.org/10.1093/mnras/stt1383) and continuous [Itô tracers from Moseley, Teyssier & Abel (2026)](https://arxiv.org/abs/2604.23041), including transport across refinement levels and multi-GPU boundaries
- Afterglow radiation transport using the synchrotron model of [Sari, Piran & Narayan (1998)](https://doi.org/10.1086/311269), so you can turn a simulation into synthetic observables
- A live terminal dashboard with pause, single-step, on-demand checkpoints, and field heatmaps; `simbi attach` provides a read-only view of a headless run from another shell
- A type-safe Python configuration system that generates its own CLI

> CUDA and HIP use kernels generated from the same definitions. Use `simbi run --ngpus N`
> for one process on a node, or [`simbi launch`](parallel.md#multi-process-runs) for CPU
> or GPU workers on one or more hosts. The available methods depend on the driver.

---

[Next · Installation](installation.md)
