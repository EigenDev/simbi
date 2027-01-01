# SIMBI

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/simbi-dither-dark.png">
  <img alt="SIMBI" src="docs/assets/simbi-dither-light.png" width="640">
</picture>

</div>

<div align="center">

**A high-performance 3D relativistic magneto-gas dynamics code for astrophysical fluid simulations**

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Rust](https://img.shields.io/badge/Rust-backend-orange.svg?style=for-the-badge&logo=rust)](https://www.rust-lang.org/)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-supported-76B900.svg?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![ROCm](https://img.shields.io/badge/ROCm-supported-ED1C24.svg?style=for-the-badge&logo=amd)](https://rocm.docs.amd.com/)

**[Quick Start](#quick-start) · [The SIMBI Book](book/SUMMARY.md) · [Release notes](RELEASE_NOTES.md) · [Gallery](#simulation-gallery) · [Publications](#publications)**

</div>

---
<img width="1200" height="760" alt="sedov" src="https://github.com/user-attachments/assets/13c35423-117d-4521-b479-2b047574d96c" />

## Overview

SIMBI is a finite-volume code for astrophysical fluid simulations. If you want to put relativistic jets, shock tubes, stellar explosions, accretion flows, or magnetized turbulence on a grid and see what happens, this is the tool. Results from SIMBI have appeared in *The Astrophysical Journal* and *The Astrophysical Journal Letters*.

SIMBI started life as a C++ code. I eventually rewrote the compute backend in Rust after getting interested in graph theory and the possibility of generating architecture-agnostic code from one description of the physics. [Sethi and Ullman (1970)](https://dl.acm.org/doi/10.1145/321607.321620), and the work that followed it, provided some of the inspiration. The physics stayed the same, but years of experience gave me a chance to make the code faster and much easier to reason about. You still drive the whole thing from Python. The Rust API is there when you want it.

**SIMBI** is the simulator. **SYMBI** (*Symbolic SIMBI*) is its scientific computing language, embedded in Rust. You'll see `simbi` in Python and on the command line, and `symbi` in the [Rust crate names](src/crates/README.md).

## Quick Start

If you only read one section, read this one. I strongly recommend [uv](https://docs.astral.sh/uv/) for creating the Python environment and installing SIMBI. It handles the jobs I once split between pip, venv, and conda, and keeps the setup short. Other environment managers are fine too.

Need uv? Grab it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

You'll need Python 3.13 or newer, Rust, a C compiler, and CMake. The build compiles its own copy of HDF5. See [Installation](book/installation.md) for the details.

I keep the [examples](simbi_configs/examples) in the repository. From the repository root, you can build SIMBI, run the Marti and Muller relativistic shock tube on the CPU, and plot the result in a few commands.

```bash
# create the environment and build the rust backend, all in one shot
uv venv
uv pip install .

# run the test problem
uv run --no-sync simbi run marti-muller --mode cpu --resolution 400

# look at the result
uv run --no-sync simbi plot data/400.chkpt.000_400.h5 --setup "Marti & Muller Problem 1" --fields rho v p
```

To work inside the environment without prefixing every command with `uv run --no-sync`, activate it with `source .venv/bin/activate`.

Got an NVIDIA or AMD accelerator? Select its production backend through the
project helper:

```bash
uv sync --no-install-project   # puts maturin in the venv
.venv/bin/python dev.py install --cuda   # or --hip for AMD
uv run --no-sync simbi run marti-muller --mode gpu --resolution 1024
```

Cargo and maturin handle the Rust and Python portions of the build. I still have a soft spot for CMake and Ninja—they taught me a lot while SIMBI was growing—but Cargo is a better fit for the range of architectures the project now covers.

## The SIMBI Book

Where do you go from a shock tube? Try a [relativistic blast wave](book/examples.md). Throw in a magnetic field with `magnetic-blast` and [watch what happens to the field lines](book/visualization.md#what-are-the-field-lines-doing).

| I want to… | Start here |
|:--|:--|
| See what SIMBI can do | [Overview](book/overview.md) · [What runs where](book/physics.md#what-runs-where) · [Magnetic integrators](CAPABILITIES.md) |
| Get a simulation running | [Installation](book/installation.md) · [Running a simulation](book/running.md) · [Troubleshooting](book/support.md) |
| Set up my own problem | [Python configuration](book/configuration.md) · [Sources, bodies, and moving meshes](book/sources.md) |
| Pick a solver or a grid | [Regimes and coordinates](book/physics.md) · [Numerical methods](book/numerics.md) · [Mesh refinement](book/refinement.md) |
| Run a bigger problem | [Multi-GPU and multi-process runs](book/parallel.md) · [Checkpoints and restarts](book/checkpoints.md) |
| Look at the results | [Plots and movies](book/visualization.md) · [Profiles and tracers](book/diagnostics.md) · [Afterglows](book/afterglow.md) |
| Check a build | [Supported configurations](CAPABILITIES.md) · [Reproducing a release](RELEASING.md) · [Release notes](RELEASE_NOTES.md) |
| Dig into the code | [SYMBI and the Rust backend](book/symbi.md) · [Further reading](book/reading.md) |

[Read the book on GitHub](book/SUMMARY.md) or serve it locally. You'll need [mdBook](https://rust-lang.github.io/mdBook/), `mdbook-katex`, and `mdbook-mermaid`. Then run `mdbook serve` from the repository root.

## Simulation Gallery

<div align="center">

| Relativistic Jet Evolution | Relativistic Shock Tube | Rayleigh-Taylor Instability |
|:---:|:---:|:---:|
| [Animation](https://user-images.githubusercontent.com/29236993/145315802-c8d7e8c5-7beb-488c-b496-b9edf404be2e.mp4) | [Animation](https://user-images.githubusercontent.com/29236993/212521070-0e2a7ced-cd5f-4006-9039-be67f174fb07.mp4) | [Animation](https://github.com/EigenDev/simbi/assets/29236993/818d930d-d993-4e5d-8ed4-47a9bae11a7f) |

| Moving Mesh Techniques | SRMHD Turbulence |
|:---:|:---:|
| [Animation](https://user-images.githubusercontent.com/29236993/205418982-943af187-8ae3-4401-92d5-e09a4ea821e2.mp4) | [Animation](https://github.com/user-attachments/assets/c3c636f9-60ca-4331-9600-3442970a6325) |

</div>

## Publications

SIMBI has been used in the following papers:

| Year | Publication |
|------|-------------|
| **2026** | [DuPont, M. & Quataert E., "Self-Limited Accretion onto Embedded Binaries in a Uniform Medium"](https://iopscience.iop.org/article/10.3847/1538-4357/ae7431) |
| **2024** | [DuPont, M. et al., "Strong Bow Shocks: Turbulence and An Exact Self-Similar Asymptotic"](https://iopscience.iop.org/article/10.3847/1538-4357/ad5adc) |
| **2023** | [DuPont, M. et al., "Explosions in Roche-lobe Distorted Stars: Relativistic Bullets in Binaries"](https://iopscience.iop.org/article/10.3847/1538-4357/ad284e) |
| **2023** | [DuPont, M. & MacFadyen A., "Stars Bisected By Relativistic Blades"](https://iopscience.iop.org/article/10.3847/2041-8213/ad132c) |
| **2022** | [DuPont, M. et al., "Ellipsars: Ring-like Explosions from Flattened Stars"](https://iopscience.iop.org/article/10.3847/2041-8213/ac6ded) |

---

## Citation

```bibtex
@software{2023ascl.soft08003D,
       author = {{DuPont}, Marcus},
        title = "{SIMBI: 3D relativistic gas dynamics code}",
 howpublished = {Astrophysics Source Code Library, record ascl:2308.003},
         year = 2023,
        month = aug,
          eid = {ascl:2308.003},
archivePrefix = {ascl},
       eprint = {2308.003},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2023ascl.soft08003D},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## License

SIMBI is distributed under the [MIT License](https://opensource.org/licenses/MIT).

---

## Acknowledgements

SIMBI was developed at the Center for Cosmology and Particle Physics (CCPP) at New York University, and I thank the CCPP group for their support and feedback. I also thank the following people for their contributions to the project:

- **Andrew MacFadyen** (NYU) for his mentorship and guidance on the project.
- **Jonathan Zrake** (Clemson University) for his intellectual feedback on the project.
- **Jim Stone** (Institute for Advanced Study) for his feedback on the MHD implementation and for pointing me to the robust conserved-to-primitive formalism of [Kastaun et al. 2021](https://scixplorer.org/abs/2021PhRvD.103b3018K/abstract).
- **Romain Teyssier** (Princeton University) for his willingness to talk shop with me, especially as I was getting into mesh refinement.

<div align="center">

**[Report a Bug](https://github.com/EigenDev/simbi/issues) · [Request a Feature](https://github.com/EigenDev/simbi/issues)**

</div>

---

The C++-to-Rust port benefited greatly from Claude Code. Et tu, Brute?
