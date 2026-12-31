# Running a simulation

## Commands

```bash
simbi run        # run simulations
simbi launch     # run one simulation across CPU or GPU worker processes
simbi plot       # visualize checkpoint data
simbi afterglow  # radiation transport and observables
simbi attach     # watch a headless (cluster/batch) run from your own terminal
```

(Outside the activated environment, use `uv run --no-sync simbi ...` to keep the backend you built.)

## Running simulations

```bash
# the basic shape of it
simbi run marti-muller --mode gpu --resolution 400

# what knobs does this problem expose?
simbi run <problem> --info

# what problems ship with simbi?
simbi run --configs

# point it at your own config file
simbi run simbi_configs/examples/newtonian/kh.py --mode cpu --resolution 512

# pick up where a previous run left off
simbi run <problem> --checkpoint data/128x128.chkpt.000_400.h5
```

The CLI tries to be a good roommate: configuration names work with kebab-case or underscores,
typos get a “did you mean…?”, and if two directories contain the same name, it lists both and asks.

**Common options:**

- `--mode cpu|gpu` sets the execution backend
- `--ngpus N` selects the number of devices on one node (default 1); it does not request a scheduler allocation
- `--resolution N`, `--resolution N,M`, or `--resolution N,M,K` sets the grid. Comma is required for 2D and 3D.
- `--end-time` is when to stop
- `--data-directory` is where the output goes
- `--validate` builds and checks the whole config without allocating a grid or writing anything — run this before you queue a job
- `--checkpoint-interval` and `--diagnostic-interval` set the output cadences (in natural units, independent of each other)
- `--live` writes a read-only snapshot each cadence so `simbi attach <data_dir>` can watch from elsewhere

**When you want to know where the time goes:**

```bash
SYMBI_PROFILE=1 simbi run <problem> ...
```

prints a per-phase wall-time breakdown at the end of the run — flux, godunov, c2p,
checkpoint I/O, even the JIT compile — in ns per zone-cycle. The exit summary reports
wall time and I/O time separately, and quotes throughput over pure integration time.

**Programmatic runs return their own diagnostics.** If you already have a
problem instance, `run` returns a frozen `RunResult` after a real execution:

```python
from simbi import run

result = run(problem, compute_mode="cpu")
if result is not None:  # None means no backend was installed, so SIMBI ran in demo mode
    print(result.data_directory)
    print(result.diagnostics.projection.projected_cells)
    print(result.diagnostics.projection.injected_nrg)
    print(result.diagnostics.guards.troubled_cells)
    print(result.diagnostics.guards.frozen_cells)
```

These are accepted, run-owned values: retries and rejected steps do not enter
the returned evidence, and concurrent runs do not share it. `troubled_cells`
counts cells flagged by recovery; `frozen_cells` counts cells the correcting
select actually held. A troubled-cell count is not a claim that a cell-local
fallback was applied—the flux splice itself acts on faces. Existing callers may
continue to ignore the return value.

---

[Previous · Installation](installation.md)  |  [Next · Example configurations](examples.md)
