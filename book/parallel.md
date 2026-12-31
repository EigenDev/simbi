# Parallel runs

## Multi-GPU runs

SIMBI distributes a simulation across the GPUs in a single node. One process
coordinates the run, with each GPU evolving a tile of the domain and exchanging
boundary data with the other tiles. This works with both CUDA and HIP builds.

Start with a small shipped example on two visible devices:

```bash
simbi run decomposed-tabulated-geometric --mode gpu --ngpus 2 \
    --end-time 0.001 --data-directory data/multi-gpu-smoke
```

Install a [GPU build](installation.md#gpu-builds), then choose how many devices to use with
`--ngpus`. In Python configs, the corresponding field is `gpus`.

### Workstations and scheduled jobs

On a workstation, run the command directly with `--ngpus N`, where `N` is the
number of visible devices to use.

On a cluster, request one node and one task with the desired GPU count. For
example, inside a Slurm allocation with eight GPUs available to the task:

```bash
srun -N 1 -n 1 --gpus-per-task=8 \
    simbi run /path/to/problem.py --mode gpu --ngpus 8 \
    --data-directory /path/to/fresh-output
```

Match Slurm's `--gpus-per-task` to SIMBI's `--ngpus`, keeping one task for the run.
You can check the configuration before submission with
`simbi run /path/to/problem.py --ngpus 8 --validate`.

### The first-order correction across tiles

When a cell fails its high-order update, SIMBI redoes it with first-order fluxes
on every face of that cell. A face on a tile boundary belongs to two tiles, and
both use the same flux there: every tile marks its troubled cells, the marks
cross the tile boundaries, and every tile then corrects knowing the trouble
against its boundaries. Single-level runs on several tiles, runs that combine
mesh refinement with `--ngpus` greater than one (on the root and the refined
level), and `simbi launch` runs all share the decision this way.

### Choosing the cuts

The default decomposition uses a balanced longest-axis heuristic. For deliberate
layouts, set `decompose` in the Python config: one list of interior cell-index
cuts per physical grid axis. Empty lists leave an axis intact. For a spherical
grid ordered `(r, theta, phi)` with 128 azimuthal cells, eight phi slabs are:

```python
gpus: int = 8
decompose: list[list[int]] = [[], [], [16, 32, 48, 64, 80, 96, 112]]
```

Each number is the cell index where a new tile begins. The resulting tile count
must equal `gpus`; uneven cuts are supported. A config can also expose
`decompose` as a CLI parameter with `ProblemParam(..., cli=True)`.

Full-sphere spherical runs with `AXIS` poles need a periodic, uniformly spaced
azimuth covering `2*pi` with an even cell count. Across phi slabs, polar ghost
values come from the tiles half a turn away. Each slab needs enough cells for
the halo stencil.

### Memory, output, and restart

Each GPU holds its tile's state, halos, and solver scratch. At checkpoint time,
SIMBI waits for device work to finish and streams the tiles into global HDF5
datasets through a reusable host buffer. `SYMBI_CHECKPOINT_STAGING_MB` caps this
buffer at 64 MB by default, keeping output staging memory bounded as the grid grows.
Runs with tracers also allocate a whole grid temporarily during initialization
to seed and distribute the particles.

Checkpoints preserve the global mesh and can restart with a different device
count or a different set of cuts:

```bash
simbi run /path/to/problem.py --mode gpu --ngpus 8 \
    --checkpoint /path/to/single-gpu.chkpt.final.h5 \
    --end-time 2.0 --data-directory /path/to/continuation
```

If the config pins explicit cuts, update them to match the new device count.
Completed checkpoints are published atomically; write errors stop the run with
the failing path and error message.

### Compatibility and performance

SIMBI checks the requested physics and grid features at startup and reports
unsupported combinations. Changing the partition can introduce small
floating-point roundoff differences.

Reported zone-cycles/s is the combined throughput of all tiles. To measure
scaling, hold the global grid, solver, physics, end time,
and output cadence fixed while changing only the device count and cuts. Speedup
depends on the workload, tile sizes, and device interconnect. Record the startup
backend/config identities alongside the timings when comparing layouts.

## Multi-process runs

`simbi launch` runs a single problem across worker processes. Workers exchange boundary data
over TCP. The local launcher starts them on one host. A scheduler can start them across hosts.

For `--mode gpu` the local launcher assigns one visible GPU to each worker. Under a scheduler,
give each task one GPU. The [coupled RK3 predictor](numerics.md#coupled-rk3) uses this route
for multiple GPUs and for CPU partitions. Use at least two workers for a coupled launch.
For one resident grid or hierarchy use `simbi run`.

The default assignment gives tile `k` to worker `k`. On an unrefined CPU run or a coupled
launch, `owner` in `[partition]` can assign several tiles to one worker. For example,
`shape = [3, 1]` and `owner = [0, 1, 0]` give the first and last tile to worker 0 and the
middle tile to worker 1. Each worker needs at least one tile. The launch checks the partition
and stencil requirements before marching.

A magnetized run checks agreement between the two copies of every shared face
after the initial exchange and before every checkpoint. Set
`SIMBI_FABRIC_AUDIT=all` to check after every exchange. A disagreement ends the
run with the face named and publishes no checkpoint.

A layout file sets the worker count and partition:

```toml
[execution]
workers = 2

[partition]
shape = [2, 1]        # or cuts = [[16], []]: interior cut indices per axis

[checkpoint]
staging_mb = 4        # checkpoint block size; directory = "..." overrides the output directory
```

```bash
simbi launch simbi_configs/examples/newtonian/kh.py --layout two.toml --resolution 32,32
simbi launch /path/to/problem.py --layout three.toml --checkpoint data/32x32.chkpt.final.h5
```

### Scheduler execution across hosts

Across hosts, a scheduler starts one process per worker and each runs the same
command; the worker takes its id from the scheduler's environment
(`SLURM_PROCID`, `PMI_RANK`, `OMPI_COMM_WORLD_RANK`). Every worker listens on
`bind` and is reached at `advertise` (its host name when `bind` is all
interfaces), and the coordinator publishes its address and a fresh session
credential in an owner-only rendezvous file under the checkpoint directory,
which must be on a filesystem every node shares:

```toml
[execution]
mode = "scheduler"
workers = 2
bind = "0.0.0.0"

[partition]
shape = [2, 1]

[checkpoint]
directory = "/shared/run-001"
```

```bash
srun --nodes=2 --ntasks=2 simbi launch /path/to/problem.py --layout two-node.toml
```

The transport is unencrypted TCP, intended for a trusted allocation.

Problem flags pass through as they do for `simbi run`. In local mode, the launcher prints
each worker's pid and exit code. A failed worker gives the launcher a nonzero exit status.
The workers check the build, resolved configuration, partition, and placement at startup.

By default the coordinator collects the checkpoint blocks. With
`SIMBI_CHECKPOINT_WRITERS=owners` each worker writes its own blocks to the shared file.
Both modes use the [global layout](foundations/checkpoint-format.md#who-writes-what),
so you can resume on another compatible partition with `--checkpoint`.

---

[Previous · Static mesh refinement](refinement.md)  |  [Next · Checkpoints, restarts, and the live view](checkpoints.md)
