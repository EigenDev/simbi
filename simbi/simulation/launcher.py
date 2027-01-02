# =============================================================================
# simbi/simulation/launcher.py
#
# the launcher for `simbi launch`. the layout file names the worker count,
# the partition, the checkpoint directory, and the execution mode. a layout
# that names no partition takes one tile per worker on the cuts with the
# fewest cell faces. the
# partition's tiles go one to a worker in tile order, or to the worker
# `[partition] owner` names for each tile on a flat cpu launch. in local
# mode the launcher derives the per-axis cuts, writes
# a fresh session credential, and spawns the workers as processes running the
# same command line with the worker-role flags, each cpu worker's thread pool
# sized to an equal share of the launcher's cpus; it waits for every worker,
# the first failure ends the others after a grace period, and every started
# worker is terminated and reaped and the rendezvous file removed on any
# exit, including an exception during spawning and a signal. in scheduler
# mode the scheduler has already started one process per worker; each takes
# its worker id from the scheduler's environment and runs the worker role
# directly, with the coordinator writing its advertised address and the
# session credential into a restricted rendezvous file on the shared output
# directory that the others poll, named for the scheduler's job step.
#
# usage:
#   layout = Layout.from_file("cluster.toml", resolution)
#   code = spawn_workers(layout, sys.argv[1:], data_directory)      # local mode
#   worker, workers = scheduler_identity(layout)                     # scheduler mode
# =============================================================================
from __future__ import annotations

import math
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence


def even_cuts(n_cells: Sequence[int], shape: Sequence[int]) -> list[list[int]]:
    """the interior cut indices that split each axis into `shape[ax]` equal tiles."""
    cuts: list[list[int]] = []
    for n, count in zip(n_cells, shape):
        if count < 1 or n % count != 0:
            raise ValueError(f"{count} tiles do not divide {n} cells evenly")
        width = n // count
        cuts.append([width * i for i in range(1, count)])
    return cuts


def tile_shapes(workers: int, axes: int) -> list[tuple[int, ...]]:
    """every way to write `workers` as a product of `axes` positive tile counts."""
    if axes == 1:
        return [(workers,)]
    return [(first, *rest) for first in range(1, workers + 1) if workers % first == 0 for rest in tile_shapes(workers // first, axes - 1)]


def automatic_cuts(n_cells: Sequence[int], workers: int) -> list[list[int]]:
    """the cuts of one tile per worker a layout without a partition takes. of the tile shapes
    whose product is the worker count and that give every tile a cell along every axis, the one
    with the fewest cell faces on its cuts, the cells a halo exchange moves per layer; among
    equals the one that cuts the earlier axes, whose tiles are the longer contiguous runs of a
    stored dataset. tile `ii` of an axis of `n` cells and `count` tiles starts at
    `n * ii // count`, so the widths of an axis differ by one cell at most."""
    cells = [int(n) for n in n_cells]
    if workers < 1:
        raise ValueError(f"the layout names {workers} workers; give at least one")

    def faces_on_cuts(shape: tuple[int, ...]) -> int:
        return sum((count - 1) * math.prod(cells) // n for count, n in zip(shape, cells))

    fitting = [shape for shape in tile_shapes(workers, len(cells)) if all(count <= n for count, n in zip(shape, cells))]
    if not fitting:
        grid = " x ".join(str(n) for n in cells)
        raise ValueError(f"{workers} workers do not factor into one tile each on a grid of {grid} cells; give [partition] shape or cuts")
    shape = min(fitting, key=lambda s: (faces_on_cuts(s), tuple(-count for count in s)))
    return [[n * ii // count for ii in range(1, count)] for count, n in zip(shape, cells)]


# set in the environment of every process the local launcher starts
LAUNCHED_MARK = "SIMBI_LAUNCHED_WORKER"
MAX_LOCAL_WORKERS = 64

SCHEDULER_RANK = ("SLURM_PROCID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "PMIX_RANK")
SCHEDULER_SIZE = ("SLURM_NTASKS", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE")


ADVERTISE_ENV = "SIMBI_ADVERTISE"


def advertised_host(bind: str, advertise: str | None) -> str:
    """the host peers connect to: this process's `SIMBI_ADVERTISE` when set, the layout's
    name when given, the bind address when it names one interface, and this host's name when
    the bind address is unspecified."""
    override = os.environ.get(ADVERTISE_ENV)
    if override:
        return override
    if advertise:
        return advertise
    if bind in ("0.0.0.0", "::", ""):
        return socket.gethostname()
    return bind


def require_resolvable(host: str) -> None:
    """peers reach this worker by resolving `host`; a name without an address would surface
    only as a startup deadline on every other worker."""
    try:
        socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise RuntimeError(
            f"the advertised host {host!r} does not resolve ({exc}); set {ADVERTISE_ENV} on this "
            "process to a name or address its peers can reach"
        ) from None


@dataclass
class Layout:
    workers: int
    cuts: list[list[int]]
    checkpoint_directory: str | None = None
    staging_mb: int = 4
    owner: list[int] = field(default_factory=list)
    mode: str = "local"
    bind: str = "127.0.0.1"
    advertise: str | None = None
    # keep the rendezvous record after the session as `<file>.kept`, for inspection
    keep_rendezvous: bool = False
    # whether the cuts are the launcher's choice for a layout file that names no partition
    chosen: bool = False

    def explanation(self) -> str:
        """one line naming the partition and where it came from."""
        shape = " x ".join(str(len(axis) + 1) for axis in self.cuts)
        cuts = "; ".join(",".join(str(c) for c in axis) for axis in self.cuts)
        source = "chosen for the fewest cell faces on cuts" if self.chosen else "named by the layout"
        return f"SIMBI launch layout: workers={self.workers} tiles={shape} cuts=[{cuts}] partition={source}"

    @property
    def advertised(self) -> str:
        return advertised_host(self.bind, self.advertise)

    @property
    def tiles(self) -> int:
        return math.prod(len(c) + 1 for c in self.cuts)

    @property
    def staging_cells(self) -> int:
        return self.staging_mb * (1 << 20) // 8

    @classmethod
    def from_file(cls, path: str, resolution: Sequence[int] | int) -> "Layout":
        # a problem may state its resolution with trailing unit axes, (nx, ny, 1) for a plane,
        # or as one count for a line; the grid the partition cuts has as many axes as the
        # resolution has entries above one
        cells = [int(r) for r in resolution] if isinstance(resolution, (list, tuple)) else [int(resolution)]
        effective = max(1, sum(1 for c in cells if c > 1))
        resolution = cells[:effective]
        with open(path, "rb") as f:
            doc = tomllib.load(f)
        execution = doc.get("execution", {})
        partition = doc.get("partition", {})
        checkpoint = doc.get("checkpoint", {})
        workers = int(execution.get("workers", execution.get("nodes", 1)))
        if "shape" in partition and "cuts" in partition:
            raise ValueError("the layout names both a shape and cuts; give one")
        if "cuts" in partition:
            cuts = [[int(c) for c in axis] for axis in partition["cuts"]]
        elif "shape" in partition:
            cuts = even_cuts(list(resolution), [int(s) for s in partition["shape"]])
        else:
            cuts = automatic_cuts(list(resolution), workers)
        if len(cuts) != len(resolution):
            raise ValueError(f"the partition has {len(cuts)} axes; the problem has {len(resolution)}")
        mode = str(execution.get("mode", "local"))
        if mode not in ("local", "scheduler"):
            raise ValueError(f"execution mode {mode!r}; give local or scheduler")
        if mode == "scheduler" and workers > 1 and execution.get("advertise"):
            raise ValueError(
                "a scheduler layout names one advertise host for every node; leave it unset so "
                f"each worker advertises its own host name, or set {ADVERTISE_ENV} per process"
            )
        layout = cls(
            workers=workers,
            cuts=cuts,
            checkpoint_directory=checkpoint.get("directory"),
            staging_mb=int(checkpoint.get("staging_mb", 4)),
            mode=mode,
            bind=str(execution.get("bind", "127.0.0.1")),
            advertise=execution.get("advertise"),
            keep_rendezvous=bool(checkpoint.get("keep_rendezvous", False)),
            chosen="cuts" not in partition and "shape" not in partition,
        )
        if "owner" in partition:
            layout.owner = owner_map(partition["owner"], layout.tiles, workers)
        elif layout.tiles != workers:
            raise ValueError(
                f"the partition has {layout.tiles} tiles and the layout {workers} workers; "
                "name the worker of each tile in [partition] owner, or cut one tile per worker"
            )
        else:
            layout.owner = list(range(layout.tiles))
        return layout

    @property
    def assigned(self) -> bool:
        """whether the layout places its tiles other than tile `k` on worker `k`."""
        return self.owner != list(range(self.tiles))

    def require_admitted_assignment(self, gpu: bool, refined: bool) -> None:
        """an assignment other than tile `k` on worker `k` is admitted for flat cpu launches."""
        if not self.assigned:
            return
        if gpu:
            raise ValueError("[partition] owner assigns tiles for a cpu launch; a gpu launch places tile k on worker k")
        if refined:
            raise ValueError("[partition] owner assigns the tiles of an unrefined grid; a refined launch places tile k on worker k")


def owner_map(owner: object, tiles: int, workers: int) -> list[int]:
    """the layout's `[partition] owner`: the worker of each tile, in the order of the tiles (the
    first axis outermost). one integer per tile, each a worker of the layout, every worker named
    at least once."""
    if not isinstance(owner, list) or any(isinstance(o, bool) or not isinstance(o, int) for o in owner):
        raise ValueError(f"[partition] owner = {owner!r}; give one integer worker per tile")
    if len(owner) != tiles:
        raise ValueError(f"[partition] owner names {len(owner)} tiles; the partition has {tiles}")
    outside = [o for o in owner if not 0 <= o < workers]
    if outside:
        raise ValueError(f"[partition] owner names worker {outside[0]}; the layout has workers 0 to {workers - 1}")
    idle = [w for w in range(workers) if w not in owner]
    if idle:
        raise ValueError(f"[partition] owner gives worker {idle[0]} no tile; every worker holds at least one")
    return list(owner)


def worker_flags(layout: Layout, worker: int, rendezvous: Path, credential: int, output: Path) -> list[str]:
    """the worker-role flags plus the output directory, which every worker and the
    rendezvous file share."""
    return [
        "--worker",
        str(worker),
        "--workers",
        str(layout.workers),
        "--rendezvous",
        str(rendezvous),
        "--credential",
        str(credential),
        "--bind",
        layout.bind,
        "--advertise",
        layout.advertised,
        "--owner",
        ",".join(str(o) for o in layout.owner),
        "--cuts",
        ";".join(",".join(str(c) for c in axis) for axis in layout.cuts),
        "--staging-cells",
        str(layout.staging_cells),
        "--data-directory",
        str(output),
    ]


class Session:
    """the started workers of one launch and their cleanup. `finish` terminates and reaps
    every worker still running and removes the rendezvous file; it runs on the normal path,
    on an exception, and on SIGINT or SIGTERM to the launcher."""

    def __init__(self, rendezvous: Path, keep: bool = False):
        self.rendezvous = rendezvous
        self.keep = keep
        self.procs: list[subprocess.Popen] = []
        self.finished = False

    def finish(self, grace: float = 2.0) -> None:
        if self.finished:
            return
        self.finished = True
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + grace
        for p in self.procs:
            while p.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if p.poll() is None:
                p.kill()
            p.wait()
        retire_rendezvous(self.rendezvous, self.keep)


def retire_rendezvous(rendezvous: Path, keep: bool) -> None:
    """remove the rendezvous file, or keep it under `.kept` for inspection."""
    if not rendezvous.exists():
        return
    if keep:
        kept = rendezvous.with_name(rendezvous.name + ".kept")
        if kept.exists():
            kept.unlink()
        rendezvous.rename(kept)
    else:
        rendezvous.unlink()


GPU_MASKS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def device_masks(environ: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """preserve device order independently for CUDA and the active ROCm mask."""
    masks = {}
    for name in GPU_MASKS:
        if name == "HIP_VISIBLE_DEVICES" and "ROCR_VISIBLE_DEVICES" in masks:
            continue
        if environ.get(name):
            masks[name] = tuple(entry.strip() for entry in environ[name].split(",") if entry.strip())
    return masks


def worker_device_env(environ: Mapping[str, str], worker: int, workers: int) -> dict[str, str]:
    """the visible-device mask of local gpu worker `worker`: one device each. under a mask the
    parent already set, the worker takes that mask's `worker`-th entry; with none, device
    `worker` of the host. more workers than masked devices is refused, since the extra workers
    would share a device."""
    masks = device_masks(environ)
    if masks:
        name = min(masks, key=lambda key: len(masks[key]))
        if workers > len(masks[name]):
            raise ValueError(f"{workers} gpu workers but {name}={environ[name]} makes {len(masks[name])} devices visible")
        return {name: entries[worker] for name, entries in masks.items()}
    return {"HIP_VISIBLE_DEVICES": str(worker), "CUDA_VISIBLE_DEVICES": str(worker)}


POOL_THREADS = "RAYON_NUM_THREADS"


def usable_cpus() -> int:
    """the cpus this process may run on: its affinity where the platform reports one, the
    host's count otherwise."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def worker_thread_env(environ: Mapping[str, str], workers: int, cpus: int) -> dict[str, str]:
    """the thread-pool size of each local cpu worker: an equal share of the launcher's cpus, at
    least one, so the workers of one host together run one thread per cpu. a size the caller
    already set stands."""
    if environ.get(POOL_THREADS):
        return {}
    return {POOL_THREADS: str(max(1, cpus // workers))}


def spawn_workers(layout: Layout, argv: Sequence[str], data_directory: str, grace: float = 5.0, gpu: bool = False) -> int:
    """spawn one process per worker running `argv` plus the worker flags; the exit code is
    zero when every worker exited zero. the first nonzero exit ends the rest after `grace`
    seconds. the layout's checkpoint directory, when named, is the output directory of
    every worker and of the rendezvous file."""
    # a worker process never launches: the launcher marks its children, and a marked process
    # reaching this point is a role-dispatch fault that would otherwise multiply without bound
    if os.environ.get(LAUNCHED_MARK):
        raise RuntimeError("a launched worker reached the launcher role; refusing to spawn")
    if not 1 <= layout.workers <= MAX_LOCAL_WORKERS:
        raise ValueError(f"{layout.workers} local workers; the local launcher starts at most {MAX_LOCAL_WORKERS}")
    output = Path(layout.checkpoint_directory or data_directory)
    output.mkdir(parents=True, exist_ok=True)
    rendezvous = output / f".rendezvous-{os.getpid()}"
    if rendezvous.exists():
        rendezvous.unlink()
    credential = secrets.randbits(63)
    session = Session(rendezvous, layout.keep_rendezvous)
    previous = {}

    def on_signal(signum, _frame):
        session.finish()
        signal.signal(signum, previous.get(signum, signal.SIG_DFL))
        os.kill(os.getpid(), signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, on_signal)
    try:
        for worker in range(layout.workers):
            cmd = [sys.executable, "-m", "simbi.cli", *argv, *worker_flags(layout, worker, rendezvous, credential, output)]
            device = worker_device_env(os.environ, worker, layout.workers) if gpu else {}
            threads = {} if gpu else worker_thread_env(os.environ, layout.workers, usable_cpus())
            proc = subprocess.Popen(cmd, env=dict(os.environ, **device, **threads, **{LAUNCHED_MARK: "1"}))
            session.procs.append(proc)
            print(f"launch: worker {worker} pid {proc.pid}", flush=True)
        code = 0
        failed_at: float | None = None
        while True:
            codes = [p.poll() for p in session.procs]
            if all(c is not None for c in codes):
                code = next((c for c in codes if c), 0)
                break
            if any(c not in (None, 0) for c in codes):
                failed_at = failed_at or time.monotonic()
                if time.monotonic() - failed_at > grace:
                    code = next(c for c in codes if c)
                    break
            time.sleep(0.05)
    finally:
        session.finish()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    for worker, p in enumerate(session.procs):
        print(f"launch: worker {worker} exit {p.returncode}", flush=True)
    return code


def scheduler_identity(layout: Layout) -> tuple[int, int]:
    """this process's worker id and the worker count under a scheduler, from the first rank
    and size variables the scheduler set; the count must agree with the layout."""
    rank = next((os.environ[k] for k in SCHEDULER_RANK if k in os.environ), None)
    if rank is None:
        raise RuntimeError(
            "scheduler mode needs the worker id from the scheduler; none of "
            + ", ".join(SCHEDULER_RANK)
            + " is set (or pass --worker)"
        )
    size = next((os.environ[k] for k in SCHEDULER_SIZE if k in os.environ), None)
    workers = int(size) if size is not None else layout.workers
    if workers != layout.workers:
        raise RuntimeError(f"the scheduler started {workers} tasks; the layout names {layout.workers} workers")
    worker = int(rank)
    if not 0 <= worker < workers:
        raise RuntimeError(f"scheduler rank {worker} is outside {workers} workers")
    return worker, workers


def scheduler_rendezvous(layout: Layout, data_directory: str, environ: Mapping[str, str] = os.environ) -> Path:
    """the rendezvous file every scheduler-started worker of a session shares, under the output
    directory the workers see through the shared filesystem. under slurm the name carries the
    job and step ids, which every task of one step shares and each step holds alone, so a record
    a killed session left behind is never read by a later session in the same directory."""
    output = Path(layout.checkpoint_directory or data_directory)
    output.mkdir(parents=True, exist_ok=True)
    job, step = environ.get("SLURM_JOB_ID"), environ.get("SLURM_STEP_ID")
    if job is not None and step is not None:
        return output / f".rendezvous-{job}.{step}"
    return output / ".rendezvous"
