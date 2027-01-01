# =============================================================================
# test_launch.py
#
# the public distributed path: `simbi launch` evolves a 2D cartesian newtonian
# problem across worker processes over the fabric and writes its checkpoints
# through the coordinator. a fresh launch on two workers reaches the state the
# single-grid run reaches, interior cell for interior cell. a launch resumed
# from a two-worker checkpoint onto three unevenly cut workers reaches the
# state the uninterrupted single-grid run reaches at the same final time. the
# gates drive the public command through a subprocess, so argument parsing,
# worker startup, execution, and checkpoint publication are covered together,
# and they record the backend hash every worker reports and each worker's exit
# code.
#
# the parity gates run their single-grid references and their launches on the
# session's backend and placement (parity_harness). the gates of the local
# launcher's own process tree (a killed worker, a failed spawn, a terminated
# launcher, the process guard, device masks and duplicate bindings) and the
# gates that start scheduler ranks of their own on this host run on the local
# placement alone. `_layout`, `_launch` and `_launch_command` drive the local
# launcher for the modules that import them.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation import launcher
from simbi.simulation.runner import _load_backend, to_execution_dict
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz
from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
from simbi_configs.examples.newtonian.ordered_sources import OrderedSources
from simbi_configs.examples.newtonian.refined_mhd_3d import RefinedMhd3D
from simbi_configs.examples.srhd.ram44 import Ram44

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.checkpoint_compare import assert_same_checkpoint
from simbi.simulation.tests.process_guard import ProcessGuard, descendants
from simbi.simulation.tests.staggered_div_b import DIV_B_TOLERANCE, normalized_div_b

pytestmark = pytest.mark.simulation


@pytest.fixture(autouse=True)
def bounded_processes():
    """every gate here re-executes the command line: the descendants of this test process are
    bounded, and a gate that passes the bound fails with its processes killed."""
    # the steady-state bound is 16 descendants; each process's h5py platform probe (`uname -p`)
    # is budgeted above it during the process's first ten seconds, which covers interpreter start
    # and the imports on a loaded machine
    with ProcessGuard(limit=16, startup=10.0) as guard:
        yield guard
    assert not guard.tripped, (
        f"the test started more than {guard.limit} processes (peak {guard.peak}):\n" + "\n".join(guard.report)
    )
    assert not [p for p in descendants(os.getpid())], "the test left processes behind"

RESOLUTION = (32, 32)
STEPS = 8
SCRIPT = str(Path(KelvinHelmholtz.__module__.replace(".", "/") + ".py"))


PROVENANCE = re.compile(r"backend=([0-9a-f]{40}(?:-dirty)?) config=")
EXIT = re.compile(r"launch: worker (\d+) exit (-?\d+)")
GPU_BACKEND = _load_backend("gpu") if "SIMBI_LAUNCH_GPU_TESTS" in os.environ else None
needs_gpu = pytest.mark.skipif(GPU_BACKEND is None, reason="set SIMBI_LAUNCH_GPU_TESTS on a gpu node with the gpu backend built")


@dataclass
class Launched:
    final: Path
    backend: set[str]
    exits: dict[int, int]
    stderr: str = ""


def _backend_of(text: str) -> set[str]:
    return set(PROVENANCE.findall(text))


REFERENCE_SNIPPET = """
import sys
from simbi.simulation import runner
from simbi.simulation import launcher
from simbi.simulation.runner import _load_backend, to_execution_dict
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz
out, steps = sys.argv[1], int(sys.argv[2])
extra = dict(arg.split("=", 1) for arg in sys.argv[3:])
mode = extra.pop("compute_mode", "cpu")
runner.run(KelvinHelmholtz(resolution=({rx}, {ry}), data_directory=out, checkpoint_interval=1e9, **extra), compute_mode=mode, max_steps=steps)
"""


def _reference(out: Path, steps: int, **extra: str) -> tuple[Path, set[str]]:
    """the single-grid run on the session's backend (`compute_mode` overrides it) in a fresh
    interpreter: the example seeds its perturbation once per process, so a reference drawn in the
    test process would carry a different realization from the launched workers, which each start
    a process of their own."""
    extra.setdefault("compute_mode", ph.BACKEND)
    snippet = REFERENCE_SNIPPET.format(rx=RESOLUTION[0], ry=RESOLUTION[1])
    args = [f"{k}={v}" for k, v in extra.items()]
    ph.python(ph.snippet_args(snippet, str(out), str(steps), *args), "reference", timeout=600)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    # a single-grid run records its backend build in the checkpoint metadata and the run log; the
    # launched workers announce theirs on stderr
    with h5py.File(files[0], "r") as f:
        backend = {str(f["metadata"].attrs["build_source_id"])}
    assert all(PROVENANCE.fullmatch(f"backend={b} config=") for b in backend), f"the reference records backend {backend}"
    return files[0], backend


def _snippet_reference(snippet: str, out: Path, steps: int) -> Path:
    """the single-grid run of a snippet reading (out, steps, compute_mode) on the session's
    backend in a fresh interpreter; its final checkpoint"""
    ph.python(ph.snippet_args(snippet, str(out), str(steps), ph.BACKEND), "reference", timeout=600)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _layout(path: Path, workers: int, cuts=None, shape=None, staging_mb: int = 1, directory: Path | None = None) -> Path:
    lines = ["[execution]", f"workers = {workers}", "", "[partition]"]
    if cuts is not None:
        lines.append("cuts = [" + ", ".join("[" + ", ".join(str(c) for c in axis) + "]" for axis in cuts) + "]")
    else:
        lines.append("shape = [" + ", ".join(str(s) for s in shape) + "]")
    lines += ["", "[checkpoint]", f"staging_mb = {staging_mb}"]
    if directory is not None:
        lines.append(f'directory = "{directory}"')
    path.write_text("\n".join(lines) + "\n")
    return path


def _launch_command(out: Path, layout: Path, steps: int, checkpoint: Path | None = None, interval: float = 1e9, flags: list[str] | None = None) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "simbi.cli",
        "launch",
        SCRIPT,
        "--layout",
        str(layout),
        "--max-steps",
        str(steps),
        "--resolution",
        ",".join(str(r) for r in RESOLUTION),
        "--data-directory",
        str(out),
        "--checkpoint-interval",
        str(interval),
    ]
    if checkpoint is not None:
        cmd += ["--checkpoint", str(checkpoint)]
    cmd += flags or []
    return cmd


def _launch(out: Path, layout: Path, steps: int, workers: int, checkpoint: Path | None = None, interval: float = 1e9, flags: list[str] | None = None, output: Path | None = None, env: dict[str, str] | None = None) -> Launched:
    """the shear layer through the local launcher over a layout file of the caller's"""
    cmd = _launch_command(out, layout, steps, checkpoint, interval, flags)
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    assert done.returncode == 0, f"launch failed:\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    exits = {int(w): int(c) for w, c in EXIT.findall(done.stdout)}
    assert sorted(exits) == list(range(workers)), f"exit codes reported for {sorted(exits)}, expected {workers} workers"
    assert all(c == 0 for c in exits.values()), f"worker exit codes {exits}"
    backend = _backend_of(done.stderr)
    assert len(backend) == 1, f"the workers report backends {backend}"
    where = output or out
    files = sorted(where.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {where}, found {files}"
    return Launched(final=files[0], backend=backend, exits=exits, stderr=done.stderr)


def _session(script: str, resolution: str, out: Path, steps: int, workers: int, cuts=None, shape=None,
             checkpoint: Path | None = None, interval: float = 1e9, flags: list[str] | None = None,
             env: dict[str, str] | None = None) -> Launched:
    """`simbi launch` of `script` on the session's backend and placement without the experimental
    opt-in, `env` adding variables (an injected fault, an audit) to this process's environment:
    every worker exits zero and reports one backend, and one final checkpoint is published"""
    args = ["--max-steps", str(steps), "--resolution", resolution, "--checkpoint-interval", str(interval)]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    args += flags or []
    run = ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=dict(ph.environment(), **(env or {})), timeout=600)
    assert sorted(run.exits) == list(range(workers)) and all(c == 0 for c in run.exits.values()), f"worker exit codes {run.exits}"
    backend = _backend_of(run.stderr)
    assert len(backend) == 1, f"the workers report backends {backend}"
    return Launched(final=run.final, backend=backend, exits=run.exits, stderr=run.stderr)


def _kh_launch(out: Path, steps: int, workers: int, **kwargs) -> Launched:
    """the shear layer at RESOLUTION through `_session`"""
    return _session(SCRIPT, ",".join(str(r) for r in RESOLUTION), out, steps, workers, **kwargs)


def _interior(f: h5py.File) -> dict[str, np.ndarray]:
    """every level-0 cell dataset trimmed to the interior: the state a checkpoint carries."""
    level = f["level_0"]
    ng = int(level["mesh"].attrs["halo_width"])
    names: list[str] = []
    level.visit(lambda name: names.append(name) if isinstance(level[name], h5py.Dataset) else None)
    out = {}
    for name in names:
        if name.startswith("mesh/") or name.startswith("partition_0/owned") or "/domain/" in name:
            continue
        data = level[name][()]
        if "/magnetic/" in name:
            # a staggered face field is stored over its interior faces alone
            out[name] = data
        elif data.ndim >= 2:
            # a cell field is stored with its halo on every axis
            out[name] = data[tuple(slice(ng, -ng) for _ in range(data.ndim))]
    assert out, "no field datasets under level_0"
    return out


def _assert_same_state(a: Path, b: Path, label: str) -> None:
    """the whole checkpoint, every group and dataset, halos and faces included, bit for bit"""
    assert_same_checkpoint(a, b, label)


def _same_state(got: Path, want: Path, label: str) -> None:
    """`_assert_same_state`, a difference raised as a NumericalDisagreement"""
    ph.disagreement(_assert_same_state, got, want, f"{label}, {ph.BACKEND}")


def _mode_flags(mode: str) -> list[str]:
    return ["--gpu"] if mode == "gpu" else []


def test_a_fresh_launch_matches_the_single_grid_run(tmp_path: Path) -> None:
    reference, backend = _reference(tmp_path / "single", STEPS)
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1))
    assert launched.backend == backend, f"launched {launched.backend} against reference {backend}"
    assert launched.exits == {0: 0, 1: 0}
    _same_state(launched.final, reference, "two workers")
    # neither run asked for its conservation receipts, and each checkpoint says so
    said = lambda path: (lambda value: value.decode() if isinstance(value, bytes) else str(value))(h5py.File(path, "r")["metadata"].attrs.get("conservation_receipts"))
    ledger = lambda path: "conservation_ledger" in h5py.File(path, "r")["metadata"].attrs
    assert said(launched.final) == said(reference) == "absent: disabled by configuration", f"the checkpoints say {said(launched.final)!r} and {said(reference)!r} of their receipts"
    assert not ledger(launched.final) and not ledger(reference), "a run that asked for no receipts wrote a ledger"
    # asked for, the single grid carries them and the launch of this gas names why it books none
    asked, _ = _reference(tmp_path / "single-receipts", STEPS, conservation_receipts="1")
    launched_asked = _kh_launch(tmp_path / "two-receipts", STEPS, workers=2, shape=(2, 1), flags=["--receipts"])
    assert ledger(asked), "the single grid that asked for its receipts wrote no ledger; the contrast tests nothing"
    assert said(launched_asked.final).startswith("absent: a launched run") and not ledger(launched_asked.final), f"the launch that asked says {said(launched_asked.final)!r}"
    _same_state(asked, reference, "the single grid with its receipts against the one without")
    _same_state(launched_asked.final, reference, "two workers that asked for receipts")


def test_a_launch_resumed_onto_three_uneven_workers_matches(tmp_path: Path) -> None:
    reference, backend = _reference(tmp_path / "single", STEPS)
    # two workers write a bounded run's final checkpoint partway through the reference run
    partial = _kh_launch(tmp_path / "first", STEPS // 2, workers=2, shape=(2, 1))
    assert partial.backend == backend
    with h5py.File(partial.final, "r") as f:
        written_at = int(f["level_0"].attrs["iteration"])
    assert 0 < written_at < STEPS
    # three unevenly cut workers resume that file up to the reference's absolute step cap
    resumed = _kh_launch(tmp_path / "three", STEPS, workers=3, cuts=[[10, 21], []], checkpoint=partial.final)
    assert resumed.backend == backend
    assert resumed.exits == {0: 0, 1: 0, 2: 0}
    with h5py.File(resumed.final, "r") as fr, h5py.File(reference, "r") as fs:
        assert fr["level_0"].attrs["time"] == fs["level_0"].attrs["time"], "the continuation ends at the reference's final time"
        assert int(fr["level_0"].attrs["iteration"]) == STEPS
    _same_state(resumed.final, reference, "resumed on three workers")


def test_trouble_on_one_side_of_a_cut_matches_the_one_worker_launch(tmp_path: Path) -> None:
    """a troubled cell in the column against the cut, its neighbor across the cut clean: both
    workers take the first-order flux on the shared face, so two workers equal one bitwise and
    the corrected run differs from the clean one."""
    cell = (RESOLUTION[0] // 2 - 1, RESOLUTION[1] // 3)
    inject = {"SIMBI_FABRIC_INJECT": f"trouble:3:0:{cell[0]}:{cell[1]}"}
    clean = _kh_launch(tmp_path / "clean", STEPS, workers=1, shape=(1, 1))
    reference = _kh_launch(tmp_path / "one", STEPS, workers=1, shape=(1, 1), env=inject)
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1), env=inject)
    with h5py.File(clean.final, "r") as fc, h5py.File(reference.final, "r") as fr:
        xs, ys = _interior(fc), _interior(fr)
        assert any(not np.array_equal(xs[name], ys[name]) for name in xs), (
            "the troubled cell left the one-worker run unchanged; the gate is vacuous"
        )
    assert launched.backend == reference.backend
    _same_state(launched.final, reference.final, "two workers, trouble against the cut")


def test_a_ppm_launch_matches_the_single_grid_ppm_run(tmp_path: Path) -> None:
    """the requested reconstruction reaches the workers: a ppm launch equals a ppm single-grid
    run, and differs from the plm reference."""
    reference, backend = _reference(tmp_path / "single", STEPS, reconstruction="ppm")
    plm, _ = _reference(tmp_path / "plm", STEPS)
    with h5py.File(reference, "r") as fp, h5py.File(plm, "r") as fl:
        assert fp["level_0"].attrs["time"] != fl["level_0"].attrs["time"], "ppm and plm references coincide; the gate would be vacuous"
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1), flags=["--reconstruction", "ppm"])
    assert launched.backend == backend
    _same_state(launched.final, reference, "ppm on two workers")


@ph.local_only
def test_the_layout_checkpoint_directory_is_where_the_files_land(tmp_path: Path) -> None:
    # the local launcher's layout names the directory; the scheduler placement's own layout
    # always names one
    reference, _ = _reference(tmp_path / "single", STEPS)
    directory = tmp_path / "elsewhere"
    layout = _layout(tmp_path / "two.toml", workers=2, shape=(2, 1), directory=directory)
    launched = _launch(tmp_path / "two", layout, STEPS, workers=2, output=directory, flags=_mode_flags(ph.BACKEND), env=ph.environment())
    assert launched.final.parent == directory
    assert not (tmp_path / "two").exists() or not list((tmp_path / "two").glob("*.h5")), "files landed in the problem's data directory"
    assert not list(directory.glob(".rendezvous-*")), "the rendezvous file was left behind"
    _same_state(launched.final, reference, "checkpoint directory")


@ph.local_only
def test_a_failed_spawn_terminates_the_workers_already_started(tmp_path: Path, monkeypatch) -> None:
    """the second spawn fails: the first worker is terminated and reaped, and no rendezvous
    file remains."""
    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def popen(cmd, *args, **kwargs):
        if started:
            raise OSError("no more processes")
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"])
        started.append(proc)
        return proc

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    layout = launcher.Layout(workers=2, cuts=[[16], []], owner=[0, 1])
    with pytest.raises(OSError):
        launcher.spawn_workers(layout, ["launch", "x.py"], str(tmp_path / "out"))
    assert len(started) == 1
    assert started[0].poll() is not None, "the started worker is still running"
    assert not list((tmp_path / "out").glob(".rendezvous-*"))


def _layout_text(partition: str, workers: int = 3) -> str:
    return f"[execution]\nworkers = {workers}\n\n[partition]\n{partition}\n"


def test_a_layout_names_the_worker_of_each_tile(tmp_path: Path) -> None:
    """`[partition] owner` assigns each tile, in tile order, to a worker; without it tile `k`
    goes to worker `k` and the tile count equals the worker count."""
    path = tmp_path / "layout.toml"
    path.write_text(_layout_text("cuts = [[16], [16]]\nowner = [2, 0, 0, 1]"))
    layout = launcher.Layout.from_file(str(path), RESOLUTION)
    assert (layout.workers, layout.tiles, layout.owner, layout.assigned) == (3, 4, [2, 0, 0, 1], True)
    flags = launcher.worker_flags(layout, 1, tmp_path / "r", 7, tmp_path)
    assert flags[flags.index("--owner") + 1] == "2,0,0,1" and flags[flags.index("--workers") + 1] == "3"
    # the assignment is a flat cpu launch's
    layout.require_admitted_assignment(gpu=False, refined=False)
    with pytest.raises(ValueError, match="a gpu launch places tile k on worker k"):
        layout.require_admitted_assignment(gpu=True, refined=False)
    with pytest.raises(ValueError, match="a refined launch places tile k on worker k"):
        layout.require_admitted_assignment(gpu=False, refined=True)
    # without the key: tile k on worker k, on every backend
    path.write_text(_layout_text("cuts = [[10, 20], []]"))
    default = launcher.Layout.from_file(str(path), RESOLUTION)
    assert (default.owner, default.assigned) == ([0, 1, 2], False)
    default.require_admitted_assignment(gpu=True, refined=True)
    # and the map of tile k on worker k written out is that same placement
    path.write_text(_layout_text("cuts = [[10, 20], []]\nowner = [0, 1, 2]"))
    written = launcher.Layout.from_file(str(path), RESOLUTION)
    assert written.owner == default.owner and not written.assigned
    written.require_admitted_assignment(gpu=True, refined=True)


@pytest.mark.parametrize(
    ("cells", "workers", "cuts"),
    [
        # one worker holds the whole grid
        ((32, 32), 1, [[], []]),
        # a square cut in two: either axis puts 32 faces on the cut, the first axis is taken
        ((32, 32), 2, [[16], []]),
        # the cut across the short side of a long grid: 16 faces against 64
        ((64, 16), 2, [[32], []]),
        ((16, 64), 2, [[], [32]]),
        # four tiles of a square: 2 x 2 puts 64 faces on cuts, a strip of four 96
        ((32, 32), 4, [[16], [16]]),
        # a prime count is a strip, its widths 10, 11, 11
        ((32, 32), 3, [[10, 21], []]),
        # six tiles of a box: 3 x 2 x 1 on the first two axes
        ((24, 24, 24), 6, [[8, 16], [12], []]),
        ((30,), 4, [[7, 15, 22]]),
    ],
)
def test_a_layout_without_a_partition_takes_the_cuts_with_the_fewest_faces(tmp_path: Path, cells, workers: int, cuts) -> None:
    assert launcher.automatic_cuts(cells, workers) == cuts
    # every tile holds a cell along every axis and the tiles number the workers
    for n, axis in zip(cells, cuts):
        edges = [0, *axis, n]
        assert all(b > a for a, b in zip(edges, edges[1:])), f"an empty tile on an axis of {n} cells: {axis}"
    # the faces on the chosen cuts against every other shape of that many tiles
    def faces(shape):
        return sum((count - 1) * int(np.prod(cells)) // n for count, n in zip(shape, cells))
    chosen = tuple(len(axis) + 1 for axis in cuts)
    fitting = [s for s in launcher.tile_shapes(workers, len(cells)) if all(c <= n for c, n in zip(s, cells))]
    assert chosen in fitting and int(np.prod(chosen)) == workers
    assert all(faces(chosen) <= faces(s) for s in fitting), f"{chosen} against {fitting}"
    # through the layout file: the file that names the workers alone is the file that names
    # those cuts, apart from saying who chose them
    path = tmp_path / "layout.toml"
    path.write_text(f"[execution]\nworkers = {workers}\n")
    bare = launcher.Layout.from_file(str(path), cells)
    path.write_text(f"[execution]\nworkers = {workers}\n\n[partition]\ncuts = {cuts}\n")
    explicit = launcher.Layout.from_file(str(path), cells)
    assert (bare.cuts, bare.owner, bare.tiles, bare.assigned) == (explicit.cuts, explicit.owner, workers, False)
    assert bare.chosen and not explicit.chosen
    assert "partition=chosen for the fewest cell faces on cuts" in bare.explanation()
    assert "partition=named by the layout" in explicit.explanation()


def test_more_workers_than_a_grid_has_tiles_for_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="7 workers do not factor into one tile each on a grid of 4 x 6 cells"):
        launcher.automatic_cuts((4, 6), 7)
    # 5 x 5 tiles fit a 5 x 5 grid; 25 workers on 4 x 6 cells fit no shape
    assert launcher.automatic_cuts((5, 5), 25) == [[1, 2, 3, 4], [1, 2, 3, 4]]
    with pytest.raises(ValueError, match="25 workers do not factor"):
        launcher.automatic_cuts((4, 6), 25)
    # through the command: the refusal by name, a nonzero exit, and no worker process
    path = tmp_path / "layout.toml"
    path.write_text("[execution]\nworkers = 37\n")
    done = subprocess.run(
        [sys.executable, "-m", "simbi.cli", "launch", SCRIPT, "--layout", str(path), "--data-directory", str(tmp_path / "out"),
         "--resolution", ",".join(str(r) for r in RESOLUTION), "--max-steps", "1"],
        capture_output=True, text=True, timeout=120,
    )
    said = " ".join((done.stdout + done.stderr).split())
    assert done.returncode != 0 and "37 workers do not factor into one tile each on a grid of 32 x 32 cells" in said, said[-600:]
    assert not EXIT.findall(done.stdout), "a worker ran under a refused layout"
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.h5"))


LAYOUT_LINE = re.compile(r"SIMBI launch layout: workers=(\d+) tiles=([\dx ]+) cuts=\[([^\]]*)\] partition=(.+)")


def test_a_launch_on_the_chosen_partition_matches_the_single_grid_and_its_explicit_layout(tmp_path: Path) -> None:
    """a layout that names three workers and no partition: the launcher cuts the square into a
    strip of widths 10, 11, 11, says so under --explain-plan, and the launch writes the state
    the one grid writes and the state the layout that names those cuts writes"""
    reference, backend = _reference(tmp_path / "single", STEPS)
    chosen = _kh_launch(tmp_path / "chosen", STEPS, workers=3, flags=["--explain-plan"])
    explicit = _kh_launch(tmp_path / "explicit", STEPS, workers=3, cuts=[[10, 21], []], flags=["--explain-plan"])
    assert chosen.backend == backend == explicit.backend
    said = LAYOUT_LINE.findall(chosen.stderr)
    assert said == [("3", "3 x 1", "10,21; ", "chosen for the fewest cell faces on cuts")], f"the launch explains its layout as {said}"
    assert LAYOUT_LINE.findall(explicit.stderr) == [("3", "3 x 1", "10,21; ", "named by the layout")]
    # the launcher names the resources it resolved once, beside the layout: a count of cpus
    # with its source and the thread-pool request as it stands
    resources = re.findall(r"SIMBI launch resources: ranks=.+ rank=.+ cpus=(\d+) \((affinity|host count)\) devices=.+ RAYON_NUM_THREADS=(.+)", chosen.stderr)
    assert len(resources) == 1 and int(resources[0][0]) >= 1, f"the launch explains its resources as {resources}:\n{chosen.stderr[-1500:]}"
    requested = os.environ.get("RAYON_NUM_THREADS")
    share = max(1, int(resources[0][0]) // 3)
    assert resources[0][2] == (f"unset; the launcher sets {share} for each of 3 cpu workers" if not requested else f"{int(requested)} requested"), resources
    # the workers hold the tiles the line names: the same placement digest in both launches
    placed = lambda run: sorted(re.findall(r"SIMBI launch placement: worker=(\d+)/3 tiles=(\d+) placement=([0-9a-f]{16})", run.stderr))
    assert len(placed(chosen)) == 3 and placed(chosen) == placed(explicit), f"{placed(chosen)} against {placed(explicit)}"
    _same_state(chosen.final, reference, "three workers on the chosen cuts")
    assert_same_checkpoint(chosen.final, explicit.final, "the chosen cuts against the layout that names them")


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        ("cuts = [[16], [16]]", "4 tiles and the layout 3 workers"),
        ("cuts = [[16], [16]]\nowner = [0, 1, 2]", "owner names 3 tiles; the partition has 4"),
        ("cuts = [[16], [16]]\nowner = [0, 1, 2, 3]", "owner names worker 3; the layout has workers 0 to 2"),
        ("cuts = [[16], [16]]\nowner = [0, 1, -1, 2]", "owner names worker -1"),
        ("cuts = [[16], [16]]\nowner = [0, 1, 1, 0]", "owner gives worker 2 no tile"),
        ("cuts = [[16], [16]]\nowner = [0, 1.0, 2, 0]", "give one integer worker per tile"),
        ("cuts = [[16], [16]]\nowner = [0, true, 2, 0]", "give one integer worker per tile"),
        ("cuts = [[16], [16]]\nowner = [[0, 1], [2, 0]]", "give one integer worker per tile"),
        ("cuts = [[16], [16]]\nowner = \"0,1,2,0\"", "give one integer worker per tile"),
    ],
)
def test_a_malformed_owner_map_is_refused_before_any_worker_starts(tmp_path: Path, monkeypatch, partition: str, message: str) -> None:
    path = tmp_path / "layout.toml"
    path.write_text(_layout_text(partition))
    with pytest.raises(ValueError, match=message):
        launcher.Layout.from_file(str(path), RESOLUTION)
    # through the command: the refusal by name, a nonzero exit, and no worker process
    done = subprocess.run(
        [sys.executable, "-m", "simbi.cli", "launch", SCRIPT, "--layout", str(path), "--data-directory", str(tmp_path / "out"),
         "--resolution", ",".join(str(r) for r in RESOLUTION), "--max-steps", "1"],
        capture_output=True, text=True, timeout=120,
    )
    said = " ".join((done.stdout + done.stderr).split())
    assert done.returncode != 0 and message in said, said[-2000:]
    assert "launch: worker" not in done.stdout and not list((tmp_path / "out").glob("*")), "a worker started under a refused layout"


@ph.local_only
def test_a_terminated_launcher_ends_its_workers(tmp_path: Path) -> None:
    """SIGTERM to a running launcher terminates every worker and removes the rendezvous file."""
    layout = _layout(tmp_path / "two.toml", workers=2, shape=(2, 1))
    cmd = _launch_command(tmp_path / "two", layout, steps=0)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    pids: list[int] = []
    deadline = time.monotonic() + 60
    while len(pids) < 2 and time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        m = re.search(r"launch: worker (\d+) pid (\d+)", line)
        if m:
            pids.append(int(m.group(2)))
    assert len(pids) == 2, "the launcher did not report two worker pids"
    time.sleep(1.0)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    proc.stdout.close()
    assert proc.returncode != 0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        if not alive:
            break
        time.sleep(0.1)
    assert not alive, f"workers {alive} survived the launcher"
    assert not list((tmp_path / "two").glob(".rendezvous-*")), "the rendezvous file was left behind"


def _problem_dict(**kwargs) -> dict:
    return to_execution_dict(KelvinHelmholtz(resolution=RESOLUTION, data_directory="/tmp/digest", **kwargs))


def test_the_configuration_digest_is_canonical() -> None:
    """equal configurations hash identically whatever the insertion order, at every depth; a
    resolved numerical parameter changes the digest; an unsupported value is refused."""
    backend = _load_backend("cpu")
    base = _problem_dict()
    reordered = {k: base[k] for k in reversed(list(base))}
    for key, value in list(reordered.items()):
        if isinstance(value, dict):
            reordered[key] = {k: value[k] for k in reversed(list(value))}
    assert backend.config_digest(base) == backend.config_digest(reordered)
    assert backend.config_digest(base) == backend.config_digest(_problem_dict()), "a rebuilt configuration hashes the same"
    changed = _problem_dict(cfl_number=0.05)
    assert backend.config_digest(base) != backend.config_digest(changed)
    tampered = dict(base)
    tampered["adiabatic_index"] = base["adiabatic_index"] * (1 + 1e-12)
    assert backend.config_digest(base) != backend.config_digest(tampered), "a one-ulp-scale change is a different configuration"
    unsupported = dict(base)
    unsupported["custom_params"] = object()
    with pytest.raises(ValueError, match="unsupported type"):
        backend.config_digest(unsupported)


@ph.local_only
def test_workers_with_different_resolved_parameters_refuse_to_rendezvous(tmp_path: Path) -> None:
    """two workers of one session started by hand with different cfl numbers: the handshake
    refuses the session as a configuration disagreement and both exit nonzero."""
    out = tmp_path / "out"
    out.mkdir()
    rendezvous = out / ".rendezvous-test"
    common = [
        sys.executable, "-m", "simbi.cli", "launch", SCRIPT,
        "--max-steps", "2", "--resolution", ",".join(str(r) for r in RESOLUTION),
        "--data-directory", str(out), "--checkpoint-interval", "1e9",
        "--workers", "2", "--rendezvous", str(rendezvous), "--credential", "12345",
        "--owner", "0,1", "--cuts", "16;", "--staging-cells", "131072",
    ]
    a = subprocess.Popen([*common, "--worker", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    b = subprocess.Popen([*common, "--worker", "1", "--cfl-number", "0.05"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    _, err_a = a.communicate(timeout=120)
    _, err_b = b.communicate(timeout=120)
    assert a.returncode != 0 and b.returncode != 0, f"worker exits {a.returncode}, {b.returncode}"
    assert "build or configuration disagreement" in err_a, err_a[-2000:]
    assert not list(out.glob("*.h5")), "a worker wrote output before the session was admitted"


def _lan_address() -> str | None:
    """an address of this host that is not loopback, if it has one."""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            address = probe.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


@ph.local_only
def test_workers_rendezvous_over_a_non_loopback_address(tmp_path: Path) -> None:
    """the layout binds every worker on all interfaces and advertises this host's address:
    the rendezvous file carries that address, and the run equals the reference."""
    address = _lan_address()
    if address is None:
        pytest.skip("this host has no non-loopback address")
    reference, _ = _reference(tmp_path / "single", STEPS)
    layout = tmp_path / "lan.toml"
    layout.write_text(
        "[execution]\nworkers = 2\nbind = \"0.0.0.0\"\n"
        f'advertise = "{address}"\n\n[partition]\nshape = [2, 1]\n\n[checkpoint]\nstaging_mb = 1\n'
        "keep_rendezvous = true\n"
    )
    out = tmp_path / "lan"
    launched = _launch(out, layout, STEPS, workers=2, flags=_mode_flags(ph.BACKEND), env=ph.environment())
    _same_state(launched.final, reference, "non-loopback rendezvous")
    kept = sorted(out.glob(".rendezvous-*.kept"))
    assert kept, "the rendezvous record was not kept for inspection"
    first = kept[0].read_text().splitlines()[0]
    assert first.startswith(address + ":"), f"the coordinator advertised {first!r}, expected {address}"


@ph.local_only
def test_scheduler_started_workers_rendezvous_through_the_restricted_file(tmp_path: Path) -> None:
    """two workers started as a scheduler would, with rank and size in the environment and no
    launcher parent: the coordinator writes its advertised address and a fresh credential into
    a rendezvous file readable by its owner alone, the other worker reads it, and the run
    equals the reference."""
    reference, _ = _reference(tmp_path / "single", STEPS)
    out = tmp_path / "sched"
    layout = tmp_path / "sched.toml"
    layout.write_text(
        "[execution]\nmode = \"scheduler\"\nworkers = 2\n\n[partition]\nshape = [2, 1]\n\n"
        f'[checkpoint]\nstaging_mb = 1\ndirectory = "{out}"\nkeep_rendezvous = true\n'
    )
    cmd = [
        sys.executable, "-m", "simbi.cli", "launch", SCRIPT, "--layout", str(layout),
        "--max-steps", str(STEPS), "--resolution", ",".join(str(r) for r in RESOLUTION),
        "--data-directory", str(tmp_path / "ignored"), "--checkpoint-interval", "1e9",
        *_mode_flags(ph.BACKEND),
    ]
    procs = []
    for rank in range(2):
        env = dict(ph.environment(), SLURM_PROCID=str(rank), SLURM_NTASKS="2")
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
    errs = [p.communicate(timeout=300)[1] for p in procs]
    for rank, (p, err) in enumerate(zip(procs, errs)):
        assert p.returncode == 0, f"scheduler-started worker {rank} failed:\n{err[-3000:]}"
    finals = sorted(out.glob("*final*.h5"))
    assert len(finals) == 1, f"expected one final checkpoint in {out}, found {finals}"
    assert not list((tmp_path / "ignored").glob("*.h5")), "the layout's directory was not honored"
    kept = out / ".rendezvous.kept"
    assert kept.exists(), "the rendezvous record was not kept for inspection"
    assert (kept.stat().st_mode & 0o777) == 0o600, "the rendezvous file is not owner-only"
    lines = kept.read_text().splitlines()
    assert len(lines) == 2 and int(lines[1]) != 0, "the file carries the address and a credential"
    _same_state(finals[0], reference, "scheduler-started workers")


@ph.local_only
def test_the_guard_kills_its_own_descendants_alone() -> None:
    """a bystander started outside the guarded root survives a trip; the root's descendants
    end."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    root = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time\nps = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']) for _ in range(4)]\ntime.sleep(30)"]
    )
    try:
        with ProcessGuard(limit=2, root=root.pid) as guard:
            deadline = time.monotonic() + 10
            while not guard.tripped and time.monotonic() < deadline:
                time.sleep(0.05)
        assert guard.tripped and guard.peak >= 3
        time.sleep(0.3)
        assert not descendants(root.pid), "the guarded descendants survived"
        assert bystander.poll() is None, "the guard reached a process outside its root"
    finally:
        for p in (root, bystander):
            p.kill()
            p.wait()


# -----------------------------------------------------------------------------
# ideal newtonian MHD through the public path. the orszag-tang vortex corrects nothing by
# itself; the correction-active arm raises the troubled flag on one physical cell against
# the cut at a named step and audits the shared faces after every exchange.
# -----------------------------------------------------------------------------

MHD_SCRIPT = str(Path(NewtonianOrszagTang.__module__.replace(".", "/") + ".py"))
MHD_RESOLUTION = (32, 32)
MHD_STEPS = 8
MHD_REFERENCE_SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
out, steps, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
runner.run(NewtonianOrszagTang(resolution=({rx}, {ry}, 1), data_directory=out, checkpoint_interval=1e9), compute_mode=mode, max_steps=steps)
"""


def _mhd_reference(out: Path, steps: int) -> Path:
    return _snippet_reference(MHD_REFERENCE_SNIPPET.format(rx=MHD_RESOLUTION[0], ry=MHD_RESOLUTION[1]), out, steps)


def _mhd_launch(out: Path, steps: int, workers: int, **kwargs) -> Launched:
    """the orszag-tang vortex at MHD_RESOLUTION through `_session`"""
    return _session(MHD_SCRIPT, f"{MHD_RESOLUTION[0]},{MHD_RESOLUTION[1]},1", out, steps, workers, **kwargs)


def _max_div_b(path: Path) -> float:
    """the largest |div B| over the cells of a checkpoint from its staggered faces."""
    with h5py.File(path, "r") as f:
        b1 = f["level_0/partition_0/hydro/magnetic/B1/data"][()]
        b2 = f["level_0/partition_0/hydro/magnetic/B2/data"][()]
    ny, nx1 = b1.shape
    nx = nx1 - 1
    assert b2.shape == (ny + 1, nx), f"face shapes {b1.shape}, {b2.shape}"
    h = 1.0 / nx
    div = (b1[:, 1:] - b1[:, :-1]) / h + (b2[1:, :] - b2[:-1, :]) / h
    return float(abs(div).max())


def test_a_magnetized_launch_matches_the_single_grid_run(tmp_path: Path) -> None:
    reference = _mhd_reference(tmp_path / "single", MHD_STEPS)
    launched = _mhd_launch(tmp_path / "two", MHD_STEPS, workers=2, shape=(2, 1))
    with h5py.File(reference, "r") as f:
        assert "level_0/partition_0/hydro/magnetic/B1/data" in f, "the reference carries no staggered faces"
    _same_state(launched.final, reference, "two magnetized workers")
    assert _max_div_b(launched.final) < 1e-10


def test_a_magnetized_launch_resumed_onto_three_uneven_workers_matches(tmp_path: Path) -> None:
    reference = _mhd_reference(tmp_path / "single", MHD_STEPS)
    partial = _mhd_launch(tmp_path / "first", MHD_STEPS // 2, workers=2, shape=(2, 1))
    with h5py.File(partial.final, "r") as f:
        written_at = int(f["level_0"].attrs["iteration"])
    assert 0 < written_at < MHD_STEPS
    resumed = _mhd_launch(tmp_path / "three", MHD_STEPS, workers=3, cuts=[[10, 21], []], checkpoint=partial.final)
    with h5py.File(resumed.final, "r") as fr, h5py.File(reference, "r") as fs:
        assert fr["level_0"].attrs["time"] == fs["level_0"].attrs["time"]
        assert int(fr["level_0"].attrs["iteration"]) == MHD_STEPS
    _same_state(resumed.final, reference, "magnetized, resumed on three workers")
    assert _max_div_b(resumed.final) < 1e-10


def test_a_magnetized_launch_with_a_correction_against_the_cut_matches_one_worker(tmp_path: Path) -> None:
    """the flag raised on the cell against the cut at step 3 in the predictor, on whichever
    worker holds it, with the shared faces audited after every exchange: two workers equal one
    worker under the same flag, and the flag changed the run."""
    clean = _mhd_launch(tmp_path / "clean", MHD_STEPS, workers=1, shape=(1, 1))
    inject = {"SIMBI_FABRIC_INJECT": f"trouble:3:0:{MHD_RESOLUTION[0] // 2 - 1}:{MHD_RESOLUTION[1] // 3}", "SIMBI_FABRIC_AUDIT": "all"}
    reference = _mhd_launch(tmp_path / "one", MHD_STEPS, workers=1, shape=(1, 1), env=inject)
    launched = _mhd_launch(tmp_path / "two", MHD_STEPS, workers=2, shape=(2, 1), env=inject)
    with h5py.File(clean.final, "r") as fc, h5py.File(reference.final, "r") as fr:
        xs, ys = _interior(fc), _interior(fr)
        assert any(not np.array_equal(xs[name], ys[name]) for name in xs), "the flag left the one-worker run unchanged; the gate is vacuous"
    _same_state(launched.final, reference.final, "two magnetized workers, trouble against the cut")
    assert _max_div_b(launched.final) < 1e-10


def _mhd_refused(out: Path, workers: int, shape, args: list[str], env: dict[str, str] | None = None) -> ph.Launch:
    """a magnetized launch on the session's backend and placement expected to fail, its output kept"""
    full = ["--resolution", f"{MHD_RESOLUTION[0]},{MHD_RESOLUTION[1]},1", "--checkpoint-interval", "1e9", *args]
    return ph.launch(MHD_SCRIPT, out, workers, shape=shape, args=full, env=dict(ph.environment(), **(env or {})), timeout=600, expect_ok=False)


def test_a_shared_face_mismatch_exits_every_worker_and_publishes_no_checkpoint(tmp_path: Path) -> None:
    """worker 1's opening copy of a shared face moved by a unit in the last place after step
    3: the audit before the next checkpoint names it, every worker exits nonzero, and no
    checkpoint is published."""
    out = tmp_path / "two"
    run = _mhd_refused(out, 2, (2, 1), ["--max-steps", str(MHD_STEPS)], env={"SIMBI_FABRIC_INJECT": "face:1:3"})
    assert run.returncode != 0, f"the launch succeeded:\n{run.stdout}"
    assert sorted(run.exits) == [0, 1] and all(c != 0 for c in run.exits.values()), f"worker exit codes {run.exits}"
    # the terminal wraps a long checkpoint path and the audit message at the display width.
    reason = " ".join(run.stderr.split())
    assert "shared-face mismatch on bface0 across axis 0" in reason, run.stderr
    assert "tile TileId(0) holds" in reason and "tile TileId(1) holds" in reason, run.stderr
    # the checkpoint of the primed state, written before the march, is the only file: no
    # checkpoint of a state after the perturbation, the final one included, was published
    published = sorted(out.glob("*.h5"))
    assert len(published) == 1 and "final" not in published[0].name, f"published: {published}"
    with h5py.File(published[0], "r") as f:
        assert int(f["level_0"].attrs["iteration"]) == 0, "a checkpoint after the perturbation was published"


@pytest.mark.parametrize(
    ("region", "reason"),
    [([0.25, 0.75, 0.25, 0.75, 0.0, 0.5], "a refined patch on the periodic face of axis 2 with mesh refinement")],
)
def test_out_of_scope_problems_are_refused_by_name(tmp_path: Path, region: list[float], reason: str) -> None:
    # the 3d vortex's fine box narrowed along z to reach the periodic z face without spanning the
    # axis, so it has a face on the domain's seam; a layout cutting z alone makes the refusal the
    # scope's
    script = tmp_path / "one_sided_vortex.py"
    script.write_text(
        "from typing import Annotated\n"
        "from simbi import ProblemParam\n"
        f"from {RefinedMhd3D.__module__} import RefinedMhd3D\n\n\n"
        "class OneSided(RefinedMhd3D):\n"
        f"    refinement_regions: Annotated[list[list[float]], ProblemParam([{region!r}], description='r')]\n"
    )
    out = tmp_path / "out"
    env = dict(ph.environment(), PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    run = ph.launch(script, out, 2, shape=(1, 1, 2), args=["--max-steps", "1", "--checkpoint-interval", "1e9"], env=env, timeout=600, expect_ok=False)
    assert run.returncode != 0, f"the launch succeeded:\n{run.stdout}"
    # the traceback renderer wraps a long message across lines
    assert f"{reason} is outside the distributed first release" in " ".join(run.stderr.split()), run.stderr
    assert not (out.exists() and list(out.glob("*.h5"))), "a checkpoint was published"


def test_a_magnetized_launch_refuses_the_numerics_its_substrate_has_no_door_for(tmp_path: Path) -> None:
    """a magnetized run installs the limiter, the solver and the edge EMF; a request for a
    reconstruction, a flattening or an equation of state it cannot install is refused by
    name rather than ignored, so a comparison never appears to exercise it."""
    # a synge equation of state is refused by the problem's own validation before the launch
    # scope sees it, so the reconstruction request is the one that reaches the scope
    for flags, reason in [(["--reconstruction", "ppm"], "ppm reconstruction is wired for the newtonian (adiabatic ideal-gas) regime only; got 'nmhd'")]:
        out = tmp_path / reason.split()[0]
        run = _mhd_refused(out, 2, (2, 1), ["--max-steps", "1", *flags])
        assert run.returncode != 0, f"the launch succeeded with {flags}:\n{run.stdout}"
        # the error printer wraps long messages at the terminal width
        flat = " ".join(run.stderr.split())
        assert reason in flat, run.stderr


REPORT_LINE = re.compile(r"SIMBI launch: worker=(\d+)/\d+ steps=(\d+) rejections=(\d+)")


def _rejections(stderr: str) -> set[int]:
    """the rejection counts the workers report"""
    return {int(r) for _, _, r in REPORT_LINE.findall(stderr)}


def test_a_rejection_on_one_worker_rolls_every_worker_back(tmp_path: Path) -> None:
    """a rejection forced on worker 1 at step 5 in the corrector: two workers reach the state
    one worker reaches under the same rejection, both count it, and the rejection changed the
    run. the replay starts from the step entry on every worker, which the worker-level gate
    establishes against a clean run on the accepted timestep sequence."""
    clean = _kh_launch(tmp_path / "clean", STEPS, workers=1, shape=(1, 1))
    assert _rejections(clean.stderr) == {0}
    reference = _kh_launch(tmp_path / "one", STEPS, workers=1, shape=(1, 1), env={"SIMBI_FABRIC_INJECT": "reject:0:5:1"})
    assert _rejections(reference.stderr) == {1}, "the one-worker run did not count its rejection"
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1), env={"SIMBI_FABRIC_INJECT": "reject:1:5:1"})
    assert _rejections(launched.stderr) == {1}, "a worker did not count the rejection"
    with h5py.File(clean.final, "r") as fc, h5py.File(reference.final, "r") as fr:
        xs, ys = _interior(fc), _interior(fr)
        assert any(not np.array_equal(xs[name], ys[name]) for name in xs), "the rejection left the run unchanged; the gate is vacuous"
    _same_state(launched.final, reference.final, "two workers, rejection on worker 1")


# the backends a gate of an importing module parametrizes over; the gates here run on the
# session's backend
MODES = ["cpu", pytest.param("gpu", marks=needs_gpu)]


@pytest.mark.parametrize("magnetized", [False, True], ids=["hydro", "mhd"])
def test_a_rejection_on_one_worker_replays_every_worker_against_the_capped_clean_launch(tmp_path: Path, magnetized: bool) -> None:
    """a rejection forced on worker 1 at step 5 in the corrector replays the step on every
    worker from its entry: the conserved state, and on a magnetized store the cell field and the
    staggered faces. the launch stops after that step. every worker counts the one rejection, and
    the state equals the clean two-worker launch whose step 5 is capped at the timestep the
    replay accepted (no rejection there, the same accepted timestep sequence entered from a state
    no rollback touched), bit for bit with the faces, the clock and the metadata; it also equals
    one worker under the same rejection."""
    rejected_step = 5
    steps = rejected_step + 1

    def launch(out: Path, workers: int, inject: str | None) -> tuple[Path, dict[int, int]]:
        env = {} if inject is None else {"SIMBI_FABRIC_INJECT": inject}
        shape = (workers, 1)
        run = _mhd_launch(out, steps, workers, shape=shape, env=env) if magnetized else _kh_launch(out, steps, workers, shape=shape, env=env)
        reports = {int(w): (int(n), int(r)) for w, n, r in REPORT_LINE.findall(run.stderr)}
        assert sorted(reports) == list(range(workers)), f"the workers reported {reports}"
        assert all(n == steps for n, _ in reports.values()), f"the workers accepted {reports} steps, expected {steps}"
        with h5py.File(run.final, "r") as f:
            assert int(f["level_0"].attrs["iteration"]) == steps, "the launch did not stop after the replayed step"
            if magnetized:
                assert "level_0/partition_0/hydro/magnetic/B1/data" in f, "the checkpoint carries no staggered faces"
        return run.final, {w: r for w, (_, r) in reports.items()}

    launched, launched_rejections = launch(tmp_path / "two", 2, f"reject:1:{rejected_step}:1")
    assert launched_rejections == {0: 1, 1: 1}, f"rejections per worker {launched_rejections}: a worker kept out of the rollback"
    clean, clean_rejections = launch(tmp_path / "clean", 2, None)
    assert clean_rejections == {0: 0, 1: 0}
    with h5py.File(launched, "r") as fr, h5py.File(clean, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), "the rejection left the timestep unreduced; the replay is never exercised"
    capped, capped_rejections = launch(tmp_path / "capped", 2, f"cap:{rejected_step}:{int(np.float64(accepted).view(np.uint64))}")
    assert capped_rejections == {0: 0, 1: 0}, "the capped control rejected a step"
    with h5py.File(capped, "r") as f:
        assert float(f["level_0"].attrs["dt"]) == accepted, "the capped control's last step took another timestep"
    _same_state(launched, capped, "two workers, rejection on worker 1, against the capped clean launch")
    reference, reference_rejections = launch(tmp_path / "one", 1, f"reject:0:{rejected_step}:1")
    assert reference_rejections == {0: 1}, "the one-worker run did not count its rejection"
    _same_state(launched, reference, "two workers, rejection on worker 1, against one worker")

# -----------------------------------------------------------------------------
# relativistic hydro through the public path, on the two-dimensional riemann problem of
# ram44. the correction-active arm raises the flag on one cell against the cut; the
# rejection arm forces one on worker 1 and compares with one worker under the same one.
# -----------------------------------------------------------------------------

RHD_SCRIPT = str(Path(Ram44.__module__.replace(".", "/") + ".py"))
RHD_RESOLUTION = (32, 32)
RHD_STEPS = 8
RHD_REFERENCE_SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.srhd.ram44 import Ram44
out, steps, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
runner.run(Ram44(resolution=({rx}, {ry}), data_directory=out, checkpoint_interval=1e9), compute_mode=mode, max_steps=steps)
"""


def _rhd_reference(out: Path, steps: int) -> Path:
    return _snippet_reference(RHD_REFERENCE_SNIPPET.format(rx=RHD_RESOLUTION[0], ry=RHD_RESOLUTION[1]), out, steps)


def _rhd_launch(out: Path, steps: int, workers: int, **kwargs) -> tuple[Path, set[int]]:
    """the ram44 riemann problem at RHD_RESOLUTION through `_session`: its final checkpoint and
    the rejection counts the workers report"""
    run = _session(RHD_SCRIPT, f"{RHD_RESOLUTION[0]},{RHD_RESOLUTION[1]}", out, steps, workers, **kwargs)
    return run.final, _rejections(run.stderr)


def test_a_relativistic_launch_matches_the_single_grid_run(tmp_path: Path) -> None:
    reference = _rhd_reference(tmp_path / "single", RHD_STEPS)
    launched, _ = _rhd_launch(tmp_path / "two", RHD_STEPS, workers=2, shape=(2, 1))
    _same_state(launched, reference, "two relativistic workers")


def test_a_relativistic_launch_resumed_onto_three_uneven_workers_matches(tmp_path: Path) -> None:
    reference = _rhd_reference(tmp_path / "single", RHD_STEPS)
    partial, _ = _rhd_launch(tmp_path / "first", RHD_STEPS // 2, workers=2, shape=(2, 1))
    with h5py.File(partial, "r") as f:
        written_at = int(f["level_0"].attrs["iteration"])
    assert 0 < written_at < RHD_STEPS
    resumed, _ = _rhd_launch(tmp_path / "three", RHD_STEPS, workers=3, cuts=[[10, 21], []], checkpoint=partial)
    with h5py.File(resumed, "r") as fr, h5py.File(reference, "r") as fs:
        assert fr["level_0"].attrs["time"] == fs["level_0"].attrs["time"]
        assert int(fr["level_0"].attrs["iteration"]) == RHD_STEPS
    _same_state(resumed, reference, "relativistic, resumed on three workers")


def test_a_relativistic_launch_with_a_correction_against_the_cut_matches_one_worker(tmp_path: Path) -> None:
    clean, _ = _rhd_launch(tmp_path / "clean", RHD_STEPS, workers=1, shape=(1, 1))
    inject = {"SIMBI_FABRIC_INJECT": f"trouble:3:0:{RHD_RESOLUTION[0] // 2 - 1}:{RHD_RESOLUTION[1] // 3}"}
    reference, _ = _rhd_launch(tmp_path / "one", RHD_STEPS, workers=1, shape=(1, 1), env=inject)
    launched, _ = _rhd_launch(tmp_path / "two", RHD_STEPS, workers=2, shape=(2, 1), env=inject)
    with h5py.File(clean, "r") as fc, h5py.File(reference, "r") as fr:
        xs, ys = _interior(fc), _interior(fr)
        assert any(not np.array_equal(xs[name], ys[name]) for name in xs), "the flag left the one-worker run unchanged; the gate is vacuous"
    _same_state(launched, reference, "two relativistic workers, trouble against the cut")


def test_a_relativistic_rejection_on_one_worker_rolls_every_worker_back(tmp_path: Path) -> None:
    clean, clean_rejections = _rhd_launch(tmp_path / "clean", RHD_STEPS, workers=1, shape=(1, 1))
    assert clean_rejections == {0}
    reference, reference_rejections = _rhd_launch(tmp_path / "one", RHD_STEPS, workers=1, shape=(1, 1), env={"SIMBI_FABRIC_INJECT": "reject:0:5:1"})
    assert reference_rejections == {1}
    launched, launched_rejections = _rhd_launch(tmp_path / "two", RHD_STEPS, workers=2, shape=(2, 1), env={"SIMBI_FABRIC_INJECT": "reject:1:5:1"})
    assert launched_rejections == {1}
    with h5py.File(clean, "r") as fc, h5py.File(reference, "r") as fr:
        xs, ys = _interior(fc), _interior(fr)
        assert any(not np.array_equal(xs[name], ys[name]) for name in xs), "the rejection left the run unchanged; the gate is vacuous"
    _same_state(launched, reference, "two relativistic workers, rejection on worker 1")


# -----------------------------------------------------------------------------
# user sources through the public path: the ordered-sources example carries two pointwise
# sources each tile evaluates at its own global coordinates.
# -----------------------------------------------------------------------------

SOURCES_SCRIPT = str(Path(OrderedSources.__module__.replace(".", "/") + ".py"))
SOURCES_RESOLUTION = (24, 16)
SOURCES_REFERENCE_SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.newtonian.ordered_sources import OrderedSources
out, steps, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
runner.run(OrderedSources(resolution=({rx}, {ry}), data_directory=out, checkpoint_interval=1e9), compute_mode=mode, max_steps=steps)
"""


def test_a_launch_with_user_sources_matches_the_single_grid_run(tmp_path: Path) -> None:
    snippet = SOURCES_REFERENCE_SNIPPET.format(rx=SOURCES_RESOLUTION[0], ry=SOURCES_RESOLUTION[1])
    reference = _snippet_reference(snippet, tmp_path / "single", STEPS)
    launched = _session(SOURCES_SCRIPT, f"{SOURCES_RESOLUTION[0]},{SOURCES_RESOLUTION[1]}", tmp_path / "two", STEPS, workers=2, shape=(2, 1))
    assert launched.exits == {0: 0, 1: 0}, f"worker exit codes {launched.exits}"
    _same_state(launched.final, reference, "two workers with user sources")


def test_a_final_checkpoint_after_a_cadence_checkpoint_of_the_same_step_is_published(tmp_path: Path) -> None:
    """an MHD launch writing a checkpoint every step up to its end time: the cadence checkpoint
    of the last step audits the shared faces, and the final checkpoint of that same step reuses
    the certification (its audit epoch is spent) in place of a second audit the fabric refuses;
    every worker exits zero and the final file equals the single-grid run. the run ends on its
    end time: the step that exhausts a step budget publishes through the final checkpoint alone."""
    end_time = 0.02
    out = tmp_path / "two"
    launched = _mhd_launch(out, 0, workers=2, shape=(2, 1), interval=1e-9, flags=["--end-time", repr(end_time)])
    assert launched.exits == {0: 0, 1: 0}, f"worker exit codes {launched.exits}"
    cadence = [p for p in out.glob("*.h5") if "final" not in p.name]
    with h5py.File(launched.final, "r") as f:
        last, time = int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])
    assert time == end_time and last > 1, f"the launch ended at iteration {last}, t = {time!r}"
    assert any(int(h5py.File(p, "r")["level_0"].attrs["iteration"]) == last for p in cadence), "no cadence checkpoint shares the last step; the gate is vacuous"
    snippet = MHD_REFERENCE_SNIPPET.format(rx=MHD_RESOLUTION[0], ry=MHD_RESOLUTION[1]).replace(
        "checkpoint_interval=1e9", f"checkpoint_interval=1e9, end_time={end_time!r}")
    reference = _snippet_reference(snippet, tmp_path / "single", 0)
    _same_state(launched.final, reference, "two workers, a checkpoint every step")


DEVICE_LINE = re.compile(r"SIMBI launch: worker=(\d+) host=(\S*) pci=(\S+) device=")


def _bound_devices(stderr: str) -> dict[int, tuple[str, str]]:
    """each worker's physical device: its host and the gpu's pci address"""
    return {int(w): (host, pci) for w, host, pci in DEVICE_LINE.findall(stderr)}


def _assert_two_gpus(stderr: str) -> None:
    """two workers bound two physical gpus, on the hosts the session's placement spans"""
    bound = _bound_devices(stderr)
    assert sorted(bound) == [0, 1], f"the workers reported device bindings {bound}"
    hosts = min(ph.NODES, 2) if ph.SRUN else 1
    assert len({h for h, _ in bound.values()}) == hosts, f"the workers span hosts {bound}, expected {hosts}"
    assert bound[0] != bound[1], f"both workers bound one gpu: {bound}"


@ph.gpu_only
def test_a_two_gpu_launch_matches_the_single_gpu_run(tmp_path: Path) -> None:
    """two workers, one gpu each, against the one-gpu single grid: the whole checkpoint bit for bit"""
    reference, backend = _reference(tmp_path / "single", STEPS)
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1))
    assert launched.backend == backend, f"launched {launched.backend} against reference {backend}"
    _assert_two_gpus(launched.stderr)
    _same_state(launched.final, reference, "two gpu workers")


@ph.gpu_only
def test_a_two_gpu_launch_resumed_from_its_checkpoint_matches(tmp_path: Path) -> None:
    """half the steps on two gpus, a checkpoint, and the other half resumed on two gpus, against
    the uninterrupted single-gpu run"""
    reference, backend = _reference(tmp_path / "single", STEPS)
    partial = _kh_launch(tmp_path / "first", STEPS // 2, workers=2, shape=(2, 1))
    resumed = _kh_launch(tmp_path / "second", STEPS, workers=2, shape=(2, 1), checkpoint=partial.final)
    assert resumed.backend == backend
    _same_state(resumed.final, reference, "two gpu workers, resumed")


# -----------------------------------------------------------------------------
# the session's physical device bindings. a fault reports one pci address for every worker,
# on this host or on a host of each worker's own, so the agreement runs on a host build.
# -----------------------------------------------------------------------------


@ph.local_only
def test_workers_bound_to_one_gpu_of_one_host_are_refused_together(tmp_path: Path) -> None:
    """two workers reporting one pci address on one host: every worker refuses at the binding
    agreement, before any state moves, within the session's startup, and nothing is published"""
    layout = _layout(tmp_path / "two.toml", workers=2, shape=(2, 1))
    out = tmp_path / "two"
    env = dict(os.environ, SIMBI_FABRIC_INJECT="device:shared:0000:c1:00.0")
    start = time.monotonic()
    done = subprocess.run(_launch_command(out, layout, STEPS), capture_output=True, text=True, timeout=600, env=env)
    elapsed = time.monotonic() - start
    assert done.returncode != 0, f"the launch succeeded:\n{done.stdout}"
    bound = _bound_devices(done.stderr)
    assert sorted(bound) == [0, 1] and bound[0] == bound[1], f"the fault did not bind one gpu twice: {bound}"
    exits = {int(w): int(c) for w, c in EXIT.findall(done.stdout)}
    assert sorted(exits) == [0, 1] and all(c > 0 for c in exits.values()), f"worker exit codes {exits}"
    flat = " ".join(done.stderr.split())
    assert flat.count("workers 0 and 1 bound one physical gpu") == 2, f"a worker did not refuse at the agreement:\n{done.stderr}"
    # well inside the 120 s rendezvous budget and the 600 s collective deadline: the refusal is
    # the agreement's, not a stalled peer's
    assert elapsed < 120, f"the refusal took {elapsed:.1f} s"
    assert not list(out.glob("*.h5")), "a checkpoint was published"


def test_one_pci_address_on_two_hosts_is_two_gpus(tmp_path: Path) -> None:
    """the same pci address on two hosts names two gpus: the session runs and equals the
    single-grid run"""
    reference, _ = _reference(tmp_path / "single", STEPS)
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1), env={"SIMBI_FABRIC_INJECT": "device:hosts:0000:c1:00.0"})
    bound = _bound_devices(launched.stderr)
    assert sorted(bound) == [0, 1], f"device bindings {bound}"
    assert bound[0][1] == bound[1][1] and bound[0][0] != bound[1][0], f"the fault did not share a pci address across hosts: {bound}"
    _same_state(launched.final, reference, "one pci address on two hosts")


@ph.local_only
@ph.gpu_only
def test_two_gpu_workers_masked_onto_one_gpu_are_refused_together(tmp_path: Path) -> None:
    """a parent mask naming one device twice hands both workers the same physical gpu, each as
    its logical device 0: the binding agreement refuses on every worker and nothing is published"""
    present = [m for m in launcher.GPU_MASKS if m in os.environ]
    first = os.environ[present[0]].split(",")[0].strip() if present else "0"
    env = dict(os.environ, **{m: f"{first},{first}" for m in (present or ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])})
    layout = _layout(tmp_path / "two.toml", workers=2, shape=(2, 1))
    out = tmp_path / "two"
    done = subprocess.run(_launch_command(out, layout, STEPS, flags=["--gpu"]), capture_output=True, text=True, timeout=600, env=env)
    assert done.returncode != 0, f"the launch succeeded:\n{done.stdout}"
    bound = _bound_devices(done.stderr)
    assert sorted(bound) == [0, 1] and bound[0] == bound[1], f"the mask did not put both workers on one gpu: {bound}"
    exits = {int(w): int(c) for w, c in EXIT.findall(done.stdout)}
    assert sorted(exits) == [0, 1] and all(c > 0 for c in exits.values()), f"worker exit codes {exits}"
    flat = " ".join(done.stderr.split())
    assert flat.count("workers 0 and 1 bound one physical gpu") == 2, f"a worker did not refuse at the agreement:\n{done.stderr}"
    assert not list(out.glob("*.h5")), "a checkpoint was published"


# -----------------------------------------------------------------------------
# magnetized parity to a requested end time, every checkpoint of the run compared
# -----------------------------------------------------------------------------

MHD_END_TIME = 0.05
MHD_INTERVAL = 0.0125
AUDIT_LINE = re.compile(r"SIMBI launch: worker=(\d+)/\d+ .*?checkpoint_audits=(\d+) audit_faces=(\d+)")
MHD_RUN_SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
out, mode, end, interval = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
runner.run(NewtonianOrszagTang(resolution=({rx}, {ry}, 1), data_directory=out, end_time=end, checkpoint_interval=interval), compute_mode=mode)
"""


def test_a_magnetized_launch_equals_one_device_at_every_checkpoint_to_its_end_time(tmp_path: Path) -> None:
    """orszag-tang to t = 0.05 with a checkpoint every 0.0125: two workers against one device,
    every checkpoint of the run bit for bit with its staggered faces, the shared faces audited
    after every exchange, and the divergence of the stored faces at every checkpoint of both runs
    within DIV_B_TOLERANCE of the largest field per cell width"""
    snippet = MHD_RUN_SNIPPET.format(rx=MHD_RESOLUTION[0], ry=MHD_RESOLUTION[1])
    single = tmp_path / "single"
    ph.python(ph.snippet_args(snippet, str(single), ph.BACKEND, repr(MHD_END_TIME), repr(MHD_INTERVAL)), "reference", timeout=600)
    out = tmp_path / "two"
    run = _mhd_launch(out, 0, workers=2, shape=(2, 1), interval=MHD_INTERVAL, flags=["--end-time", repr(MHD_END_TIME)],
                      env={"SIMBI_FABRIC_AUDIT": "all"})
    assert run.exits == {0: 0, 1: 0}, f"worker exit codes {run.exits}"
    launched, references = sorted(out.glob("*.h5")), sorted(single.glob("*.h5"))
    assert [p.name for p in launched] == [p.name for p in references], f"checkpoints {launched} against {references}"
    assert len(launched) >= 4, f"the run published {len(launched)} checkpoints; the cadence is not exercised"
    for got, want in zip(launched, references):
        _same_state(got, want, f"two workers against one device, {got.name}")
    for path in (launched[-1], references[-1]):
        with h5py.File(path, "r") as f:
            assert "final" in path.name and float(f["level_0"].attrs["time"]) == MHD_END_TIME, f"{path} ends at t = {f['level_0'].attrs['time']!r}"
    divergence = {p.name: normalized_div_b(p) for p in launched + references}
    assert all(d <= DIV_B_TOLERANCE for d in divergence.values()), f"normalized div B {divergence}"
    audits = {int(w): (int(n), int(faces)) for w, n, faces in AUDIT_LINE.findall(run.stderr)}
    assert sorted(audits) == [0, 1] and all(n > 0 and faces > 0 for n, faces in audits.values()), f"shared-face audits {audits}"
    if ph.BACKEND == "gpu":
        _assert_two_gpus(run.stderr)


# -----------------------------------------------------------------------------
# a worker lost during evolution
# -----------------------------------------------------------------------------

PID_LINE = re.compile(r"launch: worker (\d+) pid (\d+)")


def _wait_for(condition, seconds: float, what: str):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(f"{what} within {seconds} s")


def _published_iterations(out: Path) -> dict[Path, int]:
    """every published checkpoint by its iteration; a file the writer renamed into place is whole"""
    found = {}
    for path in out.glob("*.h5"):
        with h5py.File(path, "r") as f:
            found[path] = int(f["level_0"].attrs["iteration"])
    return found


@ph.local_only
@pytest.mark.parametrize("victim", [0, 1], ids=["coordinator", "peer"])
def test_a_killed_worker_ends_the_session_and_keeps_the_last_complete_checkpoint(tmp_path: Path, victim: int) -> None:
    """a worker killed by SIGKILL once a checkpoint past the second step is published: the
    survivor detects the loss itself and exits nonzero within the launcher's 5 s grace, the
    launcher exits nonzero and records both exits, no final checkpoint is published, and the last
    published checkpoint resumes"""
    layout = _layout(tmp_path / "two.toml", workers=2, shape=(2, 1))
    out = tmp_path / "two"
    cmd = _launch_command(out, layout, 1_000_000, interval=0.02, flags=["--end-time", "1e9", *_mode_flags(ph.BACKEND)])
    stdout, stderr = tmp_path / "launcher.out", tmp_path / "launcher.err"
    with open(stdout, "w") as so, open(stderr, "w") as se:
        proc = subprocess.Popen(cmd, stdout=so, stderr=se, text=True, env=ph.environment())
        try:
            pids = _wait_for(lambda: (lambda p: p if len(p) == 2 else None)({int(w): int(pid) for w, pid in PID_LINE.findall(stdout.read_text())}), 120, "two worker pids")
            _wait_for(lambda: any(it >= 2 for it in _published_iterations(out).values()), 300, "a checkpoint past the second step")
            os.kill(pids[victim], signal.SIGKILL)
            killed = time.monotonic()
            proc.wait(timeout=120)
            ended = time.monotonic() - killed
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert proc.returncode != 0, "the launcher reported success"
    exits = {int(w): int(c) for w, c in EXIT.findall(stdout.read_text())}
    survivor = 1 - victim
    assert exits.get(victim) == -signal.SIGKILL, f"worker exit codes {exits}"
    # a positive code is the survivor's own exit; the launcher's termination would be a signal
    assert exits.get(survivor, 0) > 0, f"the survivor did not end on its own: worker exit codes {exits}"
    assert ended < 5.0 + 2.0 + 5.0, f"the session took {ended:.1f} s to end after the kill"
    record = " ".join(stderr.read_text().split())
    assert f"worker {victim}" in record or "disconnected" in record.lower(), f"the survivor's record names no lost peer:\n{stderr.read_text()[-3000:]}"
    published = _published_iterations(out)
    assert published and not [p for p in published if "final" in p.name], f"published {sorted(p.name for p in published)}"
    assert not list(out.glob(".rendezvous-*")), "the rendezvous file was left behind"
    last = max(published, key=published.get)
    resumed = _kh_launch(tmp_path / "resumed", published[last] + 2, workers=2, shape=(2, 1), checkpoint=last)
    with h5py.File(resumed.final, "r") as f:
        assert int(f["level_0"].attrs["iteration"]) == published[last] + 2


# -----------------------------------------------------------------------------
# scheduler sessions over one output directory: each session rendezvous through a record of its
# own, so a resumed session never reads a record an earlier (killed) session left behind
# -----------------------------------------------------------------------------


def _scheduler_session(out: Path, layout: Path, steps: int, step_id: int, checkpoint: Path | None = None, coordinator_delay: float = 0.0) -> None:
    """two workers on the session's backend started as one slurm step would start them, worker 1
    first; worker 0 starts `coordinator_delay` seconds later"""
    cmd = [
        sys.executable, "-m", "simbi.cli", "launch", SCRIPT, "--layout", str(layout),
        "--max-steps", str(steps), "--resolution", ",".join(str(r) for r in RESOLUTION),
        "--data-directory", str(out / "ignored"), "--checkpoint-interval", "1e9",
        *_mode_flags(ph.BACKEND),
    ]
    if checkpoint is not None:
        cmd += ["--checkpoint", str(checkpoint)]
    procs = {}
    for rank in (1, 0):
        if rank == 0:
            time.sleep(coordinator_delay)
        env = dict(ph.environment(), SLURM_PROCID=str(rank), SLURM_NTASKS="2", SLURM_JOB_ID="4242", SLURM_STEP_ID=str(step_id))
        procs[rank] = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    errs = {rank: p.communicate(timeout=300)[1] for rank, p in procs.items()}
    for rank, p in procs.items():
        assert p.returncode == 0, f"scheduler-started worker {rank} failed:\n{errs[rank][-3000:]}"


def _scheduler_layout(path: Path, directory: Path) -> Path:
    path.write_text(
        "[execution]\nmode = \"scheduler\"\nworkers = 2\n\n[partition]\nshape = [2, 1]\n\n"
        f'[checkpoint]\nstaging_mb = 1\ndirectory = "{directory}"\nkeep_rendezvous = true\n'
    )
    return path


@ph.local_only
def test_a_scheduler_session_ignores_the_record_a_killed_session_left(tmp_path: Path) -> None:
    """records a killed coordinator left behind, under the unscoped name and under an earlier
    step's name, each naming a dead address and another credential; worker 1 starts 3 s before
    the coordinator, so it reads the directory before the session's own record exists. the
    session rendezvous through its own record and equals the reference."""
    reference, _ = _reference(tmp_path / "single", STEPS)
    out = tmp_path / "sched"
    out.mkdir()
    for stale in (out / ".rendezvous", out / ".rendezvous-4242.6"):
        stale.write_text("127.0.0.1:9\n12345\n")
        stale.chmod(0o600)
    layout = _scheduler_layout(tmp_path / "sched.toml", out)
    _scheduler_session(out, layout, STEPS, step_id=7, coordinator_delay=3.0)
    finals = sorted(out.glob("*final*.h5"))
    assert len(finals) == 1, f"expected one final checkpoint in {out}, found {finals}"
    kept = out / ".rendezvous-4242.7.kept"
    assert kept.exists(), f"the session's record was not kept: {sorted(p.name for p in out.iterdir())}"
    assert int(kept.read_text().splitlines()[1]) != 12345, "the session took the stale credential"
    _same_state(finals[0], reference, "scheduler session beside stale records")


@ph.local_only
def test_a_scheduler_session_resumed_in_its_directory_matches_the_uninterrupted_run(tmp_path: Path) -> None:
    """half the steps in one scheduler step, the rest resumed from its final checkpoint in a later
    step over the same directory: each session rendezvous under a fresh record and credential, and
    the resumed run equals the uninterrupted single-grid run"""
    reference, _ = _reference(tmp_path / "single", STEPS)
    out = tmp_path / "sched"
    layout = _scheduler_layout(tmp_path / "sched.toml", out)
    _scheduler_session(out, layout, STEPS // 2, step_id=1)
    first = sorted(out.glob("*final*.h5"))
    assert len(first) == 1, f"the first session published {first}"
    partial = first[0].rename(out / "first-session.h5")
    with h5py.File(partial, "r") as f:
        assert int(f["level_0"].attrs["iteration"]) == STEPS // 2
    _scheduler_session(out, layout, STEPS, step_id=2, checkpoint=partial)
    finals = sorted(out.glob("*final*.h5"))
    assert len(finals) == 1, f"expected one final checkpoint in {out}, found {finals}"
    credentials = [int((out / f".rendezvous-4242.{step}.kept").read_text().splitlines()[1]) for step in (1, 2)]
    assert credentials[0] != credentials[1], "the resumed session reused the first session's credential"
    _same_state(finals[0], reference, "scheduler session resumed in its directory")


TIMING_LINE = re.compile(
    r"SIMBI launch: worker=(\d+)/\d+ steps=\d+ rejections=\d+ compute=([0-9.]+)s collectives=([0-9.]+)s "
    r"exchange=([0-9.]+)s callback=([0-9.]+)s march=([0-9.]+)s"
)


def test_a_launch_divides_its_march_into_disjoint_timing_buckets(tmp_path: Path) -> None:
    """every worker reports its march and the four buckets that divide it: compute, collectives,
    exchange, and the callback where the cadence checkpoints run. the buckets sum to the march
    within the six-decimal print rounding (five values, 5e-7 each)."""
    launched = _kh_launch(tmp_path / "two", STEPS, workers=2, shape=(2, 1), interval=1e-3)
    cadence = [p for p in (tmp_path / "two").glob("*.h5") if "final" not in p.name]
    assert len(cadence) >= 3, f"{len(cadence)} cadence checkpoints; the callback bucket is not exercised"
    timing = {int(w): [float(v) for v in vals] for w, *vals in TIMING_LINE.findall(launched.stderr)}
    assert sorted(timing) == [0, 1], f"timing lines {timing}"
    for worker, (compute, collectives, exchange, callback, march) in timing.items():
        assert march > 0 and callback > 0, f"worker {worker}: march {march}, callback {callback}"
        assert abs(compute + collectives + exchange + callback - march) <= 2.5e-6, f"worker {worker}: buckets {timing[worker]}"


POOL_LINE = re.compile(r"SIMBI launch startup: worker=(\d+)/\d+ .* pool_threads=(\d+) run_thread=(\w+)")


def test_local_cpu_workers_share_the_launchers_cpus() -> None:
    """each local cpu worker's pool takes an equal share of the cpus, at least one thread, and a
    size the caller set stands"""
    assert launcher.worker_thread_env({}, 2, 12) == {"RAYON_NUM_THREADS": "6"}
    assert launcher.worker_thread_env({}, 5, 12) == {"RAYON_NUM_THREADS": "2"}
    assert launcher.worker_thread_env({}, 32, 12) == {"RAYON_NUM_THREADS": "1"}
    assert launcher.worker_thread_env({}, 1, 12) == {"RAYON_NUM_THREADS": "12"}
    assert launcher.worker_thread_env({"RAYON_NUM_THREADS": "3"}, 2, 12) == {}
    assert launcher.usable_cpus() >= 1


@ph.cpu_only
@ph.local_only
def test_the_pool_a_worker_runs_in_leaves_the_state_unchanged(tmp_path: Path, monkeypatch) -> None:
    """two local workers each run a pool of half the launcher's cpus with the march thread one of
    its threads; a pool size the caller sets stands; and the state of every arm, the march thread
    outside its pool included, is the single grid's"""
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("SYMBI_RUN_POOL", raising=False)
    reference, _ = _reference(tmp_path / "single", STEPS)
    share = max(1, launcher.usable_cpus() // 2)
    arms = {
        "shared": ({}, share, "pool"),
        "three": ({"RAYON_NUM_THREADS": "3"}, 3, "pool"),
        "outside": ({"SYMBI_RUN_POOL": "off"}, share, "outside"),
    }
    for name, (env, threads, where) in arms.items():
        launched = _kh_launch(tmp_path / name, STEPS, workers=2, shape=(2, 1), env=env)
        pools = {int(worker): (int(count), place) for worker, count, place in POOL_LINE.findall(launched.stderr)}
        assert pools == {0: (threads, where), 1: (threads, where)}, f"{name}: the workers report pools {pools}"
        _same_state(launched.final, reference, f"two workers, pool arm {name}")
