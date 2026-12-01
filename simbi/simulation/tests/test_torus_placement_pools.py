# =============================================================================
# test_torus_placement_pools.py
#
# one problem under every placement a host offers, at one thread and at the
# pool the host gives by default: the magnetized fishbone-moncrief torus on the
# cartesian kerr-schild box of a hole spinning at a = 0.9 M, 24 cells a side,
# with its horizon excised.
# - the one grid at one thread, the one grid at the default pool, six uneven
#   in-process tiles (x cut at column 9, z at layers 5 and 12, the second
#   through the excised cells) at one thread and at the default pool, and
#   three launched workers over the same six tiles write the same opening
#   checkpoint, the same scheduled checkpoints at the same steps and times,
#   and the same end state, bit for bit
# - each run explains its plan: the one grid and the tiles name their driver,
#   their tiles, their cuts and the threads of the pool the run thread
#   observes, one thread where one was asked for and more than one by default;
#   each launched worker reports the pool it observes, and the launcher names
#   the thread-pool variable as the caller set it
#
# run: pytest -m simulation simbi/simulation/tests/test_torus_placement_pools.py
# =============================================================================
import json
import os
import re
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import THREE, TORUS, X_CUT, Z_CUTS, _go

pytestmark = [pytest.mark.simulation, ph.cpu_only]

CUTS = [[X_CUT], [], list(Z_CUTS)]
TILES = 6
# the launched gate's torus with its in-process tiles taken from the environment
TILED = TORUS.replace("import atexit\n", "import atexit\nimport json\n", 1).replace(
    "class Torus(GrFishboneMoncriefMhdCartesian):\n",
    "class Torus(GrFishboneMoncriefMhdCartesian):\n"
    '    gpus: Annotated[int, ProblemParam(int(os.environ.get("TORUS_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]\n'
    '    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("TORUS_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]\n',
    1,
)
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) cuts=\[([^\]]*)\] precision=(\S+) regime=(\S+) refinement=(\S+) pool_threads=(\d+) run_thread=(\S+) seed=(\S+) rows=(\d+)")
WORKER_POOL = re.compile(r"SIMBI launch startup: worker=(\d+)/3 .* pool_threads=(\d+) run_thread=")
RESOURCES = re.compile(r"SIMBI launch resources: .* RAYON_NUM_THREADS=(.+)")


def _environment(threads: int | None, tiles: bool) -> dict[str, str]:
    env = ph.environment()
    env.pop("RAYON_NUM_THREADS", None)
    if threads is not None:
        env["RAYON_NUM_THREADS"] = str(threads)
    if tiles:
        env.update(TORUS_TILES=str(TILES), TORUS_CUTS=json.dumps(CUTS), SYMBI_GPU_OVERSUBSCRIBE="1")
    return env


def _files(out: Path) -> list[Path]:
    """the opening checkpoint, the scheduled ones and the end state, in order"""
    return [_only(out, "*000_000*.h5"), *_scheduled(out), _only(out, "*final*.h5")]


def test_the_torus_on_one_grid_tiles_and_workers_at_one_thread_and_the_default_pool(tmp_path: Path) -> None:
    assert TILED != TORUS and "TORUS_TILES" in TILED, "the fixture's tiles were not spliced into the torus"
    assert (os.cpu_count() or 1) > 1, "premise: the host offers more than one cpu, so the default pool differs from one thread"
    script, three = tmp_path / "torus.py", tmp_path / "three.toml"
    script.write_text(TILED)
    three.write_text(THREE)
    arms = {
        "one grid, one thread": (1, False),
        "one grid, default pool": (None, False),
        "six tiles, one thread": (1, True),
        "six tiles, default pool": (None, True),
    }
    plans, files = {}, {}
    for name, (threads, tiles) in arms.items():
        out = tmp_path / name.replace(",", "").replace(" ", "-")
        done = _go("run", script, out, "--explain-plan", env=_environment(threads, tiles))
        found = PLAN.findall(done.stdout + done.stderr)
        assert len(found) == 1, f"{name}: the run explains its plan as {found}\n{done.stderr[-2000:]}"
        plans[name], files[name] = found[0], _files(out)
    reference = files["one grid, default pool"]
    marks = [_clock(path) for path in reference]
    assert len(reference) == 4 and marks[0][0] == 0 and 2 < marks[1][0] < marks[2][0] < marks[3][0], f"the one grid wrote checkpoints at {marks}"
    for name, (threads, tiles) in arms.items():
        driver, count, cuts, precision, regime, refinement, pool, _, seed, rows = plans[name]
        assert (driver, int(count)) == (("host-tiles", TILES) if tiles else ("single-grid", 1)), f"{name}: {plans[name]}"
        assert cuts == ("9; ; 5,12" if tiles else ""), f"{name}: cuts {cuts!r}"
        assert (precision, regime, refinement, seed, int(rows)) == ("f64", "rmhd", "off", "whole-grid-iterator", 24**3), f"{name}: {plans[name]}"
        # the pool the run thread observes: the one thread asked for, or the host's default
        assert int(pool) == 1 if threads == 1 else int(pool) > 1, f"{name}: the run observes a pool of {pool} threads"
        assert [_clock(path) for path in files[name]] == marks, f"{name}: checkpoints at {[_clock(path) for path in files[name]]} against {marks}"
        for got, want in zip(files[name], reference):
            _same(got, want, f"{name}: {got.name} against the one grid at the default pool")
    # the launched reference over the same six tiles
    done = _go("launch", script, tmp_path / "launched", "--layout", str(three), "--explain-plan", env=_environment(None, False))
    said = done.stdout + done.stderr
    pools = {int(worker): int(pool) for worker, pool in WORKER_POOL.findall(said)}
    assert sorted(pools) == [0, 1, 2] and all(pool >= 1 for pool in pools.values()), f"the workers report pools {pools}"
    share = max(1, (os.cpu_count() or 1) // 3)
    assert RESOURCES.findall(said) == [f"unset; the launcher sets {share} for each of 3 cpu workers"], RESOURCES.findall(said)
    # each worker observes the share the launcher set
    assert set(pools.values()) == {share}, f"the workers observe pools {pools} under a share of {share}"
    launched = _files(tmp_path / "launched")
    assert [_clock(path) for path in launched] == marks, f"the workers wrote checkpoints at {[_clock(path) for path in launched]} against {marks}"
    for got, want in zip(launched, reference):
        _same(got, want, f"three workers: {got.name} against the one grid at the default pool")
