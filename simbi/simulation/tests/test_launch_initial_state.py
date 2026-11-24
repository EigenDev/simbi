# =============================================================================
# test_launch_initial_state.py
#
# the initial state of a launched run whose config states it cell by cell: the
# shear layer with each cell's perturbation drawn from the cell's global index.
# every worker evaluates the cells of the tiles it owns and no others:
# - on one global grid, two and four workers under uneven cuts and a permuted
#   owner map publish the single grid's initial checkpoint and the single
#   grid's state after a few steps, bit for bit, and a launch resumed under
#   another partition reaches the same state
# - a resumed worker evaluates the first cell it owns, the row the contract is
#   checked on, and takes every field from the checkpoint
# - at a fixed cell count per worker, each worker's evaluated rows equal its
#   owned cells and sum to the whole grid, as the grid grows with the workers
# - the shear layer's default perturbation, one random stream walked in grid
#   order, takes the whole-grid iterator on every worker, says so, and
#   publishes the single grid's state
# - with the config's callbacks counted in every worker process, a worker
#   evaluates the cell function once per owned cell and pulls no row of the
#   whole-grid iterator, the worker whose tiles exclude the grid origin
#   included; the row contract is checked on a row that worker owns
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_state.py
# =============================================================================
import json
import re
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import SCRIPT, _interior, _same_state

pytestmark = [pytest.mark.simulation, ph.cpu_only]

STEPS = 6
# no power of two along either axis, so an offset tile lands on other cells than its own
RESOLUTION = (44, 36)
LINE = re.compile(
    r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)"
)

REFERENCE = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz
out, steps, rx, ry, cellwise = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "cell"
runner.run(KelvinHelmholtz(resolution=(rx, ry), data_directory=out, checkpoint_interval=1e9, cell_noise=cellwise), compute_mode="cpu", max_steps=steps)
"""


def _files(out: Path) -> tuple[Path, Path]:
    """a run's initial checkpoint and its final one"""
    first, last = sorted(out.glob("*.chkpt.000_000.h5")), sorted(out.glob("*final*.h5"))
    assert len(first) == 1 and len(last) == 1, f"{out} holds {sorted(p.name for p in out.iterdir())}"
    return first[0], last[0]


def _single(out: Path, steps: int, resolution=RESOLUTION, noise: str = "cell") -> tuple[Path, Path]:
    """the single grid in a fresh interpreter"""
    ph.python(ph.snippet_args(REFERENCE, str(out), str(steps), str(resolution[0]), str(resolution[1]), noise), "reference", timeout=600)
    return _files(out)


def _launched(out: Path, steps: int, workers: int, resolution=RESOLUTION, noise: str = "cell", checkpoint: Path | None = None, **layout):
    """`simbi launch` of the shear layer asked to explain its plan: the run and each worker's
    initial-state report as (source, rows evaluated, rows retained, owned cells, global cells, reason)"""
    args = ["--max-steps", str(steps), "--resolution", f"{resolution[0]},{resolution[1]}", "--checkpoint-interval", "1e9", "--explain-plan"]
    args += ["--cell-noise"] if noise == "cell" else []
    args += ["--checkpoint", str(checkpoint)] if checkpoint is not None else []
    run = ph.launch(SCRIPT, out, workers, args=args, env=ph.environment(), timeout=600, **layout)
    assert sorted(run.exits) == list(range(workers)) and all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    reports = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in LINE.findall(run.stderr)}
    assert sorted(reports) == list(range(workers)), f"initial-state reports from workers {sorted(reports)} of {workers}"
    return run, reports


def _owned(reports: dict) -> dict[int, int]:
    """each worker's evaluated rows, every worker having evaluated and kept its owned cells alone"""
    for worker, (source, evaluated, retained, owned, _, reason) in reports.items():
        assert source == "owned-cells", f"worker {worker} took {source}: {reason}"
        assert evaluated == retained == owned, f"worker {worker} evaluated {evaluated} rows and kept {retained} for {owned} owned cells"
    return {worker: report[1] for worker, report in reports.items()}


def test_workers_evaluating_their_own_cells_publish_the_single_grids_initial_state_and_evolution(tmp_path: Path) -> None:
    whole = RESOLUTION[0] * RESOLUTION[1]
    initial, final = _single(tmp_path / "single", STEPS)
    # the perturbation varies from cell to cell along both axes: a tile evaluated at another
    # tile's indices holds other values
    with h5py.File(initial, "r") as f:
        momentum = next(data for name, data in _interior(f).items() if name.endswith("m1"))
    assert momentum.size == whole and len({float(value) for value in momentum.ravel()}) > whole // 2, "the reference perturbation repeats across cells"
    # two workers over uneven cuts along both axes, the four tiles dealt 1, 0, 0, 1
    two, reports = _launched(tmp_path / "two", STEPS, 2, cuts=[[17], [25]], owner=[1, 0, 0, 1])
    evaluated = _owned(reports)
    assert sum(evaluated.values()) == whole and all(0 < count < whole for count in evaluated.values()), f"two workers evaluated {evaluated} of {whole}"
    assert evaluated == {0: 27 * 25 + 17 * 11, 1: 17 * 25 + 27 * 11}, f"the owner map 1, 0, 0, 1 gives {evaluated}"
    _same_state(_files(tmp_path / "two")[0], initial, "the initial state of two workers under a permuted owner map")
    _same_state(two.final, final, "two workers under a permuted owner map")
    # four workers, three uneven tiles along x and two along y, six tiles dealt out of order
    four, reports = _launched(tmp_path / "four", STEPS, 4, cuts=[[9, 30], [13]], owner=[3, 1, 0, 2, 0, 1])
    evaluated = _owned(reports)
    assert sum(evaluated.values()) == whole, f"four workers evaluated {evaluated} of {whole}"
    _same_state(_files(tmp_path / "four")[0], initial, "the initial state of four workers")
    _same_state(four.final, final, "four workers")
    # the two-worker run stopped partway and resumed on three workers under other cuts: each
    # resumed worker evaluates one cell, and the checkpoint supplies the state
    partial, _ = _launched(tmp_path / "partial", STEPS // 2, 2, cuts=[[17], [25]], owner=[1, 0, 0, 1])
    resumed, reports = _launched(tmp_path / "resumed", STEPS, 3, cuts=[[12, 31], []], owner=[2, 0, 1], checkpoint=partial.final)
    for worker, (source, evaluated, retained, owned, _, reason) in reports.items():
        assert (source, evaluated, retained) == ("checkpoint", 1, 1) and 0 < owned < whole and "the checkpoint restores every field" in reason, f"resumed worker {worker} reports {reports[worker]}"
    _same_state(resumed.final, final, "three workers resumed from two under other cuts")


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_each_worker_evaluates_its_owned_cells_as_the_grid_grows_with_the_workers(tmp_path: Path, workers: int) -> None:
    # 40 x 36 cells a worker: the grid grows along x with the worker count
    per_worker, resolution = 40 * 36, (40 * workers, 36)
    _, reports = _launched(tmp_path / "cells", 1, workers, resolution=resolution, shape=(workers, 1))
    evaluated = _owned(reports)
    assert evaluated == {worker: per_worker for worker in range(workers)}, f"{workers} workers evaluated {evaluated}"
    assert sum(evaluated.values()) == resolution[0] * resolution[1]
    assert all(report[4] == resolution[0] * resolution[1] for report in reports.values())
    # the same launch through the whole-grid iterator: every worker walks the whole grid
    _, walked = _launched(tmp_path / "walked", 1, workers, resolution=resolution, noise="stream", shape=(workers, 1))
    assert {worker: report[:4] for worker, report in walked.items()} == {
        worker: ("whole-grid-iterator", resolution[0] * resolution[1], resolution[0] * resolution[1], per_worker) for worker in range(workers)
    }, f"the iterator launch reports {walked}"


def test_a_stream_perturbation_walks_the_whole_iterator_on_every_worker_and_says_so(tmp_path: Path) -> None:
    whole = RESOLUTION[0] * RESOLUTION[1]
    initial, final = _single(tmp_path / "single", STEPS, noise="stream")
    run, reports = _launched(tmp_path / "two", STEPS, 2, noise="stream", cuts=[[17], [25]], owner=[1, 0, 0, 1])
    for worker, (source, evaluated, retained, owned, total, reason) in reports.items():
        assert (source, evaluated, retained, total) == ("whole-grid-iterator", whole, whole, whole), f"worker {worker} reports {reports[worker]}"
        assert 0 < owned < whole and "iterator over the whole grid" in reason, f"worker {worker}: {reason}"
    # each process draws the stream once, in grid order: the workers hold the single grid's draws
    _same_state(_files(tmp_path / "two")[0], initial, "the initial state of a stream perturbation on two workers")
    _same_state(run.final, final, "a stream perturbation on two workers")
    # the two perturbations are two realizations: the comparison above holds for each alone
    cell_initial, _ = _single(tmp_path / "cell", 1)
    with h5py.File(cell_initial, "r") as a, h5py.File(initial, "r") as b:
        cell, stream = _interior(a), _interior(b)
        assert any((cell[name] != stream[name]).any() for name in cell), "the stream and the cell perturbations coincide"


# the shear layer with its two callbacks counted: every process that evaluated a cell or pulled a
# whole-grid row writes its counts at exit, with the launch arguments naming its worker. a cell
# named in SIMBI_TEST_NEGATIVE_CELL holds a negative density
COUNTED = """
import atexit
import json
import os
import sys

from simbi.simulation.cellwise import gas_state_from_cells
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz

COUNTS = {"cell_calls": 0, "origin_calls": 0, "whole_grid_pulls": 0}
NEGATIVE = tuple(int(part) for part in os.environ["SIMBI_TEST_NEGATIVE_CELL"].split(",")) if "SIMBI_TEST_NEGATIVE_CELL" in os.environ else None


@atexit.register
def report():
    if COUNTS["cell_calls"] or COUNTS["whole_grid_pulls"]:
        with open(os.path.join(os.environ["SIMBI_TEST_COUNTS"], f"{os.getpid()}.json"), "w") as out:
            json.dump({**COUNTS, "argv": sys.argv}, out)


class CountedShearLayer(KelvinHelmholtz):
    def counted_cell(self, ii, jj):
        COUNTS["cell_calls"] += 1
        COUNTS["origin_calls"] += (ii, jj) == (0, 0)
        rho, vx, vy, pressure = self.cell_state(ii, jj)
        return (-rho if (ii, jj) == NEGATIVE else rho, vx, vy, pressure)

    def initial_primitive_cell(self):
        return self.counted_cell

    def initial_primitive_state(self):
        walk = gas_state_from_cells(self.resolution, self.counted_cell)

        def gas_state():
            for row in walk():
                COUNTS["whole_grid_pulls"] += 1
                yield row

        return gas_state
"""


def _counted(tmp_path: Path, name: str, negative: tuple[int, int] | None = None, expect_ok: bool = True, steps: int = 1, checkpoint: Path | None = None):
    """a two-worker launch of the counted shear layer under uneven cuts, worker 0 holding the two
    tiles away from the grid origin: the run, the workers' reports and each worker's counts"""
    script, counts = tmp_path / "counted_shear_layer.py", tmp_path / f"{name}-counts"
    script.write_text(COUNTED)
    counts.mkdir()
    env = {**ph.environment(), "SIMBI_TEST_COUNTS": str(counts)}
    if negative is not None:
        env["SIMBI_TEST_NEGATIVE_CELL"] = f"{negative[0]},{negative[1]}"
    args = ["--max-steps", str(steps), "--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]}", "--checkpoint-interval", "1e9", "--explain-plan"]
    args += ["--checkpoint", str(checkpoint)] if checkpoint is not None else []
    run = ph.launch(script, tmp_path / name, 2, args=args, env=env, timeout=600, cuts=[[17], [25]], owner=[1, 0, 0, 1], expect_ok=expect_ok)
    reports = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in LINE.findall(run.stderr)}
    by_worker = {}
    for path in counts.glob("*.json"):
        record = json.loads(path.read_text())
        argv = record.pop("argv")
        if "--worker" in argv:
            by_worker.setdefault(int(argv[argv.index("--worker") + 1]), []).append(record)
    return run, reports, by_worker


def test_a_worker_evaluates_each_owned_cell_once_and_pulls_no_whole_grid_row(tmp_path: Path) -> None:
    whole = RESOLUTION[0] * RESOLUTION[1]
    run, reports, counts = _counted(tmp_path, "counted")
    assert all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    owned = _owned(reports)
    # tile 0 holds the grid origin and belongs to worker 1: worker 0's tiles exclude it
    assert owned == {0: 27 * 25 + 17 * 11, 1: 17 * 25 + 27 * 11} and sum(owned.values()) == whole
    assert sorted(counts) == [0, 1] and all(len(records) == 1 for records in counts.values()), f"count records by worker: {counts}"
    assert {worker: records[0] for worker, records in counts.items()} == {
        0: {"cell_calls": owned[0], "origin_calls": 0, "whole_grid_pulls": 0},
        1: {"cell_calls": owned[1], "origin_calls": 1, "whole_grid_pulls": 0},
    }, f"callback counts by worker: {counts}"


def test_the_row_contract_is_checked_on_a_row_the_worker_owns(tmp_path: Path) -> None:
    # the first cell worker 0 owns, the corner of the tile above the origin tile, holds a negative
    # density; the grid origin, which worker 1 owns, holds a valid state
    run, _, counts = _counted(tmp_path, "negative", negative=(0, 25), expect_ok=False)
    assert run.returncode != 0, "a negative density in an owned cell passed the launch"
    # the report wraps its lines in a frame: read it as one run of words
    said = " ".join(run.stderr.replace("│", " ").split())
    assert "density must be positive (the cell at global index (0, 25), the first this worker owns)" in said, run.stderr[-2000:]
    # the fixture reaches the check: the refusing worker evaluated its first block and no whole-grid row
    assert counts.get(0) and counts[0][0]["whole_grid_pulls"] == 0 and counts[0][0]["cell_calls"] > 0, f"count records by worker: {counts}"


def test_a_resumed_worker_evaluates_one_owned_cell_and_no_whole_grid_row(tmp_path: Path) -> None:
    first, _, _ = _counted(tmp_path, "first", steps=2)
    run, reports, counts = _counted(tmp_path, "resumed", steps=4, checkpoint=first.final)
    assert all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    with h5py.File(run.final, "r") as f:
        assert int(f["level_0"].attrs["iteration"]) == 4, "the resumed run took no step past its checkpoint"
    assert sorted(counts) == [0, 1] and all(len(records) == 1 for records in counts.values()), f"count records by worker: {counts}"
    # worker 1 owns the grid origin, the first cell of its first tile; worker 0's first cell is another
    assert {worker: records[0] for worker, records in counts.items()} == {
        0: {"cell_calls": 1, "origin_calls": 0, "whole_grid_pulls": 0},
        1: {"cell_calls": 1, "origin_calls": 1, "whole_grid_pulls": 0},
    }, f"callback counts of the resumed workers: {counts}"
    assert all(report[:3] == ("checkpoint", 1, 1) for report in reports.values()), f"the resumed workers report {reports}"
