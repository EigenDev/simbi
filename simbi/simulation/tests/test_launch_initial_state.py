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
# - at a fixed cell count per worker, each worker's evaluated rows equal its
#   owned cells and sum to the whole grid, as the grid grows with the workers
# - the shear layer's default perturbation, one random stream walked in grid
#   order, takes the whole-grid iterator on every worker, says so, and
#   publishes the single grid's state
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_state.py
# =============================================================================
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
    # resumed worker still evaluates its own cells alone, and the checkpoint supplies the state
    partial, _ = _launched(tmp_path / "partial", STEPS // 2, 2, cuts=[[17], [25]], owner=[1, 0, 0, 1])
    resumed, reports = _launched(tmp_path / "resumed", STEPS, 3, cuts=[[12, 31], []], owner=[2, 0, 1], checkpoint=partial.final)
    assert sum(_owned(reports).values()) == whole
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
