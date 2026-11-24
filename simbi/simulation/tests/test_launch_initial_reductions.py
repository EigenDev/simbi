# =============================================================================
# test_launch_initial_reductions.py
#
# the initial state of a launched magnetized run whose config scales its field
# by values reduced over the whole grid: the orszag-tang vortex, newtonian and
# relativistic, over a density that varies from cell to cell, its field
# amplitude set so the smallest plasma beta of the dense cells of one row of
# the grid equals a target. two reductions in order: the largest density on
# the row, then the smallest beta over the row's cells at or above 0.9 of that
# density.
# - three workers, one of whose tiles miss the row, reduce each stage over
#   their own tiles, agree on the two values, evaluate their own cells and
#   faces under them, and publish the opening checkpoint and the state after a
#   few steps of one grid seeded from an independent statement of the same
#   normalization: one walk of the row in grid order, then nested-loop
#   iterators. every worker reports the same two agreed values, and none calls
#   the whole-grid factory
# - with the config's callbacks counted in every worker process, the workers
#   visit each cell of the row once a stage between them, the worker whose
#   tiles miss the row visits none, and each evaluates its own cells and
#   points once
# - a resumed worker reduces nothing and evaluates nothing: the checkpoint
#   supplies its fields
# - single-precision tiles walk the whole-grid iterators and say so
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_reductions.py
# =============================================================================
import json
import re
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import _same_state
from simbi.simulation.tests.test_launch_initial_field import FACTORY, FIELD, REFERENCE, RESOLUTION, STATE, STEPS, VORTEX, _divergence, _files, _points, _written

pytestmark = [pytest.mark.simulation, ph.cpu_only]

CELLS = RESOLUTION[0] * RESOLUTION[1]
# the row the reductions read: row 18 of 36, below the cut at row 25
ROW = RESOLUTION[1] // 2
# four tiles on three workers, numbered with y fastest: 17 x 25, 17 x 11, 27 x 25 and 27 x 11
# cells. the two tiles above the cut at row 25, which miss the row, are worker 2's
CUTS, OWNER = [[17], [25]], [0, 2, 1, 2]
TILES = {0: [(17, 25)], 1: [(27, 25)], 2: [(17, 11), (27, 11)]}
REDUCTIONS = re.compile(r"SIMBI initial reductions: worker=(\d+)/\d+ stages=(\d+) agreed=(\S+) collective_words=(\d+)")

# the shared statement of the two vortices: the density, the unit field and the plasma beta of a
# cell under it. the class named NormalizedVortex states the normalization as two reductions; the
# class named IteratedOrszagTang states it as one walk of the row in grid order and nested loops
COMMON = """
import atexit
import json
import math
import os
import sys
from functools import partial

from MODULE import CLASS
from simbi.simulation.cellwise import ReducedState, Reduction, state_from_reductions

TARGET_BETA = 6.0
COUNTS = {"cell_calls": 0, "point_calls": 0, "stage_cells": [0, 0], "factory_calls": 0}
WORKER = int(sys.argv[sys.argv.index("--worker") + 1]) if "--worker" in sys.argv else None


@atexit.register
def report():
    if WORKER is not None and "SIMBI_TEST_COUNTS" in os.environ:
        with open(os.path.join(os.environ["SIMBI_TEST_COUNTS"], f"{os.getpid()}.json"), "w") as out:
            json.dump({**COUNTS, "worker": WORKER}, out)


def density(self, ii, jj):
    ni, nj, _ = self.resolution
    return self.cell_state(ii, jj)[0] * (1.0 + 0.3 * math.sin(2.0 * math.pi * (ii + 0.5) / ni) * math.cos(2.0 * math.pi * (jj + 0.5) / nj))


def beta(self, ii, jj):
    bx = 0.5 * (self.face_field(0, ii, jj) + self.face_field(0, ii + 1, jj))
    by = 0.5 * (self.face_field(1, ii, jj) + self.face_field(1, ii, jj + 1))
    return self.cell_state(ii, jj)[4] / (0.5 * (bx * bx + by * by))
"""

NORMALIZED = (
    COMMON
    + """

class NormalizedVortex(CLASS):
    def initial_primitive_cell(self):
        return None

    def initial_magnetic_face(self):
        return None

    def row_cells(self, lo, shape, stage):
        row = self.resolution[1] // 2
        if not lo[1] <= row < lo[1] + shape[1]:
            return []
        COUNTS["stage_cells"][stage] += shape[0]
        return [(ii, row) for ii in range(lo[0], lo[0] + shape[0])]

    def peak(self, lo, shape, earlier):
        return max([0.0] + [density(self, ii, jj) for ii, jj in self.row_cells(lo, shape, 0)])

    def smallest_beta(self, lo, shape, earlier):
        dense = [(ii, jj) for ii, jj in self.row_cells(lo, shape, 1) if density(self, ii, jj) >= 0.9 * earlier[0]]
        return min([math.inf] + [beta(self, ii, jj) for ii, jj in dense])

    def under(self, values):
        amplitude = math.sqrt(values[1] / TARGET_BETA) if math.isfinite(values[1]) else 0.0

        def cell(ii, jj):
            COUNTS["cell_calls"] += 1
            _, vx, vy, vz, pressure = self.cell_state(ii, jj)
            return (density(self, ii, jj), vx, vy, vz, pressure)

        def face(component, ii, jj):
            COUNTS["point_calls"] += 1
            return amplitude * self.face_field(component, ii, jj)

        return cell, face

    def initial_reduced_state(self):
        return ReducedState(stages=(Reduction("max", self.peak), Reduction("min", self.smallest_beta)), state=self.under)

    def initial_primitive_state(self):
        COUNTS["factory_calls"] += 1
        return state_from_reductions(self.resolution[:2], self.initial_reduced_state())
"""
)

ITERATED = (
    COMMON
    + """

class IteratedOrszagTang(CLASS):
    def initial_primitive_cell(self):
        return None

    def initial_magnetic_face(self):
        return None

    def initial_primitive_state(self):
        ni, nj, _ = self.resolution
        row = nj // 2
        peak = 0.0
        for ii in range(ni):
            peak = max(peak, density(self, ii, row))
        smallest = math.inf
        for ii in range(ni):
            if density(self, ii, row) < 0.9 * peak:
                continue
            smallest = min(smallest, beta(self, ii, row))
        amplitude = math.sqrt(smallest / TARGET_BETA) if math.isfinite(smallest) else 0.0

        def gas_state():
            for jj in range(nj):
                for ii in range(ni):
                    _, vx, vy, vz, pressure = self.cell_state(ii, jj)
                    yield (density(self, ii, jj), vx, vy, vz, pressure)

        def b_field(component):
            for jj in range(nj + (component == 1)):
                for ii in range(ni + (component == 0)):
                    yield amplitude * self.face_field(component, ii, jj)

        return (gas_state, partial(b_field, 0), partial(b_field, 1), partial(b_field, 2))
"""
)


@pytest.fixture(scope="module", params=sorted(VORTEX))
def regime(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def scripts(tmp_path_factory, regime: str) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("scripts")
    return _written(NORMALIZED, regime, root / "normalized_vortex.py"), _written(ITERATED, regime, root / "iterated_orszag_tang.py")


@pytest.fixture(scope="module")
def reference(tmp_path_factory, scripts) -> tuple[Path, Path]:
    """one grid seeded from the row walk and the nested-loop iterators, in a fresh interpreter"""
    out = tmp_path_factory.mktemp("single")
    ph.python(ph.snippet_args(REFERENCE, str(scripts[1]), str(out), str(STEPS), str(RESOLUTION[0]), str(RESOLUTION[1])), "reference", timeout=600)
    return _files(out)


def _launched(script: Path, out: Path, steps: int, counts: Path | None = None, extra=(), checkpoint: Path | None = None):
    """`simbi launch` on the three workers, asked to explain its plan: the run, the workers'
    initial-state, initial-field and reduction reports, and each worker's callback counts"""
    env = dict(ph.environment())
    if counts is not None:
        counts.mkdir()
        env["SIMBI_TEST_COUNTS"] = str(counts)
    args = ["--max-steps", str(steps), "--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]},1", "--checkpoint-interval", "1e9", "--explain-plan", *extra]
    args += ["--checkpoint", str(checkpoint)] if checkpoint is not None else []
    run = ph.launch(script, out, 3, args=args, env=env, timeout=600, cuts=CUTS, owner=OWNER)
    assert sorted(run.exits) == [0, 1, 2] and all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    state = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in STATE.findall(run.stderr)}
    field = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in FIELD.findall(run.stderr)}
    agreed = {int(found[0]): (int(found[1]), found[2], int(found[3])) for found in REDUCTIONS.findall(run.stderr)}
    by_worker = {}
    for path in counts.glob("*.json") if counts is not None else []:
        record = json.loads(path.read_text())
        by_worker.setdefault(record.pop("worker"), []).append(record)
    return run, state, field, agreed, by_worker


def test_three_workers_agree_on_the_reduced_values_and_publish_the_single_grids_state(tmp_path: Path, scripts, reference) -> None:
    initial, final = reference
    run, state, field, agreed, counts = _launched(scripts[0], tmp_path / "three", STEPS, counts=tmp_path / "counts")
    # every worker reports the same two agreed values, over three contributions a stage
    assert sorted(agreed) == [0, 1, 2] and len({report for report in agreed.values()}) == 1, f"the workers report {agreed}"
    stages, values, words = agreed[0]
    peak, smallest = (float(value) for value in values.split(","))
    assert (stages, words) == (2, 6) and peak > 0.0 and 0.0 < smallest < float("inf"), f"the agreed values are {agreed[0]}"
    # each worker evaluated the rows and points of its own tiles and none called the factory
    for worker, shapes in TILES.items():
        rows, points = sum(a * b for a, b in shapes), sum(sum(_points(shape)) for shape in shapes)
        assert state[worker][:4] == ("owned-cells", rows, rows, rows) and "agreed on the values reduced over the grid" in state[worker][5], f"worker {worker}: {state[worker]}"
        assert field[worker][:4] == ("owned-points", points, points, points), f"worker {worker}: {field[worker]}"
    assert FACTORY.findall(run.stderr) == [], "a worker that agreed on the reduced values called the whole-grid factory"
    # the callbacks: the row's 44 cells visited once a stage between the workers whose tiles hold
    # it, none by the worker whose tiles miss it, and each worker's own cells and points once
    assert sorted(counts) == [0, 1, 2] and all(len(records) == 1 for records in counts.values()), f"count records by worker: {counts}"
    assert {worker: records[0] for worker, records in counts.items()} == {
        worker: {
            "cell_calls": sum(a * b for a, b in shapes),
            "point_calls": sum(sum(_points(shape)) for shape in shapes),
            "stage_cells": [sum(a for a, _ in shapes)] * 2 if worker < 2 else [0, 0],
            "factory_calls": 0,
        }
        for worker, shapes in TILES.items()
    }, f"callback counts by worker: {counts}"
    assert ROW < CUTS[1][0] and sum(counts[worker][0]["stage_cells"][0] for worker in counts) == RESOLUTION[0]
    # the opening checkpoint and the evolution of one grid normalized by a walk in grid order
    _same_state(_files(tmp_path / "three")[0], initial, "the opening checkpoint under the agreed values")
    _same_state(run.final, final, "three workers under the agreed values")
    assert _divergence(_files(tmp_path / "three")[0]) < 1e-13
    # the normalization acted: the stored field's largest face is the unit field's scaled by the
    # agreed amplitude, which is another number than one
    with h5py.File(initial, "r") as f:
        largest = float(abs(f["level_0/partition_0/hydro/magnetic/B1/data"][()]).max())
    amplitude = (smallest / 6.0) ** 0.5
    assert abs(amplitude - 1.0) > 0.05 and largest > 0.0, f"the agreed amplitude is {amplitude}"


def test_a_resumed_worker_reduces_nothing_and_evaluates_nothing(tmp_path: Path, scripts, reference) -> None:
    _, final = reference
    first, _, _, _, _ = _launched(scripts[0], tmp_path / "first", STEPS // 2)
    run, state, field, agreed, counts = _launched(scripts[0], tmp_path / "resumed", STEPS, counts=tmp_path / "counts", checkpoint=first.final)
    assert agreed == {}, f"a resumed launch reduced {agreed}"
    for worker in (0, 1, 2):
        assert state[worker][:3] == ("checkpoint", 0, 0) and "no value is reduced and no cell evaluated" in state[worker][5], f"worker {worker}: {state[worker]}"
        assert field[worker][:3] == ("checkpoint", 0, 0), f"worker {worker}: {field[worker]}"
    assert all(records[0] == {"cell_calls": 0, "point_calls": 0, "stage_cells": [0, 0], "factory_calls": 0} for records in counts.values()) and sorted(counts) == [0, 1, 2], f"{counts}"
    assert FACTORY.findall(run.stderr) == []
    _same_state(run.final, final, "three workers resumed under the agreed values")


def test_single_precision_tiles_of_a_reduced_state_walk_the_whole_grid_and_say_so(tmp_path: Path, scripts) -> None:
    run, state, field, agreed, _ = _launched(scripts[0], tmp_path / "narrow", 1, extra=("--field-precision", "f32"))
    assert agreed == {}
    for worker in (0, 1, 2):
        assert state[worker][0] == "whole-grid-iterator" and "single-precision tiles seed from the whole grid where the config reduces values over it" in state[worker][5], f"worker {worker}: {state[worker]}"
    assert sorted(int(worker) for worker in FACTORY.findall(run.stderr)) == [0, 1, 2]
