# =============================================================================
# test_launch_initial_field.py
#
# the initial state of a launched magnetized run whose config states its gas
# cell by cell and its field point by point: the orszag-tang vortex, newtonian
# and relativistic.
# every worker evaluates the cells and the staggered points of the tiles it
# owns and leaves the config's whole-grid factory uncalled:
# - two and four workers under uneven cuts and a permuted owner map, several
#   tiles on one worker and every cut between two workers, publish the single
#   grid's initial checkpoint and its state after a few steps bit for bit, in
#   double precision, with a field that varies across each cut and a discrete
#   divergence at roundoff computed here from the stored faces; a launch
#   resumed under another partition reaches the same state
# - a resumed worker calls the cell function once, for the row the contract
#   is checked on, and the face function and the factory zero times: the
#   checkpoint supplies its fields
# - the reference is the same vortex stated as whole-grid iterators in nested
#   loops, which every worker walks in full and says so
# - with the config's callbacks counted in every worker process, a worker
#   calls the cell function once per owned cell, the face function once per
#   point of its tiles, and the whole-grid factory zero times
# - a worker that evaluates its faces one index off holds another value than
#   its neighbor on the faces of their cut, and the launch is refused naming
#   the shared face; displaced on faces inside its own tile alone, it
#   publishes another initial state, and the comparison reports it
# - at a fixed cell count per worker, each worker's evaluated points equal the
#   points of its own tiles as the grid grows with the workers
# - in single precision the workers evaluate the same double-precision values,
#   narrow each once where it enters a field, and publish the bits of one
#   single-precision grid
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_field.py
# =============================================================================
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import _same_state

pytestmark = [pytest.mark.simulation, ph.cpu_only]

STEPS = 6
# no power of two along either axis, so an offset tile lands on other points than its own
RESOLUTION = (44, 36)
CELLS = RESOLUTION[0] * RESOLUTION[1]
# the two cuts and the owner map of the two-worker launches: tiles of 17 x 25, 27 x 25,
# 17 x 11 and 27 x 11 cells, the first and the last on worker 1
CUTS, OWNER = [[17], [25]], [1, 0, 0, 1]
STATE = re.compile(
    r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)"
)
FIELD = re.compile(r"SIMBI initial field: worker=(\d+)/\d+ source=(\S+) points_evaluated=(\d+) points_retained=(\d+) owned_points=(\d+) global_points=(\d+)")
FACTORY = re.compile(r"SIMBI initial factory: worker=(\d+)/\d+")

# the two vortices: the config's module and class, and its uniform density and pressure as the
# nested loops state them
VORTEX = {
    "nmhd": ("simbi_configs.examples.newtonian.nmhd_orszag_tang", "NewtonianOrszagTang", "25.0 / (36.0 * math.pi)", "5.0 / (12.0 * math.pi)"),
    "rmhd": ("simbi_configs.examples.srmhd.rmhd_orszag_tang", "OrszagTang", "float(self.adiabatic_index) ** 2", "float(self.adiabatic_index)"),
}
REGIMES = sorted(VORTEX)


def _script(regime: str) -> str:
    """the vortex's own config file, its gas stated cell by cell and its field point by point"""
    return VORTEX[regime][0].replace(".", "/") + ".py"


# the vortex as whole-grid iterators in nested loops, the statement the cell and face functions
# replaced: an independent walk of the same formulas
ITERATORS = """
import math
from functools import partial

from MODULE import CLASS


class IteratedOrszagTang(CLASS):
    def initial_primitive_cell(self):
        return None

    def initial_magnetic_face(self):
        return None

    def initial_primitive_state(self):
        def gas_state():
            ni, nj, nk = self.resolution
            xbounds, ybounds = self.bounds[0], self.bounds[1]
            rho0 = RHO0
            p0 = P0
            v0 = self.v0
            dx = (xbounds[1] - xbounds[0]) / ni
            dy = (ybounds[1] - ybounds[0]) / nj
            for kk in range(nk):
                for jj in range(nj):
                    y = ybounds[0] + (jj + 0.5) * dy
                    for ii in range(ni):
                        x = xbounds[0] + (ii + 0.5) * dx
                        yield (rho0, -v0 * math.sin(2.0 * math.pi * y), +v0 * math.sin(2.0 * math.pi * x), 0.0, p0)

        def b_field(bn):
            ni, nj, nk = self.resolution
            xbounds, ybounds = self.bounds[0], self.bounds[1]
            dx = (xbounds[1] - xbounds[0]) / ni
            dy = (ybounds[1] - ybounds[0]) / nj
            b0 = self.b0
            for kk in range(nk + (bn == "bz")):
                for jj in range(nj + (bn == "by")):
                    for ii in range(ni + (bn == "bx")):
                        if bn == "bx":
                            yield -b0 * math.sin(2.0 * math.pi * (ybounds[0] + (jj + 0.5) * dy))
                        elif bn == "by":
                            yield +b0 * math.sin(4.0 * math.pi * (xbounds[0] + (ii + 0.5) * dx))
                        else:
                            yield 0.0

        return (gas_state, partial(b_field, "bx"), partial(b_field, "by"), partial(b_field, "bz"))
"""

REFERENCE = """
import importlib.util
import sys
from simbi.simulation import runner
script, out, steps, rx, ry = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
spec = importlib.util.spec_from_file_location("iterated", script)
module = importlib.util.module_from_spec(spec)
sys.modules["iterated"] = module
spec.loader.exec_module(module)
runner.run(module.IteratedOrszagTang(resolution=(rx, ry, 1), data_directory=out, checkpoint_interval=1e9), compute_mode="cpu", max_steps=steps)
"""

# the vortex with its callbacks counted: every process that evaluated a cell, a point or the
# whole-grid factory writes its counts at exit, with the launch arguments naming its worker.
# under SIMBI_TEST_DISPLACED_WORKER that worker evaluates its field one index further along y:
# every point of it, or under SIMBI_TEST_DISPLACED_INSIDE the x faces 20 to 40 alone, which lie
# inside the tile the worker holds beyond the cut at column 17
COUNTED = """
import atexit
import json
import os
import sys

from MODULE import CLASS

COUNTS = {"cell_calls": 0, "point_calls": [0, 0, 0], "factory_calls": 0}
WORKER = int(sys.argv[sys.argv.index("--worker") + 1]) if "--worker" in sys.argv else None
DISPLACED = WORKER is not None and os.environ.get("SIMBI_TEST_DISPLACED_WORKER") == str(WORKER)
INSIDE = "SIMBI_TEST_DISPLACED_INSIDE" in os.environ


@atexit.register
def report():
    if WORKER is not None:
        with open(os.path.join(os.environ["SIMBI_TEST_COUNTS"], f"{os.getpid()}.json"), "w") as out:
            json.dump({**COUNTS, "worker": WORKER}, out)


class CountedOrszagTang(CLASS):
    def counted_cell(self, ii, jj):
        COUNTS["cell_calls"] += 1
        return self.cell_state(ii, jj)

    def counted_point(self, component, ii, jj):
        COUNTS["point_calls"][component] += 1
        displaced = DISPLACED and (not INSIDE or (component == 0 and 20 <= ii <= 40))
        return self.face_field(component, ii, jj + displaced)

    def initial_primitive_cell(self):
        return self.counted_cell

    def initial_magnetic_face(self):
        return self.counted_point

    def initial_primitive_state(self):
        COUNTS["factory_calls"] += 1
        return super().initial_primitive_state()
"""


def _points(shape: tuple[int, int]) -> list[int]:
    """the staggered points of the three components over a box of cells: x faces, y faces, cell centers"""
    return [(shape[0] + 1) * shape[1], shape[0] * (shape[1] + 1), shape[0] * shape[1]]


def _files(out: Path) -> tuple[Path, Path]:
    """a run's initial checkpoint and its final one"""
    first, last = sorted(out.glob("*.chkpt.000_000.h5")), sorted(out.glob("*final*.h5"))
    assert len(first) == 1 and len(last) == 1, f"{out} holds {sorted(p.name for p in out.iterdir())}"
    return first[0], last[0]


def _written(template: str, regime: str, path: Path) -> Path:
    """a script template written for one vortex"""
    module, name, rho0, p0 = VORTEX[regime]
    path.write_text(template.replace("MODULE", module).replace("CLASS", name).replace("RHO0", rho0).replace("P0", p0))
    return path


@pytest.fixture(scope="module", params=REGIMES)
def regime(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def iterated(tmp_path_factory, regime: str) -> Path:
    return _written(ITERATORS, regime, tmp_path_factory.mktemp("iterated") / "iterated_orszag_tang.py")


@pytest.fixture(scope="module")
def reference(tmp_path_factory, iterated: Path) -> tuple[Path, Path]:
    """the single grid seeded from the nested-loop iterators, in a fresh interpreter"""
    out = tmp_path_factory.mktemp("single")
    ph.python(ph.snippet_args(REFERENCE, str(iterated), str(out), str(STEPS), str(RESOLUTION[0]), str(RESOLUTION[1])), "reference", timeout=600)
    return _files(out)


def _launched(script, out: Path, steps: int, workers: int, resolution=RESOLUTION, extra=(), env=None, checkpoint: Path | None = None, **layout):
    """`simbi launch` asked to explain its plan: the run, each worker's initial-state report and
    each worker's initial-field report as (source, evaluated, retained, owned, global)"""
    args = ["--max-steps", str(steps), "--resolution", f"{resolution[0]},{resolution[1]},1", "--checkpoint-interval", "1e9", "--explain-plan", *extra]
    args += ["--checkpoint", str(checkpoint)] if checkpoint is not None else []
    run = ph.launch(script, out, workers, args=args, env=env or ph.environment(), timeout=600, **layout)
    assert sorted(run.exits) == list(range(workers)) and all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    state = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in STATE.findall(run.stderr)}
    field = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in FIELD.findall(run.stderr)}
    assert sorted(state) == sorted(field) == list(range(workers)), f"initial-state reports from {sorted(state)}, initial-field reports from {sorted(field)}, of {workers} workers"
    return run, state, field


def _owned(run, state: dict, field: dict) -> tuple[dict[int, int], dict[int, int]]:
    """each worker's evaluated rows and points, every worker having evaluated and kept those of
    its own tiles alone and none having called the whole-grid factory"""
    for worker in state:
        source, evaluated, retained, owned, _, reason = state[worker]
        assert source == "owned-cells" and evaluated == retained == owned, f"worker {worker} reports rows {state[worker]}: {reason}"
        source, evaluated, retained, owned, _ = field[worker]
        assert source == "owned-points" and evaluated == retained == owned, f"worker {worker} reports points {field[worker]}"
    assert FACTORY.findall(run.stderr) == [], "a worker that evaluated its own tiles called the whole-grid factory"
    return {worker: report[1] for worker, report in state.items()}, {worker: report[1] for worker, report in field.items()}


def _restored(run, state: dict, field: dict) -> None:
    """every resumed worker evaluated one row and no point, and none called the whole-grid factory"""
    for worker in state:
        assert state[worker][:3] == ("checkpoint", 1, 1) and "the checkpoint restores every field" in state[worker][5], f"resumed worker {worker} reports rows {state[worker]}"
        assert field[worker][:3] == ("checkpoint", 0, 0) and field[worker][3] > 0, f"resumed worker {worker} reports points {field[worker]}"
    assert FACTORY.findall(run.stderr) == [], "a resumed worker called the whole-grid factory"


def _faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """the stored face fields: B1 over (y, x faces) and B2 over (y faces, x)"""
    with h5py.File(path, "r") as f:
        b1, b2 = f["level_0/partition_0/hydro/magnetic/B1/data"][()], f["level_0/partition_0/hydro/magnetic/B2/data"][()]
    assert b1.shape == (RESOLUTION[1], RESOLUTION[0] + 1) and b2.shape == (RESOLUTION[1] + 1, RESOLUTION[0]), f"face shapes {b1.shape}, {b2.shape}"
    assert b1.dtype == np.float64 and b2.dtype == np.float64, f"faces stored as {b1.dtype}, {b2.dtype}"
    return b1, b2


def _divergence(path: Path) -> float:
    """the largest discrete divergence over the cells, in units of the largest face value over a
    cell width: the outflow through each cell's four faces on the unit square"""
    b1, b2 = _faces(path)
    div = (b1[:, 1:] - b1[:, :-1]) * RESOLUTION[0] + (b2[1:, :] - b2[:-1, :]) * RESOLUTION[1]
    return float(abs(div).max() / (max(abs(b1).max(), abs(b2).max()) * max(RESOLUTION)))


def test_workers_evaluating_their_own_cells_and_faces_publish_the_single_grids_state(tmp_path: Path, regime: str, reference) -> None:
    initial, final = reference
    MHD_SCRIPT = _script(regime)
    # the field varies across each cut: B1 along y through the cut at row 25, B2 along x through
    # the cut at column 17, so a tile evaluated at another tile's indices holds other values
    b1, b2 = _faces(initial)
    assert b1[24, 0] != b1[25, 0] and b2[0, 16] != b2[0, 17] and len({float(v) for v in b1[:, 0]}) > RESOLUTION[1] // 2
    # two workers over uneven cuts along both axes, two tiles each, every cut between the two
    two, state, field = _launched(MHD_SCRIPT, tmp_path / "two", STEPS, 2, cuts=CUTS, owner=OWNER)
    rows, points = _owned(two, state, field)
    assert rows == {0: 27 * 25 + 17 * 11, 1: 17 * 25 + 27 * 11}, f"the owner map 1, 0, 0, 1 gives {rows}"
    assert points == {0: sum(_points((27, 25))) + sum(_points((17, 11))), 1: sum(_points((17, 25))) + sum(_points((27, 11)))}, f"points by worker: {points}"
    # the faces on the two cuts are evaluated by the tile on each side
    assert sum(points.values()) == sum(_points(RESOLUTION)) + RESOLUTION[1] + RESOLUTION[0] and all(report[4] == sum(_points(RESOLUTION)) for report in field.values())
    _same_state(_files(tmp_path / "two")[0], initial, "the initial state of two workers under a permuted owner map")
    _same_state(two.final, final, "two workers under a permuted owner map")
    for label, path in (("initial", _files(tmp_path / "two")[0]), ("final", two.final)):
        assert _divergence(path) < 1e-13, f"the {label} launched field has a relative divergence of {_divergence(path):.3e}"
    with h5py.File(initial, "r") as a, h5py.File(final, "r") as b:
        moved = a["level_0/partition_0/hydro/magnetic/B1/data"][()] != b["level_0/partition_0/hydro/magnetic/B1/data"][()]
    assert moved.any(), "the field stands where it was seeded; the evolution compares nothing"
    # four workers, three uneven tiles along x and two along y, six tiles dealt out of order
    four, state, field = _launched(MHD_SCRIPT, tmp_path / "four", STEPS, 4, cuts=[[9, 30], [13]], owner=[3, 1, 0, 2, 0, 1])
    rows, _ = _owned(four, state, field)
    assert sum(rows.values()) == CELLS, f"four workers evaluated {rows} of {CELLS}"
    _same_state(_files(tmp_path / "four")[0], initial, "the initial state of four workers")
    _same_state(four.final, final, "four workers")
    # the two-worker run stopped partway and resumed on three workers under other cuts
    partial, _, _ = _launched(MHD_SCRIPT, tmp_path / "partial", STEPS // 2, 2, cuts=CUTS, owner=OWNER)
    resumed, state, field = _launched(MHD_SCRIPT, tmp_path / "resumed", STEPS, 3, cuts=[[12, 31], []], owner=[2, 0, 1], checkpoint=partial.final)
    _restored(resumed, state, field)
    _same_state(resumed.final, final, "three workers resumed from two under other cuts")


@pytest.mark.parametrize("padded", [True, False], ids=["padded", "compact"])
def test_a_field_stated_as_whole_grid_iterators_is_walked_in_full_by_every_worker(
    tmp_path: Path, reference, iterated: Path, regime: str, padded: bool,
) -> None:
    initial, final = reference
    if not padded:
        compact = ITERATORS.replace('nk + (bn == "bz")', 'nk')
        assert compact != ITERATORS
        iterated = _written(compact, regime, tmp_path / "compact.py")
    run, state, field = _launched(iterated, tmp_path / "two", STEPS, 2, cuts=CUTS, owner=OWNER)
    # padded Bz repeats the transverse plane. each worker checks both copies and stores one.
    retained = sum(_points(RESOLUTION))
    walked = retained + CELLS if padded else retained
    owned = {0: [(27, 25), (17, 11)], 1: [(17, 25), (27, 11)]}
    for worker in (0, 1):
        assert state[worker][:3] == ("whole-grid-iterator", CELLS, CELLS) and "iterator over the whole grid" in state[worker][5], f"worker {worker}: {state[worker]}"
        points = sum(sum(_points(shape)) for shape in owned[worker])
        assert 0 < points < retained
        assert field[worker] == ("whole-grid-iterator", walked, retained, points, retained), f"worker {worker}: {field[worker]}"
    assert sorted(int(worker) for worker in FACTORY.findall(run.stderr)) == [0, 1], "each worker calls the whole-grid factory once"
    _same_state(_files(tmp_path / "two")[0], initial, "the initial state of the iterated vortex on two workers")
    _same_state(run.final, final, "the iterated vortex on two workers")


def _counted(tmp_path: Path, regime: str, name: str, displaced: int | None = None, inside: bool = False, expect_ok: bool = True, steps: int = 1, checkpoint: Path | None = None):
    script, counts = _written(COUNTED, regime, tmp_path / "counted_orszag_tang.py"), tmp_path / f"{name}-counts"
    counts.mkdir()
    env = {**ph.environment(), "SIMBI_TEST_COUNTS": str(counts)}
    if displaced is not None:
        env["SIMBI_TEST_DISPLACED_WORKER"] = str(displaced)
    if inside:
        env["SIMBI_TEST_DISPLACED_INSIDE"] = "1"
    if not expect_ok:
        args = ["--max-steps", "1", "--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]},1", "--checkpoint-interval", "1e9"]
        return ph.launch(script, tmp_path / name, 2, args=args, env=env, timeout=600, cuts=CUTS, owner=OWNER, expect_ok=False), {}, {}, {}
    run, state, field = _launched(script, tmp_path / name, steps, 2, env=env, checkpoint=checkpoint, cuts=CUTS, owner=OWNER)
    by_worker: dict[int, list[dict]] = {}
    for path in counts.glob("*.json"):
        record = json.loads(path.read_text())
        by_worker.setdefault(record.pop("worker"), []).append(record)
    return run, state, field, by_worker


def test_a_worker_calls_the_cell_and_face_functions_once_per_owned_point_and_no_factory(tmp_path: Path, regime: str) -> None:
    run, state, field, counts = _counted(tmp_path, regime, "counted")
    rows, _ = _owned(run, state, field)
    assert sorted(counts) == [0, 1] and all(len(records) == 1 for records in counts.values()), f"count records by worker: {counts}"
    tiles = {0: [(27, 25), (17, 11)], 1: [(17, 25), (27, 11)]}
    assert {worker: records[0] for worker, records in counts.items()} == {
        worker: {"cell_calls": rows[worker], "point_calls": [sum(_points(shape)[component] for shape in shapes) for component in range(3)], "factory_calls": 0}
        for worker, shapes in tiles.items()
    }, f"callback counts by worker: {counts}"


def test_a_resumed_worker_calls_the_cell_function_once_and_the_face_function_and_factory_never(tmp_path: Path, regime: str) -> None:
    first, _, _, _ = _counted(tmp_path, regime, "first", steps=2)
    run, state, field, counts = _counted(tmp_path, regime, "resumed", steps=4, checkpoint=first.final)
    _restored(run, state, field)
    with h5py.File(run.final, "r") as f:
        assert int(f["level_0"].attrs["iteration"]) == 4, "the resumed run took no step past its checkpoint"
    assert sorted(counts) == [0, 1] and all(len(records) == 1 for records in counts.values()), f"count records by worker: {counts}"
    assert all(records[0] == {"cell_calls": 1, "point_calls": [0, 0, 0], "factory_calls": 0} for records in counts.values()), f"callback counts of the resumed workers: {counts}"


def test_a_worker_evaluating_its_faces_one_index_off_is_reported(tmp_path: Path, regime: str, reference) -> None:
    initial, _ = reference
    # every point of worker 0 displaced: the x faces of the cut at column 17 vary along y, so the
    # two workers hold two values there and the launch is refused before its first step
    refused, _, _, _ = _counted(tmp_path, regime, "refused", displaced=0, expect_ok=False)
    said = " ".join(refused.stderr.replace("│", " ").split())
    assert refused.returncode != 0 and "shared-face mismatch on bface0 across axis 0" in said, said[-2000:]
    # the x faces inside worker 0's tile displaced: the launch runs and publishes another state
    run, state, field, counts = _counted(tmp_path, regime, "displaced", displaced=0, inside=True)
    _owned(run, state, field)
    assert counts[0][0]["point_calls"][0] > 0, "the displaced worker evaluated no face"
    with pytest.raises(ph.NumericalDisagreement) as raised:
        _same_state(_files(tmp_path / "displaced")[0], initial, "the initial state with worker 0's faces one index off")
    # the first dataset the comparison meets that the displaced x faces reach: the cell field they average to
    assert "level_0/conserved/b1 differs" in str(raised.value), f"the comparison names {raised.value}"
    # the control: the same counted config, undisplaced, holds the reference's initial state
    _counted(tmp_path, regime, "control")
    _same_state(_files(tmp_path / "control")[0], initial, "the initial state of the counted vortex")


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_each_worker_evaluates_the_points_of_its_own_tiles_as_the_grid_grows(tmp_path: Path, regime: str, workers: int) -> None:
    # 40 x 36 cells a worker: the grid grows along x with the worker count
    tile, resolution = (40, 36), (40 * workers, 36)
    run, state, field = _launched(_script(regime), tmp_path / "points", 1, workers, resolution=resolution, shape=(workers, 1))
    rows, points = _owned(run, state, field)
    assert rows == {worker: tile[0] * tile[1] for worker in range(workers)}, f"{workers} workers evaluated rows {rows}"
    assert points == {worker: sum(_points(tile)) for worker in range(workers)}, f"{workers} workers evaluated points {points}"
    # a worker's points exceed its share of the whole grid's by the x faces on its shared cuts
    assert sum(points.values()) == sum(_points(resolution)) + (workers - 1) * tile[1]


def test_single_precision_workers_seed_from_their_own_cells_and_faces(tmp_path: Path, regime: str, iterated: Path) -> None:
    # one grid in single precision, seeded from the nested-loop iterators through `simbi run`,
    # to an end time a few steps away
    ending = ("--end-time", "0.02", "--field-precision", "f32")
    args = ["--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]},1", "--checkpoint-interval", "1e9", *ending]
    ph.python(["-m", "simbi.cli", "run", str(iterated), "--data-directory", str(tmp_path / "single"), *args], "single-precision reference", timeout=600)
    initial, final = _files(tmp_path / "single")
    with h5py.File(final, "r") as f:
        steps = int(f["level_0"].attrs["iteration"])
    assert 3 <= steps <= 40, f"the single-precision reference took {steps} steps"
    with h5py.File(initial, "r") as f:
        stored = {f["level_0/partition_0/hydro/magnetic/B1/data"].dtype, f["level_0/conserved/den"].dtype}
    assert stored == {np.dtype(np.float32)}, f"the single-precision reference stores {stored}"
    # each worker narrows the double-precision values of its own cells and points where they enter its fields
    run, state, field = _launched(_script(regime), tmp_path / "narrow", 1000, 2, extra=ending, cuts=CUTS, owner=OWNER)
    rows, _ = _owned(run, state, field)
    assert rows == {0: 27 * 25 + 17 * 11, 1: 17 * 25 + 27 * 11}
    _same_state(_files(tmp_path / "narrow")[0], initial, "the single-precision initial state of two workers")
    _same_state(run.final, final, "two single-precision workers")
