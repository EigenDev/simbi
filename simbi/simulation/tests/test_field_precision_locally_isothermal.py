# =============================================================================
# test_field_precision_locally_isothermal.py
#
# a locally isothermal gas in each field precision, through `simbi run` and
# `simbi launch`: a smooth state on the flat cartesian plane, 48 by 32 cells,
# whose sound speed squared cs^2(x, y) varies along both axes and across
# every cut. each row states (rho, v1, v2, p) with p = cs^2 rho, cell by cell,
# and the run derives the closure p / rho once and holds it.
# in each precision, on the plane periodic along both axes
# - the run on the whole grid reaches its end time and stores, in every own
#   cell of its opening and its final file, the closure the rows state at the
#   cell's global index, the quotient formed in f64 and narrowed once
# - every halo cell of the stored closure holds the own cell a whole number
#   of periods away, on each axis and in each corner
# - the total mass, summed in f64 from the stored cells, is held to the
#   rounding of the precision
# - a launch of six uneven tiles on three workers, one cut inside a worker
#   and the others between workers, evaluates each worker's own cells and no
#   others, and opens and ends on the bits of the whole grid, the closure and
#   its halo included
# - four uneven in-process tiles do the same, and their scheduled checkpoint
#   resumes on tiles cut at other cells and on the workers to the
#   uninterrupted run, each resumed worker evaluating one row and taking its
#   closure from the checkpoint
# - a checkpoint whose closure halo holds the nearest own cell in place of
#   the periodic image resumes, on the whole grid, on tiles and on the
#   workers, to the uninterrupted run with the halo rebuilt, and is left as
#   it was
# - a checkpoint of the shifted plane resumed under the rows of the unshifted
#   one, whose stated closure leaves the stored one in most cells, ends on the
#   bits of the shifted plane's uninterrupted run: the resumed run marches on
#   the stored closure from its first step
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the plane's closure is even about y = 0, so its first halo layer across y
# holds one value under either continuation. a second plane, its closure
# shifted along y, tells the periodic image from the nearest cell in every
# halo layer of both axes: periodic along both axes its halo holds the image,
# and periodic along x and open along y it holds the image along x and the
# nearest own cell along y, on the whole grid, on the tiles and on the workers.
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_locally_isothermal.py
# =============================================================================
import hashlib
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import CELLS, CUTS, END_TIME, FACTORY, INTERVAL, REJECTED_STEP, RESOLUTION, STATE, TILES, _own
from simbi.simulation.tests.test_field_precision_isothermal import _density, _fields, _opening
from simbi.simulation.tests.test_field_precision_isothermal import _same as _same_fields
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

# six uneven tiles, 14, 16 and 18 columns by 13 and 19 rows, dealt to three workers in tile
# order (the last axis fastest): worker 0 holds the two tiles of the first column strip, with the
# cut at row 13 inside it, and every other cut lies between workers
LAUNCH_CUTS = [[14, 30], [13]]
OWNER = [0, 0, 1, 2, 2, 1]
OWNED = [14 * 32, 16 * 13 + 18 * 19, 16 * 19 + 18 * 13]
PLANE = '''
import json
import math
import os
from typing import Annotated

from pydantic import computed_field

from simbi import ProblemParam, SimbiProblem
from simbi.simulation.cellwise import gas_state_from_cells
from simbi.types import BoundaryCondition, CoordSystem, Regime

TAU = 2.0 * math.pi
# the shift of the closure along y, in periods
SHIFT = float(os.environ.get("PLANE_Y_SHIFT", "0.0"))


def closure(x: float, y: float) -> float:
    """the prescribed sound speed squared"""
    return 0.6 + 0.25 * math.sin(TAU * x) * math.cos(TAU * (y + SHIFT))


class Plane(SimbiProblem):
    sound_speed: Annotated[float, ProblemParam(1.0, description="the reference sound speed, which the local closure replaces")]
    resolution: Annotated[tuple[int, int], ProblemParam((48, 32), cli=True, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0), (0.0, 1.0)], description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.ISOTHERMAL, description="physics regime")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition.PERIODIC, BoundaryCondition(os.environ.get("PLANE_Y_FACES", "periodic"))], description="boundary conditions [x, y]"),
    ]
    end_time: Annotated[float, ProblemParam(1.0, cli=True, checkpoint_safe=True, description="simulation end time")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("PLANE_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("PLANE_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    @computed_field
    @property
    def locally_isothermal(self) -> bool:
        return True

    def cell_state(self, ii: int, jj: int) -> tuple[float, float, float, float]:
        """the row (rho, v1, v2, p) of the cell at global index (ii, jj)"""
        nx, ny = self.resolution
        x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
        rho = 1.0 + 0.2 * math.sin(TAU * x) * math.cos(TAU * y)
        return (rho, 0.3 * math.cos(TAU * y), 0.2 * math.sin(TAU * x), closure(x, y) * rho)

    def initial_primitive_cell(self):
        return self.cell_state

    def initial_primitive_state(self):
        return gas_state_from_cells(self.resolution, self.cell_state)
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("locally-isothermal-plane") / "plane.py"
    path.write_text(PLANE)
    return path


def _go(kind: str, script: Path, out: Path, *flags: str, tiles: str | None = None, y_faces: str = "periodic", shift: float = 0.0) -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the plane; `tiles` names the in-process cuts of `TILES`,
    `y_faces` the condition on the two faces across y and `shift` the closure's shift along y"""
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", RESOLUTION, "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = ph.environment()
    # each launched worker reports the source and the counts of its initial state
    env.update(SIMBI_EXPLAIN_PLAN="1", PLANE_Y_FACES=y_faces, PLANE_Y_SHIFT=repr(shift))
    if tiles is not None:
        env.update(PLANE_TILES="4", PLANE_CUTS=json.dumps(TILES[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _layout(path: Path) -> Path:
    """six uneven tiles on three workers under `OWNER`"""
    return ph.write_layout(path, 3, cuts=LAUNCH_CUTS, owner=OWNER)


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[str, Path]:
    """the run on the whole periodic grid in each precision"""
    root = tmp_path_factory.mktemp("locally-isothermal-precision")
    for precision in ("f64", "f32"):
        _go("run", script, root / precision, *FLAGS[precision])
    return {precision: root / precision for precision in ("f64", "f32")}


# the shift of the second plane's closure along y, in periods
SHIFT = 0.13


@pytest.fixture(scope="module")
def shifted(tmp_path_factory, script: Path) -> dict[tuple[str, str], Path]:
    """the run of the shifted plane on the whole grid, by its faces across y and its precision"""
    root = tmp_path_factory.mktemp("locally-isothermal-shifted")
    for y_faces in ("periodic", "outflow"):
        for precision in ("f64", "f32"):
            _go("run", script, root / y_faces / precision, *FLAGS[precision], y_faces=y_faces, shift=SHIFT)
    return {(y_faces, precision): root / y_faces / precision for y_faces in ("periodic", "outflow") for precision in ("f64", "f32")}


def _stored_closure(path: Path) -> np.ndarray:
    """the closure dataset as the file stores it, halo included"""
    with h5py.File(path, "r") as f:
        assert "iso_cs2" in f["level_0"], f"{path.name} stores no closure: {sorted(f['level_0'])}"
        return f["level_0/iso_cs2"][()]


def _stated_closure(shift: float = 0.0) -> np.ndarray:
    """the closure the rows state at every global cell, in storage order (y, x): p / rho in f64"""
    ny, nx = CELLS
    out = np.empty(CELLS)
    for jj in range(ny):
        for ii in range(nx):
            x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
            rho = 1.0 + 0.2 * math.sin(2.0 * math.pi * x) * math.cos(2.0 * math.pi * y)
            out[jj, ii] = ((0.6 + 0.25 * math.sin(2.0 * math.pi * x) * math.cos(2.0 * math.pi * (y + shift))) * rho) / rho
    return out


def _closure_is_the_stated_one(path: Path, precision: str, label: str, shift: float = 0.0) -> None:
    """every own cell stores the closure stated at its global index, narrowed once"""
    stored = _stored_closure(path)
    assert stored.dtype == DTYPE[precision], f"{label}: the closure is stored as {stored.dtype}"
    got, want = _own(np.asarray(stored, dtype=np.float64)), _stated_closure(shift).astype(DTYPE[precision]).astype(np.float64)
    at = np.unravel_index(int(np.abs(got - want).argmax()), got.shape)
    assert np.array_equal(got, want), f"{label}: the closure of cell {at} is {got[at]} against the stated {want[at]}; {int((got != want).sum())} of {got.size} cells differ"


def _continued(own: np.ndarray, halo: int, y_periodic: bool) -> np.ndarray:
    """`own` with a halo of `halo` cells around it: the periodic image along x, and along y the
    periodic image or the nearest own cell"""
    ny, nx = own.shape
    rows = np.arange(-halo, ny + halo)
    rows = rows % ny if y_periodic else rows.clip(0, ny - 1)
    return own[np.ix_(rows, np.arange(-halo, nx + halo) % nx)]


def _halo_is_the_continuation(path: Path, label: str, y_periodic: bool = True, every_layer: bool = False) -> None:
    """every halo cell of the stored closure holds the own cell the boundary names: the image a
    whole number of periods away along a periodic axis, the nearest own cell along an open one.
    the fixture tells the two continuations apart in a halo layer where more than half the
    layer's cells differ between them: in every layer of both axes with `every_layer`, in a
    layer of each axis otherwise"""
    stored = _stored_closure(path)
    own = _own(stored)
    halo = (stored.shape[0] - CELLS[0]) // 2
    ny, nx = CELLS
    want = _continued(own, halo, y_periodic)
    nearest_x = own[np.ix_(np.arange(ny), np.arange(-halo, nx + halo).clip(0, nx - 1))]
    other_y = _continued(own, halo, not y_periodic)
    told = {
        "x": [int((nearest_x[:, column] != want[halo:-halo, column]).sum()) > ny // 2 for column in (*range(halo), *range(nx + halo, nx + 2 * halo))],
        "y": [int((other_y[row] != want[row]).sum()) > nx // 2 for row in (*range(halo), *range(ny + halo, ny + 2 * halo))],
    }
    for axis, layers in told.items():
        assert all(layers) if every_layer else any(layers), f"{label}: the two continuations along {axis} hold one value in halo layers {[k for k, seen in enumerate(layers) if not seen]}; the check is blind there"
    differ = stored != want
    at = np.unravel_index(int(differ.argmax()), differ.shape)
    assert not differ.any(), (
        f"{label}: {int(differ.sum())} of {stored.size - own.size} halo cells leave the continuation, the first at stored index {at}: "
        f"{stored[at]} against {want[at]}"
    )


def _same(got: Path, want: Path, label: str) -> None:
    """the fields and the clock, and the closure with the halo its rows store, bit for bit"""
    _same_fields(got, want, label)
    a, b = _stored_closure(got), _stored_closure(want)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f"{label}: the closure differs in {int((a != b).sum()) if a.shape == b.shape else 'shape'} of {a.size} values"


def _reports(done: subprocess.CompletedProcess) -> dict[int, tuple[str, int, int, int, int]]:
    """each worker's (source, rows evaluated, rows retained, own cells, grid cells)"""
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(done.stdout + done.stderr)}


def test_the_cell_function_yields_the_rows_of_the_nested_loop_generator_bit_for_bit(script: Path) -> None:
    spec = importlib.util.spec_from_file_location("locally_isothermal_plane", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nx, ny = 7, 5
    problem = module.Plane(resolution=(nx, ny))
    tau = 2.0 * math.pi
    # the generator the plane was first stated by: the row loop outside, the column loop inside
    want = []
    for jj in range(ny):
        for ii in range(nx):
            x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
            rho = 1.0 + 0.2 * math.sin(tau * x) * math.cos(tau * y)
            want.append((rho, 0.3 * math.cos(tau * y), 0.2 * math.sin(tau * x), (0.6 + 0.25 * math.sin(tau * x) * math.cos(tau * y)) * rho))
    got = [tuple(row) for row in problem.initial_primitive_state()()]
    assert len(got) == nx * ny and all(len(row) == 4 for row in got), f"{len(got)} rows of widths {sorted({len(row) for row in got})}"
    assert len({row[3] for row in got}) > nx, "the pressure repeats from cell to cell; the comparison says nothing of the order"
    bits = lambda rows: [struct.pack("<4d", *row) for row in rows]
    differ = [flat for flat, (a, b) in enumerate(zip(bits(got), bits(want))) if a != b]
    assert not differ, f"{len(differ)} rows leave the generator's, the first at {differ[0]}: {got[differ[0]]} against {want[differ[0]]}"
    cell = problem.initial_primitive_cell()
    assert bits([cell(ii, jj) for jj in range(ny) for ii in range(nx)]) == bits(want), "the cell function leaves the generator's rows"


def test_the_stated_closure_varies_across_every_cut() -> None:
    stated = _stated_closure()
    columns = {*CUTS[0], *LAUNCH_CUTS[0], *(placement[0][0] for placement in TILES.values())}
    rows = {*LAUNCH_CUTS[1], *(placement[1][0] for placement in TILES.values())}
    for cut in columns:
        assert np.abs(stated[:, cut] - stated[:, cut - 1]).max() > 1e-3, f"the closure is level across the cut at column {cut}"
    for cut in rows:
        assert np.abs(stated[cut] - stated[cut - 1]).max() > 1e-3, f"the closure is level across the cut at row {cut}"
    # a tile reading the closure from its own first cell in place of its global index
    assert not np.array_equal(stated[:, CUTS[0][0] : CUTS[0][0] + 14], stated[:, :14]), "the closure repeats from tile to tile; a tile's own origin would pass"
    assert not np.array_equal(stated[LAUNCH_CUTS[1][0] : LAUNCH_CUTS[1][0] + 13], stated[:13]), "the closure repeats from row strip to row strip"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_locally_isothermal_plane_runs_in_its_precision_on_the_stated_closure(wholes, precision: str) -> None:
    out = wholes[precision]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(whole).values())
    _closure_is_the_stated_one(initial, precision, f"{precision}: the opening file")
    _closure_is_the_stated_one(whole, precision, f"{precision}: the final file")
    den = _density(whole)
    bad = ~(np.isfinite(den) & (den > 0.0))
    at = np.unravel_index(int(bad.argmax()), bad.shape)
    assert not bad.any(), f"{precision}: {int(bad.sum())} cells hold an inadmissible density, the first at {at}: {den[at]}"
    assert not np.array_equal(den, _density(initial)), f"{precision}: the run left the seed as it was"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_closure_halo_of_the_periodic_plane_holds_the_periodic_image(wholes, shifted, precision: str) -> None:
    out = wholes[precision]
    for path in (_opening(out), *_scheduled(out), _only(out, "*final*.h5")):
        _halo_is_the_continuation(path, f"{precision}: {path.name}")
    # the shifted plane tells the image from the nearest cell in every halo layer
    out = shifted[("periodic", precision)]
    for path in (_opening(out), _only(out, "*final*.h5")):
        _closure_is_the_stated_one(path, precision, f"{precision}: {path.name} of the shifted plane", shift=SHIFT)
        _halo_is_the_continuation(path, f"{precision}: {path.name} of the shifted plane", every_layer=True)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_periodic_locally_isothermal_plane_holds_its_mass(wholes, precision: str) -> None:
    out = wholes[precision]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, den = _clock(whole)[0], _density(whole)
    # the flux of a face leaves one cell and enters its neighbor, the face on the periodic seam
    # among them, so the stored sum moves by the rounding of each cell's update alone: an
    # epsilon of the precision a step
    drift = abs(den.sum() / _density(initial).sum() - 1.0)
    print(f"LOCALLY ISOTHERMAL PLANE {precision}: steps {steps}, relative mass drift {drift:e}, in epsilon a step {drift / steps / float(np.finfo(DTYPE[precision]).eps):.3f}")
    assert drift <= steps * float(np.finfo(DTYPE[precision]).eps), f"{precision}: the mass drifts by {drift:e} over {steps} steps"


def test_the_single_precision_locally_isothermal_plane_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[precision], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    assert not np.array_equal(_density(narrow), _density(wide)), "the two precisions store the same values"
    apart = np.abs(_density(narrow) / _density(wide) - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"LOCALLY ISOTHERMAL PLANE: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_workers_evaluate_their_own_cells_and_hold_the_stated_closure(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    done = _go("launch", script, tmp_path / "launched", "--layout", str(_layout(tmp_path / "three.toml")), *FLAGS[precision])
    state = _reports(done)
    assert state == {worker: ("owned-cells", cells, cells, cells, 48 * 32) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {state}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{precision}: a worker that evaluated its own cells called the whole-grid generator"
    opened, final = _opening(tmp_path / "launched"), _only(tmp_path / "launched", "*final*.h5")
    _closure_is_the_stated_one(opened, precision, f"{precision}: the workers' opening file")
    _closure_is_the_stated_one(final, precision, f"{precision}: the workers' final file")
    _halo_is_the_continuation(opened, f"{precision}: the workers' opening file")
    _halo_is_the_continuation(final, f"{precision}: the workers' final file")
    _same(opened, _opening(out), f"{precision}: the opening state of three workers against the whole grid's")
    _same(final, _only(out, "*final*.h5"), f"{precision}: three workers against the whole grid")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_stated_closure_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _closure_is_the_stated_one(_opening(tmp_path / "tiles"), precision, f"{precision}: the tiles' opening file")
    _halo_is_the_continuation(_opening(tmp_path / "tiles"), f"{precision}: the tiles' opening file")
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole grid's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    done = _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    state = _reports(done)
    assert {worker: report[:4] for worker, report in state.items()} == {worker: ("checkpoint", 1, 1, cells) for worker, cells in enumerate(OWNED)}, f"{precision}: the resumed workers' seed reports {state}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{precision}: a resumed worker called the whole-grid generator"
    resumed = _only(tmp_path / "onto-workers", "*final*.h5")
    _closure_is_the_stated_one(resumed, precision, f"{precision}: the resumed workers' final file")
    _halo_is_the_continuation(resumed, f"{precision}: the resumed workers' final file")
    _same(resumed, whole, f"{precision}: the tiles' checkpoint resumed on three workers")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_checkpoint_with_the_nearest_cell_in_its_closure_halo_resumes_with_the_halo_rebuilt(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, mark = _only(out, "*final*.h5"), _scheduled(out)[0]
    assert _clock(whole)[0] - _clock(mark)[0] > 10, f"{precision}: the resumed leg runs {_clock(whole)[0] - _clock(mark)[0]} steps"
    # the file as a run under the earlier continuation wrote it: the own cells as stored, and
    # every halo cell of the closure the nearest own cell
    old = tmp_path / "old" / mark.name
    old.parent.mkdir()
    shutil.copy(mark, old)
    with h5py.File(old, "r+") as f:
        stored = f["level_0/iso_cs2"]
        own = _own(stored[()])
        halo = (stored.shape[0] - CELLS[0]) // 2
        nearest = own[np.ix_(np.arange(-halo, CELLS[0] + halo).clip(0, CELLS[0] - 1), np.arange(-halo, CELLS[1] + halo).clip(0, CELLS[1] - 1))]
        changed = int((nearest != stored[()]).sum())
        stored[...] = nearest
    assert changed > halo * (CELLS[0] + CELLS[1]), f"{precision}: the old halo differs from the periodic one in {changed} cells"
    assert np.array_equal(_own(_stored_closure(old)), _own(_stored_closure(mark))), f"{precision}: the old file's own cells moved"
    before = _digest(old)
    _go("run", script, tmp_path / "whole", "--checkpoint", str(old))
    _go("run", script, tmp_path / "tiles", "--checkpoint", str(old), tiles="second")
    done = _go("launch", script, tmp_path / "workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(old))
    assert {worker: report[:2] for worker, report in _reports(done).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{precision}: the resumed workers' seed reports {_reports(done)}"
    for placement in ("whole", "tiles", "workers"):
        resumed = _only(tmp_path / placement, "*final*.h5")
        _halo_is_the_continuation(resumed, f"{precision}: the old checkpoint resumed on the {placement}")
        # the uninterrupted run is the restart from the same own cells under the periodic halo
        _same(resumed, whole, f"{precision}: the old checkpoint resumed on the {placement} against the uninterrupted run")
    assert _digest(old) == before, f"{precision}: the resumed runs wrote into the checkpoint they read"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_resumed_run_marches_on_the_closure_its_checkpoint_stores(tmp_path: Path, script: Path, wholes, shifted, precision: str) -> None:
    # the two planes state one density and one velocity and differ in the closure alone, so a
    # checkpoint of the shifted plane resumed under the rows of the unshifted one holds own
    # cells whose stored closure leaves the closure its rows state
    out = shifted[("periodic", precision)]
    whole, mark = _only(out, "*final*.h5"), _scheduled(out)[0]
    assert _clock(whole)[0] - _clock(mark)[0] > 10, f"{precision}: the resumed leg runs {_clock(whole)[0] - _clock(mark)[0]} steps"
    stored, rows = _own(np.asarray(_stored_closure(mark), dtype=np.float64)), _stated_closure().astype(DTYPE[precision]).astype(np.float64)
    assert int((stored != rows).sum()) > stored.size // 2 and np.abs(stored - rows).max() > 0.05, (
        f"{precision}: the stored closure leaves the resuming rows' in {int((stored != rows).sum())} of {stored.size} cells, by {np.abs(stored - rows).max():e} at most"
    )
    # a run marching on the resuming rows' closure ends where the unshifted plane does
    assert not np.array_equal(_density(whole), _density(_only(wholes[precision], "*final*.h5"))), f"{precision}: the two closures end on one density; the comparison is blind"
    before = _digest(mark)
    _go("run", script, tmp_path / "whole", "--checkpoint", str(mark))
    _go("run", script, tmp_path / "tiles", "--checkpoint", str(mark), tiles="second")
    done = _go("launch", script, tmp_path / "workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(mark))
    assert {worker: report[:2] for worker, report in _reports(done).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{precision}: the resumed workers' seed reports {_reports(done)}"
    for placement in ("whole", "tiles", "workers"):
        resumed = _only(tmp_path / placement, "*final*.h5")
        _closure_is_the_stated_one(resumed, precision, f"{precision}: the shifted checkpoint resumed on the {placement} under the unshifted rows", shift=SHIFT)
        _halo_is_the_continuation(resumed, f"{precision}: the shifted checkpoint resumed on the {placement}", every_layer=True)
        # the shifted plane's uninterrupted run marched on the stored closure from its first step
        _same(resumed, whole, f"{precision}: the shifted checkpoint resumed on the {placement} under the unshifted rows against the shifted plane's uninterrupted run")
    assert _digest(mark) == before, f"{precision}: the resumed runs wrote into the checkpoint they read"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_closure_halo_follows_each_axis_on_a_plane_periodic_along_x_and_open_along_y(tmp_path: Path, script: Path, shifted, precision: str) -> None:
    out = shifted[("outflow", precision)]
    whole, opened = _only(out, "*final*.h5"), _opening(out)
    assert _clock(whole)[1] == float(END_TIME), f"{precision}: the run ends at {_clock(whole)}"
    for path in (opened, whole):
        _closure_is_the_stated_one(path, precision, f"{precision}: {path.name} of the mixed plane", shift=SHIFT)
        _halo_is_the_continuation(path, f"{precision}: {path.name} of the mixed plane", y_periodic=False, every_layer=True)
    _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first", y_faces="outflow", shift=SHIFT)
    done = _go("launch", script, tmp_path / "workers", "--layout", str(_layout(tmp_path / "three.toml")), *FLAGS[precision], y_faces="outflow", shift=SHIFT)
    assert {worker: report[:2] for worker, report in _reports(done).items()} == {worker: ("owned-cells", cells) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {_reports(done)}"
    for placement in ("tiles", "workers"):
        _halo_is_the_continuation(_opening(tmp_path / placement), f"{precision}: the opening file of the mixed plane on the {placement}", y_periodic=False, every_layer=True)
        _same(_opening(tmp_path / placement), opened, f"{precision}: the opening state of the mixed plane on the {placement}")
        _same(_only(tmp_path / placement, "*final*.h5"), whole, f"{precision}: the mixed plane on the {placement} against the whole grid")
    # the shifted plane periodic along both axes on the workers: the image in every halo layer
    periodic = shifted[("periodic", precision)]
    _go("launch", script, tmp_path / "ring", "--layout", str(_layout(tmp_path / "ring.toml")), *FLAGS[precision], shift=SHIFT)
    _halo_is_the_continuation(_opening(tmp_path / "ring"), f"{precision}: the opening file of the shifted periodic plane on the workers", every_layer=True)
    _same(_opening(tmp_path / "ring"), _opening(periodic), f"{precision}: the opening state of the shifted periodic plane on the workers")
    _same(_only(tmp_path / "ring", "*final*.h5"), _only(periodic, "*final*.h5"), f"{precision}: the shifted periodic plane on the workers against the whole grid")


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_locally_isothermal_plane_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
    steps = REJECTED_STEP + 1
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=(1, 1))
    assert clean.reports() == {0: (steps, 0)}, f"{precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=(1, 1))
    assert one.reports() == {0: (steps, 1)}, f"{precision}: (steps, rejections) per worker {one.reports()}"
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{precision}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(_density(clean.final), _density(one.final)), f"{precision}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=(1, 1))
    assert capped.reports() == {0: (steps, 0)}, f"{precision}: the capped control rejected a step"
    _same(one.final, capped.final, f"{precision}: one worker, a rejected stage against the capped clean launch")
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=CUTS)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{precision}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _closure_is_the_stated_one(three.final, precision, f"{precision}: the replayed workers' final file")
    _halo_is_the_continuation(three.final, f"{precision}: the replayed workers' final file")
    _same(three.final, capped.final, f"{precision}: three uneven workers, a rejected stage against the capped clean launch")
