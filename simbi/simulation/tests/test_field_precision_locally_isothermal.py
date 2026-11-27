# =============================================================================
# test_field_precision_locally_isothermal.py
#
# single-precision fields on a locally isothermal gas, through `simbi run` and
# `simbi launch`: a smooth periodic state on the flat cartesian plane, 48 by 32
# cells, whose sound speed squared cs^2(x, y) varies along both axes and
# across every cut. each row states (rho, v1, v2, p) with p = cs^2 rho, and
# the run derives the closure p / rho once and holds it.
# in each precision
# - the run on the whole grid reaches its end time and stores, in every own
#   cell of its opening and its final file, the closure the rows state at the
#   cell's global index, the quotient formed in f64 and narrowed once
# - a launch on three uneven workers and a run on four uneven in-process tiles
#   store that closure at the global index of every own cell and open and end
#   on the bits of the whole grid, the closure and its halo included; the
#   workers seed from the whole grid's rows and report why
# - the tiles' scheduled checkpoint resumes on tiles cut at other cells and on
#   the workers to the uninterrupted run
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# - the total mass of the periodic plane, summed in f64 from the stored cells,
#   is held to the rounding of the precision
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_locally_isothermal.py
# =============================================================================
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import CELLS, CUTS, END_TIME, OWNED, REJECTED_STEP, RESOLUTION, TILES, _layout, _own
from simbi.simulation.tests.test_field_precision_isothermal import _density, _fields, _go, _opening
from simbi.simulation.tests.test_field_precision_isothermal import _same as _same_fields
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

REPORT = __import__("re").compile(r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)")
PLANE = '''
import json
import math
import os
from typing import Annotated

from pydantic import computed_field

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime

TAU = 2.0 * math.pi


def closure(x: float, y: float) -> float:
    """the prescribed sound speed squared"""
    return 0.6 + 0.25 * math.sin(TAU * x) * math.cos(TAU * y)


class Plane(SimbiProblem):
    sound_speed: Annotated[float, ProblemParam(1.0, description="the reference sound speed, which the local closure replaces")]
    resolution: Annotated[tuple[int, int], ProblemParam((48, 32), cli=True, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0), (0.0, 1.0)], description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.ISOTHERMAL, description="physics regime")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.PERIODIC], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(1.0, cli=True, checkpoint_safe=True, description="simulation end time")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("PLANE_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("PLANE_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    @computed_field
    @property
    def locally_isothermal(self) -> bool:
        return True

    def initial_primitive_state(self):
        def gas_state():
            nx, ny = self.resolution
            for jj in range(ny):
                for ii in range(nx):
                    x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
                    rho = 1.0 + 0.2 * math.sin(TAU * x) * math.cos(TAU * y)
                    yield (rho, 0.3 * math.cos(TAU * y), 0.2 * math.sin(TAU * x), closure(x, y) * rho)

        return gas_state
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("locally-isothermal-plane") / "plane.py"
    path.write_text(PLANE)
    return path


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[str, Path]:
    """the run on the whole grid in each precision"""
    root = tmp_path_factory.mktemp("locally-isothermal-precision")
    for precision in ("f64", "f32"):
        _go("run", script, root / precision, *FLAGS[precision])
    return {precision: root / precision for precision in ("f64", "f32")}


def _stored_closure(path: Path) -> np.ndarray:
    """the closure dataset as the file stores it, halo included"""
    with h5py.File(path, "r") as f:
        assert "iso_cs2" in f["level_0"], f"{path.name} stores no closure: {sorted(f['level_0'])}"
        return f["level_0/iso_cs2"][()]


def _stated_closure() -> np.ndarray:
    """the closure the rows state at every global cell, in storage order (y, x): p / rho in f64"""
    ny, nx = CELLS
    out = np.empty(CELLS)
    for jj in range(ny):
        for ii in range(nx):
            x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
            rho = 1.0 + 0.2 * math.sin(2.0 * math.pi * x) * math.cos(2.0 * math.pi * y)
            out[jj, ii] = ((0.6 + 0.25 * math.sin(2.0 * math.pi * x) * math.cos(2.0 * math.pi * y)) * rho) / rho
    return out


def _closure_is_the_stated_one(path: Path, precision: str, label: str) -> None:
    """every own cell stores the closure stated at its global index, narrowed once"""
    stored = _stored_closure(path)
    assert stored.dtype == DTYPE[precision], f"{label}: the closure is stored as {stored.dtype}"
    got, want = _own(np.asarray(stored, dtype=np.float64)), _stated_closure().astype(DTYPE[precision]).astype(np.float64)
    at = np.unravel_index(int(np.abs(got - want).argmax()), got.shape)
    assert np.array_equal(got, want), f"{label}: the closure of cell {at} is {got[at]} against the stated {want[at]}; {int((got != want).sum())} of {got.size} cells differ"


def _same(got: Path, want: Path, label: str) -> None:
    """the fields and the clock, and the closure with the halo its rows store, bit for bit"""
    _same_fields(got, want, label)
    a, b = _stored_closure(got), _stored_closure(want)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f"{label}: the closure differs in {int((a != b).sum()) if a.shape == b.shape else 'shape'} of {a.size} values"


def test_the_stated_closure_varies_across_every_cut() -> None:
    stated = _stated_closure()
    for cut in [*CUTS[0], *(axis_cuts[0] for placement in TILES.values() for axis_cuts in placement[:1])]:
        step = np.abs(stated[:, cut] - stated[:, cut - 1]).max()
        assert step > 1e-3, f"the closure is level across the cut at column {cut}"
    for placement in TILES.values():
        cut = placement[1][0]
        assert np.abs(stated[cut] - stated[cut - 1]).max() > 1e-3, f"the closure is level across the cut at row {cut}"
    # a tile reading the closure from its own first cell in place of its global index
    assert not np.array_equal(stated[:, CUTS[0][0] : CUTS[0][0] + 14], stated[:, :14]), "the closure repeats from tile to tile; a tile's own origin would pass"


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
def test_three_uneven_workers_hold_the_stated_closure_at_global_cells(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    done = _go("launch", script, tmp_path / "launched", "--layout", str(_layout(tmp_path / "three.toml")), *FLAGS[precision])
    state = {int(worker): (source, int(owned), reason) for worker, source, _, _, owned, _, reason in REPORT.findall(done.stdout + done.stderr)}
    assert {worker: report[:2] for worker, report in state.items()} == {worker: ("whole-grid-iterator", cells) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {state}"
    opened, final = _opening(tmp_path / "launched"), _only(tmp_path / "launched", "*final*.h5")
    _closure_is_the_stated_one(opened, precision, f"{precision}: the workers' opening file")
    _closure_is_the_stated_one(final, precision, f"{precision}: the workers' final file")
    _same(opened, _opening(out), f"{precision}: the opening state of three uneven workers against the whole grid's")
    _same(final, _only(out, "*final*.h5"), f"{precision}: three uneven workers against the whole grid")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_stated_closure_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _closure_is_the_stated_one(_opening(tmp_path / "tiles"), precision, f"{precision}: the tiles' opening file")
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole grid's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _closure_is_the_stated_one(_only(tmp_path / "onto-workers", "*final*.h5"), precision, f"{precision}: the resumed workers' final file")
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three uneven workers")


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
    _same(three.final, capped.final, f"{precision}: three uneven workers, a rejected stage against the capped clean launch")
