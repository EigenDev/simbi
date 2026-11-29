# =============================================================================
# test_field_precision_rz.py
#
# a newtonian ideal gas on the axisymmetric cylindrical (r, z) plane in each
# field precision, through `simbi run` and `simbi launch`: the shipped off-axis
# pulse on 48 by 32 cells, the symmetry axis on the grid at r = 0 and a radial
# flow that is nonzero in the cells beside it. the law that tells this plane
# from the (r, phi) disk, an axial wave travelling c t at every radius, is
# gated in test_launch_cylindrical_plane.py; the gates here hold the placements,
# the halo and the mass of the plane.
# in each precision
# - the run on the whole grid reaches its end time and stores every field
#   dataset in its precision with a finite positive density in every cell
# - the stored halo beyond the axis holds the mirror cell with the density,
#   the axial velocity and the pressure kept and the radial velocity reversed,
#   and the halo beyond each open face the nearest own cell
# - with the outer radial face and both z faces closed by reflecting walls the
#   mass, the stored density weighted by each cell's volume and summed in f64,
#   is held to the rounding of the precision. a cell's volume is the integral
#   of r over the cell between its faces on the whole grid, times the 2 pi of
#   the azimuth. the unweighted sum of the same cells moves by more than a
#   hundred times that bound, and through the open faces of the shipped plane
#   the weighted mass itself moves
# - the state is a function of one cell's global index, and its rows are those
#   of the nested-loop generator the plane was first stated by, bit for bit;
#   each launched worker evaluates the rows of its own cells and no others, and
#   a resumed worker one row
# - four uneven in-process tiles and six uneven tiles on three workers, one
#   cut inside a worker, a tile of each placement starting at a nonzero index
#   along both axes, open and end on the bits of the whole grid, the stored
#   halo included
# - the whole grid's scheduled checkpoint resumes on the workers, and the
#   tiles' on tiles cut at other cells and on the workers, to the
#   uninterrupted run. every checkpoint names the plane operator that evolved
#   it, which a resume requires (test_plane_operator_provenance.py)
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
# the isothermal and the special-relativistic pulse on the same plane in single
# precision: each runs in its precision beside its double-precision run and
# holds the mass of the closed plane. in either precision three workers of six
# uneven tiles, each evaluating the rows of its own cells and no others, open
# and end on the bits of the whole grid and resume its checkpoint to them from
# one row each, and a stage rejected on one of the three workers is replayed to
# the capped clean launch. with rows of three velocity components, the
# azimuthal and the axial one distinct in every cell, the workers of each gas
# seed from their own cells in double precision and the opening file holds each
# component in the slot of its coordinate.
# a single-precision plane whose rows carry an azimuthal velocity is refused
# by name before any output.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_rz.py
# =============================================================================
import importlib.util
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import CELLS, END_TIME, FACTORY, INTERVAL, REJECTED_STEP, RESOLUTION, STATE, TILES, _density, _fields, _opening, _same
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

# six uneven tiles, 14, 16 and 18 radial cells by 13 and 19 axial cells, dealt to three workers
# in tile order (the last axis fastest): worker 0 holds the two tiles of the first radial strip,
# with the cut at axial cell 13 inside it, and every other cut lies between workers. four of the
# six tiles start at a nonzero index along both axes
LAUNCH_CUTS = [[14, 30], [13]]
OWNER = [0, 0, 1, 2, 2, 1]
OWNED = [14 * 32, 16 * 13 + 18 * 19, 16 * 19 + 18 * 13]
BOUNDS = ((0.0, 1.0), (0.0, 1.0))
PLANE = '''
import json
import os
from typing import Annotated

from simbi import ProblemParam
from simbi.types import BoundaryCondition
from simbi_configs.examples.isothermal.isothermal_rz_pulse import IsothermalRzPulse
from simbi_configs.examples.newtonian.rz_pulse import RzPulse
from simbi_configs.examples.srhd.rhd_rz_pulse import RhdRzPulse

# the gas the environment names on the shipped pulse of that gas
GAS = {"newtonian": RzPulse, "isothermal": IsothermalRzPulse, "rhd": RhdRzPulse}[os.environ.get("RZ_GAS", "newtonian")]


class Plane(GAS):
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition.AXIS] + [BoundaryCondition(os.environ.get("RZ_FACES", "outflow"))] * 3, description="boundary conditions [r_lo, r_hi, z_lo, z_hi]"),
    ]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("RZ_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("RZ_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]
    # rows of three velocity components declare the count: an isothermal row of four entries reads two ways
    velocity_components: Annotated[int | None, ProblemParam(3 if os.environ.get("RZ_ROWS") == "three" else None, description="velocity components")]

    def cell_state(self, ii, jj):
        row = super().cell_state(ii, jj)
        if os.environ.get("RZ_ROWS") == "three":
            # the azimuthal velocity after the radial one and the axial one after it, each its
            # own function of the cell; the pressure, where the gas states one, last
            nr, nz = self.resolution
            return (row[0], row[1], 0.04 * (ii + 0.5) / nr, -0.01 - 0.03 * (jj + 0.5) / nz, *row[3:])
        # each row with an azimuthal velocity after the axial one
        return (*row[:3], 0.01, row[3]) if os.environ.get("RZ_SWIRL") == "1" else row
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("rz-plane") / "plane.py"
    path.write_text(PLANE)
    return path


def _command(kind: str, script: Path, out: Path, *flags: str) -> list[str]:
    return [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", RESOLUTION, "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]


def _environment(tiles: str | None, faces: str, gas: str = "newtonian", rows: str = "two") -> dict[str, str]:
    env = ph.environment()
    # each launched worker reports the source and the counts of its initial state
    env.update(SIMBI_EXPLAIN_PLAN="1", RZ_FACES=faces, RZ_GAS=gas, RZ_ROWS=rows)
    if tiles is not None:
        env.update(RZ_TILES="4", RZ_CUTS=json.dumps(TILES[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    return env


def _go(kind: str, script: Path, out: Path, *flags: str, tiles: str | None = None, faces: str = "outflow", gas: str = "newtonian", rows: str = "two") -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the plane; `tiles` names the in-process cuts of `TILES`,
    `faces` the condition on the outer radial face and on both z faces, `gas` the regime, `rows`
    the velocity components a row states"""
    done = subprocess.run(_command(kind, script, out, *flags), capture_output=True, text=True, timeout=900, env=_environment(tiles, faces, gas, rows))
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _layout(path: Path) -> Path:
    """six uneven tiles on three workers under `OWNER`"""
    return ph.write_layout(path, 3, cuts=LAUNCH_CUTS, owner=OWNER)


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[tuple[str, str], Path]:
    """the run on the whole plane, by its outer faces and its precision"""
    root = tmp_path_factory.mktemp("rz-precision")
    cases = [(faces, precision) for faces in ("outflow", "reflecting") for precision in ("f64", "f32")]
    for faces, precision in cases:
        _go("run", script, root / faces / precision, *FLAGS[precision], faces=faces)
    return {case: root / case[0] / case[1] for case in cases}


def _reports(done: subprocess.CompletedProcess) -> dict[int, tuple[str, int, int, int, int]]:
    """each worker's (source, rows evaluated, rows retained, own cells, grid cells)"""
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(done.stdout + done.stderr)}


def test_the_cell_function_yields_the_rows_of_the_nested_loop_generator_bit_for_bit(script: Path) -> None:
    spec = importlib.util.spec_from_file_location("rz_plane", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nr, nz = 7, 5
    problem = module.Plane(resolution=(nr, nz))
    (r_lo, r_hi), (z_lo, z_hi) = BOUNDS
    # the generator the plane was first stated by: the axial loop outside, the radial loop inside
    dr, dz = (r_hi - r_lo) / nr, (z_hi - z_lo) / nz
    want = []
    for jj in range(nz):
        z = z_lo + (jj + 0.5) * dz
        for ii in range(nr):
            r = r_lo + (ii + 0.5) * dr
            b = math.exp(-((r - 0.4) ** 2 + (z - 0.5) ** 2) / 0.01)
            want.append((1.0 + 0.5 * b, 0.05 * math.sin(math.pi * r), 0.0, 1.0 + b))
    got = [tuple(row) for row in problem.initial_primitive_state()()]
    assert len(got) == nr * nz and all(len(row) == 4 for row in got), f"{len(got)} rows of widths {sorted({len(row) for row in got})}"
    assert len({row[0] for row in got}) > nr and len({row[1] for row in got}) > 2, "the rows repeat from cell to cell; the comparison says nothing of the order"
    bits = lambda rows: [struct.pack("<4d", *row) for row in rows]
    differ = [flat for flat, (a, b) in enumerate(zip(bits(got), bits(want))) if a != b]
    assert not differ, f"{len(differ)} rows leave the generator's, the first at {differ[0]}: {got[differ[0]]} against {want[differ[0]]}"
    cell = problem.initial_primitive_cell()
    assert bits([cell(ii, jj) for jj in range(nz) for ii in range(nr)]) == bits(want), "the cell function leaves the generator's rows"


def _volumes() -> np.ndarray:
    """each cell's volume in storage order (z, r): the integral of r between the cell's faces on
    the whole grid, times its height and the 2 pi of the azimuth. a radial face sits at
    r_lo + ii (r_hi - r_lo) / nr, an axial one at z_lo + jj (z_hi - z_lo) / nz"""
    nz, nr = CELLS
    (r_lo, r_hi), (z_lo, z_hi) = BOUNDS
    r = r_lo + np.arange(nr + 1) * ((r_hi - r_lo) / nr)
    z = z_lo + np.arange(nz + 1) * ((z_hi - z_lo) / nz)
    return 2.0 * math.pi * np.outer(z[1:] - z[:-1], (r[1:] ** 2 - r[:-1] ** 2) / 2.0)


def _primitives(path: Path) -> dict[str, np.ndarray]:
    """the stored primitives by their last name, halo included, widened"""
    return {name.rsplit("/", 1)[1]: np.asarray(data, dtype=np.float64) for name, data in _fields(path).items() if "/primitives/" in name}


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_plane_runs_in_its_precision(wholes, precision: str) -> None:
    out = wholes[("outflow", precision)]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    with h5py.File(whole, "r") as f:
        said = {str(key): value.decode() if isinstance(value, bytes) else str(value) for key, value in f["metadata"].attrs.items()}
    assert any("cylindrical" in value for value in said.values()), f"{precision}: the file names no cylindrical chart: {said}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    den = _density(whole)
    assert den.shape == CELLS and np.isfinite(den).all() and (den > 0.0).all(), f"{precision}: the density holds {int((~np.isfinite(den)).sum())} values that are not finite and a least value {np.nanmin(den)}"
    assert not np.array_equal(den, _density(initial)), f"{precision}: the run left the seed as it was"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_halo_beyond_the_axis_mirrors_the_plane_and_reverses_the_radial_velocity(wholes, precision: str) -> None:
    out = wholes[("outflow", precision)]
    for path in (_opening(out), _only(out, "*final*.h5")):
        prims = _primitives(path)
        assert set(prims) == {"rho", "v1", "v2", "pre"}, f"{precision}: {path.name} stores the primitives {sorted(prims)}"
        halo = (prims["rho"].shape[0] - CELLS[0]) // 2
        nz, nr = CELLS
        rows = slice(halo, halo + nz)
        for name, stored in prims.items():
            sign = -1.0 if name == "v1" else 1.0
            for layer in range(halo):
                # halo column `layer` cells beyond the axis against the own column `layer` cells inside it
                got, want = stored[rows, halo - 1 - layer], sign * stored[rows, halo + layer]
                # the seed is at rest along z, so the opening file tells nothing of v2
                if not (name == "v2" and path == _opening(out)):
                    assert np.abs(want).max() > 1e-6, f"{precision}: {name} of {path.name} vanishes in the column {layer} cells inside the axis; the check is blind there"
                assert np.array_equal(got, want), f"{precision}: {name} of {path.name}, halo layer {layer} beyond the axis: {int((got != want).sum())} of {nz} cells leave the mirror"
                # the halo beyond an open face: the nearest own cell
                assert np.array_equal(stored[rows, halo + nr + layer], stored[rows, halo + nr - 1]), f"{precision}: {name} of {path.name}, halo layer {layer} beyond the outer radial face leaves the nearest own cell"
                columns = slice(halo, halo + nr)
                assert np.array_equal(stored[halo - 1 - layer, columns], stored[halo, columns]) and np.array_equal(stored[halo + nz + layer, columns], stored[halo + nz - 1, columns]), (
                    f"{precision}: {name} of {path.name}, halo layer {layer} beyond a z face leaves the nearest own cell"
                )


def _masses(out: Path) -> tuple[int, float, float]:
    """the steps of a run and the relative change of its mass, weighted by the cells' volumes
    and unweighted"""
    first, last = _density(_opening(out)), _density(_only(out, "*final*.h5"))
    volumes = _volumes()
    return _clock(_only(out, "*final*.h5"))[0], abs((last * volumes).sum() / (first * volumes).sum() - 1.0), abs(last.sum() / first.sum() - 1.0)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_closed_plane_holds_the_mass_its_cell_volumes_weigh(wholes, precision: str) -> None:
    steps, weighted, raw = _masses(wholes[("reflecting", precision)])
    print(f"RZ PLANE {precision}: steps {steps}, relative mass drift {weighted:e} weighted by the cell volumes, {raw:e} unweighted")
    # the flux through a face leaves one cell and enters its neighbor under one face area, and
    # the closed faces and the axis pass none, so the weighted sum moves by the rounding of each
    # cell's update alone: an epsilon of the precision a step
    bound = steps * float(np.finfo(DTYPE[precision]).eps)
    assert steps > 10 and weighted <= bound, f"{precision}: the mass drifts by {weighted:e} over {steps} steps against {bound:e}"
    # the cells' volumes differ, so the unweighted sum of the same cells moves: by 5.1e-3 in
    # either precision, against a single-precision bound of 5.2e-6 over the plane's 44 steps
    assert raw > 1e2 * bound, f"{precision}: the unweighted sum moves by {raw:e}; the volumes weigh nothing in this fixture"


def test_the_open_faces_of_the_plane_pass_mass(wholes) -> None:
    steps, weighted, _ = _masses(wholes[("outflow", "f64")])
    print(f"RZ PLANE f64, open faces: steps {steps}, relative mass change {weighted:e}")
    assert weighted > 1e3 * steps * float(np.finfo(np.float64).eps), f"the open plane's mass moves by {weighted:e}; its faces pass nothing in this fixture"


def test_the_single_precision_plane_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[("outflow", precision)], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    apart = np.abs(_density(narrow) / _density(wide) - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"RZ PLANE: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_workers_of_six_uneven_tiles_hold_the_plane_fresh_and_resumed(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[("outflow", precision)], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision])
    # each worker evaluated and kept the rows of its own cells, and none walked the whole plane
    total = CELLS[0] * CELLS[1]
    assert sum(OWNED) == total and _reports(done) == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {_reports(done)}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of the workers against the whole plane's")
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: three workers of six uneven tiles against the whole plane")
    # the whole plane's checkpoint resumed on the workers, in the precision of its datasets
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]))
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{precision}: the resumed workers' seed reports {_reports(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], f"{precision}: a resumed worker called the whole-grid generator"
    handed = _scheduled(tmp_path / "resumed")
    assert len(handed) == 1, f"the workers wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision}: the workers' checkpoint against the whole plane's of the same step")
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert not np.array_equal(_density(resumed), _density(marks[0])), f"{precision}: the resumed segment left the state as the checkpoint held it"
    _same(resumed, whole, f"{precision}: the whole plane's checkpoint resumed on three workers")
    for path in sorted((tmp_path / "launched").glob("*.h5")) + sorted((tmp_path / "resumed").glob("*.h5")):
        assert _operator(path) == "cyl_rz_compact_v1", f"{precision}: the workers' {path.name} records the operator {_operator(path)!r}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_plane_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[("outflow", precision)]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole plane's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole plane")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole plane's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    # the tiles' checkpoint resumed on tiles cut at other cells, and on the three workers
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three workers")
    for path in sorted((tmp_path / "tiles").glob("*.h5")) + sorted((tmp_path / "moved").glob("*.h5")):
        assert _operator(path) == "cyl_rz_compact_v1", f"{precision}: the tiles' {path.name} records the operator {_operator(path)!r}"


def _operator(path: Path) -> str | None:
    """the plane operator a checkpoint records"""
    with h5py.File(path, "r") as f:
        value = f["metadata"].attrs.get("plane_operator")
    return value.decode() if isinstance(value, bytes) else value


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None, owner=None, gas: str = "newtonian") -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, owner=owner, args=args, env={**ph.environment(inject), "RZ_GAS": gas}, timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_plane_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
    steps = REJECTED_STEP + 1
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=(1, 1))
    assert clean.reports() == {0: (steps, 0)}, f"{precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=(1, 1))
    assert one.reports() == {0: (steps, 1)}, f"{precision}: (steps, rejections) per worker {one.reports()}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(one.final).values())
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{precision}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(_density(clean.final), _density(one.final)), f"{precision}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=(1, 1))
    assert capped.reports() == {0: (steps, 0)}, f"{precision}: the capped control rejected a step"
    _same(one.final, capped.final, f"{precision}: one worker, a rejected stage against the capped clean launch")
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=LAUNCH_CUTS, owner=OWNER)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{precision}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _same(three.final, capped.final, f"{precision}: three workers of six uneven tiles, a rejected stage against the capped clean launch")


def test_a_single_precision_plane_with_an_azimuthal_velocity_is_refused_by_name(tmp_path: Path, script: Path) -> None:
    env = _environment(None, "outflow")
    env["RZ_SWIRL"] = "1"
    done = subprocess.run(_command("run", script, tmp_path / "out", "--field-precision", "f32"), capture_output=True, text=True, timeout=600, env=env)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "field_precision = f32 with a gas row of 5 primitive columns" in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True


# the gases beside the newtonian one that the (r, z) plane carries in single precision
GASES = ["isothermal", "rhd"]


def _same_gas(got: Path, want: Path, gas: str, label: str, rows: str = "two") -> None:
    """every field dataset of a gas, the stored halo included, and the clock, bit for bit. the
    isothermal gas stores the density and a momentum for each velocity component of its rows,
    the relativistic gas the energy beside them"""
    a, b = _fields(got), _fields(want)
    stored = {"conserved/den", "conserved/m1", "conserved/m2"} | ({"conserved/nrg"} if gas == "rhd" else set()) | ({"conserved/m3"} if rows == "three" else set())
    assert sorted(a) == sorted(b) and stored <= set(a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


@pytest.fixture(scope="module")
def gas_wholes(tmp_path_factory, script: Path) -> dict[tuple[str, str, str], Path]:
    """the run of each gas on the whole plane, by its gas, its outer faces and its precision"""
    root = tmp_path_factory.mktemp("rz-gases")
    cases = [(gas, "outflow", precision) for gas in GASES for precision in ("f64", "f32")] + [(gas, "reflecting", "f32") for gas in GASES]
    for gas, faces, precision in cases:
        _go("run", script, root / gas / faces / precision, *FLAGS[precision], faces=faces, gas=gas)
    return {case: root / case[0] / case[1] / case[2] for case in cases}


@pytest.mark.parametrize("gas", GASES)
def test_a_single_precision_plane_of_each_gas_runs_beside_its_double_precision_run_and_holds_its_mass(gas_wholes, gas: str) -> None:
    narrow, wide = (_only(gas_wholes[(gas, "outflow", precision)], "*final*.h5") for precision in ("f32", "f64"))
    with h5py.File(narrow, "r") as f:
        regime = f["metadata"].attrs["regime"]
    assert (regime.decode() if isinstance(regime, bytes) else str(regime)) == gas, f"the file records the regime {regime!r}"
    fields = _fields(narrow)
    assert all(data.dtype == np.float32 for data in fields.values()), f"{gas}: {[(n, d.dtype) for n, d in fields.items()]}"
    den = _density(narrow)
    steps, time = _clock(narrow)
    assert time == float(END_TIME) and steps > 10 and _clock(wide)[1] == time, f"{gas}: the runs end at {_clock(narrow)} and {_clock(wide)}"
    assert den.shape == CELLS and np.isfinite(den).all() and (den > 0.0).all() and not np.array_equal(den, _density(_opening(gas_wholes[(gas, "outflow", "f32")])))
    assert _operator(narrow) == "cyl_rz_compact_v1", f"{gas}: the file records the operator {_operator(narrow)!r}"
    apart = np.abs(den / _density(wide) - 1.0)
    closed_steps, weighted, raw = _masses(gas_wholes[(gas, "reflecting", "f32")])
    print(f"RZ PLANE {gas}: single {steps} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e}; closed plane {closed_steps} steps, relative mass drift {weighted:e} weighted, {raw:e} unweighted")
    eps = float(np.finfo(np.float32).eps)
    # provisional and specific to this fixture, as for the newtonian plane: sixteen f32 epsilon
    # a step, a regression margin on this short run that carries no general error estimate
    assert apart.max() <= 16.0 * _clock(wide)[0] * eps, f"{gas}: the densities differ by {apart.max():e}"
    # the flux through a face leaves one cell and enters its neighbor under one face area, so
    # the mass the cell volumes weigh moves by the rounding of each cell's update alone
    assert closed_steps > 10 and weighted <= closed_steps * eps, f"{gas}: the mass drifts by {weighted:e} over {closed_steps} steps"
    assert raw > 1e2 * closed_steps * eps, f"{gas}: the unweighted sum moves by {raw:e}; the volumes weigh nothing in this fixture"


@pytest.mark.parametrize("precision", ["f64", "f32"])
@pytest.mark.parametrize("gas", GASES)
def test_three_workers_hold_the_plane_of_each_gas_from_their_own_rows_fresh_and_resumed(tmp_path: Path, script: Path, gas_wholes, gas: str, precision: str) -> None:
    out, layout = gas_wholes[(gas, "outflow", precision)], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision], gas=gas)
    total = CELLS[0] * CELLS[1]
    # each worker evaluated and kept the rows of its own cells, and none walked the whole plane
    assert sum(OWNED) == total and _reports(done) == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in enumerate(OWNED)}, f"{gas} {precision}: the workers' seed reports {_reports(done)}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{gas} {precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same_gas(_opening(tmp_path / "launched"), _opening(out), gas, f"{gas} {precision}: the opening state of the workers against the whole plane's")
    _same_gas(_only(tmp_path / "launched", "*final*.h5"), whole, gas, f"{gas} {precision}: three workers of six uneven tiles against the whole plane")
    # the whole plane's checkpoint resumed on the workers, in the precision of its datasets, each
    # worker asking the config for one row
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]), gas=gas)
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{gas} {precision}: the resumed workers' seed reports {_reports(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], f"{gas} {precision}: a resumed worker called the whole-grid generator"
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert all(data.dtype == DTYPE[precision] for data in _fields(resumed).values())
    assert not np.array_equal(_density(resumed), _density(marks[0])), f"{gas}: the resumed segment left the state as the checkpoint held it"
    _same_gas(resumed, whole, gas, f"{gas}: the whole plane's checkpoint resumed on three workers")
    for path in sorted((tmp_path / "launched").glob("*.h5")) + sorted((tmp_path / "resumed").glob("*.h5")):
        assert _operator(path) == "cyl_rz_compact_v1", f"{gas}: the workers' {path.name} records the operator {_operator(path)!r}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
@pytest.mark.parametrize("gas", GASES)
def test_a_rejected_stage_of_the_plane_of_each_gas_is_replayed_by_three_workers(tmp_path: Path, script: Path, gas: str, precision: str) -> None:
    steps = REJECTED_STEP + 1
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=(1, 1), gas=gas)
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=LAUNCH_CUTS, owner=OWNER, gas=gas)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{gas}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    assert all(data.dtype == DTYPE[precision] for data in _fields(three.final).values())
    with h5py.File(three.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{gas}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(_density(clean.final), _density(three.final)), f"{gas}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=(1, 1), gas=gas)
    assert capped.reports() == {0: (steps, 0)}, f"{gas}: the capped control rejected a step"
    _same_gas(three.final, capped.final, gas, f"{gas}: three workers of six uneven tiles, a rejected stage against the capped clean launch")


def test_workers_seed_rows_of_three_velocity_components_from_their_own_cells(tmp_path: Path, script: Path) -> None:
    gas = "isothermal"
    layout = _layout(tmp_path / "three.toml")
    _go("run", script, tmp_path / "whole", gas=gas, rows="three")
    whole, marks = _only(tmp_path / "whole", "*final*.h5"), _scheduled(tmp_path / "whole")
    assert len(marks) == 2 and _clock(whole)[0] > 10, f"{gas}: checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), gas=gas, rows="three")
    total = CELLS[0] * CELLS[1]
    assert _reports(done) == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in enumerate(OWNED)}, f"{gas}: the workers' seed reports {_reports(done)}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{gas}: a worker that evaluated its own cells called the whole-grid generator"
    # the opening file holds each velocity in the slot of its coordinate, (r, phi, z): the
    # azimuthal and the axial component are distinct functions of the cell, at least 0.01 apart in
    # every cell, so either one in the other's slot is off by that much everywhere. a stored
    # primitive is the momentum rho v over rho, one rounding of each, so it holds the row's
    # velocity to one unit in its last place; measured 1.7e-18 on the azimuthal and 3.5e-18 on
    # the axial component, in 16 and 17 of the 1,536 cells, the same cells on the whole plane
    nz, nr = CELLS
    azimuthal = np.array([[0.04 * (ii + 0.5) / nr for ii in range(nr)] for _ in range(nz)])
    axial = np.array([[-0.01 - 0.03 * (jj + 0.5) / nz for _ in range(nr)] for jj in range(nz)])
    assert np.abs(azimuthal - axial).min() > 0.01
    opening = _opening(tmp_path / "launched")
    prims = _primitives(opening)
    assert {"v1", "v2", "v3"} <= set(prims), f"{gas}: the opening file stores the primitives {sorted(prims)}"
    halo = (prims["v2"].shape[0] - nz) // 2
    own = lambda stored: stored[halo : halo + nz, halo : halo + nr]
    for slot, rows, name in (("v2", azimuthal, "azimuthal"), ("v3", axial, "axial")):
        off = np.abs(own(prims[slot]) - rows)
        assert (off <= np.spacing(np.abs(rows))).all(), f"{gas}: the {name} slot is {off.max():e} from the rows' {name} velocity, {int((off > np.spacing(np.abs(rows))).sum())} cells beyond one unit in the last place"
    _same_gas(opening, _opening(tmp_path / "whole"), gas, f"{gas}: the opening state of the workers against the whole plane's", rows="three")
    _same_gas(_only(tmp_path / "launched", "*final*.h5"), whole, gas, f"{gas}: three workers against the whole plane, three components", rows="three")
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]), gas=gas, rows="three")
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{gas}: the resumed workers' seed reports {_reports(again)}"
    _same_gas(_only(tmp_path / "resumed", "*final*.h5"), whole, gas, f"{gas}: the whole plane's checkpoint resumed on three workers, three components", rows="three")


def test_a_relativistic_row_of_three_velocity_components_is_refused_by_every_worker(tmp_path: Path, script: Path) -> None:
    """the relativistic gas stores (v_r, v_z) on this plane: a worker that seeds from its own cells
    holds the one row it validates to that width, as the whole-grid walk held every row"""
    layout = _layout(tmp_path / "three.toml")
    done = subprocess.run(_command("launch", script, tmp_path / "launched", "--layout", str(layout)), capture_output=True, text=True, timeout=900, env=_environment(None, "outflow", "rhd", "three"))
    said = " ".join((done.stdout + done.stderr).split())
    assert done.returncode != 0 and not list((tmp_path / "launched").glob("*.h5")), f"the launch exited {done.returncode} with {sorted(p.name for p in (tmp_path / 'launched').glob('*.h5'))}"
    assert "velocity_components = 3 on the rhd regime" in said or "a primitive row of 5 entries on the rhd regime" in said, said[-1500:]
