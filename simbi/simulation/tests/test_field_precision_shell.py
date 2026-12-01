# =============================================================================
# test_field_precision_shell.py
#
# a newtonian ideal gas on a spherical (r, theta) shell in each field
# precision, through `simbi run` and `simbi launch`: the shipped latitude-shaded
# pulse on 48 by 32 cells, both poles on the grid, the coordinate axis at each
# pole and a meridional flow that is nonzero in the cells beside them.
# in each precision, on the shell with a logarithmic radial axis
# - the run on the whole grid reaches its end time and stores every field
#   dataset in its precision with a finite positive density in every cell
# - the stored halo beyond each pole holds the mirror cell with the density,
#   the radial velocity and the pressure kept and the polar velocity reversed,
#   and the halo beyond each radial face the nearest own cell
# - with the two radial faces closed by reflecting walls the mass, the stored
#   density weighted by each cell's volume and summed in f64, is held to the
#   rounding of the precision. a cell's volume is the integral of
#   r^2 sin(theta) over the cell between its faces on the whole grid, times
#   the 2 pi of the azimuth. the unweighted sum of the same cells moves by
#   more than a hundred times that bound, and through the open radial faces of the shipped shell
#   the weighted mass itself moves
# - the state is a function of one cell's global index, and its rows are those
#   of the nested-loop generator the shell was first stated by, bit for bit;
#   each launched worker evaluates the rows of its own cells and no others, and
#   a resumed worker one row
# - four uneven in-process tiles and six uneven tiles on three workers, one
#   cut inside a worker, a tile of each placement starting at a nonzero index
#   along both axes, open and end on the bits of the whole grid, the stored
#   halo included
# - the whole grid's scheduled checkpoint resumes on the workers, and the
#   tiles' on tiles cut at other cells and on the workers, to the
#   uninterrupted run
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the shell with a uniform radial axis holds its closed mass and equals the
# whole grid on the tiles and on the workers in each precision.
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
# a single-precision shell whose rows carry an azimuthal velocity is refused
# by name before any output; each launched worker refuses it after evaluating
# the first cell of the grid and no other, and the workers of the admitted
# rows evaluate that cell and their own.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_shell.py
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
from simbi.simulation.tests.test_field_precision_gas import CELLS, END_TIME, FACTORY, INTERVAL, REJECTED_STEP, RESOLUTION, STATE, TILES, _density, _fields, _opening, _own, _same
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

# six uneven tiles, 14, 16 and 18 radial cells by 13 and 19 polar cells, dealt to three workers
# in tile order (the last axis fastest): worker 0 holds the two tiles of the first radial strip,
# with the cut at polar cell 13 inside it, and every other cut lies between workers. four of the
# six tiles start at a nonzero index along both axes
LAUNCH_CUTS = [[14, 30], [13]]
OWNER = [0, 0, 1, 2, 2, 1]
OWNED = [14 * 32, 16 * 13 + 18 * 19, 16 * 19 + 18 * 13]
BOUNDS = ((1.0, 2.0), (0.0, math.pi))
SHELL = '''
import json
import os
from typing import Annotated

from simbi import ProblemParam
from simbi.types import BoundaryCondition, CellSpacing
from simbi_configs.examples.newtonian.spherical_pulse import SphericalPulse


class Shell(SphericalPulse):
    x1_spacing: Annotated[CellSpacing, ProblemParam(CellSpacing(os.environ.get("SHELL_SPACING", "log")), description="radial spacing")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition(os.environ.get("SHELL_R_FACES", "outflow"))] * 2 + [BoundaryCondition.AXIS] * 2, description="boundary conditions [r_lo, r_hi, theta_lo, theta_hi]"),
    ]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("SHELL_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("SHELL_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    def cell_state(self, ii, jj):
        # each process that evaluates a cell records the cell's index under its own name
        if os.environ.get("SHELL_CALLS"):
            with open(os.path.join(os.environ["SHELL_CALLS"], str(os.getpid())), "a") as calls:
                calls.write(f"{ii} {jj}\\n")
        row = super().cell_state(ii, jj)
        # each row with an azimuthal velocity after the polar one
        return (*row[:3], 0.01, row[3]) if os.environ.get("SHELL_SWIRL") == "1" else row
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("spherical-shell") / "shell.py"
    path.write_text(SHELL)
    return path


def _command(kind: str, script: Path, out: Path, *flags: str) -> list[str]:
    return [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", RESOLUTION, "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]


def _environment(tiles: str | None, r_faces: str, spacing: str) -> dict[str, str]:
    env = ph.environment()
    # each launched worker reports the source and the counts of its initial state
    env.update(SIMBI_EXPLAIN_PLAN="1", SHELL_R_FACES=r_faces, SHELL_SPACING=spacing)
    if tiles is not None:
        env.update(SHELL_TILES="4", SHELL_CUTS=json.dumps(TILES[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    return env


def _go(kind: str, script: Path, out: Path, *flags: str, tiles: str | None = None, r_faces: str = "outflow", spacing: str = "log") -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the shell; `tiles` names the in-process cuts of `TILES`,
    `r_faces` the condition on the two radial faces and `spacing` the radial axis"""
    done = subprocess.run(_command(kind, script, out, *flags), capture_output=True, text=True, timeout=900, env=_environment(tiles, r_faces, spacing))
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _layout(path: Path) -> Path:
    """six uneven tiles on three workers under `OWNER`"""
    return ph.write_layout(path, 3, cuts=LAUNCH_CUTS, owner=OWNER)


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[tuple[str, str, str], Path]:
    """the run on the whole shell, by its radial axis, its radial faces and its precision"""
    root = tmp_path_factory.mktemp("shell-precision")
    cases = [(spacing, r_faces, precision) for spacing, r_faces in (("log", "outflow"), ("log", "reflecting"), ("linear", "reflecting")) for precision in ("f64", "f32")]
    for spacing, r_faces, precision in cases:
        _go("run", script, root / spacing / r_faces / precision, *FLAGS[precision], r_faces=r_faces, spacing=spacing)
    return {case: root / case[0] / case[1] / case[2] for case in cases}


def _reports(done: subprocess.CompletedProcess) -> dict[int, tuple[str, int, int, int, int]]:
    """each worker's (source, rows evaluated, rows retained, own cells, grid cells)"""
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(done.stdout + done.stderr)}


@pytest.mark.parametrize("spacing", ["log", "linear"])
def test_the_cell_function_yields_the_rows_of_the_nested_loop_generator_bit_for_bit(script: Path, spacing: str) -> None:
    from simbi.types import CellSpacing

    spec = importlib.util.spec_from_file_location("spherical_shell", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nr, nt = 7, 5
    problem = module.Shell(resolution=(nr, nt), x1_spacing=CellSpacing(spacing))
    (r_lo, r_hi), (t_lo, t_hi) = BOUNDS
    # the generator the shell was first stated by: the polar loop outside, the radial loop inside
    slope, dr, dt = math.log10(r_hi / r_lo) / nr, (r_hi - r_lo) / nr, (t_hi - t_lo) / nt
    want = []
    for jj in range(nt):
        theta = t_lo + (jj + 0.5) * dt
        for ii in range(nr):
            r = math.sqrt(r_lo * 10.0 ** (ii * slope) * r_lo * 10.0 ** ((ii + 1) * slope)) if spacing == "log" else r_lo + (ii + 0.5) * dr
            b = 0.2 * math.exp(-(((r - 1.5) / 0.08) ** 2))
            want.append((1.0 + b * (1.0 + 0.5 * math.cos(theta)), 0.0, 0.05 * math.sin(2.0 * theta), 1.0 + b))
    got = [tuple(row) for row in problem.initial_primitive_state()()]
    assert len(got) == nr * nt and all(len(row) == 4 for row in got), f"{len(got)} rows of widths {sorted({len(row) for row in got})}"
    assert len({row[0] for row in got}) > nr and len({row[2] for row in got}) > 2, "the rows repeat from cell to cell; the comparison says nothing of the order"
    bits = lambda rows: [struct.pack("<4d", *row) for row in rows]
    differ = [flat for flat, (a, b) in enumerate(zip(bits(got), bits(want))) if a != b]
    assert not differ, f"{spacing}: {len(differ)} rows leave the generator's, the first at {differ[0]}: {got[differ[0]]} against {want[differ[0]]}"
    cell = problem.initial_primitive_cell()
    assert bits([cell(ii, jj) for jj in range(nt) for ii in range(nr)]) == bits(want), f"{spacing}: the cell function leaves the generator's rows"


def _volumes(spacing: str) -> np.ndarray:
    """each cell's volume in storage order (theta, r): the integral of r^2 sin(theta) between
    the cell's faces on the whole grid, times the 2 pi of the azimuth. a logarithmic radial face
    sits at r_lo (r_hi / r_lo)^(ii / nr), a uniform one at r_lo + ii (r_hi - r_lo) / nr"""
    nt, nr = CELLS
    (r_lo, r_hi), (t_lo, t_hi) = BOUNDS
    faces = np.arange(nr + 1)
    r = r_lo * 10.0 ** (faces * (math.log10(r_hi / r_lo) / nr)) if spacing == "log" else r_lo + faces * ((r_hi - r_lo) / nr)
    theta = t_lo + np.arange(nt + 1) * ((t_hi - t_lo) / nt)
    return 2.0 * math.pi * np.outer(np.cos(theta[:-1]) - np.cos(theta[1:]), (r[1:] ** 3 - r[:-1] ** 3) / 3.0)


def _primitives(path: Path) -> dict[str, np.ndarray]:
    """the stored primitives by their last name, halo included, widened"""
    return {name.rsplit("/", 1)[1]: np.asarray(data, dtype=np.float64) for name, data in _fields(path).items() if "/primitives/" in name}


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_shell_runs_in_its_precision(wholes, precision: str) -> None:
    out = wholes[("log", "outflow", precision)]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    with h5py.File(whole, "r") as f:
        said = {str(key): value.decode() if isinstance(value, bytes) else str(value) for key, value in f["metadata"].attrs.items()}
    assert "spherical" in said.values(), f"{precision}: the file names no spherical chart: {said}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    den = _density(whole)
    assert den.shape == CELLS and np.isfinite(den).all() and (den > 0.0).all(), f"{precision}: the density holds {int((~np.isfinite(den)).sum())} values that are not finite and a least value {np.nanmin(den)}"
    assert not np.array_equal(den, _density(initial)), f"{precision}: the run left the seed as it was"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_halo_beyond_a_pole_mirrors_the_shell_and_reverses_the_polar_velocity(wholes, precision: str) -> None:
    out = wholes[("log", "outflow", precision)]
    for path in (_opening(out), _only(out, "*final*.h5")):
        prims = _primitives(path)
        assert set(prims) == {"rho", "v1", "v2", "pre"}, f"{precision}: {path.name} stores the primitives {sorted(prims)}"
        halo = (prims["rho"].shape[0] - CELLS[0]) // 2
        nt, nr = CELLS
        for name, stored in prims.items():
            sign = -1.0 if name == "v2" else 1.0
            columns = slice(halo, halo + nr)
            for layer in range(halo):
                # halo row `layer` cells beyond a pole against the own row `layer` cells inside it
                for pole, beyond, inside in (("theta = 0", halo - 1 - layer, halo + layer), ("theta = pi", halo + nt + layer, halo + nt - 1 - layer)):
                    got, want = stored[beyond, columns], sign * stored[inside, columns]
                    # the seed is at rest radially, so the opening file tells nothing of v1's sign
                    if not (name == "v1" and path == _opening(out)):
                        assert np.abs(want).max() > 1e-6, f"{precision}: {name} of {path.name} vanishes in the row {layer} cells inside {pole}; the check is blind there"
                    assert np.array_equal(got, want), f"{precision}: {name} of {path.name}, halo layer {layer} beyond {pole}: {int((got != want).sum())} of {nr} cells leave the mirror"
                # the halo beyond a radial face: the nearest own cell
                rows = slice(halo, halo + nt)
                assert np.array_equal(stored[rows, halo - 1 - layer], stored[rows, halo]) and np.array_equal(stored[rows, halo + nr + layer], stored[rows, halo + nr - 1]), (
                    f"{precision}: {name} of {path.name}, halo layer {layer} beyond a radial face leaves the nearest own cell"
                )


def _masses(out: Path, spacing: str) -> tuple[int, float, float]:
    """the steps of a run and the relative change of its mass, weighted by the cells' volumes
    and unweighted"""
    first, last = _density(_opening(out)), _density(_only(out, "*final*.h5"))
    volumes = _volumes(spacing)
    return _clock(_only(out, "*final*.h5"))[0], abs((last * volumes).sum() / (first * volumes).sum() - 1.0), abs(last.sum() / first.sum() - 1.0)


@pytest.mark.parametrize("spacing", ["log", "linear"])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_closed_shell_holds_the_mass_its_cell_volumes_weigh(wholes, precision: str, spacing: str) -> None:
    steps, weighted, raw = _masses(wholes[(spacing, "reflecting", precision)], spacing)
    print(f"SHELL {spacing} {precision}: steps {steps}, relative mass drift {weighted:e} weighted by the cell volumes, {raw:e} unweighted")
    # the flux through a face leaves one cell and enters its neighbor under one face area, and
    # the closed radial faces and the poles pass none, so the weighted sum moves by the rounding
    # of each cell's update alone: an epsilon of the precision a step
    bound = steps * float(np.finfo(DTYPE[precision]).eps)
    assert steps > 10 and weighted <= bound, f"{spacing} {precision}: the mass drifts by {weighted:e} over {steps} steps against {bound:e}"
    # the cells' volumes differ, so the unweighted sum of the same cells moves
    assert raw > 1e2 * bound, f"{spacing} {precision}: the unweighted sum moves by {raw:e}; the volumes weigh nothing in this fixture"


def test_the_open_radial_faces_of_the_shell_pass_mass(wholes) -> None:
    steps, weighted, _ = _masses(wholes[("log", "outflow", "f64")], "log")
    print(f"SHELL log f64, open radial faces: steps {steps}, relative mass change {weighted:e}")
    assert weighted > 1e3 * steps * float(np.finfo(np.float64).eps), f"the open shell's mass moves by {weighted:e}; its radial faces pass nothing in this fixture"


def test_the_single_precision_shell_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[("log", "outflow", precision)], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    apart = np.abs(_density(narrow) / _density(wide) - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"SHELL: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_workers_of_six_uneven_tiles_hold_the_shell_fresh_and_resumed(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[("log", "outflow", precision)], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision])
    # each worker evaluated and kept the rows of its own cells, and none walked the whole shell
    total = CELLS[0] * CELLS[1]
    assert sum(OWNED) == total and _reports(done) == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {_reports(done)}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], f"{precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of the workers against the whole shell's")
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: three workers of six uneven tiles against the whole shell")
    # the whole shell's checkpoint resumed on the workers, in the precision of its datasets
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]))
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(3)}, f"{precision}: the resumed workers' seed reports {_reports(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], f"{precision}: a resumed worker called the whole-grid generator"
    handed = _scheduled(tmp_path / "resumed")
    assert len(handed) == 1, f"the workers wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision}: the workers' checkpoint against the whole shell's of the same step")
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert not np.array_equal(_density(resumed), _density(marks[0])), f"{precision}: the resumed segment left the state as the checkpoint held it"
    _same(resumed, whole, f"{precision}: the whole shell's checkpoint resumed on three workers")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_shell_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[("log", "outflow", precision)]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole shell's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole shell")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole shell's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    # the tiles' checkpoint resumed on tiles cut at other cells, and on the three workers
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three workers")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_shell_with_a_uniform_radial_axis_is_held_by_tiles_and_workers(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[("linear", "reflecting", precision)]
    whole = _only(out, "*final*.h5")
    assert not np.array_equal(_density(whole), _density(_only(wholes[("log", "reflecting", precision)], "*final*.h5"))), f"{precision}: the two radial axes end on one density"
    _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first", r_faces="reflecting", spacing="linear")
    _go("launch", script, tmp_path / "workers", "--layout", str(_layout(tmp_path / "three.toml")), *FLAGS[precision], r_faces="reflecting", spacing="linear")
    for placement in ("tiles", "workers"):
        _same(_opening(tmp_path / placement), _opening(out), f"{precision}: the opening state of the uniform shell on the {placement}")
        _same(_only(tmp_path / placement, "*final*.h5"), whole, f"{precision}: the uniform shell on the {placement} against the whole shell")


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None, owner=None) -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, owner=owner, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_shell_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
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


def test_a_single_precision_shell_with_an_azimuthal_velocity_is_refused_by_name(tmp_path: Path, script: Path) -> None:
    env = _environment(None, "outflow", "log")
    env["SHELL_SWIRL"] = "1"
    done = subprocess.run(_command("run", script, tmp_path / "out", "--field-precision", "f32"), capture_output=True, text=True, timeout=600, env=env)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "field_precision = f32 with a gas row of 5 primitive columns" in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True


def _calls(directory: Path) -> list[list[tuple[int, int]]]:
    """the cells each process evaluated, in order, one list a process"""
    return [[tuple(int(v) for v in line.split()) for line in path.read_text().splitlines()] for path in sorted(directory.iterdir())]


def test_launched_single_precision_workers_refuse_an_azimuthal_velocity_from_the_first_cell_alone(tmp_path: Path, script: Path) -> None:
    layout = _layout(tmp_path / "three.toml")
    # the refused rows: every process that evaluates a cell evaluates the first cell of the grid alone
    refused = tmp_path / "refused-calls"
    refused.mkdir()
    env = _environment(None, "outflow", "log")
    env["SHELL_CALLS"], env["SHELL_SWIRL"] = str(refused), "1"
    done = subprocess.run(_command("launch", script, tmp_path / "refused", "--layout", str(layout), "--field-precision", "f32"), capture_output=True, text=True, timeout=600, env=env)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "field_precision = f32 with a gas row of 5 primitive columns" in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "refused").glob("*.h5")) if (tmp_path / "refused").exists() else True
    evaluated = _calls(refused)
    assert len(evaluated) >= 3, f"{len(evaluated)} processes evaluated a cell; the launch holds three workers"
    assert all(cells == [(0, 0)] for cells in evaluated), f"cells evaluated a process before the refusal: {sorted(len(cells) for cells in evaluated)}"
    # the admitted rows: every worker evaluates the first cell of the grid, then its own cells
    admitted = tmp_path / "admitted-calls"
    admitted.mkdir()
    env["SHELL_CALLS"] = str(admitted)
    del env["SHELL_SWIRL"]
    done = subprocess.run(_command("launch", script, tmp_path / "admitted", "--layout", str(layout), "--field-precision", "f32"), capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    assert list((tmp_path / "admitted").glob("*final*.h5")), "the admitted single-precision launch wrote no final checkpoint"
    workers = [cells for cells in _calls(admitted) if len(cells) > 1]
    assert sorted(len(cells) for cells in workers) == sorted(1 + owned for owned in OWNED), f"cells evaluated a process: {sorted(len(c) for c in _calls(admitted))}"
    assert all(cells[0] == (0, 0) for cells in workers), "a worker evaluated a cell ahead of the first cell of the grid"
    assert sorted(cell for cells in workers for cell in cells[1:]) == sorted((ii, jj) for ii in range(CELLS[0]) for jj in range(CELLS[1])), "the workers' own cells are not the grid, each once"
