# =============================================================================
# test_field_precision_gas_grids.py
#
# single-precision fields on a newtonian ideal gas off the plane, through
# `simbi run` and `simbi launch`, each state smooth, periodic and stated as a
# function of one cell's global index on the flat cartesian grid:
# - the line: one momentum component, 96 cells
# - the box: 24 by 16 by 12 cells, three momentum components, every one
#   nonzero, every column but the first velocity varying along the third axis
#   and the first across it; its workers and its tiles are cut across the
#   third axis
# in each precision
# - the opening file of the run on the whole grid stores, in every cell, the
#   cell function's density at the cell's global index narrowed once to the
#   precision, and its velocity and pressure as the recovery returns them
#   from that row, within a few roundings of the precision
# - the run reaches its end time, stores every field dataset in its precision
#   with a finite positive density and pressure in every cell, moves every
#   momentum component, and holds the total mass, summed in f64 from the
#   stored cells, to the rounding of its precision
# - a fresh launch on uneven workers opens and ends on the bits of the whole
#   grid, each worker reporting that it evaluated and kept the rows of its own
#   cells and no worker calling the whole-grid generator
# - uneven in-process tiles open and end on the bits of the whole grid, and
#   their scheduled checkpoint resumes on tiles cut at other cells and on the
#   workers to the uninterrupted run, each resumed worker evaluating one row
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_gas_grids.py
# =============================================================================
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import FACTORY, STATE
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

END_TIME, INTERVAL = "0.06", "0.025"
REJECTED_STEP = 3
# the head every fixture shares: a periodic flat cartesian newtonian ideal gas whose in-process
# tiles come from the environment
HEAD = '''
import json
import math
import os
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.simulation.cellwise import gas_state_from_cells
from simbi.types import BoundaryCondition, CoordSystem, Regime

TAU = 2.0 * math.pi


class Grid(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam(5.0 / 3.0, description="adiabatic gas index")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.NEWTONIAN, description="physics regime")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.PERIODIC], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(1.0, cli=True, checkpoint_safe=True, description="simulation end time")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("GRID_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("GRID_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    def initial_primitive_cell(self):
        return self.cell_state

    def initial_primitive_state(self):
        resolution = self.resolution if isinstance(self.resolution, (tuple, list)) else (self.resolution,)
        return gas_state_from_cells(resolution, self.cell_state)
'''
LINE = HEAD + '''
    resolution: Annotated[int, ProblemParam(96, cli=True, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0)], description="domain boundaries")]

    def cell_state(self, ii: int) -> tuple[float, float, float]:
        x = (ii + 0.5) / self.resolution
        return (1.0 + 0.3 * math.sin(TAU * x), 0.4 * math.cos(TAU * x) + 0.1, 1.0 + 0.2 * math.cos(2.0 * TAU * x))
'''
BOX = HEAD + '''
    resolution: Annotated[tuple[int, int, int], ProblemParam((24, 16, 12), cli=True, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], description="domain boundaries")]

    def cell_state(self, ii: int, jj: int, kk: int) -> tuple[float, float, float, float, float]:
        x, y, z = ((index + 0.5) / cells for index, cells in zip((ii, jj, kk), self.resolution))
        rho = 1.0 + 0.2 * math.sin(TAU * x) * math.cos(TAU * y) + 0.15 * math.sin(TAU * z)
        vx = 0.3 * math.cos(TAU * y) + 0.1
        vy = 0.3 * math.sin(TAU * z) - 0.05
        vz = 0.35 * math.sin(TAU * x) + 0.2 * math.cos(TAU * z) + 0.15
        pre = 1.0 + 0.1 * math.sin(TAU * (y + z))
        return (rho, vx, vy, vz, pre)
'''


@dataclass(frozen=True)
class Case:
    source: str
    # cells per axis, first axis first
    cells: tuple[int, ...]
    # the cuts of the launched workers and the cells each owns, by worker
    cuts: list[list[int]]
    owned: list[int]
    # the cuts of the in-process tiles, and of the placement a checkpoint resumes on
    tiles: dict[str, list[list[int]]]
    rejected: int

    @property
    def resolution(self) -> str:
        return ",".join(str(n) for n in self.cells)

    @property
    def workers(self) -> int:
        return int(np.prod([len(axis) + 1 for axis in self.cuts]))

    def count(self, name: str) -> int:
        return int(np.prod([len(axis) + 1 for axis in self.tiles[name]]))


CASES = {
    # three uneven workers of 28, 32 and 36 cells; four uneven tiles
    "line": Case(LINE, (96,), [[28, 60]], [28, 32, 36], {"first": [[19, 40, 70]], "second": [[30, 50, 81]]}, 1),
    # four uneven workers cut along the first and the third axis, the first axis fastest in the
    # worker order: 10 or 14 columns by 16 rows by 7 or 5 layers. four uneven tiles cut the same
    # way at other cells, and the resumed placement cut along the second and the third
    "box": Case(BOX, (24, 16, 12), [[10], [], [7]], [10 * 16 * 7, 14 * 16 * 7, 10 * 16 * 5, 14 * 16 * 5], {"first": [[9], [], [5]], "second": [[], [11], [8]]}, 2),
}
PRECISIONS = ("f64", "f32")
EACH = [(name, precision) for name in CASES for precision in PRECISIONS]


@pytest.fixture(scope="module")
def scripts(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("gas-grids")
    out = {}
    for name, case in CASES.items():
        out[name] = root / f"{name}.py"
        out[name].write_text(case.source)
    return out


def _go(kind: str, name: str, script: Path, out: Path, *flags: str, tiles: str | None = None) -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the case; `tiles` names its in-process cuts"""
    case = CASES[name]
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", case.resolution, "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = ph.environment()
    # each launched worker reports the source and the counts of its initial state
    env["SIMBI_EXPLAIN_PLAN"] = "1"
    if tiles is not None:
        env.update(GRID_TILES=str(case.count(tiles)), GRID_CUTS=json.dumps(case.tiles[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _layout(name: str, path: Path) -> Path:
    case = CASES[name]
    cuts = ", ".join("[" + ", ".join(str(c) for c in axis) + "]" for axis in case.cuts)
    path.write_text(f"[execution]\nworkers = {case.workers}\n\n[partition]\ncuts = [{cuts}]\n\n[checkpoint]\nstaging_mb = 1\n")
    return path


def _fields(path: Path) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state and the saved primitives"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None)
    assert not any("/magnetic/" in name for name in out), f"the gas run stores staggered faces: {sorted(out)}"
    return {name: data for name, data in out.items() if name.startswith("conserved/") or "/primitives/" in name}


def _columns(name: str) -> tuple[list[str], list[str]]:
    """the conserved and the primitive datasets of the case, by their last path entry"""
    axes = range(1, len(CASES[name].cells) + 1)
    return ["den", *(f"m{ax}" for ax in axes), "nrg"], ["rho", *(f"v{ax}" for ax in axes), "pre"]


def _same(name: str, got: Path, want: Path, label: str) -> None:
    """every field dataset, the halo its rows store included, and the clock, bit for bit"""
    a, b = _fields(got), _fields(want)
    conserved, primitive = _columns(name)
    held = {key.rsplit("/", 1)[1] for key in a if "/primitives/" in key}
    assert sorted(a) == sorted(b) and {f"conserved/{c}" for c in conserved} <= set(a) and set(primitive) <= held, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, f"{label}: {key} is {a[key].dtype}{a[key].shape} against {b[key].dtype}{b[key].shape}"
        assert a[key].tobytes() == b[key].tobytes(), f"{label}: {key} differs in {int((a[key] != b[key]).sum())} of {a[key].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _own(name: str, stored: np.ndarray) -> np.ndarray:
    """the grid's own cells of a stored dataset, widened: the stored rows carry the halo around
    them on every axis, in storage order (last axis first)"""
    shape = CASES[name].cells[::-1]
    halo = (stored.shape[0] - shape[0]) // 2
    assert halo > 0 and stored.shape == tuple(n + 2 * halo for n in shape), f"the stored rows are {stored.shape} for {shape} cells"
    return np.asarray(stored[(slice(halo, -halo),) * len(shape)], dtype=np.float64)


def _column(name: str, path: Path, column: str) -> np.ndarray:
    found = [data for key, data in _fields(path).items() if key.rsplit("/", 1)[1] == column]
    assert len(found) == 1, f"{path.name} holds {len(found)} datasets named {column}"
    return _own(name, found[0])


def _opening(out: Path) -> Path:
    """the opening file of a fresh run, every stored value finite"""
    path = _only(out, "*000_000*.h5")
    for key, data in _fields(path).items():
        assert np.isfinite(data).all(), f"{path.name}: {key} holds {int((~np.isfinite(data)).sum())} values that are not finite"
    return path


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, scripts) -> dict[tuple[str, str], Path]:
    """the run on the whole grid of each case in each precision"""
    root = tmp_path_factory.mktemp("gas-grids-whole")
    for name, precision in EACH:
        _go("run", name, scripts[name], root / name / precision, *FLAGS[precision])
    return {(name, precision): root / name / precision for name, precision in EACH}


def _stated(name: str, script: Path) -> np.ndarray:
    """the cell function's rows over the whole grid in storage order: [column][last axis..first]"""
    spec = importlib.util.spec_from_file_location(f"grid_{name}", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cells = CASES[name].cells
    problem = module.Grid(resolution=cells if len(cells) > 1 else cells[0])
    rows = np.array([problem.cell_state(*index[::-1]) for index in product(*(range(n) for n in cells[::-1]))], dtype=np.float64)
    return rows.T.reshape((rows.shape[1], *cells[::-1]))


@pytest.mark.parametrize("name,precision", EACH)
def test_the_opening_file_stores_the_cell_function_in_every_column(scripts, wholes, name: str, precision: str) -> None:
    stated, initial = _stated(name, scripts[name]), _opening(wholes[name, precision])
    _, primitive = _columns(name)
    assert stated.shape[0] == len(primitive), f"{name}: the cell function states {stated.shape[0]} columns"
    eps = float(np.finfo(DTYPE[precision]).eps)
    for column, want in zip(primitive, stated):
        assert np.ptp(want) > 0.05, f"{name}: the stated {column} is uniform; a dropped column would pass"
        if len(CASES[name].cells) == 3:
            # storage order: the third axis first
            assert np.ptp(want, axis=0).max() > 0.05 or column == "v1", f"{name}: the stated {column} is uniform along the third axis"
            assert np.abs(want).min() > 0.0 or column not in ("v1", "v2", "v3"), f"{name}: the stated {column} vanishes somewhere"
        got = _column(name, initial, column)
        narrowed = want.astype(DTYPE[precision]).astype(np.float64)
        apart = np.abs(got - narrowed) / np.abs(narrowed).max()
        at = np.unravel_index(int(apart.argmax()), got.shape)
        print(f"GAS GRID {name} {precision}: the stored {column} stands {apart[at] / eps:.2f} epsilon from the cell function at {at}")
        # the density is stored as stated. the file's velocity and pressure are the ones the
        # recovery returns from the conserved state built of the row, m / rho and
        # (gamma - 1)(e - m^2 / 2 rho): a few roundings of the precision, 0.83 epsilon of the
        # column's scale at most on the line. 8 epsilon bounds them, where a dropped or misplaced
        # column stands 0.05 away
        bound = 0.0 if column == "rho" else 8.0 * eps
        assert apart[at] <= bound, f"{name} {precision}: the stored {column} leaves the cell function at {at}: {got[at]} against {narrowed[at]}"


@pytest.mark.parametrize("name,precision", EACH)
def test_the_gas_runs_in_its_precision_admissible_and_holds_its_mass(wholes, name: str, precision: str) -> None:
    out = wholes[name, precision]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{name} {precision}: the run ends at step {steps}, t = {time}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{name} {precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    conserved, _ = _columns(name)
    for column in conserved:
        assert not np.array_equal(_column(name, whole, column), _column(name, initial, column)), f"{name} {precision}: the run left {column} as the seed held it"
    den, pre = _column(name, whole, "den"), _column(name, whole, "pre")
    bad = ~(np.isfinite(den) & (den > 0.0) & np.isfinite(pre) & (pre > 0.0))
    at = np.unravel_index(int(bad.argmax()), bad.shape)
    assert den.shape == CASES[name].cells[::-1] and not bad.any(), f"{name} {precision}: {int(bad.sum())} cells hold an inadmissible state, the first at {at}: rho {den[at]}, p {pre[at]}"
    # the flux of a face leaves one cell and enters its neighbor, so the stored sum moves by the
    # rounding of each cell's update alone: an epsilon of the precision a step
    drift = abs(den.sum() / _column(name, initial, "den").sum() - 1.0)
    print(f"GAS GRID {name} {precision}: steps {steps}, relative mass drift {drift:e}")
    assert drift <= steps * float(np.finfo(DTYPE[precision]).eps), f"{name} {precision}: the mass drifts by {drift:e} over {steps} steps"


@pytest.mark.parametrize("name", list(CASES))
def test_the_single_precision_gas_stands_beside_the_double_precision_one(wholes, name: str) -> None:
    narrow, wide = (_only(wholes[name, precision], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"{name}: the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    a, b = _column(name, narrow, "den"), _column(name, wide, "den")
    assert not np.array_equal(a, b), f"{name}: the two precisions store the same values; the single-precision run carried double-precision fields"
    apart = np.abs(a / b - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"GAS GRID {name}: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"{name}: the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


def _reports(said: str) -> dict[int, tuple[str, int, int, int, int]]:
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(said)}


@pytest.mark.parametrize("name,precision", EACH)
def test_uneven_workers_hold_the_gas_from_their_own_cells(tmp_path: Path, scripts, wholes, name: str, precision: str) -> None:
    case, out = CASES[name], wholes[name, precision]
    total = int(np.prod(case.cells))
    assert sum(case.owned) == total and len(set(case.owned)) > 1, f"{name}: the workers own {case.owned} of {total} cells"
    done = _go("launch", name, scripts[name], tmp_path / "launched", "--layout", str(_layout(name, tmp_path / "workers.toml")), *FLAGS[precision])
    said = done.stdout + done.stderr
    assert _reports(said) == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in enumerate(case.owned)}, f"{name} {precision}: the workers' seed reports {_reports(said)}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(said) == [], f"{name} {precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same(name, _opening(tmp_path / "launched"), _opening(out), f"{name} {precision}: the opening state of the uneven workers against the whole grid's")
    _same(name, _only(tmp_path / "launched", "*final*.h5"), _only(out, "*final*.h5"), f"{name} {precision}: the uneven workers against the whole grid")


@pytest.mark.parametrize("name,precision", EACH)
def test_uneven_tiles_hold_the_gas_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, scripts, wholes, name: str, precision: str) -> None:
    case, out, script = CASES[name], wholes[name, precision], scripts[name]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("run", name, script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert f"running {case.count('first')} host tiles" in done.stderr, f"{name} {precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _same(name, _opening(tmp_path / "tiles"), _opening(out), f"{name} {precision}: the opening state of the uneven tiles against the whole grid's")
    _same(name, _only(tmp_path / "tiles", "*final*.h5"), whole, f"{name} {precision}: the uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(name, handed[0], marks[0], f"{name} {precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_column(name, handed[0], "den"), _column(name, whole, "den")), f"{name} {precision}: the run stood still past the tiles' checkpoint"
    _go("run", name, script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(name, _only(tmp_path / "moved", "*final*.h5"), whole, f"{name} {precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    done = _go("launch", name, script, tmp_path / "onto-workers", "--layout", str(_layout(name, tmp_path / "workers.toml")), "--checkpoint", str(handed[0]))
    said = done.stdout + done.stderr
    resumed = {worker: report[:4] for worker, report in _reports(said).items()}
    assert resumed == {worker: ("checkpoint", 1, 1, cells) for worker, cells in enumerate(case.owned)}, f"{name} {precision}: the resumed workers' seed reports {resumed}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(said) == [], f"{name} {precision}: a resumed worker called the whole-grid generator"
    _same(name, _only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{name} {precision}: the tiles' checkpoint resumed on the uneven workers")


def _injected(name: str, script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    args = ["--resolution", CASES[name].resolution, "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("name,precision", EACH)
def test_a_rejected_stage_of_the_gas_is_replayed_to_the_capped_clean_launch(tmp_path: Path, scripts, name: str, precision: str) -> None:
    case, script, steps = CASES[name], scripts[name], REJECTED_STEP + 1
    alone = (1,) * len(case.cells)
    clean = _injected(name, script, tmp_path / "clean", precision, 1, None, shape=alone)
    assert clean.reports() == {0: (steps, 0)}, f"{name} {precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(name, script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (steps, 1)}, f"{name} {precision}: (steps, rejections) per worker {one.reports()}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(one.final).values())
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{name} {precision}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(_column(name, clean.final, "den"), _column(name, one.final, "den")), f"{name} {precision}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(name, script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (steps, 0)}, f"{name} {precision}: the capped control rejected a step"
    _same(name, one.final, capped.final, f"{name} {precision}: one worker, a rejected stage against the capped clean launch")
    assert case.rejected < case.workers
    many = _injected(name, script, tmp_path / "many", precision, case.workers, f"reject:{case.rejected}:{REJECTED_STEP}:1", cuts=case.cuts)
    assert many.reports() == {w: (steps, 1) for w in range(case.workers)}, f"{name} {precision}: (steps, rejections) per worker {many.reports()}: a worker kept out of the rollback"
    _same(name, many.final, capped.final, f"{name} {precision}: the uneven workers, a rejected stage against the capped clean launch")
