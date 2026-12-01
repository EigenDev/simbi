# =============================================================================
# test_field_precision_dye.py
#
# single-precision fields with a passive scalar, through `simbi run` and
# `simbi launch`: the newtonian kelvin-helmholtz layer on the flat cartesian
# plane, 48 by 32 cells, painted with a checkerboard of two concentrations in
# blocks of 6 by 4 cells.
# in each precision
# - the run on the whole grid reaches its end time, stores both dye datasets in
#   its precision, carries the gas of the unpainted run bit for bit, keeps every
#   cell's concentration inside the painted range and holds the plane's total
#   rho chi, summed in f64 from the stored cells, to the rounding of its
#   precision
# - a fresh launch on three uneven workers opens and ends on the bits of the
#   whole grid, the dye included, and the whole grid's scheduled checkpoint
#   resumes on the workers to the uninterrupted run
# - four uneven in-process tiles cut along both axes open and end on the bits
#   of the whole grid, and their scheduled checkpoint resumes on tiles cut at
#   other cells and on the three workers to the uninterrupted run
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep, the dye
#   rolled back with the gas
# - with the paint stated cell by cell, each of the three workers evaluates the
#   concentrations of its own cells once and pulls no value of the whole grid's
#   iterator, opens and ends on the bits of the whole grid seeded from that
#   iterator, and on a resume evaluates no concentration at all
# the single-precision concentration stands beside the double-precision one at
# the same clock within a provisional tolerance of this fixture.
# a single-precision isothermal plane with a passive scalar is refused by name
# before any output.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_dye.py
# =============================================================================
import json
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import (
    CELLS,
    CUTS,
    OWNED,
    END_TIME,
    INTERVAL,
    REJECTED_STEP,
    RESOLUTION,
    STATE,
    TILES,
    _density,
    _fields,
    _layout,
    _opening,
    _own,
    _same,
)
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

LOW, HIGH = 0.25, 1.0
DYE = ("conserved/chi", "partition_0/hydro/primitives/chi")
DYE_SEED = re.compile(r"SIMBI initial dye: worker=(\d+)/\d+ source=(\S+) values_evaluated=(\d+) owned_cells=(\d+) global_cells=(\d+)")
# the shipped layer painted with the checkerboard, its in-process tiles and the paint taken from
# the environment. under PLANE_DYE_CELLS=1 the paint is also stated cell by cell, and every
# process appends one byte per concentration it evaluates to a file of its own in
# PLANE_DYE_LOG: `<pid>.cells` through the cell function, `<pid>.iterator` through the
# whole grid's iterator
PLANE = f'''
import json
import os
from typing import Annotated

from simbi import ProblemParam
from simbi.simulation.cellwise import scalar_from_cells
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz


def _paint(ii, jj):
    return {HIGH!r} if (ii // 6 + jj // 4) % 2 == 0 else {LOW!r}


def _counted(kind):
    def cell(ii, jj):
        with open(os.path.join(os.environ["PLANE_DYE_LOG"], f"{{os.getpid()}}.{{kind}}"), "ab") as log:
            log.write(b"c")
        return _paint(ii, jj)

    return cell


class Plane(KelvinHelmholtz):
    gpus: Annotated[int, ProblemParam(int(os.environ.get("PLANE_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("PLANE_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    def passive_scalar(self):
        if os.environ.get("PLANE_PAINT", "1") != "1":
            return None

        if os.environ.get("PLANE_DYE_CELLS") == "1":
            return scalar_from_cells(self.resolution, _counted("iterator"))

        def dye():
            nx, ny = self.resolution
            for jj in range(ny):
                for ii in range(nx):
                    yield _paint(ii, jj)

        return dye()

    def passive_scalar_cell(self):
        if os.environ.get("PLANE_PAINT", "1") != "1" or os.environ.get("PLANE_DYE_CELLS") != "1":
            return None
        return _counted("cells")
'''
# the isothermal channel painted half and half
CHANNEL = f'''
from simbi_configs.examples.isothermal.isothermal_channel import IsothermalChannel


class PaintedChannel(IsothermalChannel):
    def passive_scalar(self):
        def dye():
            ni, nj = self.resolution
            for _jj in range(nj):
                for ii in range(ni):
                    yield {HIGH!r} if ii < ni // 2 else {LOW!r}

        return dye()
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("dyed-plane") / "plane.py"
    path.write_text(PLANE)
    return path


def _go(kind: str, script: Path, out: Path, *flags: str, tiles: str | None = None, paint: bool = True, dye_log: Path | None = None) -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the painted layer with the per-cell seed; `tiles` names
    the in-process cuts of `TILES`, `paint` false runs the layer with no passive scalar,
    `dye_log` states the paint cell by cell and collects each process's evaluations there"""
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", RESOLUTION, "--cell-noise", "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = ph.environment()
    env["SIMBI_EXPLAIN_PLAN"] = "1"
    env["PLANE_PAINT"] = "1" if paint else "0"
    if dye_log is not None:
        dye_log.mkdir()
        env.update(PLANE_DYE_CELLS="1", PLANE_DYE_LOG=str(dye_log))
    if tiles is not None:
        env.update(PLANE_TILES="4", PLANE_CUTS=json.dumps(TILES[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _dye(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """the conserved dye and the concentration of the plane's own cells, widened"""
    fields = _fields(path)
    assert set(DYE) <= set(fields), f"{path.name} stores no dye: {sorted(fields)}"
    return tuple(_own(np.asarray(fields[name], dtype=np.float64)) for name in DYE)


def _dyed_same(got: Path, want: Path, label: str) -> None:
    """every field dataset bit for bit, both dye datasets among them"""
    assert set(DYE) <= set(_fields(got)) and set(DYE) <= set(_fields(want)), f"{label}: a file stores no dye"
    _same(got, want, label)


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[str, Path]:
    """the painted run on the whole grid in each precision"""
    root = tmp_path_factory.mktemp("dye-precision")
    for precision in ("f64", "f32"):
        _go("run", script, root / precision, *FLAGS[precision])
    return {precision: root / precision for precision in ("f64", "f32")}


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_dye_rides_the_gas_bounded_and_conserved(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, initial = _only(out, "*final*.h5"), _opening(out)
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    (cons, chi), (cons0, chi0) = _dye(whole), _dye(initial)
    assert chi.shape == CELLS and np.isfinite(chi).all() and np.isfinite(cons).all(), f"{precision}: the dye holds values that are not finite"
    # the seed is the paint, narrowed once
    ii, jj = np.meshgrid(np.arange(CELLS[1]), np.arange(CELLS[0]))
    paint = np.where((ii // 6 + jj // 4) % 2 == 0, HIGH, LOW)
    assert np.array_equal(chi0, paint.astype(DTYPE[precision]).astype(np.float64)), f"{precision}: the opening concentration leaves the paint in {int((chi0 != paint).sum())} cells"
    moved = int((np.abs(chi - chi0) > 1.0e-3).sum())
    assert 4 * moved >= chi.size, f"{precision}: the concentration moved in {moved} of {chi.size} cells; the bounds and the sum meet no transport"
    # the dye flux of a face is the mass flux times the upwind concentration: a cell's new
    # concentration is a mean of its own and its neighbors' with weights of one sign under the
    # CFL bound, and the stored rho chi of the periodic plane sums to the seed's. both hold to
    # the rounding of the cell updates: eight epsilon of the precision for the range, one a step
    # for the sum
    eps = float(np.finfo(DTYPE[precision]).eps)
    drift = abs(cons.sum() / cons0.sum() - 1.0)
    print(f"DYED PLANE {precision}: steps {steps}, cells moved {moved}, range [{chi.min():e}, {chi.max():e}], past the paint by [{LOW - chi.min():e}, {chi.max() - HIGH:e}], relative dye drift {drift:e}")
    assert chi.min() >= LOW - 8.0 * eps and chi.max() <= HIGH + 8.0 * eps, f"{precision}: the concentration spans [{chi.min()}, {chi.max()}] outside the painted [{LOW}, {HIGH}]"
    assert drift <= steps * eps, f"{precision}: the total dye drifts by {drift:e} over {steps} steps"
    # the scalar is passive: the gas of the painted run is the gas of the unpainted one
    _go("run", script, tmp_path / "bare", *FLAGS[precision], paint=False)
    bare, dyed = _fields(_only(tmp_path / "bare", "*final*.h5")), fields
    assert not set(DYE) & set(bare), f"{precision}: the unpainted run stores a dye: {sorted(bare)}"
    assert sorted(set(dyed) - set(DYE)) == sorted(bare), f"{precision}: datasets {sorted(dyed)} against {sorted(bare)}"
    for name, data in bare.items():
        assert data.tobytes() == dyed[name].tobytes(), f"{precision}: the dye moved {name} in {int((data != dyed[name]).sum())} values"


def test_the_single_precision_dye_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[precision], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    apart = np.abs(_dye(narrow)[1] - _dye(wide)[1])
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"DYED PLANE: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest concentration difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, the bound the
    # densities of the two precisions carry on the unpainted plane
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the concentrations differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_uneven_workers_hold_the_dyed_plane_fresh_and_resumed(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[precision], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision])
    said = done.stdout + done.stderr
    print(f"DYED PLANE {precision}: worker seed reports {STATE.findall(said)}")
    assert len(STATE.findall(said)) == 3, f"{precision}: the workers' seed reports {STATE.findall(said)}"
    _dyed_same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of three uneven workers against the whole grid's")
    _dyed_same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: three uneven workers against the whole grid")
    # the whole grid's checkpoint resumed on the workers, in the precision of its datasets
    _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]))
    handed = _scheduled(tmp_path / "resumed")
    assert len(handed) == 1, f"the workers wrote {[p.name for p in handed]}"
    _dyed_same(handed[0], marks[1], f"{precision}: the workers' checkpoint against the whole grid's of the same step")
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert not np.array_equal(_dye(resumed)[0], _dye(marks[0])[0]), f"{precision}: the resumed segment left the dye as the checkpoint held it"
    _dyed_same(resumed, whole, f"{precision}: the whole grid's checkpoint resumed on three uneven workers")


def _evaluations(log: Path, kind: str) -> list[int]:
    """the concentrations each process evaluated through `kind`, smallest first"""
    return sorted(path.stat().st_size for path in log.glob(f"*.{kind}"))


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_each_worker_evaluates_the_dye_of_its_own_cells(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[precision], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    total = CELLS[0] * CELLS[1]
    assert sum(OWNED) == total and max(OWNED) < total and len(set(OWNED)) == 3, f"the workers own {OWNED} of {total} cells"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision], dye_log=tmp_path / "fresh-log")
    said = done.stdout + done.stderr
    seeds = {int(worker): (source, int(evaluated), int(owned), int(cells)) for worker, source, evaluated, owned, cells in DYE_SEED.findall(said)}
    assert seeds == {worker: ("owned-cells", cells, cells, total) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' dye reports {seeds}\n{done.stderr[-2000:]}"
    # the config's own count: three processes evaluated a cell, each the cells of one worker,
    # and no process pulled a value of the whole grid's iterator
    assert _evaluations(tmp_path / "fresh-log", "cells") == sorted(OWNED), f"{precision}: concentrations evaluated per process {_evaluations(tmp_path / 'fresh-log', 'cells')}"
    assert _evaluations(tmp_path / "fresh-log", "iterator") == [], f"{precision}: a process walked the whole grid's dye: {_evaluations(tmp_path / 'fresh-log', 'iterator')}"
    # the whole grid of the fixture seeds from the iterator of the same paint
    _dyed_same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of workers that evaluated their own dye against the whole grid's")
    _dyed_same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: workers that evaluated their own dye against the whole grid")
    # a resumed worker takes the dye from the checkpoint
    done = _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]), dye_log=tmp_path / "resumed-log")
    seeds = {int(worker): (source, int(evaluated)) for worker, source, evaluated, _, _ in DYE_SEED.findall(done.stdout + done.stderr)}
    assert seeds == {worker: ("checkpoint", 0) for worker in range(3)}, f"{precision}: the resumed workers' dye reports {seeds}"
    assert _evaluations(tmp_path / "resumed-log", "cells") == [] and _evaluations(tmp_path / "resumed-log", "iterator") == [], f"{precision}: a resumed process evaluated a concentration"
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert not np.array_equal(_dye(resumed)[0], _dye(marks[0])[0]), f"{precision}: the resumed segment left the dye as the checkpoint held it"
    _dyed_same(resumed, whole, f"{precision}: the whole grid's checkpoint resumed on workers that evaluate no dye")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_dyed_plane_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    opening = _fields(_opening(tmp_path / "tiles"))
    assert all(np.isfinite(data).all() for data in opening.values()), f"{precision}: the tiles' opening file stores values that are not finite in {[n for n, d in opening.items() if not np.isfinite(d).all()]}"
    _dyed_same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole grid's")
    _dyed_same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _dyed_same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_dye(handed[0])[0], _dye(whole)[0]), f"{precision}: the dye stood still past the tiles' checkpoint"
    # the tiles' checkpoint resumed on tiles cut at other cells, and on the three workers
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _dyed_same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _dyed_same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three uneven workers")


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--cell-noise", "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(str(script), out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_dyed_plane_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
    steps = REJECTED_STEP + 1
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=(1, 1))
    assert clean.reports() == {0: (steps, 0)}, f"{precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=(1, 1))
    assert one.reports() == {0: (steps, 1)}, f"{precision}: (steps, rejections) per worker {one.reports()}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(one.final).values())
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{precision}: the rejection left the timestep unreduced; the replay is never exercised"
    # the replay under the reduced step ends on another dye than the clean run's
    assert not np.array_equal(_dye(clean.final)[0], _dye(one.final)[0]), f"{precision}: the rejection left the dye unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=(1, 1))
    assert capped.reports() == {0: (steps, 0)}, f"{precision}: the capped control rejected a step"
    _dyed_same(one.final, capped.final, f"{precision}: one worker, a rejected stage against the capped clean launch")
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=CUTS)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{precision}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _dyed_same(three.final, capped.final, f"{precision}: three uneven workers, a rejected stage against the capped clean launch")


def test_a_single_precision_isothermal_plane_with_a_passive_scalar_is_refused_by_name(tmp_path: Path) -> None:
    script = tmp_path / "channel.py"
    script.write_text(CHANNEL)
    cmd = ["-m", "simbi.cli", "run", str(script), "--resolution", "32,32", "--data-directory", str(tmp_path / "out"), "--end-time", "0.01", "--field-precision", "f32"]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=600, env=ph.environment())
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    named = "field_precision = f32 with a passive scalar on the cartesian chart in 2 dimensions with the isothermal regime"
    assert done.returncode != 0 and named in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True
