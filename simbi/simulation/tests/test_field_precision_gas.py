# =============================================================================
# test_field_precision_gas.py
#
# single-precision fields on a gas with no staggered field, through `simbi run`
# and `simbi launch`: the newtonian kelvin-helmholtz layer on the flat
# cartesian plane, an ideal gas of two momentum components, 48 by 32 cells,
# each cell's seed a function of its global index (`--cell-noise`) so a worker
# evaluates the cells of its own tiles alone.
# in each precision
# - the run on the whole grid reaches its end time, stores every field dataset
#   in its precision with a finite positive density in every cell, and holds
#   the plane's total mass, summed in f64 from the stored cells, to the
#   rounding of its precision
# - a fresh launch on three uneven workers opens and ends on the bits of the
#   whole grid, each worker reporting that it evaluated and kept the rows of
#   its own cells and no worker calling the whole-grid generator
# - the whole grid's scheduled checkpoint resumes on three uneven workers and
#   ends on the uninterrupted run's accepted step, clock and fields
# - four uneven in-process tiles cut along both axes open and end on the bits
#   of the whole grid, the stored halo of the opening file included, and their scheduled checkpoint resumes on four tiles
#   cut at other cells and on the three workers to the uninterrupted run
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
# a single-precision relativistic gas on the spherical (r, theta) shell, a
# newtonian gas on the cylindrical (r, phi) plane, and an isothermal magnetized
# gas, are refused by name before any output.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_gas.py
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
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

RESOLUTION = "48,32"
END_TIME, INTERVAL = "0.06", "0.025"
# three uneven workers along x, of 14, 16 and 18 columns
CUTS = [[14, 30], []]
OWNED = [14 * 32, 16 * 32, 18 * 32]
# four uneven in-process tiles cut along both axes, and the cuts of another placement
TILES = {"first": [[19], [13]], "second": [[30], [9]]}
REJECTED_STEP = 3
# the shipped layer with its in-process tiles taken from the environment
PLANE = '''
import json
import os
from typing import Annotated

from simbi import ProblemParam
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz


class Plane(KelvinHelmholtz):
    gpus: Annotated[int, ProblemParam(int(os.environ.get("PLANE_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("PLANE_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]
'''
STATE = re.compile(r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+)")
FACTORY = re.compile(r"SIMBI initial factory: worker=(\d+)/\d+")


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("gas-plane") / "plane.py"
    path.write_text(PLANE)
    return path


def _go(kind: str, script: Path, out: Path, *flags: str, tiles: str | None = None) -> subprocess.CompletedProcess:
    """`simbi run` or `simbi launch` of the layer with the per-cell seed; `tiles` names the
    in-process cuts of `TILES`"""
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", RESOLUTION, "--cell-noise", "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = ph.environment()
    # each launched worker reports the source and the counts of its initial state
    env["SIMBI_EXPLAIN_PLAN"] = "1"
    if tiles is not None:
        env.update(PLANE_TILES="4", PLANE_CUTS=json.dumps(TILES[tiles]), SYMBI_GPU_OVERSUBSCRIBE="1")
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _layout(path: Path) -> Path:
    cuts = ", ".join("[" + ", ".join(str(c) for c in axis) + "]" for axis in CUTS)
    path.write_text(f"[execution]\nworkers = 3\n\n[partition]\ncuts = [{cuts}]\n\n[checkpoint]\nstaging_mb = 1\n")
    return path


def _fields(path: Path) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state and the saved primitives"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None)
        assert not any("/magnetic/" in name for name in out), f"the gas run stores staggered faces: {sorted(out)}"
    return {name: data for name, data in out.items() if name.startswith("conserved/") or "/primitives/" in name}


def _same(got: Path, want: Path, label: str) -> None:
    """every field dataset, the halo its rows store included, and the clock, bit for bit"""
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and {"conserved/den", "conserved/m1", "conserved/m2", "conserved/nrg"} <= set(a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


CELLS = (32, 48)


def _own(stored: np.ndarray) -> np.ndarray:
    """the plane's own cells of a stored dataset: the stored rows carry the halo around them, in
    storage order (y, x)"""
    halo = (stored.shape[0] - CELLS[0]) // 2
    assert halo > 0 and stored.shape == (CELLS[0] + 2 * halo, CELLS[1] + 2 * halo), f"the stored rows are {stored.shape}"
    return stored[halo:-halo, halo:-halo]


def _density(path: Path) -> np.ndarray:
    """the stored density of the plane's own cells, widened"""
    return _own(np.asarray(_fields(path)["conserved/den"], dtype=np.float64))


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[str, Path]:
    """the run on the whole grid in each precision"""
    root = tmp_path_factory.mktemp("gas-precision")
    for precision in ("f64", "f32"):
        _go("run", script, root / precision, *FLAGS[precision])
    return {precision: root / precision for precision in ("f64", "f32")}


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_gas_plane_runs_in_its_precision_and_holds_its_mass(wholes, precision: str) -> None:
    out = wholes[precision]
    whole, initial = _only(out, "*final*.h5"), _only(out, "*000_000*.h5")
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    den = _density(whole)
    assert den.shape == CELLS and np.isfinite(den).all() and (den > 0.0).all(), f"{precision}: the density holds {int((~np.isfinite(den)).sum())} values that are not finite and a least value {np.nanmin(den)}"
    assert not np.array_equal(den, _density(initial)), f"{precision}: the run left the seed as it was"
    # the flux of a face leaves one cell and enters its neighbor, so the stored sum moves by the
    # rounding of each cell's update alone: an epsilon of the precision a step
    drift = abs(den.sum() / _density(initial).sum() - 1.0)
    print(f"GAS PLANE {precision}: steps {steps}, relative mass drift {drift:e}")
    assert drift <= steps * float(np.finfo(DTYPE[precision]).eps), f"{precision}: the mass drifts by {drift:e} over {steps} steps"


def test_the_single_precision_plane_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[precision], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    apart = np.abs(_density(narrow) / _density(wide) - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"GAS PLANE: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


def _opening(out: Path) -> Path:
    return _only(out, "*000_000*.h5")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_uneven_workers_hold_the_gas_plane_fresh_and_resumed(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[precision], _layout(tmp_path / "three.toml")
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision])
    # each worker evaluated and kept the rows of its own cells, and none walked the whole grid
    said = done.stdout + done.stderr
    state = {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(said)}
    assert state == {worker: ("owned-cells", cells, cells, cells, 48 * 32) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {state}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(said) == [], f"{precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of three uneven workers against the whole grid's")
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: three uneven workers against the whole grid")
    # the whole grid's checkpoint resumed on the workers, in the precision of its datasets
    _go("launch", script, tmp_path / "resumed", "--layout", str(layout), "--checkpoint", str(marks[0]))
    handed = _scheduled(tmp_path / "resumed")
    assert len(handed) == 1, f"the workers wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision}: the workers' checkpoint against the whole grid's of the same step")
    resumed = _only(tmp_path / "resumed", "*final*.h5")
    assert not np.array_equal(_density(resumed), _density(marks[0])), f"{precision}: the resumed segment left the state as the checkpoint held it"
    _same(resumed, whole, f"{precision}: the whole grid's checkpoint resumed on three uneven workers")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_gas_plane_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    # the opening file holds the state the first step meets: the halo around the plane filled
    opening = _fields(_opening(tmp_path / "tiles"))
    assert all(np.isfinite(data).all() for data in opening.values()), f"{precision}: the tiles' opening file stores values that are not finite in {[n for n, d in opening.items() if not np.isfinite(d).all()]}"
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole grid's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    # the tiles' checkpoint resumed on tiles cut at other cells, and on the three workers
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three uneven workers")


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--cell-noise", "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_gas_plane_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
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
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=CUTS)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{precision}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _same(three.final, capped.final, f"{precision}: three uneven workers, a rejected stage against the capped clean launch")


REFUSED = {
    "a relativistic spherical shell": ("simbi_configs/examples/srhd/rhd_spherical_pulse.py", "32,32", "the spherical chart in 2 dimensions with the rhd regime"),
    "a newtonian (r, phi) plane": ("simbi_configs/examples/newtonian/viscous_disk_cyl.py", "32,32", "the cylindrical (r, phi) plane with the newtonian regime"),
    "an imhd plane": ("simbi_configs/examples/isothermal/imhd_orszag_tang.py", "32,32,1", "the imhd regime"),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_gas_outside_the_single_precision_plane_is_refused_by_name(tmp_path: Path, name: str) -> None:
    script, resolution, named = REFUSED[name]
    cmd = ["-m", "simbi.cli", "run", script, "--resolution", resolution, "--data-directory", str(tmp_path / "out"), "--end-time", "0.01", "--field-precision", "f32"]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=600, env=ph.environment())
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and f"field_precision = f32 with {named}" in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True
