# =============================================================================
# test_field_precision_rhd.py
#
# single-precision fields on a special-relativistic gas, through `simbi run`
# and `simbi launch`: the kelvin-helmholtz layer on the flat cartesian plane
# with its streams at 0.8 c against each other (a lorentz factor of 5/3 in each
# stream), an ideal gas of two momentum components, 48 by 32 cells, each cell's
# seed a function of its global index (`--cell-noise`), under the recovery
# every relativistic run carries.
# in each precision
# - the run on the whole grid reaches its end time, stores every field dataset
#   in its precision with a finite positive density and pressure and a
#   subluminal velocity in every cell, and holds the plane's total conserved
#   density D = rho W, summed in f64 from the stored cells, to the rounding of
#   its precision
# - a fresh launch on three uneven workers opens and ends on the bits of the
#   whole grid, each worker reporting that it evaluated and kept the rows of
#   its own cells and no worker calling the whole-grid generator
# - four uneven in-process tiles cut along both axes open and end on the bits
#   of the whole grid, and their scheduled checkpoint resumes on four tiles
#   cut at other cells and on the three workers to the uninterrupted run
# - a stage rejected on one worker is replayed by every worker to the bits of
#   the clean launch whose step is capped at the replay's timestep
# the single-precision density stands beside the double-precision one at the
# same clock within a provisional tolerance of this fixture.
# a single-precision relativistic gas on a line is refused by name before any
# output.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_rhd.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import CELLS, CUTS, END_TIME, FACTORY, OWNED, REJECTED_STEP, RESOLUTION, STATE, _density, _fields, _go, _layout, _opening, _own, _same
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

STREAM = 0.8
# the shipped layer as a relativistic gas, its in-process tiles taken from the environment
PLANE = f'''
import json
import os
from typing import Annotated

from simbi import ProblemParam
from simbi.types.input import Regime
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz


class Plane(KelvinHelmholtz):
    regime: Annotated[Regime, ProblemParam(Regime.RHD, description="physics regime")]
    vxT: Annotated[float, ProblemParam({STREAM}, description="x-velocity in the central layer")]
    vxB: Annotated[float, ProblemParam(-{STREAM}, description="x-velocity in the outer regions")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("PLANE_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("PLANE_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("rhd-plane") / "plane.py"
    path.write_text(PLANE)
    return path


@pytest.fixture(scope="module")
def wholes(tmp_path_factory, script: Path) -> dict[str, Path]:
    """the run on the whole grid in each precision"""
    root = tmp_path_factory.mktemp("rhd-precision")
    for precision in ("f64", "f32"):
        _go("run", script, root / precision, *FLAGS[precision])
    return {precision: root / precision for precision in ("f64", "f32")}


def _primitives(path: Path) -> dict[str, np.ndarray]:
    """the stored primitives of the plane's own cells, widened"""
    fields = _fields(path)
    return {name.rsplit("/", 1)[1]: _own(np.asarray(data, dtype=np.float64)) for name, data in fields.items() if "/primitives/" in name}


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_relativistic_plane_runs_in_its_precision_admissible_and_holds_its_mass(wholes, precision: str) -> None:
    out = wholes[precision]
    whole, initial = _only(out, "*final*.h5"), _only(out, "*000_000*.h5")
    with h5py.File(whole, "r") as f:
        said = {key: (value.decode() if isinstance(value, bytes) else str(value)) for key, value in f["metadata"].attrs.items()}
    assert "rhd" in said.values(), f"{precision}: the file names no relativistic regime: {said}"
    steps, time = _clock(whole)
    assert time == float(END_TIME) and steps > 10, f"{precision}: the run ends at step {steps}, t = {time}"
    fields = _fields(whole)
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: {[(n, d.dtype) for n, d in fields.items()]}"
    # the premise: the streams the run starts from are relativistic
    seed = _primitives(initial)
    lorentz = 1.0 / np.sqrt(1.0 - seed["v1"] ** 2 - seed["v2"] ** 2)
    assert lorentz.max() > 1.6, f"{precision}: the largest lorentz factor of the seed is {lorentz.max()}"
    end = _primitives(whole)
    speed = end["v1"] ** 2 + end["v2"] ** 2
    bad = ~(np.isfinite(end["rho"]) & (end["rho"] > 0.0) & np.isfinite(end["pre"]) & (end["pre"] > 0.0) & np.isfinite(speed) & (speed < 1.0))
    at = np.unravel_index(int(bad.argmax()), bad.shape)
    assert not bad.any(), f"{precision}: {int(bad.sum())} cells hold an inadmissible state, the first at {at}: rho {end['rho'][at]}, p {end['pre'][at]}, v ({end['v1'][at]}, {end['v2'][at]})"
    den = _density(whole)
    assert den.shape == CELLS and np.isfinite(den).all() and (den > 0.0).all()
    assert not np.array_equal(den, _density(initial)), f"{precision}: the run left the seed as it was"
    # the flux of a face leaves one cell and enters its neighbor, so the stored sum moves by the
    # rounding of each cell's update alone: an epsilon of the precision a step
    drift = abs(den.sum() / _density(initial).sum() - 1.0)
    print(f"RHD PLANE {precision}: steps {steps}, relative drift of the conserved density {drift:e}, largest lorentz factor {float((1.0 / np.sqrt(1.0 - speed)).max())}")
    assert drift <= steps * float(np.finfo(DTYPE[precision]).eps), f"{precision}: the conserved density drifts by {drift:e} over {steps} steps"


def test_the_single_precision_relativistic_plane_stands_beside_the_double_precision_one(wholes) -> None:
    narrow, wide = (_only(wholes[precision], "*final*.h5") for precision in ("f32", "f64"))
    assert _clock(narrow)[1] == _clock(wide)[1], f"the two precisions end at {_clock(narrow)} and {_clock(wide)}"
    apart = np.abs(_density(narrow) / _density(wide) - 1.0)
    assert np.isfinite(apart).all()
    at = np.unravel_index(int(apart.argmax()), apart.shape)
    print(f"RHD PLANE: single {_clock(narrow)[0]} steps, double {_clock(wide)[0]} steps, largest relative density difference {apart.max():e} at cell {at}")
    # provisional and specific to this fixture: sixteen f32 epsilon a step, a regression margin
    # on this short run that carries no general error estimate
    bound = 16.0 * _clock(wide)[0] * float(np.finfo(np.float32).eps)
    assert apart.max() <= bound, f"the densities differ by {apart.max():e} at cell {at} against the provisional bound {bound:e}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_three_uneven_workers_hold_the_relativistic_plane(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out, layout = wholes[precision], _layout(tmp_path / "three.toml")
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout), *FLAGS[precision])
    said = done.stdout + done.stderr
    state = {int(worker): (source, int(evaluated), int(retained), int(owned), int(total)) for worker, source, evaluated, retained, owned, total in STATE.findall(said)}
    assert state == {worker: ("owned-cells", cells, cells, cells, 48 * 32) for worker, cells in enumerate(OWNED)}, f"{precision}: the workers' seed reports {state}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(said) == [], f"{precision}: a worker that evaluated its own cells called the whole-grid generator"
    _same(_opening(tmp_path / "launched"), _opening(out), f"{precision}: the opening state of three uneven workers against the whole grid's")
    _same(_only(tmp_path / "launched", "*final*.h5"), _only(out, "*final*.h5"), f"{precision}: three uneven workers against the whole grid")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_uneven_tiles_hold_the_relativistic_plane_and_their_checkpoint_resumes_under_another_placement(tmp_path: Path, script: Path, wholes, precision: str) -> None:
    out = wholes[precision]
    whole, marks = _only(out, "*final*.h5"), _scheduled(out)
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("run", script, tmp_path / "tiles", *FLAGS[precision], tiles="first")
    assert "running 4 host tiles" in done.stderr, f"{precision}: the run names no tiles:\n{done.stderr[-1500:]}"
    _same(_opening(tmp_path / "tiles"), _opening(out), f"{precision}: the opening state of four uneven tiles against the whole grid's")
    _same(_only(tmp_path / "tiles", "*final*.h5"), whole, f"{precision}: four uneven tiles against the whole grid")
    handed = _scheduled(tmp_path / "tiles")
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[0], f"{precision}: the tiles' checkpoint against the whole grid's of the same step")
    assert not np.array_equal(_density(handed[0]), _density(whole)), f"{precision}: the run stood still past the tiles' checkpoint"
    _go("run", script, tmp_path / "moved", "--checkpoint", str(handed[0]), tiles="second")
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on tiles cut at other cells")
    _go("launch", script, tmp_path / "onto-workers", "--layout", str(_layout(tmp_path / "three.toml")), "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the tiles' checkpoint resumed on three uneven workers")


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    args = ["--resolution", RESOLUTION, "--cell-noise", "--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_relativistic_plane_is_replayed_to_the_capped_clean_launch(tmp_path: Path, script: Path, precision: str) -> None:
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


def test_a_single_precision_relativistic_line_is_refused_by_name(tmp_path: Path) -> None:
    cmd = ["-m", "simbi.cli", "run", "simbi_configs/examples/srhd/marti_muller.py", "--resolution", "128", "--data-directory", str(tmp_path / "out"), "--end-time", "0.01", "--field-precision", "f32"]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=600, env=ph.environment())
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "field_precision = f32 with the rhd regime on the minkowski spacetime in 1 dimensions" in said and "runs in f64" in said, said[-1500:]
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.h5"))
