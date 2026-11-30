# =============================================================================
# test_inputs_precision.py
#
# the afterglow event generator's inputs from a checkpoint stored in single
# precision. the spherical (r, theta) pulse runs four steps with f64 fields and
# with f32 fields; each final checkpoint goes through the reader and the input
# builders the afterglow command uses.
# - the f32 checkpoint stores float32 primitives and the f64 one float64
# - both yield float64 arrays of one value per interior cell, all finite
# - the mesh arrays of the two are equal bit for bit
# - density, pressure and four-velocity agree to single-precision rounding and
#   differ somewhere, so the two files are two evolutions
#
# run: pytest -m simulation simbi/afterglow/tests/test_inputs_precision.py
# =============================================================================
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.afterglow.inputs import build_fields, build_mesh, build_velocity
from simbi.reader import read_simulation
from simbi.simulation import runner
from simbi_configs.examples.newtonian.spherical_pulse import SphericalPulse

pytestmark = pytest.mark.simulation

STEPS = 4
# provisional, from one measurement: after four steps the two evolutions differ by 2.2e-7 in
# density, 2.9e-7 in pressure and 1.2e-6 in four-velocity relative to each field's largest
# value, a few units of single-precision rounding (6e-8) per step
BOUND = 1.0e-5


def _inputs(out: Path, precision: str):
    extra = {"field_precision": "f32"} if precision == "f32" else {}
    problem = SphericalPulse(data_directory=str(out), **extra)
    runner.run(problem, compute_mode="cpu", max_steps=STEPS)
    (final,) = sorted(out.glob("*final*.h5"))
    with h5py.File(final, "r") as f:
        stored = f["level_0/partition_0/hydro/primitives/rho"].dtype
        assert float(f["metadata"].attrs["time"]) > 0.0, "the run never advanced"
    data = read_simulation(str(final))
    return problem, stored, build_fields(data), build_mesh(data), build_velocity(data)


def test_a_single_precision_checkpoint_feeds_the_event_generator(tmp_path: Path) -> None:
    problem, stored64, fields64, mesh64, velocity64 = _inputs(tmp_path / "f64", "f64")
    _, stored32, fields32, mesh32, velocity32 = _inputs(tmp_path / "f32", "f32")
    assert (stored64, stored32) == (np.dtype("float64"), np.dtype("float32")), f"stored as {stored64} and {stored32}"
    cells = int(np.prod([n for n in problem.resolution if n > 1]))
    assert fields64.keys() == fields32.keys() == {"rho", "gamma_beta", "pre"}
    for name in fields64:
        wide, narrow = fields64[name], fields32[name]
        assert wide.dtype == narrow.dtype == np.float64
        assert wide.shape == narrow.shape == (cells,), f"{name}: {narrow.shape} for {cells} interior cells"
        assert np.isfinite(wide).all() and np.isfinite(narrow).all()
        difference = float(np.max(np.abs(wide - narrow)) / np.max(np.abs(wide)))
        assert 0.0 < difference < BOUND, f"{name}: the f32 inputs differ from the f64 ones by {difference:.3e}"
    for name in mesh64:
        assert np.array_equal(np.asarray(mesh64[name]), np.asarray(mesh32[name])), f"mesh entry {name} differs between the two files"
    assert velocity64 and velocity64.keys() == velocity32.keys()
    for name in velocity64:
        wide, narrow = np.asarray(velocity64[name], dtype=np.float64), np.asarray(velocity32[name], dtype=np.float64)
        assert wide.shape == narrow.shape and np.isfinite(narrow).all()
        scale = max(float(np.max(np.abs(wide))), 1e-300)
        assert float(np.max(np.abs(wide - narrow))) / scale < 10 * BOUND, f"velocity entry {name}"
