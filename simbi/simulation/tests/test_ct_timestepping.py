# =============================================================================
# test_ct_timestepping.py
#
# check constrained transport time integration at validation and launch.
# usage: pytest -m simulation simbi/simulation/tests/test_ct_timestepping.py
# =============================================================================

import h5py
import pytest

from simbi.simulation.runner import run, validate_problem
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.fixtures.mhd_energy_conservation import MhdEnergyConservation

pytestmark = pytest.mark.simulation


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("options", [{"timestepping": "rk3"}, {"order": 3}])
@pytest.mark.parametrize("entry", ["validate", "run"])
def test_rk3_refused_before_ct_writes_a_checkpoint(tmp_path, options, entry, precision):
    problem = MhdEnergyConservation(
        resolution=(32, 8, 1), data_directory=tmp_path, field_precision=precision, **options
    )
    assert problem.timestepping.value == "rk3"
    with pytest.raises(ValueError, match="MHD constrained transport supports Euler and RK2.*RK3"):
        if entry == "validate":
            validate_problem(problem, compute_mode=ph.BACKEND)
        else:
            run(problem, compute_mode=ph.BACKEND, max_steps=1)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("scheme", ["rk1", "rk2"])
def test_admitted_ct_scheme_completes_a_step(tmp_path, scheme, precision, monkeypatch):
    if ph.BACKEND == "gpu" and precision == "f32":
        monkeypatch.setenv("SIMBI_F32_DEVICE", "1")
    problem = MhdEnergyConservation(
        resolution=(32, 8, 1), data_directory=tmp_path, field_precision=precision, timestepping=scheme
    )
    assert problem.timestepping.value == scheme
    validate_problem(problem, compute_mode=ph.BACKEND)
    run(problem, compute_mode=ph.BACKEND, max_steps=1)
    (final,) = tmp_path.glob("*.final.h5")
    with h5py.File(final, "r") as checkpoint:
        grid = checkpoint["level_0"]
        assert checkpoint["metadata"].attrs["field_precision"] == precision
        assert grid["partition_0/hydro/primitives/rho"].dtype.name == {"f32": "float32", "f64": "float64"}[precision]
        assert grid.attrs["iteration"] == 1
        assert grid.attrs["time"] > 0.0
