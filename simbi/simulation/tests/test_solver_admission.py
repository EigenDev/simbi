# =============================================================================
# test_solver_admission.py
#
# compare flat-grid solver validation with a one-step launch in each regime.
# usage: pytest -m simulation simbi/simulation/tests/test_solver_admission.py
# =============================================================================

import h5py
import pytest

from simbi.simulation.runner import run, validate_problem
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.fixtures.mhd_energy_conservation import MhdEnergyConservation
from simbi.types import Solver
from simbi_configs.examples.isothermal.imhd_orszag_tang import IsothermalOrszagTang
from simbi_configs.examples.isothermal.isothermal_sod import IsothermalSod
from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
from simbi_configs.examples.newtonian.sod import SodProblem
from simbi_configs.examples.srhd.marti_muller import MartiMuller

pytestmark = pytest.mark.simulation

GAS = (Solver.HLLE, Solver.HLLC, Solver.HLLC_PLUS)
MAGNETIZED = (Solver.HLLE, Solver.HLLC, Solver.HLLD)


@pytest.mark.parametrize("solver", list(Solver))
@pytest.mark.parametrize(
    "factory,regime,resolution,admitted",
    [
        (SodProblem, "newtonian", 32, GAS),
        (MartiMuller, "rhd", 32, GAS),
        (IsothermalSod, "isothermal", 32, (Solver.HLLE,)),
        (NewtonianOrszagTang, "nmhd", (16, 16, 1), MAGNETIZED),
        (MhdEnergyConservation, "rmhd", (32, 8, 1), MAGNETIZED),
        (IsothermalOrszagTang, "imhd", (16, 16, 1), (Solver.HLLE, Solver.HLLD)),
    ],
)
def test_solver_validation_agrees_with_launch(tmp_path, factory, regime, resolution, admitted, solver):
    problem = factory(resolution=resolution, data_directory=tmp_path, solver=solver)
    assert problem.regime.value == regime and problem.solver == solver

    def validate():
        validate_problem(problem, compute_mode=ph.BACKEND)

    def launch():
        run(problem, compute_mode=ph.BACKEND, max_steps=1)

    if solver in admitted:
        validate()
        launch()
        (final,) = tmp_path.glob("*.final.h5")
        with h5py.File(final, "r") as checkpoint:
            grid = checkpoint["level_0"]
            assert grid.attrs["iteration"] == 1
            assert grid.attrs["time"] > 0
    else:
        with pytest.raises(ValueError) as refused:
            validate()
        message = str(refused.value)
        assert solver.value in message and regime in message
        with pytest.raises(ValueError) as rejected:
            launch()
        assert str(rejected.value) == message
        assert not list(tmp_path.rglob("*.h5"))
