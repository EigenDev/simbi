# =============================================================================
# test_balanced_hlle_contact.py
#
# a request for the HLLE solver with the balanced reconstruction runs the
# two-wave HLLE flux. the fixture is a stationary contact at zero potential:
# density 1 | 2 across x = 0, uniform pressure, gas at rest, outflow walls.
# one step under each of four requests (HLLE and HLLC, plain and balanced):
# - the balanced HLLE interior equals the plain HLLE interior bit for bit,
#   at the same iteration and time
# - that interior is the SSP-RK2 update of the two-wave mass flux, computed
#   here from the gas law: at rest and at uniform pressure the momentum flux
#   is the pressure and the energy flux is zero, so the density alone moves,
#   by F = s_l s_r (rho_r - rho_l) / (s_r - s_l) with s_r = -s_l = max(a_l, a_r)
#   and a = sqrt(gamma p / rho), on the theta-limited linear face states
# - both HLLC arms hold the contact exactly, and the HLLE arms differ from
#   them by a resolved amount
# every arm runs as a fresh process on the session's backend (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_balanced_hlle_contact.py
# =============================================================================

from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = pytest.mark.simulation

GAMMA = 5.0 / 3.0
THETA = 1.5
COURANT = 0.1
CELLS = 16
# agreement with a value computed here: a few rounding errors on states of order one. the
# changes the test resolves against it are 0.04 and larger
ROUNDING = 1e-14
FIXTURE = '''
from pathlib import Path
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver


class StationaryContact(SimbiProblem):
    """a density contact at rest at uniform pressure, with no body and no potential"""

    adiabatic_index: Annotated[float, ProblemParam(5.0 / 3.0, description="gamma")]
    resolution: Annotated[tuple[int, int], ProblemParam((16, 16), description="grid")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(-0.5, 0.5), (-0.5, 0.5)], description="box")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="chart")]
    regime: Annotated[Regime, ProblemParam(Regime.NEWTONIAN, description="regime")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.OUTFLOW], description="walls")]
    end_time: Annotated[float, ProblemParam(1.0, checkpoint_safe=True, description="t")]
    data_directory: Annotated[Path, ProblemParam(Path("data/stationary_contact"), checkpoint_safe=True, description="out")]

    def initial_primitive_state(self):
        def gas():
            nx, ny = self.resolution
            for _jj in range(ny):
                for ii in range(nx):
                    yield (1.0 if ii < nx // 2 else 2.0, 0.0, 0.0, 1.0)

        return gas
'''


@pytest.fixture
def fixture(tmp_path: Path) -> Path:
    path = tmp_path / "stationary_contact.py"
    path.write_text(FIXTURE)
    return path


def _step(fixture: Path, out: Path, solver: str, balanced: bool) -> tuple[int, float, dict[str, np.ndarray]]:
    """one step of the contact under `solver` and the reconstruction choice, in a fresh interpreter;
    returns the iteration, the time and the interior primitives"""
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(fixture.parent)!r})\n"
        "from simbi.simulation import runner\n"
        "from simbi.types import Solver, TimeStepping\n"
        "from stationary_contact import StationaryContact\n"
        f"runner.run(StationaryContact(solver=Solver.{solver}, wb_reconstruction={balanced}, plm_theta={THETA}, "
        f"cfl_number={COURANT}, timestepping=TimeStepping.RK2, data_directory=sys.argv[1], checkpoint_interval=1e9), "
        f"compute_mode={ph.BACKEND!r}, max_steps=1)\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), f"the contact under {solver}, balanced {balanced}")
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    with h5py.File(files[0], "r") as f:
        grid = f["level_0"]
        prims = {name: grid[f"partition_0/hydro/primitives/{name}"][()].squeeze()[2:-2, 2:-2] for name in ("rho", "v1", "v2", "pre")}
        return int(grid.attrs["iteration"]), float(grid.attrs["time"]), prims


def _limited_slope(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """the theta-limited slope of a cell from its two one-sided differences: the smallest in
    magnitude of theta times each and their mean where all three share a sign, zero elsewhere"""
    candidates = np.stack([THETA * lower, THETA * upper, 0.5 * (lower + upper)])
    agree = (np.sign(candidates) == np.sign(candidates[0])).all(axis=0)
    return np.where(agree, np.sign(candidates[0]) * np.abs(candidates).min(axis=0), 0.0)


def _density_rate(rho: np.ndarray, dx: float) -> np.ndarray:
    """d(rho)/dt of a row at rest at unit pressure under the two-wave flux, with outflow ghosts"""
    padded = np.concatenate(([rho[0]] * 2, rho, [rho[-1]] * 2))
    slope = _limited_slope(padded[1:-1] - padded[:-2], padded[2:] - padded[1:-1])
    left = (padded[1:-1] + 0.5 * slope)[:-1]
    right = (padded[1:-1] - 0.5 * slope)[1:]
    fastest = np.sqrt(GAMMA / np.minimum(left, right))
    s_l, s_r = -fastest, fastest
    flux = s_l * s_r * (right - left) / (s_r - s_l)
    return -(flux[1:] - flux[:-1]) / dx


def _two_wave_step(dt: float) -> np.ndarray:
    """the contact row after one SSP-RK2 step of the two-wave mass flux"""
    start = np.repeat([1.0, 2.0], CELLS // 2)
    first = start + dt * _density_rate(start, 1.0 / CELLS)
    return 0.5 * start + 0.5 * (first + dt * _density_rate(first, 1.0 / CELLS))


def test_balanced_hlle_diffuses_a_stationary_contact_as_plain_hlle_does(fixture, tmp_path):
    arms = {(solver, balanced): _step(fixture, tmp_path / f"{solver}-{balanced}", solver, balanced)
            for solver in ("HLLE", "HLLC") for balanced in (False, True)}
    start = np.broadcast_to(np.repeat([1.0, 2.0], CELLS // 2), (CELLS, CELLS))
    iteration, time, plain = arms["HLLE", False]
    for key, (it, t, prims) in arms.items():
        assert it == 1 and t > 0.0, f"{key}: iteration {it} at time {t}"
        assert t == time, f"{key}: compared at time {t}, the plain HLLE arm is at {time}"
        assert prims["rho"].shape == start.shape, f"{key}: the comparison covers {prims['rho'].shape}"

    # the premise of the closed form: the step is the courant number times the crossing time of
    # the fastest sound wave, and it moves the two cells either side of the contact, the pair
    # beside it by a resolved amount
    assert time == pytest.approx(COURANT / CELLS / np.sqrt(GAMMA), rel=1e-12), f"the step {time} is not the courant step of the light side"
    expected = _two_wave_step(time)
    moved = np.abs(expected - start[0])
    assert moved.max() > 0.04 and np.count_nonzero(moved) == 4, f"the two-wave step moves {moved}"

    balanced = arms["HLLE", True][2]
    for name in ("rho", "v1", "v2", "pre"):
        np.testing.assert_array_equal(balanced[name], plain[name], err_msg=f"balanced HLLE {name} differs from plain HLLE at zero potential")
    # every row is the same row, and it is the two-wave update; the bound is a few rounding
    # errors on densities of order one
    np.testing.assert_allclose(balanced["rho"], np.broadcast_to(expected, start.shape), rtol=0.0, atol=ROUNDING,
                               err_msg="the balanced HLLE step is not the two-wave update of the contact")
    # the pressure recovered after the first stage is one within an ulp, and an ulp of pressure
    # difference across a face moves the gas by (dt / dx) * 2.2e-16 / rho, under 2e-17; the
    # plain HLLE arm measures 4.1e-18 beside the contact
    for name in ("v1", "v2"):
        np.testing.assert_allclose(balanced[name], 0.0, rtol=0.0, atol=ROUNDING, err_msg="the gas at uniform pressure moved")
    np.testing.assert_allclose(balanced["pre"], 1.0, rtol=0.0, atol=ROUNDING, err_msg="the pressure left its uniform value")

    for balanced_arm in (False, True):
        held = arms["HLLC", balanced_arm][2]
        np.testing.assert_array_equal(held["rho"], start, err_msg=f"HLLC, balanced {balanced_arm}, moved the contact")
        difference = np.abs(arms["HLLE", balanced_arm][2]["rho"] - held["rho"]).max()
        assert difference > 0.04, f"HLLE and HLLC, balanced {balanced_arm}, differ by {difference}; the solvers are unresolved"
