# =============================================================================
# test_launch_cylindrical_plane.py
#
# the plane a two-dimensional cylindrical gas grid declares, told by the law an
# acoustic wave along its second axis obeys. a right-going wave of small
# amplitude, uniform in radius, on an annulus r in [R0, R0 + 1] with reflecting
# radial walls and a periodic second axis of unit length:
# - on the (r, z) plane the second axis is a length: the wave travels c t in
#   every radial column, at any R0, as on the cartesian plane, and the state
#   stays uniform in radius
# - the newtonian gas with rows of three velocity components (v_r, v_phi, v_z)
#   obeys that law at R0 = 2 and R0 = 10: its density equals the cartesian
#   plane's within rounding at the same clock and step count
# rows of two velocity components (v_r, v_z) on the (r, z) plane are refused by
# name before any output, on one grid and on launched workers, for the
# newtonian, the isothermal and the special-relativistic gas: the kernels of a
# two-component cylindrical plane evolve the (r, phi) plane.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_cylindrical_plane.py
# =============================================================================
import math
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

GAMMA = 1.4
CELLS = (8, 64)
END_TIME = 0.2
AMPLITUDE = 0.01
# the wave on the plane the environment names: the chart, the inner radius and the row layout
WAVE = f'''
import math
import os
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime
from simbi.types.typing import InitialStateType

R0 = float(os.environ.get("WAVE_R0", "1.0"))


class Wave(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam({GAMMA!r}, description="adiabatic index")]
    resolution: Annotated[tuple[int, int], ProblemParam({CELLS!r}, cli=True, description="cells along (r, z)")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(R0, R0 + 1.0), (0.0, 1.0)], description="bounds")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem(os.environ.get("WAVE_CHART", "cylindrical")), description="chart")]
    regime: Annotated[Regime, ProblemParam(Regime.NEWTONIAN, description="regime")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition.REFLECTING] * 2 + [BoundaryCondition.PERIODIC] * 2, description="walls in r, periodic along the second axis"),
    ]
    end_time: Annotated[float, ProblemParam({END_TIME!r}, cli=True, checkpoint_safe=True, description="end time")]

    def initial_primitive_state(self) -> InitialStateType:
        def gas():
            nr, nz = self.resolution
            cs = math.sqrt({GAMMA!r})
            swirl = os.environ.get("WAVE_ROWS") == "three"
            for jj in range(nz):
                s = {AMPLITUDE!r} * math.sin(2.0 * math.pi * (jj + 0.5) / nz)
                for _ii in range(nr):
                    # a right-going acoustic wave along the second axis
                    yield (1.0 + s, 0.0, 0.0, cs * s, 1.0 + {GAMMA!r} * s) if swirl else (1.0 + s, 0.0, cs * s, 1.0 + {GAMMA!r} * s)

        return gas
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cylindrical-plane") / "wave.py"
    path.write_text(WAVE)
    return path


def _run(script: Path, out: Path, chart: str, r0: float, rows: str) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(WAVE_CHART=chart, WAVE_R0=repr(r0), WAVE_ROWS=rows)
    cmd = [sys.executable, "-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--checkpoint-interval", "1e9"]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)


def _density(out: Path) -> tuple[np.ndarray, int, float]:
    """the density of the plane's own cells in storage order (second axis, r), the step and the clock"""
    finals = sorted(out.glob("*final*.h5"))
    assert len(finals) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5'))}"
    with h5py.File(finals[0], "r") as f:
        stored = np.asarray(f["level_0/conserved/den"], dtype=np.float64)
        step, time = int(f["metadata"].attrs["iteration"]), float(f["metadata"].attrs["time"])
    halo = (stored.shape[0] - CELLS[1]) // 2
    assert halo > 0 and stored.shape == (CELLS[1] + 2 * halo, CELLS[0] + 2 * halo), f"the stored rows are {stored.shape}"
    return stored[halo:-halo, halo:-halo], step, time


def _displacement(rho: np.ndarray) -> np.ndarray:
    """the distance the wave's fundamental has moved along the second axis in each radial column,
    in units of the axis length, from the phase of its first fourier mode"""
    z = (np.arange(CELLS[1]) + 0.5) / CELLS[1]
    mode = (rho - rho.mean(axis=0)).T @ np.exp(-2j * np.pi * z)
    # the seed sin(2 pi z) has the phase -1/4 turn
    return -(np.angle(mode) / (2.0 * np.pi) + 0.25)


@pytest.fixture(scope="module")
def cartesian(tmp_path_factory, script: Path) -> tuple[np.ndarray, int, float]:
    out = tmp_path_factory.mktemp("cartesian-wave")
    done = _run(script, out, "cartesian", 1.0, "two")
    assert done.returncode == 0, done.stderr[-3000:]
    rho, step, time = _density(out)
    moved = _displacement(rho)
    travel = math.sqrt(GAMMA) * END_TIME
    # the reference itself: the wave has gone c t along the periodic axis, in every column alike
    assert time == END_TIME and step > 50, f"the cartesian wave ends at step {step}, t = {time}"
    assert np.ptp(moved) == 0.0 and abs(moved[0] - travel) < 2.0e-3, f"the cartesian wave moved {moved} against c t = {travel}"
    assert rho.max() - 1.0 > 0.9 * AMPLITUDE, f"the wave has decayed to {rho.max() - 1.0}"
    return rho, step, time


@pytest.mark.parametrize("r0", [2.0, 10.0])
def test_an_axial_wave_of_the_three_component_gas_travels_as_on_the_cartesian_plane(tmp_path: Path, script: Path, cartesian, r0: float) -> None:
    want, want_step, want_time = cartesian
    done = _run(script, tmp_path / "out", "cylindrical", r0, "three")
    assert done.returncode == 0, done.stderr[-3000:]
    rho, step, time = _density(tmp_path / "out")
    moved = _displacement(rho)
    spread, apart = float(np.abs(rho - rho[:, :1]).max()), float(np.abs(rho - want).max())
    print(f"AXIAL WAVE three components R0 = {r0}: steps {step} (cartesian {want_step}), displacement {moved.min():.6f}..{moved.max():.6f}, spread across r {spread:e}, against cartesian {apart:e}")
    assert time == want_time == END_TIME, f"R0 = {r0}: the wave ends at t = {time}"
    # the axial sweep of a state uniform in radius is the cartesian sweep, and the radial sweep
    # balances the uniform pressure on its faces against the hoop term, so the plane keeps the
    # cartesian density to the rounding of the radial balance: 1e-12 bounds the 5e-15 measured
    assert spread <= 1.0e-12, f"R0 = {r0}: the density varies across r by {spread:e}"
    assert apart <= 1.0e-12, f"R0 = {r0}: the density leaves the cartesian plane's by {apart:e}"
    assert step == want_step, f"R0 = {r0}: {step} steps against the cartesian plane's {want_step}; the timestep reads a radius"


REFUSED = {
    "newtonian": "simbi_configs/examples/newtonian/rz_pulse.py",
    "isothermal": "simbi_configs/examples/isothermal/isothermal_rz_pulse.py",
    "rhd": "simbi_configs/examples/srhd/rhd_rz_pulse.py",
    "newtonian, viscous": "simbi_configs/examples/newtonian/viscous_rz_pulse.py",
    "isothermal, viscous": "simbi_configs/examples/isothermal/viscous_isothermal_rz_pulse.py",
}


def _refusal(regime: str) -> str:
    return f"rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane with the {regime.split(',')[0]} regime"


def _said(*streams: str) -> str:
    return " ".join("".join(streams).replace("│", " ").split())


@pytest.mark.parametrize("name", list(REFUSED))
def test_two_component_rows_on_the_axial_plane_are_refused_by_name_on_one_grid(tmp_path: Path, name: str) -> None:
    cmd = [sys.executable, "-m", "simbi.cli", "run", REFUSED[name], "--resolution", "32,32", "--data-directory", str(tmp_path / "out"), "--end-time", "0.01"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=ph.environment())
    said = _said(done.stdout, done.stderr)
    assert done.returncode != 0 and _refusal(name) in said and "evolve the (r, phi) plane" in said, said[-1500:]
    # the three-component layout is named for the regime whose (r, z) kernels are verified
    assert ("velocity_components = 3" in said) == name.startswith("newtonian"), said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True


@pytest.mark.parametrize("name", ["newtonian", "isothermal", "rhd"])
def test_two_component_rows_on_the_axial_plane_are_refused_by_name_on_launched_workers(tmp_path: Path, name: str) -> None:
    launch = ph.launch(REFUSED[name], tmp_path / "out", 2, shape=(2, 1), args=["--resolution", "32,32", "--max-steps", "4"], env=ph.environment(), expect_ok=False)
    said = _said(launch.stdout, launch.stderr)
    assert launch.returncode != 0 and _refusal(name) in said, said[-1500:]
    assert not launch.files, f"the refused launch wrote {sorted(launch.files)}"
