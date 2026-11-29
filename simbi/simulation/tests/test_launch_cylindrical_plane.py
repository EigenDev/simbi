# =============================================================================
# test_launch_cylindrical_plane.py
#
# the plane a two-dimensional cylindrical gas grid declares, told by the law an
# acoustic wave along its second axis obeys. a right-going wave of small
# amplitude, uniform in radius, on an annulus r in [R0, R0 + 1] with reflecting
# radial walls and a periodic second axis of unit length:
# - on the (r, z) plane the second axis is a length: the wave travels c t in
#   every radial column, at any R0, as on the cartesian plane, and the state
#   stays uniform in radius. the newtonian gas obeys that law at R0 = 2 and
#   R0 = 10 with rows of two velocity components (v_r, v_z), in double and in
#   single precision, and with rows of three (v_r, v_phi, v_z), and the
#   isothermal and the special-relativistic gas with rows of two in double and
#   in single precision: the density equals the cartesian plane's of the same gas and
#   precision within rounding at the same clock and step count, the wave
#   having gone its own c t. in single precision the cells at the wave's
#   extrema differ by a fraction of its second difference, the slope limiter
#   choosing its branch on rounding there, and each column keeps its sum
# - on the (r, phi) disk the second axis is an angle: the same rows of two
#   components of each gas under the same seed turn through c t / r, less in
#   each column outward, in fewer steps
# - under a constant viscosity the damped axial wave of the newtonian and of
#   the isothermal gas equals the cartesian plane's at both radii in the same
#   steps, the viscous cap on the timestep reading dz
# rows of two velocity components (v_r, v_z) on the (r, z) plane are refused by
# name before any output, on one grid and on launched workers, under the
# well-balanced reconstruction, which has no verified two-component (r, z)
# kernel. the isothermal and the special-relativistic gas on the (r, phi) disk
# in single precision are refused by name, and so is a locally isothermal
# closure on the (r, z) plane in single precision.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_cylindrical_plane.py
# =============================================================================
import math
import os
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
# the sound speed of the isothermal gas
CS_ISOTHERMAL = 1.0
# the signal speed of the unit state by regime: the newtonian sqrt(gamma), the isothermal sound
# speed, and the relativistic sqrt(gamma p / (rho h)) with h = 1 + gamma p / ((gamma - 1) rho)
SPEED = {"newtonian": math.sqrt(GAMMA), "isothermal": CS_ISOTHERMAL, "rhd": math.sqrt(GAMMA / (1.0 + GAMMA / (GAMMA - 1.0)))}
# the wave on the plane the environment names: the gas, the chart, the inner radius and the row
# layout
WAVE = f'''
import math
import os
from typing import Annotated

from pydantic import computed_field

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime
from simbi.types.typing import InitialStateType

R0 = float(os.environ.get("WAVE_R0", "1.0"))
REGIME = os.environ.get("WAVE_REGIME", "newtonian")
SPEED = {SPEED!r}


class Wave(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam({GAMMA!r}, description="adiabatic index")]
    resolution: Annotated[tuple[int, int], ProblemParam({CELLS!r}, cli=True, description="cells along (r, z)")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(R0, R0 + 1.0), (0.0, 1.0)], description="bounds")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem(os.environ.get("WAVE_CHART", "cylindrical")), description="chart")]
    regime: Annotated[Regime, ProblemParam(Regime(REGIME), description="regime")]
    nu: Annotated[float, ProblemParam(float(os.environ.get("WAVE_NU", "0.0")), description="constant kinematic viscosity")]
    if REGIME == "isothermal":
        sound_speed: Annotated[float, ProblemParam({CS_ISOTHERMAL!r}, description="isothermal sound speed")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition.REFLECTING] * 2 + [BoundaryCondition.PERIODIC] * 2, description="walls in r, periodic along the second axis"),
    ]
    end_time: Annotated[float, ProblemParam({END_TIME!r}, cli=True, checkpoint_safe=True, description="end time")]

    @computed_field
    @property
    def viscosity(self) -> float:
        return self.nu

    def initial_primitive_state(self) -> InitialStateType:
        def gas():
            nr, nz = self.resolution
            cs = SPEED[REGIME]
            swirl = os.environ.get("WAVE_ROWS") == "three"
            for jj in range(nz):
                s = {AMPLITUDE!r} * math.sin(2.0 * math.pi * (jj + 0.5) / nz)
                for _ii in range(nr):
                    # a right-going acoustic wave along the second axis; the isothermal rows
                    # leave the pressure to the closure
                    if REGIME == "isothermal":
                        yield (1.0 + s, 0.0, cs * s)
                    else:
                        yield (1.0 + s, 0.0, 0.0, cs * s, 1.0 + {GAMMA!r} * s) if swirl else (1.0 + s, 0.0, cs * s, 1.0 + {GAMMA!r} * s)

        return gas
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cylindrical-plane") / "wave.py"
    path.write_text(WAVE)
    return path


FLAGS = {"f64": (), "f32": ("--field-precision", "f32")}


def _run(script: Path, out: Path, chart: str, r0: float, rows: str, precision: str = "f64", regime: str = "newtonian", nu: float = 0.0) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(WAVE_CHART=chart, WAVE_R0=repr(r0), WAVE_ROWS=rows, WAVE_REGIME=regime, WAVE_NU=repr(nu))
    cmd = [sys.executable, "-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--checkpoint-interval", "1e9", *FLAGS[precision]]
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


def _travel(regime: str) -> float:
    return SPEED[regime] * END_TIME


# regime, rows, precision: the gases, layouts and precisions the (r, z) kernels carry
AXIAL = [("newtonian", "two", "f64"), ("newtonian", "two", "f32"), ("newtonian", "three", "f64"), ("isothermal", "two", "f64"), ("isothermal", "two", "f32"), ("rhd", "two", "f64"), ("rhd", "two", "f32")]


@pytest.fixture(scope="module")
def cartesian(tmp_path_factory, script: Path) -> dict[tuple[str, str], tuple[np.ndarray, int, float]]:
    """the wave of each gas on the cartesian plane in each precision the axial cases take"""
    found = {}
    for regime, precision in sorted({(regime, precision) for regime, _, precision in AXIAL}):
        out = tmp_path_factory.mktemp(f"cartesian-wave-{regime}-{precision}")
        done = _run(script, out, "cartesian", 1.0, "two", precision, regime)
        assert done.returncode == 0, done.stderr[-3000:]
        rho, step, time = _density(out)
        moved = _displacement(rho)
        # the reference itself: the wave has gone c t along the periodic axis, in every column alike
        assert time == END_TIME and step > 50, f"{regime} {precision}: the cartesian wave ends at step {step}, t = {time}"
        assert np.ptp(moved) == 0.0 and abs(moved[0] - _travel(regime)) < 2.0e-3, f"{regime} {precision}: the cartesian wave moved {moved} against c t = {_travel(regime)}"
        assert rho.max() - 1.0 > 0.9 * AMPLITUDE, f"{regime} {precision}: the wave has decayed to {rho.max() - 1.0}"
        found[(regime, precision)] = (rho, step, time)
    return found


@pytest.mark.parametrize("r0", [2.0, 10.0])
@pytest.mark.parametrize("regime, rows, precision", AXIAL)
def test_an_axial_wave_travels_as_on_the_cartesian_plane_at_any_radius(tmp_path: Path, script: Path, cartesian, regime: str, rows: str, precision: str, r0: float) -> None:
    want, want_step, want_time = cartesian[(regime, precision)]
    done = _run(script, tmp_path / "out", "cylindrical", r0, rows, precision, regime)
    assert done.returncode == 0, done.stderr[-3000:]
    rho, step, time = _density(tmp_path / "out")
    moved = _displacement(rho)
    across, against = np.abs(rho - rho[:, :1]), np.abs(rho - want)
    # the cells within four of the crest or the trough of the wave, where the slope limiter
    # chooses between its branches on differences of rounding size
    reference = want[:, 0]
    turning = np.zeros(CELLS[1], dtype=bool)
    for extremum in (int(reference.argmax()), int(reference.argmin())):
        turning[(extremum + np.arange(-4, 5)) % CELLS[1]] = True
    smooth = {"across r": float(across[~turning].max()), "against cartesian": float(against[~turning].max())}
    turned = {"across r": float(across[turning].max()), "against cartesian": float(against[turning].max())}
    print(f"AXIAL WAVE {regime} {rows} components {precision} R0 = {r0}: steps {step} (cartesian {want_step}), displacement {moved.min():.6f}..{moved.max():.6f}, off the extrema {smooth}, at the extrema {turned}")
    assert time == want_time == END_TIME, f"R0 = {r0}: the wave ends at t = {time}"
    assert step == want_step, f"R0 = {r0}: {step} steps against the cartesian plane's {want_step}; the timestep reads a radius"
    # the axial sweep of a state uniform in radius is the cartesian sweep, and the radial sweep
    # balances the uniform pressure on its faces against the hoop term, so off the extrema the
    # plane keeps the cartesian density to the rounding of the radial balance over the run:
    # 64 epsilon of the precision, against 6e-15 measured in double and 4e-6 in single for the
    # newtonian gas
    eps = float(np.finfo(np.float64 if precision == "f64" else np.float32).eps)
    for name, worst in smooth.items():
        assert worst <= 64.0 * eps, f"R0 = {r0}: off the extrema the density differs {name} by {worst:e}"
    # at an extremum the limited slope is a choice between branches, and in single precision
    # the rounding of a column's areas flips it in some columns: the density moves between
    # neighboring cells there by up to 2.2e-5, a fraction of the wave's second difference
    # A (2 pi / nz)^2 = 9.6e-5, which bounds what one branch can add to a face value. the column
    # keeps its sum. double precision takes one branch in every column and keeps 64 epsilon of
    # unit density at this end time for the newtonian gas (28 epsilon at its step 154) and the
    # relativistic gas (17 at its step 72).
    # the scheme amplifies rounding at the extrema while the limiter first clips the crest: the
    # cartesian wave seeded one ulp of density away, in a pattern across both axes, leaves the
    # exact seed's run at the extrema by a transient that peaks near step 120 in every gas (130
    # epsilon newtonian, 175 isothermal, 156 relativistic) and relaxes to 10 to 30. the (r, z)
    # plane, whose radial sweep rounds where the cartesian one cancels exactly, follows the same
    # curve under it: 74, 110 and 178 epsilon at the peak. the isothermal wave ends at step 130,
    # on the peak, where the plane measures 96 epsilon and the one-ulp cartesian seed 138; its
    # extrema keep 256 epsilon of unit density, 5.7e-14, under twice that seed's response and
    # 6e-10 of the second difference a branch of the limiter carries
    if precision == "f32":
        at_extrema = AMPLITUDE * (2.0 * math.pi / CELLS[1]) ** 2
    else:
        at_extrema = (256.0 if regime == "isothermal" else 64.0) * eps
    for name, worst in turned.items():
        assert worst <= at_extrema, f"R0 = {r0}: at the extrema the density differs {name} by {worst:e}"
    sums = np.abs(rho.sum(axis=0) - want.sum(axis=0)).max()
    assert sums <= CELLS[1] * step * eps, f"R0 = {r0}: a column's density sum leaves the cartesian plane's by {sums:e}"


@pytest.mark.parametrize("r0", [2.0, 10.0])
@pytest.mark.parametrize("regime", ["newtonian", "isothermal", "rhd"])
def test_the_same_rows_on_the_disk_turn_through_an_angle_that_falls_with_radius(tmp_path: Path, script: Path, cartesian, regime: str, r0: float) -> None:
    _, want_step, _ = cartesian[(regime, "f64")]
    travel = _travel(regime)
    done = _run(script, tmp_path / "out", "planar_cylindrical", r0, "two", regime=regime)
    assert done.returncode == 0, done.stderr[-3000:]
    rho, step, time = _density(tmp_path / "out")
    turned = _displacement(rho)
    print(f"AZIMUTHAL WAVE {regime} two components R0 = {r0}: steps {step} (cartesian {want_step}), angle turned by column {np.array2string(turned, precision=5)}")
    assert time == END_TIME, f"R0 = {r0}: the wave ends at t = {time}"
    # the disturbance crosses the arc r dphi: each column turns less than the one inside it, the
    # innermost well short of the axial c t, and the wider arcs take fewer steps
    assert (np.diff(turned) < 0.0).all(), f"R0 = {r0}: the angle turned grows outward: {turned}"
    assert turned[0] < 0.6 * travel and step < want_step, f"R0 = {r0}: the disk turned {turned[0]} of c t = {travel} in {step} steps"
    if r0 == 10.0:
        # far from the axis the columns shear slowly and each turns its own c t / r
        r = r0 + (np.arange(CELLS[0]) + 0.5) / CELLS[0]
        assert np.abs(turned * r / travel - 1.0).max() < 0.02, f"the columns turned {turned} against c t / r = {travel / r}"


# a viscosity whose cap 0.1 dz^2 / nu lies under the sound step of the wave at the cfl of the run
NU = 0.05


@pytest.mark.parametrize("regime", ["newtonian", "isothermal"])
def test_a_damped_axial_wave_travels_as_on_the_cartesian_plane_at_any_radius(tmp_path: Path, script: Path, cartesian, regime: str) -> None:
    ideal, ideal_step, _ = cartesian[(regime, "f64")]
    flat = _run(script, tmp_path / "cartesian", "cartesian", 1.0, "two", regime=regime, nu=NU)
    assert flat.returncode == 0, flat.stderr[-3000:]
    want, want_step, want_time = _density(tmp_path / "cartesian")
    damped = float(np.abs(want - ideal).max())
    print(f"DAMPED WAVE {regime} cartesian: steps {want_step} (inviscid {ideal_step}), against the inviscid wave {damped:e}")
    # the premises: the stress damps the wave, exp(-(2/3) nu k^2 t) = 0.77 of its amplitude
    # remaining at the end, and the viscous cap sets the step
    assert damped > 0.02 * AMPLITUDE and want_step > ideal_step, f"{regime}: the viscous wave leaves the inviscid one by {damped:e} in {want_step} steps against {ideal_step}"
    eps = float(np.finfo(np.float64).eps)
    for r0 in (2.0, 10.0):
        done = _run(script, tmp_path / f"axial-{r0}", "cylindrical", r0, "two", regime=regime, nu=NU)
        assert done.returncode == 0, done.stderr[-3000:]
        rho, step, time = _density(tmp_path / f"axial-{r0}")
        across, against = float(np.abs(rho - rho[:, :1]).max()), float(np.abs(rho - want).max())
        print(f"DAMPED WAVE {regime} (r, z) R0 = {r0}: steps {step}, across r {across:e}, against cartesian {against:e}")
        assert time == want_time == END_TIME and step == want_step, f"R0 = {r0}: {step} steps to t = {time} against the cartesian plane's {want_step}; the viscous timestep reads a radius"
        # the stress of a flow along z, uniform in radius, is the cartesian axial normal stress,
        # and the radial sweep balances to rounding: 64 epsilon of unit density, against 4 measured
        assert max(across, against) <= 64.0 * eps, f"R0 = {r0}: the damped wave differs across r by {across:e} and against the cartesian plane by {against:e}"


LAYOUT = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane"
# a feature asked of a shipped (r, z) pulse, otherwise valid, that its layout has no verified
# kernel for: the case, the words that name the refusal, and the config. the alpha viscosity, a
# relativistic viscosity, an outward-only wall, tracers and refinement meet a refusal of their
# own on any cylindrical plane before the layout is read
FEATURES = {
    "wb": (
        "the well-balanced reconstruction",
        """
from typing import Annotated
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse

class Refused(RzPulse):
    wb_reconstruction: Annotated[bool, ProblemParam(True, description="the well-balanced reconstruction")]
""",
    ),
    "bodies": (
        "immersed bodies",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse

from simbi.types.bodies import BodyCapability, ImmersedBodyConfig, RigidProperties


class Refused(RzPulse):
    @computed_field
    @property
    def immersed_bodies(self) -> list[ImmersedBodyConfig]:
        return [
            ImmersedBodyConfig(
                capability=BodyCapability.RIGID,
                mass=0.0,
                radius=0.1,
                position=(0.5, 0.5),
                velocity=(0.0, 0.0),
                rigid=RigidProperties(inertia=1.0, apply_no_slip=True, k_eta_n=50.0, k_eta_t=50.0),
            )
        ]
""",
    ),
    "source": (
        "a user source",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Refused(RzPulse):
    @computed_field
    @property
    def source_expressions(self) -> list:
        x, y = expr.coords(2)
        return [expr.raw([0.02 + 0.0 * x], dim=2, target=expr.ConservedField.DENSITY)]
""",
    ),
    "driven": (
        "a driven or gradient boundary",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse

from simbi.types import BoundaryCondition


class Refused(RzPulse):
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam(
            [BoundaryCondition.AXIS, BoundaryCondition.DYNAMIC, BoundaryCondition.OUTFLOW, BoundaryCondition.OUTFLOW],
            description="boundary conditions [r_lo, r_hi, z_lo, z_hi]",
        ),
    ]

    @computed_field
    @property
    def bx1_outer_expressions(self) -> dict:
        return expr.boundary([1.0, 0.0, 0.0, 1.0], dim=2)
""",
    ),
    "gradient": (
        "a driven or gradient boundary",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse

from simbi import Neumann
from simbi.types import BoundaryCondition


class Refused(RzPulse):
    boundary_conditions: Annotated[
        list,
        ProblemParam(
            [BoundaryCondition.AXIS, Neumann(rho=0.2, velocity=(0.0, 0.1), pressure=-0.3), BoundaryCondition.OUTFLOW, BoundaryCondition.OUTFLOW],
            description="boundary conditions [r_lo, r_hi, z_lo, z_hi]",
        ),
    ]
""",
    ),
    "census": (
        "a registered reduction",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Refused(RzPulse):
    @computed_field
    @property
    def census_expressions(self) -> list:
        g = expr.ExprGraph()
        mass = expr.density(g) * expr.cell_volume(g)
        return [expr.Census(name="total", axes=[], values={"mass": mass}).serialize()]
""",
    ),
    "moving_mesh": (
        "a moving mesh",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Refused(RzPulse):
    @property
    def scale_factor(self):
        return lambda t: 1.0 + 0.5 * t

    @property
    def scale_factor_derivative(self):
        return lambda _t: 0.5
""",
    ),
    "equilibrium": (
        "a declared equilibrium or a seeded perturbation",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Refused(RzPulse):
    @computed_field
    @property
    def equilibrium_expressions(self) -> dict:
        return expr.equilibrium([1.0, 0.0, 0.0, 1.0], dim=2)
""",
    ),
    "perturbation": (
        "a declared equilibrium or a seeded perturbation",
        """
from typing import Annotated
from pydantic import computed_field
import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Refused(RzPulse):
    @computed_field
    @property
    def perturbation_expressions(self) -> dict:
        g = expr.ExprGraph()
        x = expr.variable("x", g)
        return g.compile([0.01 * x, 0.0 * x, 0.0 * x, 0.0 * x]).serialize_equilibrium(dim=2)
""",
    ),
    "eos": (
        "an equation of state other than the ideal gas",
        """
from typing import Annotated
from simbi import ProblemParam
from simbi.types import Eos
from simbi_configs.examples.srhd.rhd_rz_pulse import RhdRzPulse


class Refused(RhdRzPulse):
    eos: Annotated[Eos, ProblemParam(Eos.SYNGE, description="equation of state")]
    adiabatic_index: Annotated[float | None, ProblemParam(None, description="parameter-free closure")]
""",
    ),
}


@pytest.fixture(params=list(FEATURES))
def refused(request, tmp_path: Path) -> tuple[Path, str]:
    feature, config = FEATURES[request.param]
    path = tmp_path / "refused.py"
    path.write_text(config)
    return path, f"{feature} with {LAYOUT}"


def _said(*streams: str) -> str:
    return " ".join("".join(streams).replace("│", " ").split())


def _environment() -> dict[str, str]:
    env = ph.environment()
    env["PYTHONPATH"] = os.pathsep.join([str(Path.cwd()), env.get("PYTHONPATH", "")])
    return env


def test_an_unverified_operator_on_the_two_component_axial_plane_is_refused_by_name_on_one_grid(tmp_path: Path, refused) -> None:
    config, named = refused
    cmd = [sys.executable, "-m", "simbi.cli", "run", str(config), "--resolution", "32,32", "--data-directory", str(tmp_path / "out"), "--end-time", "0.01"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=_environment())
    said = _said(done.stdout, done.stderr)
    assert done.returncode != 0 and named in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True


def test_an_unverified_operator_on_the_two_component_axial_plane_is_refused_by_name_on_launched_workers(tmp_path: Path, refused) -> None:
    config, named = refused
    launch = ph.launch(config, tmp_path / "out", 2, shape=(2, 1), args=["--resolution", "32,32", "--max-steps", "4"], env=_environment(), expect_ok=False)
    said = _said(launch.stdout, launch.stderr)
    assert launch.returncode != 0 and named in said, said[-1500:]
    assert not launch.files, f"the refused launch wrote {sorted(launch.files)}"


@pytest.mark.parametrize("regime", ["isothermal", "rhd"])
def test_single_precision_on_the_disk_is_refused_by_name(tmp_path: Path, script: Path, regime: str) -> None:
    # the same rows on the disk in double precision run in the disk gate of this file
    done = _run(script, tmp_path / "out", "planar_cylindrical", 2.0, "two", "f32", regime)
    said = _said(done.stdout, done.stderr)
    assert done.returncode != 0 and f"field_precision = f32 with the cylindrical (r, phi) plane with the {regime} regime" in said, said[-1500:]
    assert not list((tmp_path / "out").glob("*.h5")) if (tmp_path / "out").exists() else True


# the isothermal pulse on the (r, z) plane under a locally isothermal closure: each row states
# the cell's pressure after its velocity, the source of its sound speed
LOCAL = '''
from pydantic import computed_field

from simbi_configs.examples.isothermal.isothermal_rz_pulse import IsothermalRzPulse
from simbi_configs.examples.newtonian.rz_pulse import RzPulse


class Local(IsothermalRzPulse):
    @computed_field
    @property
    def locally_isothermal(self) -> bool:
        return True

    def cell_state(self, ii, jj):
        return RzPulse.cell_state(self, ii, jj)
'''


def test_single_precision_under_a_local_closure_on_the_axial_plane_is_refused_by_name(tmp_path: Path) -> None:
    config = tmp_path / "local.py"
    config.write_text(LOCAL)
    # the premise: the same configuration runs in double precision, so the refusal is the precision's
    for flags in ((), ("--field-precision", "f32")):
        out = tmp_path / ("f32" if flags else "f64")
        cmd = [sys.executable, "-m", "simbi.cli", "run", str(config), "--resolution", "32,32", "--data-directory", str(out), "--end-time", "0.01", *flags]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=ph.environment())
        said = _said(done.stdout, done.stderr)
        if not flags:
            assert done.returncode == 0 and list(out.glob("*.h5")), said[-2500:]
        else:
            assert done.returncode != 0 and "field_precision = f32 with a locally isothermal closure on the cylindrical (r, z) plane" in said, said[-1500:]
            assert not list(out.glob("*.h5")) if out.exists() else True
