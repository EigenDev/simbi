# =============================================================================
# test_curved_background_scalars.py
#
# the mass and the spin of a curved background are checked before a run holds
# a grid or writes a file, alike through `runner.validate_problem`,
# `simbi run --validate` and the run itself:
# - a mass that is not finite on schwarzschild_ks and on kerr_ks, and a spin
#   that is not finite on kerr_ks, are refused by name
# - a mass of zero or below and a kerr spin larger in size than the mass stay
#   refused with their texts
# - positive finite masses, spins of either sign and the extremal spins
#   |a| = M validate, and take a step
# - a flat run validates and takes a step
# the fixture is a uniform gas on a small cartesian box around the hole.
#
# run: pytest -m simulation simbi/simulation/tests/test_curved_background_scalars.py
# =============================================================================

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from simbi.simulation import runner
from simbi.simulation.tests.process_guard import run_reaped

pytestmark = pytest.mark.simulation

FIXTURE = '''
from pathlib import Path
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver, Spacetime


class CurvedBox(SimbiProblem):
    """a uniform gas at rest on a cartesian box around a hole of the given mass and spin"""

    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0)]
    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.KERR_KS, cli=True)]
    schwarzschild_mass: Annotated[float, ProblemParam(1.0, cli=True)]
    kerr_spin: Annotated[float, ProblemParam(0.0, cli=True)]
    resolution: Annotated[tuple[int, int, int], ProblemParam((8, 8, 8))]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(-6.0, 6.0)] * 3)]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN)]
    regime: Annotated[Regime, ProblemParam(Regime.RHD)]
    solver: Annotated[Solver, ProblemParam(Solver.HLLE)]
    boundary_conditions: Annotated[BoundaryCondition, ProblemParam(BoundaryCondition.OUTFLOW)]
    cfl_number: Annotated[float, ProblemParam(0.3)]
    end_time: Annotated[float, ProblemParam(1.0, checkpoint_safe=True)]
    checkpoint_interval: Annotated[float, ProblemParam(1.0e30, checkpoint_safe=True)]
    data_directory: Annotated[Path, ProblemParam(Path("data/_curved_box"), cli=True, checkpoint_safe=True)]

    def initial_primitive_state(self):
        def gas_state():
            for _ in range(8 * 8 * 8):
                yield (1.0, 0.0, 0.0, 0.0, 0.01)

        return gas_state
'''

NAN, INF = float("nan"), float("inf")
# (spacetime, mass, spin, the reason in the refusal)
REFUSED = [
    ("schwarzschild_ks", NAN, 0.0, "GR spacetime 'schwarzschild_ks' requires a finite mass; got M = NaN"),
    ("schwarzschild_ks", INF, 0.0, "GR spacetime 'schwarzschild_ks' requires a finite mass; got M = inf"),
    ("kerr_ks", NAN, 0.0, "GR spacetime 'kerr_ks' requires a finite mass; got M = NaN"),
    ("kerr_ks", INF, 0.5, "GR spacetime 'kerr_ks' requires a finite mass; got M = inf"),
    ("kerr_ks", 1.0, NAN, "kerr spin a = NaN is not finite"),
    ("kerr_ks", 1.0, INF, "kerr spin a = inf is not finite"),
    ("kerr_ks", 1.0, -INF, "kerr spin a = -inf is not finite"),
    # the refusals that stood before, with their texts
    ("schwarzschild_ks", 0.0, 0.0, "GR spacetime 'schwarzschild_ks' requires a positive mass; got M = 0"),
    ("kerr_ks", -1.0, 0.0, "GR spacetime 'kerr_ks' requires a positive mass; got M = -1"),
    ("kerr_ks", 1.0, 1.001, "kerr spin |a| = 1.001 exceeds mass M = 1"),
    ("kerr_ks", 2.5, -2.6, "kerr spin |a| = 2.6 exceeds mass M = 2.5"),
]
ACCEPTED = [
    ("schwarzschild_ks", 1.0, 0.0),
    ("schwarzschild_ks", 2.5, 0.0),
    ("kerr_ks", 1.0, 0.0),
    ("kerr_ks", 1.0, 0.9),
    ("kerr_ks", 1.0, -0.9),
    ("kerr_ks", 1.0, 1.0),
    ("kerr_ks", 1.0, -1.0),
    ("kerr_ks", 2.5, -2.5),
    ("minkowski", 0.0, 0.0),
]


@pytest.fixture
def fixture(tmp_path):
    path = tmp_path / "curved_box.py"
    path.write_text(FIXTURE)
    return path


def problem(fixture, spacetime, mass, spin, directory):
    spec = importlib.util.spec_from_file_location("curved_box", fixture)
    module = importlib.util.module_from_spec(spec)
    # the problem base class reads the source of its subclass through sys.modules
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    box = module.CurvedBox(data_directory=directory)
    box.spacetime = type(box.spacetime)(spacetime)
    box.schwarzschild_mass, box.kerr_spin = mass, spin
    return box


def cli(fixture, spacetime, mass, spin, directory, cwd):
    flags = ["--spacetime", spacetime, f"--schwarzschild-mass={mass}", f"--kerr-spin={spin}", "--data-directory", str(directory)]
    return run_reaped(
        [sys.executable, "-m", "simbi.cli", "run", str(fixture), "--validate", *flags],
        capture_output=True, text=True, timeout=300, cwd=cwd,
    )


def label(case):
    return f"{case[0]} M={case[1]} a={case[2]}"


@pytest.mark.parametrize("case", REFUSED, ids=label)
def test_an_inadmissible_mass_or_spin_is_refused_before_a_grid_or_a_file(tmp_path, fixture, case):
    spacetime, mass, spin, reason = case
    validated, ran, from_cli = tmp_path / "validated", tmp_path / "ran", tmp_path / "cli"
    with pytest.raises(ValueError) as caught:
        runner.validate_problem(problem(fixture, spacetime, mass, spin, validated))
    assert reason in str(caught.value), str(caught.value)
    with pytest.raises(ValueError) as caught_run:
        runner.run(problem(fixture, spacetime, mass, spin, ran), compute_mode="cpu", max_steps=1)
    assert str(caught_run.value) == str(caught.value)
    done = cli(fixture, spacetime, mass, spin, from_cli, tmp_path)
    assert done.returncode != 0, done.stdout[-800:]
    assert reason in " ".join((done.stdout + done.stderr).split()), done.stderr[-1500:]
    # no directory, no checkpoint
    for directory in (validated, ran, from_cli):
        assert not directory.exists() or not list(directory.rglob("*.h5")), sorted(directory.rglob("*"))
    assert not validated.exists() and not from_cli.exists()


@pytest.mark.parametrize("case", ACCEPTED, ids=label)
def test_an_admissible_background_validates_and_takes_a_step(tmp_path, fixture, case, capsys):
    spacetime, mass, spin = case
    validated, ran, from_cli = tmp_path / "validated", tmp_path / "ran", tmp_path / "cli"
    runner.validate_problem(problem(fixture, spacetime, mass, spin, validated))
    assert "validation passed" in capsys.readouterr().out
    assert not validated.exists()
    done = cli(fixture, spacetime, mass, spin, from_cli, tmp_path)
    assert done.returncode == 0, done.stderr[-1500:]
    assert "validation passed" in done.stdout and not from_cli.exists()
    runner.run(problem(fixture, spacetime, mass, spin, ran), compute_mode="cpu", max_steps=1)
    assert list(ran.glob("*final*.h5")) and not list(ran.glob("*crashed*"))
    import h5py

    (final,) = ran.glob("*final*.h5")
    with h5py.File(final, "r") as fh:
        attrs = fh["metadata"].attrs
        assert attrs["spacetime"] == spacetime
        if spacetime != "minkowski":
            assert float(attrs["schwarzschild_mass"]) == mass and math.isfinite(mass)
        if spacetime == "kerr_ks":
            assert float(attrs["kerr_spin"]) == spin
