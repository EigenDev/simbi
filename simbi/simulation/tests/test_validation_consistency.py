# =============================================================================
# test_validation_consistency.py
#
# the validation entry refuses what the run refuses from the configuration
# alone, with the same text, and accepts what the run accepts:
# - a solver without a flux on a curved spacetime is refused by
#   `runner.validate_problem` and by `simbi run --validate` with the text the
#   run gives
# - the curved grids under their admitted solvers, the flat grid under the
#   contact-resolving solver, and a flat hydro run are accepted
# - a refusal of another kind, a newtonian gas on a curved spacetime, is
#   refused alike
# - validation writes no file and allocates no grid: a grid of 1e12 cells
#   validates
# - single-precision fields on a grid the single-precision march leaves to
#   double precision, the spherical three-axis newtonian magnetized shell and
#   the magnetized (r, z) plane, are refused alike; the same grids in double
#   precision and the flat magnetized box in either are accepted and stepped
# =============================================================================

import sys
from pathlib import Path

import h5py
import pytest

from simbi.simulation import runner
from simbi.simulation.tests.process_guard import run_reaped
from simbi.types import Solver, Spacetime
from simbi_configs.examples.grhd.gr_michel import GrMichel
from simbi_configs.examples.grmhd.gr_michel_magnetized import GrMichelMagnetized
from simbi_configs.examples.newtonian.nmhd_jet_rz import NewtonianJetRz
from simbi_configs.examples.newtonian.nmhd_orszag_tang_3d import NewtonianOrszagTang3D
from simbi_configs.examples.newtonian.nmhd_polar_shell_3d import NewtonianPolarShell3D
from simbi_configs.examples.newtonian.sod import SodProblem
from simbi_configs.examples.srmhd.flat_srmhd_monopole import FlatSrmhdMonopole

ROOT = Path(__file__).resolve().parents[3]


def _curved_magnetized(solver, directory):
    p = GrMichelMagnetized.from_cli(["--resolution", "16"])
    p.solver = solver
    p.data_directory = str(directory) + "/"
    return p


def _curved_gas(solver, directory):
    p = GrMichel.from_cli(["--resolution", "16"])
    p.solver = solver
    p.data_directory = str(directory) + "/"
    return p


def _flat_magnetized(solver, directory):
    p = FlatSrmhdMonopole.from_cli(["--nr", "16", "--npolar", "8"])
    p.solver = solver
    p.data_directory = str(directory) + "/"
    return p


class _NewtonianOnSchwarzschild(SodProblem):
    spacetime: Spacetime = Spacetime.SCHWARZSCHILD_KS
    schwarzschild_mass: float = 1.0


def _refusal_of(call):
    with pytest.raises(Exception) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize(
    ("build", "solver", "reason"),
    [
        (_curved_magnetized, Solver.HLLC, "solver 'hllc' has no flux on the curved spacetime 'schwarzschild_ks'"),
        (_curved_gas, Solver.HLLC, "solver 'hllc' has no flux on the curved spacetime 'schwarzschild_ks'"),
        (_curved_gas, Solver.HLLC_PLUS, "has no flux on the curved spacetime 'schwarzschild_ks'"),
    ],
)
def test_validation_refuses_a_curved_solver_with_the_text_of_the_run(build, solver, reason, tmp_path):
    validated, ran = tmp_path / "validated", tmp_path / "ran"
    with pytest.raises(ValueError) as caught:
        runner.validate_problem(build(solver, validated))
    from_validation = str(caught.value)
    assert reason in from_validation, from_validation
    # validation left no directory behind
    assert not validated.exists()
    from_run = _refusal_of(lambda: runner.run(build(solver, ran), compute_mode="cpu", max_steps=1))
    assert from_validation == from_run, (from_validation, from_run)
    assert not list(ran.glob("*.h5"))


@pytest.mark.parametrize(
    ("build", "solver"),
    [
        (_curved_magnetized, Solver.HLLE),
        (_curved_magnetized, Solver.HLLD),
        (_curved_gas, Solver.HLLE),
        (_flat_magnetized, Solver.HLLC),
        (_flat_magnetized, Solver.HLLD),
    ],
)
def test_validation_accepts_what_the_run_takes_a_step_of(build, solver, tmp_path, capsys):
    validated, ran = tmp_path / "validated", tmp_path / "ran"
    runner.validate_problem(build(solver, validated))
    assert "validation passed" in capsys.readouterr().out
    assert not validated.exists()
    runner.run(build(solver, ran), compute_mode="cpu", max_steps=1)
    assert list(ran.glob("*.h5")) and not list(ran.glob("*crashed*"))


def test_validation_refuses_a_newtonian_gas_on_a_curved_spacetime_as_the_run_does(tmp_path):
    def problem(directory):
        p = _NewtonianOnSchwarzschild.from_cli(["--resolution", "16"])
        p.data_directory = str(directory) + "/"
        return p

    with pytest.raises(ValueError, match="requires a relativistic regime") as caught:
        runner.validate_problem(problem(tmp_path / "validated"))
    from_run = _refusal_of(lambda: runner.run(problem(tmp_path / "ran"), compute_mode="cpu", max_steps=1))
    assert str(caught.value) == from_run
    assert not (tmp_path / "validated").exists()


def test_validation_of_a_grid_of_1e12_cells_allocates_no_grid_and_writes_nothing(tmp_path, capsys):
    # 8e12 bytes for one field of this grid: validation returns because it holds no field
    p = FlatSrmhdMonopole.from_cli(["--nr", "1000000", "--npolar", "1000000"])
    p.solver = Solver.HLLC
    p.data_directory = str(tmp_path / "huge") + "/"
    runner.validate_problem(p)
    assert "validation passed" in capsys.readouterr().out
    assert not (tmp_path / "huge").exists()


def _cli(config, *flags, cwd):
    return run_reaped(
        [sys.executable, "-m", "simbi.cli", "run", str(ROOT / config), "--validate", *flags],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=cwd,
    )


def test_the_command_line_validation_refuses_the_curved_solver_and_accepts_its_controls(tmp_path):
    magnetized = "simbi_configs/examples/grmhd/gr_michel_magnetized.py"
    refused = _cli(magnetized, "--resolution", "16", "--solver", "hllc", cwd=tmp_path)
    # the reason ends a traceback wrapped to the terminal width: read it with its whitespace
    # collapsed
    text = " ".join((refused.stdout + refused.stderr).split())
    assert refused.returncode != 0, text
    assert "solver 'hllc' has no flux on the curved spacetime 'schwarzschild_ks'" in text, text
    assert "use solver = 'hlle' or 'hlld'" in text, text
    for solver in ("hlle", "hlld"):
        accepted = _cli(magnetized, "--resolution", "16", "--solver", solver, cwd=tmp_path)
        assert accepted.returncode == 0 and "validation passed" in accepted.stdout, accepted.stdout + accepted.stderr
    flat = _cli("simbi_configs/examples/srmhd/flat_srmhd_monopole.py", "--nr", "16", "--npolar", "8", "--solver", "hllc", cwd=tmp_path)
    assert flat.returncode == 0 and "validation passed" in flat.stdout, flat.stdout + flat.stderr
    # no command wrote a checkpoint or a run directory
    assert not list(tmp_path.rglob("*.h5")), list(tmp_path.rglob("*"))


def _polar_shell(precision, directory):
    p = NewtonianPolarShell3D.from_cli([])
    p.field_precision = precision
    p.data_directory = str(directory) + "/"
    return p


def _flat_box(precision, directory):
    p = NewtonianOrszagTang3D.from_cli([])
    p.resolution = (8, 8, 8)
    p.field_precision = precision
    p.data_directory = str(directory) + "/"
    return p


def _rz_jet(precision, directory):
    p = NewtonianJetRz.from_cli([])
    p.resolution = (16, 16, 1)
    p.field_precision = precision
    p.data_directory = str(directory) + "/"
    return p


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (_polar_shell, "field_precision = f32 with the spherical chart in 3 dimensions with the nmhd regime"),
        (_rz_jet, "field_precision = f32 with the cylindrical chart in 2 dimensions with the nmhd regime"),
    ],
)
def test_validation_refuses_single_precision_where_the_run_does(build, reason, tmp_path):
    validated, ran = tmp_path / "validated", tmp_path / "ran"
    with pytest.raises(ValueError) as caught:
        runner.validate_problem(build("f32", validated))
    from_validation = str(caught.value)
    assert from_validation.startswith(reason), from_validation
    assert "this combination runs in f64" in from_validation
    assert not validated.exists()
    from_run = _refusal_of(lambda: runner.run(build("f32", ran), compute_mode="cpu", max_steps=1))
    assert from_validation == from_run, (from_validation, from_run)
    assert not list(ran.glob("*.h5"))


@pytest.mark.parametrize(
    ("build", "precision"),
    [(_polar_shell, "f64"), (_polar_shell, None), (_rz_jet, "f64"), (_flat_box, "f32"), (_flat_box, "f64")],
)
def test_validation_accepts_the_precisions_the_run_takes_a_step_in(build, precision, tmp_path, capsys):
    validated, ran = tmp_path / "validated", tmp_path / "ran"
    runner.validate_problem(build(precision, validated))
    assert "validation passed" in capsys.readouterr().out
    assert not validated.exists()
    runner.run(build(precision, ran), compute_mode="cpu", max_steps=1)
    written = sorted(ran.glob("*final*.h5"))
    assert written and not list(ran.glob("*crashed*"))
    with h5py.File(written[-1], "r") as fh:
        assert fh["metadata"].attrs["field_precision"] == (precision or "f64")
        assert fh["level_0/conserved/den"].dtype == ("float32" if precision == "f32" else "float64")


def test_the_command_line_validation_refuses_single_precision_on_the_polar_shell(tmp_path):
    shell = "simbi_configs/examples/newtonian/nmhd_polar_shell_3d.py"
    refused = _cli(shell, "--field-precision", "f32", cwd=tmp_path)
    text = " ".join((refused.stdout + refused.stderr).split())
    assert refused.returncode != 0, text
    assert "field_precision = f32 with the spherical chart in 3 dimensions with the nmhd regime" in text, text
    assert "this combination runs in f64" in text, text
    accepted = _cli(shell, "--field-precision", "f64", cwd=tmp_path)
    assert accepted.returncode == 0 and "validation passed" in accepted.stdout, accepted.stdout + accepted.stderr
    box = _cli("simbi_configs/examples/newtonian/nmhd_orszag_tang_3d.py", "--field-precision", "f32", cwd=tmp_path)
    assert box.returncode == 0 and "validation passed" in box.stdout, box.stdout + box.stderr
    assert not list(tmp_path.rglob("*.h5")), list(tmp_path.rglob("*"))
