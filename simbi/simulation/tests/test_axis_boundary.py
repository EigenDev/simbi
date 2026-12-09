# =============================================================================
# test_axis_boundary.py
#
# the axis boundary condition on the python side: the enum member parses from the
# cli and from checkpoint metadata, and a problem carrying it serializes the tag
# the backend reads. on the low radial face of a spherical grid at r = 0 the tag
# is the continuation through the origin, admitted where the grid holds the
# antipodal cell and refused by name elsewhere.
# =============================================================================
from pathlib import Path

import pytest

from simbi.simulation import runner
from simbi.types.input import BoundaryCondition
from simbi_configs.examples.grhd.gr_bondi_ks import GrBondiKS


def test_axis_parses_from_its_tag():
    assert BoundaryCondition("axis") is BoundaryCondition.AXIS
    assert BoundaryCondition.AXIS.value == "axis"


def test_axis_parses_from_the_cli():
    problem = GrBondiKS.from_cli(["--boundary-conditions", "outflow,outflow,axis,reflecting"])
    assert list(problem.boundary_conditions) == [
        BoundaryCondition.OUTFLOW,
        BoundaryCondition.OUTFLOW,
        BoundaryCondition.AXIS,
        BoundaryCondition.REFLECTING,
    ]


@pytest.mark.simulation
def test_a_polar_axis_run_accepts_two_production_steps(tmp_path: Path) -> None:
    # the science suite's rotating conductor grids the full sphere with the axis on both
    # theta faces; two production steps through the backend prove the tag is admitted at the
    # pole and refused nowhere along the way.
    rotating = pytest.importorskip("simbi_configs.science.projects.rotating_conductor")
    problem = rotating.rotatingConductor(zpd=8, data_directory=tmp_path / "axis")
    assert [b.value for b in problem.boundary_conditions][2:] == ["axis", "axis"]
    result = runner.run(problem, compute_mode="cpu", validate=True, max_steps=2)
    assert result.diagnostics.guards.troubled_cells.total == 0
    assert len(list((tmp_path / "axis").glob("*final*.h5"))) == 1


@pytest.mark.simulation
def test_an_axis_face_off_the_pole_is_refused(tmp_path: Path) -> None:
    # the placement rule runs before dispatch: a cartesian chart has no axis.
    from simbi_configs.examples.newtonian.quirk import Quirk

    problem = Quirk(
        resolution=(24, 8),
        boundary_conditions=[
            BoundaryCondition.REFLECTING,
            BoundaryCondition.OUTFLOW,
            BoundaryCondition.AXIS,
            BoundaryCondition.REFLECTING,
        ],
        data_directory=tmp_path / "refused",
    )
    with pytest.raises(Exception, match="cartesian chart has no coordinate axis"):
        runner.run(problem, compute_mode="cpu", validate=True, max_steps=1)


ORIGIN = [
    BoundaryCondition.AXIS,
    BoundaryCondition.OUTFLOW,
    BoundaryCondition.AXIS,
    BoundaryCondition.AXIS,
    BoundaryCondition.PERIODIC,
    BoundaryCondition.PERIODIC,
]


def _ball(tmp_path: Path, **overrides):
    import math

    from simbi_configs.examples.newtonian.spherical_pulse_3d import SphericalPulse3D

    settings = dict(
        resolution=(8, 8, 8),
        bounds=[(0.0, 2.0), (0.0, math.pi), (0.0, 2.0 * math.pi)],
        boundary_conditions=ORIGIN,
        data_directory=tmp_path / "ball",
    )
    settings.update(overrides)
    return SphericalPulse3D(**settings)


@pytest.mark.simulation
def test_an_axis_face_at_the_spherical_origin_accepts_two_production_steps(tmp_path: Path) -> None:
    result = runner.run(_ball(tmp_path), compute_mode="cpu", validate=True, max_steps=2)
    assert result.diagnostics.guards.troubled_cells.total == 0
    assert len(list((tmp_path / "ball").glob("*final*.h5"))) == 1


@pytest.mark.simulation
def test_an_axis_face_at_the_origin_of_a_hemisphere_is_refused(tmp_path: Path) -> None:
    import math

    # the cell at pi - theta lies outside a hemisphere
    walls = [*ORIGIN[:3], BoundaryCondition.REFLECTING, *ORIGIN[4:]]
    problem = _ball(tmp_path, bounds=[(0.0, 2.0), (0.0, 0.5 * math.pi), (0.0, 2.0 * math.pi)], boundary_conditions=walls)
    with pytest.raises(Exception, match="symmetric about the equator"):
        runner.run(problem, compute_mode="cpu", validate=True, max_steps=1)


@pytest.mark.simulation
def test_an_axis_face_on_an_inner_radius_is_refused(tmp_path: Path) -> None:
    import math

    problem = _ball(tmp_path, bounds=[(0.5, 2.0), (0.0, math.pi), (0.0, 2.0 * math.pi)])
    with pytest.raises(Exception, match="low face of axis 0 is declared an axis at coordinate 0.5"):
        runner.run(problem, compute_mode="cpu", validate=True, max_steps=1)


@pytest.mark.simulation
def test_a_magnetized_gas_on_a_spherical_grid_from_the_origin_is_refused(tmp_path: Path) -> None:
    import math

    from simbi_configs.examples.newtonian.nmhd_polar_shell_3d import NewtonianPolarShell3D

    problem = NewtonianPolarShell3D(
        resolution=(8, 8, 8),
        bounds=[(0.0, 2.0), (0.0, math.pi), (0.0, 2.0 * math.pi)],
        data_directory=tmp_path / "magnetized",
    )
    with pytest.raises(Exception, match="the field of the first radial shell holds an error that stays level under refinement"):
        runner.run(problem, compute_mode="cpu", validate=True, max_steps=1)
