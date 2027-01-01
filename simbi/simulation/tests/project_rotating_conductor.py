# =============================================================================
# project_rotating_conductor.py
#
# march the rotating conductor through both polar axes.
# usage:
#  python -m pytest -m simulation simbi/simulation/tests/project_rotating_conductor.py
# =============================================================================
from pathlib import Path

import pytest

from simbi.simulation.tests.test_axis_boundary import check_polar_steps
from simbi_configs.science.projects import rotating_conductor as rotating


@pytest.mark.simulation
def test_a_polar_axis_run_accepts_two_production_steps(tmp_path: Path) -> None:
    check_polar_steps(rotating.rotatingConductor(zpd=8, data_directory=tmp_path), tmp_path)
