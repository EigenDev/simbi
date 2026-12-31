# =============================================================================
# test_poynting_request.py
#
# check the energy-flux request at the CLI and simulation validation boundary.
#
# usage:
#   python -m pytest simbi/simulation/tests/test_poynting_request.py
# =============================================================================
from types import SimpleNamespace

import pytest

from simbi.simulation import checkpoint, runner
from simbi_configs.examples.srmhd.magnetic_blast import MagneticBomb


def test_an_older_backend_cannot_drop_the_energy_contract():
    old = SimpleNamespace(FEATURES=["eos", "reconstruction", "ppm_flatten", "poynting_energy_flux"])
    with pytest.raises(RuntimeError, match="ct_energy_transport"):
        runner._require_backend_features(MagneticBomb(), old)


def test_cli_and_python_leave_energy_selection_to_the_method():
    for problem in (MagneticBomb(), MagneticBomb.from_cli([])):
        assert "poynting_energy_flux" not in runner.to_execution_dict(problem)


def test_validation_resolves_the_saved_energy_choice_before_the_backend_check(tmp_path, monkeypatch):
    path = tmp_path / "restart.h5"
    path.touch()
    problem = MagneticBomb(checkpoint_file=path, resolution=(16, 16))

    def saved_choice(request, file):
        assert file == path
        return request

    old = SimpleNamespace(FEATURES=["eos", "reconstruction", "ppm_flatten"])
    old.validate_simulation = lambda **kwargs: None
    monkeypatch.setattr(checkpoint, "merge_with_checkpoint", saved_choice)
    monkeypatch.setattr(runner, "_load_backend", lambda mode: old)
    with pytest.raises(RuntimeError, match="ct_energy_transport"):
        runner.validate_problem(problem)


def test_an_older_energy_backend_cannot_drop_the_coupled_predictor():
    old = SimpleNamespace(FEATURES=["ct_energy_transport"])
    runner._require_backend_features(MagneticBomb(), old)
    problem = MagneticBomb.from_cli(["--timestepping", "rk3", "--coupled-rk3"])
    assert runner.to_execution_dict(problem)["coupled_rk3"] is True
    with pytest.raises(RuntimeError, match="coupled_rk3"):
        runner._require_backend_features(problem, old)


def test_periodic_shorthand_selects_all_faces_on_a_list_typed_plane():
    problem = MagneticBomb.from_cli([
        "--coupled-rk3", "--timestepping", "rk3", "--boundary-conditions", "periodic",
    ])
    request = runner.to_execution_dict(problem)
    assert request["coupled_rk3"] is True
    assert list(request["boundary_conditions"]) == ["periodic"] * 4
