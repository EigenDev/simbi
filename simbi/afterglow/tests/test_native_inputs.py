# =============================================================================
# test_native_inputs.py
#
# optional parameters and stored packet columns at the Python boundary.
# usage:
#   pytest simbi/afterglow/tests/test_native_inputs.py
# =============================================================================
from pathlib import Path

import h5py
import numpy as np
import pytest


def _image(**changes):
    from simbi.libs import cpu_ext

    conditions = dict(dt=1.0, current_time=1.0, adiabatic_index=4 / 3, p=2.5, eps_e=0.1, eps_b=0.01)
    scales = dict(time=1.0, pre=1.0, rho=1.0, velocity=1.0, length=1.0)
    fields = dict(rho=[1.0, 1.0], pre=[0.1, 0.1], gamma_beta=[1.0, 1.0])
    mesh = dict(x1=[1.0, 2.0])
    for key, value in changes.items():
        if key in {"x2", "x3", "data_dim"}:
            mesh[key] = value
        elif key.startswith("v"):
            fields[key] = value
        else:
            conditions[key] = value
    return cpu_ext.skymap_deposit(
        conditions, scales, fields, mesh, [1.0, 0.0, 0.0], 1.0, 0.1, 1e9, 0.0, 4.0, n_pix=4
    )


def test_omitted_parameters_take_the_defaults():
    defaults = _image(z=0.0, theta_obs=0.0, d_L=1e28, nus=[], data_dim=1, x2=[np.pi / 2])
    assert _image() == defaults


@pytest.mark.parametrize("key", ["theta_obs", "z", "d_L", "nus", "x2", "x3", "data_dim", "v1", "v2", "v3"])
def test_explicit_malformed_input_names_the_parameter(key):
    with pytest.raises(ValueError, match=key):
        _image(**{key: "malformed"})


def test_velocity_components_require_the_radial_velocity():
    with pytest.raises(ValueError, match="v1"):
        _image(v2=[0.1, 0.2])


@pytest.fixture
def catalog(tmp_path: Path) -> str:
    path = tmp_path / "packets.h5"
    with h5py.File(path, "w") as file:
        for name in (
            "t_emission", "x", "y", "z", "energy", "px", "py", "pz", "stokes_I", "stokes_Q",
            "stokes_U", "stokes_V", "doppler_factor", "optical_depth", "lorentz_factor",
        ):
            file[name] = [1.0, 2.0]
    return str(path)


def test_older_packet_catalog_without_optional_columns(catalog):
    from simbi.libs import cpu_ext

    assert len(cpu_ext.read_photon_events(catalog)) == 2
    assert len(cpu_ext.read_photon_events_chunk(catalog, 1, 4)) == 1
    assert len(cpu_ext.read_photon_events_chunk(catalog, 2, 1)) == 0


@pytest.mark.parametrize("chunk", [False, True])
@pytest.mark.parametrize("column,values", [
    ("x", [1.0]), ("frequencies", [1, 2]), ("cell_id", [0.1, 0.2]),
    ("n_scatter", np.array([1, 2**32], dtype=np.uint64)),
    ("absorbed", [0.0, 1.0]), ("beta_x", [0.1, 0.2]),
])
def test_bad_packet_columns_raise_named_errors(catalog, chunk, column, values):
    from simbi.libs import cpu_ext

    with h5py.File(catalog, "r+") as file:
        if column in file:
            del file[column]
        file[column] = values
    with pytest.raises(ValueError, match=column):
        if chunk:
            cpu_ext.read_photon_events_chunk(catalog, 0, 2)
        else:
            cpu_ext.read_photon_events(catalog)
