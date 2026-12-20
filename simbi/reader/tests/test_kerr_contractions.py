# =============================================================================
# test_kerr_contractions.py
#
# the derived quantities that contract a stored velocity or magnetic vector,
# on checkpoints of the kerr background, on the five layouts a kerr run
# stores:
#   gas             cartesian (x, y, z), cylindrical (R, phi, z),
#                   spherical (r, theta) with three velocity components
#   magnetized gas  cartesian (x, y, z), spherical (r, theta)
#
# the expected values contract the stored components, through einsum, with the
# spatial metric of kerr_reference.py: the cartesian kerr-schild four-metric
# pulled back to the chart, evaluated where the run evaluates its metric (the
# volume centroid of a cell for the magnetized gas, the midpoint for the gas).
#
# covered: both signs of the spin and a mass other than one, a file of spin
# zero against the same file on the schwarzschild background, a file of mass
# zero against the flat metric of the chart, a control that reads the state
# with the wrong spin, the off-diagonal terms of the metric, and the static
# mach number with its domain outside the ergosphere.
# =============================================================================

import numpy as np
import pytest

from simbi.reader.computation import FieldComputationError
from simbi.reader.tests import kerr_reference as kerr
from simbi.reader.tests.analytic_checkpoint import write_state
from simbi.reader.tests.test_curved_contractions import (
    GAMMA,
    close,
    contract,
    moving_state,
    reference,
    simdata,
)

CASES = {
    "cartesian (x, y, z) rmhd": dict(
        system="cartesian", coord_system="cartesian", plane=None, regime="rmhd",
        bounds=[(3.0, 6.0), (-2.0, 3.0), (1.0, 4.0)], cells=(5, 4, 3), axes=(0, 1, 2), velocity_slots=(0, 1, 2),
    ),
    "cartesian (x, y, z) rhd": dict(
        system="cartesian", coord_system="cartesian", plane=None, regime="rhd",
        bounds=[(3.0, 6.0), (-2.0, 3.0), (1.0, 4.0)], cells=(5, 4, 3), axes=(0, 1, 2), velocity_slots=(0, 1, 2),
    ),
    "cylindrical (R, phi, z) rhd": dict(
        system="cylindrical", coord_system="cylindrical", plane=None, regime="rhd",
        bounds=[(4.0, 10.0), (0.0, 2.0 * np.pi), (-3.0, 3.0)], cells=(6, 4, 5), axes=(0, 1, 2), velocity_slots=(0, 1, 2),
    ),
    "spherical (r, theta) rmhd": dict(
        system="spherical", coord_system="spherical", plane=None, regime="rmhd",
        bounds=[(3.0, 9.0), (0.5, 2.4)], cells=(7, 5), axes=(0, 1), velocity_slots=(0, 1, 2),
    ),
    "spherical (r, theta) rhd": dict(
        system="spherical", coord_system="spherical", plane=None, regime="rhd",
        bounds=[(3.0, 9.0), (0.5, 2.4)], cells=(7, 5), axes=(0, 1), velocity_slots=(0, 1, 2),
    ),
}
# (mass, spin)
HOLES = [(1.0, 0.5), (1.0, -0.9), (2.5, 1.5), (2.5, -2.2)]


def kerr_metric(case, q, mass, spin):
    """gamma_ij (..., 3, 3) of the reference at the sample points of the case."""
    return kerr.three_plus_one(kerr.four_metric(case["system"], q, mass, spin))[2]


def kerr_file(tmp_path, case, fields, mass, spin, spacetime="kerr_ks"):
    return write_state(
        tmp_path, case["regime"], case["coord_system"], case["bounds"], case["cells"], fields,
        cyl_plane=case["plane"], spacetime=spacetime, mass=mass, spin=spin if spacetime == "kerr_ks" else None, gamma=GAMMA,
    )


@pytest.mark.parametrize("label", sorted(CASES))
@pytest.mark.parametrize("mass, spin", HOLES)
def test_moving_state_on_the_kerr_background(tmp_path, label, mass, spin):
    case = CASES[label]
    fields, velocity, field, q = moving_state(case)
    sim = simdata(kerr_file(tmp_path, case, fields, mass, spin))
    assert sim.metadata.spacetime == "kerr_ks" and sim.metadata.kerr_spin == spin
    gamma = kerr_metric(case, q, mass, spin)
    expected = reference(case, fields, velocity, field, gamma)
    assert {"W", "v", "energy", "m1", "m2", "m3"} <= set(expected)
    for name, values in expected.items():
        assert sim.derived_refusal(name) is None, name
        close(sim.get_field(name), values, name)
        assert np.array_equal(sim[name], sim.get_field(name)), name
    # the off-diagonal part of the metric enters v.v by more than 1e-3 of its size
    diagonal = sum(gamma[..., ii, ii] * velocity[ii] ** 2 for ii in range(3))
    assert np.max(np.abs(diagonal / expected["v"] ** 2 - 1.0)) > 1e-3, label
    # control: the same state read with the opposite spin and with no spin departs
    # from the reader by more than 1e-4 of the azimuthal momentum
    azimuthal = {"cartesian": "m2", "cylindrical": "m2", "spherical": "m3"}[case["system"]]
    stored = sim.get_field(azimuthal)
    for wrong in (-spin, 0.0):
        other = reference(case, fields, velocity, field, kerr_metric(case, q, mass, wrong))[azimuthal]
        assert np.max(np.abs(other - stored)) > 1e-4 * np.max(np.abs(stored)), (label, wrong)


@pytest.mark.parametrize("label", sorted(CASES))
def test_the_recorded_spin_is_the_spin_of_the_metric(tmp_path, label):
    # two files that differ in the recorded spin alone give different values, each the
    # reference of its own spin
    case = CASES[label]
    fields, velocity, field, q = moving_state(case)
    readings = {}
    for spin in (0.6, -0.6):
        directory = tmp_path / f"spin{spin}"
        directory.mkdir()
        sim = simdata(kerr_file(directory, case, fields, 1.0, spin))
        readings[spin] = {name: sim.get_field(name) for name in ("W", "energy", "m1", "m2", "m3")}
        expected = reference(case, fields, velocity, field, kerr_metric(case, q, 1.0, spin))
        for name, values in readings[spin].items():
            close(values, expected[name], name)
    assert np.max(np.abs(readings[0.6]["W"] / readings[-0.6]["W"] - 1.0)) > 1e-4, label


@pytest.mark.parametrize("label", sorted(CASES))
def test_a_kerr_file_of_zero_spin_reads_as_the_schwarzschild_file(tmp_path, label):
    case = CASES[label]
    fields, _, _, _ = moving_state(case)
    readings = []
    for spacetime in ("kerr_ks", "schwarzschild_ks"):
        directory = tmp_path / spacetime
        directory.mkdir()
        sim = simdata(kerr_file(directory, case, fields, 1.0, 0.0, spacetime))
        names = ["W", "v", "u", "mach", "mach_static", "energy", "ptot", "m1", "m2", "m3"]
        names += ["pmag", "emag", "sigma"] if case["regime"] == "rmhd" else []
        readings.append({name: sim.get_field(name) for name in names})
    for name, values in readings[0].items():
        assert np.all(np.isfinite(values)), name
        assert np.array_equal(values, readings[1][name]), name


@pytest.mark.parametrize("label", sorted(CASES))
def test_a_kerr_file_of_zero_mass_reads_the_flat_metric_of_its_chart(tmp_path, label):
    # zero mass is flat space in the coordinates of the chart: gamma = J^T J for the
    # jacobian J of the map to (x, y, z). a kerr file records |a| <= M, so its spin is
    # zero too
    spin = 0.0
    case = CASES[label]
    fields, velocity, field, q = moving_state(case)
    sim = simdata(kerr_file(tmp_path, case, fields, 0.0, spin))
    jac = kerr.jacobian(case["system"], q, spin)
    expected = reference(case, fields, velocity, field, np.einsum("...ki,...kj->...ij", jac, jac))
    for name, values in expected.items():
        close(sim.get_field(name), values, name)
    # the normal observer of flat space is the static one
    close(sim.get_field("mach_static"), expected["mach"], "mach_static")


@pytest.mark.parametrize("regime", ["rhd", "rmhd"])
@pytest.mark.parametrize("spin", [0.9, -0.9])
def test_static_mach_number_exists_outside_the_ergosphere(tmp_path, regime, spin):
    # W_static = -u_t / sqrt(-g_tt) with u = W (n + v) and the reference four-metric;
    # the grid runs from inside the horizon, r_+ = 1.44, through the ergosphere, which
    # reaches r = 2 on the equator, to r = 6
    mass = 1.0
    case = dict(CASES[f"spherical (r, theta) {regime}"], bounds=[(1.3, 6.0), (0.5, 2.4)], cells=(24, 7))
    fields, velocity, field, q = moving_state(case)
    # a slow state: timelike at every cell, inside the horizon too
    for nth in range(3):
        velocity[nth] = 0.2 * velocity[nth]
        fields[f"v{nth + 1}"] = velocity[nth]
    sim = simdata(kerr_file(tmp_path, case, fields, mass, spin))
    r, theta, _ = np.broadcast_arrays(*q)
    r, theta = np.broadcast_to(r, velocity[0].shape), np.broadcast_to(theta, velocity[0].shape)
    limit = kerr.ergosphere_radius(mass, spin, theta)
    outside = r > limit
    inside_ergosphere = (~outside) & (r > kerr.horizon_radius(mass, spin))
    assert outside.sum() > 50 and inside_ergosphere.sum() > 5 and (r < kerr.horizon_radius(mass, spin)).any()
    assert np.min(np.abs(r / limit - 1.0)) > 1e-3

    g = np.broadcast_to(kerr.four_metric("spherical", q, mass, spin), r.shape + (4, 4))
    alpha, beta, gamma = kerr.three_plus_one(g)
    v = np.stack(velocity, -1)
    lorentz = 1.0 / np.sqrt(1.0 - contract(gamma, velocity, velocity))
    u = np.concatenate([(lorentz / alpha)[..., None], lorentz[..., None] * (v - beta / alpha[..., None])], -1)
    assert np.max(np.abs(np.einsum("...m,...mn,...n->...", u, g, u) + 1.0)) < 1e-11
    u_t = np.einsum("...m,...m->...", g[..., 0, :], u)
    w_static = -u_t[outside] / np.sqrt(-g[..., 0, 0][outside])
    enthalpy = 1.0 + GAMMA / (GAMMA - 1.0) * fields["p"] / fields["rho"]
    sound = np.sqrt(GAMMA * fields["p"] / fields["rho"] / enthalpy)
    mach = sim.get_field("mach_static")
    assert np.all(np.isnan(mach[~outside]))
    close(mach[outside], np.sqrt(1.0 - 1.0 / w_static**2) / sound[outside], "mach_static")
    # the normal observer exists on the whole grid, inside the horizon too
    assert np.all(np.isfinite(sim.get_field("mach")))


def test_four_vector_components_stay_refused_on_the_kerr_background(tmp_path):
    case = CASES["cartesian (x, y, z) rmhd"]
    fields, _, _, _ = moving_state(case)
    sim = simdata(kerr_file(tmp_path, case, fields, 1.0, 0.5))
    for name in ("u1", "u2", "u3", "bmu1", "bmu2", "bmu3"):
        reason = rf"'{name}' is defined on a flat background.*kerr_ks.*shift term"
        with pytest.raises(FieldComputationError, match=reason):
            sim.get_field(name)
    assert np.array_equal(sim.get_field("b2_mean"), fields["b2"])
