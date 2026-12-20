# =============================================================================
# test_kerr_metric.py
#
# the lapse, shift and spatial metric simbi.reader.frames builds for the kerr
# background, on its three charts, against the reference of kerr_reference.py
# (one cartesian four-metric pulled back through the jacobian of each chart)
# and against closed forms of the kerr geometry:
#   g_tt = -(1 - 2 M r / Sigma),  g_t_phi = -2 M a r sin^2(theta) / Sigma,
#   g^rr = Delta / Sigma,  sqrt(-det g) = Sigma sin(theta)
#   Sigma = r^2 + a^2 cos^2(theta),  Delta = r^2 - 2 M r + a^2
# on the spheroidal chart (r, theta, phi).
#
# covered: both signs of the spin, a mass other than one, zero spin (the
# schwarzschild forms), zero mass (the flat metric of each chart), the
# off-diagonal terms of the spatial metric and the azimuthal shift, the measure
# alpha sqrt(det gamma), the domain of the static observer (outside the
# ergosphere), the radius held at M / 2, and a control with the wrong spin.
# =============================================================================

import numpy as np
import pytest

from simbi.reader import frames
from simbi.reader.tests import kerr_reference as kerr

SYSTEMS = ("cartesian", "cylindrical", "spherical")
# (mass, spin): both signs, a mass other than one, a spin near the mass
HOLES = [(1.0, 0.5), (1.0, -0.5), (2.5, -0.9), (2.5, 2.2), (1.0, 0.0)]
# sums and products of a few terms of order one to one hundred
ROUNDING = 1e-12


def spheroidal_points(mass):
    """kerr-schild radii from 0.8 M (inside every horizon here) to 12 M, polar angles
    off the axis and off the equator, azimuths in all four quadrants."""
    r = mass * np.array([0.8, 1.3, 1.7, 1.9, 2.6, 4.0, 7.0, 12.0])
    theta = np.array([0.3, 0.9, 1.4, 1.9, 2.7])
    phi = np.array([0.4, 2.0, 3.7, 5.5])
    return np.meshgrid(r, theta, phi, indexing="ij")


def chart_points(system, mass, spin):
    """the coordinates of the same points in the chart `system`, with their
    spheroidal radius and polar angle."""
    r, theta, phi = spheroidal_points(mass)
    x, y, z = kerr.cartesian_point("spherical", (r, theta, phi), spin)
    if system == "cartesian":
        q = (x, y, z)
    elif system == "cylindrical":
        q = (np.hypot(x, y), np.arctan2(y, x), z)
    else:
        q = (r, theta, phi)
    return q, r, theta


def assembled(adm):
    """the four-metric (..., 4, 4) of a lapse, shift and spatial metric."""
    gamma = np.stack([np.stack(np.broadcast_arrays(*row), -1) for row in adm.gamma], -2)
    beta = np.stack(np.broadcast_arrays(*adm.beta), -1)
    beta_low = np.einsum("...ij,...j->...i", gamma, beta)
    g = np.zeros(gamma.shape[:-2] + (4, 4))
    g[..., 0, 0] = -adm.alpha**2 + np.einsum("...i,...i->...", beta, beta_low)
    g[..., 0, 1:] = g[..., 1:, 0] = beta_low
    g[..., 1:, 1:] = gamma
    return g, beta, gamma


def close(actual, expected, label, bound=ROUNDING):
    actual, expected = np.broadcast_arrays(np.asarray(actual), np.asarray(expected))
    error = float(np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))))
    assert error <= bound, (label, error)


def reader_metric(system, q, mass, spin, spacetime="kerr_ks"):
    return frames.adm_decomposition(spacetime, mass, q, system=system, spin=spin)


@pytest.mark.parametrize("mass, spin", HOLES)
def test_the_reference_satisfies_the_closed_forms_of_the_kerr_geometry(mass, spin):
    r, theta, phi = spheroidal_points(mass)
    x, y, z = kerr.cartesian_point("spherical", (r, theta, phi), spin)
    # the spheroidal radius is the kerr-schild radius of the point
    close(kerr.radius(x, y, z, spin), r, "radius")
    close((x * x + y * y) / (r * r + spin * spin) + z * z / (r * r), 1.0, "spheroid")
    # l is null on the flat metric: l_i l_i = 1
    close(np.sum(kerr.null_covector(x, y, z, spin) ** 2, -1), 1.0, "null")
    g = kerr.four_metric("spherical", (r, theta, phi), mass, spin)
    sigma = r * r + (spin * np.cos(theta)) ** 2
    delta = r * r - 2.0 * mass * r + spin * spin
    close(g[..., 0, 0], -(1.0 - 2.0 * mass * r / sigma), "g_tt")
    close(g[..., 0, 3], -2.0 * mass * spin * r * np.sin(theta) ** 2 / sigma, "g_t_phi")
    close(g[..., 0, 2], 0.0, "g_t_theta")
    close(np.linalg.inv(g)[..., 1, 1], delta / sigma, "g^rr", 1e-11)
    close(np.sqrt(-np.linalg.det(g)), sigma * np.sin(theta), "measure", 1e-11)


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("mass, spin", HOLES)
def test_lapse_shift_and_spatial_metric_equal_the_reference(system, mass, spin):
    q, r, theta = chart_points(system, mass, spin)
    adm = reader_metric(system, q, mass, spin)
    g, beta, gamma = assembled(adm)
    expected = kerr.four_metric(system, q, mass, spin)
    alpha_ref, beta_ref, gamma_ref = kerr.three_plus_one(expected)
    close(adm.alpha, alpha_ref, "alpha")
    close(beta, beta_ref, "beta")
    close(gamma, gamma_ref, "gamma")
    close(g, expected, "four-metric")
    # the reader's kerr-schild scalar and radius
    close(adm.h, 1.0 + expected[..., 0, 0], "2H")
    close(adm.f, -expected[..., 0, 0], "f")
    close(adm.radius, r, "radius")
    close(np.stack(np.broadcast_arrays(*adm.beta_low), -1), expected[..., 0, 1:], "beta_i")
    # alpha sqrt(det gamma) is the flat measure of the chart
    flat = {"cartesian": 1.0, "cylindrical": q[0], "spherical": (r * r + (spin * np.cos(theta)) ** 2) * np.sin(theta)}
    close(adm.alpha * np.sqrt(np.linalg.det(gamma)), flat[system], "measure", 1e-11)


@pytest.mark.parametrize("mass, spin", HOLES)
def test_the_spheroidal_chart_satisfies_the_closed_forms(mass, spin):
    q, r, theta = chart_points("spherical", mass, spin)
    g, _, _ = assembled(reader_metric("spherical", q, mass, spin))
    sigma = r * r + (spin * np.cos(theta)) ** 2
    close(g[..., 0, 0], -(1.0 - 2.0 * mass * r / sigma), "g_tt")
    close(g[..., 0, 3], -2.0 * mass * spin * r * np.sin(theta) ** 2 / sigma, "g_t_phi")
    close(np.linalg.inv(g)[..., 1, 1], (r * r - 2.0 * mass * r + spin * spin) / sigma, "g^rr", 1e-11)


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_spin_enters_through_off_diagonal_terms_of_its_sign(system, sign):
    mass, spin = 1.0, 0.7 * sign
    q, r, theta = chart_points(system, mass, spin)
    adm = reader_metric(system, q, mass, spin)
    if system == "spherical":
        # gamma_r_phi = -a sin^2(theta) (1 + 2 M r / Sigma), with the sign of -a
        assert np.all(adm.gamma[0][2] * sign < -0.05)
        assert np.array_equal(adm.gamma[0][2], adm.gamma[2][0])
        azimuthal = adm.beta_low[2]
    elif system == "cylindrical":
        # gamma_R_phi = 2H l_R l_phi and beta^phi = -alpha^2 2H a / (r^2 + a^2)
        assert np.all(adm.gamma[0][1] * sign < 0.0) and np.max(np.abs(adm.gamma[0][1])) > 0.05
        assert np.all(adm.beta[1] * sign < 0.0) and np.max(np.abs(adm.beta[1])) > 0.01
        azimuthal = adm.beta_low[1]
    else:
        # g_t_phi = x g_ty - y g_tx
        azimuthal = q[0] * adm.beta_low[1] - q[1] * adm.beta_low[0]
    # g_t_phi = -2 M a r sin^2(theta) / Sigma on every chart: the frame is dragged
    # along +phi for a > 0
    sigma = r * r + (spin * np.cos(theta)) ** 2
    close(azimuthal, -2.0 * mass * spin * r * np.sin(theta) ** 2 / sigma, "g_t_phi")
    assert np.all(azimuthal * sign < 0.0)


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_wrong_spin_is_told_apart(system):
    # the reference of spin a against the reader at -a and at 0, at the same chart
    # coordinates: the spatial metric departs by more than 0.05 somewhere
    mass, spin = 1.0, 0.5
    q, _, _ = chart_points(system, mass, spin)
    _, _, gamma_ref = kerr.three_plus_one(kerr.four_metric(system, q, mass, spin))
    for wrong in (-spin, 0.0):
        _, _, gamma = assembled(reader_metric(system, q, mass, wrong))
        assert float(np.max(np.abs(gamma - gamma_ref))) > 0.05, (system, wrong)
    _, _, gamma = assembled(reader_metric(system, q, mass, spin))
    close(gamma, gamma_ref, "gamma")


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("mass", [1.0, 2.5])
def test_zero_spin_is_the_schwarzschild_metric(system, mass):
    q, _, _ = chart_points(system, mass, 0.0)
    kerr_adm = reader_metric(system, q, mass, 0.0)
    schwarzschild = reader_metric(system, q, mass, 0.0, spacetime="schwarzschild_ks")
    # a spin handed to the schwarzschild background is ignored
    ignored = reader_metric(system, q, mass, 0.6, spacetime="schwarzschild_ks")
    for adm in (kerr_adm, ignored):
        assert np.array_equal(adm.alpha, schwarzschild.alpha)
        for ii in range(3):
            assert np.array_equal(adm.beta[ii], schwarzschild.beta[ii])
            for jj in range(3):
                assert np.array_equal(adm.gamma[ii][jj], schwarzschild.gamma[ii][jj])
    # the schwarzschild closed form of the radial pieces: H = 2M / r
    x, y, z = kerr.cartesian_point(system, q, 0.0)
    r = np.sqrt(x * x + y * y + z * z)
    close(kerr_adm.h, 2.0 * mass / r, "H")
    close(kerr_adm.alpha, 1.0 / np.sqrt(1.0 + 2.0 * mass / r), "alpha")


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("spin", [0.0, 0.5, -0.9])
def test_zero_mass_is_the_flat_metric_of_the_chart(system, spin):
    # flat space in the coordinates of the chart: gamma = J^T J for the jacobian J of
    # the map to (x, y, z), unit lapse and zero shift. the spheroidal chart of a
    # nonzero spin keeps gamma_r_phi = -a sin^2(theta)
    q, _, theta = chart_points(system, 1.0, spin)
    adm = reader_metric(system, q, 0.0, spin)
    _, beta, gamma = assembled(adm)
    jac = kerr.jacobian(system, q, spin)
    close(gamma, np.einsum("...ki,...kj->...ij", jac, jac), "gamma")
    assert np.array_equal(adm.alpha, np.ones_like(adm.alpha))
    assert not np.any(beta)
    assert not np.any(adm.h)
    if system == "spherical" and spin != 0.0:
        close(adm.gamma[0][2], -spin * np.sin(theta) ** 2, "gamma_r_phi")


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("mass, spin", [(1.0, 0.9), (1.0, -0.5), (2.5, 2.2)])
def test_a_static_observer_exists_outside_the_ergosphere(system, mass, spin):
    q, r, theta = chart_points(system, mass, spin)
    adm = reader_metric(system, q, mass, spin)
    limit = kerr.ergosphere_radius(mass, spin, theta)
    outside = r > limit
    # the points straddle the static limit and the horizon, and stay off both
    assert np.min(np.abs(r / limit - 1.0)) > 1e-3
    inside_ergosphere = (~outside) & (r > kerr.horizon_radius(mass, spin))
    assert outside.any() and inside_ergosphere.any() and (r < kerr.horizon_radius(mass, spin)).any()
    assert np.array_equal(adm.f > 0.0, outside)

    # a slow fluid: W_static = -u_t / sqrt(-g_tt) from the reference four-metric
    g = kerr.four_metric(system, q, mass, spin)
    alpha, beta, gamma = kerr.three_plus_one(g)
    scale = {"cartesian": (1.0, 1.0, 1.0), "cylindrical": (1.0, 1.0 / q[0], 1.0), "spherical": (1.0, 1.0 / r, 1.0 / (r * np.sin(theta)))}[system]
    velocity = [0.05 * scale[0] + 0.0 * r, -0.03 * scale[1] + 0.0 * r, 0.04 * scale[2] + 0.0 * r]
    v = np.stack(velocity, -1)
    lorentz = 1.0 / np.sqrt(1.0 - np.einsum("...i,...ij,...j->...", v, gamma, v))
    u = np.concatenate([(lorentz / alpha)[..., None], lorentz[..., None] * (v - beta / alpha[..., None])], -1)
    close(np.einsum("...m,...mn,...n->...", u, g, u), -1.0, "norm", 1e-10)
    u_t = np.einsum("...m,...m->...", g[..., 0, :], u)
    ut, ui = frames.four_velocity_from_valencia(velocity, adm)
    static = frames.static_lorentz(ut, ui, adm)
    assert np.all(np.isnan(static[~outside]))
    close(static[outside], -u_t[outside] / np.sqrt(-g[..., 0, 0][outside]), "W_static", 1e-10)
    assert np.all(static[outside] >= 1.0)


def test_the_radius_is_held_at_half_the_mass_as_the_run_holds_it():
    # the cartesian chart and the cylindrical kerr chart evaluate their metric at
    # r >= M / 2; the cylindrical schwarzschild chart and the spherical charts read
    # the coordinate radius
    mass = 2.0
    near = np.array([0.05, 0.3, 0.9, 1.5])
    zero = np.zeros_like(near)
    cartesian = reader_metric("cartesian", (near, zero, zero), mass, 0.0, spacetime="schwarzschild_ks")
    assert np.array_equal(cartesian.radius, np.maximum(near, 0.5 * mass))
    cylindrical_kerr = reader_metric("cylindrical", (near, zero, zero), mass, 0.0)
    assert np.array_equal(cylindrical_kerr.radius, np.maximum(near, 0.5 * mass))
    cylindrical = reader_metric("cylindrical", (near, zero, zero), mass, 0.0, spacetime="schwarzschild_ks")
    assert np.array_equal(cylindrical.radius, near)
    assert np.all(np.isfinite(cartesian.alpha)) and np.all(np.isfinite(cylindrical_kerr.alpha))

