# =============================================================================
# test_curved_contractions.py
#
# the derived quantities that contract a stored velocity or magnetic vector,
# on the schwarzschild background in ingoing kerr-schild coordinates and on
# flat controls, against closed forms.
#
# stored conventions under test:
# - on a curved background v1, v2, v3 and b1, b2, b3 are the contravariant
#   components of the valencia velocity and of the field of the normal
#   observer, in the coordinate basis (x, y, z), (R, phi, z), (r, theta, phi)
# - on a flat background they are orthonormal components
# - a curved run evaluates its metric at the volume centroid of a cell for the
#   magnetized gas and at the midpoint for the gas
#
# the reference is independent of the reader: the full spatial metric of each
# chart written out component by component,
#   cartesian    gamma_ij = delta_ij + H x_i x_j / r^2
#   cylindrical  gamma_RR = 1 + H R^2/r^2, gamma_Rz = H R z/r^2,
#                gamma_zz = 1 + H z^2/r^2, gamma_phiphi = R^2
#   spherical    diag(1 + H, r^2, r^2 sin^2(theta))
# with H = 2M/r, contracted through einsum.
#
# states: a toroidal field in gas at rest, and gas moving along every stored
# component through a field with every component, with values that vary over
# the grid. the cylindrical and cartesian metrics carry off-diagonal terms.
# =============================================================================

import re

import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import FieldComputationError
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state

MASS = 1.0
GAMMA = 4.0 / 3.0
# sums of a few products of order one
ROUNDING = 2e-13


def simdata(path):
    return SimData(read_checkpoint(str(path)).unwrap())


def close(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    scale = max(1.0, float(np.max(np.abs(expected))))
    error = float(np.max(np.abs(actual - expected)))
    assert error <= ROUNDING * scale, (label, error)


def spatial_metric(system, q, mass):
    """gamma_ij as an array (..., 3, 3) at the coordinates q, and H = 2M/r."""
    q = np.broadcast_arrays(*q)
    gamma = np.zeros(q[0].shape + (3, 3))
    if system == "cartesian":
        r = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        h = 2.0 * mass / r
        for ii in range(3):
            for jj in range(3):
                gamma[..., ii, jj] = (1.0 if ii == jj else 0.0) + h * q[ii] * q[jj] / r**2
    elif system == "cylindrical":
        big_r, _, z = q
        r = np.sqrt(big_r**2 + z**2)
        h = 2.0 * mass / r
        gamma[..., 0, 0] = 1.0 + h * big_r**2 / r**2
        gamma[..., 0, 2] = gamma[..., 2, 0] = h * big_r * z / r**2
        gamma[..., 2, 2] = 1.0 + h * z**2 / r**2
        gamma[..., 1, 1] = big_r**2
    else:
        r, theta, _ = q
        h = 2.0 * mass / r
        gamma[..., 0, 0] = 1.0 + h
        gamma[..., 1, 1] = r**2
        gamma[..., 2, 2] = (r * np.sin(theta)) ** 2
    return gamma, h


def contract(gamma, a, b):
    return np.einsum("...i,...ij,...j->...", np.stack(np.broadcast_arrays(*a), -1), gamma, np.stack(np.broadcast_arrays(*b), -1))


def volume_centroid(system, coordinate, edges):
    """the mean of a coordinate over each cell under the volume measure, by quadrature."""
    weight = {
        ("cylindrical", 0): lambda q: q,
        ("spherical", 0): lambda q: q**2,
        ("spherical", 1): np.sin,
    }.get((system, coordinate), lambda q: np.ones_like(q))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        nodes, weights = np.polynomial.legendre.leggauss(12)
        q = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        out.append(np.sum(weights * weight(q) * q) / np.sum(weights * weight(q)))
    return np.array(out)


# each case: the chart, the grid, the regime, how many velocity components are stored
# and the coordinate of each, and the coordinate the stored grid axes run along
CASES = {
    "cylindrical (R, z) rmhd": dict(
        system="cylindrical", coord_system="cylindrical", plane="rz", regime="rmhd",
        bounds=[(4.0, 10.0), (-3.0, 3.0)], cells=(7, 5), axes=(0, 2), velocity_slots=(0, 1, 2),
    ),
    "cylindrical (R, z) rhd": dict(
        system="cylindrical", coord_system="cylindrical", plane="rz", regime="rhd",
        bounds=[(4.0, 10.0), (-3.0, 3.0)], cells=(7, 5), axes=(0, 2), velocity_slots=(0, 1, 2),
    ),
    "cylindrical (R, phi) rhd": dict(
        system="cylindrical", coord_system="cylindrical", plane="rphi", regime="rhd",
        bounds=[(4.0, 10.0), (0.0, 2.0)], cells=(7, 5), axes=(0, 1), velocity_slots=(0, 1),
    ),
    "cartesian (x, y, z) rmhd": dict(
        system="cartesian", coord_system="cartesian", plane=None, regime="rmhd",
        bounds=[(3.0, 6.0), (-2.0, 3.0), (1.0, 4.0)], cells=(5, 4, 3), axes=(0, 1, 2), velocity_slots=(0, 1, 2),
    ),
    "spherical r rmhd": dict(
        system="spherical", coord_system="spherical", plane=None, regime="rmhd",
        bounds=[(3.0, 9.0)], cells=(9,), axes=(0,), velocity_slots=(0, 1, 2),
    ),
    "spherical (r, theta) rhd": dict(
        system="spherical", coord_system="spherical", plane=None, regime="rhd",
        bounds=[(3.0, 9.0), (0.5, 2.4)], cells=(7, 5), axes=(0, 1), velocity_slots=(0, 1),
    ),
}

UNGRIDDED = {"cartesian": (0.0, 0.0, 0.0), "cylindrical": (0.0, 0.0, 0.0), "spherical": (0.0, 0.5 * np.pi, 0.0)}


def sample_points(case, mass):
    """the three coordinates at which the run of this case evaluates its metric, shaped
    to broadcast against the stored cell arrays."""
    edges, mid = grid(case["bounds"], case["cells"])
    ndim = len(case["cells"])
    q = []
    for coordinate in range(3):
        if coordinate not in case["axes"]:
            q.append(np.full((1,) * ndim, UNGRIDDED[case["system"]][coordinate]))
            continue
        grid_axis = case["axes"].index(coordinate)
        values = volume_centroid(case["system"], coordinate, edges[grid_axis]) if case["regime"] == "rmhd" else mid[grid_axis]
        shape = [1] * ndim
        shape[ndim - 1 - grid_axis] = -1
        q.append(values.reshape(shape))
    return q


def varying(shape, base, seed):
    """values near `base` that differ in every cell."""
    return base * (1.0 + 0.2 * np.random.default_rng(seed).random(shape))


def moving_state(case):
    shape = case["cells"][::-1]
    q = sample_points(case, MASS)
    # the factor that turns a physical size into a contravariant coordinate component
    if case["system"] == "cylindrical":
        scale = (1.0, 1.0 / q[0], 1.0)
    elif case["system"] == "spherical":
        scale = (1.0, 1.0 / q[0], 1.0 / (q[0] * np.sin(q[1])))
    else:
        scale = (1.0, 1.0, 1.0)
    fields = {"rho": varying(shape, 1.0, 1), "p": varying(shape, 0.1, 2)}
    # contravariant components of physical size 0.1 to 0.3 along every stored slot
    velocity = [np.zeros(shape) for _ in range(3)]
    for nth, slot in enumerate(case["velocity_slots"]):
        velocity[slot] = varying(shape, (0.2, 0.15, -0.1)[nth], 10 + nth) * scale[slot]
        fields[f"v{nth + 1}"] = velocity[slot]
    field = [np.zeros(shape) for _ in range(3)]
    if case["regime"] == "rmhd":
        for slot in range(3):
            field[slot] = varying(shape, (0.3, 0.25, -0.2)[slot], 20 + slot) * scale[slot]
            fields[f"b{slot + 1}"] = field[slot]
    return fields, velocity, field, q


def reference(case, fields, velocity, field, gamma):
    """every contracted quantity of the state under the spatial metric `gamma`, an array
    (..., 3, 3) at the sample points of the case."""
    vsq, bsq, vdb = contract(gamma, velocity, velocity), contract(gamma, field, field), contract(gamma, velocity, field)
    lorentz = 1.0 / np.sqrt(1.0 - vsq)
    rho, pre = fields["rho"], fields["p"]
    enthalpy = 1.0 + GAMMA / (GAMMA - 1.0) * pre / rho
    comoving = bsq / lorentz**2 + vdb**2
    sound = np.sqrt(GAMMA * pre / rho / enthalpy)
    out = {
        "W": lorentz,
        "D": rho * lorentz,
        "v": np.sqrt(vsq),
        "u": lorentz * np.sqrt(vsq),
        "mach": np.sqrt(vsq) / sound,
        "energy": rho * enthalpy * lorentz**2 - pre - rho * lorentz,
    }
    lowered_v = np.einsum("...ij,...j->...i", gamma, np.stack(np.broadcast_arrays(*velocity), -1))
    momentum = rho[..., None] * enthalpy[..., None] * lorentz[..., None] ** 2 * lowered_v
    if case["regime"] == "rmhd":
        lowered_b = np.einsum("...ij,...j->...i", gamma, np.stack(np.broadcast_arrays(*field), -1))
        momentum = momentum + bsq[..., None] * lowered_v - vdb[..., None] * lowered_b
        out.update(
            pmag=0.5 * comoving,
            ptot=pre + 0.5 * comoving,
            emag=0.5 * bsq,
            sigma=bsq / rho,
            enthalpy_density=rho * enthalpy + comoving,
        )
        out["energy"] = out["energy"] + bsq - 0.5 * comoving
    else:
        out["ptot"] = pre
    for nth, slot in enumerate(case["velocity_slots"]):
        out[f"m{nth + 1}"] = momentum[..., slot]
    return out


@pytest.mark.parametrize("label", sorted(CASES))
def test_moving_state_on_the_schwarzschild_background(tmp_path, label):
    case = CASES[label]
    fields, velocity, field, q = moving_state(case)
    path = write_state(
        tmp_path, case["regime"], case["coord_system"], case["bounds"], case["cells"], fields,
        cyl_plane=case["plane"], spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA,
    )
    sim = simdata(path)
    gamma, _ = spatial_metric(case["system"], q, MASS)
    expected = reference(case, fields, velocity, field, gamma)
    for name, values in expected.items():
        close(sim.get_field(name), values, name)
    # the state exercises the metric: the plain sum of squares differs by more than 1%
    plain = 1.0 / np.sqrt(1.0 - sum(v**2 for v in velocity))
    assert np.min(np.abs(plain / expected["W"] - 1.0)) > 1e-4, label
    if case["system"] == "cartesian" or case["axes"] == (0, 2):
        # the off-diagonal part of the metric enters: dropping it changes v.v. the
        # spherical charts and the disk z = 0 are diagonal
        diagonal = sum(gamma[..., ii, ii] * velocity[ii] ** 2 for ii in range(3))
        assert np.max(np.abs(diagonal / expected["v"] ** 2 - 1.0)) > 1e-3, label


def test_toroidal_field_in_gas_at_rest_on_the_meridional_plane(tmp_path):
    # B^phi = 0.05 in the coordinate basis: b^2 / 2 = g_phiphi (B^phi)^2 / 2 = R^2 (B^phi)^2 / 2
    case = CASES["cylindrical (R, z) rmhd"]
    shape = case["cells"][::-1]
    zero = np.zeros(shape)
    fields = {"rho": 1.0 + zero, "p": 0.1 + zero, "v1": zero, "v2": zero, "v3": zero, "b1": zero, "b2": 0.05 + zero, "b3": zero}
    q = sample_points(case, MASS)
    radius = np.broadcast_to(q[0], shape)
    path = write_state(tmp_path, "rmhd", "cylindrical", case["bounds"], case["cells"], fields, cyl_plane="rz", spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA)
    sim = simdata(path)
    expected = 0.5 * radius**2 * 0.05**2
    close(sim.get_field("pmag"), expected, "pmag")
    close(sim.get_field("emag"), expected, "emag")
    close(sim.get_field("ptot"), 0.1 + expected, "ptot")
    close(sim.get_field("energy"), 0.3 + expected, "energy")
    close(sim.get_field("sigma"), 2.0 * expected, "sigma")
    # the plain sum of squares, 0.00125, is R^2 = 16 to 100 times too small
    assert float(np.min(expected)) > 16.0 * 0.5 * 0.05**2


@pytest.mark.parametrize("regime", ["rmhd", "nmhd"])
def test_flat_cylindrical_components_are_orthonormal(tmp_path, regime):
    # the same numbers on a flat background are physical components: the plain sums
    case = CASES["cylindrical (R, z) rmhd"]
    fields, velocity, field, _ = moving_state(case)
    path = write_state(tmp_path, regime, "cylindrical", case["bounds"], case["cells"], fields, cyl_plane="rz", gamma=GAMMA)
    sim = simdata(path)
    vsq, bsq = sum(v**2 for v in velocity), sum(b**2 for b in field)
    vdb = sum(v * b for v, b in zip(velocity, field))
    lorentz = 1.0 / np.sqrt(1.0 - vsq) if regime == "rmhd" else 1.0
    comoving = bsq / lorentz**2 + vdb**2 if regime == "rmhd" else bsq
    close(sim.get_field("pmag"), 0.5 * comoving, "pmag")
    close(sim.get_field("emag"), 0.5 * bsq, "emag")
    close(sim.get_field("ptot"), fields["p"] + 0.5 * comoving, "ptot")
    close(sim.get_field("v"), np.sqrt(vsq), "v")
    if regime == "nmhd":
        momentum = fields["rho"] * velocity[1]
    else:
        enthalpy = 1.0 + GAMMA / (GAMMA - 1.0) * fields["p"] / fields["rho"]
        momentum = (fields["rho"] * enthalpy * lorentz**2 + bsq) * velocity[1] - vdb * field[1]
    close(sim.get_field("m2"), momentum, "m2")


def test_a_massless_curved_chart_keeps_the_coordinate_basis(tmp_path):
    # the kerr-schild chart with M = 0 is flat space in the coordinate basis: the
    # azimuthal component still carries g_phiphi = R^2
    case = CASES["cylindrical (R, z) rmhd"]
    fields, velocity, field, q = moving_state(case)
    path = write_state(tmp_path, "rmhd", "cylindrical", case["bounds"], case["cells"], fields, cyl_plane="rz", spacetime="schwarzschild_ks", mass=0.0, gamma=GAMMA)
    expected = reference(case, fields, velocity, field, spatial_metric("cylindrical", q, 0.0)[0])
    sim = simdata(path)
    for name in ("W", "pmag", "emag", "energy", "m1", "m2", "m3"):
        close(sim.get_field(name), expected[name], name)


def test_stored_azimuthal_velocity_of_a_gas_enters_its_lorentz_factor(tmp_path):
    # a gas on the spherical (r, theta) plane that carries its azimuthal momentum stores
    # three velocity components
    bounds, cells = [(3.0, 9.0), (0.5, 2.4)], (7, 5)
    shape = cells[::-1]
    velocity = [varying(shape, 0.2, 1), varying(shape, 0.3, 2), varying(shape, 0.5, 3)]
    fields = {"rho": 1.0 + np.zeros(shape), "p": 0.1 + np.zeros(shape), "v1": velocity[0], "v2": velocity[1], "v3": velocity[2]}
    sim = simdata(write_state(tmp_path, "rhd", "spherical", bounds, cells, fields, gamma=GAMMA))
    lorentz = 1.0 / np.sqrt(1.0 - sum(v**2 for v in velocity))
    close(sim.get_field("W"), lorentz, "W")
    close(sim.get_field("D"), lorentz, "D")
    close(sim.get_field("v"), np.sqrt(sum(v**2 for v in velocity)), "v")
    # without the third component the factor is 15% or more smaller
    assert np.min(lorentz * np.sqrt(1.0 - velocity[0] ** 2 - velocity[1] ** 2)) > 1.15


def test_static_mach_number_on_the_meridional_plane(tmp_path):
    # W_static = -u_t / sqrt(1 - H), u_t = g_tt u^t + g_ti u^i with g_tt = -(1 - H) and
    # g_ti = H d_i r, for the four-velocity u = W (n + v), n = (1, -beta^i) / alpha
    case = CASES["cylindrical (R, z) rhd"]
    fields, velocity, field, q = moving_state(case)
    path = write_state(tmp_path, "rhd", "cylindrical", case["bounds"], case["cells"], fields, cyl_plane="rz", spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA)
    gamma, h = spatial_metric("cylindrical", q, MASS)
    big_r, _, z = np.broadcast_arrays(*q)
    r = np.sqrt(big_r**2 + z**2)
    radial = [big_r / r, 0 * r, z / r]
    alpha = 1.0 / np.sqrt(1.0 + h)
    shift = [h / (1.0 + h) * c for c in radial]
    lorentz = 1.0 / np.sqrt(1.0 - contract(gamma, velocity, velocity))
    u_time = lorentz / alpha
    u_space = [lorentz * (v - b / alpha) for v, b in zip(velocity, shift)]
    u_t = -(1.0 - h) * u_time + h * sum(c * u for c, u in zip(radial, u_space))
    w_static = -u_t / np.sqrt(1.0 - h)
    speed = np.sqrt(1.0 - 1.0 / w_static**2)
    enthalpy = 1.0 + GAMMA / (GAMMA - 1.0) * fields["p"] / fields["rho"]
    sound = np.sqrt(GAMMA * fields["p"] / fields["rho"] / enthalpy)
    close(simdata(path).get_field("mach_static"), speed / sound, "mach_static")
    # the normalization of the four-velocity checks the reference: g_mu_nu u^mu u^nu = -1
    norm = -(1.0 - h) * u_time**2 + 2.0 * h * u_time * sum(c * u for c, u in zip(radial, u_space)) + contract(gamma, u_space, u_space)
    assert np.max(np.abs(norm + 1.0)) < 1e-12


def test_four_vector_components_are_refused_on_a_curved_background(tmp_path):
    case = CASES["cylindrical (R, z) rmhd"]
    fields, _, _, _ = moving_state(case)
    path = write_state(tmp_path, "rmhd", "cylindrical", case["bounds"], case["cells"], fields, cyl_plane="rz", spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA)
    sim = simdata(path)
    for name in ("u1", "u2", "u3", "bmu1", "bmu2", "bmu3"):
        with pytest.raises(FieldComputationError, match=rf"'{name}' is defined on a flat background.*schwarzschild_ks.*shift term"):
            sim.get_field(name)
    # the stored components and the scalars read as stored
    assert np.array_equal(sim.get_field("b2_mean"), fields["b2"])
    assert np.array_equal(sim.get_field("b2"), fields["b2"])


def test_a_background_outside_the_supported_list_refuses_contractions_by_name(tmp_path):
    # a background whose metric the reader has no form for: every contraction is refused
    # with the backgrounds it builds, and the quantities that read no metric keep values
    case = CASES["cartesian (x, y, z) rmhd"]
    fields, _, _, _ = moving_state(case)
    path = write_state(tmp_path, "rmhd", "cartesian", case["bounds"], case["cells"], fields, spacetime="kerr_newman_ks", gamma=GAMMA)
    sim = simdata(path)
    for name in ("pmag", "ptot", "emag", "energy", "W", "v", "mach", "sigma", "m1"):
        reason = rf"'{name}' contracts stored vectors.*minkowski, schwarzschild_ks, kerr_ks; this checkpoint is on kerr_newman_ks"
        assert re.search(reason, sim.derived_refusal(name)), sim.derived_refusal(name)
        with pytest.raises(FieldComputationError, match=reason):
            sim.get_field(name)
    enthalpy = 1.0 + GAMMA / (GAMMA - 1.0) * fields["p"] / fields["rho"]
    close(sim.get_field("enthalpy"), enthalpy, "enthalpy")
    assert np.array_equal(sim.get_field("b1_mean"), fields["b1"])


def test_a_curved_cylindrical_plane_without_its_name_refuses_contractions(tmp_path):
    case = CASES["cylindrical (R, z) rmhd"]
    fields, _, _, _ = moving_state(case)
    path = write_state(tmp_path, "rmhd", "cylindrical", case["bounds"], case["cells"], fields, spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA)
    with pytest.raises(FieldComputationError, match=r"'pmag' needs the coordinate of each grid axis.*cyl_plane"):
        simdata(path).get_field("pmag")
