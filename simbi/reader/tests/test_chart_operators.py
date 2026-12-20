# =============================================================================
# test_chart_operators.py
#
# the coordinate-dependent derived quantities of the reader against closed-form
# states on every flat chart: div_v, the three components and the norm of
# curl v, schlieren, the angular momentum about the axis, and the mass flux.
#
# stored conventions under test:
# - coordinates are (x, y, z), (R, phi, z), (r, theta, phi); a grid of fewer
#   axes runs along the leading ones, except the cylindrical (R, z) plane
# - a vector stored with three components is in coordinate order; a vector
#   stored with one component per grid axis holds the component of each axis
# - the components are physical (orthonormal) ones on a flat background
#
# states: uniform translation and a linear flow on cartesian grids; axial
# expansion, radial expansion and rigid rotation on the cylindrical (R, z)
# plane, the (R, phi) disk and three cylindrical axes; radial expansion and
# rigid rotation on spherical grids of one, two and three axes. the cell counts
# of the axes are unequal and the radial axis is uniform or logarithmic.
# every expected value is evaluated at the cell midpoints from the closed form.
# =============================================================================

import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import FieldComputationError
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state

# the operators difference a product against the antiderivative of its weight, exact
# for these states; what remains is the rounding of sums of terms of order one
ROUNDING = 5e-13

RHO, PRE = 1.3, 0.7


def simdata(path):
    return SimData(read_checkpoint(str(path)).unwrap())


def state(tmp_path, regime, coord_system, bounds, cells, velocity, *, rho=RHO, **kwargs):
    """a checkpoint of density `rho`, uniform pressure and the given velocity components."""
    fields = {"rho": rho, "p": PRE}
    fields.update({f"v{ii + 1}": component for ii, component in enumerate(velocity)})
    return simdata(write_state(tmp_path, regime, coord_system, bounds, cells, fields, **kwargs))


def close(actual, expected, scale=1.0):
    actual = np.asarray(actual)
    assert actual.shape == np.broadcast_shapes(actual.shape, np.shape(expected)), (actual.shape, np.shape(expected))
    assert np.all(np.isfinite(actual))
    error = float(np.max(np.abs(actual - expected)))
    assert error <= ROUNDING * scale, error


def test_chart_and_component_conventions():
    from simbi.reader.chart import chart_of, embed, vector_slots

    assert chart_of(2, "cylindrical", "rz").grid_axes == (0, 2)
    assert chart_of(2, "cylindrical", "rphi").grid_axes == (0, 1)
    assert chart_of(2, "planar_cylindrical", "").grid_axes == (0, 1)
    assert chart_of(2, "cylindrical", "") is None
    assert chart_of(3, "cylindrical", "").grid_axes == (0, 1, 2)
    assert chart_of(1, "cylindrical", "").grid_axes == (0,)
    assert chart_of(2, "spherical", "").grid_axes == (0, 1)
    assert chart_of(2, "cartesian", "").grid_axes == (0, 1)
    assert chart_of(2, "cylindrical", "rz").describe() == "cylindrical (R, z)"
    plane = chart_of(2, "cylindrical", "rz")
    # three components are in coordinate order; two are the components of the grid axes
    assert vector_slots(plane, 3) == (0, 1, 2)
    assert vector_slots(plane, 2) == (0, 2)
    radial, axial = np.full((2, 3), 5.0), np.full((2, 3), 7.0)
    embedded = embed(plane, [radial, axial])
    assert [float(c[0, 0]) for c in embedded] == [5.0, 0.0, 7.0]
    with pytest.raises(ValueError, match="a vector of 1 components"):
        vector_slots(plane, 1)


@pytest.mark.parametrize(
    ("cells", "velocity"),
    [((7, 5), (0.3, -0.2)), ((4, 6, 5), (0.3, -0.2, 0.5))],
)
def test_cartesian_uniform_translation_has_no_divergence_and_no_curl(tmp_path, cells, velocity):
    bounds = [(-1.0, 2.0), (0.5, 1.5), (-3.0, 1.0)][: len(cells)]
    sim = state(tmp_path, "newtonian", "cartesian", bounds, cells, velocity)
    for name in ("div_v", "vorticity", "vorticity1", "vorticity2", "vorticity3", "vorticity_magnitude"):
        # the difference of a constant over unequal steps of a rounded coordinate array
        # is a rounding residue
        values = sim.get_field(name)
        assert values.shape == cells[::-1], name
        close(values, 0.0)


def test_cartesian_linear_flow_on_a_logarithmic_axis(tmp_path):
    # v = (a x + c y, b y - c x, d z): div v = a + b + d, curl v = (0, 0, -2 c)
    a, b, c, d = 0.4, -0.3, 0.25, 0.6
    bounds, cells, spacing = [(1.0, 4.0), (-1.0, 2.0), (0.5, 1.5)], (6, 5, 4), ["log", "linear", "linear"]
    _, mid = grid(bounds, cells, spacing)
    x, y, z = mid[0][None, None, :], mid[1][None, :, None], mid[2][:, None, None]
    sim = state(
        tmp_path, "newtonian", "cartesian", bounds, cells,
        (a * x + c * y, b * y - c * x, d * z), spacing=spacing,
    )
    close(sim.get_field("div_v"), a + b + d)
    close(sim.get_field("vorticity"), -2.0 * c)
    close(sim.get_field("vorticity3"), -2.0 * c)
    close(sim.get_field("vorticity1"), 0.0)
    close(sim.get_field("vorticity2"), 0.0)
    close(sim.get_field("vorticity_magnitude"), 2.0 * c)


def test_cartesian_operators_equal_the_direct_differences_bit_for_bit(tmp_path):
    # an irregular field: the operators of the cartesian chart are the plain sums of
    # one-axis differences at the midpoints of the reader's own cell edges
    bounds, cells = [(-1.0, 2.0), (0.5, 1.5)], (7, 5)
    rng = np.random.default_rng(7)
    vx, vy = rng.normal(size=cells[::-1]), rng.normal(size=cells[::-1])
    rho = 1.0 + rng.random(size=cells[::-1])
    sim = state(tmp_path, "newtonian", "cartesian", bounds, cells, (vx, vy), rho=rho)
    mid = [0.5 * (edges[1:] + edges[:-1]) for edges in (sim.mesh.x1v, sim.mesh.x2v)]
    assert np.allclose(mid[0], grid(bounds, cells)[1][0], rtol=0, atol=1e-15)
    dvx_dx, dvy_dy = np.gradient(vx, mid[0], axis=1), np.gradient(vy, mid[1], axis=0)
    dvy_dx, dvx_dy = np.gradient(vy, mid[0], axis=1), np.gradient(vx, mid[1], axis=0)
    assert np.array_equal(sim.get_field("div_v"), dvx_dx + dvy_dy)
    assert np.array_equal(sim.get_field("vorticity"), dvy_dx - dvx_dy)
    assert np.array_equal(sim.get_field("vorticity_magnitude"), np.sqrt((dvy_dx - dvx_dy) ** 2))
    log_rho = np.log(rho + 1e-20)
    schlieren = np.sqrt(np.gradient(log_rho, mid[0], axis=1) ** 2 + np.gradient(log_rho, mid[1], axis=0) ** 2)
    assert np.array_equal(sim.get_field("schlieren"), schlieren)


def test_out_of_plane_velocity_enters_the_vorticity_magnitude(tmp_path):
    # a magnetized gas on a cartesian plane stores v_z; v_z = c x has curl (0, -c, 0)
    c = 0.35
    bounds, cells = [(-1.0, 2.0), (0.5, 1.5)], (7, 5)
    _, mid = grid(bounds, cells)
    zero = np.zeros(cells[::-1])
    sim = state(tmp_path, "nmhd", "cartesian", bounds, cells, (zero, zero, c * mid[0][None, :] + zero))
    close(sim.get_field("vorticity2"), -c)
    close(sim.get_field("vorticity_magnitude"), c)
    assert not np.any(sim.get_field("vorticity"))


RZ = dict(coord_system="cylindrical", cyl_plane="rz")
RZ_BOUNDS, RZ_CELLS = [(1.0, 4.0), (-3.0, 3.0)], (7, 5)


@pytest.mark.parametrize("regime", ["nmhd", "newtonian"])
def test_cylindrical_axial_expansion(tmp_path, regime):
    # v_z = a z: div v = a. the magnetized gas stores (v_R, v_phi, v_z), the gas (v_R, v_z)
    a = 0.01
    _, mid = grid(RZ_BOUNDS, RZ_CELLS)
    zero = np.zeros(RZ_CELLS[::-1])
    axial = a * mid[1][:, None] + zero
    velocity = (zero, zero, axial) if regime == "nmhd" else (zero, axial)
    sim = state(tmp_path, regime, "cylindrical", RZ_BOUNDS, RZ_CELLS, velocity, cyl_plane="rz")
    assert sim.get_field("div_v").shape == (5, 7)
    close(sim.get_field("div_v"), a)
    close(sim.get_field("vorticity_magnitude"), 0.0)


@pytest.mark.parametrize("spacing", ["linear", "log"])
@pytest.mark.parametrize(
    ("label", "regime", "plane", "bounds", "cells", "slots"),
    [
        ("(R, z) magnetized", "nmhd", "rz", RZ_BOUNDS, RZ_CELLS, 3),
        ("(R, z) gas", "newtonian", "rz", RZ_BOUNDS, RZ_CELLS, 2),
        ("(R, phi) gas", "newtonian", "rphi", [(1.0, 4.0), (0.0, 2.0)], (7, 5), 2),
        ("(R, phi, z) gas", "newtonian", None, [(1.0, 4.0), (0.0, 2.0), (-1.0, 1.0)], (7, 5, 4), 3),
    ],
)
def test_cylindrical_radial_expansion(tmp_path, spacing, label, regime, plane, bounds, cells, slots):
    # v_R = a R: div v = (1/R) d(R v_R)/dR = 2 a, and no curl
    a = 0.3
    kinds = [spacing] + ["linear"] * (len(cells) - 1)
    _, mid = grid(bounds, cells, kinds)
    zero = np.zeros(cells[::-1])
    radial = a * mid[0] + zero
    sim = state(
        tmp_path, regime, "cylindrical", bounds, cells,
        (radial,) + (zero,) * (slots - 1), cyl_plane=plane, spacing=kinds,
    )
    close(sim.get_field("div_v"), 2.0 * a)
    close(sim.get_field("vorticity_magnitude"), 0.0)


def test_cylindrical_rigid_rotation_on_the_meridional_plane(tmp_path):
    # v_phi = Omega R: div v = 0, curl v = (0, 0, 2 Omega) in (R, phi, z)
    omega = 0.6
    _, mid = grid(RZ_BOUNDS, RZ_CELLS)
    zero = np.zeros(RZ_CELLS[::-1])
    sim = state(tmp_path, "nmhd", "cylindrical", RZ_BOUNDS, RZ_CELLS, (zero, omega * mid[0] + zero, zero), cyl_plane="rz")
    close(sim.get_field("div_v"), 0.0)
    close(sim.get_field("vorticity1"), 0.0)
    close(sim.get_field("vorticity2"), 0.0)
    close(sim.get_field("vorticity3"), 2.0 * omega)
    close(sim.get_field("vorticity_magnitude"), 2.0 * omega)
    close(sim.get_field("j"), RHO * omega * (mid[0] ** 2 + zero), scale=16.0)
    close(sim.get_field("j_spec"), omega * (mid[0] ** 2 + zero), scale=16.0)
    # the component along z is the third in the order (R, phi, z): the curl of the swirl
    close(sim.get_field("vorticity"), 2.0 * omega)


@pytest.mark.parametrize(
    ("plane", "bounds", "cells"),
    [("rphi", [(1.0, 4.0), (0.0, 2.0)], (7, 5)), (None, [(1.0, 4.0), (0.0, 2.0), (-1.0, 1.0)], (7, 5, 4))],
)
def test_cylindrical_rigid_rotation_with_a_gridded_azimuth(tmp_path, plane, bounds, cells):
    omega = 0.6
    _, mid = grid(bounds, cells)
    zero = np.zeros(cells[::-1])
    velocity = (zero, omega * mid[0] + zero) + ((zero,) if len(cells) == 3 else ())
    sim = state(tmp_path, "newtonian", "cylindrical", bounds, cells, velocity, cyl_plane=plane)
    close(sim.get_field("div_v"), 0.0)
    close(sim.get_field("vorticity"), 2.0 * omega)
    close(sim.get_field("vorticity_magnitude"), 2.0 * omega)
    close(sim.get_field("j"), RHO * omega * (mid[0] ** 2 + zero), scale=16.0)


def test_a_gas_without_azimuthal_velocity_has_no_axial_angular_momentum(tmp_path):
    _, mid = grid(RZ_BOUNDS, RZ_CELLS)
    zero = np.zeros(RZ_CELLS[::-1])
    sim = state(tmp_path, "newtonian", "cylindrical", RZ_BOUNDS, RZ_CELLS, (0.2 + zero, 0.3 + zero), cyl_plane="rz")
    assert sim.get_field("j").shape == (5, 7)
    assert not np.any(sim.get_field("j"))


SPHERICAL = [
    ("r gas", "newtonian", [(1.0, 4.0)], (9,), 1),
    ("(r, theta) gas", "newtonian", [(1.0, 4.0), (0.4, 2.2)], (7, 5), 2),
    ("(r, theta) magnetized", "nmhd", [(1.0, 4.0), (0.4, 2.2)], (7, 5), 3),
    ("(r, theta, phi) gas", "newtonian", [(1.0, 4.0), (0.4, 2.2), (0.0, 1.5)], (7, 5, 4), 3),
]


@pytest.mark.parametrize("spacing", ["linear", "log"])
@pytest.mark.parametrize(("label", "regime", "bounds", "cells", "slots"), SPHERICAL)
def test_spherical_radial_expansion(tmp_path, spacing, label, regime, bounds, cells, slots):
    # v_r = a r: div v = (1/r^2) d(r^2 v_r)/dr = 3 a, no curl, and 4 pi r^2 rho v_r = 4 pi a rho r^3
    a = 0.2
    kinds = [spacing] + ["linear"] * (len(cells) - 1)
    _, mid = grid(bounds, cells, kinds)
    zero = np.zeros(cells[::-1])
    radial = a * mid[0] + zero
    sim = state(
        tmp_path, regime, "spherical", bounds, cells,
        (radial,) + (zero,) * (slots - 1), spacing=kinds,
    )
    close(sim.get_field("div_v"), 3.0 * a)
    close(sim.get_field("vorticity_magnitude"), 0.0)
    close(sim.get_field("mass_flux"), 4.0 * np.pi * a * RHO * (mid[0] ** 3 + zero), scale=1e3)


def test_spherical_rigid_rotation(tmp_path):
    # v_phi = Omega r sin(theta): div v = 0 and curl v = 2 Omega (cos(theta), -sin(theta), 0)
    omega = 0.6
    bounds, cells = [(1.0, 4.0), (0.4, 2.2)], (7, 5)
    _, mid = grid(bounds, cells)
    r, theta = mid[0][None, :], mid[1][:, None]
    zero = np.zeros(cells[::-1])
    sim = state(tmp_path, "nmhd", "spherical", bounds, cells, (zero, zero, omega * r * np.sin(theta)))
    close(sim.get_field("div_v"), 0.0)
    close(sim.get_field("vorticity2"), -2.0 * omega * np.sin(theta) + zero)
    close(sim.get_field("vorticity3"), 0.0)
    # sin^2(theta) is quadratic in -cos(theta): the centered difference of the interior rows
    # is exact, and the one-sided difference of the two edge rows is first order
    inner = slice(1, -1)
    radial = sim.get_field("vorticity1")
    close(radial[inner], (2.0 * omega * np.cos(theta) + zero)[inner])
    edge_error = float(np.max(np.abs(radial - 2.0 * omega * np.cos(theta))))
    assert 1e-3 < edge_error < 0.5 * omega * (mid[1][1] - mid[1][0]) * 2.0, edge_error
    close(sim.get_field("j"), RHO * omega * (r * np.sin(theta)) ** 2 + zero, scale=16.0)
    # the component along z is cos(theta) omega_r - sin(theta) omega_theta = 2 Omega, with
    # the first-order error of omega_r on the two edge rows of theta
    along_z = sim.get_field("vorticity")
    close(along_z[inner], 2.0 * omega)
    assert float(np.max(np.abs(along_z - 2.0 * omega))) <= edge_error


def test_mass_flux_of_a_radial_expansion_on_the_meridional_plane(tmp_path):
    # v = a (R, z) on the cylindrical (R, z) plane, stored by a gas as (v_R, v_z):
    # 4 pi r^2 rho v_r = 4 pi a rho r^3 with r^2 = R^2 + z^2
    a = 0.2
    _, mid = grid(RZ_BOUNDS, RZ_CELLS)
    big_r, z = mid[0][None, :], mid[1][:, None]
    sim = state(tmp_path, "newtonian", "cylindrical", RZ_BOUNDS, RZ_CELLS, (a * big_r + 0 * z, a * z + 0 * big_r), cyl_plane="rz")
    close(sim.get_field("mass_flux"), 4.0 * np.pi * a * RHO * (big_r**2 + z**2) ** 1.5, scale=1e3)
    close(sim.get_field("div_v"), 3.0 * a)


def test_cartesian_rotation_and_expansion_keep_their_position_formulas(tmp_path):
    # v = Omega (-y, x) + a (x, y): x S_y - y S_x = rho Omega (x^2 + y^2) and
    # 4 pi r^2 rho v_r = 4 pi a rho r^3 with r^2 = x^2 + y^2
    omega, a = 0.6, 0.2
    bounds, cells = [(-1.0, 2.0), (0.5, 1.5)], (7, 5)
    _, mid = grid(bounds, cells)
    x, y = mid[0][None, :], mid[1][:, None]
    sim = state(tmp_path, "newtonian", "cartesian", bounds, cells, (-omega * y + a * x, omega * x + a * y))
    close(sim.get_field("j"), RHO * omega * (x**2 + y**2), scale=16.0)
    close(sim.get_field("mass_flux"), 4.0 * np.pi * a * RHO * (x**2 + y**2) ** 1.5, scale=1e2)
    close(sim.get_field("div_v"), 2.0 * a)
    close(sim.get_field("vorticity"), 2.0 * omega)


@pytest.mark.parametrize(
    ("coord_system", "plane", "bounds", "exponent", "expected"),
    [
        # rho = exp(k R + m z): |grad log rho| = sqrt(k^2 + m^2)
        ("cylindrical", "rz", RZ_BOUNDS, lambda q1, q2: 0.3 * q1 + 0.4 * q2, lambda q1, q2: 0.5 + 0 * q1 * q2),
        # rho = exp(k phi) on the disk: |grad log rho| = k / R
        ("cylindrical", "rphi", [(1.0, 4.0), (0.0, 2.0)], lambda q1, q2: 0.3 * q2 + 0 * q1, lambda q1, q2: 0.3 / q1 + 0 * q2),
        # rho = exp(k theta): |grad log rho| = k / r
        ("spherical", None, [(1.0, 4.0), (0.4, 2.2)], lambda q1, q2: 0.3 * q2 + 0 * q1, lambda q1, q2: 0.3 / q1 + 0 * q2),
    ],
)
def test_schlieren_is_the_norm_of_the_physical_gradient(tmp_path, coord_system, plane, bounds, exponent, expected):
    cells = (7, 5)
    _, mid = grid(bounds, cells)
    q1, q2 = mid[0][None, :], mid[1][:, None]
    zero = np.zeros(cells[::-1])
    sim = state(tmp_path, "newtonian", coord_system, bounds, cells, (zero, zero), rho=np.exp(exponent(q1, q2)), cyl_plane=plane)
    close(sim.get_field("schlieren"), expected(q1, q2))


def test_quantities_without_a_definition_on_the_chart_are_refused_by_name(tmp_path):
    zero3 = np.zeros((4, 5, 7))
    spherical = state(tmp_path, "newtonian", "spherical", [(1.0, 4.0), (0.4, 2.2), (0.0, 1.5)], (7, 5, 4), (zero3, zero3, zero3))
    for name in ("j_spec", "Sigma"):
        with pytest.raises(FieldComputationError, match=rf"'{name}' is undefined on the spherical \(r, theta, phi\) grid.*integrates along z"):
            spherical.get_field(name)
    zero = np.zeros(RZ_CELLS[::-1])
    plane = state(tmp_path, "newtonian", "cylindrical", RZ_BOUNDS, RZ_CELLS, (zero, zero), cyl_plane="rz")
    for name in ("q_criterion", "okubo_weiss"):
        with pytest.raises(FieldComputationError, match=rf"'{name}' is defined on the cartesian chart.*cylindrical \(R, z\)"):
            plane.get_field(name)
    # the density of a plane is its own surface density, as on a cartesian plane
    assert np.array_equal(plane.get_field("Sigma"), np.full(RZ_CELLS[::-1], RHO))


def test_a_cylindrical_plane_without_its_name_refuses_the_operators(tmp_path):
    zero = np.zeros(RZ_CELLS[::-1])
    sim = state(tmp_path, "nmhd", "cylindrical", RZ_BOUNDS, RZ_CELLS, (zero, zero, zero))
    for name in ("div_v", "vorticity_magnitude", "j", "schlieren"):
        with pytest.raises(FieldComputationError, match=rf"'{name}' needs the coordinate of each grid axis.*cyl_plane"):
            sim.get_field(name)
    # a quantity that reads no position keeps its value
    assert np.array_equal(sim.get_field("v"), zero)


def test_flat_operators_are_refused_on_a_curved_background(tmp_path):
    zero = np.zeros(RZ_CELLS[::-1])
    fields = {"rho": RHO, "p": PRE, "v1": zero, "v2": zero, "v3": zero}
    path = write_state(
        tmp_path, "rhd", "cylindrical", [(4.0, 10.0), (-3.0, 3.0)], RZ_CELLS, fields,
        cyl_plane="rz", spacetime="schwarzschild_ks", mass=1.0,
    )
    sim = simdata(path)
    for name in ("div_v", "vorticity", "vorticity1", "vorticity_magnitude", "schlieren", "j", "j_spec", "mass_flux", "Sigma", "q_criterion"):
        with pytest.raises(FieldComputationError, match=rf"'{name}' is defined on a flat background.*schwarzschild_ks"):
            sim.get_field(name)
