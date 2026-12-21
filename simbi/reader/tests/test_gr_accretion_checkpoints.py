# =============================================================================
# test_gr_accretion_checkpoints.py
#
# the accretion reducers on synthetic checkpoints read through SimData.
# - the radial current rho u^r uses every stored velocity component and the
#   metric at the point where the run evaluates it: the volume centroid of a
#   cell for the magnetized gas, the midpoint for the gas. the expected values
#   are closed forms written here,
#     h = 1 + 2M/r,  W = 1 / sqrt(1 - h v_r^2 - r^2 v_theta^2 - r^2 sin^2(theta) v_phi^2)
#     u^r = W (v^r - 2M / (r sqrt(h)))
# - the area of a checkpoint is taken at the radius where the run evaluates the
#   metric and the conserved state: the arithmetic midpoint of each radial cell
#   for the gas, Mdot = -4 pi r_m^2 rho u^r on a line, and the volume centroid
#   for the magnetized gas. the area at the other radius differs by
#   (r_c / r_m)^2, more than 1e-4 on the innermost cell, the negative control
# - shell selection, default radii and the reported radii use the same radius:
#   a requested radius between the half-way point of two midpoints and that of
#   the two centroids selects the outer shell of a gas file and the inner
#   shell of a magnetized one
# - a line lies on the equator: the array reducer takes its three components
#   without a polar angle
# - the ring reducer interpolates between the actual cell centers of each axis,
#   uniform or graded; an axis that is no ascending line of two or more finite
#   centers and a sample count that is no integer of three or more are refused
# - the horizon of a ledger is the body the file records as one, or the only
#   body of a kerr-schild cartesian file that records no kinds; every other
#   file is refused by name, through the series reader too
# - a stored component the layout names and the file lacks fails by name
# - layouts: the spherical reducer takes (r) or (r, theta) on a spherical
#   chart, the ring reducer a two-axis cartesian slice; every other layout is
#   refused before a field is read or interpolated
# - certificates: finite radii inside the grid, two or more shells, each
#   selected once, with the requested and the actual radii reported
# =============================================================================

import numpy as np
import pytest

from simbi.reader import frames
from simbi.reader.adapter import SimData
from simbi.reader.computation import CheckpointIntegrityError, stored_valencia_frame
from simbi.reader.gr_accretion import (
    accretion_from_checkpoint,
    accretion_rate,
    cartesian_ks_u_xy,
    coordinate_u_r,
    horizon_identity,
    horizon_ledger,
    horizon_ledger_series,
    radial_mass_current,
    rex_invariance,
    ring_accretion_from_checkpoint,
    ring_accretion_rate,
    shell_accretion,
)
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state

MASS = 1.0
GAMMA = 4.0 / 3.0
BOUNDS_R = (3.0, 9.0)
BOUNDS_THETA = (0.6, 2.4)
# products of a few factors of order one to one hundred
ROUNDING = 1e-13


def load(path):
    return SimData(read_checkpoint(str(path)).unwrap())


def centroid_r(edges):
    lo, hi = edges[:-1], edges[1:]
    return 0.75 * (hi**4 - lo**4) / (hi**3 - lo**3)


def centroid_theta(edges):
    lo, hi = edges[:-1], edges[1:]
    return ((np.sin(hi) - hi * np.cos(hi)) - (np.sin(lo) - lo * np.cos(lo))) / (np.cos(lo) - np.cos(hi))


def u_r_closed_form(v, r, theta, mass=MASS):
    """(u^r, W) of the valencia components v = (v^r, v^theta, v^phi) at (r, theta) on
    schwarzschild in kerr-schild coordinates."""
    h = 1.0 + 2.0 * mass / r
    vsq = h * v[0] ** 2 + r**2 * v[1] ** 2 + (r * np.sin(theta)) ** 2 * v[2] ** 2
    lorentz = 1.0 / np.sqrt(1.0 - vsq)
    return lorentz * (v[0] - 2.0 * mass / (r * np.sqrt(h))), lorentz


def varying(shape, base, seed):
    return base * (1.0 + 0.2 * np.random.default_rng(seed).random(shape))


def line(tmp_path, regime, velocity, spacing="linear", cells=16, name="line.h5", conserved=None, **background):
    """a spherical line with the given stored velocity components, each varying over the
    cells; returns the opened checkpoint, its fields and its radial edges."""
    shape = (cells,)
    fields = {"rho": varying(shape, 1.0, 1), "p": varying(shape, 0.1, 2)}
    for nth, size in enumerate(velocity):
        fields[f"v{nth + 1}"] = varying(shape, size, 10 + nth)
    if regime == "rmhd":
        fields.update(b1=0.03 + np.zeros(shape), b2=0.001 + np.zeros(shape), b3=0.002 + np.zeros(shape))
    background = {"spacetime": "schwarzschild_ks", "mass": MASS, **background}
    path = write_state(
        tmp_path, regime, "spherical", [BOUNDS_R], shape, fields, spacing=[spacing],
        conserved=conserved, gamma=GAMMA, name=name, **background,
    )
    edges, _ = grid([BOUNDS_R], shape, [spacing])
    return load(path), fields, edges[0]


def plane(tmp_path, regime, velocity, cells=(12, 10), name="plane.h5"):
    shape = cells[::-1]
    fields = {"rho": varying(shape, 1.0, 1), "p": varying(shape, 0.1, 2)}
    for nth, size in enumerate(velocity):
        fields[f"v{nth + 1}"] = varying(shape, size, 10 + nth)
    if regime == "rmhd":
        fields.update(b1=0.03 + np.zeros(shape), b2=0.001 + np.zeros(shape), b3=0.002 + np.zeros(shape))
    path = write_state(
        tmp_path, regime, "spherical", [BOUNDS_R, BOUNDS_THETA], cells, fields,
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name=name,
    )
    edges, _ = grid([BOUNDS_R, BOUNDS_THETA], cells)
    return load(path), fields, edges


def stored(fields):
    """the stored velocity as three components, zero where none is stored."""
    return [fields.get(f"v{nth + 1}", 0.0 * fields["v1"]) for nth in range(3)]


def close(actual, expected, label, bound=ROUNDING):
    error = float(np.max(np.abs(np.asarray(actual) / np.asarray(expected) - 1.0)))
    assert error <= bound, (label, error)


# -----------------------------------------------------------------------------
# the radial current and the lorentz factor
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("spacing", ["linear", "log"])
@pytest.mark.parametrize("transverse", [(0.055, 0.045), (0.0, 0.0)])
def test_magnetized_line_uses_both_transverse_components(tmp_path, spacing, transverse):
    data, fields, edges = line(tmp_path, "rmhd", (-0.1, *transverse), spacing)
    r = centroid_r(edges)
    u_r, lorentz = u_r_closed_form(stored(fields), r, 0.5 * np.pi)
    close(radial_mass_current(data), fields["rho"] * u_r, "current")
    mdot, _ = accretion_from_checkpoint(data)
    close(mdot, -4.0 * np.pi * r**2 * fields["rho"] * u_r, "mdot")
    # the lorentz factor is the reader's own
    velocity, adm = stored_valencia_frame(data)
    assert np.array_equal(frames.eulerian_lorentz(velocity, adm), data.get_field("W"))
    close(data.get_field("W"), lorentz, "W")
    radial_only, _ = u_r_closed_form([fields["v1"], 0.0, 0.0], r, 0.5 * np.pi)
    departure = np.max(np.abs(radial_only / u_r - 1.0))
    if transverse[0]:
        # the transverse motion carries more than 10% of the current
        assert departure > 0.1, departure
    else:
        assert departure == 0.0


@pytest.mark.parametrize("spacing", ["linear", "log"])
def test_gas_line_reads_its_metric_and_its_area_at_the_midpoint(tmp_path, spacing):
    data, fields, edges = line(tmp_path, "rhd", (-0.1,), spacing)
    middle, centroid = 0.5 * (edges[:-1] + edges[1:]), centroid_r(edges)
    u_r, lorentz = u_r_closed_form(stored(fields), middle, 0.5 * np.pi)
    current = radial_mass_current(data)
    close(current, fields["rho"] * u_r, "current")
    assert np.array_equal(frames.eulerian_lorentz(*stored_valencia_frame(data)), data.get_field("W"))
    # metric sample: the current at the centroid radius departs by more than 1e-5
    elsewhere, _ = u_r_closed_form(stored(fields), centroid, 0.5 * np.pi)
    assert np.max(np.abs(elsewhere / u_r - 1.0)) > 1e-5
    # quadrature: the area 4 pi r^2 at the midpoint, the radius of the metric sample
    mdot, _ = accretion_from_checkpoint(data)
    close(mdot, -4.0 * np.pi * middle**2 * current, "mdot")
    # negative control: the area at the centroid radius is larger by more than 1e-4 on
    # the innermost cell, and the rate departs from that reading by the area ratio
    at_centroid = -4.0 * np.pi * centroid**2 * current
    assert (centroid[0] / middle[0]) ** 2 - 1.0 > 1e-4
    assert np.max(np.abs(mdot / at_centroid - 1.0)) > 1e-4
    close(mdot / at_centroid, (middle / centroid) ** 2, "area ratio")


@pytest.mark.parametrize("spacing", ["linear", "log"])
def test_magnetized_line_keeps_its_area_at_the_volume_centroid(tmp_path, spacing):
    data, fields, edges = line(tmp_path, "rmhd", (-0.1, 0.055, 0.045), spacing)
    middle, centroid = 0.5 * (edges[:-1] + edges[1:]), centroid_r(edges)
    mdot, cert = accretion_from_checkpoint(data)
    close(mdot, -4.0 * np.pi * centroid**2 * radial_mass_current(data), "mdot")
    assert np.max(np.abs(mdot / (-4.0 * np.pi * middle**2 * radial_mass_current(data)) - 1.0)) > 1e-4
    # each reported radius is a centroid, to the rounding of the stored log edges
    for radius in cert["actual_radii"]:
        assert np.min(np.abs(centroid / radius - 1.0)) <= ROUNDING and np.min(np.abs(middle / radius - 1.0)) > 1e-5


@pytest.mark.parametrize("velocity", [(-0.1, 0.02), (-0.1, 0.02, 0.065), (-0.1, 0.0, 0.0)])
def test_gas_plane_uses_every_stored_component(tmp_path, velocity):
    data, fields, edges = plane(tmp_path, "rhd", velocity)
    assert data.get_field("rho").shape == (10, 12)
    middle_r = (0.5 * (edges[0][:-1] + edges[0][1:]))[None, :]
    middle_theta = (0.5 * (edges[1][:-1] + edges[1][1:]))[:, None]
    u_r, lorentz = u_r_closed_form(stored(fields), middle_r, middle_theta)
    current = radial_mass_current(data)
    close(current, fields["rho"] * u_r, "current")
    close(data.get_field("W"), lorentz, "W")
    mdot, _ = accretion_from_checkpoint(data)
    area = middle_r**2 * np.sin(middle_theta) * np.diff(edges[1])[:, None]
    close(mdot, -2.0 * np.pi * np.sum(area * current, axis=0), "mdot")
    # negative control: the centroid area reads another rate on every shell
    other = centroid_r(edges[0])[None, :] ** 2 * np.sin(middle_theta) * np.diff(edges[1])[:, None]
    assert np.min(np.abs(-2.0 * np.pi * np.sum(other * current, axis=0) / mdot - 1.0)) > 1e-4
    if len(velocity) == 3 and velocity[2]:
        # the azimuthal motion carries more than 10% of the rate
        without, _ = u_r_closed_form([fields["v1"], fields["v2"], 0.0], middle_r, middle_theta)
        partial = -2.0 * np.pi * np.sum(area * fields["rho"] * without, axis=0)
        assert np.max(np.abs(partial / mdot - 1.0)) > 0.1


def test_magnetized_plane_reads_its_metric_at_the_volume_centroid(tmp_path):
    data, fields, edges = plane(tmp_path, "rmhd", (-0.1, 0.02, 0.065))
    r = centroid_r(edges[0])[None, :]
    theta = centroid_theta(edges[1])[:, None]
    u_r, _ = u_r_closed_form(stored(fields), r, theta)
    close(radial_mass_current(data), fields["rho"] * u_r, "current")
    middle, _ = u_r_closed_form(stored(fields), r, (0.5 * (edges[1][:-1] + edges[1][1:]))[:, None])
    assert np.max(np.abs(middle / u_r - 1.0)) > 1e-5


def test_a_recorded_background_and_an_override_agree(tmp_path):
    # a checkpoint that records no background reads as flat; the chart and the mass
    # passed by the caller give the rate of the checkpoint that records them
    recorded, _, _ = line(tmp_path, "rmhd", (-0.1, 0.055, 0.045))
    bare, _, _ = line(tmp_path, "rmhd", (-0.1, 0.055, 0.045), name="bare.h5", spacetime=None, mass=None)
    assert bare.metadata.spacetime == "minkowski"
    with pytest.raises(ValueError, match="chart 'minkowski' unsupported"):
        accretion_from_checkpoint(bare)
    expected, _ = accretion_from_checkpoint(recorded)
    overridden, _ = accretion_from_checkpoint(bare, spacetime="schwarzschild_ks", mass=MASS)
    assert np.array_equal(expected, overridden)


# -----------------------------------------------------------------------------
# missing components
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "missing, pattern",
    [
        # a gap in the stored names is reported with the names found
        ("v2", r"level 0 stores v1, v3; a rmhd level on 1 grid axis stores 3 velocity components"),
        # a vector that stops short is reported by the component it lacks
        ("v3", r"needs base field 'v3'.*its layout holds v1, v2, v3"),
    ],
)
def test_a_magnetized_line_without_a_transverse_component_fails_by_name(tmp_path, missing, pattern):
    shape = (16,)
    fields = {"rho": 1.0, "p": 0.1, "v1": -0.1, "v2": 0.055, "v3": 0.045, "b1": 0.03, "b2": 0.0, "b3": 0.0}
    del fields[missing]
    path = write_state(tmp_path, "rmhd", "spherical", [BOUNDS_R], shape, fields, spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA)
    data = load(path)
    for reducer in (accretion_from_checkpoint, radial_mass_current):
        with pytest.raises(CheckpointIntegrityError, match=pattern):
            reducer(data)
    # the scalar fields of the same checkpoint read
    assert data.get_field("rho").shape == shape


def test_a_gas_plane_without_the_component_its_momenta_name_fails_by_name(tmp_path):
    cells = (12, 10)
    fields = {"rho": 1.0, "p": 0.1, "v1": -0.1, "v2": 0.02}
    conserved = {key: 1.0 for key in ("den", "m1", "m2", "m3", "nrg")}
    path = write_state(
        tmp_path, "rhd", "spherical", [BOUNDS_R, BOUNDS_THETA], cells, fields,
        conserved=conserved, spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA,
    )
    with pytest.raises(CheckpointIntegrityError, match="needs base field 'v3'"):
        accretion_from_checkpoint(load(path))


def test_a_contradicted_velocity_layout_fails_with_the_names_found(tmp_path):
    cells = (12, 10)
    fields = {"rho": 1.0, "p": 0.1, "v1": -0.1, "v2": 0.02, "v3": 0.065}
    conserved = {key: 1.0 for key in ("den", "m1", "m3", "nrg")}
    path = write_state(
        tmp_path, "rhd", "spherical", [BOUNDS_R, BOUNDS_THETA], cells, fields,
        conserved=conserved, spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA,
    )
    with pytest.raises(CheckpointIntegrityError, match="stores v1, v2, v3 and conserves m1, m3"):
        accretion_from_checkpoint(load(path))


# -----------------------------------------------------------------------------
# layouts
# -----------------------------------------------------------------------------
def cartesian_box(tmp_path, cells, name="box.h5"):
    half = 8.0
    shape = cells[::-1]
    fields = {"rho": varying(shape, 1.0, 1), "p": 0.1, "v1": 0.01, "v2": -0.01, "v3": 0.02}
    path = write_state(
        tmp_path, "rhd", "cartesian", [(-half, half)] * 3, cells, fields,
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name=name,
    )
    return load(path)


@pytest.mark.parametrize("n_phi, cells", [(256, (8, 8, 8)), (8, (8, 8, 8)), (12, (12, 10, 8))])
def test_the_ring_reducer_refuses_a_box_on_three_axes(tmp_path, n_phi, cells):
    # the sample count equal to the leading array dimension broadcasts against the
    # stored arrays; the refusal comes from the layout, before any field is read
    data = cartesian_box(tmp_path, cells)
    assert data.get_field("rho").shape == cells[::-1]
    with pytest.raises(ValueError, match=r"two-axis cartesian kerr-schild slice \(x, y\).*grid axes=3"):
        ring_accretion_from_checkpoint(data, n_phi=n_phi)
    with pytest.raises(ValueError, match=r"two-axis cartesian kerr-schild slice \(x, y\).*grid axes=3"):
        ring_accretion_from_checkpoint(data, n_phi=n_phi, radii=[2.5, 3.5])


def test_the_ring_arrays_are_a_two_axis_slice():
    centers = (np.arange(8) + 0.5) * 2.0 - 8.0
    cube = np.ones((8, 8, 8))
    with pytest.raises(ValueError, match=r"rho has shape \(8, 8, 8\).*two-axis cartesian slice"):
        ring_accretion_rate(cube, cube, cube, centers, centers, MASS, [2.5, 3.5], n_phi=8)
    square = np.ones((8, 8))
    with pytest.raises(ValueError, match=r"v_y has shape \(8, 8, 8\)"):
        ring_accretion_rate(square, square, cube, centers, centers, MASS, [2.5, 3.5], n_phi=8)


def test_the_spherical_reducer_refuses_other_charts_and_three_axes(tmp_path):
    cells = (7, 5)
    fields = {"rho": 1.0, "p": 0.1, "v1": -0.1, "v2": 0.01, "v3": 0.02}
    cylindrical = write_state(
        tmp_path, "rhd", "cylindrical", [(4.0, 10.0), (-3.0, 3.0)], cells, fields,
        cyl_plane="rz", spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name="cyl.h5",
    )
    for reducer in (accretion_from_checkpoint, radial_mass_current):
        with pytest.raises(ValueError, match=r"spherical checkpoint on \(r\) or \(r, theta\).*coords=cylindrical, grid axes=2"):
            reducer(load(cylindrical))
    with pytest.raises(ValueError, match=r"spherical checkpoint on \(r\) or \(r, theta\).*coords=cartesian, grid axes=3"):
        accretion_from_checkpoint(cartesian_box(tmp_path, (8, 8, 8)))
    shell = write_state(
        tmp_path, "rhd", "spherical", [BOUNDS_R, BOUNDS_THETA, (0.0, 2.0 * np.pi)], (6, 5, 4), fields,
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name="shell.h5",
    )
    with pytest.raises(ValueError, match=r"coords=spherical, grid axes=3"):
        accretion_from_checkpoint(load(shell))


def test_a_kerr_checkpoint_stays_outside_the_reducers(tmp_path):
    cells = (12, 10)
    fields = {"rho": 1.0, "p": 0.1, "v1": -0.1, "v2": 0.02, "v3": 0.001}
    path = write_state(
        tmp_path, "rhd", "spherical", [BOUNDS_R, BOUNDS_THETA], cells, fields,
        spacetime="kerr_ks", mass=MASS, spin=0.5, gamma=GAMMA,
    )
    with pytest.raises(ValueError, match="chart 'kerr_ks' unsupported"):
        accretion_from_checkpoint(load(path))
    with pytest.raises(ValueError, match="two-axis cartesian kerr-schild slice"):
        ring_accretion_from_checkpoint(load(path))


# -----------------------------------------------------------------------------
# certificates
# -----------------------------------------------------------------------------
def test_a_certificate_reports_requested_and_actual_radii(tmp_path):
    data, _, edges = line(tmp_path, "rhd", (-0.1,))
    middle = 0.5 * (edges[:-1] + edges[1:])
    mdot, cert = accretion_from_checkpoint(data, radii=[4.0, 6.1, 8.9])
    assert cert["requested_radii"] == [4.0, 6.1, 8.9]
    shells = [int(np.argmin(np.abs(middle - radius))) for radius in (4.0, 6.1, 8.9)]
    assert cert["actual_radii"] == [float(middle[shell]) for shell in shells]
    assert list(cert["samples"].values()) == [float(mdot[shell]) for shell in shells]
    # each actual radius is the midpoint of the cell that holds the requested one
    for requested, shell in zip(cert["requested_radii"], shells):
        assert edges[shell] <= requested <= edges[shell + 1]
    values = np.array(list(cert["samples"].values()))
    assert cert["relative_spread"] == (values.max() - values.min()) / abs(values.mean())
    # the default request selects four shells, each once
    _, default = accretion_from_checkpoint(data)
    assert len(set(default["actual_radii"])) == 4 and default["requested_radii"] == default["actual_radii"]


@pytest.mark.parametrize(
    "radii, pattern",
    [
        ([20.0, 25.0, 30.0], r"extraction radius 20.0 lies outside the measurable domain \[3.0, 9.0\]"),
        ([4.0, 9.5], r"extraction radius 9.5 lies outside the measurable domain"),
        ([2.9, 5.0], r"extraction radius 2.9 lies outside the measurable domain"),
        ([5.001, 5.002, 5.003], r"extraction radii 5.001 and 5.002 select the same shell"),
        ([4.0, 6.0, 4.01], r"extraction radii 4.0 and 4.01 select the same shell"),
        ([4.0, np.nan], r"extraction radius nan is not finite"),
        ([np.inf, 5.0], r"extraction radius inf is not finite"),
        ([5.0], r"compares two or more shells"),
        ([], r"compares two or more shells"),
    ],
)
def test_a_request_without_two_independent_shells_inside_the_grid_is_refused(tmp_path, radii, pattern):
    data, fields, edges = line(tmp_path, "rhd", (-0.1,))
    with pytest.raises(ValueError, match=pattern):
        accretion_from_checkpoint(data, radii=radii)
    with pytest.raises(ValueError, match=pattern):
        shell_accretion(fields["rho"], [fields["v1"]], edges, None, MASS, "schwarzschild_ks", radii=radii)


def test_duplicate_shells_gave_a_zero_spread_before():
    # the premise of the refusal: three radii inside one cell select one shell, whose
    # spread against itself is zero whatever the flow
    r = np.linspace(3.2, 8.8, 16)
    mdot = 100.0 * r
    shells = {int(np.argmin(np.abs(r - radius))) for radius in (5.001, 5.002, 5.003)}
    assert len(shells) == 1
    assert (mdot.max() - mdot.min()) / mdot.mean() > 0.9
    with pytest.raises(ValueError, match="select the same shell"):
        rex_invariance(mdot, r, [5.001, 5.002, 5.003])


def test_a_radius_between_the_two_conventions_selects_the_shell_of_the_regime(tmp_path):
    cells, inner = 6, 1
    edges = np.linspace(*BOUNDS_R, cells + 1)
    middle, centroid = 0.5 * (edges[:-1] + edges[1:]), centroid_r(edges)
    # nearest midpoint changes at the half-way point of two midpoints, a cell edge on a
    # linear grid; nearest centroid changes farther out
    turn = 0.5 * (middle[inner] + middle[inner + 1]), 0.5 * (centroid[inner] + centroid[inner + 1])
    assert turn[1] - turn[0] > 1e-3, turn
    radius = 0.5 * (turn[0] + turn[1])
    assert int(np.argmin(np.abs(middle - radius))) == inner + 1 and int(np.argmin(np.abs(centroid - radius))) == inner
    far = float(middle[-1])
    gas, _, _ = line(tmp_path, "rhd", (-0.1,), cells=cells, name="gas.h5")
    mdot, cert = accretion_from_checkpoint(gas, radii=[radius, far])
    assert cert["requested_radii"] == [radius, far]
    assert cert["actual_radii"] == [float(middle[inner + 1]), float(middle[-1])]
    assert cert["samples"][float(middle[inner + 1])] == float(mdot[inner + 1])
    magnetized, _, _ = line(tmp_path, "rmhd", (-0.1, 0.055, 0.045), cells=cells, name="magnetized.h5")
    mdot, cert = accretion_from_checkpoint(magnetized, radii=[radius, far])
    assert cert["requested_radii"] == [radius, far]
    assert cert["actual_radii"] == [float(centroid[inner]), float(centroid[-1])]
    assert cert["samples"][float(centroid[inner])] == float(mdot[inner])
    # the default radii of each file are radii of its own convention
    assert set(accretion_from_checkpoint(gas)[1]["actual_radii"]) <= {float(value) for value in middle}
    assert set(accretion_from_checkpoint(magnetized)[1]["actual_radii"]) <= {float(value) for value in centroid}


def test_a_grid_of_one_shell_has_no_default_certificate(tmp_path):
    data, _, _ = line(tmp_path, "rhd", (-0.1,), cells=1)
    with pytest.raises(ValueError, match="compares two or more shells"):
        accretion_from_checkpoint(data)
    # three shells give three default radii, each once
    data, _, _ = line(tmp_path, "rhd", (-0.1,), cells=3, name="three.h5")
    _, cert = accretion_from_checkpoint(data)
    assert len(cert["actual_radii"]) == len(set(cert["actual_radii"])) >= 2


# -----------------------------------------------------------------------------
# rings
# -----------------------------------------------------------------------------
def slice_fields(n=64, half=8.0):
    centers = (np.arange(n) + 0.5) * (2.0 * half / n) - half
    x, y = centers[None, :], centers[:, None]
    r = np.sqrt(x * x + y * y)
    return centers, {"rho": 1.0 + 0.1 * np.cos(x) * np.cos(y), "v1": -0.1 * x / r, "v2": -0.1 * y / r}


@pytest.mark.parametrize(
    "radii, pattern",
    [
        ([5.0, 6.5, 10.0, 20.0], r"ring of radius 10.0 leaves the cell centers.*largest ring about the origin has radius 7.875"),
        ([5.0, 7.9], r"ring of radius 7.9 leaves the cell centers"),
        ([5.0, np.nan], r"ring radius nan is not finite and positive"),
        ([np.inf, 5.0], r"ring radius inf is not finite and positive"),
        ([0.0, 5.0], r"ring radius 0.0 is not finite and positive"),
        ([-3.0, 5.0], r"ring radius -3.0 is not finite and positive"),
    ],
)
def test_a_ring_outside_the_cell_centers_is_refused(tmp_path, radii, pattern):
    centers, fields = slice_fields()
    with pytest.raises(ValueError, match=pattern):
        ring_accretion_rate(fields["rho"], fields["v1"], fields["v2"], centers, centers, MASS, radii)
    path = write_state(
        tmp_path, "rhd", "cartesian", [(-8.0, 8.0)] * 2, (64, 64), {**fields, "p": 0.1},
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA,
    )
    with pytest.raises(ValueError, match=pattern):
        ring_accretion_from_checkpoint(load(path), radii=radii)


def test_the_largest_ring_is_sampled_and_duplicate_rings_are_refused(tmp_path):
    centers, fields = slice_fields()
    path = write_state(
        tmp_path, "rhd", "cartesian", [(-8.0, 8.0)] * 2, (64, 64), {**fields, "p": 0.1},
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA,
    )
    data = load(path)
    mdot, cert = ring_accretion_from_checkpoint(data, radii=[3.0, 7.875])
    assert np.all(np.isfinite(mdot)) and cert["requested_radii"] == cert["actual_radii"] == [3.0, 7.875]
    with pytest.raises(ValueError, match="extraction radii 3.0 and 3.0 select the same shell"):
        ring_accretion_from_checkpoint(data, radii=[3.0, 3.0, 5.0])
    with pytest.raises(ValueError, match="compares two or more shells"):
        ring_accretion_from_checkpoint(data, radii=[3.0])
    # the default rings of a box whose half width is below three horizon radii leave it
    small = write_state(
        tmp_path, "rhd", "cartesian", [(-2.5, 2.5)] * 2, (64, 64), {**fields, "p": 0.1},
        spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name="small.h5",
    )
    with pytest.raises(ValueError, match="leaves the cell centers"):
        ring_accretion_from_checkpoint(load(small))


def test_the_ring_lorentz_factor_carries_the_velocity_across_the_slice(tmp_path):
    # W = 1 / sqrt(1 - v.v - 2H (v.l)^2) with l in the slice: v_z adds its square
    x, y, mass = np.array([2.1, -1.5]), np.array([0.3, 2.0]), MASS
    r = np.hypot(x, y)
    v_x, v_y, v_z = -0.2 * x / r, -0.2 * y / r, np.array([0.5, -0.4])
    radial = (v_x * x + v_y * y) / r
    expected = 1.0 / np.sqrt(1.0 - v_x**2 - v_y**2 - v_z**2 - 2.0 * mass / r * radial**2)
    _, _, lorentz = cartesian_ks_u_xy(v_x, v_y, x, y, mass, v_z)
    close(lorentz, expected, "W")
    _, _, in_plane = cartesian_ks_u_xy(v_x, v_y, x, y, mass)
    assert np.min(lorentz / in_plane - 1.0) > 0.05
    # a two-axis gas that stores v_z brings it to the rings
    centers, fields = slice_fields()
    paths = {}
    for label, extra in (("two", {}), ("three", {"v3": 0.5})):
        paths[label] = write_state(
            tmp_path, "rhd", "cartesian", [(-8.0, 8.0)] * 2, (64, 64), {**fields, "p": 0.1, **extra},
            spacetime="schwarzschild_ks", mass=MASS, gamma=GAMMA, name=f"{label}.h5",
        )
    two, _ = ring_accretion_from_checkpoint(load(paths["two"]), radii=[3.0, 5.0])
    three, _ = ring_accretion_from_checkpoint(load(paths["three"]), radii=[3.0, 5.0])
    direct = ring_accretion_rate(
        fields["rho"], fields["v1"], fields["v2"], centers, centers, MASS, [3.0, 5.0], v_z=0.5 + 0.0 * fields["rho"]
    )
    assert np.array_equal(three, direct)
    assert np.min(three / two - 1.0) > 0.1


# -----------------------------------------------------------------------------
# a spherical line through the array reducer
# -----------------------------------------------------------------------------
def test_a_line_takes_its_three_components_on_the_equator():
    r = np.array([3.0, 4.5, 6.0, 8.0])
    rho = np.array([1.0, 0.8, 0.7, 0.5])
    v = [np.array([-0.2, -0.15, -0.1, -0.05]), np.array([0.05, 0.04, 0.03, 0.02]), np.array([0.06, 0.05, 0.02, 0.03])]
    # by hand at theta = pi / 2: gamma_rr = 1 + 2M/r, gamma_thth = gamma_phph = r^2
    h = 1.0 + 2.0 * MASS / r
    lorentz = 1.0 / np.sqrt(1.0 - h * v[0] ** 2 - r**2 * v[1] ** 2 - r**2 * v[2] ** 2)
    current = rho * lorentz * (v[0] - 2.0 * MASS / (r * np.sqrt(h)))
    expected = -4.0 * np.pi * r**2 * current
    close(accretion_rate(rho, v, r, None, MASS), expected, "three components")
    close(accretion_rate(rho, v, r, 0.5 * np.pi, MASS), expected, "the equator named")
    # the transverse motion carries 2.4% to 4.4% of the rate on these shells, eleven
    # orders above the rounding the agreement is held to
    radial_only = accretion_rate(rho, v[:1], r, None, MASS)
    slow = 1.0 / np.sqrt(1.0 - h * v[0] ** 2)
    close(radial_only, -4.0 * np.pi * r**2 * rho * slow * (v[0] - 2.0 * MASS / (r * np.sqrt(h))), "one component")
    assert np.min(np.abs(radial_only / expected - 1.0)) > 0.02
    # vanishing transverse components leave the one-component rate, with two and with three
    zero = np.zeros_like(r)
    assert np.array_equal(accretion_rate(rho, [v[0], zero], r, None, MASS), radial_only)
    assert np.array_equal(accretion_rate(rho, [v[0], zero, zero], r, None, MASS), radial_only)
    # the vertex form of the same line
    edges = np.linspace(3.0, 9.0, 5)
    rate, _ = shell_accretion(rho, v, edges, None, MASS, "schwarzschild_ks")
    centroid = centroid_r(edges)
    hc = 1.0 + 2.0 * MASS / centroid
    wc = 1.0 / np.sqrt(1.0 - hc * v[0] ** 2 - centroid**2 * (v[1] ** 2 + v[2] ** 2))
    close(rate, -4.0 * np.pi * centroid**2 * rho * wc * (v[0] - 2.0 * MASS / (centroid * np.sqrt(hc))), "vertex form")


def test_the_polar_angle_stays_required_where_the_layout_is_open():
    r = np.array([3.0, 4.0])
    v = [np.full(2, -0.1), np.zeros(2), np.full(2, 0.05)]
    # the generic conversion knows no layout: v^phi without its polar angle is refused
    with pytest.raises(ValueError, match="v\\^phi present but theta not supplied"):
        coordinate_u_r(v, r, MASS, "schwarzschild_ks")
    # a plane without its polar centers is refused
    plane_v = [np.full((2, 3), -0.1), np.zeros((2, 3)), np.full((2, 3), 0.05)]
    with pytest.raises(ValueError, match="2D rho requires theta cell centers"):
        accretion_rate(np.ones((2, 3)), plane_v, r, None, MASS)
    # a plane with them: the rate of each shell by hand, sin^2(theta) in the norm
    theta, dtheta = np.array([0.9, 1.5, 2.1]), 0.6
    rate = accretion_rate(np.ones((2, 3)), plane_v, r, theta, MASS, dtheta=dtheta)
    h = (1.0 + 2.0 * MASS / r)[:, None]
    lorentz = 1.0 / np.sqrt(1.0 - h * 0.01 - (r[:, None] * np.sin(theta)[None, :]) ** 2 * 0.0025)
    u_r = lorentz * (-0.1 - 2.0 * MASS / (r[:, None] * np.sqrt(h)))
    close(rate, -2.0 * np.pi * np.sum(u_r * r[:, None] ** 2 * np.sin(theta)[None, :] * dtheta, axis=1), "plane")


# -----------------------------------------------------------------------------
# rings on graded axes
# -----------------------------------------------------------------------------
UNIFORM = np.arange(-6.0, 7.0)
GRADED = np.array([-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
# gas at rest against the normal observer with a density linear in one coordinate: the
# linear part integrates to zero around the ring, leaving 4 pi M / sqrt(1 + 2M/r) r / M
RING_AT_REST = 4.0 * np.pi / np.sqrt(1.0 + 2.0 / 3.0)


@pytest.mark.parametrize("graded", ["x", "y", "both", "neither"])
@pytest.mark.parametrize("slope", ["x", "y"])
def test_a_ring_interpolates_between_the_actual_centers(graded, slope):
    xc = GRADED if graded in ("x", "both") else UNIFORM
    yc = GRADED if graded in ("y", "both") else UNIFORM
    assert np.ptp(np.diff(GRADED)) == 1.0 and np.ptp(np.diff(UNIFORM)) == 0.0
    xx, yy = np.meshgrid(xc, yc)
    rho = 1.0 + (xx if slope == "x" else yy) / 10.0
    zero = np.zeros_like(rho)
    assert rho.shape == (len(yc), len(xc))
    rate = ring_accretion_rate(rho, zero, zero, xc, yc, 1.0, [3.0])[0]
    assert abs(rate / RING_AT_REST - 1.0) < 1e-13, (graded, slope, rate)
    # the first spacing of the graded axis taken for every interval puts the point x = 3
    # at index 4.5, between the centers -1 and 0: the field read at -0.5
    assert (3.0 - GRADED[0]) / (GRADED[1] - GRADED[0]) == 4.5 and np.interp(4.5, np.arange(len(GRADED)), GRADED) == -0.5


def test_a_ring_through_the_final_center_reads_the_final_cells():
    # the largest ring touches the last center of each axis at phi = 0 and pi / 2 with an
    # even sample count shifted by half a step, so sample the helper there directly
    from simbi.reader.gr_accretion import _bilinear, _bracket

    lower, fraction = _bracket(GRADED, np.array([6.0, -6.0, 5.0, 4.0, 3.5]))
    assert lower.tolist() == [9, 0, 9, 9, 8] and fraction.tolist() == [1.0, 0.0, 0.5, 0.0, 0.5]
    xx, yy = np.meshgrid(GRADED, UNIFORM)
    field = 2.0 * xx - 3.0 * yy + 0.5 * xx * yy
    xs, ys = np.array([6.0, -6.0, 5.0, 6.0]), np.array([6.0, -6.0, 6.0, -5.5])
    assert np.array_equal(_bilinear(field, GRADED, UNIFORM, xs, ys), 2.0 * xs - 3.0 * ys + 0.5 * xs * ys)
    # the ring of the largest radius on a graded grid
    rho = 1.0 + xx / 10.0
    zero = np.zeros_like(rho)
    rate = ring_accretion_rate(rho, zero, zero, GRADED, UNIFORM, 1.0, [6.0])[0]
    assert abs(rate / (4.0 * np.pi / np.sqrt(1.0 + 2.0 / 6.0)) - 1.0) < 1e-13


@pytest.mark.parametrize(
    "xc, yc, pattern",
    [
        (np.array([-6.0, np.nan, 6.0]), np.array([-6.0, 0.0, 6.0]), "xc holds a center that is not finite"),
        (np.array([-6.0, 0.0, 6.0]), np.array([-6.0, 0.0, np.inf]), "yc holds a center that is not finite"),
        (np.array([6.0, 0.0, -6.0]), np.array([-6.0, 0.0, 6.0]), "xc does not ascend strictly"),
        (np.array([-6.0, 0.0, 6.0]), np.array([-6.0, 6.0, 6.0]), "yc does not ascend strictly"),
        (np.array([-6.0, 3.0, 0.0, 6.0]), np.array([-6.0, 0.0, 6.0]), "xc does not ascend strictly"),
        (np.array([0.0]), np.array([-6.0, 0.0, 6.0]), "xc has shape \\(1,\\)"),
        (np.array([-6.0, 0.0, 6.0]), np.array([]), "yc has shape \\(0,\\)"),
        (np.array([[-6.0, 0.0, 6.0]]), np.array([-6.0, 0.0, 6.0]), "xc has shape \\(1, 3\\)"),
    ],
)
def test_an_axis_that_is_no_ascending_line_of_centers_is_refused(xc, yc, pattern):
    shape = (yc.shape[-1] if yc.ndim else 0, xc.shape[-1] if xc.ndim else 0)
    field = np.ones(shape)
    with pytest.raises(ValueError, match=pattern):
        ring_accretion_rate(field, field, field, xc, yc, 1.0, [3.0])


@pytest.mark.parametrize("n_phi", [0, 1, 2, -8, 8.0, 2.5, True, "16", None])
def test_a_ring_takes_an_integer_count_of_three_or_more_samples(n_phi):
    xx, _ = np.meshgrid(UNIFORM, UNIFORM)
    field = np.ones_like(xx)
    with pytest.raises(ValueError, match="integer count of three or more samples"):
        ring_accretion_rate(field, 0.0 * field, 0.0 * field, UNIFORM, UNIFORM, 1.0, [3.0], n_phi=n_phi)
    # three samples and a numpy integer count are counts
    for count in (3, np.int64(64)):
        assert np.isfinite(ring_accretion_rate(field, 0.0 * field, 0.0 * field, UNIFORM, UNIFORM, 1.0, [3.0], n_phi=count)[0])


# -----------------------------------------------------------------------------
# the identity of the horizon of a ledger
# -----------------------------------------------------------------------------
def ledger_file(tmp_path, name="ledger.h5", *, spacetime="schwarzschild_ks", coords="cartesian", mass=(0.0,), kinds=None,
                position=None, drop=(), short=(), metadata=True, bodies=True, **columns):
    """a file with the `bodies` group and the metadata the ledger reader consults. body
    ii holds the rates (60 + ii, -4 - ii) and the totals (9 + ii, -0.6 - ii)."""
    import h5py

    count = len(mass)
    path = tmp_path / name
    values = {
        "mass": np.asarray(mass, dtype=float),
        "accretion_rate": 60.0 + np.arange(count),
        "accretion_energy_rate": -4.0 - np.arange(count),
        "total_accreted_mass": 9.0 + np.arange(count),
        "total_accreted_energy": -0.6 - np.arange(count),
        "position": np.zeros((count, 3)) if position is None else np.asarray(position, dtype=float),
        "velocity": np.zeros((count, 3)),
    }
    values.update({key: np.asarray(value, dtype=float) for key, value in columns.items()})
    with h5py.File(path, "w") as fh:
        if metadata:
            meta = fh.create_group("metadata")
            if spacetime is not None:
                meta.attrs["spacetime"] = spacetime
            meta.attrs["coord_system"] = coords
        if bodies:
            group = fh.create_group("bodies")
            group.attrs["n_bodies"] = np.uint64(count)
            for key, value in values.items():
                if key not in drop:
                    group.create_dataset(key, data=value[:-1] if key in short else value)
            for index, kind in enumerate(kinds or ()):
                if kind is not None:
                    group.attrs[f"kind_{index}"] = kind
    return str(path)


def test_a_recorded_horizon_is_read_by_its_kind(tmp_path):
    path = ledger_file(tmp_path, kinds=["horizon"])
    assert horizon_identity(path) == {
        "index": 0, "basis": "recorded", "mdot": 60.0, "edot": -4.0, "total_accreted_mass": 9.0, "total_accreted_energy": -0.6,
    }
    assert horizon_ledger(path) == {"mdot": 60.0, "edot": -4.0, "total_accreted_mass": 9.0, "total_accreted_energy": -0.6}
    # the horizon behind another massless body: the kind selects it, where the least mass
    # selects body 0
    path = ledger_file(tmp_path, "second.h5", mass=(0.0, 0.0), kinds=["passive", "horizon"], spacetime="kerr_ks")
    assert int(np.argmin([0.0, 0.0])) == 0
    assert horizon_identity(path)["index"] == 1 and horizon_ledger(path)["mdot"] == 61.0
    series = horizon_ledger_series([ledger_file(tmp_path, "first.h5", kinds=["horizon"]), path])
    assert series["mdot"].tolist() == [60.0, 61.0] and series["total_accreted_energy"].tolist() == [-0.6, -1.6]


def test_a_file_without_recorded_kinds_holds_its_horizon_as_its_only_body(tmp_path):
    identity = horizon_identity(ledger_file(tmp_path))
    assert (identity["index"], identity["basis"], identity["total_accreted_mass"]) == (0, "legacy", 9.0)


@pytest.mark.parametrize(
    "options, error, pattern",
    [
        (dict(bodies=False), ValueError, "has no bodies group"),
        (dict(spacetime="minkowski", mass=(2.0 / 3.0, 1.0 / 3.0)), ValueError, "records the background 'minkowski' on the 'cartesian' chart"),
        (dict(spacetime="minkowski", kinds=["horizon"]), ValueError, "records the background 'minkowski'"),
        (dict(spacetime=None), ValueError, "records the background 'unrecorded'"),
        (dict(metadata=False), ValueError, "records the background 'unrecorded'"),
        (dict(coords="spherical"), ValueError, "on the 'spherical' chart"),
        (dict(mass=(0.0, 0.0)), ValueError, "records no body kinds and holds 2 bodies"),
        (dict(mass=(1.0,)), ValueError, "body 0 has mass 1.0; a horizon is massless"),
        (dict(position=[[0.5, 0.0, 0.0]]), ValueError, "only body has the position \\[0.5, 0.0, 0.0\\]"),
        (dict(velocity=[[0.0, 0.1, 0.0]]), ValueError, "only body has the velocity"),
        (dict(kinds=["black_hole"]), ValueError, "0 of them a horizon"),
        (dict(mass=(0.0, 0.0), kinds=["horizon", "horizon"]), ValueError, "2 of them a horizon"),
        (dict(mass=(0.5,), kinds=["horizon"]), ValueError, "body 0 has mass 0.5"),
        (dict(mass=(0.0, 0.0), kinds=["horizon", None]), CheckpointIntegrityError, "records the kind of some bodies only"),
        (dict(drop=("accretion_energy_rate",)), CheckpointIntegrityError, "lacks the bodies datasets \\['accretion_energy_rate'\\]"),
        (dict(mass=(0.0, 0.0), kinds=["passive", "horizon"], short=("total_accreted_mass",)), CheckpointIntegrityError, "unequal length"),
        (dict(kinds=["horizon"], accretion_rate=[np.nan]), CheckpointIntegrityError, "accretion_rate of the horizon is nan"),
        (dict(mass=()), ValueError, "holds no body"),
    ],
)
def test_a_file_without_an_identified_horizon_is_refused_by_name(tmp_path, options, error, pattern):
    path = ledger_file(tmp_path, **options)
    for reader in (horizon_identity, horizon_ledger, lambda name: horizon_ledger_series([ledger_file(tmp_path, "good.h5", kinds=["horizon"]), name])):
        with pytest.raises(error, match=pattern):
            reader(path)
