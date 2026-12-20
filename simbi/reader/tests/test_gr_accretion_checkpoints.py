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
# - the area of the spherical reducer is taken at the volume-centroid radius, so
#   Mdot = -4 pi r_c^2 rho u^r on a line: the metric sample and the quadrature
#   are separate, each asserted on its own
# - a stored component the layout names and the file lacks fails by name
# - the ring reducer carries the velocity component across its slice
# =============================================================================

import numpy as np
import pytest

from simbi.reader import frames
from simbi.reader.adapter import SimData
from simbi.reader.computation import CheckpointIntegrityError, stored_valencia_frame
from simbi.reader.gr_accretion import (
    accretion_from_checkpoint,
    cartesian_ks_u_xy,
    radial_mass_current,
    ring_accretion_from_checkpoint,
    ring_accretion_rate,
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
def test_gas_line_reads_its_metric_at_the_midpoint_and_its_area_at_the_centroid(tmp_path, spacing):
    data, fields, edges = line(tmp_path, "rhd", (-0.1,), spacing)
    middle, centroid = 0.5 * (edges[:-1] + edges[1:]), centroid_r(edges)
    u_r, lorentz = u_r_closed_form(stored(fields), middle, 0.5 * np.pi)
    current = radial_mass_current(data)
    close(current, fields["rho"] * u_r, "current")
    assert np.array_equal(frames.eulerian_lorentz(*stored_valencia_frame(data)), data.get_field("W"))
    # metric sample: the current at the centroid radius departs by more than 1e-5
    elsewhere, _ = u_r_closed_form(stored(fields), centroid, 0.5 * np.pi)
    assert np.max(np.abs(elsewhere / u_r - 1.0)) > 1e-5
    # quadrature: the area 4 pi r^2 at the centroid radius, which is larger than the
    # area at the midpoint by more than 1e-4 on the innermost cell
    mdot, _ = accretion_from_checkpoint(data)
    close(mdot, -4.0 * np.pi * centroid**2 * current, "mdot")
    assert (centroid[0] / middle[0]) ** 2 - 1.0 > 1e-4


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
    area = centroid_r(edges[0])[None, :] ** 2 * np.sin(middle_theta) * np.diff(edges[1])[:, None]
    close(mdot, -2.0 * np.pi * np.sum(area * current, axis=0), "mdot")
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
# the ring reducer
# -----------------------------------------------------------------------------
def slice_fields(n=64, half=8.0):
    centers = (np.arange(n) + 0.5) * (2.0 * half / n) - half
    x, y = centers[None, :], centers[:, None]
    r = np.sqrt(x * x + y * y)
    return centers, {"rho": 1.0 + 0.1 * np.cos(x) * np.cos(y), "v1": -0.1 * x / r, "v2": -0.1 * y / r}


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
