# =============================================================================
# test_derived_quantity_example.py
#
# the verification of one derived quantity, written as the pattern for the next
# one: the lab-frame magnetic energy density `emag` = B^2 / 2.
# - its declaration states the fields it reads and its basis
# - a state with a closed-form answer on a flat chart
# - a state that separates the definition from its nearest wrong form: on the
#   schwarzschild (R, z) plane the stored B^phi is a coordinate component, so
#   B^2 = g_phiphi (B^phi)^2 = R^2 (B^phi)^2, and the plain sum of squares is
#   R^2 times too small
# - the same function on the kerr (r, theta) plane, where the spatial metric
#   has the off-diagonal gamma_r_phi = -a sin^2(theta) (1 + 2 M r / Sigma):
#   B^2 gains the cross term 2 gamma_r_phi B^r B^phi, which changes sign with
#   the spin
# - a checkpoint that lacks a field the declaration names fails with the name
#   of the quantity and of the field
# the comment "derived quantities" in simbi/reader/computation.py walks through
# the function and the declaration these tests exercise.
# =============================================================================

import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import CONTRACTION, MAGNETIC, FieldComputationError, create_computation_pipeline
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state

CELLS = (7, 5)
SHAPE = CELLS[::-1]
B = (0.3, -0.2, 0.5)


def fields_with(b):
    zero = np.zeros(SHAPE)
    out = {"rho": 1.0 + zero, "p": 0.1 + zero, "v1": zero, "v2": zero, "v3": zero}
    out.update({f"b{ii + 1}": value + zero for ii, value in enumerate(b)})
    return out


def test_the_declaration_names_the_fields_and_the_basis(tmp_path):
    path = write_state(tmp_path, "nmhd", "cartesian", [(0.0, 1.0), (0.0, 2.0)], CELLS, fields_with(B))
    spec = create_computation_pipeline(read_checkpoint(str(path)).unwrap())["emag"].spec
    assert spec.needs == (MAGNETIC,)
    assert spec.basis == CONTRACTION


def test_uniform_field_on_a_cartesian_plane(tmp_path):
    path = write_state(tmp_path, "nmhd", "cartesian", [(0.0, 1.0), (0.0, 2.0)], CELLS, fields_with(B))
    emag = SimData(read_checkpoint(str(path)).unwrap()).get_field("emag")
    assert emag.shape == SHAPE
    assert np.allclose(emag, 0.5 * (0.3**2 + 0.2**2 + 0.5**2), rtol=1e-15, atol=0.0)


def test_toroidal_field_on_the_schwarzschild_meridional_plane(tmp_path):
    bounds = [(4.0, 10.0), (-3.0, 3.0)]
    path = write_state(
        tmp_path, "rmhd", "cylindrical", bounds, CELLS, fields_with((0.0, 0.05, 0.0)),
        cyl_plane="rz", spacetime="schwarzschild_ks", mass=1.0, gamma=4.0 / 3.0,
    )
    edges, _ = grid(bounds, CELLS)
    lo, hi = edges[0][:-1], edges[0][1:]
    # the magnetized gas evaluates its metric at the volume centroid of each cell
    centroid = (2.0 / 3.0) * (hi**3 - lo**3) / (hi**2 - lo**2)
    expected = np.broadcast_to(0.5 * centroid**2 * 0.05**2, SHAPE)
    emag = SimData(read_checkpoint(str(path)).unwrap()).get_field("emag")
    assert np.allclose(emag, expected, rtol=1e-13, atol=0.0)
    # the plain sum of squares is 0.00125 everywhere, 16 to 100 times smaller
    assert np.min(emag) > 16.0 * 0.00125


@pytest.mark.parametrize("spin", [0.8, -0.8])
def test_radial_and_toroidal_field_on_the_kerr_meridional_plane(tmp_path, spin):
    mass, b_r, b_phi = 1.0, 0.2, 0.03
    bounds = [(3.0, 9.0), (0.5, 2.4)]
    path = write_state(
        tmp_path, "rmhd", "spherical", bounds, CELLS, fields_with((b_r, 0.0, b_phi)),
        spacetime="kerr_ks", mass=mass, spin=spin, gamma=4.0 / 3.0,
    )
    edges, _ = grid(bounds, CELLS)
    # the volume centroid of each cell in r and in theta
    lo, hi = edges[0][:-1], edges[0][1:]
    r = (0.75 * (hi**4 - lo**4) / (hi**3 - lo**3))[None, :]
    lo, hi = edges[1][:-1], edges[1][1:]
    theta = (((np.sin(hi) - hi * np.cos(hi)) - (np.sin(lo) - lo * np.cos(lo))) / (np.cos(lo) - np.cos(hi)))[:, None]
    sigma = r**2 + (spin * np.cos(theta)) ** 2
    stretch = 1.0 + 2.0 * mass * r / sigma
    sin_sq = np.sin(theta) ** 2
    cross = 2.0 * (-spin * sin_sq * stretch) * b_r * b_phi
    expected = 0.5 * (stretch * b_r**2 + cross + sin_sq * (sigma + spin**2 * sin_sq * stretch) * b_phi**2)
    emag = SimData(read_checkpoint(str(path)).unwrap()).get_field("emag")
    assert np.allclose(emag, expected, rtol=1e-13, atol=0.0)
    # the cross term carries the sign of -a and more than 1% of the answer somewhere
    assert np.all(cross * spin < 0.0) and np.max(np.abs(cross) / (2.0 * expected)) > 0.01


def test_a_checkpoint_without_a_declared_field_fails_by_name(tmp_path):
    fields = fields_with(B)
    del fields["b3"]
    path = write_state(tmp_path, "nmhd", "cartesian", [(0.0, 1.0), (0.0, 2.0)], CELLS, fields)
    with pytest.raises(FieldComputationError, match="derived field 'emag' needs base field 'b3'"):
        SimData(read_checkpoint(str(path)).unwrap()).get_field("emag")
