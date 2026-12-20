# =============================================================================
# test_checkpoint_layout_evidence.py
#
# a checkpoint whose contents contradict each other is refused by name, and a
# checkpoint of an earlier writer keeps its reading.
# - velocity layout: a level conserves one momentum component per stored
#   velocity component. a gas on the (R, z) plane legitimately stores two
#   components or three; the conserved datasets m1, m2, m3 say which, and a
#   velocity component they imply and the file lacks fails every quantity that
#   reads the velocity, by the name of the component
# - background: the writer records `spacetime` on every checkpoint since
#   2026-07-12, with `schwarzschild_mass` (and `kerr_spin` on kerr) on a curved
#   one, a zero mass included. a curved file without its mass, a file of a later
#   writer without `spacetime`, and a flat file with a nonzero mass fail the
#   read by the name of the attribute; a file that records none of them reads
#   as flat; a stored zero mass reads as the massless curved chart
# - partitions: a cell dataset of a partition is its owned block, or the block
#   with the halo on every side, decided from its stored shape
# each case goes through get_field, dictionary access, the derived quantities
# and the loader of the visualization.
#
# run: pytest simbi/reader/tests/test_checkpoint_layout_evidence.py
# =============================================================================

import re

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import FieldComputationError
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state
from simbi.reader.tests.test_magnetic_accessors import write
from simbi.viz.pipeline.transforms import load_data
from simbi.viz.utility import get_dimensionality

BOUNDS, CELLS = [(4.0, 10.0), (-3.0, 3.0)], (7, 5)
MASS = 1.0
VELOCITY = {"v1": 0.1, "v2": 0.02, "v3": -0.05}
READS_VELOCITY = ("W", "v", "u", "D", "energy", "mach", "ptot", "enthalpy_density", "m1", "m2")


def plane(tmp_path, velocity, momenta, name="plane.h5", **kwargs):
    """a gas on the schwarzschild (R, z) plane with the given stored velocity components
    and conserved momentum datasets; `momenta` None leaves the conserved group out."""
    fields = {"rho": 1.0, "p": 0.1, **{key: VELOCITY[key] for key in velocity}}
    conserved = None if momenta is None else {key: 1.0 for key in ("den", *momenta, "nrg")}
    kwargs = {"spacetime": "schwarzschild_ks", "mass": MASS, **kwargs}
    return write_state(
        tmp_path, "rhd", "cylindrical", BOUNDS, CELLS, fields, cyl_plane="rz",
        conserved=conserved, gamma=4.0 / 3.0, name=name, **kwargs,
    )


def load(path):
    return SimData(read_checkpoint(str(path)).unwrap())


# -----------------------------------------------------------------------------
# velocity layout
# -----------------------------------------------------------------------------
def test_a_velocity_component_the_conserved_momenta_imply_is_required_by_name(tmp_path):
    whole = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), name="whole.h5"))
    damaged_path = plane(tmp_path, ("v1", "v2"), ("m1", "m2", "m3"), name="damaged.h5")
    damaged = load(damaged_path)
    # the premise: read as a two-component layout, the same two arrays give another state
    reduced = load(plane(tmp_path, ("v1", "v2"), ("m1", "m2"), name="reduced.h5"))
    assert np.max(np.abs(reduced.get_field("m2") / whole.get_field("m2") - 1.0)) > 0.5
    for name in READS_VELOCITY:
        with pytest.raises(FieldComputationError, match=rf"'{name}' needs base field 'v3'.*conserves m1, m2, m3"):
            damaged.get_field(name)
        with pytest.raises(FieldComputationError, match=r"needs base field 'v3'"):
            damaged[name]
    # the third momentum component is declared and fails alike
    assert "m3" in damaged.list_derived_fields() and "u3" in damaged.list_derived_fields()
    with pytest.raises(FieldComputationError, match=r"'m3' needs base field 'v3'"):
        damaged.get_field("m3")
    # the stored fields and the quantities that read no velocity keep their values
    assert np.array_equal(damaged.get_field("v1"), whole.get_field("v1"))
    assert np.array_equal(damaged["rho"], whole["rho"])
    assert np.array_equal(damaged.get_field("enthalpy"), whole.get_field("enthalpy"))
    # the loader of the visualization returns the same refusal
    viewed = load_data(str(damaged_path))
    with pytest.raises(FieldComputationError, match=r"'W' needs base field 'v3'"):
        viewed.get_field("W")
    assert get_dimensionality([str(damaged_path)]) == 2


def test_both_velocity_layouts_of_the_plane_read_with_their_conserved_momenta(tmp_path):
    three = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), name="three.h5"))
    two = load(plane(tmp_path, ("v1", "v2"), ("m1", "m2"), name="two.h5"))
    assert [name for name in three.list_derived_fields() if name in ("m1", "m2", "m3")] == ["m1", "m2", "m3"]
    assert [name for name in two.list_derived_fields() if name in ("m1", "m2", "m3")] == ["m1", "m2"]
    for sim in (three, two):
        for name in READS_VELOCITY:
            assert np.all(np.isfinite(sim.get_field(name))), name
    # two components are (v_R, v_z); three are (v_R, v^phi, v_z), so the second differs
    assert np.max(np.abs(two.get_field("W") / three.get_field("W") - 1.0)) > 1e-4


def test_a_file_without_conserved_datasets_keeps_the_layout_of_its_primitives(tmp_path):
    for velocity, count in ((("v1", "v2"), 2), (("v1", "v2", "v3"), 3)):
        sim = load(plane(tmp_path, velocity, None, name=f"bare{count}.h5"))
        with_evidence = load(plane(tmp_path, velocity, tuple(f"m{ii + 1}" for ii in range(count)), name=f"full{count}.h5"))
        assert sim._checkpoint.levels[0].conserved_momenta is None
        for name in READS_VELOCITY:
            assert np.array_equal(sim.get_field(name), with_evidence.get_field(name)), name


# -----------------------------------------------------------------------------
# background metadata
# -----------------------------------------------------------------------------
def without(path, *attributes, add=None):
    with h5py.File(path, "a") as file:
        for name in attributes:
            del file["metadata"].attrs[name]
        file["metadata"].attrs.update(add or {})
    return path


def refused_everywhere(path, pattern):
    result = read_checkpoint(str(path))
    assert result.is_err()
    assert re.search(pattern, str(result.error)), result.error
    with pytest.raises(RuntimeError, match=pattern):
        load_data(str(path))
    with pytest.raises(ValueError, match=pattern):
        get_dimensionality([str(path)])


def test_a_curved_checkpoint_without_its_mass_fails_the_read_by_name(tmp_path):
    path = without(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3")), "schwarzschild_mass")
    refused_everywhere(path, "spacetime 'schwarzschild_ks' and no 'schwarzschild_mass'")


def test_a_stored_zero_mass_is_the_massless_curved_chart(tmp_path):
    massless = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), mass=0.0, name="massless.h5"))
    massive = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), name="massive.h5"))
    assert massless.metadata.spacetime == "schwarzschild_ks" and massless.metadata.schwarzschild_mass == 0.0
    # flat space in the coordinate basis: v^2 = v_R^2 + R^2 (v^phi)^2 + v_z^2 at the midpoints
    _, mid = grid(BOUNDS, CELLS)
    radius = mid[0][None, :] + np.zeros(CELLS[::-1])
    speed = np.sqrt(VELOCITY["v1"] ** 2 + (radius * VELOCITY["v2"]) ** 2 + VELOCITY["v3"] ** 2)
    assert np.max(np.abs(massless.get_field("v") - speed)) < 5e-13
    assert np.max(np.abs(massive.get_field("v") / speed - 1.0)) > 1e-2


def test_a_checkpoint_of_a_later_writer_without_its_spacetime_fails_the_read_by_name(tmp_path):
    # the element type of the fields is recorded since 2026-11-22, after the background
    path = plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"))
    without(path, "spacetime", "schwarzschild_mass", add={"field_precision": "f64"})
    refused_everywhere(path, "records no 'spacetime' beside \\['field_precision'\\]")
    # a mass beside no background is the same contradiction
    path = without(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), name="mass.h5"), "spacetime")
    refused_everywhere(path, "records no 'spacetime' beside \\['schwarzschild_mass'\\]")


def test_a_checkpoint_that_records_no_background_reads_as_flat(tmp_path):
    # a file from before 2026-07-12 records neither the background nor its scalars
    fields = {"rho": 1.0, "p": 0.1, "v1": 0.1, "v2": 0.3}
    path = write_state(tmp_path, "rhd", "cylindrical", BOUNDS, CELLS, fields, cyl_plane="rz", gamma=4.0 / 3.0)
    with h5py.File(path, "r") as file:
        assert not {"spacetime", "schwarzschild_mass", "kerr_spin", "field_precision"} & set(file["metadata"].attrs)
    sim = load_data(str(path))
    assert sim.metadata.spacetime == "minkowski"
    assert np.max(np.abs(sim.get_field("W") - 1.0 / np.sqrt(1.0 - 0.1**2 - 0.3**2))) < 5e-13
    assert np.array_equal(sim["W"], sim.get_field("W"))


def test_a_flat_checkpoint_with_a_mass_fails_the_read_by_name(tmp_path):
    fields = {"rho": 1.0, "p": 0.1, "v1": 0.1, "v2": 0.3}
    path = write_state(
        tmp_path, "rhd", "cylindrical", BOUNDS, CELLS, fields, cyl_plane="rz",
        spacetime="minkowski", mass=MASS, gamma=4.0 / 3.0,
    )
    refused_everywhere(path, "spacetime 'minkowski' and schwarzschild_mass = 1.0")
    # the current writer records the flat background by name and no scalar
    flat = write_state(
        tmp_path, "rhd", "cylindrical", BOUNDS, CELLS, fields, cyl_plane="rz",
        spacetime="minkowski", gamma=4.0 / 3.0, name="flat.h5",
    )
    assert load(flat).metadata.spacetime == "minkowski"


def test_a_kerr_checkpoint_without_its_spin_fails_the_read_by_name(tmp_path):
    path = plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), spacetime="kerr_ks")
    refused_everywhere(path, "spacetime 'kerr_ks' and no 'kerr_spin'")


# -----------------------------------------------------------------------------
# partitioned cell datasets
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("cell_halo", (0, 2))
def test_partitioned_cells_stitch_with_and_without_a_stored_halo(tmp_path, cell_halo):
    path, stored = write(tmp_path, (4, 7), partitions=[(0, 3), (3, 7)], cell_halo=cell_halo)
    with h5py.File(path, "r") as file:
        shape = file["level_0/partition_0/hydro/primitives/b2"].shape
    assert shape == ((4 + 2 * cell_halo, 3 + 2 * cell_halo))
    sim = load_data(str(path))
    for name in ("rho", "b1", "b2", "b3"):
        assert np.array_equal(sim.get_field(name), stored["cell"][name]), name
        assert np.array_equal(sim[name], stored["cell"][name]), name


def test_a_partition_block_of_another_shape_is_refused_by_name(tmp_path):
    path, _ = write(tmp_path, (4, 7), partitions=[(0, 3), (3, 7)], cell_halo=0)
    with h5py.File(path, "a") as file:
        group = file["level_0/partition_1/hydro/primitives"]
        values = group["b2"][()]
        del group["b2"]
        group["b2"] = values[:, :-1]
    sim = load(path)
    with pytest.raises(ValueError, match=r"partition 1 of level 0 owns cells \(0, 3\) to \(4, 7\): field 'b2' is stored with shape \(4, 3\); the grid holds \(4, 4\)"):
        sim.get_field("b2")
    assert sim.get_field("b1").shape == (4, 7)
