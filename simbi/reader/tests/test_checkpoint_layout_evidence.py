# =============================================================================
# test_checkpoint_layout_evidence.py
#
# a checkpoint whose contents contradict each other is refused by name, and a
# checkpoint of an earlier writer keeps its reading.
# - velocity layout: a level stores v1..vk and conserves m1..mk, with k a count
#   the run dispatches for the regime, grid and background (io.velocity_layout).
#   a velocity component the momenta imply and the file lacks fails every
#   quantity that reads the velocity as a missing base field; momenta that
#   disagree with an intact velocity vector, names with a gap, and counts the
#   layout does not admit fail those quantities with the names found, on the
#   level that holds them. the stored fields and the quantities that read no
#   velocity keep their values
# - background: the writer records `spacetime` on every checkpoint since
#   2026-07-12, with `schwarzschild_mass` (and `kerr_spin` on kerr) on a curved
#   one, a zero mass included. a curved file without its mass, a file of a later
#   writer without `spacetime`, and a flat file with a nonzero mass fail the
#   read by the name of the attribute; a file that records none of them reads
#   as flat; a stored zero mass reads as the massless curved chart. a mass or a
#   spin that is not finite, a negative mass, and a kerr spin larger in size than
#   the mass (a run starts with |a| <= M) fail the read by name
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
from simbi.reader.computation import CheckpointIntegrityError, FieldComputationError
from simbi.reader.io import read_checkpoint, velocity_layout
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
# kind: regime, coordinate system, bounds, attributes. the curved (R, z) plane stores
# three velocity components; the schwarzschild (r, theta) plane and the flat (R, z) plane
# store two or three; a magnetized gas stores three
KINDS = {
    "curved (R, z)": ("rhd", "cylindrical", BOUNDS, dict(cyl_plane="rz", spacetime="schwarzschild_ks", mass=MASS)),
    "curved (r, theta)": ("rhd", "spherical", [(3.0, 9.0), (0.6, 2.4)], dict(spacetime="schwarzschild_ks", mass=MASS)),
    "flat (R, z)": ("newtonian", "cylindrical", BOUNDS, dict(cyl_plane="rz", spacetime="minkowski")),
    "magnetized (x, y)": ("rmhd", "cartesian", BOUNDS, dict(spacetime="minkowski")),
}
ALL_V, ALL_M = ("v1", "v2", "v3"), ("m1", "m2", "m3")


def layout_file(tmp_path, kind, velocity, momenta, name):
    """a level of `kind` with the given velocity primitives and conserved momentum
    datasets; `momenta` None leaves the conserved group out."""
    regime, system, bounds, attributes = KINDS[kind]
    fields = {"rho": 1.0, "p": 0.1, **{key: VELOCITY[key] for key in velocity}}
    if "mhd" in regime:
        fields.update(b1=0.03, b2=0.07, b3=0.05)
    conserved = None if momenta is None else {key: 1.0 for key in ("den", *momenta, "nrg")}
    return write_state(
        tmp_path, regime, system, bounds, CELLS, fields, conserved=conserved,
        gamma=4.0 / 3.0, name=name, **attributes,
    )


def contradicted(sim, name, pattern):
    """a velocity-reading quantity fails with the layout contradiction through get_field
    and dictionary access; the refusal of its declaration stays None, the quantity being
    defined on this checkpoint."""
    for read in (sim.get_field, sim.__getitem__):
        with pytest.raises(CheckpointIntegrityError, match=rf"'{name}' reads the stored velocity.*{pattern}"):
            read(name)
    assert sim.derived_refusal(name) is None


def unaffected(sim, whole, names):
    for name in names:
        assert np.array_equal(sim.get_field(name), whole.get_field(name)), name
        assert np.array_equal(sim[name], whole[name]), name


def test_a_velocity_component_the_conserved_momenta_imply_is_required_by_name(tmp_path):
    whole = load(layout_file(tmp_path, "curved (R, z)", ALL_V, ALL_M, "whole.h5"))
    damaged_path = layout_file(tmp_path, "curved (R, z)", ("v1", "v2"), ALL_M, "damaged.h5")
    damaged = load(damaged_path)
    for name in READS_VELOCITY + ("m3", "u"):
        with pytest.raises(CheckpointIntegrityError, match=rf"'{name}' needs base field 'v3'.*conserves m1, m2, m3"):
            damaged.get_field(name)
        with pytest.raises(CheckpointIntegrityError, match=r"needs base field 'v3'"):
            damaged[name]
    assert "m3" in damaged.list_derived_fields() and "u3" in damaged.list_derived_fields()
    unaffected(damaged, whole, ("v1", "v2", "rho", "p", "enthalpy"))
    # the loader of the visualization returns the same refusal
    viewed = load_data(str(damaged_path))
    with pytest.raises(CheckpointIntegrityError, match=r"'W' needs base field 'v3'"):
        viewed.get_field("W")
    assert get_dimensionality([str(damaged_path)]) == 2


@pytest.mark.parametrize("kind", ("curved (R, z)", "curved (r, theta)", "flat (R, z)", "magnetized (x, y)"))
@pytest.mark.parametrize("momenta", (("m1", "m2"), ("m1", "m3"), ("m2", "m3"), ("m1",), ()))
def test_a_missing_momentum_component_leaves_an_intact_velocity_uninterpreted(tmp_path, kind, momenta):
    whole = load(layout_file(tmp_path, kind, ALL_V, ALL_M, "whole.h5"))
    damaged_path = layout_file(tmp_path, kind, ALL_V, momenta, "damaged.h5")
    damaged = load(damaged_path)
    for name in ALL_V:
        assert np.array_equal(damaged.get_field(name), whole.get_field(name))
    conserves = ", ".join(momenta) or "no momentum component"
    for name in ("W", "v", "u", "D", "energy", "mach", "m1", "m2", "m3", "div_v" if "curved" not in kind else "ptot"):
        contradicted(damaged, name, rf"stores v1, v2, v3 and conserves {conserves};")
    contradicted(load_data(str(damaged_path)), "W", "stores v1, v2, v3")
    # the fields that read no velocity keep their values
    unaffected(damaged, whole, ("rho", "p", "enthalpy") + (("b1", "b2", "b3", "emag", "sigma") if "magnetized" in kind else ()))


def test_the_two_component_reading_of_three_stored_components_differs(tmp_path):
    # the premise of the contradiction: on a plane that admits both layouts, the first two
    # arrays of (v_r, v_theta, v^phi) read as (v_r, v_theta) give another state
    three = load(layout_file(tmp_path, "curved (r, theta)", ALL_V, ALL_M, "three.h5"))
    two = load(layout_file(tmp_path, "curved (r, theta)", ("v1", "v2"), ("m1", "m2"), "two.h5"))
    assert np.max(np.abs(two.get_field("W") / three.get_field("W") - 1.0)) > 1e-3
    assert np.max(np.abs(two.get_field("v") / three.get_field("v") - 1.0)) > 0.1


@pytest.mark.parametrize(
    "kind, velocity, momenta, found",
    [
        # a middle component absent from the primitives, with and without the momenta
        ("curved (R, z)", ("v1", "v3"), ALL_M, "stores v1, v3 and conserves m1, m2, m3"),
        ("flat (R, z)", ("v1", "v3"), None, "stores v1, v3;"),
        ("magnetized (x, y)", ("v2", "v3"), ALL_M, "stores v2, v3 and conserves m1, m2, m3"),
        # the velocity and its momentum lost together on a plane that stores three
        ("curved (R, z)", ("v1", "v2"), ("m1", "m2"), "stores v1, v2 and conserves m1, m2;.*stores 3 velocity components"),
        ("magnetized (x, y)", ("v1", "v2"), ("m1", "m2"), "stores v1, v2 and conserves m1, m2;.*stores 3 velocity components"),
        # more velocity components than momenta
        ("flat (R, z)", ALL_V, ("m1", "m2"), "stores v1, v2, v3 and conserves m1, m2;"),
        # one component on a plane
        ("flat (R, z)", ("v1",), ("m1",), "stores v1 and conserves m1;.*stores 2 or 3 velocity components"),
    ],
)
def test_contradictory_layouts_are_refused_with_the_names_found(tmp_path, kind, velocity, momenta, found):
    sim = load(layout_file(tmp_path, kind, velocity, momenta, "contradiction.h5"))
    for name in ("W", "v", "m1"):
        contradicted(sim, name, found)
    assert np.all(sim.get_field("rho") == 1.0) and np.all(sim["p"] == 0.1)


@pytest.mark.parametrize(
    "kind, velocity, momenta",
    [
        ("curved (R, z)", ALL_V, ALL_M),
        ("curved (r, theta)", ALL_V, ALL_M),
        ("curved (r, theta)", ("v1", "v2"), ("m1", "m2")),
        ("flat (R, z)", ALL_V, ALL_M),
        ("flat (R, z)", ("v1", "v2"), ("m1", "m2")),
        ("magnetized (x, y)", ALL_V, ALL_M),
    ],
)
def test_admitted_layouts_read_with_and_without_conserved_datasets(tmp_path, kind, velocity, momenta):
    with_evidence = load_data(str(layout_file(tmp_path, kind, velocity, momenta, "evidence.h5")))
    bare = load(layout_file(tmp_path, kind, velocity, None, "bare.h5"))
    assert bare._checkpoint.levels[0].conserved_momenta is None
    count = len(velocity)
    for sim in (with_evidence, bare):
        assert [name for name in sim.list_derived_fields() if name in ALL_M] == list(ALL_M[:count])
        for name in READS_VELOCITY:
            values = sim.get_field(name)
            assert np.all(np.isfinite(values)), name
            assert np.array_equal(values, sim[name]), name
    for name in READS_VELOCITY:
        assert np.array_equal(bare.get_field(name), with_evidence.get_field(name)), name


def test_a_magnetized_file_without_conserved_datasets_requires_its_third_component(tmp_path):
    sim = load(layout_file(tmp_path, "magnetized (x, y)", ("v1", "v2"), None, "bare.h5"))
    with pytest.raises(CheckpointIntegrityError, match=r"'W' needs base field 'v3'"):
        sim.get_field("W")
    assert np.all(sim.get_field("emag") > 0.0)


def test_a_refined_level_is_judged_by_its_own_datasets(tmp_path):
    path = layout_file(tmp_path, "curved (r, theta)", ALL_V, ALL_M, "levels.h5")
    with h5py.File(path, "a") as file:
        file.copy("level_0", "level_1")
        del file["level_1/conserved/m2"]
        file.copy("level_0", "level_2")
        del file["level_2/partition_0/hydro/primitives/v3"]
    sim = load(path)
    assert sim._checkpoint.num_levels == 3
    assert np.all(np.isfinite(sim.get_field("W", level=0)))
    with pytest.raises(CheckpointIntegrityError, match=r"'W' reads the stored velocity.*level 1 stores v1, v2, v3 and conserves m1, m3"):
        sim.get_field("W", level=1)
    with pytest.raises(CheckpointIntegrityError, match=r"'W' needs base field 'v3'.*conserves m1, m2, m3"):
        sim.get_field("W", level=2)
    assert np.array_equal(sim.get_field("rho", level=1), sim.get_field("rho", level=0))


def test_partitions_of_a_level_store_the_same_velocity_components(tmp_path):
    path, stored = write(tmp_path, (4, 7), partitions=[(0, 3), (3, 7)], regime="nmhd")
    whole = read_checkpoint(str(path)).unwrap()
    assert velocity_layout(whole.levels[0], whole.metadata) == (3, None)
    with h5py.File(path, "a") as file:
        del file["level_0/partition_1/hydro/primitives/v2"]
    damaged = read_checkpoint(str(path)).unwrap()
    count, reason = velocity_layout(damaged.levels[0], damaged.metadata)
    assert count == 3
    assert re.search(r"partitions of level 0 store different velocity components \[\('v1', 'v2', 'v3'\), \('v1', 'v3'\)\]", reason), reason
    sim = SimData(damaged)
    # the stitch names the partition that lacks the component, and the other fields stitch
    with pytest.raises(ValueError, match=r"field 'v2' is absent from partition 1 of level 0"):
        sim.get_field("v2")
    assert np.array_equal(sim.get_field("rho"), stored["cell"]["rho"])
    assert np.array_equal(sim["v1"], stored["cell"]["v1"])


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


@pytest.mark.parametrize(
    "spacetime, mass, spin, pattern",
    [
        ("schwarzschild_ks", np.nan, None, r"schwarzschild_mass = nan on spacetime 'schwarzschild_ks'.*finite"),
        ("schwarzschild_ks", np.inf, None, r"schwarzschild_mass = inf on spacetime 'schwarzschild_ks'.*finite"),
        ("schwarzschild_ks", -1.0, None, r"schwarzschild_mass = -1.0 on spacetime 'schwarzschild_ks'.*zero or positive"),
        ("kerr_ks", -1.0, 0.5, r"schwarzschild_mass = -1.0 on spacetime 'kerr_ks'.*zero or positive"),
        ("kerr_ks", 1.0, np.nan, r"kerr_spin = nan on spacetime 'kerr_ks'.*finite"),
        ("kerr_ks", 1.0, -np.inf, r"kerr_spin = -inf on spacetime 'kerr_ks'.*finite"),
        ("minkowski", np.nan, None, r"spacetime 'minkowski' and schwarzschild_mass = nan"),
    ],
)
def test_a_nonfinite_scalar_and_a_negative_mass_fail_the_read_by_name(tmp_path, spacetime, mass, spin, pattern):
    path = plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), spacetime=spacetime, mass=mass, spin=spin)
    refused_everywhere(path, pattern)


def test_a_negative_mass_read_as_the_massless_chart_before(tmp_path):
    # the premise of the refusal: a mass below zero gave the values of mass zero, which
    # differ from those of the mass the file should hold
    zero = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), mass=0.0, name="zero.h5"))
    massive = load(plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), name="massive.h5"))
    assert np.max(np.abs(zero.get_field("v") / massive.get_field("v") - 1.0)) > 0.05


@pytest.mark.parametrize(
    "mass, spin, pattern",
    [
        (1.0, 1.5, r"kerr_spin = 1.5 beside schwarzschild_mass = 1.0 on spacetime 'kerr_ks'.*\|kerr_spin\| <= schwarzschild_mass"),
        (1.0, -1.0000001, r"kerr_spin = -1.0000001 beside schwarzschild_mass = 1.0"),
        (2.5, -2.6, r"kerr_spin = -2.6 beside schwarzschild_mass = 2.5"),
        (0.0, 0.7, r"kerr_spin = 0.7 beside schwarzschild_mass = 0.0"),
    ],
)
def test_a_spin_larger_than_the_mass_fails_the_read_by_name(tmp_path, mass, spin, pattern):
    # a run starts on kerr with |a| <= M and a positive mass, so a checkpoint that
    # records a larger spin holds a scalar no run wrote
    path = plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), spacetime="kerr_ks", mass=mass, spin=spin)
    refused_everywhere(path, pattern)


# spins of either sign up to the mass, the extremal values included, and the massless chart
@pytest.mark.parametrize(
    "mass, spin", [(1.0, 0.5), (1.0, -0.5), (2.5, -0.9), (1.0, 0.0), (1.0, 1.0), (2.5, -2.5), (0.0, 0.0)]
)
def test_zero_mass_and_signed_spin_are_read_as_recorded(tmp_path, mass, spin):
    path = plane(tmp_path, ("v1", "v2", "v3"), ("m1", "m2", "m3"), spacetime="kerr_ks", mass=mass, spin=spin)
    metadata = load_data(str(path)).metadata
    assert (metadata.spacetime, metadata.schwarzschild_mass, metadata.kerr_spin) == ("kerr_ks", mass, spin)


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
