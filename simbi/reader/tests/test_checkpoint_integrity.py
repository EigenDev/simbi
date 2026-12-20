# =============================================================================
# test_checkpoint_integrity.py
#
# the reader on checkpoints whose partitions or levels are incomplete, on
# synthetic files with distinct values:
# - a component absent from one partition fails the stitched field by name
# - partition and level numbers run from 0 without a gap
# - the owned blocks of the base level cover it and share no cell
# - a refined level keeps zeros over the cells no partition owns
# - a request for the faces under their earlier names is refused on a two-axis
#   cylindrical file that records no plane
# controls: a level cut into complete partitions stitches to the stored values,
# and a file whose plane is named reads its faces under the earlier names.
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.io import get_base_fields, read_checkpoint
from simbi.reader.tests.test_magnetic_accessors import write

CELLS = (4, 7)
THREE = [(0, 2), (2, 4), (4, 7)]


def test_complete_partitions_stitch_to_the_stored_values(tmp_path):
    path, stored = write(tmp_path, CELLS, partitions=THREE, coord_system="cylindrical", cyl_plane="rz")
    sim = SimData(read_checkpoint(str(path)).unwrap())
    assert sim.checkpoint.base_level().num_partitions == 3
    for name in ("rho", "b1", "b2", "b3"):
        assert np.array_equal(sim.get_field(name), stored["cell"][name]), name
    # the faces of a level cut into partitions keep their refusal
    with pytest.raises(NotImplementedError, match="staggered faces"):
        sim.get_field("b1_face")


def test_a_component_absent_from_one_partition_fails_the_stitched_field(tmp_path):
    path, stored = write(tmp_path, CELLS, partitions=[(0, 3), (3, 7)], coord_system="cylindrical", cyl_plane="rz")
    with h5py.File(path, "a") as file:
        del file["level_0/partition_1/hydro/primitives/b2"]
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(ValueError, match=r"field 'b2' is absent from partition 1 of level 0; partitions \[0\] hold it"):
        sim.get_field("b2")
    # the fields every partition holds stitch as before
    assert np.array_equal(sim.get_field("b3"), stored["cell"]["b3"])
    assert np.array_equal(sim.get_field("rho"), stored["cell"]["rho"])


def test_a_missing_intermediate_partition_fails_the_read(tmp_path):
    path, _ = write(tmp_path, CELLS, partitions=THREE)
    with h5py.File(path, "a") as file:
        del file["level_0/partition_1"]
    result = read_checkpoint(str(path))
    assert result.is_err()
    assert "level_0: partition_1 is absent while partition_2 is present" in result.error, result.error


def test_a_missing_intermediate_level_fails_the_read(tmp_path):
    path, _ = write(tmp_path, CELLS)
    with h5py.File(path, "a") as file:
        file.copy("level_0", "level_2")
    result = read_checkpoint(str(path))
    assert result.is_err()
    assert "level_1 is absent while level_2 is present" in result.error, result.error
    # the same two levels numbered in sequence read
    with h5py.File(path, "a") as file:
        file.move("level_2", "level_1")
    assert read_checkpoint(str(path)).unwrap().num_levels == 2


def test_a_hole_in_the_base_level_fails_the_stitched_field(tmp_path):
    # the middle partition renumbered away: partitions 0 and 1 own columns 0-1 and 4-6
    path, _ = write(tmp_path, CELLS, partitions=THREE)
    with h5py.File(path, "a") as file:
        del file["level_0/partition_1"]
        file.move("level_0/partition_2", "level_0/partition_1")
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(ValueError, match=r"leave 8 of 28 cells without an owner, the first at index \(0, 2\)"):
        sim.get_field("rho")


def test_overlapping_partitions_fail_the_stitched_field(tmp_path):
    path, _ = write(tmp_path, CELLS, partitions=[(0, 4), (3, 7)])
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(ValueError, match=r"partition 1 of level 0 owns .* which overlaps"):
        sim.get_field("rho")


def test_a_partition_outside_the_level_fails_the_stitched_field(tmp_path):
    path, _ = write(tmp_path, CELLS, partitions=[(0, 3), (3, 7)])
    with h5py.File(path, "a") as file:
        file["level_0/partition_1/owned_start"][...] = (0, 4)
        file["level_0/partition_1/owned_fin"][...] = (4, 8)
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(ValueError, match=r"partition 1 of level 0 owns .* outside the level grid \(4, 7\)"):
        sim.get_field("rho")


def test_a_refined_level_keeps_zeros_where_no_partition_owns(tmp_path):
    # level 1 holds two partitions over columns 0-1 and 4-6: the columns between them
    # are the cells that level leaves unrefined
    path, stored = write(tmp_path, CELLS, partitions=THREE)
    with h5py.File(path, "a") as file:
        file.copy("level_0", "level_1")
        del file["level_1/partition_1"]
        file.move("level_1/partition_2", "level_1/partition_1")
    sim = SimData(read_checkpoint(str(path)).unwrap())
    refined = sim.get_field("rho", level=1)
    expected = stored["cell"]["rho"].copy()
    expected[:, 2:4] = 0.0
    assert np.array_equal(refined, expected)
    assert np.array_equal(sim.get_field("rho", level=0), stored["cell"]["rho"])


def test_the_earlier_face_names_are_refused_on_a_plane_without_its_name(tmp_path):
    path, stored = write(tmp_path, CELLS, coord_system="cylindrical")
    checkpoint = read_checkpoint(str(path)).unwrap()
    with pytest.raises(ValueError, match=r"get_base_fields\(magnetic='face'\).*records no plane.*cyl_plane"):
        get_base_fields(checkpoint, magnetic="face")
    # the cell components the file stores are available under the default naming
    cells = get_base_fields(checkpoint)
    for name in ("b1", "b2", "b3"):
        assert np.array_equal(cells[name], stored["cell"][name]), name
    assert "b1_face" not in cells


@pytest.mark.parametrize(
    ("coord_system", "cyl_plane"),
    [("cylindrical", "rz"), ("cylindrical", "rphi"), ("planar_cylindrical", None), ("cartesian", None)],
)
def test_the_earlier_face_names_follow_the_grid_axis_where_the_plane_is_known(tmp_path, coord_system, cyl_plane):
    path, stored = write(tmp_path, CELLS, coord_system=coord_system, cyl_plane=cyl_plane)
    faces = get_base_fields(read_checkpoint(str(path)).unwrap(), magnetic="face")
    assert np.array_equal(faces["b1"], stored["face"]["B1"])
    assert np.array_equal(faces["b2"], stored["face"]["B2"])
