# =============================================================================
# test_magnetic_reader_integrity.py
#
# the checkpoint reader on magnetic datasets that are malformed, absent or
# stored on a grid whose axes differ from the coordinate order, on synthetic
# files with distinct values:
# - a face array or a primitive that is present and unreadable fails the read
#   with its dataset named, on the base level and on a refined level
# - a magnetic quantity that reads a component the file determines by neither
#   its cells nor its faces fails with the component named; the quantities that
#   read no field, and every quantity of a gas without a field, keep their values
# - on the cylindrical (R, z) plane the axial faces, stored as B2, carry b3:
#   b3_face is that array, a file without cell b3 gives their mean as b3, and
#   b2, the azimuthal component, has no faces
# - on the (R, phi) disk and on a cartesian plane B2 carries b2
# - a two-axis cylindrical file that records no plane keeps its stored cells
#   and refuses its faces with the reason
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import FieldComputationError
from simbi.reader import io
from simbi.reader.io import get_base_fields, read_checkpoint
from simbi.reader.tests.test_magnetic_accessors import GAMMA, accessors, write

PLANE = (4, 7)


def mean(faces, axis):
    low = [slice(None)] * faces.ndim
    high = [slice(None)] * faces.ndim
    low[axis], high[axis] = slice(0, -1), slice(1, None)
    return 0.5 * (faces[tuple(low)] + faces[tuple(high)])


def test_the_component_of_each_face_array_follows_the_plane():
    face_components = io.face_components
    assert face_components(3, "cartesian", "") == ("b1", "b2", "b3")
    assert face_components(3, "cylindrical", "") == ("b1", "b2", "b3")
    assert face_components(2, "spherical", "") == ("b1", "b2")
    assert face_components(1, "cylindrical", "") == ("b1",)
    assert face_components(2, "cylindrical", "rz") == ("b1", "b3")
    assert face_components(2, "cylindrical", "rphi") == ("b1", "b2")
    assert face_components(2, "planar_cylindrical", "") == ("b1", "b2")
    assert face_components(2, "cylindrical", "") is None


def test_a_face_array_without_its_data_fails_the_read_by_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5))
    assert read_checkpoint(str(path)).is_ok()
    with h5py.File(path, "a") as file:
        del file["level_0/partition_0/hydro/magnetic/B1/data"]
    result = read_checkpoint(str(path))
    assert result.is_err()
    assert "level_0 partition_0" in result.error and "no data dataset in B1" in result.error, result.error


def test_a_face_array_without_its_domain_fails_the_read_by_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5))
    with h5py.File(path, "a") as file:
        del file["level_0/partition_0/hydro/magnetic/B2/domain"]
    result = read_checkpoint(str(path))
    assert result.is_err() and "failed to read domain for B2" in result.error, result.error


def test_a_primitive_stored_as_a_group_fails_the_read_by_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5))
    with h5py.File(path, "a") as file:
        del file["level_0/partition_0/hydro/primitives/b2"]
        file.create_group("level_0/partition_0/hydro/primitives/b2")
    result = read_checkpoint(str(path))
    assert result.is_err() and "failed to read field 'b2'" in result.error, result.error


def test_a_malformed_face_on_a_refined_level_fails_the_read_by_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5))
    with h5py.File(path, "a") as file:
        file.copy("level_0", "level_1")
    assert read_checkpoint(str(path)).unwrap().num_levels == 2
    with h5py.File(path, "a") as file:
        del file["level_1/partition_0/hydro/magnetic/B3/data"]
    result = read_checkpoint(str(path))
    assert result.is_err()
    assert "level_1 partition_0" in result.error and "no data dataset in B3" in result.error, result.error


@pytest.mark.parametrize("regime", ["nmhd", "rmhd"])
def test_a_quantity_reading_an_absent_component_fails_with_its_name(tmp_path, regime):
    cells = (3, 4, 5)
    path, stored = write(tmp_path, cells, regime=regime, omit=("b3", "B3"))
    sim = SimData(read_checkpoint(str(path)).unwrap())
    # the components the file holds read as before
    for comp in (1, 2):
        np.testing.assert_array_equal(sim.get_field(f"b{comp}"), stored["cell"][f"b{comp}"])
    with pytest.raises(KeyError, match="b3"):
        sim.get_field("b3")
    magnetic = ["pmag", "ptot", "energy", "b3_mean", "b1_mean"]
    if regime == "rmhd":
        magnetic += ["m1", "bmu1"]
    for name in magnetic:
        with pytest.raises(FieldComputationError, match=f"derived field '{name}' needs base field 'b3'"):
            sim.get_field(name)
    # a quantity that reads no field keeps its value
    np.testing.assert_array_equal(sim.get_field("D"), stored["cell"]["rho"])
    if regime == "nmhd":
        np.testing.assert_array_equal(sim.get_field("m1"), np.zeros(cells))


def test_the_out_of_plane_component_absent_from_a_plane_fails_with_its_name(tmp_path):
    path, stored = write(tmp_path, PLANE, omit=("b3",))
    sim = SimData(read_checkpoint(str(path)).unwrap())
    np.testing.assert_array_equal(sim.get_field("b2"), stored["cell"]["b2"])
    for name in ("pmag", "ptot", "energy"):
        with pytest.raises(FieldComputationError, match=f"derived field '{name}' needs base field 'b3'"):
            sim.get_field(name)


def test_a_gas_without_a_field_keeps_its_derived_quantities(tmp_path):
    cells = (3, 4, 5)
    path, stored = write(tmp_path, cells, regime="newtonian", cell_b=False, faces=None)
    sim = SimData(read_checkpoint(str(path)).unwrap())
    rho, pre = stored["cell"]["rho"], stored["cell"]["pre"]
    np.testing.assert_allclose(sim.get_field("energy"), pre / (GAMMA - 1.0), rtol=1e-15)
    np.testing.assert_array_equal(sim.get_field("ptot"), pre)
    np.testing.assert_array_equal(sim.get_field("m1"), np.zeros(cells))
    np.testing.assert_array_equal(sim.get_field("D"), rho)


@pytest.mark.parametrize("halo", [1, 2])
def test_the_axial_faces_of_the_rz_plane_carry_the_third_component(tmp_path, halo):
    path, stored = write(tmp_path, PLANE, halo=halo, coord_system="cylindrical", cyl_plane="rz")
    for label, get in accessors(path).items():
        for comp in (1, 2, 3):
            np.testing.assert_array_equal(get(f"b{comp}"), stored["cell"][f"b{comp}"], err_msg=label)
        np.testing.assert_array_equal(get("b1_face"), stored["face"]["B1"], err_msg=label)
        np.testing.assert_array_equal(get("b3_face"), stored["face"]["B2"], err_msg=label)
        with pytest.raises(KeyError, match="b2_face"):
            get("b2_face")
    # the earlier naming numbers the face arrays by grid axis
    legacy = get_base_fields(read_checkpoint(str(path)).unwrap(), magnetic="face")
    np.testing.assert_array_equal(legacy["b1"], stored["face"]["B1"])
    np.testing.assert_array_equal(legacy["b2"], stored["face"]["B2"])
    np.testing.assert_array_equal(legacy["b3"], stored["cell"]["b3"])


def test_an_rz_file_without_cell_b3_gives_the_mean_of_its_axial_faces(tmp_path):
    path, stored = write(tmp_path, PLANE, coord_system="cylindrical", cyl_plane="rz", omit=("b3",))
    axial = mean(stored["face"]["B2"], 0)
    assert np.abs(axial - stored["cell"]["b2"]).min() > 1.0
    for label, get in accessors(path).items():
        np.testing.assert_array_equal(get("b3"), axial, err_msg=label)
        np.testing.assert_array_equal(get("b2"), stored["cell"]["b2"], err_msg=label)
    sim = SimData(read_checkpoint(str(path)).unwrap())
    b = [stored["cell"]["b1"], stored["cell"]["b2"], axial]
    np.testing.assert_allclose(sim.get_field("pmag"), 0.5 * sum(component**2 for component in b), rtol=1e-15)
    np.testing.assert_array_equal(sim.get_field("b3_mean"), axial)


def test_an_rz_file_with_the_faces_alone_has_no_azimuthal_component(tmp_path):
    path, stored = write(tmp_path, PLANE, coord_system="cylindrical", cyl_plane="rz", cell_b=False)
    for label, get in accessors(path).items():
        np.testing.assert_array_equal(get("b1"), mean(stored["face"]["B1"], 1), err_msg=label)
        np.testing.assert_array_equal(get("b3"), mean(stored["face"]["B2"], 0), err_msg=label)
        with pytest.raises(KeyError, match="b2"):
            get("b2")
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(FieldComputationError, match="derived field 'pmag' needs base field 'b2'"):
        sim.get_field("pmag")


@pytest.mark.parametrize(("coord_system", "cyl_plane"), [("cylindrical", "rphi"), ("planar_cylindrical", None), ("cartesian", None)])
def test_the_second_faces_of_the_disk_and_of_a_flat_plane_carry_the_second_component(tmp_path, coord_system, cyl_plane):
    path, stored = write(tmp_path, PLANE, coord_system=coord_system, cyl_plane=cyl_plane, omit=("b2",))
    for label, get in accessors(path).items():
        np.testing.assert_array_equal(get("b2_face"), stored["face"]["B2"], err_msg=label)
        np.testing.assert_array_equal(get("b2"), mean(stored["face"]["B2"], 0), err_msg=label)
        np.testing.assert_array_equal(get("b3"), stored["cell"]["b3"], err_msg=label)
        with pytest.raises(KeyError, match="b3_face"):
            get("b3_face")


def test_a_cylindrical_plane_that_records_no_plane_keeps_its_cells_and_refuses_its_faces(tmp_path):
    path, stored = write(tmp_path, PLANE, coord_system="cylindrical", omit=("b3",))
    sim = SimData(read_checkpoint(str(path)).unwrap())
    for comp in (1, 2):
        np.testing.assert_array_equal(sim.get_field(f"b{comp}"), stored["cell"][f"b{comp}"])
        np.testing.assert_array_equal(sim[f"b{comp}"], stored["cell"][f"b{comp}"])
    for name in ("b1_face", "b2_face", "b3_face", "b3"):
        with pytest.raises(ValueError, match="records no plane"):
            sim.get_field(name)
        with pytest.raises(ValueError, match="records no plane"):
            sim[name]
    with pytest.raises(FieldComputationError, match="needs base field 'b3'"):
        sim.get_field("pmag")
