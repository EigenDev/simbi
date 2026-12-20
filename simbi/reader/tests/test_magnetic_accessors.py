# =============================================================================
# test_magnetic_accessors.py
#
# the magnetic accessors of the checkpoint reader on synthetic files:
# - b1, b2, b3 are the cell-centered components, shaped like rho, through
#   get_base_fields, SimData.__getitem__ and SimData.get_field alike
# - b1_face, b2_face, b3_face are the staggered face arrays, first physical
#   face to last, equal to the stored datasets
# - the halo of each dataset is decided from its stored shape
# - a file that stores the faces alone gives the mean of the two faces of a cell
# - magnetic pressure, energy and the plotted field are cell-centered
# every stored value is distinct, so a shifted or trimmed read fails on values.
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.io import (
    face_values,
    get_base_fields,
    physical_region,
    read_checkpoint,
)
from simbi.viz.pipeline.transforms import prepare_field_level

GAMMA = 5.0 / 3.0


def coded(shape, offset):
    """an array of distinct values: the flat index plus an offset."""
    return np.arange(np.prod(shape), dtype=float).reshape(shape) / 64.0 + offset


def face_shape(cells, component):
    axis = len(cells) - component
    return tuple(n + (1 if ax == axis else 0) for ax, n in enumerate(cells))


def write(
    tmp_path,
    cells,
    *,
    halo=2,
    halo_attr=True,
    cell_halo=None,
    cell_b=True,
    faces="group",
    regime="nmhd",
    partitions=None,
    coord_system="cartesian",
    cyl_plane=None,
    omit=(),
):
    """
    one level of a version 2 checkpoint in storage order (x3, x2, x1). returns the
    path, the physical cell arrays and the face arrays that were stored. `omit` names
    the cell components (b1, b2, b3) and the face arrays (B1, B2, B3) left out of the file.
    """
    ndim = len(cells)
    cell_halo = halo if cell_halo is None else cell_halo
    path = tmp_path / "magnetic.h5"
    stored = {"cell": {}, "face": {}}
    stored["cell"]["rho"] = coded(cells, 1.0)
    stored["cell"]["pre"] = coded(cells, 2.0)
    for comp in (1, 2, 3):
        stored["cell"][f"v{comp}"] = np.zeros(cells)
        if cell_b:
            stored["cell"][f"b{comp}"] = coded(cells, 10.0 * comp)
        if faces and comp <= ndim:
            stored["face"][f"B{comp}"] = coded(face_shape(cells, comp), 100.0 * comp)
    for name in omit:
        stored["face" if name.startswith("B") else "cell"].pop(name)
    with h5py.File(path, "w") as file:
        file.attrs["format_version"] = "2.0"
        file.create_group("metadata").attrs.update(
            time=0.0, dt=0.01, dlogt=0.0, tend=1.0, iteration=0,
            checkpoint_index=0, gamma=GAMMA, cfl=0.3, plm_theta=1.5,
            dimensions=ndim, coord_system=coord_system, halo_radius=halo,
            is_mhd="mhd" in regime, regime=regime, eos="ideal",
            solver="hlle", reconstruction="plm", timestepping="rk2",
        )
        if cyl_plane is not None:
            file["metadata"].attrs["cyl_plane"] = cyl_plane
        level = file.create_group("level_0")
        mesh = level.create_group("mesh")
        mesh["global_cells"] = cells
        if halo_attr:
            mesh.attrs["halo_width"] = halo
        geometry = mesh.create_group("geometry")
        geometry.attrs["metric"] = "cartesian"
        for dd in range(ndim):
            geometry.create_group(f"dim_{dd}").attrs.update(start=-1.0, end=1.0)
        # one partition over the grid, or the grid cut along its last axis
        cuts = partitions or [(0, cells[-1])]
        for nth, (lo, hi) in enumerate(cuts):
            partition = level.create_group(f"partition_{nth}")
            partition["owned_start"] = (0,) * (ndim - 1) + (lo,)
            partition["owned_fin"] = tuple(cells[:-1]) + (hi,)
            primitives = partition.create_group("hydro/primitives")
            for name, values in stored["cell"].items():
                primitives[name] = np.pad(values[..., lo:hi], cell_halo, constant_values=-99.0)
            if not faces:
                continue
            magnetic = partition.create_group("hydro/magnetic")
            for name, values in stored["face"].items():
                comp = int(name[1])
                owned = values[..., lo : hi + (1 if comp == 1 else 0)]
                if faces == "dataset":
                    magnetic[name] = owned
                    continue
                group = magnetic.create_group(name)
                group["data"] = owned
                # the writer records the domain with the first grid axis first
                group["domain/start"] = (0,) * ndim
                group["domain/fin"] = owned.shape[::-1]
    return path, stored


def accessors(path):
    """the three ways a caller reads a base-level field by name."""
    checkpoint = read_checkpoint(str(path)).unwrap()
    sim = SimData(checkpoint)
    fields = get_base_fields(checkpoint, unpad=True)
    return {
        "get_base_fields": lambda name: fields[name],
        "SimData.__getitem__": lambda name: sim[name],
        "SimData.get_field": lambda name: sim.get_field(name),
    }


def hdf5(path, name):
    with h5py.File(path, "r") as file:
        return np.asarray(file[f"level_0/partition_0/hydro/{name}"][()])


@pytest.mark.parametrize(
    ("cells", "halo", "halo_attr"),
    [((3, 4, 5), 2, True), ((5, 3, 4), 1, True), ((3, 4, 5), 2, False), ((4, 7), 2, True), ((6,), 3, True)],
)
def test_cells_and_faces_equal_the_stored_values_through_every_accessor(tmp_path, cells, halo, halo_attr):
    # asymmetric cell counts on every axis: a read along the wrong axis changes the shape
    path, stored = write(tmp_path, cells, halo=halo, halo_attr=halo_attr)
    ndim = len(cells)
    for label, get in accessors(path).items():
        assert get("rho").shape == cells, label
        for comp in (1, 2, 3):
            # every component is cell-centered under its plain name, the out-of-plane ones
            # of a grid of fewer than three axes included
            cell = get(f"b{comp}")
            interior = tuple(slice(halo, -halo) for _ in cells)
            np.testing.assert_array_equal(cell, hdf5(path, f"primitives/b{comp}")[interior], err_msg=label)
            np.testing.assert_array_equal(cell, stored["cell"][f"b{comp}"], err_msg=label)
            if comp > ndim:
                with pytest.raises(KeyError):
                    get(f"b{comp}_face")
                continue
            face = get(f"b{comp}_face")
            on_disk = hdf5(path, f"magnetic/B{comp}/data")
            axis = ndim - comp
            assert face.shape == face_shape(cells, comp) == on_disk.shape, label
            np.testing.assert_array_equal(face, on_disk, err_msg=label)
            # the first and the last physical face along the normal axis
            np.testing.assert_array_equal(face.take(0, axis=axis), on_disk.take(0, axis=axis), err_msg=label)
            np.testing.assert_array_equal(face.take(-1, axis=axis), on_disk.take(cells[axis], axis=axis), err_msg=label)


@pytest.mark.parametrize("faces", ["group", "dataset"])
@pytest.mark.parametrize("cells", [(3, 4, 5), (4, 7)])
def test_a_file_with_the_faces_alone_gives_the_mean_of_the_two_faces_of_each_cell(tmp_path, cells, faces):
    path, stored = write(tmp_path, cells, cell_b=False, faces=faces)
    ndim = len(cells)
    for label, get in accessors(path).items():
        for comp in range(1, ndim + 1):
            on_disk = stored["face"][f"B{comp}"]
            axis = ndim - comp
            low = np.take(on_disk, range(0, cells[axis]), axis=axis)
            high = np.take(on_disk, range(1, cells[axis] + 1), axis=axis)
            np.testing.assert_array_equal(get(f"b{comp}"), 0.5 * (low + high), err_msg=label)
            np.testing.assert_array_equal(get(f"b{comp}_face"), on_disk, err_msg=label)
        if ndim == 2:
            # neither a cell field nor faces: the name is absent
            with pytest.raises(KeyError):
                get("b3")


def test_the_halo_of_a_dataset_is_read_from_its_stored_shape(tmp_path):
    # cells stored at the size of the grid are returned whole under a declared halo of two
    path, stored = write(tmp_path, (3, 4, 5), halo=2, cell_halo=0)
    for label, get in accessors(path).items():
        np.testing.assert_array_equal(get("rho"), stored["cell"]["rho"], err_msg=label)
        np.testing.assert_array_equal(get("b2"), stored["cell"]["b2"], err_msg=label)
        np.testing.assert_array_equal(get("b2_face"), stored["face"]["B2"], err_msg=label)


def test_a_dataset_of_neither_size_is_refused_by_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5), halo=2, cell_halo=3)
    checkpoint = read_checkpoint(str(path)).unwrap()
    with pytest.raises(ValueError, match=r"field 'rho' is stored with shape \(9, 10, 11\)"):
        get_base_fields(checkpoint, unpad=True)
    with pytest.raises(ValueError, match="field 'b1' is stored with shape"):
        SimData(checkpoint).get_field("b1")
    assert physical_region((3, 4, 6), (3, 4, 5), 2, "b1_face", staggered=2) == (slice(None),) * 3
    assert physical_region((7, 8, 10), (3, 4, 5), 2, "b1_face", staggered=2) == (slice(2, -2),) * 3
    with pytest.raises(ValueError, match="field 'b1_face' is stored with shape"):
        physical_region((3, 5, 5), (3, 4, 5), 2, "b1_face", staggered=2)


def test_a_face_domain_that_differs_from_its_dataset_is_refused(tmp_path):
    path, _ = write(tmp_path, (3, 4, 5))
    with h5py.File(path, "a") as file:
        fin = file["level_0/partition_0/hydro/magnetic/B1/domain/fin"]
        fin[...] = (5, 4, 3)
    checkpoint = read_checkpoint(str(path)).unwrap()
    field = checkpoint.base_level().partitions[0].hydro.magnetic["b1"]
    with pytest.raises(ValueError, match="domain of extent"):
        face_values(field, (3, 4, 5), 2)


def test_the_earlier_face_naming_stays_available_by_request(tmp_path):
    path, stored = write(tmp_path, (3, 4, 5))
    checkpoint = read_checkpoint(str(path)).unwrap()
    for unpad in (True, False):
        fields = get_base_fields(checkpoint, unpad=unpad, magnetic="face")
        for comp in (1, 2, 3):
            np.testing.assert_array_equal(fields[f"b{comp}"], stored["face"][f"B{comp}"])
    # without the request the padded read keeps the stored cell arrays, halo included
    padded = get_base_fields(checkpoint, unpad=False)
    assert padded["b1"].shape == (7, 8, 9) and padded["b1_face"].shape == (3, 4, 6)
    with pytest.raises(ValueError, match="magnetic must be"):
        get_base_fields(checkpoint, magnetic="edge")


@pytest.mark.parametrize("cell_b", [True, False])
def test_magnetic_pressure_and_energy_are_cell_centered(tmp_path, cell_b):
    cells = (3, 4, 5)
    path, stored = write(tmp_path, cells, cell_b=cell_b)
    sim = SimData(read_checkpoint(str(path)).unwrap())
    b = [sim.get_field(f"b{comp}") for comp in (1, 2, 3)]
    if cell_b:
        # the stored cell values differ from the face means here, so the equality below
        # tells which of the two the derived fields read
        assert all(np.abs(b[comp] - stored["cell"][f"b{comp + 1}"]).max() == 0.0 for comp in range(3))
    bsq = sum(component**2 for component in b)
    assert bsq.shape == cells and bsq.min() > 0.0
    np.testing.assert_allclose(sim.get_field("pmag"), 0.5 * bsq, rtol=1e-14)
    # gas at rest: the newtonian energy density is p / (gamma - 1) + B^2 / 2
    np.testing.assert_allclose(sim.get_field("energy"), stored["cell"]["pre"] / (GAMMA - 1.0) + 0.5 * bsq, rtol=1e-14)
    for comp in (1, 2, 3):
        np.testing.assert_array_equal(sim.get_field(f"b{comp}_mean"), b[comp - 1])


@pytest.mark.parametrize("name", ["b1", "b2", "b3", "pmag", "b1_face"])
def test_the_plotted_magnetic_field_lies_on_the_cells(tmp_path, name):
    cells = (3, 4, 5)
    path, stored = write(tmp_path, cells)
    sim = SimData(read_checkpoint(str(path)).unwrap())
    plotted = prepare_field_level(sim, name, 0, 3)
    assert plotted.values.shape == cells
    if name in ("b1", "b2", "b3"):
        np.testing.assert_array_equal(plotted.values, stored["cell"][name])


def test_two_partitions_stitch_the_cell_field_and_refuse_the_faces_by_name(tmp_path):
    cells = (3, 4, 6)
    path, stored = write(tmp_path, cells, partitions=[(0, 2), (2, 6)])
    checkpoint = read_checkpoint(str(path)).unwrap()
    sim = SimData(checkpoint)
    for comp in (1, 2, 3):
        np.testing.assert_array_equal(sim.get_field(f"b{comp}"), stored["cell"][f"b{comp}"])
        with pytest.raises(NotImplementedError, match="staggered faces"):
            sim.get_field(f"b{comp}_face")
    with pytest.raises(ValueError, match="single partition"):
        get_base_fields(checkpoint)


def test_two_partitions_with_the_faces_alone_refuse_the_cell_name(tmp_path):
    path, _ = write(tmp_path, (3, 4, 6), cell_b=False, partitions=[(0, 2), (2, 6)])
    sim = SimData(read_checkpoint(str(path)).unwrap())
    with pytest.raises(NotImplementedError, match="staggered faces"):
        sim.get_field("b1")
