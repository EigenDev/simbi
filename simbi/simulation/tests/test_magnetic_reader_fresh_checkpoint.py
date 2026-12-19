# =============================================================================
# test_magnetic_reader_fresh_checkpoint.py
#
# the magnetic accessors of the checkpoint reader on files the backend writes:
# a three-axis spherical newtonian run on 8 x 12 x 10 cells, a relativistic
# (r, theta) run on 16 x 8 cells whose azimuthal component lives at cell
# centers alone, and a refined relativistic cartesian run. each accessor is
# compared with the datasets read through h5py:
# - b1, b2, b3: the stored cell arrays without their halo
# - b1_face, b2_face, b3_face: the stored face arrays, first face to last
# - magnetic pressure and energy: the cell-centered formulas
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.io import get_base_fields, read_checkpoint
from simbi.simulation import runner


def _polar_shell():
    from simbi_configs.examples.newtonian.nmhd_polar_shell_3d import NewtonianPolarShell3D

    p = NewtonianPolarShell3D.from_cli([])
    p.resolution = (8, 12, 10)
    return p, (10, 12, 8), 3


def _monopole():
    from simbi_configs.examples.srmhd.flat_srmhd_monopole import FlatSrmhdMonopole

    return FlatSrmhdMonopole.from_cli(["--nr", "16", "--npolar", "8"]), (8, 16), 2


def _final(problem, tmp_path):
    problem.data_directory = str(tmp_path) + "/"
    problem.end_time = 10.0
    problem.checkpoint_interval = 10.0
    runner.run(problem, compute_mode="cpu", max_steps=2)
    return sorted(tmp_path.glob("*final*.h5"))[-1]


@pytest.mark.parametrize("build", [_polar_shell, _monopole])
def test_every_accessor_returns_the_stored_cells_and_faces(build, tmp_path):
    problem, cells, face_components = build()
    name = _final(problem, tmp_path)
    with h5py.File(name, "r") as fh:
        hydro = fh["level_0/partition_0/hydro"]
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        stored_cell = {f"b{c}": np.asarray(hydro[f"primitives/b{c}"][()]) for c in (1, 2, 3)}
        stored_face = {f"b{c}": np.asarray(hydro[f"magnetic/B{c}/data"][()]) for c in range(1, face_components + 1)}
        assert f"B{face_components + 1}" not in hydro["magnetic"]
        rho = np.asarray(hydro["primitives/rho"][()])
    assert halo > 0 and rho.shape == tuple(n + 2 * halo for n in cells)
    interior = tuple(slice(halo, -halo) for _ in cells)
    checkpoint = read_checkpoint(str(name)).unwrap()
    sim = SimData(checkpoint)
    fields = get_base_fields(checkpoint, unpad=True)
    readers = {
        "get_base_fields": lambda key: fields[key],
        "SimData.__getitem__": lambda key: sim[key],
        "SimData.get_field": lambda key: sim.get_field(key),
    }
    for label, get in readers.items():
        for comp in (1, 2, 3):
            key = f"b{comp}"
            cell = get(key)
            assert cell.shape == cells, (label, key)
            np.testing.assert_array_equal(cell, stored_cell[key][interior], err_msg=f"{label} {key}")
            if comp > face_components:
                with pytest.raises(KeyError):
                    get(f"{key}_face")
                continue
            face = get(f"{key}_face")
            axis = len(cells) - comp
            assert face.shape == tuple(n + (1 if ax == axis else 0) for ax, n in enumerate(cells)), (label, key)
            np.testing.assert_array_equal(face, stored_face[key], err_msg=f"{label} {key}_face")
            np.testing.assert_array_equal(face.take(0, axis=axis), stored_face[key].take(0, axis=axis))
            np.testing.assert_array_equal(face.take(-1, axis=axis), stored_face[key].take(cells[axis], axis=axis))
    # the field is nonzero, so the comparisons above compare values
    assert max(np.abs(stored_face[key]).max() for key in stored_face) > 0.0
    b = [sim.get_field(f"b{comp}") for comp in (1, 2, 3)]
    v = [sim.get_field(f"v{comp}") for comp in (1, 2, 3)]
    bsq = sum(component**2 for component in b)
    if sim.metadata.regime == "rmhd":
        vsq = sum(component**2 for component in v)
        vdb = sum(vc * bc for vc, bc in zip(v, b))
        want = 0.5 * (bsq * (1.0 - vsq) + vdb**2)
    else:
        want = 0.5 * bsq
        vsq = sum(component**2 for component in v)
        gamma = sim.metadata.gamma
        energy = sim.get_field("p") / (gamma - 1.0) + 0.5 * sim.get_field("rho") * vsq + 0.5 * bsq
        np.testing.assert_allclose(sim.get_field("energy"), energy, rtol=1e-13)
    assert sim.get_field("pmag").shape == cells
    np.testing.assert_allclose(sim.get_field("pmag"), want, rtol=1e-13, atol=1e-300)


def test_a_refined_level_returns_cells_and_faces_of_its_own_grid(tmp_path):
    from simbi_configs.examples.srmhd.refined_rmhd_blast import RefinedRmhdBlast

    name = _final(RefinedRmhdBlast.from_cli([]), tmp_path)
    sim = SimData(read_checkpoint(str(name)).unwrap())
    assert sim.num_levels >= 2
    with h5py.File(name, "r") as fh:
        for level in range(sim.num_levels):
            hydro = fh[f"level_{level}/partition_0/hydro"]
            halo = int(fh[f"level_{level}/mesh"].attrs["halo_width"])
            rho = sim.get_field("rho", level)
            interior = tuple(slice(halo, -halo) for _ in rho.shape)
            for comp in (1, 2, 3):
                cell = sim.get_field(f"b{comp}", level)
                assert cell.shape == rho.shape, (level, comp)
                np.testing.assert_array_equal(cell, np.asarray(hydro[f"primitives/b{comp}"][()])[interior])
            for comp in (1, 2):
                face = sim.get_field(f"b{comp}_face", level)
                np.testing.assert_array_equal(face, np.asarray(hydro[f"magnetic/B{comp}/data"][()]))
            assert sim.get_field("pmag", level).shape == rho.shape
