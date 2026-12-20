# =============================================================================
# test_jet_rz_example_components.py
#
# the shipped (r, z) jet examples state a core moving along the axis at
# v_z = 0.5 and swirling at v_phi = 0.3 r / R0, a uniform axial field b_z on the
# axial faces and a uniform azimuthal field b_phi at the cell centers. the
# initial checkpoint, read through h5py, holds them in coordinate order:
# (v1, v2, v3) = (v_r, v_phi, v_z) and (b1, b2, b3) = (B_r, B_phi, B_z).
# the first step turns the swirl into a centrifugal push inside the core and
# the azimuthal field into an inward pull outside it.
#
# run: pytest -m simulation simbi/simulation/tests/test_jet_rz_example_components.py
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi_configs.examples.isothermal.imhd_jet_rz import IsothermalJetRz
from simbi_configs.examples.newtonian.nmhd_jet_rz import R0, R_IN, R_OUT, NewtonianJetRz

pytestmark = pytest.mark.simulation

NR, NZ = 36, 8


def _raw(path):
    with h5py.File(path, "r") as fh:
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        inner = (slice(halo, -halo), slice(halo, -halo))
        hydro = fh["level_0/partition_0/hydro"]
        out = {name: np.asarray(hydro["primitives"][name][()])[inner] for name in hydro["primitives"]}
        out.update({name: np.asarray(hydro["magnetic"][name]["data"][()]) for name in hydro["magnetic"]})
        out["time"] = float(fh["level_0"].attrs["time"])
    return out


@pytest.mark.parametrize("example", [NewtonianJetRz, IsothermalJetRz])
def test_the_jet_moves_along_the_axis_and_swirls_about_it(example, tmp_path):
    problem = example.from_cli([])
    problem.resolution = (NR, NZ, 1)
    problem.data_directory = str(tmp_path) + "/"
    problem.checkpoint_interval = 10.0
    runner.run(problem, compute_mode="cpu", max_steps=1)
    start = _raw(sorted(tmp_path.glob("*000_000.h5"))[0])
    end = _raw(sorted(tmp_path.glob("*final*.h5"))[-1])

    radius = np.broadcast_to(R_IN + (np.arange(NR) + 0.5) * (R_OUT - R_IN) / NR, (NZ, NR))
    core = radius < R0
    assert 4 < core[0].sum() < NR - 4
    assert np.array_equal(start["v1"], np.zeros((NZ, NR)))
    assert np.allclose(start["v2"], np.where(core, 0.3 * radius / R0, 0.0), rtol=0.0, atol=1e-15)
    assert np.array_equal(start["v3"], np.where(core, 0.5, 0.0))

    faces = R_IN + np.arange(NR + 1) * (R_OUT - R_IN) / NR
    assert np.allclose(start["B1"], np.broadcast_to(problem.br * R_IN / faces, (NZ, NR + 1)), rtol=1e-15, atol=0.0)
    assert np.array_equal(start["B2"], np.full((NZ + 1, NR), problem.bz))
    assert np.allclose(start["b1"], 0.5 * (start["B1"][:, :-1] + start["B1"][:, 1:]), rtol=0.0, atol=1e-16)
    assert np.array_equal(start["b2"], np.full((NZ, NR), problem.bphi)), np.unique(start["b2"])
    assert np.array_equal(start["b3"], np.full((NZ, NR), problem.bz)), np.unique(start["b3"])

    # the radial acceleration of the first step, two cells or more from the core's edge and
    # from the radial boundaries: (v_phi^2 - B_phi^2 / rho) / r inside the core, where the
    # swirl outweighs the field, and -B_phi^2 / (rho r) in the still gas outside it
    edge = int(core[0].sum())
    inside = (slice(None), slice(3, edge - 3))
    outside = (slice(None), slice(edge + 3, NR - 3))
    acceleration = end["v1"] / end["time"]
    swirl = (0.3 * radius / R0) ** 2
    pull = problem.bphi**2 / radius
    # measured, both closures: the ratio to the stated acceleration is 0.9996 to 0.9999
    # outside the core and 0.9986 to 0.9989 inside it. with the two velocity columns exchanged
    # the swirl term is 0.25 / r in place of (0.3 r / R0)^2 / r, a factor of 6 or more here
    assert np.all(acceleration[outside] < 0.0)
    assert np.abs(acceleration[outside] / (-pull[outside]) - 1.0).max() < 5e-3, np.abs(acceleration[outside] / (-pull[outside]) - 1.0).max()
    expected = (swirl / radius - pull / 10.0)[inside]
    assert np.abs(acceleration[inside] / expected - 1.0).max() < 5e-3, np.abs(acceleration[inside] / expected - 1.0).max()
