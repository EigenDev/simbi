# =============================================================================
# project_kitp_driven_boundary.py
#
# the kitp thin-disk config (Duffell+2024 comparison) runs with dynamic
# (dirichlet-to-equilibrium) boundaries on all four faces plus the buffer
# sponge, under the locally isothermal closure. this gate drives the full
# stack a few steps at reduced resolution and pins the three failure modes this
# combination admits:
# - the driven prescription must lower against the isothermal regime spec
#   ([rho, vx, vy], no pressure slot) and fill every ghost cell, corners
#   included (an interior-clamped driven band left corner ghosts at rho = 0,
#   which a viscous 3x3 stencil reads as gas);
# - the ghost temperature must be the clamped continuation of the initial
#   p/rho; the constructor's uniform cs^2 = 1 would book a ~1000x
#   spurious wall pressure into every boundary flux on a cold disk edge;
# - the evolved state stays finite and positive.
# =============================================================================
import glob
import os

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi_configs.science.projects.kitp_comp import BinaryThinDiskSimulation


@pytest.mark.simulation
def test_kitp_disk_steps_with_driven_boundaries(tmp_path) -> None:
    d = str(tmp_path) + "/"
    p = BinaryThinDiskSimulation(
        zones_per_separation=10,
        data_directory=d,
        checkpoint_interval=1.0e30,
    )
    runner.run(p, compute_mode="cpu", max_steps=5)

    assert not glob.glob(os.path.join(d, "*crashed*")), "kitp run crashed"
    final = glob.glob(os.path.join(d, "*final*.h5"))
    assert final, "no final checkpoint written"
    with h5py.File(final[0]) as h:
        prim = h["level_0/partition_0/hydro/primitives"]
        rho = prim["rho"][:]
        assert np.isfinite(rho).all(), "non-finite density"
        # the checkpoint includes the ghost halo: a zero anywhere means an
        # unwritten ghost; the corner blocks are where an interior-clamped fill leaves zeros.
        assert float(rho.min()) > 0.0, (
            f"density non-positive (min {rho.min():.3e}) — unwritten ghost cells?"
        )
        if "pre" in prim:
            pre = prim["pre"][:]
            assert np.isfinite(pre).all(), "non-finite pressure"
            assert float(pre.min()) > 0.0, "pressure non-positive"
            cs2 = pre / rho
        else:
            cs2 = h["level_0/iso_cs2"][:]
        assert cs2.shape == rho.shape
        assert np.isfinite(cs2).all() and float(cs2.min()) > 0
        # a ghost with the constructor's uniform temperature has cs^2 = 1.
        assert float(cs2.max()) < 0.05, (
            f"p/rho max {cs2.max():.3e}: a ghost kept the uniform cs^2 = 1 "
            f"instead of the clamped local temperature"
        )
