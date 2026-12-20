# =============================================================================
# test_gr_bondi_cartesian_diagnostics.py
#
# the accretion diagnostics the shipped cartesian gr bondi example names, on a
# small real run of that example.
# - the horizon ledger: the rest mass booked through the stair-step surface of
#   cell faces around r = 3 M. the example starts gas at rest against the normal
#   observer (v^i = 0, W = 1), whose coordinate four-velocity is
#   u^r = -beta^r / alpha, so the rate through the sphere r = 3 M is
#     4 pi r^2 rho beta^r / alpha,   beta^r / alpha = 2M / (r sqrt(1 + 2M/r))
#   and the first step books that rate times the step, to the accuracy of a
#   stair-step surface on cells of 0.5 M
# - the totals grow from the first step to the second
# - the post-hoc reducers of the reader refuse the three-axis checkpoint by
#   name: the ring reducer integrates circles of a two-axis slice, the
#   spherical one spheres of a spherical checkpoint
#
# run: pytest -m simulation simbi/simulation/tests/test_gr_bondi_cartesian_diagnostics.py
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader import read_simulation
from simbi.reader.gr_accretion import (
    accretion_from_checkpoint,
    horizon_ledger,
    horizon_ledger_series,
    ring_accretion_from_checkpoint,
)
from simbi.simulation import runner
from simbi_configs.examples.grhd.gr_bondi_cartesian import GrBondiCartesian

pytestmark = pytest.mark.simulation

MASS = 1.0
SHELL = 3.0 * MASS
# the booked mass of the first step over the rate of the sphere r = 3 M times the
# step: measured 1.035 on 24^3 cells of 0.5 M, the excess of a stair-step surface
# that encloses the sphere; a ledger of another surface or sign misses by more
STAIRCASE = 0.1


def run(directory, steps):
    directory.mkdir()
    problem = GrBondiCartesian(
        resolution=(24, 24, 24), domain_radius=0.4, excision_radius=1.6, horizon_ledger=True,
        data_directory=str(directory), checkpoint_interval=1e9,
    )
    runner.run(problem, compute_mode="cpu", max_steps=steps)
    (final,) = sorted(directory.glob("*final*.h5"))
    return final


def test_horizon_ledger_of_the_example_books_the_infall_through_the_shell(tmp_path):
    first, second = run(tmp_path / "one", 1), run(tmp_path / "two", 2)
    with h5py.File(first, "r") as fh:
        time = float(fh["level_0"].attrs["time"])
        assert int(fh["level_0"].attrs["iteration"]) == 1
        assert fh["metadata"].attrs["spacetime"] == "schwarzschild_ks" and int(fh["metadata"].attrs["dimensions"]) == 3
        stored = {key: float(fh["bodies"][key][0]) for key in ("total_accreted_mass", "total_accreted_energy")}
        assert fh["bodies"]["mass"].shape == (1,) and float(fh["bodies"]["mass"][0]) == 0.0
    ledger = horizon_ledger(str(first))
    assert ledger["total_accreted_mass"] == stored["total_accreted_mass"]
    assert ledger["total_accreted_energy"] == stored["total_accreted_energy"]

    # gas at rest against the normal observer, rho = 1: the rate through r = 3 M
    rate = 4.0 * np.pi * SHELL**2 * 2.0 * MASS / (SHELL * np.sqrt(1.0 + 2.0 * MASS / SHELL))
    ratio = ledger["total_accreted_mass"] / (rate * time)
    print("booked over rate times step", ratio)
    assert abs(ratio - 1.0) < STAIRCASE, ratio

    series = horizon_ledger_series([str(first), str(second)])
    growth = series["total_accreted_mass"][1] / series["total_accreted_mass"][0]
    print("second total over first", growth)
    assert 1.5 < growth < 2.5, growth


def test_post_hoc_reducers_refuse_the_box_of_the_example_by_name(tmp_path):
    data = read_simulation(str(run(tmp_path / "one", 1)))
    assert data.get_field("rho").shape == (24, 24, 24)
    # 24 samples a ring broadcast against the stored arrays
    for samples in (256, 24):
        with pytest.raises(ValueError, match=r"two-axis cartesian kerr-schild slice \(x, y\).*grid axes=3"):
            ring_accretion_from_checkpoint(data, n_phi=samples)
    with pytest.raises(ValueError, match=r"spherical checkpoint on \(r\) or \(r, theta\).*coords=cartesian, grid axes=3"):
        accretion_from_checkpoint(data)
