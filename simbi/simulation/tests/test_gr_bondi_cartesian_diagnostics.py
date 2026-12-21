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
# - the two stored rates are the receipt of the last accepted step: zero in
#   the checkpoint that precedes the first step, and after one and after two
#   accepted steps each rate times that step equals the step's change of its
#   total, the covariant energy with its sign. the raw datasets and the reader
#   agree. the second step books other rates than the first, so a rate left
#   from an earlier step fails
# - a run resumed after its first step publishes the bodies datasets of the
#   uninterrupted run bit for bit, rates included
# - the checkpoint records the kind of its body, and the reader identifies the
#   horizon by it; a real newtonian binary, whose two bodies are point masses
#   on a flat background, is refused by name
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
    horizon_identity,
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


def run(directory, steps, resume=None):
    directory.mkdir()
    extra = {} if resume is None else {"checkpoint_file": str(resume)}
    problem = GrBondiCartesian(
        resolution=(24, 24, 24), domain_radius=0.4, excision_radius=1.6, horizon_ledger=True,
        data_directory=str(directory), checkpoint_interval=1e9, **extra,
    )
    runner.run(problem, compute_mode="cpu", max_steps=steps)
    (final,) = sorted(directory.glob("*final*.h5"))
    return final


LEDGER = {"mdot": "accretion_rate", "edot": "accretion_energy_rate", "total_accreted_mass": "total_accreted_mass", "total_accreted_energy": "total_accreted_energy"}


def raw_ledger(path):
    """(time, iteration, the four ledger datasets of the only body) as the file stores them"""
    with h5py.File(path, "r") as fh:
        bodies = fh["bodies"]
        assert all(bodies[name].shape == (1,) for name in LEDGER.values())
        stored = {key: float(bodies[name][0]) for key, name in LEDGER.items()}
        return float(fh["level_0"].attrs["time"]), int(fh["level_0"].attrs["iteration"]), stored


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


def test_the_stored_rates_are_the_receipt_of_the_last_accepted_step(tmp_path):
    first, second = run(tmp_path / "one", 1), run(tmp_path / "two", 2)
    (initial,) = sorted((tmp_path / "one").glob("*000_000.h5"))
    states = [raw_ledger(path) for path in (initial, first, second)]
    assert [iteration for _, iteration, _ in states] == [0, 1, 2]

    # the file, the reader and the series reader hold the same four numbers
    for path, (_, _, stored) in zip((initial, first, second), states):
        with h5py.File(path, "r") as fh:
            assert fh["bodies"].attrs["kind_0"] == "horizon" and float(fh["bodies"]["mass"][0]) == 0.0
        identity = horizon_identity(str(path))
        assert (identity["index"], identity["basis"]) == (0, "recorded")
        assert horizon_ledger(str(path)) == stored
    series = horizon_ledger_series([str(initial), str(first), str(second)])
    for key in LEDGER:
        assert series[key].tolist() == [stored[key] for _, _, stored in states]

    # before the first step the ledger is empty
    assert states[0][2] == {"mdot": 0.0, "edot": 0.0, "total_accreted_mass": 0.0, "total_accreted_energy": 0.0}

    # after each accepted step: rate times the step is the step's change of the total
    for (before_time, _, before), (time, iteration, after) in zip(states, states[1:]):
        step = time - before_time
        assert step > 0.0
        for rate, total in (("mdot", "total_accreted_mass"), ("edot", "total_accreted_energy")):
            change = after[total] - before[total]
            print(f"step {iteration}: {rate} = {after[rate]!r}, change of {total} over the step = {change / step!r}")
            assert change != 0.0 and after[rate] != 0.0, (iteration, rate, after[rate], change)
            assert np.sign(after[rate]) == np.sign(change), (iteration, rate)
            # the clock and the total are running sums: the step and the change carry
            # their rounding, a few parts in 1e16 of numbers of order one to ten
            assert abs(after[rate] * step / change - 1.0) < 1e-12, (iteration, rate, after[rate] * step, change)
    # mass falls in and the booked covariant energy of this start is negative
    assert states[1][2]["mdot"] > 0.0 and states[1][2]["edot"] < 0.0
    # the second step books other rates than the first: a rate kept from an earlier step
    # would miss the second step's change by this much
    for rate in ("mdot", "edot"):
        assert abs(states[2][2][rate] / states[1][2][rate] - 1.0) > 1e-3, (rate, states[1][2][rate], states[2][2][rate])


def test_a_resumed_run_publishes_the_ledger_and_the_rates_of_the_uninterrupted_run(tmp_path):
    first, whole = run(tmp_path / "one", 1), run(tmp_path / "two", 2)
    resumed = run(tmp_path / "resumed", 2, resume=first)
    assert raw_ledger(first)[2]["mdot"] != 0.0, "the first step left no rate for the restart to carry"
    time, iteration, stored = raw_ledger(resumed)
    assert (time, iteration) == raw_ledger(whole)[:2] and iteration == 2
    assert stored == raw_ledger(whole)[2], (stored, raw_ledger(whole)[2])
    assert stored["mdot"] != raw_ledger(first)[2]["mdot"]
    with h5py.File(resumed, "r") as got, h5py.File(whole, "r") as want:
        for name in want["bodies"]:
            assert np.array_equal(got["bodies"][name][()], want["bodies"][name][()]), name
        assert got["bodies"].attrs["kind_0"] == "horizon"


def test_a_newtonian_binary_holds_no_horizon(tmp_path):
    from simbi.simulation.tests.test_binary_rotating_equilibrium import _run

    _run(tmp_path, "binary", 16, False, end_time=0.01)
    (final,) = sorted((tmp_path / "binary" / "run").glob("*final*.h5"))
    with h5py.File(final, "r") as fh:
        mass = fh["bodies"]["mass"][()]
        assert mass.shape == (2,) and abs(mass[0] - 2.0 / 3.0) < 1e-12 and abs(mass[1] - 1.0 / 3.0) < 1e-12
        assert fh["metadata"].attrs["spacetime"] == "minkowski" and fh["metadata"].attrs["regime"] == "newtonian"
        assert [fh["bodies"].attrs[f"kind_{ii}"] for ii in range(2)] == ["gravitational", "gravitational"]
    for reader in (horizon_ledger, horizon_identity, lambda path: horizon_ledger_series([path])):
        with pytest.raises(ValueError, match="records the background 'minkowski' on the 'cartesian' chart.*none of them a horizon"):
            reader(str(final))
