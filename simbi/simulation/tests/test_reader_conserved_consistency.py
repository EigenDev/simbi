# =============================================================================
# test_reader_conserved_consistency.py
#
# the reader's contracted quantities against the conserved fields a run stores,
# on every curved chart the frontend admits and on flat controls.
#
# a run writes its primitives and its conserved state side by side. on a curved
# background the conserved state is
#   den = D,  m_i = S_i (covariant),  nrg = alpha tau + (alpha - 1) D - beta^i S_i
# for the magnetized gas, with the metric at the volume centroid of each cell,
# and the same three fields times sqrt(det gamma) for the gas, with the metric
# at the cell midpoint. on a flat background it is D, the physical momentum and
# tau. the reader computes D, m_i and energy (tau) from the stored primitives;
# the lapse, the shift and sqrt(det gamma) are written here in closed form:
#   alpha = 1 / sqrt(1 + H),  beta^i = H / (1 + H) d_i r / flat_ii,  H = 2M / r
#   sqrt(det gamma) = sqrt(1 + H) times 1, R or r^2 sin(theta)
# every state moves along each stored velocity component, and the magnetized
# ones carry each field component. each case is compared twice: on the initial
# checkpoint and on the checkpoint after one step, which holds a later time and
# a changed conserved state.
#
# on a flat line of magnetized relativistic gas the stored D and rho give the
# lorentz factor W = D / rho, and the reader's u is sqrt(W^2 - 1) for a state
# whose normal velocity is negative and whose transverse velocity is nonzero.
#
# the kerr background runs on its five layouts (gas: cartesian box, cylindrical
# box, spherical (r, theta) with three velocity components; magnetized gas:
# cartesian box, spherical (r, theta)), with both signs of the spin and masses
# other than one, and at spin zero (a run starts on a curved background with a
# positive mass). its lapse, shift and sqrt(det gamma) come from
# kerr_reference.py: the cartesian kerr-schild four-metric pulled back to the
# chart and split by linear algebra. as a control, a copy of each kerr
# checkpoint that records the opposite spin is read against the same stored
# conserved state.
#
# run: pytest -m simulation simbi/simulation/tests/test_reader_conserved_consistency.py
# =============================================================================

import itertools
import shutil
from typing import Annotated

import h5py
import numpy as np
import pytest

from simbi import ProblemParam, SimbiProblem
from simbi.reader.adapter import SimData
from simbi.reader.io import read_checkpoint
from simbi.reader.tests import kerr_reference as kerr
from simbi.simulation import runner
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver, Spacetime

pytestmark = pytest.mark.simulation

MASS = 1.0
RHO, PRE = 1.0, 0.1

# the departure of each stored conserved field from the value built from the reader,
# over the largest size of that field on the grid. the stored primitives are the
# recovery of the stored conserved state, converged to its own tolerance; measured
# 2.1e-13 or less for the magnetized gas and 8.3e-15 or less for the gas. reading the
# metric at the other point of the cell moves the energy of the (R, z) plane by 9e-5 of
# its size for the magnetized gas and 5e-4 for the gas
TOLERANCE = 5e-12


class _Uniform(SimbiProblem):
    """a uniform row and uniform magnetic generators on any chart. `ramp` raises the
    density linearly along the cell order, by that fraction over the grid, for a
    cartesian line, which a uniform state leaves at rest in its own frame."""

    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0)]
    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.SCHWARZSCHILD_KS)]
    schwarzschild_mass: Annotated[float, ProblemParam(MASS)]
    regime: Annotated[Regime, ProblemParam(Regime.RHD)]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN)]
    solver: Annotated[Solver, ProblemParam(Solver.HLLE)]
    end_time: Annotated[float, ProblemParam(1.0)]
    checkpoint_interval: Annotated[float, ProblemParam(100.0)]

    row: tuple = ()
    field: tuple = ()
    ramp: float = 0.0

    def initial_primitive_state(self):
        cells = tuple(self.resolution) if isinstance(self.resolution, (tuple, list)) else (self.resolution,)
        total = int(np.prod(cells))
        density, rest = self.row[0], self.row[1:]
        gas = lambda: ((density * (1.0 + self.ramp * nth / total), *rest) for nth in range(total))
        if not self.field:
            return gas
        # the magnetic generators follow the grid: the faces across each grid axis, then
        # the cell centers of the components off the grid
        generators = []
        for nth, value in enumerate(self.field):
            count = int(np.prod([n + (1 if axis == nth else 0) for axis, n in enumerate(cells)])) if nth < len(cells) else total
            generators.append(lambda value=value, count=count: itertools.repeat(value, count))
        return (gas, *generators)


def problem_class(resolution, bounds, periodic=()):
    kind = int if isinstance(resolution, int) else tuple[(int,) * len(resolution)]
    # one condition a side, two sides a grid axis
    sides = [
        BoundaryCondition.PERIODIC if axis in periodic else BoundaryCondition.OUTFLOW
        for axis in range(len(bounds))
        for _ in range(2)
    ]
    return type(
        "Uniform",
        (_Uniform,),
        {
            "__annotations__": {
                "resolution": Annotated[kind, ProblemParam(resolution)],
                "bounds": Annotated[list[tuple[float, float]], ProblemParam(bounds)],
                "boundary_conditions": Annotated[list[str], ProblemParam(sides)],
            }
        },
    )


# velocity: the stored components in stored order. field: the generators in generator
# order. slots: the coordinate of each stored velocity component. axes: the coordinate of
# each grid axis.
CASES = {
    "rmhd cylindrical (R, z)": dict(
        regime=Regime.RMHD, coord_system=CoordSystem.CYLINDRICAL, system="cylindrical",
        bounds=[(4.0, 10.0), (-3.0, 3.0)], resolution=(12, 10), axes=(0, 2), slots=(0, 1, 2),
        velocity=(0.1, 0.02, -0.05), field=(0.03, 0.07, 0.05),
    ),
    "rhd cylindrical (R, z)": dict(
        regime=Regime.RHD, coord_system=CoordSystem.CYLINDRICAL, system="cylindrical",
        bounds=[(4.0, 10.0), (-3.0, 3.0)], resolution=(12, 10), axes=(0, 2), slots=(0, 1, 2),
        velocity=(0.1, 0.02, -0.05), field=(),
    ),
    "rhd cylindrical (R, phi)": dict(
        regime=Regime.RHD, coord_system=CoordSystem.PLANAR_CYLINDRICAL, system="cylindrical",
        bounds=[(4.0, 12.0), (0.0, 2.0 * np.pi)], resolution=(12, 10), axes=(0, 1), slots=(0, 1),
        velocity=(0.1, 0.02), field=(), periodic=(1,),
    ),
    "rhd spherical r": dict(
        regime=Regime.RHD, coord_system=CoordSystem.SPHERICAL, system="spherical",
        bounds=[(3.0, 9.0)], resolution=16, axes=(0,), slots=(0,),
        velocity=(0.1,), field=(),
    ),
    "rhd spherical (r, theta)": dict(
        regime=Regime.RHD, coord_system=CoordSystem.SPHERICAL, system="spherical",
        bounds=[(3.0, 9.0), (0.6, 2.4)], resolution=(12, 10), axes=(0, 1), slots=(0, 1),
        velocity=(0.1, 0.02), field=(),
    ),
    "rmhd spherical r": dict(
        regime=Regime.RMHD, coord_system=CoordSystem.SPHERICAL, system="spherical",
        bounds=[(3.0, 9.0)], resolution=16, axes=(0,), slots=(0, 1, 2),
        velocity=(0.1, 0.02, 0.01), field=(0.03, 0.01, 0.008),
    ),
    "rmhd cartesian (x, y, z)": dict(
        regime=Regime.RMHD, coord_system=CoordSystem.CARTESIAN, system="cartesian",
        bounds=[(3.0, 6.0), (-2.0, 3.0), (1.0, 4.0)], resolution=(8, 6, 5), axes=(0, 1, 2), slots=(0, 1, 2),
        velocity=(0.1, 0.05, -0.08), field=(0.03, 0.07, 0.05),
    ),
    "rhd cartesian (x, y, z)": dict(
        regime=Regime.RHD, coord_system=CoordSystem.CARTESIAN, system="cartesian",
        bounds=[(3.0, 6.0), (-2.0, 3.0), (1.0, 4.0)], resolution=(8, 6, 5), axes=(0, 1, 2), slots=(0, 1, 2),
        velocity=(0.1, 0.05, -0.08), field=(),
    ),
}
FLAT = {
    "rmhd cylindrical (R, z)": dict(CASES["rmhd cylindrical (R, z)"], velocity=(0.1, 0.3, -0.05)),
    "rhd spherical (r, theta)": dict(CASES["rhd spherical (r, theta)"], velocity=(0.1, 0.3)),
}

UNGRIDDED = {"cartesian": (0.0, 0.0, 0.0), "cylindrical": (0.0, 0.0, 0.0), "spherical": (0.0, 0.5 * np.pi, 0.0)}


def run_case(case, spacetime, directory):
    cls = problem_class(case["resolution"], case["bounds"], case.get("periodic", ()))
    problem = cls.from_cli([])
    problem.regime = case["regime"]
    problem.coord_system = case["coord_system"]
    problem.spacetime = spacetime
    problem.row = (RHO, *case["velocity"], PRE)
    problem.field = case["field"]
    problem.ramp = case.get("ramp", 0.0)
    if "mass" in case:
        problem.schwarzschild_mass, problem.kerr_spin = case["mass"], case["spin"]
    problem.data_directory = str(directory) + "/"
    runner.run(problem, compute_mode="cpu", max_steps=1)
    first = sorted(directory.glob("*000_000.h5"))
    assert len(first) == 1, sorted(directory.iterdir())
    return first[0]


# the smallest change of a conserved field over the step, relative to its size, that
# counts as an evolved state: ten orders above the rounding of a stored field and
# below the largest change of every case, the smallest of which is 1.9e-3 (the density
# of the cartesian line)
ADVANCED = 1e-6


def stages(case, spacetime, directory):
    """the initial checkpoint and the one after a step, as (stage, path, conserved)
    pairs. the second holds iteration 1, a later time, and a conserved state that
    differs from the first."""
    initial = run_case(case, spacetime, directory)
    final = sorted(directory.glob("*final*.h5"))
    assert len(final) == 1, sorted(directory.iterdir())
    ndim = len(case["axes"])
    before, after = raw_conserved(initial, ndim, 0), raw_conserved(final[0], ndim, 1)
    with h5py.File(final[0], "r") as fh:
        assert float(fh["level_0"].attrs["time"]) > 0.0
    assert sorted(before) == sorted(after)
    change = {name: departure(before[name], after[name]) for name in before}
    print("change over the step", change)
    assert max(change.values()) > ADVANCED, change
    return [("initial", initial, before), ("evolved", final[0], after)]


def raw_conserved(path, ndim, iteration):
    with h5py.File(path, "r") as fh:
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        inner = (slice(halo, -halo),) * ndim
        assert int(fh["level_0"].attrs["iteration"]) == iteration
        return {name: np.asarray(fh["level_0/conserved"][name][()])[inner] for name in fh["level_0/conserved"]}


def sample_points(case):
    """the coordinates at which the run evaluates its metric: the volume centroid of a
    cell for the magnetized gas, the midpoint for the gas."""
    cells = case["resolution"] if isinstance(case["resolution"], tuple) else (case["resolution"],)
    ndim = len(cells)
    q = []
    for coordinate in range(3):
        if coordinate not in case["axes"]:
            q.append(np.full((1,) * ndim, UNGRIDDED[case["system"]][coordinate]))
            continue
        grid_axis = case["axes"].index(coordinate)
        lo_bound, hi_bound = case["bounds"][grid_axis]
        edges = lo_bound + (hi_bound - lo_bound) * np.arange(cells[grid_axis] + 1) / cells[grid_axis]
        lo, hi = edges[:-1], edges[1:]
        centers = 0.5 * (lo + hi)
        if case["regime"] == Regime.RMHD:
            if (case["system"], coordinate) == ("cylindrical", 0):
                centers = (2.0 / 3.0) * (hi**3 - lo**3) / (hi**2 - lo**2)
            elif (case["system"], coordinate) == ("spherical", 0):
                centers = 0.75 * (hi**4 - lo**4) / (hi**3 - lo**3)
            elif (case["system"], coordinate) == ("spherical", 1):
                centers = ((np.sin(hi) - hi * np.cos(hi)) - (np.sin(lo) - lo * np.cos(lo))) / (np.cos(lo) - np.cos(hi))
        shape = [1] * ndim
        shape[ndim - 1 - grid_axis] = -1
        q.append(centers.reshape(shape))
    return q


def lapse_shift_measure(case):
    """alpha, beta^i in coordinate order and sqrt(det gamma) at the sample points."""
    q = sample_points(case)
    if case["system"] == "cartesian":
        r = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        radial, chart_measure = [q[0] / r, q[1] / r, q[2] / r], 1.0
    elif case["system"] == "cylindrical":
        r = np.sqrt(q[0] ** 2 + q[2] ** 2)
        radial, chart_measure = [q[0] / r, 0.0 * r, q[2] / r], q[0]
    else:
        r = q[0] + 0.0 * q[1]
        radial, chart_measure = [1.0 + 0.0 * r, 0.0 * r, 0.0 * r], q[0] ** 2 * np.sin(q[1])
    h = 2.0 * MASS / r
    return 1.0 / np.sqrt(1.0 + h), [h / (1.0 + h) * c for c in radial], np.sqrt(1.0 + h) * chart_measure


def departure(stored, built):
    stored, built = np.asarray(stored), np.broadcast_to(built, np.shape(stored))
    return float(np.max(np.abs(stored - built)) / np.max(np.abs(stored)))


def kerr_lapse_shift_measure(case, spin):
    """alpha, beta^i in coordinate order and sqrt(det gamma) of the kerr reference of
    the mass of the case and the given spin, at the sample points."""
    q = sample_points(case)
    alpha, beta, gamma = kerr.three_plus_one(kerr.four_metric(case["system"], q, case["mass"], spin))
    return alpha, [beta[..., ii] for ii in range(3)], np.sqrt(np.linalg.det(gamma))


def curved_departures(case, sim, cons, pieces=None):
    """the departure of each stored conserved field of a curved run from the field
    built from the reader, and the reader's momentum components. `pieces` is the lapse,
    shift and sqrt(det gamma); the schwarzschild closed forms without it."""
    alpha, shift, root = pieces or lapse_shift_measure(case)
    measure = 1.0 if case["regime"] == Regime.RMHD else root
    density = sim.get_field("D")
    momentum = [sim.get_field(f"m{nth + 1}") for nth in range(len(case["slots"]))]
    assert sorted(name for name in cons if name.startswith("m")) == [f"m{nth + 1}" for nth in range(len(momentum))]
    energy = alpha * sim.get_field("energy") + (alpha - 1.0) * density
    for nth, slot in enumerate(case["slots"]):
        energy = energy - shift[slot] * momentum[nth]
    departures = {"den": departure(cons["den"], measure * density), "nrg": departure(cons["nrg"], measure * energy)}
    for nth, component in enumerate(momentum):
        departures[f"m{nth + 1}"] = departure(cons[f"m{nth + 1}"], measure * component)
    return departures, momentum


@pytest.mark.parametrize("label", sorted(CASES))
def test_curved_conserved_state_is_rebuilt_from_the_reader(tmp_path, label):
    case = CASES[label]
    for stage, path, cons in stages(case, Spacetime.SCHWARZSCHILD_KS, tmp_path):
        sim = SimData(read_checkpoint(str(path)).unwrap())
        assert sim.metadata.spacetime == "schwarzschild_ks" and sim.metadata.regime == case["regime"].value
        departures, momentum = curved_departures(case, sim, cons)
        print(label, stage, departures)
        assert max(departures.values()) < TOLERANCE, (stage, departures)
        # the state exercises the metric: every momentum component is nonzero, and the
        # plain sum of squares gives a lorentz factor that differs from the reader's
        assert all(np.min(np.abs(component)) > 0.0 for component in momentum), stage
        plain = 1.0 / np.sqrt(1.0 - sum(sim.get_field(f"v{nth + 1}") ** 2 for nth in range(len(case["slots"]))))
        assert np.max(np.abs(sim.get_field("W") / plain - 1.0)) > 1e-3, stage


@pytest.mark.parametrize("label", sorted(FLAT))
def test_flat_conserved_state_is_rebuilt_from_the_reader(tmp_path, label):
    # the flat background stores physical components: D, the momentum and tau as they are
    case = FLAT[label]
    for stage, path, cons in stages(case, Spacetime.MINKOWSKI, tmp_path):
        sim = SimData(read_checkpoint(str(path)).unwrap())
        departures = {"den": departure(cons["den"], sim.get_field("D")), "nrg": departure(cons["nrg"], sim.get_field("energy"))}
        for nth in range(len(case["slots"])):
            departures[f"m{nth + 1}"] = departure(cons[f"m{nth + 1}"], sim.get_field(f"m{nth + 1}"))
        print(label, stage, departures)
        assert max(departures.values()) < TOLERANCE, (stage, departures)
        plain = 1.0 / np.sqrt(1.0 - sum(sim.get_field(f"v{nth + 1}") ** 2 for nth in range(len(case["slots"]))))
        assert np.max(np.abs(sim.get_field("W") / plain - 1.0)) < 1e-12, stage


# the layouts a kerr run stores, each with its own mass and spin (|a| < M). the gas on
# the spherical (r, theta) plane carries its azimuthal momentum
_GAS_PLANE = dict(CASES["rhd spherical (r, theta)"], slots=(0, 1, 2), velocity=(0.1, 0.02, 0.01))
_MAGNETIZED_PLANE = dict(_GAS_PLANE, regime=Regime.RMHD, field=(0.03, 0.01, 0.008))
KERR = {
    "rhd cartesian (x, y, z)": dict(CASES["rhd cartesian (x, y, z)"], mass=1.0, spin=0.5),
    "rmhd cartesian (x, y, z)": dict(CASES["rmhd cartesian (x, y, z)"], mass=1.0, spin=-0.5),
    "rhd cylindrical (R, phi, z)": dict(
        regime=Regime.RHD, coord_system=CoordSystem.CYLINDRICAL, system="cylindrical",
        bounds=[(4.0, 10.0), (0.0, 2.0 * np.pi), (-3.0, 3.0)], resolution=(8, 6, 5), axes=(0, 1, 2), slots=(0, 1, 2),
        velocity=(0.1, 0.02, -0.05), field=(), periodic=(1,), mass=1.5, spin=1.2,
    ),
    "rhd spherical (r, theta)": dict(_GAS_PLANE, mass=1.5, spin=-1.2),
    "rmhd spherical (r, theta)": dict(_MAGNETIZED_PLANE, mass=1.0, spin=0.9),
    "rmhd spherical (r, theta), zero spin": dict(_MAGNETIZED_PLANE, mass=1.0, spin=0.0),
}
# the smallest departure of a stored conserved field from the field the reader builds
# on a copy of the checkpoint that records the opposite spin, for the spins to count as
# told apart: seven orders above TOLERANCE. measured: 0.14 or more in a momentum
# component for the opposite spin, and 1.9e-2 or more in the energy for the lapse,
# shift and measure of zero spin
WRONG_SPIN = 1e-5


def with_opposite_spin(path):
    """a copy of the checkpoint whose metadata records the spin with its sign reversed."""
    copy = path.with_name("opposite_spin_" + path.name)
    shutil.copyfile(path, copy)
    with h5py.File(copy, "r+") as fh:
        fh["metadata"].attrs["kerr_spin"] = -float(fh["metadata"].attrs["kerr_spin"])
    return copy


@pytest.mark.parametrize("label", sorted(KERR))
def test_kerr_conserved_state_is_rebuilt_from_the_reader(tmp_path, label):
    case = KERR[label]
    for stage, path, cons in stages(case, Spacetime.KERR_KS, tmp_path):
        sim = SimData(read_checkpoint(str(path)).unwrap())
        meta = sim.metadata
        assert meta.spacetime == "kerr_ks" and meta.regime == case["regime"].value
        assert meta.schwarzschild_mass == case["mass"] and meta.kerr_spin == case["spin"]
        assert len(case["slots"]) == 3
        pieces = kerr_lapse_shift_measure(case, case["spin"])
        departures, momentum = curved_departures(case, sim, cons, pieces)
        print(label, stage, departures)
        assert max(departures.values()) < TOLERANCE, (stage, departures)
        assert all(np.min(np.abs(component)) > 0.0 for component in momentum), stage
        if case["spin"] == 0.0:
            # the schwarzschild closed forms hold at zero spin
            schwarzschild, _ = curved_departures(case, sim, cons)
            assert max(schwarzschild.values()) < TOLERANCE, (stage, schwarzschild)
            continue
        # the spin reaches the stored state: the lapse, shift and measure of zero spin
        # leave a departure in the energy
        spinless, _ = curved_departures(case, sim, cons, kerr_lapse_shift_measure(case, 0.0))
        # control: the reader on a copy that records the opposite spin lowers the
        # velocity with off-diagonal terms of the wrong sign, and its momentum departs
        # from the stored one
        mirrored = SimData(read_checkpoint(str(with_opposite_spin(path))).unwrap())
        assert mirrored.metadata.kerr_spin == -case["spin"]
        wrong, _ = curved_departures(case, mirrored, cons, pieces)
        print(label, stage, "zero spin", spinless, "opposite spin", wrong)
        assert spinless["nrg"] > WRONG_SPIN, (stage, spinless)
        assert max(wrong[f"m{nth + 1}"] for nth in range(3)) > WRONG_SPIN, (stage, wrong)


# flat lines of magnetized relativistic gas: the normal velocity is negative and both
# transverse components are stored
LINES = {
    "rmhd cartesian x": dict(
        CASES["rmhd spherical r"], coord_system=CoordSystem.CARTESIAN, system="cartesian",
        velocity=(-0.4, 0.3, 0.1), field=(0.03, 0.01, 0.008), ramp=0.5,
    ),
    "rmhd spherical r": dict(CASES["rmhd spherical r"], velocity=(-0.4, 0.3, 0.1), field=(0.03, 0.01, 0.008)),
}


@pytest.mark.parametrize("label", sorted(LINES))
def test_four_velocity_magnitude_of_a_flat_line_follows_the_stored_lorentz_factor(tmp_path, label):
    case = LINES[label]
    for stage, path, cons in stages(case, Spacetime.MINKOWSKI, tmp_path):
        sim = SimData(read_checkpoint(str(path)).unwrap())
        assert sim.metadata.regime == "rmhd" and sim.metadata.dimensions == 1
        # W from the stored conserved density and the stored rest-mass density
        stored_w = cons["den"] / sim.get_field("rho")
        magnitude = np.sqrt(stored_w**2 - 1.0)
        u = sim.get_field("u")
        assert departure(magnitude, u) < TOLERANCE, (stage, departure(magnitude, u))
        components = [sim.get_field(f"u{nth + 1}") for nth in range(3)]
        assert departure(magnitude, np.sqrt(sum(c**2 for c in components))) < TOLERANCE, stage
        # the premise: the normal component is negative, and its size is well below the
        # magnitude because of the transverse motion
        assert np.all(components[0] < 0.0) and np.all(u > 0.0), stage
        assert np.min(u - np.abs(components[0])) > 0.05, stage
        assert np.array_equal(u, sim["u"]), stage
