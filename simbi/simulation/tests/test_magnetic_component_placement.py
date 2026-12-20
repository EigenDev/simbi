# =============================================================================
# test_magnetic_component_placement.py
#
# the three magnetic generators of an initial state reach the cell vector in
# coordinate order. on the cylindrical (R, z) plane the generators are B_R on
# the radial faces, B_z on the axial faces and B_phi at the cell centers, and
# the cell vector stored as b1, b2, b3 is (B_R, B_phi, B_z).
#
# each case reads the raw checkpoint datasets through h5py:
# - the initial checkpoint: the primitive and the conserved cell components,
#   the two face arrays, and the mean of the faces of each gridded component
# - the state after one step: the same placement, and the radial acceleration
#   of gas at rest, -B_phi^2 / (D R) with D the inertia rho (newtonian and
#   isothermal) or rho h + B^2 (relativistic); an axial field exerts none
# - a restart from the initial checkpoint: the state after one step, equal to
#   the uninterrupted one
# cases: a uniform axial field, a uniform toroidal field, and unequal nonzero
# axial and toroidal fields, in newtonian, isothermal and special-relativistic
# MHD on one grid and newtonian MHD on two in-process tiles; the schwarzschild
# (R, z) plane with a poloidal loop and a toroidal field.
# controls: the same class on the cartesian plane and on the (R, phi) disk,
# where generator k is component k.
#
# run: pytest -m simulation simbi/simulation/tests/test_magnetic_component_placement.py
# =============================================================================

import itertools

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi.simulation.tests.fixtures.gr_cylindrical_rz_field_loop import GrCylindricalRzFieldLoop
from simbi.types import CoordSystem, CtMethod, Regime, Solver, Spacetime

pytestmark = pytest.mark.simulation

NR, NZ = 24, 20
RHO, PRE = 1.0, 0.1
# cells this far from every edge are outside the reach of the boundary rows after one step
EDGE = 4


def _uniform(regime, first, second, centered):
    """gas at rest under a uniform value of each generator: the faces across the first
    grid axis, the faces across the second, and the cell centers."""
    row = (RHO, 0.0, 0.0, 0.0) if regime == Regime.IMHD else (RHO, 0.0, 0.0, 0.0, PRE)

    def state(self):
        return (
            lambda: itertools.repeat(row, NR * NZ),
            lambda: itertools.repeat(first, (NR + 1) * NZ),
            lambda: itertools.repeat(second, NR * (NZ + 1)),
            lambda: itertools.repeat(centered, NR * NZ),
        )

    return state


def _flat(regime, coord_system, state, directory, gpus=1):
    cls = type("Placed", (GrCylindricalRzFieldLoop,), {"initial_primitive_state": state})
    problem = cls.from_cli(["--nr", str(NR), "--nz", str(NZ)])
    problem.spacetime = Spacetime.MINKOWSKI
    problem.coord_system = coord_system
    problem.regime = regime
    problem.solver = Solver.HLLE
    problem.ct_method = CtMethod.CONTACT
    problem.gpus = gpus
    problem.data_directory = str(directory) + "/"
    problem.checkpoint_interval = 10.0
    return problem


def _raw(path):
    """every magnetic and velocity dataset of the base level, the cell fields without halo."""
    with h5py.File(path, "r") as fh:
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        inner = (slice(halo, -halo), slice(halo, -halo))
        hydro = fh["level_0/partition_0/hydro"]
        out = {name: np.asarray(hydro["primitives"][name][()])[inner] for name in hydro["primitives"]}
        out.update({f"cons_{name}": np.asarray(fh["level_0/conserved"][name][()])[inner] for name in ("b1", "b2", "b3")})
        out.update({name: np.asarray(hydro["magnetic"][name]["data"][()]) for name in hydro["magnetic"]})
        out["time"] = float(fh["level_0"].attrs["time"])
        out["iteration"] = int(fh["level_0"].attrs["iteration"])
    assert out["rho"].shape == (NZ, NR)
    return out


def _one_step(problem, directory):
    """the initial checkpoint and the checkpoint after one step, as raw datasets, with the
    path of the initial one."""
    runner.run(problem, compute_mode="cpu", max_steps=1)
    first = sorted(directory.glob("*000_000.h5"))
    last = sorted(directory.glob("*final*.h5"))
    assert len(first) == 1 and len(last) == 1, sorted(directory.iterdir())
    start, end = _raw(first[0]), _raw(last[0])
    assert start["iteration"] == 0 and end["iteration"] == 1 and end["time"] > 0.0
    return first[0], start, end


def _face_mean(faces, axis):
    low = [slice(None)] * 2
    high = [slice(None)] * 2
    low[axis], high[axis] = slice(0, -1), slice(1, None)
    return 0.5 * (faces[tuple(low)] + faces[tuple(high)])


def _radius():
    """the radius of each cell center, shaped like the stored cell fields (z, R)."""
    centers = 4.0 + (np.arange(NR) + 0.5) * (10.0 - 4.0) / NR
    return np.broadcast_to(centers, (NZ, NR))


def _inertia(regime, b_squared):
    if regime == Regime.RMHD:
        gamma = 4.0 / 3.0
        return RHO + gamma / (gamma - 1.0) * PRE + b_squared
    return RHO


FIELDS = {
    "axial": (0.1, 0.0),
    "toroidal": (0.0, 0.1),
    "unequal": (0.1, 0.07),
}

# the departure of v_R / dt from -B_phi^2 / (D R) at the cell midpoints after one step.
# measured 1.99e-4 to 2.0e-4 in every regime, field and plane: the volume centroid of a cell
# lies dR^2 / (12 R) outside its midpoint, 2.0e-4 of R at the innermost cell read (R = 5.1,
# dR = 0.25). a field in the other component changes the force by a factor of two or removes it
HOOP_TOLERANCE = 1e-3
# the change of a uniform component over one step: measured 1.5e-7 or less for the azimuthal
# component and 4.6e-8 or less for the axial one, the compression of the first step
STEP_CHANGE = 1e-6


# every regime on one grid, and the newtonian one on two in-process tiles
RZ_CASES = [(regime, field, 1) for regime in (Regime.NMHD, Regime.IMHD, Regime.RMHD) for field in sorted(FIELDS)] + [
    (Regime.NMHD, field, 2) for field in sorted(FIELDS)
]


@pytest.mark.parametrize(("regime", "field", "gpus"), RZ_CASES)
def test_axial_faces_and_centered_toroidal_field_on_the_rz_plane(regime, field, gpus, tmp_path, monkeypatch):
    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    b_z, b_phi = FIELDS[field]
    problem = _flat(regime, CoordSystem.CYLINDRICAL, _uniform(regime, 0.0, b_z, b_phi), tmp_path / "run", gpus)
    initial, start, end = _one_step(problem, tmp_path / "run")

    # the initial checkpoint: (b1, b2, b3) = (B_R, B_phi, B_z), primitive and conserved
    assert "B3" not in start and start["B1"].shape == (NZ, NR + 1) and start["B2"].shape == (NZ + 1, NR)
    assert np.array_equal(start["B1"], np.zeros((NZ, NR + 1)))
    assert np.array_equal(start["B2"], np.full((NZ + 1, NR), b_z))
    for prefix in ("", "cons_"):
        assert np.array_equal(start[f"{prefix}b1"], np.zeros((NZ, NR))), prefix
        assert np.array_equal(start[f"{prefix}b2"], np.full((NZ, NR), b_phi)), f"{prefix}b2 holds {np.unique(start[f'{prefix}b2'])}"
        assert np.array_equal(start[f"{prefix}b3"], np.full((NZ, NR), b_z)), f"{prefix}b3 holds {np.unique(start[f'{prefix}b3'])}"

    # after one step each gridded component is the mean of its faces and the toroidal
    # component keeps its seed to the compression of one step
    assert np.allclose(end["b1"], _face_mean(end["B1"], 1), rtol=0.0, atol=1e-14)
    assert np.allclose(end["b3"], _face_mean(end["B2"], 0), rtol=0.0, atol=1e-14)
    assert np.allclose(end["b3"], b_z, rtol=0.0, atol=STEP_CHANGE), np.abs(end["b3"] - b_z).max()
    assert np.allclose(end["b2"], b_phi, rtol=0.0, atol=STEP_CHANGE), np.abs(end["b2"] - b_phi).max()

    # the force on gas at rest: the hoop stress of the toroidal field alone
    core = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    dt = end["time"]
    expected = -(b_phi**2) / (_inertia(regime, b_z**2 + b_phi**2) * _radius())
    acceleration = end["v1"] / dt
    if b_phi == 0.0:
        # measured 0 in nmhd and imhd and 4.9e-18 in rmhd
        assert np.abs(end["v1"][core]).max() < 1e-15, np.abs(end["v1"][core]).max()
    else:
        departure = np.abs(acceleration[core] / expected[core] - 1.0).max()
        assert departure < HOOP_TOLERANCE, f"v_R / dt departs from -B_phi^2 / (D R) by {departure:.3e}"
    # measured 2.6e-27 or less
    assert np.abs(end["v2"][core]).max() < 1e-15 and np.abs(end["v3"][core]).max() < 1e-15

    # a restart from the initial checkpoint takes the same step
    again = _flat(regime, CoordSystem.CYLINDRICAL, _uniform(regime, 0.0, b_z, b_phi), tmp_path / "again", gpus)
    again.checkpoint_file = str(initial)
    runner.run(again, compute_mode="cpu", max_steps=1)
    resumed = _raw(sorted((tmp_path / "again").glob("*final*.h5"))[-1])
    assert resumed["iteration"] == 1
    for name in ("b1", "b2", "b3", "B1", "B2", "v1", "v2", "v3", "rho"):
        assert np.array_equal(resumed[name], end[name]), f"{name} differs by {np.abs(resumed[name] - end[name]).max():.3e}"


def test_poloidal_loop_and_toroidal_field_on_the_schwarzschild_rz_plane(tmp_path):
    toroidal = 0.05

    class Wound(GrCylindricalRzFieldLoop):
        def initial_primitive_state(self):
            gas, radial, axial, _ = super().initial_primitive_state()
            return (gas, radial, axial, lambda: itertools.repeat(toroidal, NR * NZ))

    def build(directory):
        problem = Wound.from_cli(["--nr", str(NR), "--nz", str(NZ)])
        problem.ct_method = CtMethod.CONTACT
        problem.data_directory = str(directory) + "/"
        problem.checkpoint_interval = 10.0
        return problem

    problem = build(tmp_path / "run")
    assert problem.spacetime == Spacetime.SCHWARZSCHILD_KS and problem.regime == Regime.RMHD
    initial, start, end = _one_step(problem, tmp_path / "run")

    # the loop threads both face arrays, so each gridded cell component is told apart from
    # the toroidal seed
    assert np.abs(start["B1"]).max() > 1e-5 and np.abs(start["B2"]).max() > 1e-5
    assert np.abs(_face_mean(start["B2"], 0) - toroidal).min() > 0.04
    for prefix in ("", "cons_"):
        assert np.allclose(start[f"{prefix}b1"], _face_mean(start["B1"], 1), rtol=0.0, atol=1e-16), prefix
        assert np.array_equal(start[f"{prefix}b2"], np.full((NZ, NR), toroidal)), f"{prefix}b2 holds {np.unique(start[f'{prefix}b2'])[:4]}"
        assert np.allclose(start[f"{prefix}b3"], _face_mean(start["B2"], 0), rtol=0.0, atol=1e-16), prefix

    assert np.allclose(end["b1"], _face_mean(end["B1"], 1), rtol=0.0, atol=1e-14)
    assert np.allclose(end["b3"], _face_mean(end["B2"], 0), rtol=0.0, atol=1e-14)
    core = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    # one step of infall, dt = 0.043, changes the toroidal component by its compression:
    # measured 2.7e-3 of the seed in the cells read. the mean of the axial faces, which the
    # component held before the generators were placed by axis, lies 0.998 of the seed away
    assert np.abs(end["b2"][core] / toroidal - 1.0).max() < 5e-3, np.abs(end["b2"][core] / toroidal - 1.0).max()

    again = build(tmp_path / "again")
    again.checkpoint_file = str(initial)
    runner.run(again, compute_mode="cpu", max_steps=1)
    resumed = _raw(sorted((tmp_path / "again").glob("*final*.h5"))[-1])
    assert resumed["iteration"] == 1
    for name in ("b1", "b2", "b3", "B1", "B2", "v1", "v2", "v3", "rho"):
        assert np.array_equal(resumed[name], end[name]), f"{name} differs by {np.abs(resumed[name] - end[name]).max():.3e}"


@pytest.mark.parametrize("regime", [Regime.NMHD, Regime.IMHD, Regime.RMHD])
def test_cartesian_plane_keeps_generator_order(regime, tmp_path):
    problem = _flat(regime, CoordSystem.CARTESIAN, _uniform(regime, 0.03, 0.1, 0.07), tmp_path)
    _, start, end = _one_step(problem, tmp_path)
    for state in (start, end):
        assert np.allclose(state["B1"], 0.03, rtol=0.0, atol=1e-15) and np.allclose(state["B2"], 0.1, rtol=0.0, atol=1e-15)
        for name, value in (("b1", 0.03), ("b2", 0.1), ("b3", 0.07)):
            assert np.allclose(state[name], value, rtol=0.0, atol=1e-15), f"{name} holds {np.unique(state[name])[:4]}"
    # a uniform field on a flat grid exerts no force
    assert max(np.abs(end[name]).max() for name in ("v1", "v2", "v3")) < 1e-15


@pytest.mark.parametrize("regime", [Regime.NMHD, Regime.IMHD, Regime.RMHD])
def test_rphi_disk_keeps_generator_order(regime, tmp_path):
    b_phi, b_z = 0.07, 0.1
    problem = _flat(regime, CoordSystem.PLANAR_CYLINDRICAL, _uniform(regime, 0.0, b_phi, b_z), tmp_path)
    _, start, end = _one_step(problem, tmp_path)
    assert np.array_equal(start["B2"], np.full((NZ + 1, NR), b_phi))
    assert np.array_equal(start["b2"], np.full((NZ, NR), b_phi)) and np.array_equal(start["b3"], np.full((NZ, NR), b_z))
    assert np.allclose(end["b2"], _face_mean(end["B2"], 0), rtol=0.0, atol=1e-14)
    assert np.allclose(end["b2"], b_phi, rtol=0.0, atol=STEP_CHANGE) and np.allclose(end["b3"], b_z, rtol=0.0, atol=STEP_CHANGE)
    # the azimuthal faces of the disk carry the hoop stress the centered field of the
    # (R, z) plane carries
    core = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    expected = -(b_phi**2) / (_inertia(regime, b_z**2 + b_phi**2) * _radius())
    departure = np.abs(end["v1"][core] / end["time"] / expected[core] - 1.0).max()
    assert departure < HOOP_TOLERANCE, f"v_R / dt departs from -B_phi^2 / (D R) by {departure:.3e}"
