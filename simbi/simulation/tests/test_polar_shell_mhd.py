# =============================================================================
# test_polar_shell_mhd.py
#
# newtonian MHD on a 3D spherical shell spanning both poles through the public
# runner, and its isothermal twin for the held flux. every azimuthal copy of a radial edge on the axis is one physical
# segment, and the stage reconciles the copies of each ring to one EMF, so:
# - under contact and under uct the unnormalized discrete magnetic flux out of
#   every cell, weighted by the constrained-transport face weights, is held to
#   roundoff over the run, the two pole rows included;
# - a run checkpointed halfway resumes to the uninterrupted state bit for bit;
# - host tiles cutting the azimuth into two equal and three uneven slabs
#   reproduce the single grid bit for bit: each tile is placed by the whole
#   grid's origin and the index of its first cell.
# the theta face on a pole has zero area and is derived from the azimuthal faces
# of the ring of cells beside it. a field B = (B0 + K (x . e_v - U t)) e_b at
# uniform density and velocity U e_v oblique to the axis, total pressure
# uniform, changes the field on the axis in time, and with it:
# - two runs whose pole faces are seeded with the field's value plus 0.25 and
#   minus 3 agree bit for bit from the first checkpoint on;
# - a run resumed from a checkpoint whose pole faces were moved by -3 continues
#   to the uninterrupted state bit for bit;
# - host tiles cutting the azimuth into three uneven slabs reproduce the single
#   grid bit for bit while the pole faces change.
#
# run: pytest -m simulation simbi/simulation/tests/test_polar_shell_mhd.py
# =============================================================================
import math
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from functools import partial
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.simulation import runner
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver
from simbi.types.typing import GasStateGenerator, InitialStateType, StaggeredBFieldGenerator
from simbi_configs.examples.isothermal.imhd_polar_shell_3d import IsothermalPolarShell3D
from simbi_configs.examples.newtonian.nmhd_polar_shell_3d import NewtonianPolarShell3D

pytestmark = pytest.mark.simulation

RESOLUTION = (8, 8, 16)
STEPS = 10


def _run(out: Path, steps: int, ct: str = "contact", gpus: int = 1, decompose=None, checkpoint: Path | None = None, cls=NewtonianPolarShell3D) -> Path:
    kwargs = dict(resolution=RESOLUTION, data_directory=str(out), checkpoint_interval=1e9, ct_method=ct, gpus=gpus)
    if decompose is not None:
        kwargs["decompose"] = decompose
    if checkpoint is not None:
        kwargs["checkpoint_file"] = str(checkpoint)
    runner.run(cls(**kwargs), compute_mode="cpu", max_steps=steps)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _initial(out: Path) -> Path:
    for p in sorted(out.glob("*.h5")):
        with h5py.File(p, "r") as f:
            if int(f["level_0"].attrs["iteration"]) == 0:
                return p
    raise AssertionError(f"no initial checkpoint in {out}")


def _cell_flux(path: Path) -> tuple[np.ndarray, float]:
    """the unnormalized flux out of every cell with the CT face weights of the orthonormal field:
    r faces r_f^2 sin(theta_c) dtheta dphi, theta faces r_c sin(theta_f) dr dphi, phi faces
    r_c dr dtheta; and the largest weighted face flux, the scale a change is roundoff against"""
    with h5py.File(path, "r") as f:
        m = f["level_0/partition_0/hydro/magnetic"]
        b1, b2, b3 = (m[f"B{k}/data"][()] for k in (1, 2, 3))
    nr, nt, np_ = RESOLUTION
    r = np.linspace(1.0, 2.0, nr + 1)
    t = np.linspace(0.0, math.pi, nt + 1)
    dr, dt, dp = r[1] - r[0], t[1] - t[0], 2.0 * math.pi / np_
    rc, tc = 0.5 * (r[1:] + r[:-1]), 0.5 * (t[1:] + t[:-1])
    assert b1.shape == (np_, nt, nr + 1) and b2.shape == (np_, nt + 1, nr) and b3.shape[1:] == (nt, nr), (b1.shape, b2.shape, b3.shape)
    w1 = b1 * (r[None, None, :] ** 2) * (np.sin(tc) * dt * dp)[None, :, None]
    w2 = b2 * np.sin(t)[None, :, None] * (rc * dr * dp)[None, None, :]
    w3 = b3[:np_ + 1] * (rc * dr * dt)[None, None, :]
    flux = (w1[:, :, 1:] - w1[:, :, :-1]) + (w2[:, 1:, :] - w2[:, :-1, :]) + (w3[1:] - w3[:-1])
    scale = max(np.abs(w1).max(), np.abs(w2).max(), np.abs(w3).max())
    return flux, scale


def _assert_same_state(a: Path, b: Path, label: str) -> None:
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        for key in ("time", "iteration"):
            assert fa["level_0"].attrs[key] == fb["level_0"].attrs[key], f"{label}: {key}"
        names: list[str] = []
        fb["level_0/partition_0"].visit(lambda n: names.append(n) if isinstance(fb["level_0/partition_0"][n], h5py.Dataset) else None)
        assert names, f"{label}: no datasets"
        for n in names:
            x, y = fa["level_0/partition_0"][n][()], fb["level_0/partition_0"][n][()]
            assert x.shape == y.shape and np.array_equal(x, y), f"{label}: {n} differs"


@pytest.fixture
def host_tiles(monkeypatch):
    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")


@pytest.mark.parametrize("cls", [NewtonianPolarShell3D, IsothermalPolarShell3D])
@pytest.mark.parametrize("ct", ["contact", "uct"])
def test_every_cells_flux_is_held_at_both_poles(tmp_path: Path, ct: str, cls) -> None:
    final = _run(tmp_path, STEPS, ct=ct, cls=cls)
    before, scale = _cell_flux(_initial(tmp_path))
    after, _ = _cell_flux(final)
    change = np.abs(after - before)
    # 1e-12 of the scale: the per-cell sums round once per stage (measured ~1e-16 of the scale)
    for label, rows in (("theta = 0 pole row", 0), ("theta = pi pole row", -1)):
        assert change[:, rows, :].max() <= 1e-12 * scale, f"{ct}: the {label} changed its flux by {change[:, rows, :].max():e}"
    assert change.max() <= 1e-12 * scale, f"{ct}: a cell changed its flux by {change.max():e}"


def test_a_resumed_run_continues_bit_for_bit(tmp_path: Path) -> None:
    whole = _run(tmp_path / "whole", STEPS)
    half = _run(tmp_path / "half", STEPS // 2)
    # the runner's step limit on a resumed run counts the checkpoint's iterations too
    resumed = _run(tmp_path / "resumed", STEPS, checkpoint=half)
    _assert_same_state(resumed, whole, "resumed against uninterrupted")


@pytest.mark.parametrize(("gpus", "cuts"), [(2, [[], [], [8]]), (3, [[], [], [5, 11]])])
def test_azimuth_cut_tiles_match_the_single_grid(tmp_path: Path, host_tiles, gpus: int, cuts) -> None:
    single = _run(tmp_path / "single", STEPS)
    tiles = _run(tmp_path / "tiles", STEPS, gpus=gpus, decompose=cuts)
    _assert_same_state(tiles, single, f"{gpus} azimuth tiles")


# ---- a field whose value on the polar axis changes in time ----

E_V = np.array([0.48, 0.36, 0.8])
# normal to the flow, half a radian from the horizontal
E_B = math.cos(0.5) * np.array([0.6, -0.8, 0.0]) + math.sin(0.5) * np.array([0.64, 0.48, -0.6])
SPEED, B0, SLOPE, TOTAL = 2.0, 0.5, 0.6, 1.5
R_IN, R_OUT = 0.25, 1.75
MOVING_RESOLUTION = (8, 12, 24)
MOVING_STEPS = 24


def _rows(theta, phi):
    """the unit vectors r_hat, theta_hat, phi_hat as rows of cartesian components"""
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    return [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0 * phi]]


def _moving_faces(resolution: tuple[int, int, int], pole_offset: float) -> list[np.ndarray]:
    """the three face fields indexed (phi, theta, r) as the circulation of the vector potential
    A = F(x . e_v) e_b x e_v, F = B0 s + K s^2 / 2, around each face over the face weight, the
    potential sampled at the middle of each edge, so the flux out of every cell telescopes to
    roundoff. a face of zero weight, on the polar axis, takes the field's own polar component
    plus `pole_offset`"""
    nr, nt, np_ = resolution
    rf, tf, pf = np.linspace(R_IN, R_OUT, nr + 1), np.linspace(0.0, math.pi, nt + 1), np.linspace(0.0, 2.0 * math.pi, np_ + 1)
    rc, tc, pc = 0.5 * (rf[1:] + rf[:-1]), 0.5 * (tf[1:] + tf[:-1]), 0.5 * (pf[1:] + pf[:-1])
    dr, dt, dp = rf[1] - rf[0], tf[1], pf[1]
    grid = lambda p, t, r: np.meshgrid(p, t, r, indexing="ij")
    direction = np.cross(E_B, E_V)

    def potential(r, theta, phi, component):
        rows = _rows(theta, phi)
        s = r * sum(rows[0][c] * E_V[c] for c in range(3))
        return (B0 * s + 0.5 * SLOPE * s * s) * sum(rows[component][c] * direction[c] for c in range(3))

    P, T, R = grid(pf, tf, rc)
    c_r = potential(R, T, P, 0) * dr
    P, T, R = grid(pf, tc, rf)
    c_t = potential(R, T, P, 1) * R * dt
    P, T, R = grid(pc, tf, rf)
    c_p = potential(R, T, P, 2) * R * np.sin(T) * dp
    flux = [
        (c_p[:, 1:, :] - c_p[:, :-1, :]) - (c_t[1:] - c_t[:-1]),
        (c_r[1:] - c_r[:-1]) - (c_p[:, :, 1:] - c_p[:, :, :-1]),
        (c_t[:, :, 1:] - c_t[:, :, :-1]) - (c_r[:, 1:, :] - c_r[:, :-1, :]),
    ]
    points = [grid(pc, tc, rf), grid(pc, tf, rc), grid(pf, tc, rc)]
    weight = [
        points[0][2] ** 2 * np.sin(points[0][1]) * dt * dp,
        points[1][2] * np.sin(points[1][1]) * dr * dp,
        points[2][2] * dr * dt,
    ]
    faces = [flux[axis] / weight[axis] for axis in (0, 2)]
    P, T, R = points[1]
    rows = _rows(T, P)
    s = R * sum(rows[0][c] * E_V[c] for c in range(3))
    sampled = (B0 + SLOPE * s) * sum(rows[1][c] * E_B[c] for c in range(3)) + pole_offset
    positive = weight[1] > 1e-14 * weight[1].max()
    polar = np.where(positive, flux[1] / np.where(positive, weight[1], 1.0), sampled)
    assert not positive[:, 0, :].any() and not positive[:, -1, :].any() and positive[:, 1:-1, :].all(), "the faces of zero weight are the two pole rows"
    return [faces[0], polar, faces[1]]


class TranslatingFieldShell(SimbiProblem):
    """a field gradient carried across the polar axis of a spherical shell."""

    adiabatic_index: Annotated[float, ProblemParam(5.0 / 3.0, description="adiabatic index")]
    pole_offset: Annotated[float, ProblemParam(0.0, description="added to the field's value on the pole faces of the seed")]
    resolution: Annotated[tuple[int, int, int], ProblemParam(MOVING_RESOLUTION, description="(n_r, n_theta, n_phi)")]
    bounds: Annotated[
        list[tuple[float, float]],
        ProblemParam([(R_IN, R_OUT), (0.0, math.pi), (0.0, 2.0 * math.pi)], description="(r, theta, phi) bounds"),
    ]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.SPHERICAL, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.NMHD, description="physics regime")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLD, description="numerical solver")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam(
            [
                BoundaryCondition.OUTFLOW,
                BoundaryCondition.OUTFLOW,
                BoundaryCondition.AXIS,
                BoundaryCondition.AXIS,
                BoundaryCondition.PERIODIC,
                BoundaryCondition.PERIODIC,
            ],
            description="boundary conditions [r_lo, r_hi, theta_lo, theta_hi, phi_lo, phi_hi]",
        ),
    ]
    end_time: Annotated[float, ProblemParam(1.0, checkpoint_safe=True, description="simulation end time")]

    def initial_primitive_state(self) -> InitialStateType:
        nr, nt, np_ = self.resolution
        dr, dt, dp = (R_OUT - R_IN) / nr, math.pi / nt, 2.0 * math.pi / np_

        def gas_state() -> GasStateGenerator:
            for kk in range(np_):
                for jj in range(nt):
                    for ii in range(nr):
                        r, theta, phi = R_IN + (ii + 0.5) * dr, (jj + 0.5) * dt, (kk + 0.5) * dp
                        rows = np.array(_rows(theta, phi), dtype=float)
                        v = SPEED * (rows @ E_V)
                        strength = B0 + SLOPE * r * float(rows[0] @ E_V)
                        yield (1.0, v[0], v[1], v[2], TOTAL - 0.5 * strength**2)

        faces = _moving_faces(self.resolution, self.pole_offset)

        def b_field(axis: int) -> StaggeredBFieldGenerator:
            yield from (float(x) for x in faces[axis].ravel())

        return (gas_state, partial(b_field, 0), partial(b_field, 1), partial(b_field, 2))


def _run_moving(out: Path, steps: int, checkpoint: Path | None = None, **kwargs) -> Path:
    settings = dict(data_directory=str(out), checkpoint_interval=1e9, cfl_number=0.25, plm_theta=1.5) | kwargs
    if checkpoint is not None:
        settings["checkpoint_file"] = str(checkpoint)
    runner.run(TranslatingFieldShell(**settings), compute_mode="cpu", max_steps=steps)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _pole_faces(path: Path) -> np.ndarray:
    """the polar field on the two pole rows, indexed (phi, pole, r)"""
    with h5py.File(path, "r") as f:
        b2 = f["level_0/partition_0/hydro/magnetic/B2/data"][()]
    nr, nt, np_ = MOVING_RESOLUTION
    assert b2.shape == (np_, nt + 1, nr), b2.shape
    return b2[:, [0, -1], :]


def test_the_value_seeded_on_a_pole_face_enters_no_part_of_the_run(tmp_path: Path) -> None:
    a = _run_moving(tmp_path / "a", MOVING_STEPS, pole_offset=0.25)
    b = _run_moving(tmp_path / "b", MOVING_STEPS, pole_offset=-3.0)
    _assert_same_state(_initial(tmp_path / "a"), _initial(tmp_path / "b"), "the primed states of two seeded pole values")
    _assert_same_state(a, b, "two seeded pole values")
    # the pole faces follow the field: derived at the seed they lie within 5e-2 of the field's own
    # value there, 0.25 and 3 from the two seeds, and they move with the profile over the run
    exact = _moving_faces(MOVING_RESOLUTION, 0.0)[1][:, [0, -1], :]
    seeded, final = _pole_faces(_initial(tmp_path / "a")), _pole_faces(a)
    assert np.abs(seeded - exact).max() < 5e-2, f"the primed pole faces lie {np.abs(seeded - exact).max():e} from the field"
    assert np.abs(final - seeded).max() > 1e-2, f"the pole faces moved by {np.abs(final - seeded).max():e}; the field on the axis stood still"


def test_a_resumed_run_derives_the_pole_faces_before_its_first_stage(tmp_path: Path) -> None:
    whole = _run_moving(tmp_path / "whole", MOVING_STEPS)
    half = _run_moving(tmp_path / "half", MOVING_STEPS // 2)
    assert np.abs(_pole_faces(half) - _pole_faces(_initial(tmp_path / "half"))).max() > 5e-3, "the field on the axis stood still before the restart"
    resumed = _run_moving(tmp_path / "resumed", MOVING_STEPS, checkpoint=half)
    _assert_same_state(resumed, whole, "resumed against uninterrupted")
    moved = tmp_path / "moved.h5"
    shutil.copy(half, moved)
    with h5py.File(moved, "r+") as f:
        b2 = f["level_0/partition_0/hydro/magnetic/B2/data"]
        values = b2[()]
        values[:, [0, -1], :] -= 3.0
        b2[...] = values
    resumed_moved = _run_moving(tmp_path / "resumed_moved", MOVING_STEPS, checkpoint=moved)
    _assert_same_state(resumed_moved, whole, "resumed with its pole faces moved against uninterrupted")


def test_uneven_azimuth_tiles_match_the_single_grid_while_the_pole_faces_change(tmp_path: Path, host_tiles) -> None:
    single = _run_moving(tmp_path / "single", MOVING_STEPS)
    assert np.abs(_pole_faces(single) - _pole_faces(_initial(tmp_path / "single"))).max() > 1e-2, "the field on the axis stood still"
    tiles = _run_moving(tmp_path / "tiles", MOVING_STEPS, gpus=3, decompose=[[], [], [5, 14]])
    _assert_same_state(tiles, single, "three uneven azimuth tiles")
