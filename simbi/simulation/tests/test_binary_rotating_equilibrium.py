# =============================================================================
# test_binary_rotating_equilibrium.py
#
# pressure, the gravity of a fixed binary and the rotating-frame source acting
# together on one unrefined 3d cartesian grid, from a problem class through the
# runner to the checkpoint. units G = 1.
# - two plummer-softened masses, m1 = 2/3 at (1/3, 0, 0) and m2 = 1/3 at
#   (-2/3, 0, 0), softening 0.4, rest in the frame rotating at omega = 1 about
#   the z axis through the origin. neither accretes and no sponge acts
# - gas at rest in that frame is in equilibrium where
#     h + phi - omega^2 R^2 / 2 = const,   phi = -sum m_i / sqrt(|r - r_i|^2 + eps^2),
#   with h the specific enthalpy and R the distance from the rotation axis.
#   adiabatic gas with p = K rho^gamma has h = gamma K rho^(gamma - 1) / (gamma - 1);
#   isothermal gas has h = c_s^2 ln(rho / rho_ref). both densities are positive
#   on the cube [-1.5, 1.5]^3 and vary by a factor above 2.5
# - the residual acceleration v / t at a matched time is read against the three
#   force scales |grad h|, |g| and omega^2 R cell by cell, at cells the outflow
#   boundaries leave untouched, off the orbital plane where vertical gravity
#   and the vertical pressure gradient are both sizable, and far from the axis
#   where the centrifugal acceleration is, under refinement
# - the same balanced state evolved with the rotating-frame source left out
#   accelerates at -omega^2 R toward the axis; with the binary left out it
#   accelerates at -g, away from the masses, vertical component included
# - uniform gas at rest under gravity and rotation together accelerates at
#   g + omega^2 R
# gas at rest feels no coriolis acceleration to first order in time; the
# predictions carry its first correction, -omega t^2 (z cross a).
#
# run: pytest -m simulation simbi/simulation/tests/test_binary_rotating_equilibrium.py
# =============================================================================
import math
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph

pytestmark = pytest.mark.simulation

GAMMA = 5.0 / 3.0
OMEGA = 1.0
SEPARATION, MASS_RATIO, TOTAL_MASS = 1.0, 0.5, 1.0
M1 = TOTAL_MASS / (1.0 + MASS_RATIO)
M2 = TOTAL_MASS - M1
X1 = SEPARATION * MASS_RATIO / (1.0 + MASS_RATIO)
X2 = X1 - SEPARATION
SOFTENING = 0.4
HALF_WIDTH = 1.5
# the constant of the balance and the enthalpy at unit density
BERNOULLI, H_REF = 1.0, 2.5
CS2_ISOTHERMAL = 2.0
T_END = 0.05
# the time of the runs with a force left out: the gas near a softened core answers an
# unbalanced force with a pressure gradient at relative size (c_s t / softening)^2
T_FORCE = 0.01
# the cells read lie this far inside the cube: the fastest sound signal crosses 0.1 by T_END
READ = 1.0

CASE = '''
import math
import sys
from typing import Optional

from pydantic import computed_field

import simbi.expression as expr
from simbi import SimbiProblem
from simbi.simulation import runner
from simbi.types import CoordSystem, Regime, Solver
from simbi.types.bodies import BinaryComponentConfig, BinaryConfig, BodySystemConfig, GravitationalSystemConfig

GAMMA, OMEGA = {gamma!r}, {omega!r}
BODIES = (({m1!r}, {x1!r}), ({m2!r}, {x2!r}))
SOFTENING, BERNOULLI, H_REF, CS2 = {softening!r}, {bernoulli!r}, {h_ref!r}, {cs2!r}
N, ISOTHERMAL, BALANCED, ROTATION, GRAVITY = {n}, {isothermal}, {balanced}, {rotation}, {gravity}


def enthalpy(x, y, z):
    phi = -sum(m / math.sqrt((x - xb) ** 2 + y * y + z * z + SOFTENING**2) for m, xb in BODIES)
    return BERNOULLI - phi + 0.5 * OMEGA**2 * (x * x + y * y)


class Case(SimbiProblem):
    """gas at rest in the rotating frame of a fixed softened binary on [-{half_width}, {half_width}]^3"""

    resolution: tuple[int, int, int] = (N, N, N)
    bounds: list[tuple[float, float]] = [(-{half_width!r}, {half_width!r})] * 3
    coord_system: CoordSystem = CoordSystem.CARTESIAN
    regime: Regime = Regime.ISOTHERMAL if ISOTHERMAL else Regime.NEWTONIAN
    solver: Solver = Solver.HLLE
    adiabatic_index: float = GAMMA
    sound_speed: float = math.sqrt(CS2)
    end_time: float = {end_time!r}
    checkpoint_interval: float = {end_time!r}

    @property
    def source_expressions(self):
        return [expr.rotating_frame([OMEGA, 0.0, 0.0], dim=3)] if ROTATION else []

    @computed_field
    @property
    def body_system(self) -> Optional[BodySystemConfig]:
        if not GRAVITY:
            return None
        return GravitationalSystemConfig(
            prescribed_motion=True, reference_frame="corotating", system_type="binary",
            binary_config=BinaryConfig(
                semi_major={separation!r}, eccentricity=0.0, mass_ratio={mass_ratio!r}, total_mass={total_mass!r},
                components=[BinaryComponentConfig(mass=m, radius=0.0, is_an_accretor=False, softening_length=SOFTENING,
                                                  two_way_coupling=False, accretion_radius=0.0) for m, _ in BODIES]),
        )

    def initial_primitive_state(self):
        def gas_state():
            dx = 2.0 * {half_width!r} / N
            centers = [-{half_width!r} + (ii + 0.5) * dx for ii in range(N)]
            for z in centers:
                for y in centers:
                    for x in centers:
                        h = enthalpy(x, y, z) if BALANCED else H_REF
                        if ISOTHERMAL:
                            yield (math.exp((h - H_REF) / CS2), 0.0, 0.0, 0.0)
                        else:
                            rho = (h / H_REF) ** (1.0 / (GAMMA - 1.0))
                            yield (rho, 0.0, 0.0, 0.0, (GAMMA - 1.0) / GAMMA * rho * h)

        return gas_state


if __name__ == "__main__":
    runner.run(Case(data_directory=sys.argv[1]), compute_mode="{backend}")
'''


def _run(tmp_path: Path, name: str, n: int, isothermal: bool, balanced: bool = True, rotation: bool = True, gravity: bool = True, end_time: float = T_END):
    """the cell centers (x, y, z) and the velocity, density and time of the final checkpoint"""
    from simbi.reader import read_checkpoint

    case = tmp_path / name
    case.mkdir(parents=True, exist_ok=True)
    script = case / "case.py"
    script.write_text(CASE.format(
        gamma=GAMMA, omega=OMEGA, m1=M1, x1=X1, m2=M2, x2=X2, softening=SOFTENING, bernoulli=BERNOULLI, h_ref=H_REF, cs2=CS2_ISOTHERMAL, n=n,
        isothermal=isothermal, balanced=balanced, rotation=rotation, gravity=gravity, half_width=HALF_WIDTH, end_time=end_time, separation=SEPARATION,
        mass_ratio=MASS_RATIO, total_mass=TOTAL_MASS, backend=ph.BACKEND))
    out = case / "run"
    ph.python([str(script), str(out)], name)
    checkpoints = [read_checkpoint(str(path)).unwrap() for path in out.glob("*.h5")]
    final = max(checkpoints, key=lambda chk: float(chk.metadata.time))
    time = float(final.metadata.time)
    assert math.isclose(time, end_time, rel_tol=1e-12), f"{name}: the run ended at t = {time} of {end_time}"
    assert final.num_levels == 1 and final.levels[0].num_partitions == 1
    level = final.levels[0]
    halo = level.mesh.halo_radius
    prims = level.partitions[0].hydro.primitives
    rho = np.asarray(prims["rho"].interior(halo).data)
    assert rho.shape == (n, n, n), f"{name}: density of shape {rho.shape}"
    # the arrays are stored (z, y, x)
    velocity = np.stack([np.asarray(prims[f"v{ii}"].interior(halo).data) for ii in (1, 2, 3)])
    centers = -HALF_WIDTH + (np.arange(n) + 0.5) * (2.0 * HALF_WIDTH / n)
    z, y, x = np.meshgrid(centers, centers, centers, indexing="ij")
    if gravity:
        import h5py

        with h5py.File(next(iter(sorted(out.glob("*.h5")))), "r") as f:
            position = np.asarray(f["bodies/position"][()])
        np.testing.assert_allclose(position, [[X1, 0.0, 0.0], [X2, 0.0, 0.0]], rtol=0.0, atol=1e-15, err_msg=f"{name}: the components' positions")
    return np.stack([x, y, z]), velocity, rho


def _gravity(r: np.ndarray) -> np.ndarray:
    """the acceleration of the two softened masses"""
    g = np.zeros_like(r)
    for mass, xb in ((M1, X1), (M2, X2)):
        d = r - np.array([xb, 0.0, 0.0]).reshape(3, 1, 1, 1)
        g -= mass * d / (np.sum(d * d, axis=0) + SOFTENING**2) ** 1.5
    return g


def _centrifugal(r: np.ndarray) -> np.ndarray:
    return OMEGA**2 * np.stack([r[0], r[1], np.zeros_like(r[2])])


def _from_rest(a: np.ndarray, t: float, rotating: bool) -> np.ndarray:
    """the velocity at `t` of gas starting from rest under the acceleration `a`, with the first
    correction of the coriolis acceleration, -omega t^2 (z cross a), in the rotating frame"""
    v = a * t
    if rotating:
        v = v - OMEGA * t * t * np.stack([-a[1], a[0], np.zeros_like(a[2])])
    return v


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(a * a, axis=0))


def _residual(tmp_path: Path, n: int, isothermal: bool) -> dict[str, float]:
    r, v, _ = _run(tmp_path, f"balance-{'iso' if isothermal else 'adi'}-{n}", n, isothermal)
    g, c = _gravity(r), _centrifugal(r)
    pressure = -(g + c)  # -grad h of the balance
    read = np.all(np.abs(r) < READ, axis=0)
    a = v / T_END
    # the largest of each force over the cells read
    peak = {name: float(_norm(f)[read].max()) for name, f in (("gravity", g), ("centrifugal", c), ("pressure", pressure))}
    # off the orbital plane, where vertical gravity is sizable and the vertical pressure
    # gradient is its only balance
    vertical = read & (np.abs(r[2]) > 0.3) & (np.abs(g[2]) > 0.2)
    # far from the axis, where the centrifugal acceleration is the largest of the three
    outer = read & (_norm(c) > 0.9) & (_norm(c) > _norm(g))
    assert vertical.sum() > n**3 // 100 and outer.sum() > n**3 // 100, f"{vertical.sum()} and {outer.sum()} cells read"
    return {
        "peaks": peak,
        "max": float(_norm(a)[read].max() / min(peak.values())),
        "mean": float(_norm(a)[read].mean() / min(peak.values())),
        "at": [float(x) for x in r[:, *np.unravel_index(np.where(read, _norm(a), 0.0).argmax(), read.shape)]],
        "vertical": float((np.abs(a[2]) / np.abs(g[2]))[vertical].max()),
        "outer": float((_norm(a[:2]) / _norm(c))[outer].max()),
    }


@pytest.mark.parametrize("isothermal", [False, True], ids=["adiabatic", "isothermal"])
def test_the_balance_scales(isothermal: bool) -> None:
    """the fixture exercises all three forces in three dimensions"""
    n = 32
    centers = -HALF_WIDTH + (np.arange(n) + 0.5) * (2.0 * HALF_WIDTH / n)
    z, y, x = np.meshgrid(centers, centers, centers, indexing="ij")
    r = np.stack([x, y, z])
    g, c = _gravity(r), _centrifugal(r)
    read = np.all(np.abs(r) < READ, axis=0)
    assert np.abs(g[2])[read].max() > 0.5 and _norm(c)[read].max() > 1.2 and _norm(g + c)[read].max() > 1.0
    phi_eff = -sum(m / np.sqrt((x - xb) ** 2 + y * y + z * z + SOFTENING**2) for m, xb in ((M1, X1), (M2, X2))) - 0.5 * OMEGA**2 * (x * x + y * y)
    h = BERNOULLI - phi_eff
    rho = np.exp((h - H_REF) / CS2_ISOTHERMAL) if isothermal else (h / H_REF) ** 1.5
    assert h.min() > 1.5 and rho.min() > 0.5 and rho.max() / rho.min() > 2.5, f"h from {h.min()} to {h.max()}, rho from {rho.min()} to {rho.max()}"


@pytest.mark.parametrize("isothermal", [False, True], ids=["adiabatic", "isothermal"])
def test_gas_at_rest_in_the_balance_stays_at_rest_under_refinement(tmp_path: Path, isothermal: bool) -> None:
    """the residual acceleration |v| / t at t = 0.05 on 32, 64 and 128 cells along each axis.

    measured, adiabatic then isothermal, the bounds sitting above the larger:
    - the largest over the cells read, over the smallest of the three force peaks (1.4, the
      centrifugal one): 0.198, 0.080, 0.020. it sits at the cell holding the heavier mass,
      where the density peaks
    - the mean over the cells read: 9.8e-3, 2.4e-3, 4.1e-4
    - the vertical residual over the local vertical gravity, off the orbital plane:
      1.8e-2, 6.5e-3, 1.5e-3
    - the in-plane residual over the local centrifugal acceleration, far from the axis:
      4.3e-2, 1.8e-2, 5.0e-3
    """
    coarse, middle, fine = (_residual(tmp_path, n, isothermal) for n in (32, 64, 128))
    print(f"32: {coarse}\n64: {middle}\n128: {fine}")
    for key, ceiling, first, second in (("max", 3.0e-2, 2.0, 3.0), ("mean", 6.0e-4, 3.5, 3.5), ("vertical", 2.2e-3, 2.3, 3.5), ("outer", 7.0e-3, 2.0, 3.0)):
        assert fine[key] < ceiling, f"{key}: residual {fine[key]} on 128 cells"
        assert coarse[key] / middle[key] > first and middle[key] / fine[key] > second, f"{key}: residuals {coarse[key]}, {middle[key]}, {fine[key]}"


@pytest.mark.parametrize("isothermal", [False, True], ids=["adiabatic", "isothermal"])
def test_a_force_left_out_accelerates_the_gas_at_that_force_reversed(tmp_path: Path, isothermal: bool) -> None:
    """the balanced state with one force left out, and uniform gas under gravity and rotation,
    on 64 cells along each axis at t = 0.01, read where the expected acceleration exceeds 0.3.

    the two runs that start from the balance are differential measurements: the balanced run
    on the same grid is subtracted, which removes the equilibrium residual they share, so
    their errors are those of the force left out alone. the equilibrium residual itself is
    the subject of the refinement test. measured, the largest |v - predicted| / |predicted|
    and the smallest cosine between the two:
    - no rotating-frame source, differential: 0.9%, 0.99996, toward the axis at omega^2 R
    - no binary, differential: 4.1%, 0.9998, away from the masses at |g|, the vertical
      component within 4.4% of -g_z. the gas beside a softened core has begun to answer
      with its pressure
    - uniform gas under both, direct: 0.7%, 0.99999, at g + omega^2 R
    """
    n = 64
    tag = "iso" if isothermal else "adi"
    _, v_balanced, _ = _run(tmp_path, f"balance-short-{tag}", n, isothermal, end_time=T_FORCE)
    for name, kwargs, ceiling in (("no-rotation", dict(rotation=False), 0.02), ("no-gravity", dict(gravity=False), 0.06), ("uniform", dict(balanced=False), 0.012)):
        r, v, _ = _run(tmp_path, f"{name}-{tag}", n, isothermal, end_time=T_FORCE, **kwargs)
        g, c = _gravity(r), _centrifugal(r)
        if name != "uniform":
            v = v - v_balanced
        expected = {"no-rotation": -c, "no-gravity": -g, "uniform": g + c}[name]
        predicted = _from_rest(expected, T_FORCE, rotating=name != "no-rotation")
        big = np.all(np.abs(r) < READ, axis=0) & (_norm(expected) > 0.3)
        assert big.sum() > n**3 // 10, f"{name}: {big.sum()} cells read"
        off = float((_norm(v - predicted) / _norm(predicted))[big].max())
        cosine = float((np.sum(v * predicted, axis=0) / (_norm(v) * _norm(predicted)))[big].min())
        print(f"{name}: off {off:.3e}, cosine {cosine:.6f}")
        assert off < ceiling and cosine > 0.999, f"{name}: the velocity lies {off} of the prediction away, cosine {cosine}"
        if name != "no-rotation":
            # the vertical component, which the rotating frame leaves alone
            vertical = big & (np.abs(expected[2]) > 0.2)
            assert vertical.sum() > n**3 // 100, f"{name}: {vertical.sum()} cells with vertical acceleration"
            ratio = (v[2] / predicted[2])[vertical]
            print(f"{name}: vertical ratio {ratio.min():.4f} to {ratio.max():.4f}")
            assert ratio.min() > 0.94 and ratio.max() < 1.01, f"{name}: v_z over its prediction from {ratio.min()} to {ratio.max()}"
