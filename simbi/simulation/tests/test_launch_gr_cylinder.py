# =============================================================================
# test_launch_gr_cylinder.py
#
# a black hole on the horizon-penetrating cylindrical chart through `simbi
# launch`: the (R, z) meridional plane, which carries the azimuthal momentum
# on its two axes, the equatorial (R, phi) plane, periodic in phi with one
# momentum per axis, and the full three-dimensional (R, phi, z) chart around a
# schwarzschild hole and around a hole spinning at a = 0.5 M. each launches on
# two workers and on three uneven workers cut along the radius and publishes
# the single grid's state bit for bit; the gas moves in the steps compared and
# the spin changes the run. on the equatorial plane and the spinning cylinder a
# stage rejected on one of three uneven workers is replayed by all of them to
# the bits of the clean launch whose step is capped at the replay's timestep;
# on the meridional plane and the spinning cylinder a launch stopped at a
# checkpoint on two workers cut across the last axis and resumed onto three
# uneven workers cut along the radius reaches the uninterrupted single-grid
# run. the single grid and the launches run on the
# session's backend and placement (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_gr_cylinder.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = pytest.mark.simulation

STEPS = 6
FIXTURES = '''
import math
from typing import Annotated

from simbi import ProblemParam
from simbi.types import BoundaryCondition, CoordSystem, Spacetime
from simbi.simulation.tests.fixtures.gr_cylindrical_3d_ks_bh import GrCylindrical3DKsBH
from simbi_configs.examples.grhd.gr_cylindrical_ks_bh import GrCylindricalKsBH


class Plane(GrCylindricalKsBH):
    pass


class Equatorial(GrCylindricalKsBH):
    """the equatorial (R, phi) plane of the same hole, periodic in phi, one momentum per axis"""

    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.PLANAR_CYLINDRICAL, description="(R, phi)")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(4.0, 12.0), (0.0, 2.0 * math.pi)], description="(R, phi)")]
    boundary_conditions: Annotated[list[str], ProblemParam([BoundaryCondition.OUTFLOW, BoundaryCondition.PERIODIC], description="R, phi")]

    def initial_primitive_state(self):
        rho, pre = self.rho_ambient, self.p_ambient
        n_r, n_phi = self.resolution

        def gas_state():
            # gas falling inward with a small azimuthal drift, so the plane evolves off its start
            for _ in range(n_phi):
                for ii in range(n_r):
                    yield (rho, -0.05, 0.01, pre)

        return gas_state


class Cylinder(GrCylindrical3DKsBH):
    pass


class SpinningCylinder(GrCylindrical3DKsBH):
    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.KERR_KS, description="spinning hole")]
    kerr_spin: Annotated[float, ProblemParam(0.5, description="spin")]
'''
CASES = {
    "plane": ((32, 32), [[10, 21], []]),
    "equatorial": ((32, 32), [[10, 21], []]),
    "cylinder": ((20, 12, 16), [[6, 13], [], []]),
    "spinning-cylinder": ((20, 12, 16), [[6, 13], [], []]),
}
CLASSES = {"plane": "Plane", "equatorial": "Equatorial", "cylinder": "Cylinder", "spinning-cylinder": "SpinningCylinder"}


@pytest.fixture
def fixtures(tmp_path: Path) -> Path:
    for case, cls in CLASSES.items():
        # the launch loads one problem from its script
        body = FIXTURES.split("\n\nclass ")[0] + "\n\nclass " + next(part for part in FIXTURES.split("\n\nclass ")[1:] if part.startswith(cls + "("))
        (tmp_path / f"{case.replace('-', '_')}.py").write_text(body)
    return tmp_path


def _single(fixtures: Path, case: str, out: Path) -> Path:
    module, cls = case.replace("-", "_"), CLASSES[case]
    resolution, _ = CASES[case]
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(fixtures)!r})\n"
        "from simbi.simulation import runner\n"
        f"from {module} import {cls}\n"
        f"p = {cls}(resolution={resolution!r}, data_directory=sys.argv[1])\n"
        "p.checkpoint_interval = 1e9\n"
        f"runner.run(p, compute_mode={ph.BACKEND!r}, max_steps={STEPS})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), f"{case} on one device", timeout=1800)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _launch(fixtures: Path, case: str, out: Path, workers: int, cuts=None, shape=None) -> Path:
    """the launch on the session's backend and placement without the experimental opt-in; its final
    checkpoint"""
    resolution, _ = CASES[case]
    script = fixtures / f"{case.replace('-', '_')}.py"
    args = ["--max-steps", str(STEPS), "--resolution", ",".join(str(r) for r in resolution), "--checkpoint-interval", "1e9"]
    env = ph.environment()
    env["PYTHONPATH"] = os.pathsep.join([str(fixtures), str(Path.cwd()), env.get("PYTHONPATH", "")])
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=env, timeout=1800).final


def _moved(out: Path, final: Path) -> bool:
    initial = [p for p in out.glob("*.h5") if "final" not in p.name]
    assert initial, f"no initial checkpoint in {out} to measure the evolution against"
    with h5py.File(initial[0], "r") as f0, h5py.File(final, "r") as f1:
        return not np.array_equal(f0["level_0/conserved/den"][()], f1["level_0/conserved/den"][()])


@pytest.mark.parametrize("case", list(CASES))
def test_the_cylindrical_kerr_schild_chart_launches_as_the_single_grid_runs(tmp_path: Path, fixtures: Path, case: str) -> None:
    want = _single(fixtures, case, tmp_path / "single")
    assert _moved(tmp_path / "single", want), f"{case}: the gas never moved; the gate is vacuous"
    if case == "spinning-cylinder":
        still = _single(fixtures, "cylinder", tmp_path / "still")
        with h5py.File(still, "r") as a, h5py.File(want, "r") as b:
            assert not np.array_equal(a["level_0/conserved/den"][()], b["level_0/conserved/den"][()]), "the spin left the run unchanged"
    _, cuts = CASES[case]
    ndim = len(cuts)
    for label, workers, layout in [
        ("two workers", 2, {"shape": (2,) + (1,) * (ndim - 1)}),
        ("three uneven workers", 3, {"cuts": cuts}),
    ]:
        ph.same_checkpoint(_launch(fixtures, case, tmp_path / label.replace(" ", "_"), workers, **layout), want, f"{case}: {label}")


def _launched(fixtures: Path, case: str, out: Path, steps: int, workers: int, inject: str | None = None, checkpoint: Path | None = None, **partition) -> ph.Launch:
    """the case launched to `steps` accepted steps, from `checkpoint` when given, under the injected
    fault when given"""
    resolution, _ = CASES[case]
    script = fixtures / f"{case.replace('-', '_')}.py"
    args = ["--max-steps", str(steps), "--resolution", ",".join(str(r) for r in resolution), "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = ph.environment(inject)
    env["PYTHONPATH"] = os.pathsep.join([str(fixtures), str(Path.cwd()), env.get("PYTHONPATH", "")])
    return ph.launch(script, out, workers, args=args, env=env, timeout=1800, **partition)


def _root(path: Path) -> tuple[float, np.ndarray]:
    """the timestep and the conserved density the root level records"""
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"]), f["level_0/conserved/den"][()]


REJECTED_STEP = 3


@pytest.mark.parametrize("case", ["equatorial", "spinning-cylinder"])
def test_a_rejected_stage_on_the_cylindrical_chart_is_replayed_to_the_capped_clean_launch(tmp_path: Path, fixtures: Path, case: str) -> None:
    """the launch stops after the step whose last stage one worker rejects. every worker counts
    the rejection, the replay runs on a reduced timestep, and the whole checkpoint equals the
    clean launch whose step is capped at that timestep, which no rollback touched"""
    _, cuts = CASES[case]
    steps, alone = REJECTED_STEP + 1, (1,) * len(cuts)
    clean = _launched(fixtures, case, tmp_path / "clean", steps, 1, shape=alone)
    assert clean.reports() == {0: (steps, 0)}, f"{case}: (steps, rejections) per worker {clean.reports()}"
    one = _launched(fixtures, case, tmp_path / "one", steps, 1, inject=f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (steps, 1)}, f"{case}: (steps, rejections) per worker {one.reports()}"
    (clean_dt, clean_den), (accepted, replayed) = _root(clean.final), _root(one.final)
    assert accepted < clean_dt, f"{case}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(clean_den, replayed), f"{case}: the rejection left the run unchanged; the gate is vacuous"
    capped = _launched(fixtures, case, tmp_path / "capped", steps, 1, inject=f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (steps, 0)}, f"{case}: the capped control rejected a step"
    ph.same_checkpoint(one.final, capped.final, f"{case}: one worker, a rejected stage against the capped clean launch")
    three = _launched(fixtures, case, tmp_path / "three", steps, 3, inject=f"reject:1:{REJECTED_STEP}:1", cuts=cuts)
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{case}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    ph.same_checkpoint(three.final, capped.final, f"{case}: three uneven workers, a rejected stage against the capped clean launch")


# the cut of the first segment, across the last axis of each chart
ACROSS = {"plane": [[], [16]], "spinning-cylinder": [[], [], [8]]}


@pytest.mark.parametrize("case", list(ACROSS))
def test_a_cylindrical_launch_resumed_onto_another_partition_reaches_the_single_grid_run(tmp_path: Path, fixtures: Path, case: str) -> None:
    want = _single(fixtures, case, tmp_path / "single")
    first = _launched(fixtures, case, tmp_path / "first", STEPS // 2, 2, cuts=ACROSS[case])
    assert first.reports() == {w: (STEPS // 2, 0) for w in range(2)}, f"{case}: (steps, rejections) per worker {first.reports()}"
    resumed = _launched(fixtures, case, tmp_path / "resumed", STEPS, 3, cuts=CASES[case][1], checkpoint=first.final)
    assert not np.array_equal(_root(first.final)[1], _root(resumed.final)[1]), f"{case}: the resumed segment left the state as the checkpoint held it"
    ph.same_checkpoint(resumed.final, want, f"{case}: two workers cut across the last axis resumed onto three uneven workers")

