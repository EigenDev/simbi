# =============================================================================
# test_launch_mhd_sources.py
#
# a user source on a flat magnetized run, on every driver. the orszag-tang
# vortex under a uniform force (which does work on the moving gas, so the
# energy equation feels it on the energy-carrying regimes) is the single
# grid's run bit for bit on two host tiles, on two launched workers and on a
# two-by-two launch whose every tile holds a cut corner, for newtonian and
# isothermal MHD. the force changes the run (the same vortex without it lands
# elsewhere), so agreement is not the agreement of two runs that ignore it.
# a stage of the forced vortex rejected on one worker is replayed by every
# worker to the bits of the clean launch whose step is capped at the replay's
# timestep, on one worker and on three uneven ones.
# every arm runs on the session's backend and placement (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_mhd_sources.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import MHD_STEPS, _assert_same_state, bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_refined import _launch

pytestmark = pytest.mark.simulation

RESOLUTION = (16, 16, 1)
ARMS = {
    "nmhd": ("simbi_configs.examples.newtonian.nmhd_orszag_tang", "NewtonianOrszagTang"),
    "imhd": ("simbi_configs.examples.isothermal.imhd_orszag_tang", "IsothermalOrszagTang"),
}


def _script(tmp_path: Path, arm: str, sourced: bool) -> Path:
    module, cls = ARMS[arm]
    body = "    pass\n"
    if sourced:
        body = (
            "    @property\n"
            "    def source_expressions(self):\n"
            "        return [expr.force([0.05, -0.1, 0.0], dim=3)]\n"
        )
    path = tmp_path / f"{arm}_{'sourced' if sourced else 'plain'}.py"
    path.write_text(f"import simbi.expression as expr\nfrom {module} import {cls}\n\n\nclass Vortex({cls}):\n{body}")
    return path


def _single(script: Path, out: Path, gpus: int = 1) -> Path:
    """the vortex of `script` on the session's backend, one device or `gpus` host tiles"""
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        "from simbi.simulation import runner\n"
        f"from {script.stem} import Vortex\n"
        f"runner.run(Vortex(resolution={RESOLUTION!r}, gpus={gpus}, data_directory=sys.argv[1], checkpoint_interval=1e9), "
        "compute_mode=sys.argv[3], max_steps=int(sys.argv[2]))\n"
    )
    ph.python(ph.snippet_args(snippet, str(out), str(MHD_STEPS), ph.BACKEND), f"{script.stem} on {gpus} device(s)", timeout=600, devices=gpus)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _differs(a: Path, b: Path) -> bool:
    try:
        _assert_same_state(a, b, "premise")
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("arm", list(ARMS))
def test_a_flat_magnetized_user_source_is_the_single_grids_on_every_driver(tmp_path: Path, arm: str) -> None:
    sourced = _script(tmp_path, arm, sourced=True)
    reference = _single(sourced, tmp_path / "single")
    plain = _single(_script(tmp_path, arm, sourced=False), tmp_path / "plain")
    assert _differs(reference, plain), f"{arm}: the source left the run unchanged; the gate is vacuous"
    ph.same_checkpoint(_single(sourced, tmp_path / "tiles", gpus=2), reference, f"{arm} on two host tiles")
    for workers, shape in [(2, (2, 1, 1)), (4, (2, 2, 1))]:
        launched = _launch(str(sourced), RESOLUTION, tmp_path / f"launch{workers}", MHD_STEPS, workers, shape=shape)
        ph.same_checkpoint(launched, reference, f"{arm} on {workers} launched workers")


REJECTED_STEP = 3


def _injected(script: Path, out: Path, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    """the vortex of `script` launched to the step after the rejected one under the injected
    fault when given"""
    args = ["--max-steps", str(REJECTED_STEP + 1), "--resolution", ",".join(str(r) for r in RESOLUTION), "--checkpoint-interval", "1e9"]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=600)


def _root(path: Path) -> tuple[float, np.ndarray]:
    """the timestep and the conserved density the root level records"""
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"]), f["level_0/conserved/den"][()]


@pytest.mark.parametrize("arm", list(ARMS))
def test_a_rejected_stage_of_the_forced_vortex_is_replayed_to_the_capped_clean_launch(tmp_path: Path, arm: str) -> None:
    """the launch stops after the step whose last stage one worker rejects. every worker counts
    the rejection, the replay runs on a reduced timestep, and the whole checkpoint equals the
    clean launch whose step is capped at that timestep, which no rollback touched"""
    sourced, steps, alone = _script(tmp_path, arm, sourced=True), REJECTED_STEP + 1, (1, 1, 1)
    clean = _injected(sourced, tmp_path / "clean", 1, None, shape=alone)
    assert clean.reports() == {0: (steps, 0)}, f"{arm}: (steps, rejections) per worker {clean.reports()}"
    plain = _injected(_script(tmp_path, arm, sourced=False), tmp_path / "plain", 1, None, shape=alone)
    assert _differs(clean.final, plain.final), f"{arm}: the source left the run unchanged; the gate is vacuous"
    one = _injected(sourced, tmp_path / "one", 1, f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (steps, 1)}, f"{arm}: (steps, rejections) per worker {one.reports()}"
    (clean_dt, clean_den), (accepted, replayed) = _root(clean.final), _root(one.final)
    assert accepted < clean_dt, f"{arm}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(clean_den, replayed), f"{arm}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(sourced, tmp_path / "capped", 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (steps, 0)}, f"{arm}: the capped control rejected a step"
    ph.same_checkpoint(one.final, capped.final, f"{arm}: one worker, a rejected stage against the capped clean launch")
    three = _injected(sourced, tmp_path / "three", 3, f"reject:1:{REJECTED_STEP}:1", cuts=[[5, 11], []])
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{arm}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    ph.same_checkpoint(three.final, capped.final, f"{arm}: three uneven workers, a rejected stage against the capped clean launch")

