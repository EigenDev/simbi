# =============================================================================
# test_launch_grmhd.py
#
# relativistic magnetized gas on curved spacetimes through `simbi launch`. the
# fixtures the host tiles are gated on: the magnetized bondi inflow and the
# magnetized michel inflow on the radial kerr-schild line, the frame dragging
# and the magnetized torus on the spinning (r, theta) plane, the magnetized
# torus in the three-dimensional kerr-schild box, and a field loop on the
# cylindrical (R, z) and (R, phi) planes. each launches on two workers
# and on three uneven workers and publishes the single grid's state bit for
# bit, every staggered face included; the gas moves in the steps compared.
# on the spinning plane and the cylindrical (R, z) plane a stage rejected on
# one of three uneven workers is replayed by all of them to the bits of one
# worker under the same rejection, and a launch stopped at a checkpoint on two
# workers cut across the second axis and resumed onto three uneven workers cut
# along the first reaches the uninterrupted single-grid run.
# every arm runs on the session's backend and placement (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_grmhd.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = pytest.mark.simulation

STEPS = 6
# name: (module, class, constructor fields, launch flags, uneven cuts)
CASES = {
    "magnetized-ks-line": ("simbi_configs.examples.grmhd.gr_bondi_ks_magnetized", "GrBondiKsMagnetized", "resolution=128", ["--resolution", "128"], [[40, 90]]),
    "magnetized-michel-line": ("simbi_configs.examples.grmhd.gr_michel_magnetized", "GrMichelMagnetized", "resolution=128", ["--resolution", "128"], [[40, 90]]),
    "kerr-dragging": ("simbi_configs.examples.grmhd.gr_kerr_dragging", "GrKerrDragging", "nr=48, npolar=32", ["--nr", "48", "--npolar", "32"], [[15, 33], []]),
    "magnetized-kerr-torus": ("simbi_configs.examples.grmhd.gr_fishbone_moncrief_mhd", "GrFishboneMoncriefMhd", "nr=48, npolar=32", ["--nr", "48", "--npolar", "32"], [[15, 33], []]),
    "rz-field-loop": ("simbi.simulation.tests.fixtures.gr_cylindrical_rz_field_loop", "GrCylindricalRzFieldLoop", "nr=32, nz=32", ["--nr", "32", "--nz", "32"], [[10, 21], []]),
    "disk-field-loop": ("simbi.simulation.tests.fixtures.gr_disk_field_loop", "GrDiskFieldLoop", "nr=32, nphi=32", ["--nr", "32", "--nphi", "32"], [[10, 21], []]),
    "magnetized-cartesian-torus": (
        "simbi_configs.examples.grmhd.gr_fishbone_moncrief_mhd_cartesian",
        "GrFishboneMoncriefMhdCartesian",
        "resolution=(24, 24, 24)",
        ["--resolution", "24,24,24"],
        [[8, 17], [], []],
    ),
}


def _single(case: str, out: Path) -> Path:
    """the case on one device of the session's backend"""
    module, cls, fields, _, _ = CASES[case]
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from {module} import {cls}\n"
        f"p = {cls}({fields}, data_directory=sys.argv[1])\n"
        "p.checkpoint_interval = 1e9\n"
        f"runner.run(p, compute_mode={ph.BACKEND!r}, max_steps={STEPS})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), f"{case} on one device", timeout=1800)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _launched(case: str, out: Path, workers: int, cuts=None, shape=None, steps: int = STEPS, checkpoint: Path | None = None, inject: str | None = None) -> ph.Launch:
    """the case launched on the session's backend and placement without the experimental opt-in,
    to `steps` accepted steps, from `checkpoint` when given, under the injected fault when given"""
    module, _, _, flags, _ = CASES[case]
    args = ["--max-steps", str(steps), *flags, "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    return ph.launch(module.replace(".", "/") + ".py", out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=1800)


def _launch(case: str, out: Path, workers: int, cuts=None, shape=None) -> Path:
    """the final checkpoint of the case launched to the full step count"""
    return _launched(case, out, workers, cuts=cuts, shape=shape).final


@pytest.mark.parametrize("case", list(CASES))
def test_curved_magnetized_launches_match_the_single_grid(tmp_path: Path, case: str) -> None:
    want = _single(case, tmp_path / "single")
    initial = [p for p in (tmp_path / "single").glob("*.h5") if "final" not in p.name]
    assert initial, f"{case}: the reference wrote no initial checkpoint to measure the evolution against"
    with h5py.File(initial[0], "r") as f0, h5py.File(want, "r") as f1:
        assert not np.array_equal(f0["level_0/conserved/den"][()], f1["level_0/conserved/den"][()]), f"{case}: the gas never moved; the gate is vacuous"
    cuts = CASES[case][4]
    ndim = len(cuts)
    ph.same_checkpoint(_launch(case, tmp_path / "two_workers", 2, shape=(2,) + (1,) * (ndim - 1)), want, f"{case}: two workers")
    ph.same_checkpoint(_launch(case, tmp_path / "three_uneven_workers", 3, cuts=cuts), want, f"{case}: three uneven workers")


REJECTED_STEP = 3
# the planes carried through a rejection and a resume, each with the cut of its first segment
# across the second axis
PLANES = {"magnetized-kerr-torus": [[], [16]], "rz-field-loop": [[], [16]]}


def _interior(path: Path) -> dict[str, np.ndarray]:
    """the conserved density and the staggered faces of the root level"""
    with h5py.File(path, "r") as f:
        fields = {"den": f["level_0/conserved/den"][()]}
        magnetic = f["level_0/partition_0/hydro/magnetic"]
        fields.update({name: magnetic[name]["data"][()] for name in magnetic})
    assert len(fields) > 1, f"{path} carries no staggered faces"
    return fields


def _assert_differs(a: Path, b: Path, message: str) -> None:
    xs, ys = _interior(a), _interior(b)
    assert any(not np.array_equal(xs[name], ys[name]) for name in xs), message


@pytest.mark.parametrize("case", list(PLANES))
def test_a_curved_magnetized_stage_rejected_on_one_worker_is_replayed_to_one_workers_bits(tmp_path: Path, case: str) -> None:
    clean = _launched(case, tmp_path / "clean", 1, shape=(1, 1))
    assert clean.reports() == {0: (STEPS, 0)}, f"{case}: (steps, rejections) per worker {clean.reports()}"
    one = _launched(case, tmp_path / "one", 1, shape=(1, 1), inject=f"reject:0:{REJECTED_STEP}:1")
    assert one.reports() == {0: (STEPS, 1)}, f"{case}: (steps, rejections) per worker {one.reports()}"
    _assert_differs(clean.final, one.final, f"{case}: the rejection left the run unchanged; the gate is vacuous")
    three = _launched(case, tmp_path / "three", 3, cuts=CASES[case][4], inject=f"reject:1:{REJECTED_STEP}:1")
    assert three.reports() == {w: (STEPS, 1) for w in range(3)}, f"{case}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    ph.same_checkpoint(three.final, one.final, f"{case}: a rejected stage on three uneven workers against one")


@pytest.mark.parametrize("case", list(PLANES))
def test_a_curved_magnetized_launch_resumed_onto_another_partition_reaches_the_single_grid_run(tmp_path: Path, case: str) -> None:
    want = _single(case, tmp_path / "single")
    first = _launched(case, tmp_path / "first", 2, cuts=PLANES[case], steps=STEPS // 2)
    assert first.reports() == {w: (STEPS // 2, 0) for w in range(2)}, f"{case}: (steps, rejections) per worker {first.reports()}"
    resumed = _launched(case, tmp_path / "resumed", 3, cuts=CASES[case][4], checkpoint=first.final)
    _assert_differs(first.final, resumed.final, f"{case}: the resumed segment left the state as the checkpoint held it")
    ph.same_checkpoint(resumed.final, want, f"{case}: two workers cut across the second axis resumed onto three uneven workers")

