# =============================================================================
# test_launch_gr_plane.py
#
# the meridional plane of a black hole on the two-dimensional spherical
# kerr-schild chart through `simbi launch`, in each layout the single grid's
# dispatch picks: the spinning hole's fishbone-moncrief torus carries the
# azimuthal momentum the frame dragging needs (three momentum components on a
# two-axis grid); the same torus around a schwarzschild hole carries it too;
# and the schwarzschild plane without it (rows of one momentum per axis, the
# torus with its rotation dropped). each on two launched workers and on three
# uneven workers cut along the radius publishes the single grid's state bit
# for bit, and the gas moves off its initial state in the steps compared. a
# stage rejected on one of the three uneven workers is replayed by all of
# them to the bits of one worker under the same rejection, and a launch
# stopped on two workers cut across the polar angle and resumed onto the
# three uneven workers reaches the uninterrupted single-grid run. the
# single grid and the launches run on the session's backend and placement
# (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_gr_plane.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_refined_numerics import _all_levels

pytestmark = pytest.mark.simulation

STEPS = 6
NR, NPOLAR = 48, 32
HEADER = '''
from typing import Annotated

from simbi import ProblemParam
from simbi.types import Spacetime
from simbi_configs.examples.grhd.gr_fishbone_moncrief import GrFishboneMoncrief
'''
# case: the problem class, as the launch script and the single grid both load it
CASES = {
    "kerr-torus": "class Plane(GrFishboneMoncrief):\n    pass\n",
    "schwarzschild-torus": (
        "class Plane(GrFishboneMoncrief):\n"
        "    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.SCHWARZSCHILD_KS, description='schwarzschild')]\n"
        "    kerr_spin: Annotated[float, ProblemParam(0.0, description='spin')]\n"
    ),
    "schwarzschild-plane": (
        "class Plane(GrFishboneMoncrief):\n"
        "    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.SCHWARZSCHILD_KS, description='schwarzschild')]\n"
        "    kerr_spin: Annotated[float, ProblemParam(0.0, description='spin')]\n"
        "\n"
        "    def initial_primitive_state(self):\n"
        "        swirl = super().initial_primitive_state()\n"
        "\n"
        "        def rows():\n"
        "            # one momentum per axis: the azimuthal velocity dropped\n"
        "            for row in swirl():\n"
        "                yield tuple(row[:3]) + tuple(row[4:])\n"
        "\n"
        "        return rows\n"
    ),
}


def _script(tmp_path: Path, case: str) -> Path:
    path = tmp_path / f"{case.replace('-', '_')}.py"
    path.write_text(HEADER + "\n\n" + CASES[case])
    return path


def _single(script: Path, out: Path) -> Path:
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        "from simbi.simulation import runner\n"
        f"from {script.stem} import Plane\n"
        f"p = Plane(nr={NR}, npolar={NPOLAR}, data_directory=sys.argv[1])\n"
        "p.checkpoint_interval = 1e9\n"
        f"runner.run(p, compute_mode={ph.BACKEND!r}, max_steps={STEPS})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), "the single grid", timeout=1800)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _launched(script: Path, out: Path, workers: int, cuts=None, shape=None, steps: int = STEPS, checkpoint: Path | None = None, inject: str | None = None) -> ph.Launch:
    """the launch on the session's backend and placement to `steps` accepted steps, from
    `checkpoint` when given, under the injected fault when given"""
    # the torus derives its resolution from nr and npolar
    args = ["--max-steps", str(steps), "--nr", str(NR), "--npolar", str(NPOLAR), "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = ph.environment(inject)
    env["PYTHONPATH"] = os.pathsep.join([str(script.parent), str(Path.cwd()), env.get("PYTHONPATH", "")])
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=env, timeout=1800)


def _launch(script: Path, out: Path, workers: int, cuts=None, shape=None) -> Path:
    """the final checkpoint of the launch to the full step count"""
    return _launched(script, out, workers, cuts=cuts, shape=shape).final


def _assert_same(got: Path, want: Path, label: str) -> None:
    """every level dataset bit for bit, a difference raised as a NumericalDisagreement"""
    ph.disagreement(_assert_same_levels, got, want, label)


def _assert_same_levels(got: Path, want: Path, label: str) -> None:
    xs, ys = _all_levels(got), _all_levels(want)
    assert "level_0/conserved/den" in ys, f"{label}: the reference publishes no density; the comparison is vacuous"
    assert xs.keys() == ys.keys(), f"{label}: datasets {sorted(set(xs) ^ set(ys))} differ"
    for name, x in xs.items():
        np.testing.assert_array_equal(x, ys[name], err_msg=f"{label}: {name}")


@pytest.mark.parametrize("case", list(CASES))
def test_the_kerr_schild_plane_launches_as_the_single_grid_runs(tmp_path: Path, case: str) -> None:
    script = _script(tmp_path, case)
    want = _single(script, tmp_path / "single")
    initial = [p for p in (tmp_path / "single").glob("*.h5") if "final" not in p.name]
    assert initial, f"{case}: the reference wrote no initial checkpoint to measure the evolution against"
    with h5py.File(initial[0], "r") as f0, h5py.File(want, "r") as f1:
        assert not np.array_equal(f0["level_0/conserved/den"][()], f1["level_0/conserved/den"][()]), f"{case}: the gas never moved; the gate is vacuous"
        momenta = sorted(k for k in f1["level_0/conserved"].keys() if k in ("m1", "m2", "m3"))
    # the layout the dispatch picked: the azimuthal momentum is carried unless the rows drop it
    assert len(momenta) == (2 if case == "schwarzschild-plane" else 3), f"{case}: momentum datasets {momenta}"
    for label, workers, layout in [
        ("two workers", 2, {"shape": (2, 1)}),
        ("three uneven workers", 3, {"cuts": [[15, 33], []]}),
    ]:
        _assert_same(_launch(script, tmp_path / label.replace(" ", "_"), workers, **layout), want, f"{case}: {label}")


UNEVEN = [[15, 33], []]


def _assert_density_differs(a: Path, b: Path, message: str) -> None:
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        assert not np.array_equal(fa["level_0/conserved/den"][()], fb["level_0/conserved/den"][()]), message


@pytest.mark.parametrize("case", list(CASES))
def test_a_stage_of_the_kerr_schild_plane_rejected_on_one_worker_is_replayed_to_one_workers_bits(tmp_path: Path, case: str) -> None:
    script = _script(tmp_path, case)
    clean = _launched(script, tmp_path / "clean", 1, shape=(1, 1))
    assert clean.reports() == {0: (STEPS, 0)}, f"{case}: (steps, rejections) per worker {clean.reports()}"
    one = _launched(script, tmp_path / "one", 1, shape=(1, 1), inject="reject:0:3:1")
    assert one.reports() == {0: (STEPS, 1)}, f"{case}: (steps, rejections) per worker {one.reports()}"
    _assert_density_differs(clean.final, one.final, f"{case}: the rejection left the run unchanged; the gate is vacuous")
    three = _launched(script, tmp_path / "three", 3, cuts=UNEVEN, inject="reject:1:3:1")
    assert three.reports() == {w: (STEPS, 1) for w in range(3)}, f"{case}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _assert_same(three.final, one.final, f"{case}: a rejected stage on three uneven workers against one")


@pytest.mark.parametrize("case", list(CASES))
def test_a_kerr_schild_plane_launch_resumed_onto_another_partition_reaches_the_single_grid_run(tmp_path: Path, case: str) -> None:
    script = _script(tmp_path, case)
    want = _single(script, tmp_path / "single")
    first = _launched(script, tmp_path / "first", 2, cuts=[[], [NPOLAR // 2]], steps=STEPS // 2)
    assert first.reports() == {w: (STEPS // 2, 0) for w in range(2)}, f"{case}: (steps, rejections) per worker {first.reports()}"
    resumed = _launched(script, tmp_path / "resumed", 3, cuts=UNEVEN, checkpoint=first.final)
    _assert_density_differs(first.final, resumed.final, f"{case}: the resumed segment left the state as the checkpoint held it")
    _assert_same(resumed.final, want, f"{case}: two workers cut across the polar angle resumed onto three uneven workers")

