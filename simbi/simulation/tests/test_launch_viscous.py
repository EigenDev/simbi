# =============================================================================
# test_launch_viscous.py
#
# the viscous transport through `simbi launch`. the post-step recipe folds it
# once per step after the RK combination on every tile; its stencil reads the
# primitive velocity one cell into the exchanged halo and its diffusion limit
# is part of every tile's time step, which the collective minimum combines.
# the viscous shear layer on two workers equals the single-grid run, fresh and
# resumed onto three uneven workers from a checkpoint, and the launched run
# with the viscosity switched off differs from it, so the launch carries nu
# rather than dropping it. the recipe recovers the primitives after the pass
# and refreshes the halos, so a resume equals the uninterrupted run.
#
# a checkpoint written right after a step holds the state the march continues
# from. with a checkpoint after every step and a rejection forced on worker 1,
# the workers write one checkpoint per accepted step, the file after the
# replayed step equals the one of a launch that accepts the same timestep with
# no rejection, it carries the viscous pass of its step, and a resume from it
# on one worker reaches the end state of the uninterrupted launch.
#
# the single-grid references and the launches run on the session's backend and
# placement (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_viscous.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi_configs.examples.newtonian.viscous_shear import ViscousShear

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import (
    REPORT_LINE,
    STEPS,
    bounded_processes,  # noqa: F401  the autouse process guard
)
from simbi.simulation.tests.test_launch_isothermal import _launch, _same_state, _script_reference
from simbi.simulation.tests.test_launch_walls import _assert_flag_changed

pytestmark = pytest.mark.simulation

SCRIPT = str(Path(ViscousShear.__module__.replace(".", "/") + ".py"))
RESOLUTION = (32, 32, 1)
NU = ["--nu", "0.05"]


def _reference(out: Path, steps: int) -> Path:
    return _script_reference(ViscousShear.__module__, "ViscousShear", RESOLUTION, out, steps, fields="nu=0.05")


def test_a_viscous_launch_matches_the_single_grid_run(tmp_path: Path) -> None:
    reference = _reference(tmp_path / "single", STEPS)
    two = dict(workers=2, shape=(2, 1))
    launched = _launch(SCRIPT, RESOLUTION, tmp_path / "two", STEPS, **two, flags=NU)
    _same_state(launched, reference, "two viscous workers")
    # the launch carries the viscosity: with nu switched off the run differs
    inviscid = _launch(SCRIPT, RESOLUTION, tmp_path / "inviscid", STEPS, **two, flags=["--nu", "0.0"])
    _assert_flag_changed(inviscid, launched)


def test_a_viscous_launch_resumed_onto_three_uneven_workers_matches(tmp_path: Path) -> None:
    # the recipe recovers the primitives after the viscous pass and refreshes the halos, so a
    # checkpoint at the step boundary holds one state and a resume equals the uninterrupted run:
    # first on one worker, then onto three unevenly owned tiles from a two-worker checkpoint
    reference = _reference(tmp_path / "single", STEPS)
    one = dict(workers=1, shape=(1, 1))
    partial_one = _launch(SCRIPT, RESOLUTION, tmp_path / "half", STEPS // 2, **one, flags=NU)
    with h5py.File(partial_one, "r") as f:
        written_at = int(f["level_0"].attrs["iteration"])
    assert 0 < written_at < STEPS
    # the cap is the absolute root iteration: the checkpoint's steps and the rest
    resumed_one = _launch(SCRIPT, RESOLUTION, tmp_path / "resumed_one", STEPS, **one, checkpoint=partial_one, flags=NU)
    _same_state(resumed_one, reference, "viscous, resumed on one worker against the uninterrupted run")
    partial = _launch(SCRIPT, RESOLUTION, tmp_path / "first", STEPS // 2, workers=2, shape=(2, 1), flags=NU)
    # the cap is the absolute root iteration: the checkpoint's steps and the rest
    resumed = _launch(SCRIPT, RESOLUTION, tmp_path / "three", STEPS, workers=3, cuts=[[10, 21], []], checkpoint=partial, flags=NU)
    _same_state(resumed, reference, "viscous, resumed on three workers against the uninterrupted run")


def _stepwise(out: Path, workers: int, inject: str | None, nu: str = "0.05", checkpoint: Path | None = None) -> tuple[dict[int, Path], Path, dict[int, tuple[int, int]]]:
    """a launch to `STEPS` that schedules a checkpoint after every step: the scheduled files by
    iteration, the final file, and the accepted steps and rejections each worker reports"""
    args = ["--max-steps", str(STEPS), "--resolution", ",".join(str(r) for r in RESOLUTION), "--checkpoint-interval", "1e-9", "--nu", nu]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = dict(ph.environment(), **({} if inject is None else {"SIMBI_FABRIC_INJECT": inject}))
    run = ph.launch(SCRIPT, out, workers, shape=(workers, 1), args=args, env=env, timeout=600)
    marks = {}
    for path in sorted(out.glob("*.h5")):
        if "final" in path.name or "000_000" in path.name:
            continue
        with h5py.File(path, "r") as f:
            marks[int(f["level_0"].attrs["iteration"])] = path
    reports = {int(w): (int(n), int(r)) for w, n, r in REPORT_LINE.findall(run.stderr)}
    assert sorted(reports) == list(range(workers)), f"the workers reported {reports}"
    return marks, run.final, reports


def _timestep(path: Path) -> float:
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"])


def test_the_checkpoint_after_a_viscous_step_one_worker_rejected_first_holds_the_accepted_state(tmp_path: Path) -> None:
    rejected_step = 5
    after = rejected_step + 1
    assert after < STEPS - 1, "the run ends at the replayed step; nothing continues from its checkpoint"
    marks, final, reports = _stepwise(tmp_path / "rejected", 2, f"reject:1:{rejected_step}:1")
    # the accounting: every worker accepted every step and counted the one rejection, and the
    # step callback ran once per accepted step, the last of them writing the final file
    assert reports == {0: (STEPS, 1), 1: (STEPS, 1)}, f"steps and rejections per worker {reports}"
    assert sorted(marks) == list(range(1, STEPS)), f"scheduled checkpoints at iterations {sorted(marks)}; one per accepted step is {list(range(1, STEPS))}"
    accepted = _timestep(marks[after])
    assert accepted < _timestep(marks[rejected_step]), "the rejection left the timestep unreduced; the replay is never exercised"
    # the launch that accepts the same timestep at that step with no rejection writes the same
    # files: the discarded attempt leaves nothing in the state, the clock or the metadata
    capped_marks, capped_final, capped_reports = _stepwise(tmp_path / "capped", 2, f"cap:{rejected_step}:{int(np.float64(accepted).view(np.uint64))}")
    assert capped_reports == {0: (STEPS, 0), 1: (STEPS, 0)}, f"the capped control reported {capped_reports}"
    assert {k: p.name for k, p in capped_marks.items()} == {k: p.name for k, p in marks.items()}, "the capped control scheduled other checkpoints"
    assert _timestep(capped_marks[after]) == accepted, "the capped control took another timestep at the replayed step"
    for iteration in sorted(marks):
        _same_state(marks[iteration], capped_marks[iteration], f"the checkpoint after step {iteration - 1}, rejection on worker 1 against the capped launch")
    _same_state(final, capped_final, "the end state, rejection on worker 1 against the capped launch")
    # the file after the replayed step carries the viscous pass of that step
    inviscid_marks, _, inviscid_reports = _stepwise(tmp_path / "inviscid", 2, f"reject:1:{rejected_step}:1", nu="0.0")
    assert inviscid_reports == {0: (STEPS, 1), 1: (STEPS, 1)}, f"the inviscid launch reported {inviscid_reports}"
    _assert_flag_changed(inviscid_marks[after], marks[after])
    # the march continues from that file: one worker resumed from it writes the checkpoints of
    # the remaining steps and the end state of the uninterrupted launch
    resumed_marks, resumed_final, resumed_reports = _stepwise(tmp_path / "resumed", 1, None, checkpoint=marks[after])
    assert resumed_reports == {0: (STEPS - after, 0)}, f"the resumed worker reported {resumed_reports}"
    assert {k: p.name for k, p in resumed_marks.items()} == {k: marks[k].name for k in range(after + 1, STEPS)}, f"the resumed run scheduled {sorted(resumed_marks)}"
    for iteration in sorted(resumed_marks):
        _same_state(resumed_marks[iteration], marks[iteration], f"the checkpoint after step {iteration - 1}, resumed on one worker")
    _same_state(resumed_final, final, "the end state, resumed on one worker from the checkpoint after the replayed step")
