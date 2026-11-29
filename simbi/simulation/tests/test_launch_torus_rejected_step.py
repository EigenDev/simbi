# =============================================================================
# test_launch_torus_rejected_step.py
#
# a rejected step of the magnetized fishbone-moncrief torus on the excised
# cartesian kerr-schild box, on two workers of one tile each cut at x = 12
# through the excised cells. the worker that holds no checkpoint file rejects
# the second stage of the fourth step, after the first stage has updated its
# tiles; both workers roll the step back and replay it at half the timestep.
# the control is the clean launch whose fourth step is capped at the accepted
# timestep: the uncapped clean launch takes the larger step and is another
# trajectory.
# - worker 1 alone asks for the retry, both workers count one agreed
#   rejection, and the replayed run ends on the capped control's step and
#   clock with the accepted timestep below the clean one
# - every dataset of the checkpoint written after the replayed step, the
#   conserved fields with their halos, the stored primitives and the staggered
#   faces, equals the capped control's, bit for bit, and differs from the
#   uncapped launch's
# - the eight excised cells, four on each worker, hold the excision floors of
#   the recorded scales and no velocity
# - the divergence of the faces weighted by the kerr-schild sqrt(det gamma) is
#   at rounding in the two layers of cells beside the cut
# - the checkpoint resumed by two workers cut at z = 12 ends, three steps on,
#   on the bits of the capped control run to the same step
# the fixture books no conservation receipts; the checkpoints record that.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_torus_rejected_step.py
# =============================================================================
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _same
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import HALVES, N, SCALE_KEYS, TORUS, _recorded, _weighted_divergence

pytestmark = [pytest.mark.simulation, ph.cpu_only]

# the step and the stage the fault rejects, both counted from zero, and the steps of each run
STEP, STAGE = 3, 1
STEPS, LATER = STEP + 1, STEP + 4
ENDED = re.compile(r"SIMBI launch: worker=(\d+)/\d+ steps=(\d+) rejections=(\d+) .* rejections_raised=(\d+)")
PRIMITIVES = "level_0/partition_0/hydro/primitives"


# the bound on the weighted divergence beside a cut, in units of the largest weighted face.
# each step adds to a face the curl of its edge fields, whose divergence telescopes, so a cell
# gathers the rounding of six face updates a step and no more: measured 3.3e-16 beside the cut
# along x after four steps and 6.2e-16 beside the cut along z after seven, against 8.7e-4
# under weights displaced by one cell
BOUND = 16.0 * float(np.finfo(np.float64).eps)


def _march(script: Path, out: Path, layout: Path, steps: int, inject: str | None = None, checkpoint: Path | None = None) -> tuple[dict[int, tuple[int, int, int]], Path]:
    """a launch to `steps` steps that writes its end state alone: each worker's (steps,
    agreed rejections, rejections it asked for), and the end state"""
    cmd = [sys.executable, "-m", "simbi.cli", "launch", str(script), "--data-directory", str(out), "--layout", str(layout), "--max-steps", str(steps), "--checkpoint-interval", "1e9"]
    done = subprocess.run(cmd + (["--checkpoint", str(checkpoint)] if checkpoint else []), capture_output=True, text=True, timeout=900, env=ph.environment(inject))
    assert done.returncode == 0, f"the launch under {inject} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    reports = {int(worker): (int(took), int(agreed), int(raised)) for worker, took, agreed, raised in ENDED.findall(done.stdout + done.stderr)}
    return reports, _only(out, "*final*.h5")


def _timestep(path: Path) -> float:
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"])


def _cells(path: Path, name: str) -> np.ndarray:
    """a stored primitive over the cells of the grid, indexed (z, y, x)"""
    with h5py.File(path, "r") as f:
        data = np.asarray(f[f"{PRIMITIVES}/{name}"])
    halo = (data.shape[0] - N) // 2
    return data[halo : halo + N, halo : halo + N, halo : halo + N]


def test_a_step_rejected_by_the_second_worker_replays_to_the_capped_launch_and_resumes_under_the_other_cut(tmp_path: Path) -> None:
    script, along_x, along_z = tmp_path / "torus.py", tmp_path / "x.toml", tmp_path / "z.toml"
    script.write_text(TORUS)
    along_x.write_text(HALVES(0))
    along_z.write_text(HALVES(2))
    spec = importlib.util.spec_from_file_location("torus_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    problem = module.Torus()

    clean, uncapped = _march(script, tmp_path / "clean", along_x, STEPS)
    assert clean == {0: (STEPS, 0, 0), 1: (STEPS, 0, 0)}, f"the clean launch reports {clean}"
    # worker 1 rejects, and both workers count the one agreed rejection
    rejected, replayed = _march(script, tmp_path / "rejected", along_x, STEPS, f"reject:1:{STEP}:{STAGE}")
    assert rejected == {0: (STEPS, 1, 0), 1: (STEPS, 1, 1)}, f"(steps, agreed rejections, rejections asked for) per worker: {rejected}"
    accepted = _timestep(replayed)
    assert accepted < _timestep(uncapped), f"the replay took {accepted} against the clean {_timestep(uncapped)}: the rejection left the timestep unreduced"
    assert not np.array_equal(_cells(replayed, "rho"), _cells(uncapped, "rho")), "the replayed step equals the uncapped one; the gate is vacuous"
    # the control: the clean launch capped at the accepted timestep of that step
    cap = f"cap:{STEP}:{int(np.float64(accepted).view(np.uint64))}"
    capped, control = _march(script, tmp_path / "capped", along_x, STEPS, cap)
    assert capped == {0: (STEPS, 0, 0), 1: (STEPS, 0, 0)}, f"the capped control reports {capped}"
    assert _clock(replayed) == _clock(control) and _clock(replayed)[0] == STEPS and _timestep(control) == accepted, f"clocks {_clock(replayed)} against {_clock(control)}"
    assert _clock(replayed)[1] < _clock(uncapped)[1], f"the replay reached {_clock(replayed)} against the uncapped {_clock(uncapped)}"
    _same(replayed, control, "the replayed step against the capped control")
    # the receipts: a launch of this fixture books none, and both files record that alike
    with h5py.File(replayed, "r") as fr, h5py.File(control, "r") as fc:
        booked = [str(f["metadata"].attrs["conservation_receipts"]) for f in (fr, fc)]
    assert booked[0] == booked[1] and booked[0].startswith("absent"), f"the launch records receipts {booked}: compare the attempted and the accepted totals"
    # the excised cells hold the floors of the recorded scales, four of them on each worker
    center = lambda index: problem.bounds[0][0] + (index + 0.5) * (2.0 * problem.half_width / N)
    excised = [(kk, jj, ii) for kk in range(N) for jj in range(N) for ii in range(N) if problem.ks_radius(center(ii), center(jj), center(kk)) < problem.excision_radius]
    assert len(excised) == 8 and sum(ii >= N // 2 for _, _, ii in excised) == 4, f"the excised cells are {excised}"
    scales = _recorded(replayed)
    floors = {"rho": scales[SCALE_KEYS[0]] * 1.0e-10, "pre": scales[SCALE_KEYS[1]] * 1.0e-12, "v1": 0.0, "v2": 0.0, "v3": 0.0}
    for name, floor in floors.items():
        held = _cells(replayed, name)
        assert all(held[cell] == floor for cell in excised), f"the excised cells hold {name} = {[float(held[cell]) for cell in excised]} against the floor {floor}"
    rho = _cells(replayed, "rho")
    assert all(rho[kk, jj, ii - 2 if ii < N // 2 else ii + 2] > 1.0e6 * floors["rho"] for kk, jj, ii in excised), "the cells beside the excised ones sit at the floor too; the check cannot tell them apart"
    # the weighted divergence beside the cut, after the replay and after the resume beside its own
    beside_x = _weighted_divergence(replayed, problem, beside=(0, N // 2))
    displaced = _weighted_divergence(replayed, problem, shifted=1, beside=(0, N // 2))
    # resumed under the other cut, against the capped control run on
    resumed, turned = _march(script, tmp_path / "turned", along_z, LATER, checkpoint=replayed)
    assert resumed == {0: (LATER - STEPS, 0, 0), 1: (LATER - STEPS, 0, 0)}, f"the resumed launch reports {resumed}"
    capped, later = _march(script, tmp_path / "later", along_x, LATER, cap)
    assert capped == {0: (LATER, 0, 0), 1: (LATER, 0, 0)} and _clock(later)[0] == LATER, f"the capped control run on reports {capped} at {_clock(later)}"
    assert _clock(turned) == _clock(later), f"clocks {_clock(turned)} against {_clock(later)}"
    _same(turned, later, "the replayed checkpoint resumed under the cut along z against the capped control")
    beside_z = _weighted_divergence(turned, problem, beside=(2, N // 2))
    print(f"TORUS REJECTED STEP: accepted dt {accepted} against {_timestep(uncapped)}, clocks {_clock(replayed)} and {_clock(turned)}, weighted divergence beside x {beside_x:e} (displaced weights {displaced:e}), beside z {beside_z:e}")
    assert displaced > 1.0e6 * max(beside_x, 1.0e-300) and displaced > 1.0e-6, f"weights one cell along x leave the divergence beside the cut at {displaced:e}; the check cannot see a face's place"
    assert beside_x <= BOUND and beside_z <= BOUND, f"the weighted divergence beside the cuts is {beside_x:e} and {beside_z:e}"
