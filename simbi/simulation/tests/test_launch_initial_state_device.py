# =============================================================================
# test_launch_initial_state_device.py
#
# the initial state of a launched gpu run whose config states it cell by cell,
# one gpu per worker, tile k on worker k, under uneven cuts along both axes:
# - with SIMBI_OWNED_CELLS_DEVICE=1 every worker evaluates the cells of its own
#   tile and reports so; without it every worker walks the whole-grid iterator
#   derived from the same cell function and names the switch
# - the two launches publish the same initial checkpoint and the same state
#   after a few steps, bit for bit
# - an owned-cell launch stopped partway and resumed on two workers under
#   another cut reaches that state
# every launch binds each worker to a gpu of its own (the harness refuses a
# shared one), so both paths are shown to have run on devices.
#
# run on a node with four gpus and the gpu backend built:
#  SIMBI_PARITY_BACKEND=gpu pytest -m simulation \
#      simbi/simulation/tests/test_launch_initial_state_device.py
# =============================================================================
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import SCRIPT, _interior, _same_state
from simbi.simulation.tests.test_launch_initial_state import LINE, RESOLUTION, STEPS, _files, _owned

pytestmark = [pytest.mark.simulation, ph.gpu_only]

WORKERS = 4
# two uneven tiles along each axis: tiles 1, 2 and 3 sit away from the grid origin
CUTS = [[17], [25]]
SWITCH = "SIMBI_OWNED_CELLS_DEVICE"


def _launched(out: Path, steps: int, workers: int, cuts, owned: bool, checkpoint: Path | None = None):
    """`simbi launch --gpu` of the shear layer with index-keyed noise: the run, each worker's
    initial-state report, and the gpu each worker bound"""
    args = ["--max-steps", str(steps), "--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]}", "--checkpoint-interval", "1e9", "--explain-plan", "--cell-noise"]
    args += ["--checkpoint", str(checkpoint)] if checkpoint is not None else []
    env = {name: value for name, value in ph.environment().items() if name != SWITCH}
    if owned:
        env[SWITCH] = "1"
    run = ph.launch(SCRIPT, out, workers, args=args, env=env, timeout=900, cuts=cuts)
    assert sorted(run.exits) == list(range(workers)) and all(code == 0 for code in run.exits.values()), f"worker exit codes {run.exits}"
    reports = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in LINE.findall(run.stderr)}
    assert sorted(reports) == list(range(workers)), f"initial-state reports from workers {sorted(reports)} of {workers}"
    bound = run.bindings()
    assert sorted(bound) == list(range(workers)) and len(set(bound.values())) == workers, f"device bindings {bound} for {workers} workers"
    return run, reports


def test_gpu_workers_evaluating_their_own_cells_match_the_whole_grid_initialization(tmp_path: Path) -> None:
    whole = RESOLUTION[0] * RESOLUTION[1]
    # every worker walks the whole grid's rows of the same cell function and names the switch
    walked, reports = _launched(tmp_path / "walked", STEPS, WORKERS, CUTS, owned=False)
    for worker, (source, evaluated, retained, owned, total, reason) in reports.items():
        assert (source, evaluated, retained, total) == ("whole-grid-iterator", whole, whole, whole), f"worker {worker} reports {reports[worker]}"
        assert 0 < owned < whole and f"{SWITCH}=1" in reason, f"worker {worker}: {reason}"
    # every worker evaluates its own tile's cells: tile k on worker k, last axis fastest
    local, reports = _launched(tmp_path / "owned", STEPS, WORKERS, CUTS, owned=True)
    evaluated = _owned(reports)
    assert evaluated == {0: 17 * 25, 1: 17 * 11, 2: 27 * 25, 3: 27 * 11} and sum(evaluated.values()) == whole, f"four gpu workers evaluated {evaluated}"
    # the state varies from cell to cell along both axes: a tile seeded from another tile's
    # indices holds other values
    initial_walked, initial_owned = _files(tmp_path / "walked")[0], _files(tmp_path / "owned")[0]
    with h5py.File(initial_walked, "r") as f:
        momentum = next(data for name, data in _interior(f).items() if name.endswith("m1"))
    assert momentum.size == whole and len({float(value) for value in momentum.ravel()}) > whole // 2, "the reference perturbation repeats across cells"
    _same_state(initial_owned, initial_walked, "the initial state of four gpu workers evaluating their own cells")
    _same_state(local.final, walked.final, "four gpu workers evaluating their own cells")
    # stopped partway and resumed on two gpus under another cut: each resumed worker evaluates
    # its own cells alone and the checkpoint supplies the state
    partial, _ = _launched(tmp_path / "partial", STEPS // 2, WORKERS, CUTS, owned=True)
    resumed, reports = _launched(tmp_path / "resumed", STEPS, 2, [[30], []], owned=True, checkpoint=partial.final)
    assert _owned(reports) == {0: 30 * RESOLUTION[1], 1: 14 * RESOLUTION[1]}
    _same_state(resumed.final, walked.final, "two gpu workers resumed from four under another cut")
