# =============================================================================
# test_coupled_launch.py
#
# compare periodic RMHD across launch ownership changes and resident restarts.
# usage: python -m pytest -m simulation simbi/simulation/tests/test_coupled_launch.py
# =============================================================================
import os

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_coupled_rk3 import CARRY, PATCH, STEP, _arrays, _run
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401

pytestmark = pytest.mark.simulation

FLOW = """
from typing import Annotated
from simbi import ProblemParam
from simbi.types import BoundaryCondition
from simbi.simulation.tests.test_coupled_rk3 import PeriodicFlow, STEP


class Wave(PeriodicFlow):
    resolution: Annotated[tuple[int, int], ProblemParam((16, 16), description="cells")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0., 1.)] * 2, description="box")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.PERIODIC], description="edges")]
    timestepping: Annotated[str, ProblemParam("rk3", description="integrator")]
    coupled_rk3: Annotated[bool, ProblemParam(True, description="predictor")]
    max_dt: Annotated[float, ProblemParam(STEP, description="step size")]
    end_time: Annotated[float, ProblemParam(3 * STEP, description="target")]
    checkpoint_interval: Annotated[float, ProblemParam(1., description="cadence")]
"""


def _problem(directory, refinement=None):
    script = directory / "wave.py"
    source = FLOW
    if refinement:
        source += f"""
    refinement_enabled: Annotated[bool, ProblemParam(True, description="refine")]
    refinement_max_levels: Annotated[int, ProblemParam({refinement['refinement_max_levels']}, description="levels")]
    refinement_regions: Annotated[list[list[float]], ProblemParam({refinement['refinement_regions']}, description="patch")]
    refinement_ratios: Annotated[list[int], ProblemParam({refinement['refinement_ratios']}, description="ratios")]
"""
    script.write_text(source)
    return script


def _compare(reference, result, steps, child_levels):
    with h5py.File(reference) as full, h5py.File(result) as run:
        meta = run["metadata"].attrs
        assert meta["coupled_rk3"] and meta["coupled_predicted"] == steps
        assert meta["coupled_corrected"] == meta["coupled_ordinary"] == meta["coupled_retries"] == 0
        levels = {key for key in run if key.startswith("level_")}
        assert levels == {f"level_{ll}" for ll in range(1 + child_levels)}
        for ll in range(1 + child_levels):
            level = run[f"level_{ll}"]
            assert level.attrs["time"] == 3 * STEP
            assert level.attrs["iteration"] == 3 * (2**ll)
            assert np.any(level[CARRY][...])
        expected, actual = _arrays(full), _arrays(run)
        assert actual.keys() == expected.keys() and expected
        for name, values in expected.items():
            assert values.shape == actual[name].shape and values.dtype == actual[name].dtype, name
            assert np.isfinite(values).all(), name
            assert values.tobytes() == actual[name].tobytes(), name


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_workers_resume_across_a_new_cut_and_on_a_resident_grid(tmp_path, precision, refined):
    script = _problem(tmp_path, PATCH if refined else None)
    settings = dict(field_precision=precision, **(PATCH if refined else {}))
    reference = _run(tmp_path / "reference", **settings)
    start = ph.launch(script, tmp_path / "start", 2, cuts=[[], [8]], timeout=120,
                      args=["--field-precision", precision, "--max-steps", "1"])
    assert start.exits == {0: 0, 1: 0}
    assert start.reports() == {0: (1, 0), 1: (1, 0)}
    with h5py.File(start.final) as first:
        assert first["level_0"].attrs["iteration"] == 1
        assert first["metadata"].attrs["coupled_predicted"] == 1
    finish = ph.launch(script, tmp_path / "finish", 2, cuts=[[8], []], owner=[1, 0],
                       args=["--checkpoint", str(start.final), "--max-steps", "5"], timeout=120)
    assert finish.exits == start.exits
    assert finish.reports() == {0: (2, 0), 1: (2, 0)}
    _compare(reference, finish.final, 2, int(refined))
    resident = _run(tmp_path / "resident", checkpoint_file=start.final, **settings)
    _compare(reference, resident, 2, int(refined))


@pytest.mark.parametrize("writers", ["coordinator", "owners"])
def test_multiple_tiles_restart_from_one_grid_and_write_every_clock(tmp_path, writers):
    first = _run(tmp_path / "first", cap=1, checkpoint_interval=STEP)
    full = _run(tmp_path / "full", checkpoint_interval=STEP)
    workers = ph.launch(
        _problem(tmp_path), tmp_path / "multi", 2, cuts=[[5, 11], []],
        owner=[0, 1, 0], args=["--checkpoint", str(first), "--max-steps", "5"],
        env=dict(os.environ, SIMBI_CHECKPOINT_WRITERS=writers), timeout=120,
    )
    assert workers.reports() == {0: (2, 0), 1: (2, 0)}
    for worker in range(2):
        marker = f"worker={worker}/2 checkpoint_writers=owners"
        assert (marker in workers.stderr) == (writers == "owners")
    clocks = set()
    for path in workers.files.values():
        with h5py.File(path) as check:
            clocks.add(check["level_0"].attrs["time"])
    assert 2 * STEP in clocks and 3 * STEP in clocks
    _compare(full, workers.final, 2, 0)


def test_one_workers_invalid_fine_history_refuses_the_collective_restart(tmp_path):
    first = _run(tmp_path / "first", cap=1, **PATCH)
    with h5py.File(first, "r+") as checkpoint:
        data = checkpoint["level_1"][CARRY]
        assert data.shape == (16, 16, 6) and np.isfinite(data[...]).all()
        data[-1, -1, -1] = np.nan
    failed = ph.launch(
        _problem(tmp_path, PATCH), tmp_path / "bad", 2, cuts=[[8], []],
        args=["--checkpoint", str(first), "--max-steps", "5"], timeout=120, expect_ok=False,
    )
    assert failed.returncode and set(failed.exits) == {0, 1} and all(failed.exits.values())
    assert failed.out == tmp_path / "bad"
    error = " ".join(failed.stderr.split())
    assert "nonfinite RK3 carry" in error and "level_1" in error and "panicked" not in error
    if ph.PLACEMENT == "scheduler" and not ph.SRUN:
        assert "peer refused coupled checkpoint" in error
    assert not list(failed.out.rglob("*.h5"))


def test_coordinator_without_a_child_publishes_the_fine_clocks(tmp_path):
    patch = dict(PATCH, refinement_regions=[[0.375, 0.75, 0.25, 0.75]])
    reference = _run(tmp_path / "full", **patch)
    workers = ph.launch(
        _problem(tmp_path, patch), tmp_path / "workers", 2, cuts=[[4], []],
        args=["--max-steps", "5"], timeout=120,
    )
    assert workers.reports() == {0: (3, 0), 1: (3, 0)}
    _compare(reference, workers.final, 3, 1)


@pytest.mark.parametrize("entry", ["resident", "workers"])
def test_nested_restart_subcycles_both_interfaces_across_the_cut(tmp_path, entry):
    settings = dict(
        refinement_enabled=True,
        refinement_max_levels=3,
        refinement_regions=[[0.25, 0.75] * 2, [0.375, 0.625] * 2],
        refinement_ratios=[2, 2],
    )
    reference = _run(tmp_path / "full", **settings)
    script = _problem(tmp_path, settings)
    if entry == "resident":
        first = _run(tmp_path / "first", cap=1, **settings)
    else:
        launch = ph.launch(
            script, tmp_path / "initial", 2, cuts=[[8], []],
            args=["--max-steps", "1"], timeout=120,
        )
        assert launch.reports() == {0: (1, 0), 1: (1, 0)}
        first = launch.final
        with h5py.File(first) as check:
            assert check["level_2"].attrs["iteration"] == 4
            assert check["metadata"].attrs["coupled_predicted"] == 1
    workers = ph.launch(
        script, tmp_path / "workers", 2, cuts=[[], [8]],
        args=["--checkpoint", str(first), "--max-steps", "5"], timeout=120,
    )
    assert workers.reports() == {0: (2, 0), 1: (2, 0)}
    _compare(reference, workers.final, 2, 2)


def test_a_patch_on_the_cut_requires_a_deeper_prolongation_halo(tmp_path):
    failed = ph.launch(
        _problem(tmp_path, PATCH), tmp_path / "short", 2, cuts=[[4], []],
        args=["--max-steps", "5"], timeout=120, expect_ok=False,
    )
    assert failed.returncode and "prolongation stencil reaches" in " ".join(failed.stderr.split())
    assert failed.out == tmp_path / "short"
    if ph.PLACEMENT == "scheduler" and not ph.SRUN:
        assert failed.exits == {0: 1, 1: 1}
        assert " ".join(failed.stderr.split()).count("prolongation stencil reaches") == 2
    assert "panicked" not in failed.stderr and not list(failed.out.rglob("*.h5"))


def test_a_flat_launch_refuses_a_nested_checkpoint(tmp_path):
    first = _run(tmp_path / "first", cap=1, **PATCH)
    failed = ph.launch(
        _problem(tmp_path), tmp_path / "flat", 2, cuts=[[8], []],
        args=["--checkpoint", str(first), "--max-steps", "5"], timeout=120, expect_ok=False,
    )
    assert failed.returncode and "incompatible refinement depth" in " ".join(failed.stderr.split())
    assert failed.out == tmp_path / "flat"
    assert "panicked" not in failed.stderr and not list(failed.out.rglob("*.h5"))
