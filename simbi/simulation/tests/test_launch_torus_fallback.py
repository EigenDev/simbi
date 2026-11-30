# =============================================================================
# test_launch_torus_fallback.py
#
# the magnetized fishbone-moncrief torus on the excised cartesian kerr-schild
# box past the point where its timestep falls and the first-order fallback
# acts. to t = 0.8 the 24^3 torus takes nine steps near dt = 0.1 and no cell
# falls back; from there the source rate of a cold cell holds the timestep
# under 1e-3 and the fallback replaces the fluxes of several cells a step.
# three workers hold six uneven tiles cut at x = 9 and z = 5, 12; the control
# is the one grid.
# - the one grid reports first-order fallback cell-steps and ends on a
#   mean step under a fiftieth of its opening one: the run is in the regime
# - the launch takes the same count of steps and rejects none
# - every file of the launch, the opening state, the scheduled ones and the
#   end state, equals the one grid's in its conserved fields, its saved
#   primitives, its magnetic faces, its iteration and its time, bit for bit
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_torus_fallback.py
# =============================================================================
import re
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import THREE, TORUS, _go

pytestmark = [pytest.mark.simulation, ph.cpu_only]

END = "1.3"
FELL_BACK = re.compile(r"FOFC total: (\d+) first-order fallback cell-steps, (\d+) freezes")
CLOSED = re.compile(r"SIMBI launch: worker=(\d+)/3 steps=(\d+) rejections=(\d+)")


def _files(out: Path) -> list[Path]:
    return [_only(out, "*000_000*.h5"), *_scheduled(out), _only(out, "*final*.h5")]


def test_three_workers_follow_the_one_grid_through_the_first_order_fallback(tmp_path: Path) -> None:
    script, three = tmp_path / "torus.py", tmp_path / "three.toml"
    script.write_text(TORUS)
    three.write_text(THREE)

    one = _go("run", script, tmp_path / "one", "--end-time", END)
    told = FELL_BACK.findall(one.stdout + one.stderr)
    assert len(told) == 1, (one.stdout + one.stderr)[-3000:]
    fallbacks, freezes = int(told[0][0]), int(told[0][1])
    assert fallbacks > 1000 and freezes == 0, f"{fallbacks} fallback cell-steps and {freezes} freezes on the one grid: the run stays short of the regime"

    control = _files(tmp_path / "one")
    clocks = [_clock(p) for p in control]
    assert len(control) >= 4 and all(a[0] < b[0] for a, b in zip(clocks, clocks[1:])), clocks
    steps, time = clocks[-1]
    before, at = clocks[-2]
    # the opening steps are near 0.1; the last scheduled interval runs at the fallen timestep
    opening, late = clocks[1][1] / clocks[1][0], (time - at) / (steps - before)
    assert time == float(END) and late < opening / 50, f"a mean step of {late} after {opening}: {clocks}"

    launched = _go("launch", script, tmp_path / "three", "--layout", str(three), "--end-time", END)
    closed = CLOSED.findall(launched.stdout + launched.stderr)
    assert sorted(closed) == [(str(worker), str(steps), "0") for worker in range(3)], f"{closed} against {steps} steps of the one grid"

    written = _files(tmp_path / "three")
    assert [p.name for p in written] == [p.name for p in control], f"{[p.name for p in written]} against {[p.name for p in control]}"
    for got, want in zip(written, control):
        _same(got, want, f"{got.name} of three workers against the one grid, {fallbacks} fallback cell-steps in the run")
    print(f"TORUS FALLBACK: {steps} steps to t = {time}, {fallbacks} fallback cell-steps, files at {clocks}")
