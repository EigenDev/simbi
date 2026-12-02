# =============================================================================
# test_launch_initial_state_rhd_shell.py
#
# the initial state of a launched special-relativistic gas on the flat
# spherical (r, theta) plane: the shipped latitude-shaded pulse on a
# log-radial shell of 64 by 64 cells, whose config states its gas cell by
# cell.
# - three workers of six uneven tiles, one cut inside a worker, evaluate the
#   cells of their own tiles, leave the whole-grid factory uncalled, and
#   publish the opening checkpoint, the scheduled checkpoints and the end
#   state of one grid, bit for bit, the stored halo included
# - the one grid's first scheduled checkpoint resumed on two workers under
#   other cuts evaluates one row a worker and ends on the same bits
# - the same pulse with its cell function withheld is seeded by every worker
#   from the whole grid's iterator, to the same bits
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_state_rhd_shell.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_field_curved import FACTORY, STATE

pytestmark = [pytest.mark.simulation, ph.cpu_only]

NR, NT = 64, 64
END_TIME, INTERVAL = "0.3", "0.11"
# six uneven tiles, 20, 21 and 23 cells along r by 27 and 37 along theta, numbered with the
# last cut axis fastest: worker 0 holds the inner slab, and the other four tiles alternate
CUTS = [[20, 41], [27]]
OWNER = [0, 0, 1, 2, 2, 1]
OWNED = {0: 20 * 64, 1: 21 * 27 + 23 * 37, 2: 21 * 37 + 23 * 27}
OTHER_CUTS = [[33], [40]]
PULSE = '''
import os

from simbi_configs.examples.srhd.rhd_spherical_pulse import RhdSphericalPulse


class Pulse(RhdSphericalPulse):
    def initial_primitive_cell(self):
        # the pulse stated by its whole-grid iterator alone
        return None if os.environ.get("PULSE_ITERATOR") == "1" else super().initial_primitive_cell()
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("rhd-shell") / "pulse.py"
    path.write_text(PULSE)
    return path


def _go(kind: str, script: Path, out: Path, *flags: str, iterator: bool = False) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    if iterator:
        env["PULSE_ITERATOR"] = "1"
    command = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _same(got: Path, want: Path, label: str) -> None:
    """every field dataset, its stored halo included, and the clock, bit for bit"""
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and {"conserved/den", "conserved/m1", "conserved/m2", "conserved/nrg"} <= set(a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _reports(done: subprocess.CompletedProcess) -> dict[int, tuple[str, int, int, int, int, str]]:
    """each worker's (source, rows evaluated, rows retained, own cells, grid cells, reason)"""
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total), reason) for worker, source, evaluated, retained, owned, total, reason in STATE.findall(done.stdout + done.stderr)}


def test_three_workers_seed_the_relativistic_shell_from_their_own_cells(tmp_path: Path, script: Path) -> None:
    whole = tmp_path / "whole"
    _go("run", script, whole)
    opening, marks, final = _only(whole, "*000_000*.h5"), _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"
    pulse = _fields(opening)["conserved/den"]
    assert float(pulse.max()) > 1.05 * float(pulse.min()), "the shell opens without its pulse"
    assert not np.array_equal(_fields(final)["conserved/den"], pulse), "the run left the opening state as it was"
    layout = ph.write_layout(tmp_path / "three.toml", 3, cuts=CUTS, owner=OWNER)
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout))
    total = NR * NT
    assert sum(OWNED.values()) == total
    reports = _reports(done)
    assert {worker: report[:5] for worker, report in reports.items()} == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in OWNED.items()}, f"the workers' seed reports {reports}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], "a worker that evaluated its own cells called the whole-grid generator"
    launched = tmp_path / "launched"
    _same(_only(launched, "*000_000*.h5"), opening, "the opening state of three workers against one grid")
    handed = _scheduled(launched)
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the workers' checkpoint {got.name} against one grid's")
    _same(_only(launched, "*final*.h5"), final, "three workers of six uneven tiles against one grid")
    # one grid's checkpoint resumed on two workers under other cuts
    other = ph.write_layout(tmp_path / "two.toml", 2, cuts=OTHER_CUTS, owner=[0, 1, 1, 0])
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(other), "--checkpoint", str(marks[0]))
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(2)}, f"the resumed workers' seed reports {_reports(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], "a resumed worker called the whole-grid generator"
    resumed = tmp_path / "resumed"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed workers' checkpoint against one grid's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "one grid's checkpoint resumed on two workers under other cuts")
    # the config with its cell function withheld: every worker walks the whole grid's iterator
    walked = _go("launch", script, tmp_path / "iterator", "--layout", str(layout), iterator=True)
    reports = _reports(walked)
    assert {worker: report[:5] for worker, report in reports.items()} == {worker: ("whole-grid-iterator", total, total, cells, total) for worker, cells in OWNED.items()}, f"the iterator workers' seed reports {reports}"
    assert all("iterator over the whole grid" in report[5] for report in reports.values()), reports
    assert sorted(int(worker) for worker in FACTORY.findall(walked.stdout + walked.stderr)) == [0, 1, 2], "a worker of the iterator config left the whole-grid generator uncalled"
    _same(_only(tmp_path / "iterator", "*final*.h5"), final, "three workers seeded from the whole grid's iterator against one grid")
