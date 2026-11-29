# =============================================================================
# test_launch_refusal_before_seed.py
#
# a launch its scope refuses ends before any worker asks the config for a row
# of the initial state. each worker of a refused launch exits failing on the
# refusal's name with the config's cell, face and reduction functions
# uncalled, no seed report printed and no checkpoint written:
# - the magnetized fishbone-moncrief torus on the excised cartesian
#   kerr-schild box, two workers of one tile each, asked for single-precision
#   fields, which the horizon excision holds to double precision
# - a relativistic gas on a flat line, two workers, asked for single-precision
#   fields, which that gas carries on the flat plane alone. its config states
#   the initial state as an iterator over the whole grid, whose first row the
#   frontend pulls to check the row's shape before the backend starts: each
#   refused worker walks that one row of the 64
# the premise of each: the same launch in double precision runs, and its
# workers' counters show the config evaluated.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_refusal_before_seed.py
# =============================================================================
import re
import subprocess
import sys
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import EXCISED, FACTORY, FIELD, HALVES, REDUCED, STATE, TORUS, _calls, _go

pytestmark = [pytest.mark.simulation, ph.cpu_only]

NX = 64
ROWS = re.compile(r"LINE ROWS: worker=(\d+) rows=(\d+)")
HALF_LINE = f"[execution]\nworkers = 2\n\n[partition]\ncuts = [[{NX // 2}]]\n"

# a relativistic gas at rest pressure across a density step on a flat line. every worker counts
# the rows its whole-grid iterator yields and reports the count as it exits
LINE = f'''
import atexit
import sys
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver

NX = {NX}
WORKER = sys.argv[sys.argv.index("--worker") + 1] if "--worker" in sys.argv else None
ROWS = [0]
if WORKER is not None:
    atexit.register(lambda: print(f"LINE ROWS: worker={{WORKER}} rows={{ROWS[0]}}", file=sys.stderr, flush=True))


class Line(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]
    resolution: Annotated[tuple[int, int, int], ProblemParam((NX, 1, 1), description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0)], description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.RHD, description="physics regime")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLC, description="numerical solver")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.OUTFLOW], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(0.05, cli=True, checkpoint_safe=True, description="end time")]

    def initial_primitive_state(self):
        def gas_state():
            for ii in range(NX):
                ROWS[0] += 1
                yield (1.0 if ii < NX // 2 else 0.5, 0.1, 1.0)

        return gas_state
'''


def _said(done: subprocess.CompletedProcess) -> str:
    """the output of a launch as one line of words, the frames of its traceback removed"""
    return " ".join((done.stdout + done.stderr).replace("│", " ").split())


def _unseeded(done: subprocess.CompletedProcess, out: Path, named: str, factory: list[str]) -> str:
    """the launch failed on `named`, printed no seed report and wrote no checkpoint; the workers
    in `factory` called the config's whole-grid factory"""
    text = done.stdout + done.stderr
    assert done.returncode != 0 and named in _said(done), _said(done)[-2500:]
    reports = {kind: pattern.findall(text) for kind, pattern in (("state", STATE), ("field", FIELD), ("reductions", REDUCED), ("excision", EXCISED))}
    assert not any(reports.values()), f"a refused launch reports its seed: {reports}"
    assert sorted(FACTORY.findall(text)) == factory, f"the whole-grid factory was called by workers {sorted(FACTORY.findall(text))}"
    assert not out.exists() or not list(out.glob("*.h5")), f"a refused launch wrote {sorted(p.name for p in out.glob('*.h5'))}"
    return text


def test_a_torus_launch_refused_for_its_precision_asks_the_config_for_nothing(tmp_path: Path) -> None:
    script, layout = tmp_path / "torus.py", tmp_path / "x.toml"
    script.write_text(TORUS)
    layout.write_text(HALVES(0))
    # the premise: the launch runs in double precision, and the counters see every worker
    # reduce, take the state, and evaluate cells and faces
    done = _go("launch", script, tmp_path / "double", "--layout", str(layout), "--explain-plan")
    ran = _calls(done.stdout + done.stderr)
    assert sorted(ran) == [0, 1] and all(count > 0 for counts in ran.values() for count in counts), f"the double-precision workers called the config {ran}"
    done = _go("launch", script, tmp_path / "single", "--layout", str(layout), "--explain-plan", "--field-precision", "f32", check=False)
    text = _unseeded(done, tmp_path / "single", "field_precision = f32 with a horizon excision", [])
    print(f"TORUS REFUSED: config calls {_calls(text)} against {ran} in double precision")
    assert _calls(text) == {0: (0, 0, 0, 0), 1: (0, 0, 0, 0)}, f"the refused workers called the config {_calls(text)}"


def test_a_relativistic_line_refused_for_its_precision_asks_the_config_for_nothing(tmp_path: Path) -> None:
    script, layout = tmp_path / "line.py", tmp_path / "line.toml"
    script.write_text(LINE)
    layout.write_text(HALF_LINE)

    def launched(out: Path, *flags: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-m", "simbi.cli", "launch", str(script), "--data-directory", str(out), "--layout", str(layout), "--explain-plan", *flags]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=ph.environment())

    rows = lambda text: {int(worker): int(count) for worker, count in ROWS.findall(text)}
    # the premise: the line runs in double precision, each worker walking the whole grid's rows
    done = launched(tmp_path / "double")
    assert done.returncode == 0, _said(done)[-2500:]
    assert rows(done.stdout + done.stderr) == {0: NX, 1: NX}, f"the double-precision workers walked {rows(done.stdout + done.stderr)} rows"
    done = launched(tmp_path / "single", "--field-precision", "f32")
    text = _unseeded(done, tmp_path / "single", "field_precision = f32 with the rhd regime on the minkowski spacetime in 1 dimensions", ["0", "1"])
    print(f"LINE REFUSED: rows walked {rows(text)} against {NX} per worker in double precision")
    # the one row is the frontend's check of the row's shape, pulled before the backend starts
    assert rows(text) == {0: 1, 1: 1}, f"the refused workers walked {rows(text)} rows of the config"
