# =============================================================================
# test_one_grid_isothermal_restart.py
#
# the rows one grid reads of an isothermal gas under one sound speed before a
# checkpoint replaces them: the shipped isothermal kelvin-helmholtz example
# through `simbi run`, a 96 x 80 periodic cartesian plane whose density and
# velocities vary from cell to cell.
# - started fresh, the grid walks the iterator's 7,680 rows
# - resumed from its first scheduled checkpoint, the grid reads one row of the
#   iterator, for the row contract, and publishes the uninterrupted run's next
#   scheduled and final checkpoints: step, clock, the conserved state and the
#   saved primitives with their stored halo, and the stored squared sound
#   speed
# - the checkpoint's state differs from the iterator's first row in every
#   field the row states, so a grid left holding that row fails the comparison
#
# run: pytest -m simulation simbi/simulation/tests/test_one_grid_isothermal_restart.py
# =============================================================================
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only, _scheduled

pytestmark = [pytest.mark.simulation, ph.cpu_only, ph.local_only]

NX, NY = 96, 80
# about thirty steps, with scheduled checkpoints near steps 12 and 24
END_TIME, INTERVAL = "0.1", "0.04"
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) .* regime=(\S+) .* seed=(\S+) rows=(\d+)")
WALKED = re.compile(r"ISOTHERMAL python: gas_rows=(\d+)")
# the shipped example, counting the rows the interpreter yields
COUNTED = '''
import atexit
import sys
from pathlib import Path
from typing import Annotated

from simbi import ProblemParam
from simbi_configs.examples.isothermal.isothermal_kh import IsothermalKelvinHelmholtz

YIELDED = [0]
atexit.register(lambda: sys.stderr.write(f"ISOTHERMAL python: gas_rows={YIELDED[0]}\\n"))


class Counted(IsothermalKelvinHelmholtz):
    data_directory: Annotated[Path, ProblemParam(Path("data"), cli=True, checkpoint_safe=True, description="output data directory")]
    checkpoint_interval: Annotated[float, ProblemParam(0.1, cli=True, checkpoint_safe=True, description="checkpoint interval")]

    def initial_primitive_state(self):
        rows = super().initial_primitive_state()

        def counted():
            for row in rows():
                YIELDED[0] += 1
                yield row

        return counted
'''


def _go(script: Path, out: Path, *flags: str) -> dict[str, object]:
    """the script through `simbi run` on one grid; the rows the run read and the interpreter yielded"""
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    command = [sys.executable, "-m", "simbi.cli", "run", str(script), "--resolution", f"{NX},{NY}", "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"run {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    said = done.stdout + done.stderr
    (plan,) = PLAN.findall(said)
    (walked,) = WALKED.findall(said)
    assert (plan[0], int(plan[1]), plan[2]) == ("single-grid", 1, "isothermal"), f"the run marched as {plan}"
    return {"rows_read": int(plan[4]), "rows_yielded": int(walked)}


def _state(path: Path) -> dict[str, np.ndarray]:
    """the conserved state, the saved primitives and the stored squared sound speed, halo included"""
    out = _fields(path)
    with h5py.File(path, "r") as f:
        out["iso_cs2"] = f["level_0/iso_cs2"][()]
    return out


def _same(got: Path, want: Path, label: str) -> None:
    """the conserved state, the saved primitives and the squared sound speed, their stored halo included, and the clock, bit for bit"""
    a, b = _state(got), _state(want)
    assert sorted(a) == sorted(b) and {"conserved/den", "conserved/m1", "conserved/m2", "iso_cs2"} <= set(a) and sum("/primitives/" in name for name in a) == 3, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def test_a_resumed_isothermal_grid_reads_one_row_and_continues_the_uninterrupted_run(tmp_path: Path) -> None:
    script = tmp_path / "counted.py"
    script.write_text(COUNTED)
    total = NX * NY

    # the fresh start walks the whole grid's rows
    whole = tmp_path / "whole"
    counts = _go(script, whole)
    assert counts == {"rows_read": total, "rows_yielded": total}, f"the fresh grid's rows {counts}"
    marks, final = _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"

    # the checkpoint holds a state apart from the iterator's first row in every field the row
    # states, and the run moves it on before the next checkpoint
    kept, later = _fields(marks[0]), _fields(marks[1])
    for name in ("rho", "v1", "v2"):
        (path,) = [key for key in kept if key.endswith(f"/primitives/{name}")]
        assert np.unique(kept[path]).size > 2, f"the checkpoint's {name} is one row repeated"
        assert kept[path].tobytes() != later[path].tobytes(), f"{name} stood still between the checkpoints"

    # the first scheduled checkpoint resumed on one grid: one iterator row, for the row contract
    resumed = tmp_path / "resumed"
    counts = _go(script, resumed, "--checkpoint", str(marks[0]))
    assert counts == {"rows_read": 1, "rows_yielded": 1}, f"the resumed grid's rows {counts}"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed grid's checkpoint against the uninterrupted run's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "the resumed grid against the uninterrupted run")
