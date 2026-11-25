# =============================================================================
# test_resume_opening_checkpoint.py
#
# a run publishes the state it starts from once, as the opening checkpoint of
# a fresh start. a run resumed from that opening checkpoint, the file of index
# zero at the start time, follows the rule of a resume from any other file: it
# publishes no opening checkpoint and writes its first file at the next
# scheduled time. on the 8-cell schwarzschild box of the field-precision
# gates, for one grid, two in-process tiles and two launched workers, in
# double and in single precision:
# - resumed into a new directory, the run writes the scheduled checkpoints and
#   the end state of the uninterrupted run, bit for bit, and no file of the
#   opening index
# - resumed beside its input, the directory holding the opening checkpoint
#   alone, the input file keeps its bytes and its modification time, and the
#   scheduled checkpoints and the end state appear beside it, bit for bit
#
# run: pytest -m simulation simbi/simulation/tests/test_resume_opening_checkpoint.py
# =============================================================================
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision import CURVED
from simbi.simulation.tests.test_field_precision_launch import FLAGS, _clock, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

END_TIME, INTERVAL = "0.2", "0.07"
TWO = "[execution]\nworkers = 2\n\n[partition]\ncuts = [[3], [], []]\n\n[checkpoint]\nstaging_mb = 1\n"
# the driver of each arm: the command, its flags, and its environment beyond the session's
DRIVERS = {
    "grid": ("run", (), {}),
    "tiles": ("run", (), {"CURVED_TILES": "2", "CURVED_CUTS": json.dumps([[3], [], []]), "SYMBI_GPU_OVERSUBSCRIBE": "1"}),
    "workers": ("launch", ("--layout", "{layout}"), {}),
}


def _go(script: Path, out: Path, driver: str, precision: str, layout: Path, *more: str) -> None:
    kind, flags, extra = DRIVERS[driver]
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL]
    cmd += [flag.format(layout=layout) for flag in flags] + list(FLAGS[precision]) + list(more)
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env={**ph.environment(), **extra})
    assert done.returncode == 0, f"{driver} {precision} {' '.join(more)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"


def _identity(path: Path) -> tuple[str, int]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


@pytest.mark.parametrize("precision", ["f64", "f32"])
@pytest.mark.parametrize("driver", list(DRIVERS))
def test_a_run_resumed_from_its_opening_checkpoint_publishes_no_opening_checkpoint(tmp_path: Path, driver: str, precision: str) -> None:
    script, layout = tmp_path / "box.py", tmp_path / "two.toml"
    script.write_text(CURVED)
    layout.write_text(TWO)
    # the uninterrupted run: its opening checkpoint, two scheduled ones and its end state
    _go(script, tmp_path / "whole", driver, precision, layout)
    opening, marks, final = _only(tmp_path / "whole", "*000_000*.h5"), _scheduled(tmp_path / "whole"), _only(tmp_path / "whole", "*final*.h5")
    assert _clock(opening) == (0, 0.0) and len(marks) == 2 and 0 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"the run wrote {[(p.name, _clock(p)) for p in (opening, *marks, final)]}"

    def continued(out: Path) -> None:
        got = _scheduled(out)
        assert [p.name for p in got] == [p.name for p in marks], f"the resumed run scheduled {[p.name for p in got]}; the uninterrupted one {[p.name for p in marks]}"
        for mine, theirs in zip(got, marks):
            _same(mine, theirs, f"{driver} {precision}: a scheduled checkpoint of the resumed run")
        _same(_only(out, "*final*.h5"), final, f"{driver} {precision}: the end state of the resumed run")

    # into a new directory: no file of the opening index
    _go(script, tmp_path / "apart", driver, precision, layout, "--checkpoint", str(opening))
    assert not sorted((tmp_path / "apart").glob("*000_000*.h5")), f"the resumed run published {sorted(p.name for p in (tmp_path / 'apart').glob('*.h5'))}"
    continued(tmp_path / "apart")
    # beside its input: the input keeps its bytes and its modification time
    beside = tmp_path / "beside"
    beside.mkdir()
    held = Path(shutil.copy2(opening, beside / opening.name))
    before = _identity(held)
    _go(script, beside, driver, precision, layout, "--checkpoint", str(held))
    assert _identity(held) == before, "the resumed run rewrote the checkpoint it resumed from"
    assert sorted(p.name for p in beside.glob("*000_000*.h5")) == [held.name]
    continued(beside)
