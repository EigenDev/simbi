# =============================================================================
# test_launch_max_steps_resume.py
#
# `max_steps` on a resumed launch: the cap is the absolute root iteration, as
# on one grid and on host tiles. the shipped kelvin-helmholtz example on 64
# cells a side is launched on two workers to iteration two.
# - resumed on three uneven workers at the cap, the launch takes no step and
#   publishes the state the checkpoint holds, the stored halo included
# - resumed with the cap one higher it takes one step and publishes the state
#   one grid reaches resuming the same checkpoint under the same cap
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_max_steps_resume.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

SCRIPT = "simbi_configs/examples/newtonian/kh.py"


def _launch(out: Path, steps: int, *flags: str) -> Path:
    command = [sys.executable, "-m", "simbi.cli", "launch", SCRIPT, "--resolution", "64,64", "--data-directory", str(out), "--max-steps", str(steps), "--checkpoint-interval", "1e9", *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=ph.environment())
    assert done.returncode == 0, f"launch {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return _only(out, "*final*.h5")


def _same(got: Path, want: Path, label: str) -> None:
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and "conserved/den" in a, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].shape == b[name].shape and a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def test_a_launch_resumed_at_its_step_cap_takes_no_step(tmp_path: Path) -> None:
    two = ph.write_layout(tmp_path / "two.toml", 2, shape=(2, 1))
    three = ph.write_layout(tmp_path / "three.toml", 3, cuts=[[20, 41], []])
    first = _launch(tmp_path / "first", 2, "--layout", str(two))
    assert _clock(first)[0] == 2 and _clock(first)[1] > 0.0, f"the first launch stopped at {_clock(first)}"
    at_cap = _launch(tmp_path / "at_cap", 2, "--layout", str(three), "--checkpoint", str(first))
    _same(at_cap, first, "a launch resumed at its cap")
    past = _launch(tmp_path / "past", 3, "--layout", str(three), "--checkpoint", str(first))
    assert _clock(past)[0] == 3, f"resumed with cap three, the launch stopped at {_clock(past)}"
    # one grid resuming the same checkpoint under the same cap, in a fresh interpreter
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        "from simbi_configs.examples.newtonian.kh import KelvinHelmholtz\n"
        "runner.run(KelvinHelmholtz(resolution=(64, 64), checkpoint_interval=1e9, data_directory=sys.argv[1], checkpoint_file=sys.argv[3]), compute_mode=sys.argv[2], max_steps=3)\n"
    )
    ph.python(ph.snippet_args(snippet, str(tmp_path / "whole"), ph.BACKEND, str(first)), "one grid resumed to step three")
    whole = _only(tmp_path / "whole", "*final*.h5")
    _same(past, whole, "a launch resumed one step below its cap against one grid resuming the same checkpoint")
    assert _fields(past)["conserved/den"].tobytes() != _fields(first)["conserved/den"].tobytes(), "the step past the checkpoint left the density as it was"
