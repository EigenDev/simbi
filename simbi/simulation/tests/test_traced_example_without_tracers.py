# =============================================================================
# test_traced_example_without_tracers.py
#
# the shipped traced kelvin-helmholtz example asked for zero tracers through
# `simbi run`, and the rule that a declared cohort belongs to a population:
# - `--tracers 0` marches the gas to the end time and publishes checkpoints
#   that hold the gas and no tracer population
# - the same example with its default count publishes a population, so the
#   zero-tracer run is the one that drops it
# - a config that declares a cohort for zero tracers is refused by name before
#   any output
#
# run: pytest -m simulation simbi/simulation/tests/test_traced_example_without_tracers.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only

pytestmark = [pytest.mark.simulation, ph.cpu_only, ph.local_only]

EXAMPLE = Path(__file__).resolve().parents[3] / "simbi_configs" / "examples" / "newtonian" / "traced_kh.py"
GROUP = "continuous_tracers"
END_TIME = "0.002"
# the example's gas with a cohort declared for zero tracers
COHORT_ALONE = '''
from simbi_configs.examples.newtonian.traced_kh import TracedKelvinHelmholtz


class CohortAlone(TracedKelvinHelmholtz):
    def tracer_cohort(self):
        return self._layer_cohort()
'''


def _run(script: Path, out: Path, *flags: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--end-time", END_TIME, *flags]
    return subprocess.run(command, capture_output=True, text=True, timeout=900, env=ph.environment())


def test_the_traced_example_with_zero_tracers_marches_the_gas_alone(tmp_path: Path) -> None:
    bare = _run(EXAMPLE, tmp_path / "bare", "--tracers", "0")
    assert bare.returncode == 0, f"the example with zero tracers failed:\n{bare.stdout[-1500:]}\n{bare.stderr[-4000:]}"
    final = _only(tmp_path / "bare", "*final*.h5")
    step, time = _clock(final)
    assert step > 2 and time >= float(END_TIME), f"the run stopped at step {step}, time {time}"
    with h5py.File(final, "r") as f:
        assert GROUP not in f, "the run with zero tracers published a population"
        rho = f["level_0/partition_0/hydro/primitives/rho"][()]
    assert np.isfinite(rho).all() and 0.9 < rho.min() < 1.1 and 1.9 < rho.max() < 2.1, f"the gas of the run with zero tracers spans {rho.min()} to {rho.max()}"

    # the default count publishes a population: the flag is what drops it
    traced = _run(EXAMPLE, tmp_path / "traced")
    assert traced.returncode == 0, f"the example failed:\n{traced.stdout[-1500:]}\n{traced.stderr[-4000:]}"
    with h5py.File(_only(tmp_path / "traced", "*final*.h5"), "r") as f:
        assert GROUP in f and f[GROUP]["id"].shape[0] == 2000, "the example with its default count published another population"


def test_a_cohort_declared_for_zero_tracers_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "cohort_alone.py"
    script.write_text(COHORT_ALONE)
    refused = _run(script, tmp_path / "refused", "--tracers", "0")
    said = " ".join((refused.stdout + refused.stderr).split())
    assert refused.returncode != 0, "a cohort without a population marched"
    assert "tracer_cohort requires n_tracers > 0" in said, said[-2000:]
    assert not list((tmp_path / "refused").glob("*.h5")), "output was written before the refusal"
