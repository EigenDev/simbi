# =============================================================================
# archive_plane_operator.py
#
# check refusal of an evolved, untagged cylindrical checkpoint from a prior binary.
# usage:
#  python -m scripts.verify_cpu --legacy old.h5 --out workspace/cpu-archive
# =============================================================================
import os
from pathlib import Path
import subprocess
import sys

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_plane_operator_provenance import PLANES, _attr, _clock, _said

pytestmark = [pytest.mark.simulation, ph.cpu_only]


def test_a_checkpoint_an_earlier_build_evolved_under_the_disk_kernels_is_refused(tmp_path: Path) -> None:
    legacy = os.environ.get("SIMBI_LEGACY_RZ_CHECKPOINT")
    if not legacy:
        pytest.fail("set SIMBI_LEGACY_RZ_CHECKPOINT to an evolved pre-tag checkpoint")
    path = Path(legacy)
    assert _attr(path, "cyl_plane") == "rz" and _attr(path, "plane_operator") is None and _clock(path)[0] > 0, f"{path} is no evolved checkpoint of the untagged layout"
    out = tmp_path / "refused-resume"
    assert not out.exists()
    source = str(_attr(path, "config_source"))
    assert source in {config for config, _ in PLANES.values()}, f"expected a public pulse config, got {source!r}"
    cmd = [sys.executable, "-m", "simbi.cli", "run", source, "--resolution", "16,16", "--data-directory", str(out), "--checkpoint", str(path)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=ph.environment())
    said = _said(done)
    assert done.returncode != 0 and "records no `plane_operator`" in said and str(_attr(path, "build_git_sha")) in said, said[-2000:]
    assert not out.exists() or not list(out.glob("*.h5"))
