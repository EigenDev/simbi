# =============================================================================
# test_rt_receipt_profile.py
#
# the cartesian rayleigh-taylor stage profiles recovery on every run and
# conservation reductions when requested. both choices evolve the same fields.
# usage:
#  pytest -m simulation simbi/simulation/tests/test_rt_receipt_profile.py
# =============================================================================
import re
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.checkpoint_compare import assert_same_checkpoint

pytestmark = pytest.mark.simulation


def test_rt_skips_receipt_work_unless_requested(tmp_path: Path) -> None:
    script = ph.REPO_ROOT / "simbi_configs/examples/newtonian/rt.py"
    finals = []
    for mode, flags in (("default", []), ("booked", ["--receipts"])):
        directory = tmp_path / mode
        result = ph.python(
            [
                "-m", "simbi.cli", "run", str(script), f"--{ph.BACKEND}",
                "--resolution", "32,64", "--end-time", "0.03",
                "--data-directory", str(directory), *flags,
            ],
            f"RT {mode}",
            timeout=120,
            env={**ph.environment(), "SYMBI_PROFILE": "1"},
        )
        phases = set(re.findall(r"^\s*(\w+)\s+[0-9.]+ ms\s+\(.*calls/step$", result.stderr, re.MULTILINE))
        assert {"c2p", "fofc"} <= phases, f"{mode}: missing recovery or correction in {phases}"
        receipt_phases = {name for name in phases if name.startswith("receipts")}
        if flags:
            assert "receipts" in receipt_phases, "opted-in run skipped stage receipts"
        else:
            assert not receipt_phases, f"default RT ran receipt phases: {receipt_phases}"
        (final,) = directory.glob("*final*.h5")
        with h5py.File(final) as checkpoint:
            metadata = checkpoint["metadata"].attrs
            assert ("conservation_ledger" in metadata) == bool(flags)
            if not flags:
                assert "disabled by configuration" in str(metadata["conservation_receipts"])
            iteration = int(checkpoint["level_0"].attrs["iteration"])
            assert iteration > 1 and float(metadata["time"]) == 0.03
        finals.append(final)
    assert_same_checkpoint(*finals, "RT with and without conservation receipts", expect=["level_0/conserved"])
