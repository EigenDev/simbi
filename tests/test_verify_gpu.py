# =============================================================================
# test_verify_gpu.py
#
# verify hardware evidence and failure handling with synthetic pytest records.
# usage: .venv/bin/python -m pytest tests/test_verify_gpu.py
# =============================================================================
from types import SimpleNamespace

import pytest

from scripts import verify_gpu as gpu


def fixtures(workers):
    events = []
    for suite, name in [(gpu.RESIDENT, "test_predictor_and_restart_preserve_compensated_fields"),
                        (gpu.WORKERS, "test_workers_resume_across_a_new_cut_and_on_a_resident_grid")]:
        if suite == gpu.WORKERS and not workers:
            continue
        for precision in ("f32", "f64"):
            for refined in (True, False):
                events.append(dict(test=f"{suite}::{name}[{precision}-{refined}]", backend="gpu",
                                   phase="call", outcome="passed", launch_hosts=[["node"], ["node"]]))
    return events


@pytest.mark.parametrize("workers", [True, False])
def test_gpu_receipt_accounts_for_every_precision_and_refinement(workers):
    events = fixtures(workers)
    expected = [row["test"] for row in events]
    assert gpu.audit(expected, events, workers) == len(expected)


@pytest.mark.parametrize("damage", ["skipped", "duplicate", "dropped", "host", "partial", "no launch", "only refusal"])
def test_incomplete_device_evidence_cannot_pass(damage):
    events = fixtures(True)
    expected = [row["test"] for row in events]
    if damage == "skipped":
        events[0]["outcome"] = "skipped"
    elif damage == "duplicate":
        events.append(events[0])
    elif damage == "dropped":
        events.pop()
    elif damage == "host":
        events[-1]["backend"] = "cpu"
    elif damage == "partial":
        events.pop()
        expected.pop()
    elif damage == "no launch":
        events[-1]["launch_hosts"].pop()
    else:
        events = [dict(test=f"{gpu.RESIDENT}::test_refusal", outcome="passed", backend="gpu", phase="call")]
        expected = [events[0]["test"]]
    with pytest.raises(ValueError):
        gpu.audit(expected, events, True)


@pytest.mark.parametrize("device", ["host", "host=l visible=1 device=V pci=A", "host=l visible=2 device=V pci=unreadable (x)"])
def test_two_device_run_requires_two_visible_and_identifiable_devices(device):
    with pytest.raises(ValueError):
        gpu.check_device(device, True)


def test_single_device_is_a_separate_scope():
    gpu.check_device("host=n visible=1 device=NVIDIA RTX pci=0000:45:00.0", False)


@pytest.mark.parametrize("source,dirty", [("old", False), ("current", True)])
def test_wrong_or_dirty_reference_build_fails(source, dirty):
    module = SimpleNamespace(BUILD_SOURCE_ID=source, BUILD_GIT_DIRTY=dirty)
    with pytest.raises(ValueError, match="cpu"):
        gpu.check_build(module, "cpu", "current")


def test_runner_collects_and_verifies_fresh_local_gpu_groups(tmp_path, monkeypatch):
    import json
    import sys

    from simbi.simulation import runner

    events = fixtures(True)
    monkeypatch.setattr(sys, "argv", ["verify_gpu", "--out", str(tmp_path), "--workers"])
    monkeypatch.delenv("SYMBI_GPU_OVERSUBSCRIBE", raising=False)
    for key in ("SIMBI_PARITY_BACKEND", "SIMBI_F32_DEVICE", "SIMBI_PARITY_EXPERIMENTAL",
                "SIMBI_PARITY_PLACEMENT", "SIMBI_PARITY_SRUN", "SIMBI_PARITY_NODES"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(gpu.vg, "git", lambda cmd, *args: b"" if cmd == "status" else b"head")
    identity = dict(head="head", built="head", backend="gpu")
    monkeypatch.setattr(gpu.vg, "snapshot", lambda files: dict(identity=identity))
    ext = SimpleNamespace(BUILD_SOURCE_ID="head", BUILD_GIT_DIRTY=False, __file__=__file__,
                          device_identity=lambda: "host=n visible=2 device=X pci=0000:42:00.0")
    monkeypatch.setattr(runner, "_load_backend", lambda backend: ext)

    def run(command, attempt, timeout):
        if "--collect-only" in command:
            log = "".join(row["test"] + "\n" for row in events) + "8 tests collected in 0.01s\n"
        else:
            selected = [row for row in events if row["test"] in command]
            assert len(selected) == 4
            session = dict(session=True, stale="", **identity)
            (attempt / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [session, *selected]))
            log = "4 passed"
        (attempt / "pytest.log").write_text(log)
        return 0

    monkeypatch.setattr(gpu.vg, "run_pytest", run)
    gpu.main()
    summary = tmp_path / "gpu.json"
    assert json.loads(summary.read_text())["passed"] == 8
    events[1]["outcome"] = "skipped"
    with pytest.raises(ValueError, match="incomplete GPU test"):
        gpu.main()
    assert not summary.exists()
