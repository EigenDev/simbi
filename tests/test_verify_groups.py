# =============================================================================
# test_verify_groups.py
#
# exercises resumable group records with isolated candidate identities and
# pytest outcomes. usage: .venv/bin/python -m pytest tests/test_verify_groups.py
# =============================================================================
import json
import subprocess

import pytest

from scripts import verify_groups as vg


@pytest.fixture
def run(tmp_path, monkeypatch):
    state = {"identity": {"head": "one", "built": "one"}, "extension_files": {"cpu": "aaa"}}
    outcomes = ["passed", "failed"]
    calls = []
    monkeypatch.setattr(vg, "snapshot", lambda inputs: json.loads(json.dumps(state)))

    def execute(command, attempt, timeout):
        calls.append(command[-1])
        status = outcomes.pop(0)
        if status == "timeout":
            raise subprocess.TimeoutExpired(command, timeout)
        session = dict(state["identity"], session=1, stale=None)
        if status == "foreign":
            session["built"] = "another-extension"
        rows = [session]
        if status != "empty":
            rows.append(dict(test=command[-1], outcome="passed" if status in {"changed", "foreign"} else status))
        (attempt / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (attempt / "pytest.log").write_text("1 deselected\n")
        if status == "changed":
            state["identity"]["head"] = "two"
        return int(status == "failed")

    monkeypatch.setattr(vg, "run_pytest", execute)
    return state, outcomes, calls


def test_resume_keeps_pass_and_retries_failed_group_with_both_attempts_retained(tmp_path, run):
    state, outcomes, calls = run
    groups = [["a"], ["b"]]
    with pytest.raises(ValueError, match="exit 1") as failure:
        vg.verify(tmp_path, groups, 10, [])
    assert "identity match True" in str(failure.value)
    assert not (tmp_path / "summary.json").exists()
    outcomes.append("passed")
    vg.verify(tmp_path, groups, 10, [])
    vg.verify(tmp_path, groups, 10, [])
    assert calls == ["a", "b", "b"]
    assert len(list((tmp_path / "group-002").glob("attempt-*/result.json"))) == 2
    assert json.loads((tmp_path / "summary.json").read_text())["counts"] == {"passed": 2, "deselected": 2}
    state["extension_files"]["cpu"] = "bbb"
    with pytest.raises(ValueError, match="inputs differ"):
        vg.verify(tmp_path, groups, 10, [])
    assert calls == ["a", "b", "b"]


@pytest.mark.parametrize("status", ["skipped", "empty", "changed", "foreign", "timeout"])
def test_incomplete_attempt_has_no_passing_record(tmp_path, run, status):
    _, outcomes, _ = run
    outcomes[:] = [status]
    with pytest.raises((ValueError, subprocess.TimeoutExpired)):
        vg.verify(tmp_path, [["a"]], 10, [])
    result, = tmp_path.glob("group-001/attempt-*/result.json")
    assert json.loads(result.read_text())["status"] == "incomplete"
    assert not list(tmp_path.glob("group-*/passed.json"))
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("filename", ["events.jsonl", "pytest.log", "result.json"])
def test_changed_evidence_requires_a_fresh_attempt(tmp_path, run, filename):
    _, outcomes, calls = run
    outcomes[:] = ["passed", "passed"]
    assert vg.verify(tmp_path, [["a"]], 10, []) == 0
    previous, = tmp_path.glob("group-*/attempt-*")
    (previous / filename).write_text("truncated\n")
    assert vg.verify(tmp_path, [["a"]], 10, []) == 0
    assert calls == ["a", "a"]
    assert (previous / filename).read_text() == "truncated\n"


def test_duplicate_success_rows_do_not_count_as_two_tests(tmp_path):
    identity = {"head": "one", "built": "one"}
    session = dict(identity, session=1, stale=None)
    case = dict(test="a", phase="call", outcome="passed")
    (tmp_path / "pytest.log").write_text("2 passed\n")
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [session, case, case]))
    _, matches, complete = vg.evidence(tmp_path, identity)
    assert matches
    assert not complete


def test_low_disk_stops_before_launch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(vg.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    monkeypatch.setenv("SIMBI_PARITY_MIN_FREE_GB", "25")
    with pytest.raises(OSError, match="low disk space"):
        vg.run_pytest(["not-a-command"], tmp_path, 1)


def test_attempt_uses_its_own_temp_directory(tmp_path):
    import sys

    check = "import tempfile; print(tempfile.gettempdir())"
    assert vg.run_pytest([sys.executable, "-c", check], tmp_path, 10) == 0
    assert (tmp_path / "pytest.log").read_text().strip() == str(tmp_path / "tmp")
