# =============================================================================
# test_verify_cpu.py
#
# exercise the CPU acceptance inventory independent of a compiled extension.
# usage:
#   pytest tests/test_verify_cpu.py
# =============================================================================
from collections import Counter

import pytest

from scripts import verify_cpu as cpu


def test_changed_project_fixture_invalidates_a_saved_manifest(tmp_path, monkeypatch):
    project = tmp_path / "simbi_configs" / "science" / "projects"
    project.mkdir(parents=True)
    case = project / "problem.py"
    case.write_text("density = 1\n")
    legacy = tmp_path / "legacy.h5"
    legacy.write_bytes(b"original")
    monkeypatch.setattr(cpu.vg, "ROOT", tmp_path)
    monkeypatch.setattr(cpu.vg, "snapshot", lambda inputs: {str(p): cpu.vg.file_digest(p) for p in inputs})
    out = tmp_path / "saved"
    out.mkdir()
    cpu.vg.verify(out, [], 10, cpu.inputs(legacy, projects=True))
    case.write_text("density = 2\n")
    with pytest.raises(ValueError, match="inputs differ"):
        cpu.vg.verify(out, [], 10, cpu.inputs(legacy, projects=True))


def test_every_simulation_is_assigned_once_without_splitting_file_fixtures():
    files = ["simbi/simulation/tests/test_a.py", "simbi/simulation/tests/test_b.py",
             "simbi/simulation/tests/test_c.py"]
    other = "simbi/expression/tests/test_source_session.py::test_source"
    nodes = [f"{file}::test_run[{ii}]" for file, count in zip(files, (6, 3, 2)) for ii in range(count)]
    outside, groups = cpu.plan([other, *nodes], limit=5)
    assert outside == [other]
    assert sorted(map(len, groups)) == [5, 6]
    assert Counter(node for group in groups for node in group) == Counter(nodes)
    assert all(sum(any(node.startswith(file) for node in group) for group in groups) == 1 for file in files)


@pytest.mark.parametrize("ids", [[], ["simbi/expression/tests/test_x.py::test_x"], ["simbi/simulation/tests/x.py::test_x"] * 2])
def test_empty_or_duplicate_driver_inventory_is_refused(ids):
    with pytest.raises(ValueError):
        cpu.plan(ids)


@pytest.mark.parametrize("outcomes", [
    [("test", "passed")], [("test", "passed"), ("test", "passed")],
    [("test", "passed"), ("other", "passed")], [("test", "passed"), ("gpu", "failed")],
    [("test", "passed"), ("gpu", "skipped")],
])
def test_missing_unexpected_duplicate_failed_and_unexplained_skips_block_acceptance(outcomes):
    events = [dict(test=test, outcome=outcome, message="") for test, outcome in outcomes]
    with pytest.raises(ValueError):
        cpu.audit(["test", "gpu"], events)


def test_device_skip_stays_visible():
    events = [dict(test="cpu", outcome="passed"),
              dict(test="gpu", outcome="skipped", message="a gpu device-scope gate; the session backend is cpu")]
    assert cpu.audit(["cpu", "gpu"], events) == {"passed": 1, "device_skips": ["gpu"]}


def test_non_driver_tests_require_exact_accounting(tmp_path):
    path = tmp_path / "results.xml"
    path.write_text('<testsuite><testcase name="live"/></testsuite>')
    assert cpu.report(path, 1) == dict(passed=1, skipped=[])
    with pytest.raises(ValueError):
        cpu.report(path, 2)
    path.write_text('<testsuite><testcase name="live"><skipped message="unbuilt"/></testcase></testsuite>')
    with pytest.raises(ValueError):
        cpu.report(path, 1)


def test_collected_count_keeps_the_inventory_from_silently_dropping_tests():
    node = "simbi/simulation/tests/test_a.py::test_driver"
    assert cpu.inventory(f"{node}\n1/4 tests collected (3 deselected)") == [node]
    for text in [node, f"{node}\n2/5 tests collected (3 deselected)",
                 f"{node}\n1/4 tests collected (3 deselected)\n0 tests collected"]:
        with pytest.raises(ValueError):
            cpu.inventory(text)


def test_public_run_has_no_implicit_project_or_archive_inputs(tmp_path, monkeypatch):
    switches = tmp_path / "simbi_configs" / "science" / "projects"
    switches.mkdir(parents=True)
    (switches / "outside.py").write_text("raise AssertionError()")
    monkeypatch.setattr(cpu.vg, "ROOT", tmp_path)
    assert cpu.inputs(None, projects=False) == []
    assert cpu.collection_options(projects=False, legacy=None) == []
    archive = tmp_path / "legacy.h5"
    archive.touch()
    assert cpu.inputs(archive, projects=False) == [archive]
    flags = cpu.collection_options(projects=False, legacy=archive)
    assert "archive_*.py" in flags[-1] and "project_*.py" not in flags[-1]


def test_requested_projects_are_required_and_included_in_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu.vg, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="projects"):
        cpu.inputs(None, projects=True)
    flags = cpu.collection_options(projects=True, legacy=None)
    assert "project_*.py" in flags[-1] and "test_*.py" in flags[-1]
    assert "archive_*.py" not in flags[-1]


@pytest.mark.parametrize("suite", ["project", "archive"])
def test_requested_integration_must_reach_the_driver_inventory(suite):
    public = "simbi/simulation/tests/test_disk.py::test_disk"
    extra = f"simbi/simulation/tests/{suite}_disk.py::test_disk"
    flags = dict(projects=suite == "project", archive=suite == "archive")
    with pytest.raises(ValueError, match=suite):
        cpu.inventory(f"{public}\n1 test collected", **flags)
    assert cpu.inventory(f"{public}\n{extra}\n2 tests collected", **flags) == [public, extra]
    with pytest.raises(ValueError, match=suite):
        cpu.inventory(f"{public}\n{extra}\n2 tests collected")


def test_missing_project_inputs_leave_the_completed_public_report_intact(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu.vg, "ROOT", tmp_path)
    report = tmp_path / "cpu.json"
    report.write_text('{"projects": false}')
    with pytest.raises(ValueError, match="projects"):
        cpu.run(tmp_path, None, 1, 60, projects=True)
    assert report.read_text() == '{"projects": false}'


def test_changing_the_scope_requires_a_separate_output_directory(tmp_path, monkeypatch):
    previous = '{"candidate":{"inputs":{"old.h5":"digest"}}}'
    report = tmp_path / "cpu.json"
    report.write_text(previous)
    monkeypatch.setattr(cpu.vg, "git", lambda *args: b"")
    monkeypatch.setattr(cpu.vg, "snapshot", lambda inputs: {
        "inputs": {}, "identity": {"backend": "cpu", "built": "abc", "head": "abc"}
    })
    with pytest.raises(ValueError, match="different inputs"):
        cpu.run(tmp_path, None, 1, 60, projects=False)
    assert report.read_text() == previous
