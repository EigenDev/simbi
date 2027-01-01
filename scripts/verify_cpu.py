# =============================================================================
# verify_cpu.py
#
# run ordinary tests and every collected CPU simulation against one local build.
# each lane owns its logs and resumes only verified attempts.
# usage:
#   .venv/bin/python -m scripts.verify_cpu --out workspace/cpu
# =============================================================================
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
from xml.etree import ElementTree

from scripts import verify_groups as vg


def inventory(output, *, projects=False, archive=False):
    """require all node IDs counted in pytest's collection summary."""
    nodes = [line for line in output.splitlines() if line.startswith("simbi/") and "::" in line]
    counts = re.findall(r"^(\d+)(?:/\d+)? tests? collected\b", output, re.MULTILINE)
    if counts != [str(len(nodes))] or not nodes:
        raise ValueError("simulation inventory differs from pytest's collection count")
    for suite, requested in (("project", projects), ("archive", archive)):
        if any(node.startswith(f"simbi/simulation/tests/{suite}_") for node in nodes) != requested:
            raise ValueError(f"{suite} simulation inventory differs from the requested scope")
    return nodes


def plan(nodes, limit=70):
    """keep module fixtures together, balancing groups by the number of tests."""
    outside, modules = [], defaultdict(list)
    if len(set(nodes)) != len(nodes):
        raise ValueError("duplicate test IDs in the simulation inventory")
    for node in nodes:
        if node.startswith("simbi/simulation/tests/"):
            modules[node.partition("::")[0]].append(node)
        else:
            outside.append(node)
    if not modules:
        raise ValueError("no driver tests collected")
    groups = []
    for cases in sorted(modules.values(), key=len, reverse=True):
        for group in groups:
            if len(group) + len(cases) <= limit:
                group.extend(cases)
                break
        else:
            groups.append(cases.copy())
    return outside, groups


def audit(expected, events):
    """account for every driver test exactly once and identify each device-only skip."""
    seen, skipped = Counter(), []
    for event in events:
        name = event["test"]
        seen[name] += 1
        if event["outcome"] == "passed":
            continue
        if event["outcome"] == "skipped" and "a gpu device-scope gate" in event.get("message", ""):
            skipped.append(name)
            continue
        raise ValueError(f"unexpected CPU outcome for {name}: {event['outcome']}")
    if seen != Counter(expected):
        raise ValueError("recorded outcomes differ from collected simulation tests")
    return dict(passed=len(seen) - len(skipped), device_skips=sorted(skipped))


def report(path, expected=None):
    cases = ElementTree.parse(path).findall(".//testcase")
    if not cases or (expected is not None and len(cases) != expected):
        raise ValueError(f"unexpected test count in {path}")
    skipped = []
    for case in cases:
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError(f"test failure in {path}")
        skip = case.find("skipped")
        if skip is not None:
            if skip.get("message") != "wheel provides the real binding":
                raise ValueError(f"unexpected skip in {path}: {skip.get('message')}")
            skipped.append(case.get("name"))
    return dict(passed=len(cases) - len(skipped), skipped=skipped)


def inputs(legacy, *, projects):
    """fingerprint the external inputs selected for this run."""
    files = [legacy] if legacy is not None else []
    if projects:
        directory = vg.ROOT / "simbi_configs" / "science" / "projects"
        modules = sorted(directory.glob("*.py"))
        if not modules:
            raise ValueError(f"--projects requires the project modules in {directory}")
        files.extend(modules)
    return files


def collection_options(*, projects, legacy):
    patterns = ["test_*.py", "*_test.py"]
    if projects:
        patterns.append("project_*.py")
    if legacy is not None:
        patterns.append("archive_*.py")
    return ["-o", "python_files=" + " ".join(patterns)] if projects or legacy is not None else []


def run(out, legacy, jobs, timeout, *, projects):
    fixtures = inputs(legacy, projects=projects)
    options = collection_options(projects=projects, legacy=legacy)
    if legacy is not None:
        fixture = out / "fixture" / legacy.name
        fixture.parent.mkdir(exist_ok=True)
        if not fixture.exists():
            shutil.copyfile(legacy, fixture)
        if vg.file_digest(fixture) != vg.file_digest(legacy):
            raise ValueError("the archived checkpoint differs from this run's fixture")
        os.environ["SIMBI_LEGACY_RZ_CHECKPOINT"] = str(fixture)
    candidate = vg.snapshot(fixtures)
    identity = candidate["identity"]
    if identity["backend"] != "cpu" or identity["built"] != identity["head"]:
        raise ValueError("install the CPU extension from the candidate commit")
    if vg.git("status", "--porcelain"):
        raise ValueError("CPU acceptance requires a clean checkout")
    summary = out / "cpu.json"
    if summary.exists() and json.loads(summary.read_text())["candidate"] != candidate:
        raise ValueError("the completed CPU report has different inputs, use a fresh output directory")
    summary.unlink(missing_ok=True)
    counts = {}

    def pytest(name, *args, expected=None):
        attempt = Path(tempfile.mkdtemp(prefix=name + "-", dir=out))
        command = [str(vg.PYTHON), "-m", "pytest", "-q", "--color=no", *options, *args]
        if name != "collect":
            command.append(f"--junitxml={attempt / 'results.xml'}")
        print(f"{name} log at {attempt / 'pytest.log'}", flush=True)
        if vg.run_pytest(command, attempt, timeout):
            raise ValueError(f"{name} failed, see {attempt / 'pytest.log'}")
        if name != "collect":
            counts[name] = report(attempt / "results.xml", expected)
        return (attempt / "pytest.log").read_text()

    pytest("ordinary", "--tb=short", "-rs")
    pytest("repository", "--tb=short", "tests")
    nodes = inventory(pytest("collect", "--collect-only", "-m", "simulation"),
                      projects=projects, archive=legacy is not None)
    outside, groups = plan(nodes)
    if outside:
        pytest("supplemental", "-m", "simulation", "--tb=short", *outside, expected=len(outside))

    def lane(index):
        directory = out / f"lane-{index:02d}"
        directory.mkdir(exist_ok=True)
        assigned = groups[index::jobs]
        vg.verify(directory, assigned, timeout, fixtures)
        fingerprint = vg.file_digest(directory / "manifest.json")
        events = []
        for ii in range(1, len(assigned) + 1):
            group = directory / f"group-{ii:03d}"
            receipt = vg.verified_attempt(group, fingerprint)
            if receipt is None:
                raise ValueError(f"incomplete evidence in {group}")
            lines = (group / receipt["attempt"] / "events.jsonl").read_text().splitlines()
            events.extend(row for row in map(json.loads, lines) if "test" in row)
        return events

    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lane, range(min(jobs, len(groups)))))
    counts["driver"] = audit([case for group in groups for case in group], [row for result in results for row in result])
    if vg.snapshot(inputs(legacy, projects=projects)) != candidate:
        raise ValueError("candidate changed during CPU acceptance")
    if legacy is not None and vg.file_digest(fixture) != vg.file_digest(legacy):
        raise ValueError("archived checkpoint copy changed during CPU acceptance")
    vg.write_json(summary, dict(candidate=candidate, counts=counts, supplemental=outside,
                                projects=projects, archive=legacy is not None))
    print(f"CPU results at {summary}")


def main():
    parser = argparse.ArgumentParser(description="Verify a clean CPU release candidate.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, help="also test a trusted pre-tag two-component (R,z) checkpoint")
    parser.add_argument("--projects", action="store_true", help="also test simbi_configs/science/projects")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent simulation groups")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per group")
    args = parser.parse_args()
    if min(args.jobs, args.timeout) < 1:
        parser.error("jobs and timeout must be positive")
    if args.legacy is not None and not args.legacy.is_file():
        parser.error("--legacy requires a readable checkpoint")
    if Path(sys.prefix).resolve() != vg.PYTHON.parents[1].resolve():
        parser.error("use the repository .venv/bin/python")
    out = args.out.resolve()
    if out.is_relative_to(vg.ROOT) and not out.is_relative_to(vg.ROOT / "workspace"):
        parser.error("use workspace/ or a directory outside the checkout for evidence")
    legacy = args.legacy.resolve() if args.legacy is not None else None
    os.environ["SIMBI_PARITY_BACKEND"] = "cpu"
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, legacy, args.jobs, args.timeout, projects=args.projects)


if __name__ == "__main__":
    main()
