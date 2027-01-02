# =============================================================================
# verify_groups.py
#
# runs simulation pytest selectors in bounded groups. each completed group
# records the checkout, loaded extension, command, and parity harness evidence.
# usage:
#  .venv/bin/python scripts/verify_groups.py --out workspace/verification/gas simbi/simulation/tests/test_field_precision_gas.py
# =============================================================================
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import sysconfig
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
BASE = ["-m", "pytest", "-m", "simulation", "-q", "-rs", "--color=no"]
PREFIXES = ("SIMBI_", "SYMBI_", "RAYON_", "SLURM_", "HSA_", "HIP_", "ROCR_",
            "CUDA_", "OMP_", "PYTEST_", "PYTHON", "LD_", "DYLD_")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(extra_inputs):
    from simbi.simulation.tests import parity_harness as ph

    identity = ph.source_identity()
    if reason := ph.stale_binary(identity):
        raise ValueError(reason)
    dirty = hashlib.sha256(git("diff", "--binary", "--no-ext-diff", "HEAD"))
    for raw in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if raw:
            path = ROOT / os.fsdecode(raw)
            content = os.readlink(path) if path.is_symlink() else file_digest(path)
            dirty.update(raw + b"\0" + os.fsencode(content) + b"\0")
    # backend comparisons can load the cpu reference extension in a device session.
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    extensions = {p.name: file_digest(p) for p in sorted((ROOT / "simbi/libs").glob(f"*_ext{suffix}"))}
    environment = {k: v for k, v in os.environ.items()
                   if k.startswith(PREFIXES) or k in {"PATH", "LOADEDMODULES"}}
    packages = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())
    return dict(inputs={str(path): file_digest(path) for path in extra_inputs}, packages=packages,
                identity=identity, extension_files=extensions, worktree=dirty.hexdigest(),
                host=platform.node(), machine=platform.machine(), os=platform.platform(),
                python=sys.version, interpreter=sys.executable, pytest=pytest.__version__,
                environment_sha256=hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest())


def write_json(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def run_pytest(command, attempt, timeout):
    temporary = attempt / "tmp"
    temporary.mkdir()
    minimum = float(os.environ.get("SIMBI_PARITY_MIN_FREE_GB", "25")) * 2**30
    volumes = {ROOT, temporary}

    def check_space():
        for directory in volumes:
            if shutil.disk_usage(directory).free < minimum:
                raise OSError(f"low disk space on {directory}")

    check_space()
    with (attempt / "pytest.log").open("w") as log:
        env = dict(os.environ, SIMBI_PARITY_RESULTS=str(attempt / "events.jsonl"),
                   TMPDIR=str(temporary), MPLCONFIGDIR=str(temporary / "mpl"))
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    return child.wait(min(20, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout) from None
                    check_space()
        except (KeyboardInterrupt, OSError, subprocess.TimeoutExpired):
            # pytest's termination handler unwinds the harness and reaps its worker processes.
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise


def evidence(attempt, identity):
    events = attempt / "events.jsonl"
    counts = Counter()
    tests = set()
    sessions = []
    if events.exists():
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if "session" in event:
                sessions.append(event)
            if "test" in event:
                tests.add(event["test"])
                counts[event["outcome"]] += 1
    complete = len(tests) == sum(counts.values()) and set(counts) <= {"passed", "skipped"}
    deselected = re.findall(r"\b(\d+) deselected\b", (attempt / "pytest.log").read_text(errors="replace"))
    counts["deselected"] = int(deselected[-1]) if deselected else 0
    matches = len(sessions) == 1 and not sessions[0]["stale"] and all(
        sessions[0].get(key) == value for key, value in identity.items())
    return dict(counts), matches, complete


def evidence_hashes(attempt):
    return {name: file_digest(attempt / name) for name in ("pytest.log", "result.json", "events.jsonl")}


def verified_attempt(directory, fingerprint):
    """resume only from a complete attempt whose files match the saved measurements."""
    try:
        passed = json.loads((directory / "passed.json").read_text())
        digests = passed.pop("sha256")
        previous = directory / passed["attempt"]
        if (previous.parent != directory or not previous.name.startswith("attempt-")
                or passed["manifest_sha256"] != fingerprint or passed["status"] != "passed"
                or evidence_hashes(previous) != digests):
            return None
        if json.loads((previous / "result.json").read_text()) == passed:
            return passed
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def verify(out, groups, timeout, extra_inputs):
    candidate = snapshot(extra_inputs)
    manifest = dict(version=1, candidate=candidate, groups=groups, pytest_args=BASE, timeout=timeout)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("inputs differ from the saved manifest; choose a new --out directory")
    write_json(manifest_path, manifest)
    fingerprint = file_digest(manifest_path)
    (out / "summary.json").unlink(missing_ok=True)
    totals = Counter()
    for ii, group in enumerate(groups, 1):
        directory = out / f"group-{ii:03}"
        directory.mkdir(exist_ok=True)
        passed = directory / "passed.json"
        record = verified_attempt(directory, fingerprint)
        if record:
            print(f"group {ii} resumed from {record['attempt']}", flush=True)
        else:
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
            command = [str(PYTHON), *BASE, *group]
            record = dict(manifest_sha256=fingerprint, command=command, attempt=attempt.name, started=time.time(), status="running")
            result = attempt / "result.json"
            write_json(result, record)
            print(f"group {ii} running; {attempt / 'pytest.log'}", flush=True)
            try:
                code = run_pytest(command, attempt, timeout)
                counts, matches, complete = evidence(attempt, candidate["identity"])
                record.update(returncode=code, counts=counts)
                if snapshot(extra_inputs) != candidate:
                    raise ValueError("candidate changed during verification")
                if code or not matches or not complete or not counts.get("passed"):
                    raise ValueError(
                        f"group {ii}: exit {code}, outcomes {counts}, identity match {matches}, "
                        f"unique successful or skipped outcomes {complete}"
                    )
            except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
                record.update(status="incomplete", reason=str(error) or type(error).__name__, ended=time.time())
                write_json(result, record)
                raise
            record.update(status="passed", ended=time.time())
            write_json(result, record)
            write_json(passed, dict(record, sha256=evidence_hashes(attempt)))
        totals.update(record["counts"])
    if snapshot(extra_inputs) != candidate:
        raise ValueError("candidate changed before completion")
    write_json(out / "summary.json", dict(manifest_sha256=fingerprint, counts=dict(totals), groups=len(groups)))
    print(f"{len(groups)} groups complete: {dict(totals)}")
    return 0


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


def completed_events(directory, count):
    """load only the event files covered by each verified group receipt."""
    fingerprint = file_digest(directory / "manifest.json")
    events = []
    for ii in range(1, count + 1):
        group = directory / f"group-{ii:03d}"
        receipt = verified_attempt(group, fingerprint)
        if receipt is None:
            raise ValueError(f"incomplete evidence in {group}")
        lines = (group / receipt["attempt"] / "events.jsonl").read_text().splitlines()
        events.extend(row for row in map(json.loads, lines) if "test" in row)
    return events


def output_directory(parser, requested):
    if Path(sys.prefix).resolve() != PYTHON.parents[1].resolve():
        parser.error("use the repository .venv/bin/python")
    out = requested.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "workspace"):
        parser.error("use workspace/ or a directory outside the checkout for evidence")
    out.mkdir(exist_ok=True, parents=True)
    return out


def main():
    parser = argparse.ArgumentParser(description="Run and resume bounded simulation test groups.")
    parser.add_argument("--out", required=True, type=Path, help="private evidence directory")
    parser.add_argument("--input", type=Path, action="append", default=[], help="external or ignored input file to fingerprint (repeatable)")
    parser.add_argument("--group-size", type=int, default=10, help="test selectors per group")
    parser.add_argument("--timeout", type=int, default=1800, help="wall seconds per group")
    parser.add_argument("selectors", nargs="+", help="simulation test files or pytest node IDs")
    args = parser.parse_args()
    if min(args.group_size, args.timeout) < 1:
        parser.error("group size and timeout must be positive")
    selectors = list(dict.fromkeys(args.selectors))
    for selector in selectors:
        path = Path(selector.partition("::")[0])
        if path.is_absolute() or ".." in path.parts or not path.is_relative_to("simbi/simulation/tests") or not (ROOT / path).is_file():
            parser.error(f"expected a test under simbi/simulation/tests: {selector}")
    groups = [selectors[ii:ii + args.group_size] for ii in range(0, len(selectors), args.group_size)]
    out = output_directory(parser, args.out)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return verify(out, groups, args.timeout, [p.resolve() for p in args.input])


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        sys.exit(str(error) or type(error).__name__)
