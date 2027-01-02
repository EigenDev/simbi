# =============================================================================
# verify_gpu.py
#
# run the local coupled RK3 device and restart checks on a clean dual build.
# usage: .venv/bin/python -m scripts.verify_gpu --out workspace/gpu --workers
# =============================================================================
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import re
import sys
import tempfile

from scripts import verify_groups as vg

RESIDENT = "simbi/simulation/tests/test_coupled_rk3.py"
WORKERS = "simbi/simulation/tests/test_coupled_launch.py"


def check_build(module, backend, head):
    if module is None or module.BUILD_SOURCE_ID != head or module.BUILD_GIT_DIRTY:
        raise ValueError(f"install the {backend} extension from clean revision {head}")


def check_device(device, workers):
    match = re.fullmatch(r"host=\S+ visible=(\d+) device=.+ pci=\S+", device)
    required = 2 if workers else 1
    if not match or "unreadable" in device or int(match[1]) < required:
        raise ValueError(f"need {required} visible GPU(s) and a device identity, got {device}")


def audit(expected, events, workers):
    """require exact test coverage and actual advances in both precisions."""
    if len(set(expected)) != len(expected) or Counter(row["test"] for row in events) != Counter(expected):
        raise ValueError("GPU receipts differ from collected test IDs")
    for row in events:
        if (row.get("backend"), row.get("phase"), row["outcome"]) != ("gpu", "call", "passed"):
            raise ValueError(f"incomplete GPU test {row['test']}")
    by_name = {row["test"]: row for row in events}
    for precision in ("f32", "f64"):
        for refined in (False, True):
            params = f"[{precision}-{refined}]"
            resident = f"{RESIDENT}::test_predictor_and_restart_preserve_compensated_fields{params}"
            if resident not in by_name:
                raise ValueError(f"missing device restart {resident}")
            if workers:
                launch = f"{WORKERS}::test_workers_resume_across_a_new_cut_and_on_a_resident_grid{params}"
                hosts = by_name.get(launch, {}).get("launch_hosts", [])
                if len(hosts) != 2 or any(len(run) != 1 for run in hosts):
                    raise ValueError(f"missing local worker start or restart for {launch}")
    return len(events)


def run(out, workers, timeout):
    from simbi.simulation.runner import _load_backend

    summary = out / "gpu.json"
    summary.unlink(missing_ok=True)
    if vg.git("status", "--porcelain"):
        raise ValueError("GPU acceptance requires a clean checkout")
    head = vg.git("rev-parse", "HEAD").decode().strip()
    extensions = {}
    for backend in ("gpu", "cpu"):
        module = _load_backend(backend)
        check_build(module, backend, head)
        path = Path(module.__file__).resolve()
        extensions[backend] = path
        if backend == "gpu":
            device = module.device_identity()
            check_device(device, workers)
            print(device, flush=True)
    candidate = vg.snapshot(extensions.values())
    if candidate["identity"]["backend"] != "gpu" or candidate["identity"]["head"] != head:
        raise ValueError("wrong session backend or revision")

    # fresh attempts keep measurements from another device out of this run.
    attempt = Path(tempfile.mkdtemp(prefix="gpu-", dir=out))
    print(f"GPU checks in {attempt}", flush=True)
    collect = attempt / "collection"
    collect.mkdir()
    files = [RESIDENT, WORKERS] if workers else [RESIDENT]
    if vg.run_pytest([str(vg.PYTHON), *vg.BASE, "--collect-only", *files], collect, timeout):
        raise ValueError(f"GPU collection failed, see {collect / 'pytest.log'}")
    nodes = vg.inventory((collect / "pytest.log").read_text())
    groups = [[node for node in nodes if node.startswith(path + "::")] for path in files]
    if any(not group for group in groups):
        raise ValueError("empty GPU suite")
    vg.verify(attempt, groups, timeout, list(extensions.values()))
    events = vg.completed_events(attempt, len(groups))
    count = audit(nodes, events, workers)
    if vg.snapshot(extensions.values()) != candidate:
        raise ValueError("candidate changed during GPU acceptance")
    vg.write_json(summary, dict(candidate=candidate, device=device, workers=workers, passed=count,
                                attempt=attempt.name, scope="local coupled RK3"))
    print(f"{count} GPU tests passed, report at {summary}")


def main():
    parser = argparse.ArgumentParser(description="Check local GPU coupled RK3 execution and restart.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", action="store_true", help="also run launches on two local GPUs")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per test group")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("timeout must be positive")
    if "SYMBI_GPU_OVERSUBSCRIBE" in os.environ:
        parser.error("unset SYMBI_GPU_OVERSUBSCRIBE for hardware verification")
    os.environ.update(SIMBI_PARITY_BACKEND="gpu", SIMBI_F32_DEVICE="1",
                      SIMBI_PARITY_EXPERIMENTAL="1" if args.workers else "0",
                      SIMBI_PARITY_PLACEMENT="local", SIMBI_PARITY_SRUN="0", SIMBI_PARITY_NODES="1")
    out = vg.output_directory(parser, args.out)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, args.workers, args.timeout)


if __name__ == "__main__":
    main()
