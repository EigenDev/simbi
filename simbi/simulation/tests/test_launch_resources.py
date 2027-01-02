# =============================================================================
# test_launch_resources.py
#
# the resource description of a launch process, resolved from a synthetic
# environment, affinity set and host cpu count:
# - the task count and rank come from the first scheduler variable set
# - the cpu count is the affinity set, then the host count, then one cpu
# - the shortest active backend mask bounds the worker count
# - a thread-pool size the caller set stands
# - a malformed task count, rank, mask, thread count or affinity set is
#   refused by name
# - the thread budget and the device refusal agree with the rules the local
#   launcher applies to its workers
# - a layout that names its cuts, shape or owners reads the same under any
#   environment
#
# run: pytest simbi/simulation/tests/test_launch_resources.py
# =============================================================================
from pathlib import Path

import pytest

from simbi.simulation.launch_resources import resolve_resources
from simbi.simulation.launcher import Layout, worker_device_env, worker_thread_env

FRONTIER_TASK = {
    "SLURM_PROCID": "3",
    "SLURM_NTASKS": "8",
    "SLURM_JOB_ID": "4112233",
    "SLURM_STEP_ID": "0",
    "ROCR_VISIBLE_DEVICES": "5",
}


def test_a_slurm_task_resolves_its_ranks_cpus_and_device() -> None:
    resources = resolve_resources(FRONTIER_TASK, affinity={21, 22, 23, 24, 25, 26, 27}, host_cpus=128)
    assert (resources.ranks, resources.ranks_source) == (8, "SLURM_NTASKS")
    assert (resources.rank, resources.rank_source) == (3, "SLURM_PROCID")
    assert (resources.cpus, resources.cpus_source) == (7, "affinity")
    assert (resources.devices, resources.devices_source) == (("5",), "ROCR_VISIBLE_DEVICES")
    assert resources.threads_requested is None


@pytest.mark.parametrize(
    "environ, ranks, rank",
    [
        ({"PMI_RANK": "1", "PMI_SIZE": "4"}, (4, "PMI_SIZE"), (1, "PMI_RANK")),
        ({"OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_SIZE": "2"}, (2, "OMPI_COMM_WORLD_SIZE"), (0, "OMPI_COMM_WORLD_RANK")),
        ({"PMIX_RANK": "5"}, (None, None), (5, "PMIX_RANK")),
        ({"SLURM_PROCID": "2", "PMI_RANK": "9", "SLURM_NTASKS": "4", "PMI_SIZE": "16"}, (4, "SLURM_NTASKS"), (2, "SLURM_PROCID")),
    ],
)
def test_the_first_scheduler_variable_set_names_the_ranks(environ, ranks, rank) -> None:
    resources = resolve_resources(environ, affinity=None, host_cpus=8)
    assert (resources.ranks, resources.ranks_source) == ranks
    assert (resources.rank, resources.rank_source) == rank


def test_an_environment_without_scheduler_variables_resolves_a_local_host() -> None:
    resources = resolve_resources({"HOME": "/home/user"}, affinity=None, host_cpus=10)
    assert (resources.ranks, resources.rank) == (None, None)
    assert (resources.cpus, resources.cpus_source) == (10, "host count")
    assert (resources.devices, resources.devices_source) == (None, None)
    assert resources.explanation(3) == (
        "SIMBI launch resources: ranks=none named by a scheduler rank=none named by a scheduler "
        "cpus=10 (host count) devices=unmasked RAYON_NUM_THREADS=unset"
    )
    assert resources.explanation(3, launcher_sets_threads=True).endswith("RAYON_NUM_THREADS=unset; the launcher sets 3 for each of 3 cpu workers")


def test_the_affinity_set_takes_precedence_over_the_host_count() -> None:
    assert resolve_resources({}, affinity=frozenset({0, 1, 2, 3}), host_cpus=64).cpus == 4


@pytest.mark.parametrize("host_cpus", [None, 0])
def test_an_unknown_cpu_count_is_one_assumed_cpu(host_cpus) -> None:
    resources = resolve_resources({}, affinity=None, host_cpus=host_cpus)
    assert (resources.cpus, resources.cpus_source) == (1, "assumed")


@pytest.mark.parametrize("mask", ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_a_mask_names_the_devices_in_mask_order(mask: str) -> None:
    resources = resolve_resources({mask: "4, 6,7"}, affinity=None, host_cpus=8)
    assert (resources.devices, resources.devices_source) == (("4", "6", "7"), mask)


def test_the_runtime_mask_takes_precedence_over_the_language_masks() -> None:
    resources = resolve_resources({"HIP_VISIBLE_DEVICES": "0,1", "ROCR_VISIBLE_DEVICES": "2,3"}, affinity=None, host_cpus=8)
    assert (resources.devices, resources.devices_source) == (("2", "3"), "ROCR_VISIBLE_DEVICES")


def test_a_mask_of_device_identifiers_is_kept_verbatim() -> None:
    resources = resolve_resources({"CUDA_VISIBLE_DEVICES": "GPU-8f2a,GPU-11c0"}, affinity=None, host_cpus=8)
    assert resources.devices == ("GPU-8f2a", "GPU-11c0")


@pytest.mark.parametrize(
    "environ, message",
    [
        ({"SLURM_NTASKS": "four"}, "SLURM_NTASKS='four' is not a positive task count"),
        ({"SLURM_NTASKS": "0"}, "SLURM_NTASKS='0' is not a positive task count"),
        ({"PMI_SIZE": ""}, "PMI_SIZE='' is not a positive task count"),
        ({"SLURM_PROCID": "-1"}, "SLURM_PROCID='-1' is not a rank of zero or more"),
        ({"PMIX_RANK": "1.0"}, "PMIX_RANK='1.0' is not a rank of zero or more"),
        ({"SLURM_PROCID": "4", "SLURM_NTASKS": "4"}, "SLURM_PROCID=4 is outside the 4 tasks SLURM_NTASKS names"),
        ({"HIP_VISIBLE_DEVICES": " , "}, "HIP_VISIBLE_DEVICES=' , ' names no device"),
        ({"CUDA_VISIBLE_DEVICES": "0,1,0"}, "CUDA_VISIBLE_DEVICES='0,1,0' names device 0 twice"),
    ],
)
def test_a_malformed_value_is_refused_by_name(environ, message: str) -> None:
    with pytest.raises(ValueError) as refusal:
        resolve_resources(environ, affinity={0, 1}, host_cpus=2)
    assert str(refusal.value) == message


def test_an_empty_affinity_set_is_refused_by_name() -> None:
    with pytest.raises(ValueError) as refusal:
        resolve_resources({}, affinity=set(), host_cpus=8)
    assert str(refusal.value) == "the cpu affinity set of this process is empty"


def test_more_workers_than_cpus_run_one_thread_each_and_say_so() -> None:
    resources = resolve_resources({}, affinity={0, 1, 2, 3}, host_cpus=4)
    assert resources.launcher_share(9) == 1
    assert resources.explanation(9, launcher_sets_threads=True).endswith("RAYON_NUM_THREADS=unset; the launcher sets 1 for each of 9 cpu workers")


def test_more_workers_than_masked_devices_is_refused_by_name() -> None:
    resources = resolve_resources({"HIP_VISIBLE_DEVICES": "0,1"}, affinity=None, host_cpus=8)
    resources.require_devices(2)
    with pytest.raises(ValueError) as refusal:
        resources.require_devices(3)
    assert str(refusal.value) == "3 gpu workers but HIP_VISIBLE_DEVICES=0,1 makes 2 devices visible"


def test_an_unmasked_host_leaves_the_device_count_to_the_runtime() -> None:
    resolve_resources({}, affinity=None, host_cpus=8).require_devices(64)


def test_a_thread_count_the_caller_set_stands() -> None:
    environ = {"RAYON_NUM_THREADS": "6"}
    resources = resolve_resources(environ, affinity=set(range(16)), host_cpus=16)
    assert resources.threads_requested == "6"
    assert resources.explanation(4, launcher_sets_threads=True).endswith("RAYON_NUM_THREADS=6 requested")
    # the local launcher leaves the caller's size in each worker's environment
    assert worker_thread_env(environ, 4, 16) == {}


@pytest.mark.parametrize("workers", [1, 2, 3, 4, 7, 16, 17, 40])
@pytest.mark.parametrize("cpus", [1, 4, 10, 16])
def test_the_thread_budget_is_the_local_launcher_share(workers: int, cpus: int) -> None:
    resources = resolve_resources({}, affinity=set(range(cpus)), host_cpus=128)
    assert {"RAYON_NUM_THREADS": str(resources.launcher_share(workers))} == worker_thread_env({}, workers, cpus)


@pytest.mark.parametrize(
    "environ",
    [{"ROCR_VISIBLE_DEVICES": "4,6,7"}, {"HIP_VISIBLE_DEVICES": "0,1,2"}, {"CUDA_VISIBLE_DEVICES": "3,2,1"}, {"ROCR_VISIBLE_DEVICES": "2,3,5", "HIP_VISIBLE_DEVICES": "0,1,2"}],
)
def test_the_masked_devices_are_the_ones_the_local_launcher_hands_out(environ) -> None:
    resources = resolve_resources(environ, affinity=None, host_cpus=8)
    handed = [worker_device_env(environ, worker, 3) for worker in range(3)]
    assert handed == [{resources.devices_source: device} for device in resources.devices]
    with pytest.raises(ValueError) as launcher_refusal:
        worker_device_env(environ, 0, 4)
    with pytest.raises(ValueError) as refusal:
        resources.require_devices(4)
    assert str(refusal.value) == str(launcher_refusal.value)


EXPLICIT_LAYOUTS = {
    "cuts": ('[execution]\nworkers = 3\n[partition]\ncuts = [[10, 21], []]\n', [[10, 21], []], [0, 1, 2]),
    "shape": ('[execution]\nworkers = 4\n[partition]\nshape = [2, 2]\n', [[16], [16]], [0, 1, 2, 3]),
    "owner": ('[execution]\nworkers = 2\n[partition]\nshape = [2, 2]\nowner = [0, 1, 1, 0]\n', [[16], [16]], [0, 1, 1, 0]),
}

ALLOCATIONS = {
    "no scheduler": {},
    "eight slurm tasks on one device": dict(FRONTIER_TASK),
    "one cpu and a thread count": {"RAYON_NUM_THREADS": "1", "SLURM_NTASKS": "1", "SLURM_PROCID": "0"},
    "a mask of two devices": {"CUDA_VISIBLE_DEVICES": "0,1", "PMI_SIZE": "64", "PMI_RANK": "63"},
}

RESOURCE_VARIABLES = sorted({name for allocation in ALLOCATIONS.values() for name in allocation} | {"RAYON_NUM_THREADS"})


@pytest.mark.parametrize("allocation", list(ALLOCATIONS))
@pytest.mark.parametrize("named", list(EXPLICIT_LAYOUTS))
def test_a_layout_that_names_its_partition_reads_the_same_under_any_allocation(tmp_path: Path, monkeypatch, named: str, allocation: str) -> None:
    text, cuts, owner = EXPLICIT_LAYOUTS[named]
    path = tmp_path / "layout.toml"
    path.write_text(text)
    for name in RESOURCE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    reference = Layout.from_file(str(path), (32, 32))
    for name, value in ALLOCATIONS[allocation].items():
        monkeypatch.setenv(name, value)
    layout = Layout.from_file(str(path), (32, 32))
    assert layout == reference
    assert (layout.cuts, layout.owner, layout.chosen) == (cuts, owner, False)
    assert layout.explanation().endswith("partition=named by the layout")
    # resolving the allocation leaves the layout as read
    resolve_resources(ALLOCATIONS[allocation], affinity={0, 1, 2, 3}, host_cpus=4)
    assert layout == reference


def test_the_resources_line_names_a_value_with_no_meaning_and_resolves_the_rest() -> None:
    from simbi.simulation.launch_resources import explained

    line = explained({"SLURM_NTASKS": "4", "SLURM_PROCID": "1"}, {0, 1, 2, 3, 4, 5, 6, 7}, 64, 4)
    assert line == "SIMBI launch resources: ranks=4 (SLURM_NTASKS) rank=1 (SLURM_PROCID) cpus=8 (affinity) devices=unmasked RAYON_NUM_THREADS=unset"
    assert explained({"SLURM_NTASKS": "four"}, None, 12, 3) == "SIMBI launch resources: unresolved (SLURM_NTASKS='four' is not a positive task count)"


@pytest.mark.parametrize("raw, said", [("0", "'0' passed to Rayon"), ("many", "'many' passed to Rayon"), ("-2", "'-2' passed to Rayon"), ("3.5", "'3.5' passed to Rayon"), ("12", "12 requested")])
def test_the_thread_variable_is_reported_as_the_caller_set_it_and_passed_on_unchanged(raw: str, said: str) -> None:
    environ = {"RAYON_NUM_THREADS": raw}
    resources = resolve_resources(environ, affinity={0, 1, 2, 3}, host_cpus=4)
    assert resources.threads_requested == raw
    # the same words with and without the local launcher: a value the caller set stands
    assert resources.explanation(2).endswith(f"RAYON_NUM_THREADS={said}")
    assert resources.explanation(2, launcher_sets_threads=True).endswith(f"RAYON_NUM_THREADS={said}")
    assert worker_thread_env(environ, 2, 4) == {}



def test_device_budget_tracks_the_shorter_of_both_runtime_masks() -> None:
    parent = {"HIP_VISIBLE_DEVICES": "2,4", "CUDA_VISIBLE_DEVICES": "GPU-A"}
    resources = resolve_resources(parent, affinity=None, host_cpus=8)
    assert (resources.devices_source, resources.devices) == ("CUDA_VISIBLE_DEVICES", ("GPU-A",))
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES=GPU-A"):
        resources.require_devices(2)
