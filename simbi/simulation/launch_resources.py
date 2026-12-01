# =============================================================================
# simbi/simulation/launch_resources.py
#
# the resources one process of a launch may use, resolved from explicit
# inputs: an environment mapping, the process's cpu affinity set, and the
# host's cpu count. the description holds
# - the scheduler's task count and this process's rank, each with the
#   variable that named it
# - the cpu count and whether it is the affinity set, the host count, or
#   an assumed single cpu
# - the visible-device mask entries and the variable that named them
# - the thread-pool variable as the caller set it, which every worker
#   receives unchanged; the pool a worker runs is reported by that worker
# a value the scheduler or the caller set in a form that has no meaning (a
# task count that is no positive integer, a rank outside the task count, a
# mask with no entry or a repeated one, an empty affinity set) is refused by
# name. an absent value is recorded as absent.
#
# usage:
#   affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
#   resources = resolve_resources(os.environ, affinity, os.cpu_count())
#   share = resources.launcher_share(layout.workers)
#   resources.require_devices(layout.workers)
#   print(resources.explanation(layout.workers))
#   print(explained(os.environ, affinity, os.cpu_count(), layout.workers))
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Mapping

from .launcher import GPU_MASKS, POOL_THREADS, SCHEDULER_RANK, SCHEDULER_SIZE


@dataclass(frozen=True)
class Resources:
    # the scheduler's task count and the variable that named it
    ranks: int | None
    ranks_source: str | None
    # this process's rank and the variable that named it
    rank: int | None
    rank_source: str | None
    # the cpus this process may run on; the source is "affinity", "host count" or "assumed"
    cpus: int
    cpus_source: str
    # the entries of the visible-device mask in mask order, and the variable that named them;
    # without a mask the device count is known to the gpu runtime alone
    devices: tuple[str, ...] | None
    devices_source: str | None
    # the thread-pool variable as the caller set it, passed to every worker unchanged
    threads_requested: str | None

    def launcher_share(self, workers: int) -> int:
        """the thread-pool size the local launcher sets for each of `workers` cpu workers where
        the caller set none: an equal share of this process's cpus, one thread as the least."""
        if workers < 1:
            raise ValueError(f"{workers} workers; give at least one")
        return max(1, self.cpus // workers)

    def threads_explained(self, workers: int, launcher_sets: bool) -> str:
        """the thread-pool request as the launcher knows it: unset, with the share the local
        launcher then sets for its cpu workers; the positive count the caller asked for; or
        the caller's literal value, which the thread pool reads for itself."""
        raw = self.threads_requested
        if raw is None:
            return f"unset; the launcher sets {self.launcher_share(workers)} for each of {workers} cpu workers" if launcher_sets else "unset"
        if raw.strip().isdecimal() and int(raw) >= 1:
            return f"{int(raw)} requested"
        return f"{raw!r} passed to Rayon"

    def require_devices(self, workers: int) -> None:
        """one masked device per gpu worker: more workers than mask entries is refused, since
        the extra workers would share a device. without a mask the count is left to the gpu
        runtime of each worker."""
        if self.devices is not None and workers > len(self.devices):
            mask = ",".join(self.devices)
            raise ValueError(f"{workers} gpu workers but {self.devices_source}={mask} makes {len(self.devices)} devices visible")

    def explanation(self, workers: int, launcher_sets_threads: bool = False) -> str:
        """one line naming each resource and where it came from. `launcher_sets_threads` is
        true for the local launcher of cpu workers, which gives each worker a share of the
        cpus where the caller set no thread-pool size."""
        ranks = f"{self.ranks} ({self.ranks_source})" if self.ranks is not None else "none named by a scheduler"
        rank = f"{self.rank} ({self.rank_source})" if self.rank is not None else "none named by a scheduler"
        devices = f"{','.join(self.devices)} ({self.devices_source})" if self.devices is not None else "unmasked"
        return (
            f"SIMBI launch resources: ranks={ranks} rank={rank} cpus={self.cpus} ({self.cpus_source}) "
            f"devices={devices} {POOL_THREADS}={self.threads_explained(workers, launcher_sets_threads)}"
        )


def explained(environ: Mapping[str, str], affinity: Collection[int] | None, host_cpus: int | None, workers: int, launcher_sets_threads: bool = False) -> str:
    """the resources line of a launch of `workers` workers; a value with no meaning is named
    on the line, and the launch reads its environment as it would without the line."""
    try:
        return resolve_resources(environ, affinity, host_cpus).explanation(workers, launcher_sets_threads)
    except ValueError as exc:
        return f"SIMBI launch resources: unresolved ({exc})"


def _first_set(environ: Mapping[str, str], names: tuple[str, ...]) -> tuple[str | None, str | None]:
    """the first of `names` the environment holds, with its value."""
    for name in names:
        if name in environ:
            return name, environ[name]
    return None, None


def _integer(name: str, value: str, least: int, meaning: str) -> int:
    try:
        number = int(value.strip())
    except ValueError:
        number = least - 1
    if number < least:
        raise ValueError(f"{name}={value!r} is not {meaning}")
    return number


def resolve_resources(environ: Mapping[str, str], affinity: Collection[int] | None, host_cpus: int | None) -> Resources:
    """the resources of the process whose environment is `environ`, whose cpu affinity set is
    `affinity` (None where the platform reports none) and whose host has `host_cpus` cpus (None
    where the count is unknown). the task count and rank come from the first scheduler variable
    set, the devices from the first nonempty mask in the order the gpu runtime applies them,
    the cpus from the affinity set, then the host count, then one assumed cpu."""
    ranks_source, raw = _first_set(environ, SCHEDULER_SIZE)
    ranks = _integer(ranks_source, raw, 1, "a positive task count") if ranks_source else None
    rank_source, raw = _first_set(environ, SCHEDULER_RANK)
    rank = _integer(rank_source, raw, 0, "a rank of zero or more") if rank_source else None
    if rank is not None and ranks is not None and rank >= ranks:
        raise ValueError(f"{rank_source}={rank} is outside the {ranks} tasks {ranks_source} names")

    if affinity is not None:
        if len(affinity) == 0:
            raise ValueError("the cpu affinity set of this process is empty")
        cpus, cpus_source = len(affinity), "affinity"
    elif host_cpus is not None and host_cpus >= 1:
        cpus, cpus_source = int(host_cpus), "host count"
    else:
        cpus, cpus_source = 1, "assumed"

    devices, devices_source = None, None
    for name in GPU_MASKS:
        if environ.get(name):
            entries = tuple(entry.strip() for entry in environ[name].split(",") if entry.strip())
            if not entries:
                raise ValueError(f"{name}={environ[name]!r} names no device")
            repeated = [entry for ii, entry in enumerate(entries) if entry in entries[:ii]]
            if repeated:
                raise ValueError(f"{name}={environ[name]!r} names device {repeated[0]} twice")
            devices, devices_source = entries, name
            break

    return Resources(ranks, ranks_source, rank, rank_source, cpus, cpus_source, devices, devices_source, environ.get(POOL_THREADS) or None)
