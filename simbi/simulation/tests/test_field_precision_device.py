# =============================================================================
# test_field_precision_device.py
#
# single-precision fields on one device: the relativistic orszag-tang vortex,
# a flat two-dimensional ideal magnetized gas on one periodic grid, run on one
# gpu with its fields in f32 under SIMBI_F32_DEVICE=1, beside the f64 run of
# the same extension on the same device and the run of each precision on the
# host. one build answers, in each precision and in this order, so the first
# failure names the part of the run that broke:
# - identity: both extensions are built from one source revision; the record
#   names the revision, the loaded files, the device and the precision
# - dispatch: the device run launched device kernels, at least one per stage
#   operator of every step, and the host run launched none
# - topology: one grid hands no strip to a halo transport, its periodic faces
#   wrapped by its own ghost fill, on the device and on the host
# - state: the run takes its steps, the faces and the pressure move, and every
#   file the device wrote stores the conserved state, the saved primitives and
#   the staggered faces in the run's precision and names it
# - seed and first recovery: the initial file of the device holds the host's
#   seeded faces in type, shape and bytes, and its recovered state to one
#   step's rounding
# - timestep: the two backends choose their own timesteps, so their accepted
#   step counts and accumulated times are compared as a drift: at each
#   scheduled checkpoint the counts stand within one step, and where they are
#   equal the times and the timesteps agree to the steps' rounding
# - update, faces: fields are compared across the backends at matched physical
#   times, the end times both runs land on exactly: a short pair of runs and
#   the long pair. there the gas and the staggered faces of the device stand
#   on the host's to the rounding a step commits, summed over the steps, with
#   the largest difference, its dataset and its cell recorded. every value on
#   either side is finite, and a dataset the host holds at zero is measured
#   over the largest magnitude of its part. each run's face divergence,
#   computed here from the stored faces, is at roundoff in every file
# - restart: the first scheduled checkpoint the device wrote resumes on the
#   device to the uninterrupted device run's clock, face bits and state bits.
#   both arms hold the same checkpoint schedule, so neither takes a step the
#   other lacks
# without the switch a device build refuses f32 by name, and with it the
# combinations outside one flat plane on one device stay refused.
#
# run on a node with a gpu and both backends built:
#  SIMBI_PARITY_BACKEND=gpu pytest -m simulation -s \
#      simbi/simulation/tests/test_field_precision_device.py
# =============================================================================
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph

pytestmark = [pytest.mark.simulation, ph.gpu_only]

SWITCH = "SIMBI_F32_DEVICE"
RESOLUTION = (24, 20)
# two scheduled checkpoints fall inside the long run; the short run ends on the first
END_TIME, INTERVAL = "0.25", "0.1"
EARLY_TIME = "0.1"
DTYPE = {"f32": np.float32, "f64": np.float64}
# the operators of one stage that run as device kernels on a magnetized plane, at the least: the
# flux along each axis, the edge EMF, the curl, the conserved update and the recovery
STAGE_KERNELS = 6
STAGES = 2
LAUNCHES = re.compile(r"DEVICE_LAUNCHES (\d+)")
STRIPS = re.compile(r"HALO_STRIPS (\d+)")
IDENTITY = re.compile(r"RUN_IDENTITY (.*)")

SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang
out, mode, precision, end, interval, tiles = sys.argv[1:7]
extra = {} if precision == "stored" else {"field_precision": precision}
if len(sys.argv) > 7:
    extra["checkpoint_file"] = sys.argv[7]
backend = runner._load_backend(mode)
print("RUN_IDENTITY", "source=" + backend.BUILD_SOURCE_ID, "extension=" + backend.__file__, "backend=" + mode, "precision=" + precision, "device=[" + backend.device_identity() + "]", flush=True)
launches, strips = backend.device_launch_count(), backend.halo_strip_count()
problem = OrszagTang(resolution=(%d, %d, 1), data_directory=out, end_time=float(end), checkpoint_interval=float(interval), gpus=int(tiles), **extra)
runner.run(problem, compute_mode=mode)
print("DEVICE_LAUNCHES", backend.device_launch_count() - launches)
print("HALO_STRIPS", backend.halo_strip_count() - strips)
""" % RESOLUTION


def run(out: Path, mode: str, precision: str, checkpoint: Path | None = None, switch: bool = True, tiles: int = 1, check: bool = True, end: str = END_TIME):
    """the vortex to `end` on the backend `mode` with its fields in `precision` ("stored"
    resumes in the checkpoint's): the process, and what it reported of itself: the device kernels
    it launched, the halo strips it handed to a transport, and its identity line"""
    env = {name: value for name, value in ph.environment().items() if name != SWITCH}
    if switch:
        env[SWITCH] = "1"
    if tiles > 1:
        # the logical devices fold onto the visible gpu, so the request reaches the precision's own admission
        env["SYMBI_GPU_OVERSUBSCRIBE"] = "1"
    args = [str(out), mode, precision, end, INTERVAL, str(tiles)] + ([str(checkpoint)] if checkpoint is not None else [])
    done = ph.python(ph.snippet_args(SNIPPET, *args), f"{mode} {precision}", timeout=900, env=env, check=check)
    seen = {}
    for name, pattern in (("launches", LAUNCHES), ("strips", STRIPS)):
        found = pattern.search(done.stdout)
        seen[name] = int(found[1]) if found else None
    found = IDENTITY.search(done.stdout)
    seen["identity"] = found[1].strip() if found else None
    return done, seen


def final(out: Path) -> Path:
    found = sorted(out.glob("*final*.h5"))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5')) if out.exists() else 'nothing'}"
    return found[0]


def scheduled(out: Path) -> list[Path]:
    return sorted(p for p in out.glob("*.h5") if "final" not in p.name and "000_000" not in p.name and "crashed" not in p.name)


def fields(path: Path) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state, the saved primitives and the faces"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None)
    return {name: data for name, data in out.items() if name.startswith("conserved/") or "/primitives/" in name or "/magnetic/" in name and name.endswith("/data")}


def clock(path: Path) -> tuple[int, float]:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])


def named(path: Path) -> str:
    with h5py.File(path, "r") as f:
        value = f["metadata"].attrs["field_precision"]
    return value.decode() if isinstance(value, bytes) else str(value)


def divergence(path: Path) -> float:
    """the largest face divergence of the stored faces times the x cell width, over the field's
    scale, in double precision: storage order is (y, x), the faces of an axis one longer along it"""
    held = fields(path)
    bx, by = (np.asarray(held[f"partition_0/hydro/magnetic/B{axis}/data"], dtype=np.float64) for axis in (1, 2))
    assert bx.shape == (RESOLUTION[1], RESOLUTION[0] + 1) and by.shape == (RESOLUTION[1] + 1, RESOLUTION[0]), f"face shapes {bx.shape} and {by.shape}"
    div = (bx[:, 1:] - bx[:, :-1]) + (by[1:, :] - by[:-1, :]) * (RESOLUTION[1] / RESOLUTION[0])
    return float(np.abs(div).max() / np.abs(bx).max())


def same_bits(got: Path, want: Path, label: str) -> None:
    a, b = fields(got), fields(want)
    assert sorted(a) == sorted(b) and any("/magnetic/" in name for name in a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert clock(got) == clock(want), f"{label}: clocks {clock(got)} against {clock(want)}"


# the datasets of a file by the part of the step that writes them
PARTS = {"gas": lambda name: "/magnetic/" not in name, "faces": lambda name: "/magnetic/" in name}


def gap(got: Path, want: Path, part: str) -> tuple[float, str, tuple]:
    """the largest difference between two files' datasets of `part`, with the dataset and the
    index holding it. each dataset is measured over the reference's largest magnitude in it, and
    a dataset the reference holds at zero over the largest magnitude of the part, so a value
    grown where the reference has none is measured on the scale of its neighbors. a value on
    either side that is not finite is an infinite difference, named with its side"""
    a, b = fields(got), fields(want)
    assert sorted(a) == sorted(b), f"datasets {sorted(a)} against {sorted(b)}"
    names = sorted(name for name in a if PARTS[part](name))
    assert names, f"no dataset of the {part} in {sorted(a)}"
    for name in names:
        assert a[name].shape == b[name].shape, f"{name} is {a[name].shape} against {b[name].shape}"
        for side, data in (("candidate", a[name]), ("reference", b[name])):
            wild = np.argwhere(~np.isfinite(data))
            if len(wild):
                return (float("inf"), f"{name} (not finite in the {side})", tuple(int(ii) for ii in wild[0]))
    part_scale = max(float(np.abs(b[name]).max()) for name in names)
    worst = (0.0, "", ())
    for name in names:
        scale = float(np.abs(b[name]).max()) or part_scale or 1.0
        apart = np.abs(a[name].astype(np.float64) - b[name].astype(np.float64)) / scale
        at = np.unravel_index(int(apart.argmax()), apart.shape)
        if float(apart[at]) > worst[0]:
            worst = (float(apart[at]), name, tuple(int(ii) for ii in at))
    return worst


def unlike_bits(got: Path, want: Path, part: str) -> str | None:
    """the first dataset of `part` the two files hold differently in type, shape or bytes, with
    the first index that differs; nothing when every dataset of the part is the same bits"""
    a, b = fields(got), fields(want)
    assert sorted(a) == sorted(b), f"datasets {sorted(a)} against {sorted(b)}"
    names = sorted(name for name in a if PARTS[part](name))
    assert names, f"no dataset of the {part} in {sorted(a)}"
    for name in names:
        if a[name].dtype != b[name].dtype or a[name].shape != b[name].shape:
            return f"{name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        if a[name].tobytes() != b[name].tobytes():
            width = a[name].dtype.itemsize
            unlike = np.frombuffer(a[name].tobytes(), dtype=f"V{width}") != np.frombuffer(b[name].tobytes(), dtype=f"V{width}")
            at = tuple(int(ii) for ii in np.unravel_index(int(unlike.argmax()), a[name].shape))
            return f"{name} differs in {int(unlike.sum())} of {a[name].size} values, the first at {list(at)}: {a[name][at]!r} against {b[name][at]!r}"
    return None


def step_size(path: Path) -> float:
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"])


def initial(out: Path) -> Path:
    found = sorted(out.glob("*000_000*.h5"))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5'))}"
    return found[0]


RUNS = ("device", "host", "resumed", "early device", "early host")


def launch(root: Path, precision: str, device: str = "gpu", host: str = "cpu") -> dict:
    """the runs of one precision and what each reported of itself: the long pair on the backend
    `device` and on `host`, the first scheduled checkpoint of the long device run resumed on the
    device, and the short pair ending at `EARLY_TIME`"""
    reports = {"device": run(root / "device", device, precision)[1], "host": run(root / "host", host, precision)[1]}
    marks = {name: scheduled(root / name) for name in ("device", "host")}
    assert len(marks["device"]) == len(marks["host"]) == 2, f"scheduled checkpoints: {[p.name for p in marks['device']]} and {[p.name for p in marks['host']]}"
    reports["resumed"] = run(root / "resumed", device, "stored", checkpoint=marks["device"][0])[1]
    reports["early device"] = run(root / "early_device", device, precision, end=EARLY_TIME)[1]
    reports["early host"] = run(root / "early_host", host, precision, end=EARLY_TIME)[1]
    return {"precision": precision, "root": root, **reports}


# the files the two backends are compared at. the matched ones stand at one physical time in both
# runs by construction; a scheduled checkpoint stands where each run's own timesteps carried it
MATCHED = {
    "initial": ("device", "host", lambda out: initial(out)),
    f"matched t = {EARLY_TIME}": ("early_device", "early_host", lambda out: final(out)),
    f"matched t = {END_TIME}": ("device", "host", lambda out: final(out)),
}
DRIFTING = {
    "first checkpoint": ("device", "host", lambda out: scheduled(out)[0]),
    "second checkpoint": ("device", "host", lambda out: scheduled(out)[1]),
}
EARLY, END = f"matched t = {EARLY_TIME}", f"matched t = {END_TIME}"


def survey(seen: dict) -> dict:
    """what the files of `launch` hold at each rung: the two clocks, the timesteps, the largest
    gas and face differences with their place, the first face bits that differ, each run's face
    divergence, and the width the device file stores and names"""
    root, rungs = seen["root"], {}
    for label, (device, host, pick) in {**MATCHED, **DRIFTING}.items():
        dev, ref = pick(root / device), pick(root / host)
        rungs[label] = {
            "device": dev,
            "host": ref,
            "clock": (clock(dev), clock(ref)),
            "dt": (step_size(dev), step_size(ref)),
            "gas": gap(dev, ref, "gas"),
            "faces": gap(dev, ref, "faces"),
            "face bits": unlike_bits(dev, ref, "faces"),
            "divergence": (divergence(dev), divergence(ref)),
            "stored": sorted({str(data.dtype) for data in fields(dev).values()}),
            "named": named(dev),
        }
    return {**seen, "rungs": rungs, "resumed_final": final(root / "resumed")}


def measure(root: Path, precision: str, device: str = "gpu", host: str = "cpu") -> dict:
    return survey(launch(root, precision, device, host))


def record(seen: dict) -> str:
    lines = [f"DEVICE PRECISION {seen['precision']} (files under {seen['root']})"]
    for name in RUNS:
        lines.append(f"  {name}: launches {seen[name]['launches']}, halo strips {seen[name]['strips']}, {seen[name]['identity']}")
    for label, rung in seen["rungs"].items():
        (taken, time), (host_taken, host_time) = rung["clock"]
        kind = "clocks drift" if label in DRIFTING else "clocks"
        lines.append(
            f"  {label}: {kind} {rung['clock'][0]} / {rung['clock'][1]} (steps {taken - host_taken:+d}, time {time - host_time:+.3e}), dt {rung['dt'][0]:.9e} / {rung['dt'][1]:.9e}, "
            f"gas {rung['gas'][0]:.3e} at {rung['gas'][1]}{list(rung['gas'][2])}, faces {rung['faces'][0]:.3e} at {rung['faces'][1]}{list(rung['faces'][2])}, "
            f"divergence {rung['divergence'][0]:.3e} / {rung['divergence'][1]:.3e}, stored {rung['stored']} named {rung['named']}"
        )
    return "\n".join(lines)


def judge(seen: dict, on_a_device: bool = True) -> None:
    """the rungs in the order a step is built, each assertion opening with the part it localizes.
    `on_a_device` false judges two host runs: the mechanics of the comparison, with no launch"""
    precision, rungs = seen["precision"], seen["rungs"]
    epsilon = float(np.finfo(DTYPE[precision]).eps)
    end = rungs[END]
    steps = end["clock"][0][0]
    source = {name: dict(part.split("=", 1) for part in (seen[name]["identity"] or "").split(" ")[:4] if "=" in part) for name in RUNS}
    assert all(source[name].get("source") for name in source) and len({source[name]["source"] for name in source}) == 1, f"[identity] the runs' extensions are built from {source}"
    assert source["device"]["precision"] == precision, f"[identity] the device run was asked for {source['device']}"
    # every stage of every step launches its operators on the device, and the host runs launch none
    floor = STAGE_KERNELS * STAGES * steps
    if on_a_device:
        assert seen["device"]["launches"] is not None and seen["device"]["launches"] >= floor, f"[dispatch] {precision}: {seen['device']['launches']} device launches over {steps} steps, under {floor}"
        for name in ("resumed", "early device"):
            assert seen[name]["launches"] is not None and seen[name]["launches"] > 0, f"[dispatch] {precision}: the {name} run launched {seen[name]['launches']} device kernels"
    for name in ("host", "early host"):
        assert seen[name]["launches"] == 0, f"[dispatch] {precision}: the {name} run launched {seen[name]['launches']} device kernels"
    # one grid plans no exchange: the host copy transport the march carries moves nothing
    for name in RUNS:
        assert seen[name]["strips"] == 0, f"[topology] {precision}: the {name} run handed {seen[name]['strips']} halo strips to its transport; one grid wraps its own faces"
    # the run evolves: steps taken, faces and gas moved from the seed, every file in the precision
    assert steps >= 20, f"[state] {precision}: the device run took {steps} steps"
    moved = {part: gap(end["device"], rungs["initial"]["device"], part)[0] for part in PARTS}
    assert min(moved.values()) > 1.0e-3, f"[state] {precision}: the device run's end stands {moved} from its seed; the fixture evolves nothing"
    for label, rung in rungs.items():
        assert rung["stored"] == [str(np.dtype(DTYPE[precision]))] and rung["named"] == precision, f"[checkpoint] {precision}: the device's {label} file stores {rung['stored']}, named {rung['named']}"
    # the seed is written by the host in both runs, and the first recovery follows it
    first = rungs["initial"]
    assert first["clock"][0] == first["clock"][1] == (0, 0.0), f"[seed] {precision}: the initial files stand at {first['clock']}"
    assert first["face bits"] is None, f"[seed] {precision}: the seeded faces: {first['face bits']}"
    assert first["gas"][0] <= 8.0 * epsilon, f"[first recovery] {precision}: the primed state differs by {first['gas'][0]:e} at {first['gas'][1]}{list(first['gas'][2])}"

    # a device kernel may contract a multiply and an add into one rounding where the host rounds
    # twice, which moves an operation's result by a rounding of the fields' precision. a step
    # commits a few such roundings to each value of this smooth flow: eight epsilon a step,
    # summed over the steps, bounds the fields' difference at a matched time. the host's two
    # precisions differ by 3 epsilon of the narrower after 20 steps of this kind of flow
    def drift(label: str, landed: bool = False) -> float:
        # each backend accumulates its own timesteps: the wave speed that sets a timestep moves
        # with the fields, so the timesteps and their sum agree to the fields' bound, which is
        # far under one timestep, and the step counts at one file stand within one step. the
        # last step of a run that lands on its end time is the remainder of the time before it,
        # so the two remainders differ by the drift of the accumulated time
        rung = rungs[label]
        (taken, time), (host_taken, host_time) = rung["clock"]
        assert abs(taken - host_taken) <= 1, f"[timestep] {precision}: at the {label} the device has taken {taken} steps to t = {time!r} and the host {host_taken} to t = {host_time!r}"
        bound = 8.0 * max(taken, host_taken) * epsilon
        if taken == host_taken:
            apart = abs(rung["dt"][0] - rung["dt"][1]) / (abs(host_time) if landed else abs(rung["dt"][1]))
            assert apart <= bound, f"[timestep] {precision}: the timesteps at the {label}, {rung['dt'][0]!r} and {rung['dt'][1]!r}, differ by {apart:e} of {'the time' if landed else 'the step'} after {taken} steps, over {bound:e}"
            assert abs(time - host_time) <= bound * abs(host_time), f"[timestep] {precision}: at step {taken}, the {label}, the device stands at t = {time!r} and the host at t = {host_time!r}, over {bound:e}"
        return bound

    def matched(label: str, at: str) -> None:
        rung = rungs[label]
        (taken, time), (_, host_time) = rung["clock"]
        assert time == host_time == float(at), f"[timestep] {precision}: the runs to t = {at} end at {time!r} on the device and {host_time!r} on the host; the fields are compared at one time alone"
        bound = drift(label, landed=True)
        assert rung["gas"][0] <= bound, f"[update] {precision}: at the {label} the gas differs by {rung['gas'][0]:e} at {rung['gas'][1]}{list(rung['gas'][2])} after {taken} steps, over {bound:e}"
        assert rung["faces"][0] <= bound, f"[faces] {precision}: at the {label} the faces differ by {rung['faces'][0]:e} at {rung['faces'][1]}{list(rung['faces'][2])} after {taken} steps, over {bound:e}"

    def solenoidal(label: str) -> None:
        # each run's faces keep their divergence at roundoff: four epsilon a step
        taken = max(count for count, _ in rungs[label]["clock"])
        for name, value in zip(("device", "host"), rungs[label]["divergence"]):
            assert value <= 4.0 * taken * epsilon, f"[faces] {precision}: the {name} run's face divergence at the {label} is {value:e} after {taken} steps"

    early = rungs[EARLY]["clock"][0][0]
    assert 5 < early < steps - 5, f"[state] {precision}: the short run took {early} steps of the long run's {steps}"
    matched(EARLY, EARLY_TIME)
    solenoidal(EARLY)
    for label in DRIFTING:
        drift(label)
        solenoidal(label)
    matched(END, END_TIME)
    solenoidal(END)
    # the device checkpoint resumed on the device: the clock, then the faces, then every dataset
    mark = rungs["first checkpoint"]["clock"][0][0]
    assert 2 < mark < steps - 3, f"[restart] {precision}: the resumed checkpoint stands at step {mark} of {steps}"
    resumed, whole = seen["resumed_final"], end["device"]
    assert clock(resumed) == clock(whole), f"[restart] {precision}: the resumed run ends at {clock(resumed)} and the uninterrupted one at {clock(whole)}"
    unlike = unlike_bits(resumed, whole, "faces")
    assert unlike is None, f"[restart] {precision}: the resumed faces: {unlike}"
    same_bits(resumed, whole, f"[restart] {precision}: the device run resumed from its own checkpoint")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_plane_of_rmhd_on_one_device_dispatches_resumes_and_stands_on_the_host_run(tmp_path: Path, precision: str) -> None:
    seen = measure(tmp_path, precision)
    print(record(seen))
    judge(seen)


def test_a_device_build_holds_f32_fields_by_the_switch_alone_and_on_one_plane_alone(tmp_path: Path) -> None:
    def refused(out: Path, **kwargs) -> str:
        done, _ = run(out, "gpu", "f32", check=False, **kwargs)
        said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
        assert done.returncode != 0, f"the run was admitted:\n{said[-1500:]}"
        assert not list(out.glob("*.h5")) if out.exists() else True, f"a refused run wrote {sorted(p.name for p in out.glob('*.h5'))}"
        return said

    said = refused(tmp_path / "unasked", switch=False)
    assert f"{SWITCH}=1" in said and "opt-in" in said, said[-1500:]
    said = refused(tmp_path / "tiles", tiles=2)
    assert "2 tiles or devices" in said and "runs in f64" in said, said[-1500:]
