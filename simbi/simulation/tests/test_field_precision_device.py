# =============================================================================
# test_field_precision_device.py
#
# single-precision fields on one device: the relativistic orszag-tang vortex,
# a flat two-dimensional ideal magnetized gas on one grid, run on one gpu with
# its fields in f32 under SIMBI_F32_DEVICE=1, beside the f64 run on the same
# device and the run of each precision on the host.
# in each precision
# - the device run launched device kernels, at least one per stage operator of
#   every step, and the host run launched none
# - a scheduled checkpoint written from the device resumes on the device to the
#   bits of the uninterrupted device run, with its fields stored in the run's
#   precision
# - at the run's end time the device fields stand on the host fields to the
#   rounding a step commits, summed over the steps, and each run's face
#   divergence, computed here from the stored faces, is at roundoff
# without the switch a device build refuses f32 by name, and with it the
# combinations outside one flat plane on one device stay refused.
#
# run on a node with a gpu and both backends built:
#  SIMBI_PARITY_BACKEND=gpu pytest -m simulation \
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
# two scheduled checkpoints fall inside the run
END_TIME, INTERVAL = "0.25", "0.1"
DTYPE = {"f32": np.float32, "f64": np.float64}
# the operators of one stage that run as device kernels on a magnetized plane, at the least: the
# flux along each axis, the edge EMF, the curl, the conserved update and the recovery
STAGE_KERNELS = 6
STAGES = 2
LAUNCHES = re.compile(r"DEVICE_LAUNCHES (\d+)")

SNIPPET = """
import sys
from simbi.simulation import runner
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang
out, mode, precision, end, interval, tiles = sys.argv[1:7]
extra = {} if precision == "stored" else {"field_precision": precision}
if len(sys.argv) > 7:
    extra["checkpoint_file"] = sys.argv[7]
backend = runner._load_backend(mode)
before = backend.device_launch_count()
problem = OrszagTang(resolution=(%d, %d, 1), data_directory=out, end_time=float(end), checkpoint_interval=float(interval), gpus=int(tiles), **extra)
runner.run(problem, compute_mode=mode)
print("DEVICE_LAUNCHES", backend.device_launch_count() - before)
""" % RESOLUTION


def run(out: Path, mode: str, precision: str, checkpoint: Path | None = None, switch: bool = True, tiles: int = 1, check: bool = True):
    """the vortex to `END_TIME` on the backend `mode` with its fields in `precision` ("stored"
    resumes in the checkpoint's): the process, and the device kernels it launched"""
    env = {name: value for name, value in ph.environment().items() if name != SWITCH}
    if switch:
        env[SWITCH] = "1"
    if tiles > 1:
        # the logical devices fold onto the visible gpu, so the request reaches the precision's own admission
        env["SYMBI_GPU_OVERSUBSCRIBE"] = "1"
    args = [str(out), mode, precision, END_TIME, INTERVAL, str(tiles)] + ([str(checkpoint)] if checkpoint is not None else [])
    done = ph.python(ph.snippet_args(SNIPPET, *args), f"{mode} {precision}", timeout=900, env=env, check=check)
    launched = LAUNCHES.search(done.stdout)
    return done, (int(launched[1]) if launched else None)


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


def gap(got: Path, want: Path) -> tuple[float, str]:
    """the largest difference between two runs' governed datasets, each over its dataset's
    largest magnitude, and the dataset holding it"""
    a, b = fields(got), fields(want)
    assert sorted(a) == sorted(b), f"datasets {sorted(a)} against {sorted(b)}"
    worst = (0.0, "")
    for name in a:
        scale = float(np.abs(b[name]).max())
        if scale > 0.0:
            worst = max(worst, (float(np.abs(a[name].astype(np.float64) - b[name].astype(np.float64)).max() / scale), name))
    return worst


def a_device_run_beside_its_host_reference(root: Path, precision: str, device: str = "gpu", host: str = "cpu") -> dict:
    """the three questions of one precision on the backend `device`: the launches of the device
    and host runs, the resume of a scheduled device checkpoint on the device, and the device
    fields against the host's at the run's end time"""
    _, device_launches = run(root / "device", device, precision)
    _, host_launches = run(root / "host", host, precision)
    on_device, on_host = final(root / "device"), final(root / "host")
    steps, epsilon = clock(on_device)[0], float(np.finfo(DTYPE[precision]).eps)
    stored = fields(on_device)
    assert all(data.dtype == DTYPE[precision] for data in stored.values()) and named(on_device) == precision, f"{precision}: the device run stored {sorted({str(d.dtype) for d in stored.values()})}, named {named(on_device)}"
    # the scheduled checkpoint the device wrote resumes on the device with no precision asked
    marks = scheduled(root / "device")
    assert len(marks) == 2 and 2 < clock(marks[0])[0] < steps - 3, f"checkpoints at {[clock(p) for p in marks]} of {clock(on_device)}"
    _, resumed_launches = run(root / "resumed", device, "stored", checkpoint=marks[0])
    same_bits(final(root / "resumed"), on_device, f"{precision}: the device run resumed from its own checkpoint")
    # the device against the host at the same physical time
    assert clock(on_device)[1] == clock(on_host)[1] == float(END_TIME), f"{precision}: the runs end at {clock(on_device)} and {clock(on_host)}"
    return {
        "steps": steps,
        "host_steps": clock(on_host)[0],
        "epsilon": epsilon,
        "device_launches": device_launches,
        "host_launches": host_launches,
        "resumed_launches": resumed_launches,
        "gap": gap(on_device, on_host),
        "device_divergence": divergence(on_device),
        "host_divergence": divergence(on_host),
    }


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_plane_of_rmhd_on_one_device_dispatches_resumes_and_stands_on_the_host_run(tmp_path: Path, precision: str) -> None:
    seen = a_device_run_beside_its_host_reference(tmp_path, precision)
    steps, epsilon = seen["steps"], seen["epsilon"]
    print(f"DEVICE PRECISION {precision}: {seen}")
    # the kernels ran on the device: every stage of every step launches its operators there,
    # and the host run launches none
    floor = STAGE_KERNELS * STAGES * steps
    assert seen["device_launches"] is not None and seen["device_launches"] >= floor, f"{precision}: {seen['device_launches']} device launches over {steps} steps, under {floor}"
    assert seen["resumed_launches"] is not None and seen["resumed_launches"] > 0, f"{precision}: the resumed run launched {seen['resumed_launches']} device kernels"
    assert seen["host_launches"] == 0, f"{precision}: the host run launched {seen['host_launches']} device kernels"
    # a device kernel may contract a multiply and an add into one rounding where the host rounds
    # twice, which moves an operation's result by a rounding of the fields' precision. a step
    # commits a few such roundings to each value of this smooth flow: eight epsilon a step,
    # summed over the steps, bounds the fields' difference at the end time. the host's two
    # precisions differ by 3 epsilon of the narrower after 20 steps of this kind of flow
    assert seen["host_steps"] == steps, f"{precision}: the device took {steps} steps and the host {seen['host_steps']} to the same time"
    bound = 8.0 * steps * epsilon
    assert seen["gap"][0] <= bound, f"{precision}: the device and host runs differ by {seen['gap'][0]:e} in {seen['gap'][1]} after {steps} steps, over {bound:e}"
    # each run's faces keep their divergence at roundoff: four epsilon a step
    for name in ("device_divergence", "host_divergence"):
        assert seen[name] <= 4.0 * steps * epsilon, f"{precision}: {name} {seen[name]:e} after {steps} steps"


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
