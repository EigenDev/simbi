# =============================================================================
# test_field_precision_tiles.py
#
# the partition of a run as a choice made at each start, through the ordinary
# `simbi run`: a flat magnetized ideal gas on a periodic box whose staggered
# field varies across every cut, held whole by one grid or cut into uneven
# in-process tiles, with its fields in f64 or in f32.
# in each precision and for the plane (four tiles of 7 and 9 by 5 and 7 cells)
# and the box (four tiles of 4 and 6 cells along x by 2 and 4 along z)
# - a fresh run on the tiles ends on the bits of the run on the whole grid
# - the partition changes on restart: the whole grid's scheduled checkpoint
#   resumes on the tiles, the checkpoint the tiles then write resumes on the
#   whole grid, and the chain ends on the uninterrupted run's bits. the tiles'
#   checkpoint is the whole grid's checkpoint of the same step, dataset for
#   dataset, in the run's precision
# - the face divergence of the cells beside the cuts, computed here from the
#   tiles' stored faces in double precision, stays at the precision's roundoff
# - a step the retry guard refuses on the tiles leaves a crash file a restart
#   on the whole grid continues to the uninterrupted bits
# the relativistic box on the cartesian kerr-schild background, its walls open,
# ends on the same bits whole and cut along x into tiles of 3 and 5 cells.
# one grid hands no strip to its halo transport, and two tiles do.
# under SYMBI_HALO_TRANSPORT=batched the tiles of either precision name the
# transport of one payload per directed neighbor and end on the bits of the
# tiles that move one payload per strip; a transport of another name is
# refused by name.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_tiles.py
# =============================================================================
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision import CURVED, _weighted_divergence
from simbi.simulation.tests.test_field_precision_arms import ARM, CELLS, DTYPE, INTERVAL, _clock, _face, _fields, _named, _only

pytestmark = [pytest.mark.simulation, ph.cpu_only]

# the cell each axis is cut at, by the grid's dimension: four uneven tiles
CUTS = {2: [[7], [5]], 3: [[4], [], [2]]}
FLAGS = {"f64": (), "f32": ("--field-precision", "f32")}
# the run's end: two scheduled checkpoints fall inside it, the second several steps short of the
# end. measured: steps 7 and 13 of 18 on the plane, 5 and 9 of 12 on the box
END_TIME = "0.14"


def _run(script: Path, out: Path, dims: int, cut: bool, *flags: str, check: bool = True, transport: str | None = None) -> subprocess.CompletedProcess:
    """`simbi run` of the relativistic arm, on the whole grid or on the tiles of `CUTS`, their
    halo strips moved by the transport `transport` names where it names one"""
    cmd = ["-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = dict(ph.environment(), ARM_DIMS=str(dims), ARM_REGIME="rmhd", SYMBI_GPU_OVERSUBSCRIBE="1")
    if cut:
        env.update(ARM_TILES="4", ARM_CUTS=json.dumps(CUTS[dims]))
    env.pop("SYMBI_HALO_TRANSPORT", None)
    if transport is not None:
        env["SYMBI_HALO_TRANSPORT"] = transport
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=env)
    if check:
        assert done.returncode == 0, f"{dims}D {'tiles' if cut else 'whole'} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return done


def _scheduled(out: Path) -> list[Path]:
    return sorted(p for p in out.glob("*.h5") if "final" not in p.name and "000_000" not in p.name and "crashed" not in p.name)


def _same(got: Path, want: Path, label: str) -> None:
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and a, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _divergence_beside_the_cuts(fields: dict[str, np.ndarray], dims: int) -> float:
    """the largest face divergence, times the first axis's cell width over the field's scale, of
    the cells touching a cut or the seam a cut axis wraps across"""
    cells = CELLS[dims][:dims]
    total = np.zeros(cells[::-1])
    beside = np.zeros(cells[::-1], dtype=bool)
    for axis in range(dims):
        face = _face(fields, axis).reshape([cells[a] + (a == axis) for a in range(dims)][::-1])
        total += np.diff(face, axis=dims - 1 - axis) * (cells[axis] / cells[0])
        for cut in CUTS[dims][axis]:
            index = [slice(None)] * dims
            for touching in (0, cells[axis] - 1, cut - 1, cut):
                index[dims - 1 - axis] = touching
                beside[tuple(index)] = True
    assert 0 < beside.sum() < beside.size
    return float(np.abs(total[beside]).max() / 0.3)


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_partition_is_chosen_at_each_start(tmp_path: Path, precision: str, dims: int) -> None:
    script = tmp_path / "arm.py"
    script.write_text(ARM)
    flags = FLAGS[precision]
    _run(script, tmp_path / "whole", dims, False, *flags)
    whole, marks = _only(tmp_path / "whole", "*final*.h5"), _scheduled(tmp_path / "whole")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0] - 1, f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    # a fresh run on the tiles
    _run(script, tmp_path / "tiles", dims, True, *flags)
    tiles = _only(tmp_path / "tiles", "*final*.h5")
    _same(tiles, whole, f"{precision} {dims}D: the tiles against the whole grid")
    assert _named(tiles) == precision and all(data.dtype == DTYPE[precision] for data in _fields(tiles).values())
    # the faces cross the cuts varying, and the cells beside the cuts keep their divergence at
    # the precision's roundoff: four epsilon a step
    for axis in range(dims):
        assert float(np.ptp(_face(_fields(tiles), axis))) > 0.05, f"face {axis} is uniform across the cuts"
    steps, epsilon = _clock(tiles)[0], float(np.finfo(DTYPE[precision]).eps)
    beside = _divergence_beside_the_cuts(_fields(tiles), dims)
    assert beside <= 4.0 * steps * epsilon, f"{precision} {dims}D: the divergence beside the cuts {beside:e} after {steps} steps"
    # whole grid -> tiles -> whole grid, each from the checkpoint the one before wrote
    _run(script, tmp_path / "onto-tiles", dims, True, "--checkpoint", str(marks[0]))
    handed = _scheduled(tmp_path / "onto-tiles")
    assert len(handed) == 1, f"the tiles wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision} {dims}D: the tiles' checkpoint against the whole grid's of the same step")
    _same(_only(tmp_path / "onto-tiles", "*final*.h5"), whole, f"{precision} {dims}D: the tiles resumed from the whole grid's checkpoint")
    _run(script, tmp_path / "back", dims, False, "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "back", "*final*.h5"), whole, f"{precision} {dims}D: whole grid -> tiles -> whole grid")
    assert _named(handed[0]) == precision


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_step_refused_on_the_tiles_resumes_on_the_whole_grid(tmp_path: Path, precision: str) -> None:
    script = tmp_path / "arm.py"
    script.write_text(ARM)
    _run(script, tmp_path / "whole", 2, False, *FLAGS[precision])
    whole, mark = _only(tmp_path / "whole", "*final*.h5"), _scheduled(tmp_path / "whole")[0]
    # a guard that counts every accepted step as severely reduced and ends the run at the first:
    # the step after the checkpoint is attempted on the tiles, refused and restored on each
    done = _run(script, tmp_path / "halted", 2, True, "--checkpoint", str(mark), "--retry-severe-ratio", "1.0", "--retry-sustained-steps", "1", check=False)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "1 consecutive root steps accepted at or below 1 of their candidate timestep" in said, said[-1500:]
    crashed = _only(tmp_path / "halted", "*crashed*.h5")
    with h5py.File(crashed, "r") as f:
        assert bool(f["metadata"].attrs["restartable"]) is True, f"{precision}: the tiles' restored step entry is marked for inspection alone"
    _same(crashed, mark, f"{precision}: the tiles' crash file against the checkpoint the halted step entered from")
    _run(script, tmp_path / "resumed", 2, False, "--checkpoint", str(crashed))
    _same(_only(tmp_path / "resumed", "*final*.h5"), whole, f"{precision}: resumed on the whole grid from the tiles' halted step")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_curved_box_ends_on_the_same_bits_whole_and_cut(tmp_path: Path, precision: str) -> None:
    script = tmp_path / "curved_box.py"
    script.write_text(CURVED)
    finals = {}
    for name, extra in (("whole", {}), ("tiles", {"CURVED_TILES": "2", "CURVED_CUTS": json.dumps([[3], [], []])})):
        cmd = ["-m", "simbi.cli", "run", str(script), "--data-directory", str(tmp_path / name), "--checkpoint-interval", "0.05", *FLAGS[precision]]
        done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=dict(ph.environment(), SYMBI_GPU_OVERSUBSCRIBE="1", **extra))
        assert done.returncode == 0, f"curved {name} {precision} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
        finals[name] = _only(tmp_path / name, "*final*.h5")
    assert _clock(finals["whole"])[0] >= 6
    _same(finals["tiles"], finals["whole"], f"{precision}: the curved box cut along x against the whole box")
    with h5py.File(finals["tiles"], "r") as f:
        stored = {name: f[f"level_0/{name}"][()] for name in _fields(finals["tiles"])}
    steps, epsilon = _clock(finals["tiles"])[0], float(np.finfo(DTYPE[precision]).eps)
    weighted = _weighted_divergence({f"level_0/{name}": data for name, data in stored.items()})
    assert weighted <= 4.0 * steps * epsilon, f"{precision}: the weighted divergence of the cut box {weighted:e} after {steps} steps"


def test_one_grid_hands_no_strip_to_its_halo_transport_and_two_tiles_do(tmp_path: Path) -> None:
    """the strip count a one-grid run reports is the premise of the one-device run: the periodic
    faces of one grid are wrapped by its own ghost fill, and the count moves once the grid is cut"""
    from simbi.simulation.tests.test_field_precision_device import run

    _, whole = run(tmp_path / "whole", "cpu", "f32")
    _, cut = run(tmp_path / "cut", "cpu", "f32", tiles=2)
    assert whole["strips"] == 0, f"one periodic grid handed {whole['strips']} strips to its transport"
    assert cut["strips"] is not None and cut["strips"] > 0, f"two tiles handed {cut['strips']} strips to their transport"
    assert whole["launches"] == cut["launches"] == 0


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_tiles_moving_one_payload_per_neighbor_end_on_the_bits_of_the_strip_tiles(tmp_path: Path, precision: str) -> None:
    arm = tmp_path / "arm.py"
    arm.write_text(ARM)
    strips = _run(arm, tmp_path / "strips", 2, True, *FLAGS[precision])
    batched = _run(arm, tmp_path / "batched", 2, True, *FLAGS[precision], transport="batched")
    assert "halo transport: one payload per strip" in strips.stderr, strips.stderr[-1500:]
    assert "halo transport: one payload per directed neighbor per axis" in batched.stderr, batched.stderr[-1500:]
    final = lambda out: next(out.glob("*final*.h5"))
    fields = _fields(final(tmp_path / "batched"))
    assert all(data.dtype == DTYPE[precision] for data in fields.values()), f"{precision}: the batched tiles store {sorted({str(d.dtype) for d in fields.values()})}"
    assert _clock(final(tmp_path / "batched"))[0] > 3, f"{precision}: the tiles took {_clock(final(tmp_path / 'batched'))[0]} steps"
    _same(final(tmp_path / "batched"), final(tmp_path / "strips"), f"{precision}: one payload per neighbor against one per strip")
    for got, want in zip(_scheduled(tmp_path / "batched"), _scheduled(tmp_path / "strips"), strict=True):
        _same(got, want, f"{precision}: {got.name}, one payload per neighbor against one per strip")
    refused = _run(arm, tmp_path / "refused", 2, True, *FLAGS[precision], check=False, transport="bundled")
    assert refused.returncode != 0 and "SYMBI_HALO_TRANSPORT=\"bundled\"; give strips or batched" in " ".join(refused.stderr.split()), refused.stderr[-1500:]
    assert not list((tmp_path / "refused").glob("*.h5")), f"{precision}: the refused run wrote {sorted(p.name for p in (tmp_path / 'refused').glob('*.h5'))}"

