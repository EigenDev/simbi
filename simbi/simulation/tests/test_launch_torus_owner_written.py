# =============================================================================
# test_launch_torus_owner_written.py
#
# the checkpoints of the magnetized fishbone-moncrief torus on the excised
# cartesian kerr-schild box, written by the workers that own the data. three
# workers hold six uneven tiles cut at x = 9 and z = 5, 12; under
# SIMBI_CHECKPOINT_WRITERS=owners worker 0 declares the file and closes it,
# and every worker writes the boxes of its own tiles, cells and staggered
# faces, into the one file. the control is the same launch whose blocks all
# travel to worker 0.
# - every worker announces the owner-written mode, and the control announces
#   nothing
# - each of the four files, the opening state, the two scheduled and the end
#   state, holds its field datasets with their file space allocated at
#   declaration, where the control's are allocated at the first write
# - each file equals the control's in every dataset, every attribute and its
#   clock, bit for bit, and no shared temporary remains
# - each worker closes with the positional writes it issued and the field bytes they
#   carried; over the workers the bytes equal the file space of the field datasets of
#   every file written, and the tiles cut along x, the last file axis, take smaller
#   writes than the halves cut along z
# - the frontend reader reads the owner-written end state
# - the first scheduled file resumed by two workers cut at z = 12, each
#   writing its own half, ends on the bits of the control's end state
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_torus_owner_written.py
# =============================================================================
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.reader.io import read_checkpoint
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import HALVES, THREE, TORUS, _go

pytestmark = [pytest.mark.simulation, ph.cpu_only]

ANNOUNCED = re.compile(r"SIMBI launch: worker=(\d+)/(\d+) checkpoint_writers=owners")
WROTE = re.compile(r"SIMBI launch checkpoint writers: worker=(\d+)/(\d+) mode=owners positional_writes=(\d+) payload_bytes=(\d+)")
FACE = "level_0/partition_0/hydro/magnetic/B1/data"
CELL = "level_0/partition_0/hydro/primitives/rho"


def _environment(writers: str | None) -> dict[str, str]:
    env = ph.environment()
    env.pop("SIMBI_CHECKPOINT_WRITERS", None)
    if writers is not None:
        env["SIMBI_CHECKPOINT_WRITERS"] = writers
    return env


def _files(out: Path) -> list[Path]:
    return [_only(out, "*000_000*.h5"), *_scheduled(out), _only(out, "*final*.h5")]


def _allocated_at_declaration(path: Path, name: str) -> bool:
    with h5py.File(path, "r") as f:
        dataset = f[name]
        assert dataset.chunks is None and dataset.compression is None, f"{name} of {path.name} is stored in chunks"
        return dataset.id.get_create_plist().get_alloc_time() == h5py.h5d.ALLOC_TIME_EARLY


def _field_bytes(path: Path) -> int:
    """the file space of the datasets allocated at declaration: the ones the owners fill"""
    total = 0

    def gather(name: str, node) -> None:
        nonlocal total
        if isinstance(node, h5py.Dataset) and node.id.get_create_plist().get_alloc_time() == h5py.h5d.ALLOC_TIME_EARLY:
            total += node.id.get_storage_size()

    with h5py.File(path, "r") as f:
        f.visititems(gather)
    return total


def _writes(text: str, workers: int) -> tuple[int, int]:
    """the positional writes and the payload bytes of a launch, summed over its workers"""
    found = WROTE.findall(text)
    assert sorted((worker, of) for worker, of, _, _ in found) == [(str(worker), str(workers)) for worker in range(workers)], text[-3000:]
    assert all(int(writes) > 0 and int(payload) > 0 for _, _, writes, payload in found), found
    return sum(int(writes) for _, _, writes, _ in found), sum(int(payload) for _, _, _, payload in found)


def _datasets(path: Path) -> dict[str, tuple]:
    """every dataset of the file by its path: its type, its shape and its bytes"""
    found: dict[str, tuple] = {}

    def gather(name: str, node) -> None:
        if isinstance(node, h5py.Dataset):
            found[name] = (str(node.dtype), node.shape, np.asarray(node[()]).tobytes())

    with h5py.File(path, "r") as f:
        f.visititems(gather)
    return found


def _attributes(path: Path) -> dict[str, object]:
    """every attribute of every group and dataset, by its path, in comparable form"""
    found: dict[str, object] = {}

    def gather(name: str, node) -> None:
        for key, value in node.attrs.items():
            found[f"{name}@{key}"] = np.asarray(value).tobytes() if isinstance(value, np.ndarray) else value

    with h5py.File(path, "r") as f:
        gather("", f)
        f.visititems(gather)
    return found


def test_three_workers_of_uneven_tiles_each_write_their_own_boxes_of_the_one_file(tmp_path: Path) -> None:
    script, three, along_z = tmp_path / "torus.py", tmp_path / "three.toml", tmp_path / "z.toml"
    script.write_text(TORUS)
    three.write_text(THREE)
    along_z.write_text(HALVES(2))

    sent = _go("launch", script, tmp_path / "sent", "--layout", str(three), env=_environment(None))
    assert ANNOUNCED.findall(sent.stdout + sent.stderr) == [], "the control announced owner-written checkpoints"
    owned = _go("launch", script, tmp_path / "owned", "--layout", str(three), env=_environment("owners"))
    assert sorted(ANNOUNCED.findall(owned.stdout + owned.stderr)) == [(str(worker), "3") for worker in range(3)], (owned.stdout + owned.stderr)[-3000:]

    assert WROTE.findall(sent.stdout + sent.stderr) == [], "the control reported owner writes"

    control, written = _files(tmp_path / "sent"), _files(tmp_path / "owned")
    assert len(control) == 4 and [p.name for p in written] == [p.name for p in control], f"{[p.name for p in written]} against {[p.name for p in control]}"
    assert 0 == _clock(control[0])[0] < _clock(control[1])[0] < _clock(control[2])[0] < _clock(control[3])[0], [_clock(p) for p in control]
    for got, want in zip(written, control):
        for name in (CELL, FACE):
            assert _allocated_at_declaration(got, name), f"{name} of {got.name} took its file space at the first write: the coordinator wrote it"
            assert not _allocated_at_declaration(want, name), f"{name} of the control's {want.name} took its file space at declaration"
        _same(got, want, f"{got.name} written by its owners against the one sent to worker 0")
        everything, sent_everything = _datasets(got), _datasets(want)
        assert sorted(everything) == sorted(sent_everything) and len(everything) > 0, f"{got.name}: datasets {sorted(set(everything) ^ set(sent_everything))} on one side alone"
        unequal = [name for name in everything if everything[name] != sent_everything[name]]
        assert unequal == [], f"{got.name}: {unequal} differ from the single writer's"
        a, b = _attributes(got), _attributes(want)
        assert sorted(a) == sorted(b), f"{got.name}: attributes {sorted(set(a) ^ set(b))} on one side alone"
        assert a == b, f"{got.name}: attributes {[key for key in a if a[key] != b[key]]} differ"
    leftovers = sorted(p.name for p in (tmp_path / "owned").iterdir() if ".tmp." in p.name)
    assert leftovers == [], f"the owner-written launch left {leftovers}"
    assert sorted(p.name for p in (tmp_path / "owned").glob("*.h5")) == sorted(p.name for p in control)

    # every field byte of the four files left one of the three writers once
    writes, payload = _writes(owned.stdout + owned.stderr, 3)
    assert payload == sum(_field_bytes(p) for p in written) > 0, f"{payload} bytes written against {[_field_bytes(p) for p in written]} of field space"

    # the frontend reader on the owner-written end state
    read = read_checkpoint(str(written[-1]))
    assert read.is_ok(), read.error

    # the first scheduled file resumed under another partition, each half writing itself
    turned = _go("launch", script, tmp_path / "turned", "--layout", str(along_z), "--checkpoint", str(written[1]), env=_environment("owners"))
    assert sorted(ANNOUNCED.findall(turned.stdout + turned.stderr)) == [(str(worker), "2") for worker in range(2)]
    end = _only(tmp_path / "turned", "*final*.h5")
    assert _allocated_at_declaration(end, FACE)
    _same(end, control[-1], "the owner-written checkpoint resumed under the cut along z against the control's end state")
    resumed = sorted((tmp_path / "turned").glob("*.h5"))
    turned_writes, turned_payload = _writes(turned.stdout + turned.stderr, 2)
    assert turned_payload == sum(_field_bytes(p) for p in resumed), f"{turned_payload} bytes written against {[p.name for p in resumed]}"
    # a box of a half cut along z spans x whole and is one write or a few; a tile cut at x = 9 takes one write per row
    assert payload / writes < 24 * 8 < turned_payload / turned_writes, f"{payload / writes:.0f} bytes a write on the x cut, {turned_payload / turned_writes:.0f} on the z cut"
    print(
        f"TORUS OWNER WRITTEN: {[p.name for p in written]} at {[_clock(p) for p in written]}, {os.path.getsize(written[-1])} bytes each end state; "
        f"{writes} writes of {payload} bytes on the x cut, {turned_writes} of {turned_payload} on the z cut"
    )


def test_an_unknown_writer_name_is_refused_before_the_launch_starts(tmp_path: Path) -> None:
    script, three = tmp_path / "torus.py", tmp_path / "three.toml"
    script.write_text(TORUS)
    three.write_text(THREE)
    done = _go("launch", script, tmp_path / "refused", "--layout", str(three), env=_environment("everyone"), check=False)
    assert done.returncode != 0 and "SIMBI_CHECKPOINT_WRITERS=everyone" in done.stdout + done.stderr, (done.stdout + done.stderr)[-3000:]
    assert not list((tmp_path / "refused").glob("*.h5")) if (tmp_path / "refused").exists() else True
