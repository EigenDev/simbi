# =============================================================================
# test_field_precision_compare.py
#
# the comparison the one-device precision gate judges its runs with, held on
# the host so a device session spends its time on a comparison known to see:
# - a value grown in a dataset the reference holds at zero is measured, on
#   the scale of the reference's part
# - a value that is not finite on either side is an infinite difference named
#   with its dataset, its side and its index
# - the bit comparison of a seed tells type, shape and bytes apart, the sign
#   of a zero included
# - the whole ladder passes on two host runs of one precision, and a single
#   altered value in one file fails it at the rung of the part that wrote the
#   value, naming the dataset and the cell: the gas and the faces at a matched
#   time, a value that is not finite, a value in a dataset the host holds at
#   zero, a seeded face, and a clock carried past its timestep's rounding.
#   a scheduled checkpoint's clock moved by one rounding passes, the two
#   backends choosing their own timesteps, and so does a landing step moved
#   by a drift of the accumulated time
# usage:
#  pytest simbi/simulation/tests/test_field_precision_compare.py
#  pytest -m simulation simbi/simulation/tests/test_field_precision_compare.py
# =============================================================================
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import test_field_precision_device as gate

GAS, FACE = "conserved/rho", "partition_0/hydro/magnetic/B1/data"


def write(path: Path, datasets: dict[str, np.ndarray]) -> Path:
    with h5py.File(path, "w") as f:
        for name, data in datasets.items():
            f.create_dataset(f"level_0/{name}", data=data)
    return path


def pair(tmp_path: Path, got, want, name: str = GAS, beside: dict | None = None):
    beside = beside or {}
    return write(tmp_path / "got.h5", {name: np.asarray(got), **beside}), write(tmp_path / "want.h5", {name: np.asarray(want), **beside})


def test_a_value_grown_where_the_reference_holds_zero_is_measured_on_the_scale_of_its_part(tmp_path: Path) -> None:
    beside = {"conserved/tau": np.array([4.0, 2.0], dtype=np.float32)}
    got, want = pair(tmp_path, np.array([1.0, 0.0], dtype=np.float32), np.zeros(2, dtype=np.float32), beside=beside)
    assert gate.gap(got, want, "gas") == (0.25, GAS, (0,))


def test_a_value_grown_in_a_part_the_reference_holds_at_zero_is_measured_in_absolute_terms(tmp_path: Path) -> None:
    got, want = pair(tmp_path, np.array([1.0, 0.0], dtype=np.float32), np.zeros(2, dtype=np.float32))
    assert gate.gap(got, want, "gas") == (1.0, GAS, (0,))


@pytest.mark.parametrize("wild", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["candidate", "reference"])
def test_a_value_that_is_not_finite_on_either_side_is_an_infinite_difference_with_its_place(tmp_path: Path, wild: float, side: str) -> None:
    clean, dirty = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), np.array([[1.0, 2.0], [wild, 4.0]], dtype=np.float32)
    got, want = pair(tmp_path, dirty, clean) if side == "candidate" else pair(tmp_path, clean, dirty)
    value, name, at = gate.gap(got, want, "gas")
    assert value == float("inf") and name == f"{GAS} (not finite in the {side})" and at == (1, 0)


def test_a_difference_in_a_nonzero_dataset_is_measured_over_that_dataset_and_placed(tmp_path: Path) -> None:
    got, want = pair(tmp_path, np.array([1.5, 2.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32))
    assert gate.gap(got, want, "gas") == (0.25, GAS, (0,))


def test_the_largest_difference_is_kept_whatever_the_order_of_the_datasets(tmp_path: Path) -> None:
    one = np.array([1.0, 2.0], dtype=np.float32)
    got = write(tmp_path / "got.h5", {"conserved/a": one, "conserved/b": np.array([1.5, 2.0], dtype=np.float32), "conserved/c": one})
    want = write(tmp_path / "want.h5", {"conserved/a": one, "conserved/b": one, "conserved/c": one})
    assert gate.gap(got, want, "gas") == (0.25, "conserved/b", (0,))


def test_the_bit_comparison_tells_bytes_types_and_shapes_apart(tmp_path: Path) -> None:
    faces = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    got, want = pair(tmp_path, faces, faces, name=FACE)
    assert gate.unlike_bits(got, want, "faces") is None
    signed = faces.copy()
    signed[0, 0] = -0.0
    got, want = pair(tmp_path, signed, faces, name=FACE)
    assert gate.gap(got, want, "faces")[0] == 0.0, "the numerical difference of a signed zero is zero: the premise of comparing bytes"
    assert "1 of 4 values, the first at [0, 0]" in gate.unlike_bits(got, want, "faces")
    got, want = pair(tmp_path, faces.astype(np.float64), faces, name=FACE)
    assert "float64(2, 2) against float32(2, 2)" in gate.unlike_bits(got, want, "faces")
    got, want = pair(tmp_path, faces.reshape(4), faces, name=FACE)
    assert "float32(4,) against float32(2, 2)" in gate.unlike_bits(got, want, "faces")


def alter(path: Path, name: str, at: tuple, change) -> None:
    with h5py.File(path, "r+") as f:
        data = f[f"level_0/{name}"]
        held = data[()]
        held[at] = change(held[at])
        data[...] = held


@pytest.mark.simulation
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_the_ladder_passes_on_two_host_runs_and_one_altered_value_fails_it_at_its_own_rung(tmp_path: Path, precision: str) -> None:
    launched = gate.launch(tmp_path, precision, device="cpu", host="cpu")
    seen = gate.survey(launched)
    print(gate.record(seen))
    gate.judge(seen, on_a_device=False)
    root, kind = tmp_path, gate.DTYPE[precision]
    epsilon = float(np.finfo(kind).eps)

    def fails(path: Path, opens: str, names: str, edit) -> None:
        """the ladder over the files with `edit` applied to `path` fails at the rung `opens`, its message holding `names`"""
        kept = path.with_suffix(".kept")
        shutil.copy2(path, kept)
        try:
            edit(path)
            with pytest.raises(AssertionError) as raised:
                gate.judge(gate.survey(launched), on_a_device=False)
            said = str(raised.value)
            assert said.startswith(opens) and names in said, f"altering {path.name} was read as: {said}"
        finally:
            shutil.move(kept, path)

    early, end = gate.final(root / "early_device"), gate.final(root / "device")
    held = gate.fields(gate.final(root / "early_host"))
    gas = sorted(name for name in held if gate.PARTS["gas"](name))
    density = next(name for name in gas if name.endswith("rho"))
    still = [name for name in gas if not held[name].any()]
    assert still, f"no gas dataset of the plane rests at zero in {gas}; the zero-reference rung is vacuous"
    at = (12, 14)
    # a step's worth of the bound is far under one part in a thousand
    fails(early, "[update]", f"{density}{list(at)}", lambda path: alter(path, density, at, lambda value: value * kind(1.001)))
    fails(end, "[faces]", f"{FACE}[10, 12]", lambda path: alter(path, FACE, (10, 12), lambda value: value + kind(1.0e-3)))
    fails(end, "[update]", f"{density} (not finite in the candidate){list(at)}", lambda path: alter(path, density, at, lambda value: kind(np.nan)))
    fails(gate.final(root / "host"), "[update]", f"{density} (not finite in the reference){list(at)}", lambda path: alter(path, density, at, lambda value: kind(np.nan)))
    fails(early, "[update]", f"{still[0]}{list(at)}", lambda path: alter(path, still[0], at, lambda value: kind(1.0e-3)))
    seed = gate.initial(root / "device")
    fails(seed, "[seed]", f"{FACE} differs in 1 of", lambda path: alter(path, FACE, (3, 4), lambda value: np.nextafter(value, kind(np.inf))))

    def retime(path: Path, change) -> None:
        with h5py.File(path, "r+") as f:
            f["level_0"].attrs["time"] = change(float(f["level_0"].attrs["time"]))

    def restep(path: Path, change) -> None:
        with h5py.File(path, "r+") as f:
            f["level_0"].attrs["dt"] = change(float(f["level_0"].attrs["dt"]))

    mark = gate.scheduled(root / "device")[0]
    fails(mark, "[timestep]", "of the step", lambda path: restep(path, lambda dt: dt * 1.001))
    fails(end, "[timestep]", "of the time", lambda path: restep(path, lambda dt: dt + 1.0e-4))
    # the remainder a run lands with is a small part of its time: a drift of the time within the bound moves it by more than the bound of itself
    landing, taken = gate.step_size(early), gate.clock(early)[0]
    nudge = 4.0 * taken * epsilon * float(gate.EARLY_TIME)
    assert nudge / landing > 8.0 * taken * epsilon, f"the landing step {landing} is no small part of the time; the absolute rule is unexercised"
    kept = early.with_suffix(".kept")
    shutil.copy2(early, kept)
    restep(early, lambda dt: dt + nudge)
    gate.judge(gate.survey(launched), on_a_device=False)
    shutil.move(kept, early)
    fails(mark, "[timestep]", "first checkpoint", lambda path: retime(path, lambda time: time * 1.001))
    fails(early, "[timestep]", "compared at one time alone", lambda path: retime(path, lambda time: float(np.nextafter(time, 1.0))))
    # a scheduled checkpoint's clock a rounding of the fields from the host's is the drift two backends are allowed
    kept = mark.with_suffix(".kept")
    shutil.copy2(mark, kept)
    retime(mark, lambda time: time * (1.0 + epsilon))
    drifted = gate.survey(launched)
    assert drifted["rungs"]["first checkpoint"]["clock"][0][1] != drifted["rungs"]["first checkpoint"]["clock"][1][1]
    gate.judge(drifted, on_a_device=False)
    shutil.move(kept, mark)
