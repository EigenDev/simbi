# =============================================================================
# test_field_precision.py
#
# field precision as a property of a run, through the ordinary `simbi run`:
# the relativistic orszag-tang vortex, an ideal magnetized gas on a periodic
# plane whose staggered field varies along both axes.
# - a fresh run holds its fields in f64; `--field-precision f32` holds them in
#   f32. each writes standard checkpoints whose field datasets (conserved,
#   saved primitives, staggered faces) are stored in the run's precision and
#   whose metadata names it
# - in each precision a scheduled checkpoint of the run, resumed with no
#   precision flag, continues in the checkpoint's precision and reaches the
#   uninterrupted run's bits at the same accepted step and clock; the face divergence, computed here from the
#   stored faces, stays at the precision's roundoff
# - the project reader opens the single-precision output and returns the
#   seeded density
# - the stored datasets are the authority: a file with no named precision
#   resumes in the precision of its datasets; a name against its datasets, a
#   face stored in another precision, and a precision asked against the
#   checkpoint's are each refused by name with nothing written
# - a run outside the single-precision scope is refused by name
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision.py
# =============================================================================
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph

pytestmark = [pytest.mark.simulation, ph.cpu_only]

CONFIG = "simbi_configs/examples/srmhd/rmhd_orszag_tang.py"
RESOLUTION = (24, 20)
# the run's end and the spacing of its scheduled checkpoints: two fall inside the run, each
# written at the accepted step that first passes its time
END_TIME, INTERVAL = "0.25", "0.1"
GAMMA = 5.0 / 3.0
DTYPE = {"f32": np.float32, "f64": np.float64}
FACES = ("level_0/partition_0/hydro/magnetic/B1/data", "level_0/partition_0/hydro/magnetic/B2/data")


def _run(out: Path, *flags: str, check: bool = True) -> subprocess.CompletedProcess:
    """`simbi run` of the vortex to `END_TIME` with its scheduled checkpoints in `out`"""
    cmd = ["-m", "simbi.cli", "run", CONFIG, "--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]},1", "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=ph.environment())
    if check:
        assert done.returncode == 0, f"{' '.join(cmd)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return done


def _final(out: Path) -> Path:
    found = sorted(out.glob("*final*.h5"))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.iterdir()) if out.exists() else 'nothing'}"
    return found[0]


def _scheduled(out: Path) -> Path:
    """the first scheduled checkpoint of a run: past the initial state, ahead of the final one"""
    found = sorted(p for p in out.glob("*.h5") if "final" not in p.name and "000_000" not in p.name)
    assert len(found) == 2, f"{out} holds {sorted(p.name for p in out.iterdir())}"
    return found[0]


def _fields(path: Path) -> dict[str, np.ndarray]:
    """every dataset of the first level, by its path"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(f"level_0/{name}", item[()]) if isinstance(item, h5py.Dataset) else None)
    return out


def _governed(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state, the saved primitives and the faces"""
    return {name: data for name, data in fields.items() if "/conserved/" in name or "/primitives/" in name or "/magnetic/" in name and name.endswith("/data")}


def _clock(path: Path) -> tuple[int, float]:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])


def _named(path: Path) -> str | None:
    with h5py.File(path, "r") as f:
        named = f["metadata"].attrs.get("field_precision")
    return None if named is None else (named.decode() if isinstance(named, bytes) else str(named))


def _divergence(fields: dict[str, np.ndarray]) -> float:
    """the largest face divergence of the stored faces times the cell width, over the field's
    scale, in double-precision arithmetic: storage order is (y, x), the faces of axis d one
    longer along d"""
    bx, by = (np.asarray(fields[name], dtype=np.float64) for name in FACES)
    assert bx.shape == (RESOLUTION[1], RESOLUTION[0] + 1) and by.shape == (RESOLUTION[1] + 1, RESOLUTION[0]), f"face shapes {bx.shape} and {by.shape}"
    dx, dy = 1.0 / RESOLUTION[0], 1.0 / RESOLUTION[1]
    div = (bx[:, 1:] - bx[:, :-1]) + (by[1:, :] - by[:-1, :]) * (dx / dy)
    return float(np.abs(div).max() / np.abs(bx).max())


def _same_bits(got: Path, want: Path, label: str) -> None:
    a, b = _governed(_fields(got)), _governed(_fields(want))
    assert sorted(a) == sorted(b) and a, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, dict[str, Path]]:
    """in each precision: the whole run, its first scheduled checkpoint, and the resume of that
    checkpoint with no precision flag"""
    root = tmp_path_factory.mktemp("field-precision")
    out = {}
    for precision, flags in (("f64", ()), ("f32", ("--field-precision", "f32"))):
        whole, resumed = root / f"{precision}-whole", root / f"{precision}-resumed"
        _run(whole, *flags)
        part = _scheduled(whole)
        _run(resumed, "--checkpoint", str(part))
        out[precision] = {"whole": _final(whole), "part": part, "resumed": _final(resumed), "initial": sorted(whole.glob("*000_000*.h5"))[0]}
    return out


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_run_stores_its_fields_in_its_precision_and_resumes_bit_for_bit(runs, precision: str) -> None:
    files = runs[precision]
    for name in ("whole", "part", "resumed", "initial"):
        governed = _governed(_fields(files[name]))
        assert any("/magnetic/" in key for key in governed) and any("/primitives/" in key for key in governed) and any("/conserved/" in key for key in governed), sorted(governed)
        wrong = {key: str(data.dtype) for key, data in governed.items() if data.dtype != DTYPE[precision]}
        assert not wrong, f"{precision} {name}: datasets stored in another type: {wrong}"
        assert _named(files[name]) == precision, f"{precision} {name}: the file names {_named(files[name])}"
    # the checkpoint is an accepted step inside the run, and the run moved on from it
    (mid, mid_time), (end, end_time) = _clock(files["part"]), _clock(files["whole"])
    assert 2 < mid < end - 3 and 0.0 < mid_time < end_time == float(END_TIME), f"checkpoint at step {mid} (t = {mid_time}) of {end} (t = {end_time})"
    part, whole = _governed(_fields(files["part"])), _governed(_fields(files["whole"]))
    assert any((part[name] != whole[name]).any() for name in part), "the run stood still past its checkpoint; the comparison is empty"
    _same_bits(files["resumed"], files["whole"], f"{precision}: resumed against uninterrupted")
    # the staggered field moved, and its divergence stays at the precision's roundoff: four
    # epsilon a step over the steps taken, as the stage fold's own gate bounds it
    initial, final = _fields(files["initial"]), _fields(files["whole"])
    assert any((initial[name] != final[name]).any() for name in FACES), "the faces never moved; the divergence gate measures the seed"
    epsilon = float(np.finfo(DTYPE[precision]).eps)
    assert _divergence(final) <= 4.0 * end * epsilon, f"{precision}: face divergence {_divergence(final):e} after {end} steps"


def test_the_two_precisions_are_two_runs_of_one_state(runs) -> None:
    narrow, wide = _governed(_fields(runs["f32"]["whole"])), _governed(_fields(runs["f64"]["whole"]))
    assert sorted(narrow) == sorted(wide)
    gap = max(float(np.abs(narrow[name].astype(np.float64) - wide[name]).max() / max(np.abs(wide[name]).max(), 1e-300)) for name in wide if "/conserved/den" in name or name.endswith("primitives/pre"))
    # a few single-precision roundings a step, summed over the steps; and far from double roundoff
    steps = _clock(runs["f64"]["whole"])[0]
    assert 1.0e3 * np.finfo(np.float64).eps < gap <= 8.0 * steps * np.finfo(np.float32).eps, f"the two precisions differ by {gap:e} after {steps} steps"


def test_the_reader_opens_the_single_precision_output_and_returns_the_seeded_density(runs) -> None:
    from simbi.reader import read_simulation

    data = read_simulation(str(runs["f32"]["initial"]))
    rho = np.asarray(data.get_field("rho"))
    assert rho.size >= RESOLUTION[0] * RESOLUTION[1]
    # the vortex is seeded at the uniform density gamma^2; the saved primitive is the density
    # the recovery returns from the moving gas's conserved state, in single precision: the seed
    # to a few units in its last place
    assert rho.dtype == np.float32, f"the reader returned {rho.dtype} for a single-precision field"
    off = float(np.abs(rho.astype(np.float64) - GAMMA**2).max())
    assert off <= 4.0 * np.finfo(np.float32).eps * GAMMA**2, f"the reader returned densities in [{rho.min()}, {rho.max()}] for the seeded {GAMMA**2}"
    assert abs(float(data.metadata.time)) == 0.0


def _refused(out: Path, checkpoint: Path, *flags: str) -> str:
    """the report of a resume that must be refused with nothing written"""
    done = _run(out, "--checkpoint", str(checkpoint), *flags, check=False)
    assert done.returncode != 0, f"the resume of {checkpoint.name} with {flags} ran:\n{done.stdout[-800:]}"
    written = sorted(p.name for p in out.glob("*.h5")) if out.exists() else []
    assert not written, f"a refused resume wrote {written}"
    return " ".join((done.stdout + done.stderr).replace("│", " ").split())


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def test_a_precision_asked_against_the_checkpoints_is_refused_before_any_output(runs, tmp_path: Path) -> None:
    said = _refused(tmp_path / "wide-on-narrow", runs["f32"]["part"], "--field-precision", "f64")
    assert "field_precision = f64" in said and "stored as f32" in said and "level_0/conserved/den" in said, said[-1500:]
    said = _refused(tmp_path / "narrow-on-wide", runs["f64"]["part"], "--field-precision", "f32")
    assert "field_precision = f32" in said and "stored as f64" in said, said[-1500:]
    # the same request as the checkpoint's is the checkpoint's run
    _run(tmp_path / "same", "--checkpoint", str(runs["f32"]["part"]), "--field-precision", "f32")
    _same_bits(_final(tmp_path / "same"), runs["f32"]["whole"], "an explicit f32 resume of an f32 checkpoint")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_file_that_names_no_precision_resumes_in_the_precision_of_its_datasets(runs, tmp_path: Path, precision: str) -> None:
    untagged = _copy(runs[precision]["part"], tmp_path / "untagged" / runs[precision]["part"].name)
    with h5py.File(untagged, "r+") as f:
        del f["metadata"].attrs["field_precision"]
    assert _named(untagged) is None
    _run(tmp_path / "resumed", "--checkpoint", str(untagged))
    _same_bits(_final(tmp_path / "resumed"), runs[precision]["whole"], f"an untagged {precision} checkpoint")
    assert _named(_final(tmp_path / "resumed")) == precision


def test_a_name_against_the_stored_datasets_is_refused(runs, tmp_path: Path) -> None:
    lying = _copy(runs["f32"]["part"], tmp_path / "lying" / runs["f32"]["part"].name)
    with h5py.File(lying, "r+") as f:
        f["metadata"].attrs["field_precision"] = "f64"
    said = _refused(tmp_path / "out", lying)
    assert "field_precision names f64" in said and "stored as f32" in said and "disagree" in said, said[-1500:]


def test_a_face_stored_in_another_precision_is_refused_by_its_path(runs, tmp_path: Path) -> None:
    mixed = _copy(runs["f32"]["part"], tmp_path / "mixed" / runs["f32"]["part"].name)
    face = FACES[1]
    with h5py.File(mixed, "r+") as f:
        values = f[face][()].astype(np.float64)
        del f[face]
        f.create_dataset(face, data=values)
    with h5py.File(mixed, "r") as f:
        assert f[face].dtype == np.float64 and f["level_0/conserved/den"].dtype == np.float32
    said = _refused(tmp_path / "out", mixed)
    assert face in said and "f32" in said and "f64" in said, said[-1500:]


def test_a_run_outside_the_single_precision_scope_is_refused_by_name(tmp_path: Path) -> None:
    cmd = ["-m", "simbi.cli", "run", "simbi_configs/examples/newtonian/kh.py", "--resolution", "32,32", "--data-directory", str(tmp_path / "kh"), "--end-time", "0.01", "--field-precision", "f32"]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=600, env=ph.environment())
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "field_precision = f32 with the newtonian regime" in said and "runs in f64" in said, said[-1500:]
    assert not list((tmp_path / "kh").glob("*.h5")) if (tmp_path / "kh").exists() else True
