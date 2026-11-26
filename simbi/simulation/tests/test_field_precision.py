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
# - a registered census, recorded by the double-precision run, is refused by
#   name on a single-precision run and launch ahead of any output
# - a run that stops short marks its `.crashed` file the same way in each
#   precision: a step the retry guard refuses is restored, the file holds the
#   checkpoint the run resumed from bit for bit and a restart of it reaches the
#   uninterrupted run; a failed timestep estimate leaves a file a restart refuses
# - the same contract on a curved background: relativistic MHD on the 3D
#   cartesian schwarzschild kerr-schild box (HLLE, contact CT, ideal gas),
#   whose stored faces carry a field with zero weighted divergence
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


def _halted(out: Path, checkpoint: Path, *flags: str) -> tuple[str, Path]:
    """the report and the `.crashed` file of a resume that stops short"""
    done = _run(out, "--checkpoint", str(checkpoint), *flags, check=False)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0, f"the resume of {checkpoint.name} with {flags} ran to its end:\n{said[-800:]}"
    assert not list(out.glob("*final*.h5")), "a run that stopped short published a final checkpoint"
    crashed = sorted(out.glob("*crashed*.h5"))
    assert len(crashed) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5'))}"
    return said, crashed[0]


def _restartable(path: Path) -> bool | None:
    with h5py.File(path, "r") as f:
        mark = f["metadata"].attrs.get("restartable")
    return None if mark is None else bool(mark)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_step_the_retry_guard_refuses_leaves_a_crash_file_a_restart_continues(runs, tmp_path: Path, precision: str) -> None:
    part, whole = runs[precision]["part"], runs[precision]["whole"]
    # a guard that counts every accepted step as severely reduced and ends the run at the first:
    # the step after the checkpoint is attempted, refused and restored
    said, crashed = _halted(tmp_path / "halted", part, "--retry-severe-ratio", "1.0", "--retry-sustained-steps", "1")
    assert "1 consecutive root steps accepted at or below 1 of their candidate timestep" in said, said[-1500:]
    assert _clock(part)[0] > 2 and _clock(part) != _clock(whole), "the halted step is the run's first or its last"
    assert _restartable(crashed) is True, f"{precision}: the restored step entry is marked restartable = {_restartable(crashed)}"
    assert _named(crashed) == precision
    _same_bits(crashed, part, f"{precision}: the crash file against the checkpoint the halted step entered from")
    # the crash file resumes under the run's own guard to the uninterrupted run's bits
    _run(tmp_path / "resumed", "--checkpoint", str(crashed))
    _same_bits(_final(tmp_path / "resumed"), whole, f"{precision}: resumed from the halted step's entry")


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_failed_timestep_estimate_leaves_a_crash_file_a_restart_refuses(runs, tmp_path: Path, precision: str) -> None:
    part = runs[precision]["part"]
    poisoned = _copy(part, tmp_path / "poisoned" / part.name)
    with h5py.File(poisoned, "r+") as f:
        pressure = f["level_0/partition_0/hydro/primitives/pre"]
        values = pressure[()]
        values[tuple(extent // 2 for extent in values.shape)] = np.nan
        pressure[...] = values
    said, crashed = _halted(tmp_path / "halted", poisoned)
    assert "invalid cfl dt" in said, said[-1500:]
    assert _clock(crashed) == _clock(part), f"{precision}: a step was taken on the failed estimate: {_clock(crashed)}"
    assert _restartable(crashed) is False, f"{precision}: the state of a failed estimate is marked restartable = {_restartable(crashed)}"
    said = _refused(tmp_path / "again", crashed)
    assert "restartable = false" in said, said[-1500:]


# the cartesian kerr-schild box outside the horizon of a hole of mass 0.2: a smooth moving gas and
# a field along x whose face values make the metric-weighted face flux uniform along x
CURVED = """
import json
import math
import os
from functools import partial
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver
from simbi.types.input import Spacetime

LO, HI, MASS, B0 = 1.2, 2.2, 0.2, 0.1


class CurvedBox(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]
    resolution: Annotated[tuple[int, int, int], ProblemParam((8, 8, 8), cli=True, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(LO, HI), (LO, HI), (LO, HI)], description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.RMHD, description="physics regime")]
    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.SCHWARZSCHILD_KS, description="background spacetime")]
    schwarzschild_mass: Annotated[float, ProblemParam(MASS, description="mass of the hole")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLE, description="numerical solver")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.OUTFLOW], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(0.12, cli=True, checkpoint_safe=True, description="end time")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("CURVED_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("CURVED_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    def initial_primitive_state(self):
        ni, nj, nk = self.resolution
        d = (HI - LO) / ni
        s = 2.0 * math.pi

        def gas_state():
            for kk in range(nk):
                for jj in range(nj):
                    for ii in range(ni):
                        x, y, z = (LO + (c + 0.5) * d for c in (ii, jj, kk))
                        yield (1.0 + 0.2 * math.sin(s * x), 0.1 * math.sin(s * y), 0.1 * math.sin(s * z), 0.1 * math.sin(s * x), 0.5)

        def b_field(axis):
            for kk in range(nk + (axis == 2)):
                for jj in range(nj + (axis == 1)):
                    for ii in range(ni + (axis == 0)):
                        if axis != 0:
                            yield 0.0
                            continue
                        # the x face at (x_face, y_center, z_center): sqrt(det gamma) = sqrt(1 + 2M/r)
                        x, y, z = LO + ii * d, LO + (jj + 0.5) * d, LO + (kk + 0.5) * d
                        yield B0 / math.sqrt(1.0 + 2.0 * MASS / math.sqrt(x * x + y * y + z * z))

        return (gas_state, partial(b_field, 0), partial(b_field, 1), partial(b_field, 2))
"""


def _curved(script: Path, out: Path, *flags: str) -> subprocess.CompletedProcess:
    cmd = ["-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--checkpoint-interval", "0.05", *flags]
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=ph.environment())
    assert done.returncode == 0, f"{' '.join(cmd)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return done


def _weighted_divergence(fields: dict[str, np.ndarray], n: int = 8) -> float:
    """the largest metric-weighted divergence of the stored faces over the largest weighted face
    value, in double precision: the weight of a face is sqrt(1 + 2M/r) at its center"""
    lo, d, mass = 1.2, 1.0 / n, 0.2
    total, scale = np.zeros((n, n, n)), 0.0
    for axis in range(3):
        face = np.asarray(fields[f"level_0/partition_0/hydro/magnetic/B{axis + 1}/data"], dtype=np.float64)
        # storage order is (z, y, x); the faces of `axis` are one longer along it
        coords = [lo + (np.arange(n + (ax == axis)) + (0.0 if ax == axis else 0.5)) * d for ax in range(3)]
        z, y, x = np.meshgrid(coords[2], coords[1], coords[0], indexing="ij")
        weighted = face * np.sqrt(1.0 + 2.0 * mass / np.sqrt(x * x + y * y + z * z))
        scale = max(scale, float(np.abs(weighted).max()))
        total += np.diff(weighted, axis=2 - axis)
    return float(np.abs(total).max() / scale)


def test_the_curved_box_runs_in_both_precisions_and_resumes_in_its_checkpoints(tmp_path: Path) -> None:
    script = tmp_path / "curved_box.py"
    script.write_text(CURVED)
    _curved(script, tmp_path / "wide")
    _curved(script, tmp_path / "narrow", "--field-precision", "f32")
    narrow, wide = _final(tmp_path / "narrow"), _final(tmp_path / "wide")
    steps = _clock(narrow)[0]
    assert steps >= 6 and _clock(wide)[0] == steps, f"the curved box took {steps} and {_clock(wide)[0]} steps"
    for path, precision in ((narrow, "f32"), (wide, "f64")):
        fields = _fields(path)
        governed = _governed(fields)
        assert all(data.dtype == DTYPE[precision] for data in governed.values()) and _named(path) == precision
        epsilon = float(np.finfo(DTYPE[precision]).eps)
        # the faces moved and kept the weighted divergence at roundoff: four epsilon a step
        initial = _fields(sorted(path.parent.glob("*000_000*.h5"))[0])
        assert (initial[FACES[0].replace("B1", "B2")] != fields[FACES[0].replace("B1", "B2")]).any(), f"{precision}: the transverse faces never moved"
        assert _weighted_divergence(fields) <= 4.0 * steps * epsilon, f"{precision}: weighted divergence {_weighted_divergence(fields):e} after {steps} steps"
    # the two precisions' pressures agree to accumulated single-precision rounding
    a, b = _governed(_fields(narrow)), _governed(_fields(wide))
    name = next(key for key in b if key.endswith("primitives/pre"))
    gap = float(np.abs(a[name].astype(np.float64) - b[name]).max() / np.abs(b[name]).max())
    assert 1.0e3 * np.finfo(np.float64).eps < gap <= 8.0 * steps * np.finfo(np.float32).eps, f"the curved pressures differ by {gap:e} after {steps} steps"
    # a scheduled single-precision checkpoint resumes with no flag to the uninterrupted bits
    part = sorted(p for p in (tmp_path / "narrow").glob("*.h5") if "final" not in p.name and "000_000" not in p.name)[0]
    assert 0 < _clock(part)[0] < steps
    _curved(script, tmp_path / "resumed", "--checkpoint", str(part))
    _same_bits(_final(tmp_path / "resumed"), narrow, "the curved box resumed in single precision")


CENSUSED = '''
import simbi.expression as expr
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang as Base


class CensusedVortex(Base):
    @property
    def census_expressions(self):
        g = expr.ExprGraph()
        return [expr.Census(name="mass", axes=[], values={"mass": expr.density(g) * expr.cell_volume(g)}).serialize()]
'''


def test_a_census_on_single_precision_fields_is_refused_by_name_on_a_run_and_on_a_launch(tmp_path: Path) -> None:
    """the vortex with a registered census: the double-precision run records it, and the
    single-precision run and launch are refused by the name of the census ahead of any output"""
    script = tmp_path / "censused_vortex.py"
    script.write_text(CENSUSED)
    common = ["--resolution", f"{RESOLUTION[0]},{RESOLUTION[1]},1", "--end-time", "0.02", "--checkpoint-interval", "1e9"]

    def run(out: Path, *flags: str) -> subprocess.CompletedProcess:
        cmd = ["-m", "simbi.cli", "run", str(script), "--data-directory", str(out), *common, *flags]
        return subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=ph.environment())

    # the premise: the same problem runs in double precision and records the census
    admitted = run(tmp_path / "f64")
    assert admitted.returncode == 0, f"{admitted.stdout[-1500:]}\n{admitted.stderr[-3000:]}"
    with h5py.File(_final(tmp_path / "f64"), "r") as f:
        assert len(f["census/mass/time"]) > 0, "the double-precision run recorded no census row"

    refusal = "field_precision = f32 with a registered reduction"
    refused = run(tmp_path / "f32", "--field-precision", "f32")
    said = " ".join((refused.stdout + refused.stderr).replace("│", " ").split())
    assert refused.returncode != 0 and refusal in said and "runs in f64" in said, said[-1500:]
    assert not (tmp_path / "f32").exists() or not list((tmp_path / "f32").glob("*.h5")), "the refused run wrote a checkpoint"

    launched = ph.launch(script, tmp_path / "launched", workers=2, shape=(2, 1), args=[*common, "--field-precision", "f32"], env=ph.environment(), expect_ok=False,
                         label="a census on single-precision workers")
    said = " ".join((launched.stdout + launched.stderr).replace("│", " ").split())
    assert launched.returncode != 0 and refusal in said and "runs in f64" in said, said[-1500:]
    assert not launched.files, f"the refused launch wrote {sorted(launched.files)}"

