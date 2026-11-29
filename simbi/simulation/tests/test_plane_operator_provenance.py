# =============================================================================
# test_plane_operator_provenance.py
#
# the plane operator a checkpoint records. a gas storing (v_r, v_z) on the
# cylindrical (r, z) plane writes `cyl_plane = rz` whether its kernels cross the
# length dz or, as the kernels of earlier builds did, the arc r dphi along the
# second axis, so every checkpoint of that layout names the equations that
# evolved it in `metadata/plane_operator`:
# - the opening, the scheduled, the final and the crash checkpoint of the
#   newtonian, the isothermal and the special-relativistic plane in either
#   precision carry `cyl_rz_compact_v1`,
#   and a scheduled or a restartable crash checkpoint resumes to the bits of
#   the uninterrupted run
# - a file of the layout that names no operator, an unknown one, or the known
#   one beside a plane it does not evolve is refused by name before any output,
#   on one grid and on launched workers, and stays readable
# - a state the (r, phi) kernels evolved, relabeled `cyl_plane = rz` as the
#   files of earlier builds are, is refused; a file an earlier build wrote
#   under those kernels is refused the same way where the archive holds one
#   (SIMBI_LEGACY_RZ_CHECKPOINT names it)
# - the (r, phi) disk writes no operator and resumes as it did; the known
#   operator attached to a disk checkpoint is refused
#
# run: pytest -m simulation simbi/simulation/tests/test_plane_operator_provenance.py
# =============================================================================
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_gas import _fields
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

OPERATOR = "cyl_rz_compact_v1"
LAYOUT = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane"
PLANES = {
    "newtonian f64": ("simbi_configs/examples/newtonian/rz_pulse.py", ()),
    "newtonian f32": ("simbi_configs/examples/newtonian/rz_pulse.py", ("--field-precision", "f32")),
    "isothermal f64": ("simbi_configs/examples/isothermal/isothermal_rz_pulse.py", ()),
    "isothermal f32": ("simbi_configs/examples/isothermal/isothermal_rz_pulse.py", ("--field-precision", "f32")),
    "rhd f64": ("simbi_configs/examples/srhd/rhd_rz_pulse.py", ()),
    "rhd f32": ("simbi_configs/examples/srhd/rhd_rz_pulse.py", ("--field-precision", "f32")),
}
DISK = "simbi_configs/examples/newtonian/viscous_disk_cyl.py"
# a gas at rest but for a wave along the second axis on an annulus with reflecting radial walls,
# on the cylindrical chart the environment names: a grid both planes admit
ANNULUS = '''
import math
import os
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime
from simbi.types.typing import InitialStateType


class Annulus(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam(1.4, description="adiabatic index")]
    resolution: Annotated[tuple[int, int], ProblemParam((24, 24), cli=True, description="cells")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(2.0, 3.0), (0.0, 1.0)], description="bounds")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem(os.environ.get("ANNULUS_CHART", "cylindrical")), description="chart")]
    regime: Annotated[Regime, ProblemParam(Regime.NEWTONIAN, description="regime")]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam([BoundaryCondition.REFLECTING] * 2 + [BoundaryCondition.PERIODIC] * 2, description="walls in r, periodic along the second axis"),
    ]
    end_time: Annotated[float, ProblemParam(0.06, cli=True, checkpoint_safe=True, description="end time")]

    def initial_primitive_state(self) -> InitialStateType:
        def gas():
            nr, ns = self.resolution
            for jj in range(ns):
                a = 0.01 * math.sin(2.0 * math.pi * (jj + 0.5) / ns)
                for _ii in range(nr):
                    yield (1.0 + a, 0.0, math.sqrt(1.4) * a, 1.0 + 1.4 * a)

        return gas
'''
RESOLUTION, END_TIME, INTERVAL = "24,24", "0.06", "0.025"


def _run(config: str, out: Path, *flags: str, check: bool = True, chart: str = "cylindrical") -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "simbi.cli", "run", config, "--resolution", RESOLUTION, "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=dict(ph.environment(), ANNULUS_CHART=chart))
    if check:
        assert done.returncode == 0, f"{config} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _said(done) -> str:
    return " ".join((done.stdout + done.stderr).replace("│", " ").split())


def _files(out: Path) -> dict[str, list[Path]]:
    found = sorted(out.glob("*.h5"))
    return {
        "opening": [p for p in found if "000_000" in p.name],
        "final": [p for p in found if "final" in p.name],
        "crashed": [p for p in found if "crashed" in p.name],
        "scheduled": [p for p in found if not any(mark in p.name for mark in ("000_000", "final", "crashed"))],
    }


def _attr(path: Path, name: str):
    with h5py.File(path, "r") as f:
        value = f["metadata"].attrs.get(name)
    return value.decode() if isinstance(value, bytes) else value


def _clock(path: Path) -> tuple[int, float]:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])


def _same(got: Path, want: Path, label: str) -> None:
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and "conserved/den" in a and "conserved/m2" in a, f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _rewritten(source: Path, target: Path, **attrs) -> Path:
    """a copy of `source` with each named metadata attribute set, or removed where `None`"""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)
    with h5py.File(target, "r+") as f:
        for name, value in attrs.items():
            if name in f["metadata"].attrs:
                del f["metadata"].attrs[name]
            if value is not None:
                f["metadata"].attrs[name] = value
    return target


@pytest.fixture(scope="module")
def planes(tmp_path_factory) -> dict[str, Path]:
    """the uninterrupted run of each plane"""
    root = tmp_path_factory.mktemp("plane-operator")
    for name, (config, flags) in PLANES.items():
        _run(config, root / name.replace(" ", "-"), *flags)
    return {name: root / name.replace(" ", "-") for name in PLANES}


@pytest.fixture(scope="module")
def disk(tmp_path_factory) -> Path:
    """the uninterrupted inviscid run of the two-component gas on the (r, phi) disk"""
    out = tmp_path_factory.mktemp("disk-operator") / "disk"
    _run(DISK, out, "--nu", "0.0")
    return out


@pytest.mark.parametrize("name", list(PLANES))
def test_every_checkpoint_of_the_plane_names_its_operator_and_a_scheduled_one_resumes(tmp_path: Path, planes, name: str) -> None:
    config, flags = PLANES[name]
    files = _files(planes[name])
    assert len(files["opening"]) == 1 and len(files["final"]) == 1 and len(files["scheduled"]) == 2, f"{name}: {files}"
    for kind in ("opening", "scheduled", "final"):
        for path in files[kind]:
            assert _attr(path, "plane_operator") == OPERATOR and _attr(path, "cyl_plane") == "rz", f"{name}: {path.name} records the operator {_attr(path, 'plane_operator')!r}"
            with h5py.File(path, "r") as f:
                assert f.attrs["format_version"] in ("2.0", b"2.0"), f"{name}: {path.name} is format {f.attrs['format_version']!r}"
    whole, mark = files["final"][0], files["scheduled"][0]
    assert 0 < _clock(mark)[0] < _clock(whole)[0], f"{name}: the checkpoint at {_clock(mark)} of {_clock(whole)}"
    _run(config, tmp_path / "resumed", "--checkpoint", str(mark))
    resumed = _files(tmp_path / "resumed")
    _same(resumed["final"][0], whole, f"{name}: resumed from a scheduled checkpoint")
    assert all(_attr(path, "plane_operator") == OPERATOR for kind in resumed.values() for path in kind), f"{name}: a resumed run's file names no operator"


@pytest.mark.parametrize("name", ["newtonian f64", "newtonian f32"])
def test_a_crash_checkpoint_of_the_plane_names_its_operator_and_resumes_by_its_restartable_mark(tmp_path: Path, planes, name: str) -> None:
    config, _ = PLANES[name]
    files = _files(planes[name])
    whole, mark = files["final"][0], files["scheduled"][0]
    # a guard that counts every accepted step as severely reduced and ends the run at the first
    halted = _run(config, tmp_path / "halted", "--checkpoint", str(mark), "--retry-severe-ratio", "1.0", "--retry-sustained-steps", "1", check=False)
    crashed = _files(tmp_path / "halted")["crashed"]
    assert halted.returncode != 0 and len(crashed) == 1, _said(halted)[-1500:]
    assert _attr(crashed[0], "plane_operator") == OPERATOR and bool(_attr(crashed[0], "restartable")) is True, f"{name}: the crash file records {_attr(crashed[0], 'plane_operator')!r}, restartable {_attr(crashed[0], 'restartable')!r}"
    _run(config, tmp_path / "resumed", "--checkpoint", str(crashed[0]))
    _same(_files(tmp_path / "resumed")["final"][0], whole, f"{name}: resumed from the crash checkpoint")


def _refused(tmp_path: Path, config: str, checkpoint: Path, named: list[str], launch: bool = True) -> None:
    """the resume of `checkpoint` is refused in the words `named` before any output, on one grid
    and on two launched workers, and the file stays readable"""
    one = _run(config, tmp_path / "one", "--checkpoint", str(checkpoint), check=False)
    said = _said(one)
    assert one.returncode != 0 and all(words in said for words in named), said[-2000:]
    assert not list((tmp_path / "one").glob("*.h5")) if (tmp_path / "one").exists() else True
    if launch:
        args = ["--resolution", RESOLUTION, "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, "--checkpoint", str(checkpoint)]
        launched = ph.launch(config, tmp_path / "two", 2, shape=(2, 1), args=args, env=ph.environment(), expect_ok=False)
        said = " ".join((launched.stdout + launched.stderr).replace("│", " ").split())
        assert launched.returncode != 0 and all(words in said for words in named), said[-2000:]
        assert not launched.files, f"the refused launch wrote {sorted(launched.files)}"
    with h5py.File(checkpoint, "r") as f:
        assert np.isfinite(np.asarray(f["level_0/conserved/den"], dtype=np.float64)).all()


@pytest.mark.parametrize("name", list(PLANES))
def test_a_file_of_the_plane_that_names_no_operator_is_refused(tmp_path: Path, planes, name: str) -> None:
    config, _ = PLANES[name]
    mark = _files(planes[name])["scheduled"][0]
    bare = _rewritten(mark, tmp_path / "bare" / mark.name, plane_operator=None)
    assert _attr(bare, "plane_operator") is None and _attr(bare, "cyl_plane") == "rz"
    _refused(tmp_path, config, bare, [f"{LAYOUT}, resumed from the checkpoint", "records no `plane_operator`", "stays readable"])


def test_a_file_of_the_plane_that_names_an_unknown_operator_is_refused(tmp_path: Path, planes) -> None:
    config, _ = PLANES["newtonian f64"]
    mark = _files(planes["newtonian f64"])["scheduled"][0]
    other = _rewritten(mark, tmp_path / "other" / mark.name, plane_operator="cyl_rz_compact_v0")
    _refused(tmp_path, config, other, ["records `plane_operator = cyl_rz_compact_v0`, an operator this build does not know", "stays readable"])


def test_the_operator_of_the_axial_plane_beside_a_recorded_disk_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "annulus.py"
    script.write_text(ANNULUS)
    _run(str(script), tmp_path / "axial")
    mark = _files(tmp_path / "axial")["scheduled"][0]
    assert _attr(mark, "plane_operator") == OPERATOR
    # the recorded plane selects the disk, whose equations the tag contradicts
    turned = _rewritten(mark, tmp_path / "turned" / mark.name, cyl_plane="rphi")
    _refused(tmp_path, str(script), turned, [f"records `plane_operator = {OPERATOR}`", "the tag contradicts the layout", "stays readable"])


def test_a_state_the_disk_kernels_evolved_and_a_file_labels_as_the_axial_plane_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "annulus.py"
    script.write_text(ANNULUS)
    _run(str(script), tmp_path / "disk", chart="planar_cylindrical")
    _run(str(script), tmp_path / "axial")
    mark, axial = _files(tmp_path / "disk")["scheduled"][0], _files(tmp_path / "axial")["scheduled"][0]
    assert _attr(mark, "cyl_plane") == "rphi" and _attr(mark, "plane_operator") is None and _clock(mark)[0] > 0, f"the disk checkpoint records the plane {_attr(mark, 'cyl_plane')!r} at {_clock(mark)}"
    # the premise: the same rows under the two sets of kernels hold different states
    assert _clock(mark)[0] != _clock(axial)[0] or not np.array_equal(_fields(mark)["conserved/den"], _fields(axial)["conserved/den"]), "the disk and the axial plane evolved the rows alike"
    # the file an earlier build wrote for the (r, z) plane: (r, phi) kernels, `cyl_plane = rz`
    relabeled = _rewritten(mark, tmp_path / "relabeled" / mark.name, cyl_plane="rz")
    _refused(tmp_path, str(script), relabeled, [f"{LAYOUT}, resumed from the checkpoint", "records no `plane_operator`", "(r, phi) kernels", "stays readable"])
    # the tagged file of the axial run resumes
    _run(str(script), tmp_path / "resumed", "--checkpoint", str(axial))
    _same(_files(tmp_path / "resumed")["final"][0], _files(tmp_path / "axial")["final"][0], "the annulus resumed from its tagged checkpoint")


def test_the_disk_writes_no_operator_and_resumes_as_before(tmp_path: Path, disk: Path) -> None:
    files = _files(disk)
    assert all(_attr(path, "plane_operator") is None for kind in files.values() for path in kind), "a disk checkpoint names a plane operator"
    whole, mark = files["final"][0], files["scheduled"][0]
    assert 0 < _clock(mark)[0] < _clock(whole)[0]
    _run(DISK, tmp_path / "resumed", "--nu", "0.0", "--checkpoint", str(mark))
    _same(_files(tmp_path / "resumed")["final"][0], whole, "the disk resumed from an untagged checkpoint")


def test_the_operator_of_the_axial_plane_attached_to_a_disk_checkpoint_is_refused(tmp_path: Path, disk: Path) -> None:
    mark = _files(disk)["scheduled"][0]
    tagged = _rewritten(mark, tmp_path / "tagged" / mark.name, plane_operator=OPERATOR)
    _refused(tmp_path, DISK, tagged, [f"records `plane_operator = {OPERATOR}`", "the tag contradicts the layout", "stays readable"], launch=False)


def test_a_checkpoint_an_earlier_build_evolved_under_the_disk_kernels_is_refused() -> None:
    legacy = os.environ.get("SIMBI_LEGACY_RZ_CHECKPOINT")
    if not legacy:
        pytest.skip("SIMBI_LEGACY_RZ_CHECKPOINT names no archived checkpoint of an earlier build")
    path = Path(legacy)
    assert _attr(path, "cyl_plane") == "rz" and _attr(path, "plane_operator") is None and _clock(path)[0] > 0, f"{path} is no evolved checkpoint of the untagged layout"
    out = path.parent / "refused-resume"
    assert not out.exists()
    cmd = [sys.executable, "-m", "simbi.cli", "run", str(_attr(path, "config_source")), "--resolution", "16,16", "--data-directory", str(out), "--checkpoint", str(path)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=ph.environment())
    said = _said(done)
    assert done.returncode != 0 and "records no `plane_operator`" in said and str(_attr(path, "build_git_sha")) in said, said[-2000:]
    assert not out.exists() or not list(out.glob("*.h5"))
    shutil.rmtree(out, ignore_errors=True)
