# =============================================================================
# test_field_precision_launch.py
#
# field precision on launched workers, through `simbi run` and `simbi launch`
# with two real CPU processes. the flow is two opposed relativistic magnetized
# streams on a periodic plane of 256 by 8 cells, colliding at column 226: under
# the contact edge field the first-order correction fires in column 99 alone,
# 127 columns behind the collision. the launch cuts the plane at column 100 into
# workers of 100 and 156 columns, so the troubled column is the left worker's
# last, the corrected face is the one the two workers share, and the worker
# right of it, clean throughout, corrects on the flag that crosses the cut.
# in each precision
# - a fresh launch ends on the bits of the run on the whole grid
# - the whole grid's scheduled checkpoint resumes on the two workers, the
#   checkpoint the workers then write equals the whole grid's of the same step
#   and resumes on the whole grid, and the chain ends on the uninterrupted
#   run's accepted step, clock, fields and staggered faces
# in single precision the workers' own report shows the premise: the troubled
# cells sit on the worker left of the cut and the worker right of it ran
# corrections on a clean tile, with no cell frozen; the files hold f32 fields.
# a worker holding its fields in the other precision is refused at the
# handshake by that name: both processes exit failing and nothing is written.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_launch.py
# =============================================================================
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import _layout, bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

CELLS = (256, 8)
CUT = 100
# three scheduled checkpoints fall inside the run of about 57 steps
END_TIME, INTERVAL = "0.022", "0.006"
DTYPE = {"f32": np.float32, "f64": np.float64}
FLAGS = {"f64": (), "f32": ("--field-precision", "f32")}
FIELDS = re.compile(r"SIMBI launch fields: worker=(\d+)/2 precision=(\w+) troubled_exchanges=(\d+) neighbor_corrections=(\d+) troubled_cells=(\d+) frozen_cells=(\d+) halo_frames_sent=(\d+) halo_payload_bytes_sent=(\d+)")
EXIT = re.compile(r"launch: worker (\d+) exit (-?\d+)")

SHOCK = '''
from functools import partial
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver
NX, NY, COLLIDE = 256, 8, 226


class Shock(SimbiProblem):
    """two opposed magnetized streams colliding at column COLLIDE of a periodic plane"""

    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]
    resolution: Annotated[tuple[int, int, int], ProblemParam((NX, NY, 1), description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0), (0.0, 1.0)], description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime.RMHD, description="physics regime")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLD, description="numerical solver")]
    plm_theta: Annotated[float, ProblemParam(1.5, description="limiter slope")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.PERIODIC], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(0.06, cli=True, checkpoint_safe=True, description="end time")]

    def initial_primitive_state(self):
        def gas_state():
            for _ in range(NY):
                for ii in range(NX):
                    behind = (ii + NX - COLLIDE) % NX >= NX // 2
                    yield (1.0, 0.98 if behind else -0.97, 0.0, 0.0, 1.0e-4)

        def b_field(axis):
            for _ in range(NY + (axis == 1)):
                for _ in range(NX + (axis == 0)):
                    yield 0.2 if axis == 1 else 0.0

        return (gas_state, partial(b_field, 0), partial(b_field, 1), partial(b_field, 2))
'''


def _command(kind: str, script: Path, out: Path, *flags: str) -> list[str]:
    return [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]


def _whole(script: Path, out: Path, *flags: str) -> None:
    done = subprocess.run(_command("run", script, out, *flags), capture_output=True, text=True, timeout=900, env=ph.environment())
    assert done.returncode == 0, f"the whole grid {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"


def _launch(script: Path, out: Path, layout: Path, *flags: str, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run(_command("launch", script, out, "--layout", str(layout), *flags), capture_output=True, text=True, timeout=900, env=env or ph.environment())
    if check:
        assert done.returncode == 0, f"the launch {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _only(out: Path, pattern: str) -> Path:
    found = sorted(out.glob(pattern))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5')) if out.exists() else 'nothing'}"
    return found[0]


def _scheduled(out: Path) -> list[Path]:
    return sorted(p for p in out.glob("*.h5") if "final" not in p.name and "000_000" not in p.name and "crashed" not in p.name)


def _fields(path: Path) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state, the saved primitives and the faces"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None)
    return {name: data for name, data in out.items() if name.startswith("conserved/") or "/primitives/" in name or "/magnetic/" in name and name.endswith("/data")}


def _clock(path: Path) -> tuple[int, float]:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])


def _same(got: Path, want: Path, label: str) -> None:
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and any("/magnetic/" in name for name in a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _divergence(path: Path) -> float:
    """the largest face divergence of the stored faces times the x cell width, over the field's
    scale, in double precision: storage order is (y, x), the faces of an axis one longer along it"""
    fields = _fields(path)
    bx, by = (np.asarray(fields[f"partition_0/hydro/magnetic/B{axis}/data"], dtype=np.float64) for axis in (1, 2))
    assert bx.shape == (CELLS[1], CELLS[0] + 1) and by.shape == (CELLS[1] + 1, CELLS[0]), f"face shapes {bx.shape} and {by.shape}"
    div = (bx[:, 1:] - bx[:, :-1]) + (by[1:, :] - by[:-1, :]) * (CELLS[1] / CELLS[0])
    return float(np.abs(div).max() / 0.2)


@pytest.fixture
def shock(tmp_path: Path) -> tuple[Path, Path]:
    script = tmp_path / "shock.py"
    script.write_text(SHOCK)
    return script, _layout(tmp_path / "two.toml", workers=2, cuts=[[CUT], []])


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_corrected_face_crosses_the_worker_cut_and_the_partition_changes_on_restart(tmp_path: Path, shock, precision: str) -> None:
    script, layout = shock
    flags = FLAGS[precision]
    _whole(script, tmp_path / "whole", *flags)
    whole, marks = _only(tmp_path / "whole", "*final*.h5"), _scheduled(tmp_path / "whole")
    assert len(marks) == 3 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(marks[2])[0] < _clock(whole)[0] - 1, f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(whole).values())
    # a fresh launch on the two workers
    _launch(script, tmp_path / "launched", layout, *flags)
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: the two workers against the whole grid")
    # whole grid -> two workers -> whole grid, each from the checkpoint the one before wrote
    done = _launch(script, tmp_path / "onto-workers", layout, "--checkpoint", str(marks[0]))
    handed = _scheduled(tmp_path / "onto-workers")
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision}: the workers' checkpoint against the whole grid's of the same step")
    _same(_only(tmp_path / "onto-workers", "*final*.h5"), whole, f"{precision}: the workers resumed from the whole grid's checkpoint")
    _whole(script, tmp_path / "back", "--checkpoint", str(handed[0]))
    final = _only(tmp_path / "back", "*final*.h5")
    _same(final, whole, f"{precision}: whole grid -> two workers -> whole grid")
    # the faces of the chain's end keep their divergence at the precision's roundoff: four epsilon a step
    steps, epsilon = _clock(final)[0], float(np.finfo(DTYPE[precision]).eps)
    assert _divergence(final) <= 4.0 * steps * epsilon, f"{precision}: face divergence {_divergence(final):e} after {steps} steps"
    if precision == "f32":
        # the premise, from the resumed workers' own report: the troubled cells sit left of the
        # cut, the worker right of it corrected clean tiles, and no cell froze
        reports = {int(m[0]): m for m in FIELDS.findall(done.stdout + done.stderr)}
        assert sorted(reports) == [0, 1], f"the workers' reports: {reports}\n{done.stderr[-3000:]}"
        (_, held0, exchanges0, _, troubled0, frozen0, frames0, bytes0), (_, held1, _, neighbor1, _, frozen1, _, _) = reports[0], reports[1]
        assert held0 == held1 == "f32", f"the workers held {held0} and {held1}"
        assert int(troubled0) > 0 and int(exchanges0) > 0, f"no troubled cell on the worker left of the cut: {reports[0]}"
        assert int(reports[1][4]) == 0, f"the worker right of the cut holds troubled cells of its own: {reports[1]}"
        assert int(neighbor1) > 0, f"the worker right of the cut ran no correction on a clean tile: {reports[1]}"
        assert int(frozen0) == int(frozen1) == 0, f"cells froze: {reports}"
        assert int(frames0) > 0 and int(bytes0) % 4 == 0


def test_a_worker_holding_another_precision_is_refused_at_the_handshake(tmp_path: Path, shock) -> None:
    script, layout = shock
    out = tmp_path / "mismatched"
    done = _launch(script, out, layout, "--field-precision", "f32", env=dict(ph.environment(), SIMBI_FABRIC_INJECT="precision:1"), check=False)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0, f"a launch of mismatched workers ran:\n{said[-1500:]}"
    assert "field precision disagreement" in said and "f32" in said and "f64" in said, said[-3000:]
    exits = {int(worker): int(code) for worker, code in EXIT.findall(done.stdout + done.stderr)}
    assert sorted(exits) == [0, 1] and all(code != 0 for code in exits.values()), f"the workers exited {exits}:\n{said[-2000:]}"
    assert not list(out.glob("*.h5")) if out.exists() else True, f"mismatched workers wrote {sorted(p.name for p in out.glob('*.h5'))}"
    assert "SIMBI launch fields" not in said, "a worker of the mismatched pair marched"
