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
# a resumed launch that halts on a failed timestep estimate before accepting a
# step reports no accepted step and the checkpoint's clock, and its crash file
# holds that clock, for inspection alone.
# the placement is free at each start: the plane cut into four uneven tiles
# (70, 30, 80 and 76 columns) is held by three workers under one owner map,
# where the troubled tile and its clean neighbor sit on two workers and the
# cut at column 70 lies inside one worker, and resumed under another, where
# those two tiles share a worker and the cut at column 70 crosses the link; the
# chain whole grid -> first map -> second map ends on the whole grid's bits.
# a stage rejected on one worker is replayed by every worker, in each precision,
# to the bits of the clean launch whose step is capped at the replay's
# timestep, on one worker and on three uneven ones; the files of the
# single-precision arm hold f32 fields and staggered faces.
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
FIELDS = re.compile(
    r"SIMBI launch fields: worker=(?P<worker>\d+)/\d+ precision=(?P<precision>\w+) troubled_exchanges=(?P<exchanges>\d+) neighbor_corrections=(?P<neighbor>\d+) "
    r"troubled_cells=(?P<troubled>\d+) frozen_cells=(?P<frozen>\d+) halo_frames_sent=(?P<frames>\d+) halo_payload_bytes_sent=(?P<bytes>\d+)"
)
# four uneven tiles along x, and two owner maps over three workers: under the first the cut at
# column 100, beside the troubled column, lies between workers 0 and 1 and the cut at column 70
# inside worker 0; under the second the cut at column 100 lies inside worker 2 and the cut at
# column 70 between workers 1 and 2
CUTS = [[70, 100, 180], []]
OWNERS = {"first": [0, 0, 1, 2], "second": [1, 2, 2, 0]}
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


def _reports(done: subprocess.CompletedProcess) -> dict[int, dict]:
    """each worker's own report of its march: its precision as text, its counts as integers"""
    out = {}
    for match in FIELDS.finditer(done.stdout + done.stderr):
        fields = match.groupdict()
        out[int(fields.pop("worker"))] = {key: value if key == "precision" else int(value) for key, value in fields.items()}
    return out


def _placed(path: Path, owner: list[int]) -> Path:
    """the layout of the four tiles of `CUTS` on three workers under `owner`"""
    cuts = ", ".join("[" + ", ".join(str(c) for c in axis) + "]" for axis in CUTS)
    path.write_text(f"[execution]\nworkers = 3\n\n[partition]\ncuts = [{cuts}]\nowner = {owner}\n\n[checkpoint]\nstaging_mb = 1\n")
    return path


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
    # the same energy transport must be active on both sides of the handoff
    for path in (marks[0], _only(tmp_path / "launched", "*final*.h5")):
        with h5py.File(path, "r") as checkpoint:
            meta = checkpoint["metadata"].attrs
            assert meta["timestepping"] == "rk2" and meta["field_precision"] == precision
            assert bool(meta["poynting_energy_flux"]) == (precision == "f64")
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
        reports = _reports(done)
        assert sorted(reports) == [0, 1], f"the workers' reports: {reports}\n{done.stderr[-3000:]}"
        assert reports[0]["precision"] == reports[1]["precision"] == "f32", f"the workers held {reports}"
        assert reports[0]["troubled"] > 0 and reports[0]["exchanges"] > 0, f"no troubled cell on the worker left of the cut: {reports[0]}"
        assert reports[1]["troubled"] == 0, f"the worker right of the cut holds troubled cells of its own: {reports[1]}"
        assert reports[1]["neighbor"] > 0, f"the worker right of the cut ran no correction on a clean tile: {reports[1]}"
        assert reports[0]["frozen"] == reports[1]["frozen"] == 0, f"cells froze: {reports}"
        assert reports[0]["frames"] > 0 and reports[0]["bytes"] % 4 == 0


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_resumed_launch_halted_before_its_first_step_names_the_checkpoints_clock(tmp_path: Path, shock, precision: str) -> None:
    script, layout = shock
    _whole(script, tmp_path / "whole", *FLAGS[precision])
    mark = _scheduled(tmp_path / "whole")[0]
    step, time = _clock(mark)
    assert step > 2 and time > 0.005, f"the checkpoint stands at step {step}, t = {time}"
    # worker 1 reports a failed timestep estimate at the first step of the resumed march
    out = tmp_path / "halted"
    done = _launch(script, out, layout, "--checkpoint", str(mark), env=dict(ph.environment(), SIMBI_FABRIC_INJECT="bad_cfl:1:0"), check=False)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0 and "invalid CFL candidate" in said, said[-2000:]
    exits = {int(worker): int(code) for worker, code in EXIT.findall(done.stdout + done.stderr)}
    assert sorted(exits) == [0, 1] and all(code != 0 for code in exits.values()), f"the workers exited {exits}"
    # no step was accepted in this launch, and the stores stand at the checkpoint's time
    # no step of this launch, at the iteration of the series the checkpoint stands at
    assert f"crashed — 0 steps, t = {time:.4f} — iteration {step} —" in said, f"{precision}: the summary of a halt at step {step}, t = {time}:\n{said[-2000:]}"
    assert "t = 0.0000" not in said, f"{precision}: the summary names time zero:\n{said[-2000:]}"
    crashed = _only(out, "*crashed*.h5")
    assert _clock(crashed) == (step, time), f"{precision}: the crash file stands at {_clock(crashed)}"
    with h5py.File(crashed, "r") as f:
        assert bool(f["metadata"].attrs["restartable"]) is False, f"{precision}: the state of a failed estimate is marked restartable"
    assert not list(out.glob("*final*.h5"))


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_the_owner_map_changes_on_restart_over_three_workers(tmp_path: Path, shock, precision: str) -> None:
    script, _ = shock
    flags = FLAGS[precision]
    _whole(script, tmp_path / "whole", *flags)
    whole, marks = _only(tmp_path / "whole", "*final*.h5"), _scheduled(tmp_path / "whole")
    assert len(marks) == 3, f"checkpoints at {[_clock(p) for p in marks]}"
    first, second = (_placed(tmp_path / f"{name}.toml", owner) for name, owner in OWNERS.items())
    # a fresh launch under the first map
    fresh = _launch(script, tmp_path / "fresh", first, *flags)
    _same(_only(tmp_path / "fresh", "*final*.h5"), whole, f"{precision}: three workers against the whole grid")
    # whole grid -> first map -> second map, each from the checkpoint the one before wrote
    one = _launch(script, tmp_path / "under-first", first, "--checkpoint", str(marks[0]))
    handed = _scheduled(tmp_path / "under-first")
    assert len(handed) == 2, f"the first map wrote {[p.name for p in handed]}"
    _same(handed[0], marks[1], f"{precision}: the first map's checkpoint against the whole grid's of the same step")
    two = _launch(script, tmp_path / "under-second", second, "--checkpoint", str(handed[0]))
    later = _scheduled(tmp_path / "under-second")
    assert len(later) == 1, f"the second map wrote {[p.name for p in later]}"
    _same(later[0], marks[2], f"{precision}: the second map's checkpoint against the whole grid's of the same step")
    final = _only(tmp_path / "under-second", "*final*.h5")
    _same(final, whole, f"{precision}: whole grid -> first owner map -> second owner map")
    steps, epsilon = _clock(final)[0], float(np.finfo(DTYPE[precision]).eps)
    assert _divergence(final) <= 4.0 * steps * epsilon, f"{precision}: face divergence {_divergence(final):e} after {steps} steps"
    if precision == "f32":
        # the premises, from the workers' own reports. under the first map worker 0 holds the
        # troubled tile, and worker 1, clean, corrects on the flag that crosses the link
        for name, done in (("fresh", fresh), ("resumed under the first map", one)):
            reports = _reports(done)
            assert sorted(reports) == [0, 1, 2] and all(r["precision"] == "f32" and r["frozen"] == 0 and r["frames"] > 0 for r in reports.values()), f"{name}: {reports}"
            assert reports[0]["troubled"] > 0 and reports[1]["troubled"] == 0 and reports[2]["troubled"] == 0, f"{name}: the troubled cells sit off worker 0: {reports}"
            assert reports[1]["neighbor"] > 0, f"{name}: worker 1 ran no correction on a clean tile: {reports}"
        # under the second map worker 2 holds the troubled tile and its clean neighbor: the flag
        # reaches the clean tile by a copy inside the worker
        reports = _reports(two)
        assert sorted(reports) == [0, 1, 2] and all(r["precision"] == "f32" and r["frozen"] == 0 and r["frames"] > 0 for r in reports.values()), f"second map: {reports}"
        assert reports[2]["troubled"] > 0 and reports[0]["troubled"] == 0 and reports[1]["troubled"] == 0, f"second map: the troubled cells sit off worker 2: {reports}"
        assert reports[2]["neighbor"] > 0, f"second map: worker 2 ran no correction on its clean tile: {reports}"
        # the cut between two tiles of one worker moves by a copy inside the worker and the other
        # cuts over the link, in the same exchanges: a worker holding two adjacent tiles sends the
        # link what a worker holding one tile sends (measured 2177 frames each over the fresh
        # run), and twice that where its two tiles share no cut
        frames = {worker: report["frames"] for worker, report in _reports(fresh).items()}
        assert frames[0] == frames[1] == frames[2], f"first map: halo frames {frames}"
        apart = _reports(_launch(script, tmp_path / "apart", _placed(tmp_path / "apart.toml", [0, 1, 0, 2]), *flags))
        assert apart[0]["frames"] == 2 * frames[0] and apart[1]["frames"] == frames[1], f"tiles 0 and 2 on one worker: {apart}, against {frames}"
        _same(_only(tmp_path / "apart", "*final*.h5"), whole, "f32: a worker holding two tiles that share no cut")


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


REJECTED_STEP = 3


def _injected(script: Path, out: Path, precision: str, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    """the streams launched to the step after the rejected one under the injected fault when given"""
    args = ["--max-steps", str(REJECTED_STEP + 1), "--checkpoint-interval", "1e9", *FLAGS[precision]]
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_is_replayed_in_each_precision_to_the_capped_clean_launch(tmp_path: Path, shock, precision: str) -> None:
    """the launch stops after the step whose last stage one worker rejects. every worker counts
    the rejection, the replay runs on a reduced timestep, and the fields, the staggered faces and
    the clock equal the clean launch whose step is capped at that timestep, which no rollback
    touched"""
    script, _ = shock
    steps = REJECTED_STEP + 1
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=(1, 1))
    assert clean.reports() == {0: (steps, 0)}, f"{precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=(1, 1))
    assert one.reports() == {0: (steps, 1)}, f"{precision}: (steps, rejections) per worker {one.reports()}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(one.final).values()), f"{precision}: the replayed run stores another precision"
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{precision}: the rejection left the timestep unreduced; the replay is never exercised"
    a, b = _fields(clean.final), _fields(one.final)
    assert any(a[name].tobytes() != b[name].tobytes() for name in a), f"{precision}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=(1, 1))
    assert capped.reports() == {0: (steps, 0)}, f"{precision}: the capped control rejected a step"
    _same(one.final, capped.final, f"{precision}: one worker, a rejected stage against the capped clean launch")
    three = _injected(script, tmp_path / "three", precision, 3, f"reject:1:{REJECTED_STEP}:1", cuts=[[70, CUT], []])
    assert three.reports() == {w: (steps, 1) for w in range(3)}, f"{precision}: (steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    _same(three.final, capped.final, f"{precision}: three uneven workers, a rejected stage against the capped clean launch")

