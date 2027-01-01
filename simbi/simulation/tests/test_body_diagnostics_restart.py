# =============================================================================
# test_body_diagnostics_restart.py
#
# the body diagnostics table across a restart, on every driver that writes it:
# one grid, host tiles and launched workers, each unrefined and with one fine
# level. the table stamps a sample's clock with nine significant digits and a
# checkpoint stores the same clock in full, so the stamp of a checkpoint's own
# sample lies a little above or a little below the checkpoint's clock.
# - a run resumed from the checkpoint of its table's last sample keeps that
#   sample and adds one row per body for every later step: its table is the
#   uninterrupted run's, byte for byte, whichever way the stamp rounded;
# - a run resumed with no table, or with a table that ends one step before the
#   checkpoint, writes the restart clock's sample once for each body, and every
#   later row is the uninterrupted run's, byte for byte;
# - a table that continues past the restart clock is refused as a runtime
#   error naming the table's path, its last stamp and the restart clock in
#   full: the table keeps its bytes, the output directory receives no
#   checkpoint, and launched workers each exit on their own within the bound,
#   the coordinator's peer stating the coordinator's reason;
# - a run with bodies and no cadence, and a run with a cadence and no bodies,
#   keep no table: a file of that name in the output directory keeps its bytes.
# the two-wall fixture puts two rows in every sample; the refined fixture
# carries one body under one fine level. every run is held to the route its
# case names: one grid or host tiles by the run's plan line, a launched
# session by each worker's startup line.
#
# run: pytest -m simulation simbi/simulation/tests/test_body_diagnostics_restart.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_bodies import VARIANTS

pytestmark = pytest.mark.simulation

LOGGED = '''

def _wall_at(x, y):
    return ImmersedBodyConfig(capability=BodyCapability.RIGID, mass=0.0, radius=0.3, position=(x, y), velocity=(0.0, 0.0),
                              rigid=RigidProperties(inertia=1.0, apply_no_slip=True, k_eta_n=50.0, k_eta_t=50.0,
                                                    shape=Shape.box((x, y, 0.0), (0.1, 0.1, 1.0))))


class LoggedWalls(NewtonianOrszagTang):
    """two box walls on the magnetized grid, a body diagnostics row for each at every step"""
    diagnostic_interval: Annotated[float, ProblemParam(1.0e-9, description="body diagnostics cadence")]

    @computed_field
    @property
    def immersed_bodies(self) -> list:
        return [_wall_at(0.25, 0.5), _wall_at(0.75, 0.5)]


class LoggedRefinedPrimary(RefinedPrimary):
    """the gravitating primary under one fine level, a body diagnostics row at every step"""
    diagnostic_interval: Annotated[float, ProblemParam(1.0e-9, description="body diagnostics cadence")]


class LoggedGas(NewtonianOrszagTang):
    """the magnetized grid with a body diagnostics cadence and no body"""
    diagnostic_interval: Annotated[float, ProblemParam(1.0e-9, description="body diagnostics cadence")]
'''

TABLE = "diagnostics.dat"
# a launched refusal ends well inside this bound: the two-worker launches of this file finish in
# a few seconds, a worker that waited on a silent peer would hold its 600 s session deadline, and
# the local launcher ends the survivors of a failure after 5 s
BOUND = 60.0
# the refusal as a run prints it, with all whitespace removed: the launcher's traceback wraps the
# line at its console width, inside the path and the numbers alike
REFUSAL = re.compile(r"RuntimeError:(/\S+?)recordst=([-+.e\d]+)beyondtherestartclockt=([-+.e\d]+):appendingwouldsplice")
# the error the coordinator's peer ends on, in the same form: the fabric names worker zero as the
# one that aborted and carries its refusal whole. a peer whose coordinator exits without a word
# reports a disconnection, which holds no path and no clock
PEER = re.compile(
    r"RuntimeError:fabric:WorkerId\(0\)aborted\(\w+\):(/\S+?)recordst=([-+.e\d]+)beyondtherestartclockt=([-+.e\d]+):appendingwouldsplice"
)

# the line a run in one process prints for its route under SIMBI_EXPLAIN_PLAN=1, and the line each
# launched worker prints as its session starts: the session of a refined run ends it with
# `refined=1`, the session of an unrefined run with its run thread
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) .*? refinement=(\S+)")
SESSION = re.compile(r"SIMBI launch startup: worker=(\d+)/2 drain=.*? (refined=1|run_thread=\w+)\n")


@dataclass(frozen=True)
class Driver:
    problem: str
    resolution: tuple
    # the checkpoint cadence, below every step the fixture takes, so each step publishes a file
    interval: float
    # one grid (1), host tiles (2), or two launched workers (0)
    tiles: int
    # whether the fixture carries a fine level
    refined: bool
    bodies: int
    # a step whose stamp lies above its clock, and one whose stamp lies below it
    up: int
    down: int

    @property
    def launched(self) -> bool:
        return self.tiles == 0


WALLS = dict(problem="LoggedWalls", resolution=(32, 32, 1), interval=0.0013, refined=False, bodies=2, up=1, down=3)
PRIMARY = dict(problem="LoggedRefinedPrimary", resolution=(64, 64), interval=0.01, refined=True, bodies=1, up=2, down=1)
DRIVERS = {
    "one-grid": Driver(tiles=1, **WALLS),
    "host-tiles": Driver(tiles=2, **WALLS),
    "launched": Driver(tiles=0, **WALLS),
    "refined-grid": Driver(tiles=1, **PRIMARY),
    "refined-host-tiles": Driver(tiles=2, **PRIMARY),
    "refined-launched": Driver(tiles=0, **PRIMARY),
}


@dataclass
class Outcome:
    returncode: int
    # everything the run printed
    text: str
    # the exit code of every launched worker; empty for a run in one process
    exits: dict[int, int]
    elapsed: float


@pytest.fixture
def variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "variants.py").write_text(VARIANTS + LOGGED)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "variants.py"


def _march(variants: Path, driver: Driver, out: Path, steps: int, checkpoint: Path | None = None, expect_ok: bool = True) -> Outcome:
    """the driver's fixture to root iteration `steps`, fresh or resumed from `checkpoint`, a
    checkpoint published at every step. the run is held to the driver's route, whether it
    completes or is refused"""
    start = time.monotonic()
    if driver.launched:
        script = variants.parent / f"launched_{driver.problem.lower()}.py"
        script.write_text(f"from variants import {driver.problem} as Base\n\n\nclass Launched{driver.problem}(Base):\n    pass\n")
        args = ["--max-steps", str(steps), "--checkpoint-interval", repr(driver.interval),
                "--resolution", ",".join(str(r) for r in driver.resolution)]
        if checkpoint is not None:
            args += ["--checkpoint", str(checkpoint)]
        run = ph.launch(script, out, workers=2, shape=(2, 1), args=args, env=ph.environment(None), expect_ok=expect_ok, timeout=BOUND)
        text = run.stdout + run.stderr
        sessions = sorted((int(worker), ending == "refined=1") for worker, ending in SESSION.findall(text))
        assert sessions == [(0, driver.refined), (1, driver.refined)], (
            f"{driver.problem} launched: the sessions (worker, refined) are {sessions}:\n{text[-3000:]}"
        )
        return Outcome(run.returncode, text, run.exits, time.monotonic() - start)
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from variants import {driver.problem}\n"
        "resumed = {'checkpoint_file': sys.argv[4]} if len(sys.argv) > 4 else {}\n"
        f"p = {driver.problem}(gpus={driver.tiles}, resolution={driver.resolution!r}, data_directory=sys.argv[1], **resumed)\n"
        f"p.checkpoint_interval = {driver.interval!r}\n"
        "runner.run(p, compute_mode=sys.argv[2], max_steps=int(sys.argv[3]))\n"
    )
    argv = [str(out), ph.BACKEND, str(steps)] + ([str(checkpoint)] if checkpoint is not None else [])
    # host tiles beyond the visible devices share them
    env = dict(os.environ, SYMBI_GPU_OVERSUBSCRIBE="1", SIMBI_EXPLAIN_PLAN="1")
    label = f"{driver.problem} on {driver.tiles} device(s)"
    done = ph.python(ph.snippet_args(snippet, *argv), label, timeout=BOUND, env=env, devices=driver.tiles, check=expect_ok)
    text = done.stdout + done.stderr
    route = ("single-grid" if driver.tiles == 1 else "host-tiles", str(driver.tiles), "on" if driver.refined else "off")
    assert PLAN.findall(text) == [route], f"{label}: the run's plan lines name {PLAN.findall(text)}, the route is {route}:\n{text[-3000:]}"
    return Outcome(done.returncode, text, {}, time.monotonic() - start)


def _clock(path: Path) -> tuple[int, float]:
    """the root iteration and the clock a checkpoint stores"""
    with h5py.File(path, "r") as f:
        attrs = f["level_0"].attrs
        return int(attrs["iteration"]), float(attrs["time"])


def _final(out: Path) -> Path:
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _scheduled(out: Path, step: int) -> tuple[Path, float]:
    """the scheduled checkpoint of root iteration `step` and its clock"""
    found = {}
    for path in out.glob("*.h5"):
        if "final" not in path.name:
            iteration, clock = _clock(path)
            found[iteration] = (path, clock)
    assert step in found, f"no scheduled checkpoint of step {step} in {out}: steps {sorted(found)}"
    return found[step]


def _rows(payload: bytes) -> list[tuple[float, int]]:
    """the stamp and the body of every data row, in file order"""
    fields = [line.split() for line in payload.splitlines()]
    return [(float(f[0]), int(f[1])) for f in fields if f and not f[0].startswith(b"#")]


def _stamp(clock: float) -> float:
    """the value the table records for a clock: nine significant digits"""
    return float(f"{clock:.8e}")


def _assert_samples(rows: list[tuple[float, int]], samples: int, bodies: int, label: str) -> None:
    """`samples` samples at increasing stamps, each one row per body in body order"""
    assert [body for _, body in rows] == list(range(bodies)) * samples, f"{label}: {len(rows)} rows for {samples} samples of {bodies} bodies"
    stamps = [stamp for stamp, _ in rows[::bodies]]
    assert all(a < b for a, b in zip(stamps, stamps[1:])), f"{label}: the sample stamps {stamps} do not increase"
    for ii in range(samples):
        assert {stamp for stamp, _ in rows[ii * bodies:(ii + 1) * bodies]} == {stamps[ii]}, f"{label}: sample {ii} carries two stamps"


def _body_count(path: Path) -> int:
    with h5py.File(path, "r") as f:
        return int(f["bodies/position"].shape[0])


@pytest.mark.parametrize("rounding", ["up", "down"])
@pytest.mark.parametrize("driver", list(DRIVERS))
def test_a_run_resumed_at_its_last_sample_continues_the_uninterrupted_table(tmp_path: Path, variants: Path, driver: str, rounding: str) -> None:
    d = DRIVERS[driver]
    step = getattr(d, rounding)
    # a run capped one step past the checkpoint leaves the checkpoint's own sample as its table's
    # tail: the capping step publishes the final checkpoint alone
    _march(variants, d, tmp_path / "first", step + 1)
    saved = (tmp_path / "first" / TABLE).read_bytes()
    checkpoint, clock = _scheduled(tmp_path / "first", step)
    stamp = _stamp(clock)
    before = _rows(saved)
    # premises: the checkpoint and the table's tail are the same step of the same run, every body
    # has a row in every sample, and the stamp departs from the clock in the stated direction by
    # far more than the 32 machine epsilons within which two clocks compare equal
    assert _body_count(checkpoint) == d.bodies, f"{driver}: the checkpoint holds {_body_count(checkpoint)} bodies"
    _assert_samples(before, step + 1, d.bodies, f"{driver}: the first run's table")
    assert before[-1][0] == stamp, f"{driver}: the table ends at {before[-1][0]!r}, the checkpoint's stamp is {stamp!r}"
    assert (stamp > clock) if rounding == "up" else (stamp < clock), f"{driver}: step {step} stamps {clock!r} as {stamp!r}, not rounded {rounding}"
    assert abs(stamp - clock) > 1.0e3 * sys.float_info.epsilon * clock, f"{driver}: the stamp {stamp!r} equals the clock {clock!r} to roundoff"

    out = tmp_path / "resumed"
    out.mkdir()
    (out / TABLE).write_bytes(saved)
    _march(variants, d, out, step + 3, checkpoint)
    after = (out / TABLE).read_bytes()
    assert _clock(_final(out))[0] == step + 3, f"{driver}: the resumed run ended at step {_clock(_final(out))[0]}"

    _march(variants, d, tmp_path / "whole", step + 3)
    want = _rows((tmp_path / "whole" / TABLE).read_bytes())
    _assert_samples(want, step + 3, d.bodies, f"{driver}: the uninterrupted table")
    got = _rows(after)
    assert after.startswith(saved), f"{driver}: the resumed run rewrote the rows it found"
    assert [s for s, _ in got].count(stamp) == d.bodies, (
        f"{driver}: {[s for s, _ in got].count(stamp)} rows at the restart stamp {stamp!r} for {d.bodies} bodies: {got}"
    )
    assert got == want, f"{driver}: the resumed table's samples {got} depart from the uninterrupted run's {want}"
    assert after == (tmp_path / "whole" / TABLE).read_bytes(), f"{driver}: the resumed table departs from the uninterrupted run's in a value"


@pytest.mark.parametrize("table", ["absent", "one-step-earlier"])
@pytest.mark.parametrize("driver", list(DRIVERS))
def test_a_run_resumed_past_its_table_writes_the_restart_sample_once(tmp_path: Path, variants: Path, driver: str, table: str) -> None:
    d = DRIVERS[driver]
    step = d.up
    # a run capped at the step samples through the step before it and publishes the capping step
    # as its final checkpoint
    _march(variants, d, tmp_path / "first", step)
    saved = (tmp_path / "first" / TABLE).read_bytes()
    checkpoint = _final(tmp_path / "first")
    iteration, clock = _clock(checkpoint)
    stamp = _stamp(clock)
    before = _rows(saved)
    # premise: the checkpoint is the capping step and the table ends one sample before it
    assert iteration == step, f"{driver}: the final checkpoint is step {iteration}"
    _assert_samples(before, step, d.bodies, f"{driver}: the first run's table")
    assert before[-1][0] < stamp, f"{driver}: the table's tail {before[-1][0]!r} reaches the checkpoint's stamp {stamp!r}"

    out = tmp_path / "resumed"
    out.mkdir()
    if table == "one-step-earlier":
        (out / TABLE).write_bytes(saved)
    _march(variants, d, out, step + 3, checkpoint)
    after = (out / TABLE).read_bytes()
    assert _clock(_final(out))[0] == step + 3, f"{driver}: the resumed run ended at step {_clock(_final(out))[0]}"

    _march(variants, d, tmp_path / "whole", step + 3)
    want = _rows((tmp_path / "whole" / TABLE).read_bytes())
    _assert_samples(want, step + 3, d.bodies, f"{driver}: the uninterrupted table")
    got = _rows(after)
    assert [s for s, _ in got].count(stamp) == d.bodies, (
        f"{driver}: {[s for s, _ in got].count(stamp)} rows at the restart stamp {stamp!r} for {d.bodies} bodies: {got}"
    )
    if table == "one-step-earlier":
        assert after.startswith(saved), f"{driver}: the resumed run rewrote the rows it found"
        assert got == want, f"{driver}: the resumed table's samples {got} depart from the uninterrupted run's {want}"
    else:
        # a fresh table opens at the restart clock: the uninterrupted run's samples from that step on
        assert got == want[step * d.bodies:], f"{driver}: the fresh table's samples {got} depart from the uninterrupted run's {want[step * d.bodies:]}"
    # include the step that supplied the checkpoint's force and torque
    whole = (tmp_path / "whole" / TABLE).read_bytes().splitlines()[1:]
    resumed = after.splitlines()[1:]
    assert len(whole) == (step + 3) * d.bodies
    if not d.refined:
        fields = whole[step * d.bodies].split()
        assert float(fields[8]) != 0 and float(fields[13]) != 0
    start = 0 if table == "one-step-earlier" else step * d.bodies
    assert resumed == whole[start:], f"{driver}: restart changed the body reactions"


@pytest.mark.parametrize("driver", list(DRIVERS))
def test_unreadable_diagnostics_stops_every_participant(tmp_path: Path, variants: Path, driver: str) -> None:
    d = DRIVERS[driver]
    out = tmp_path / "blocked"
    path = out / TABLE
    path.mkdir(parents=True)
    run = _march(variants, d, out, 3, expect_ok=False)
    assert run.returncode != 0, run.text[-2000:]
    compact = "".join(run.text.split())
    assert "RuntimeError" in compact and str(path) in compact
    assert "PanicException" not in compact and "panickedat" not in compact
    assert path.is_dir() and not list(out.glob("*.h5"))
    if d.launched:
        assert sorted(run.exits) == [0, 1] and all(code > 0 for code in run.exits.values())
        assert str(path) in compact.split("WorkerId(0)aborted", 1)[1]


@pytest.mark.parametrize("stamp", ["000_000", "000_001"])
def test_checkpoint_failure_stops_the_march(tmp_path: Path, variants: Path, stamp: str) -> None:
    out = tmp_path / "blocked"
    path = out / f"32x32.chkpt.{stamp}.h5"
    path.mkdir(parents=True)
    run = _march(variants, DRIVERS["one-grid"], out, 3, expect_ok=False)
    assert run.returncode != 0, run.text[-2000:]
    assert "RuntimeError" in run.text and str(path) in "".join(run.text.split())
    assert "PanicException" not in run.text and path.is_dir()
    assert not list(out.glob("*final*.h5"))


@pytest.mark.parametrize("driver", list(DRIVERS))
def test_a_table_past_the_restart_clock_is_refused_with_its_bytes_kept(tmp_path: Path, variants: Path, driver: str) -> None:
    d = DRIVERS[driver]
    step = d.up
    # the table of a run that went two samples past the checkpoint it is resumed from
    _march(variants, d, tmp_path / "first", step + 3)
    later = (tmp_path / "first" / TABLE).read_bytes()
    checkpoint, clock = _scheduled(tmp_path / "first", step)
    rows = _rows(later)
    # premise: the table continues beyond the checkpoint's own sample
    _assert_samples(rows, step + 3, d.bodies, f"{driver}: the first run's table")
    assert rows[step * d.bodies][0] == _stamp(clock) and rows[-1][0] > _stamp(clock), (
        f"{driver}: the table {rows} does not continue past the checkpoint's stamp {_stamp(clock)!r}"
    )

    out = tmp_path / "resumed"
    out.mkdir()
    (out / TABLE).write_bytes(later)
    run = _march(variants, d, out, step + 5, checkpoint, expect_ok=False)
    assert run.returncode != 0, f"{driver}: the resumed run spliced into the later table: {run.text[-2000:]}"
    assert "PanicException" not in run.text and "panicked at" not in run.text, f"{driver}: the refusal is a panic: {run.text[-2000:]}"
    compact = "".join(run.text.split())
    refusal = REFUSAL.search(compact)
    assert refusal, f"{driver}: no runtime error naming the table and both clocks: {run.text[-2000:]}"
    path, tail, resume = refusal.groups()
    assert Path(path) == out / TABLE, f"{driver}: the refusal names {path}"
    assert float(tail) == rows[-1][0], f"{driver}: the refusal states the tail {tail}, the table ends at {rows[-1][0]!r}"
    assert float(resume) == clock, f"{driver}: the refusal states the restart clock {resume}, the checkpoint holds {clock!r}"
    assert (out / TABLE).read_bytes() == later, f"{driver}: the refused run changed the table"
    assert not list(out.glob("*.h5")), f"{driver}: the refused run published {sorted(p.name for p in out.glob('*.h5'))}"
    if d.launched:
        # every worker ended on its own with a failing exit: the coordinator on the refusal, its
        # peer on the coordinator's stated reason. a worker the launcher had to end exits on a signal
        assert sorted(run.exits) == [0, 1], f"{driver}: worker exits {run.exits}"
        assert all(code > 0 for code in run.exits.values()), f"{driver}: worker exits {run.exits}"
        assert run.elapsed < BOUND, f"{driver}: the refused launch took {run.elapsed:.1f} s"
        peer = PEER.search(compact)
        assert peer, f"{driver}: the peer does not state the coordinator's reason: {run.text[-3000:]}"
        assert peer.groups() == refusal.groups(), f"{driver}: the peer states {peer.groups()}, the coordinator {refusal.groups()}"


# a table of a later history, as a run that keeps no table finds it
FOREIGN = b"# time body x\n9.00000000e0 0 1.00000000e0\n"
NO_TABLE = {"no-cadence": ("MagnetizedBoxWall", 1), "no-bodies": ("LoggedGas", 0)}


@pytest.mark.parametrize("without", list(NO_TABLE))
@pytest.mark.parametrize("driver", ["one-grid", "launched"])
def test_a_run_that_keeps_no_table_leaves_a_file_of_its_name_alone(tmp_path: Path, variants: Path, driver: str, without: str) -> None:
    problem, bodies = NO_TABLE[without]
    d = replace(DRIVERS[driver], problem=problem, bodies=bodies)
    _march(variants, d, tmp_path / "first", 3)
    checkpoint, clock = _scheduled(tmp_path / "first", 1)
    # premises: the run wrote no table, it carries the stated bodies, and the foreign table's
    # tail lies beyond the checkpoint's clock
    assert not (tmp_path / "first" / TABLE).exists(), f"{driver}: a run with {without} wrote a table"
    with h5py.File(checkpoint, "r") as f:
        held = int(f["bodies/position"].shape[0]) if "bodies" in f else 0
    assert held == bodies, f"{driver}: the checkpoint holds {held} bodies"
    assert _rows(FOREIGN)[-1][0] > clock

    out = tmp_path / "resumed"
    out.mkdir()
    (out / TABLE).write_bytes(FOREIGN)
    _march(variants, d, out, 3, checkpoint)
    assert _clock(_final(out))[0] == 3, f"{driver}: the resumed run ended at step {_clock(_final(out))[0]}"
    assert (out / TABLE).read_bytes() == FOREIGN, f"{driver}: a run with {without} changed the table"


@pytest.mark.parametrize("damage", ["force", "time"])
def test_restart_rejects_a_damaged_reaction(tmp_path: Path, variants: Path, damage: str) -> None:
    d = DRIVERS["one-grid"]
    _march(variants, d, tmp_path / "first", 2)
    checkpoint = _final(tmp_path / "first")
    with h5py.File(checkpoint, "r+") as saved:
        history = saved["body_diagnostics"]
        assert history["time"][-1] == saved["level_0"].attrs["time"]
        assert history["force"][-1, 0, 0] != 0
        if damage == "time":
            history["time"][-1] = history["time"][0]
        else:
            history["force"][-1, 0, 0] = float("nan")
    out = tmp_path / "resumed"
    run = _march(variants, d, out, 4, checkpoint, expect_ok=False)
    assert run.returncode != 0 and "RuntimeError" in run.text
    assert f"body_diagnostics/{damage}" in "".join(run.text.split())
    assert not (out / TABLE).exists() and not list(out.glob("*.h5"))


@pytest.mark.parametrize("damage", ["row", "body", "history"])
def test_incomplete_restart_sample_stops_before_append(tmp_path, variants, damage):
    driver = DRIVERS["one-grid"]
    assert driver.bodies == 2
    _march(variants, driver, tmp_path / "seed", 2)
    checkpoint = _final(tmp_path / "seed")
    out = tmp_path / "resume"
    out.mkdir()
    old = None
    if damage == "history":
        with h5py.File(checkpoint, "r+") as saved:
            assert saved["level_0"].attrs["iteration"] == 2
            assert saved["body_diagnostics/force"][-1, 0, 0] != 0
            del saved["body_diagnostics"]
        expected = "body_diagnostics"
    else:
        rows = (tmp_path / "seed" / TABLE).read_bytes().splitlines(keepends=True)
        assert rows[-1].split()[1] == b"1" and len(rows[-1].split()) == 17
        old = b"".join(rows[:-1])
        if damage == "row":
            old += rows[-1][:-5]
        (out / TABLE).write_bytes(old)
        expected = TABLE
    run = _march(variants, driver, out, 4, checkpoint, expect_ok=False)
    assert run.returncode != 0 and "RuntimeError" in run.text, run.text[-1000:]
    assert expected in "".join(run.text.split())
    assert not list(out.glob("*.h5"))
    if old is None:
        assert not (out / TABLE).exists()
    else:
        assert (out / TABLE).read_bytes() == old


def test_initial_checkpoint_precedes_the_first_reaction(tmp_path: Path, variants: Path) -> None:
    driver = DRIVERS["one-grid"]
    seed = tmp_path / "seed"
    _march(variants, driver, seed, 2)
    checkpoint, _ = _scheduled(seed, 0)
    with h5py.File(checkpoint) as file:
        assert "bodies" in file and "body_diagnostics" not in file
    out = tmp_path / "resume"
    _march(variants, driver, out, 2, checkpoint)
    assert _clock(_final(out))[0] == 2
    assert (out / TABLE).read_bytes() == (seed / TABLE).read_bytes()
