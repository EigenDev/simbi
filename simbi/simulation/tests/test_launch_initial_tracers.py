# =============================================================================
# test_launch_initial_tracers.py
#
# the seeding of the tracer population on launched workers: the shipped traced
# kelvin-helmholtz example, a newtonian gas on a uniform 256 x 256 plane stated
# by an iterator that draws its noise from one random sequence, with 2000
# third-order ito tracers seeded in proportion to cell mass and labeled by an
# initial-material cohort.
# - three workers of four uneven tiles, two of them on one worker, each walk
#   the iterator's 65,536 rows and its 65,536 cohort labels, as the iterator
#   requires, build no whole-grid state for the seeding, and construct the
#   tracers of their own tiles alone, 2000 between them
# - every tracer of the opening checkpoint equals one grid's by id: position,
#   owner, cohort, flags, noise counter, weight, id counter and seed; the gas
#   and the population of the scheduled and final checkpoints equal one grid's
# - one grid's first scheduled checkpoint resumed on two workers under other
#   cuts takes its population from the checkpoint: each worker reads one row of
#   the gas iterator, for the row contract, and no cohort label, sums no
#   density and constructs no tracer, and the run ends on one grid's gas and
#   population after tracers drew noise and crossed the new cuts
# - the same checkpoint with its tracer group removed is refused by name on
#   every worker before a row is read
# - the isothermal gas, the newtonian gas on a geometrically graded grid under
#   the discrete and the second-order ito scheme, and the newtonian and
#   isothermal magnetized vortices, on 32 cells a side with 400 tracers: three
#   uneven workers build no whole-grid state, construct 400 tracers between
#   them, and publish one grid's opening and final populations by id. the
#   relativistic magnetized vortex does the same by its conserved density,
#   the rest density times the lorentz factor: one grid's tracers of each cell
#   are the apportionment of the conserved density, which differs from the
#   apportionment of the rest density
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_tracers.py
# =============================================================================
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_field_curved import STATE
from simbi.simulation.tests.test_launch_tracers import MAGNETIZED, _launch_run, variants  # noqa: F401  the variants fixture
from simbi.simulation.tests.test_tiled_tracers import GROUP as GROUPS
from simbi.simulation.tests.test_tiled_tracers import RESOLUTION, STEPS, _assert_same, _population, _run

pytestmark = [pytest.mark.simulation, ph.cpu_only]

NX, NY = 256, 256
TRACERS = 2000
GROUP = "continuous_tracers"
# about forty steps, with scheduled checkpoints near steps 17 and 33
END_TIME, INTERVAL = "0.006", "0.0025"
# four uneven tiles, 100 and 156 cells along x by 140 and 116 along y, numbered with the last cut
# axis fastest: worker 1 holds the two tiles past the y cut, worker 2 the wide tile before it
CUTS = [[100], [140]]
OWNER = [0, 1, 2, 1]
OWNED = {0: 100 * 140, 1: 100 * 116 + 156 * 116, 2: 156 * 140}
OTHER_CUTS = [[70, 190], []]
SEEDED = re.compile(r"SIMBI initial tracers: worker=(\d+)/\d+ source=(\S+) state_cells_built=(\d+) densities_read=(\d+) cohort_values_read=(\d+) tracers_built=(\d+) tracers_kept=(\d+)")
WALKED = re.compile(r"TRACED python: worker=(\d+) gas_rows=(\d+) cohort_values=(\d+)")
MIGRATIONS = re.compile(r"SIMBI launch tracers: worker=\d+/\d+ migrations=(\d+)")
# the shipped example, counting the rows and labels each worker's interpreter yields
TRACED = '''
import atexit
import sys

from simbi_configs.examples.newtonian.traced_kh import TracedKelvinHelmholtz

YIELDED = {"gas": 0, "cohort": 0}


def _report():
    if "--worker" in sys.argv:
        worker = sys.argv[sys.argv.index("--worker") + 1]
        sys.stderr.write(f"TRACED python: worker={worker} gas_rows={YIELDED['gas']} cohort_values={YIELDED['cohort']}\\n")


atexit.register(_report)


class Traced(TracedKelvinHelmholtz):
    def tracer_cohort(self):
        for label in super().tracer_cohort():
            YIELDED["cohort"] += 1
            yield label

    def initial_primitive_state(self):
        rows = super().initial_primitive_state()

        def counted():
            for row in rows():
                YIELDED["gas"] += 1
                yield row

        return counted
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("traced-kh") / "traced.py"
    path.write_text(TRACED)
    return path


def _go(kind: str, script: Path, out: Path, *flags: str) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    command = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _same(got: Path, want: Path, label: str) -> None:
    """the gas, its stored halo included, the clock, and every tracer by id, bit for bit"""
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and {"conserved/den", "conserved/m1", "conserved/m2", "conserved/nrg"} <= set(a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"
    p, q = _population(got, GROUP), _population(want, GROUP)
    assert sorted(p) == sorted(q) and {"id", "position", "owner", "cohort", "random_counter", "weight", "attr/next_id", "attr/run_seed"} <= set(p), f"{label}: tracer fields {sorted(p)} against {sorted(q)}"
    for name in p:
        assert p[name].dtype == q[name].dtype and p[name].shape == q[name].shape, f"{label}: {GROUP}/{name} is {p[name].dtype}{p[name].shape} against {q[name].dtype}{q[name].shape}"
        assert p[name].tobytes() == q[name].tobytes(), f"{label}: {GROUP}/{name} differs in {int((p[name] != q[name]).sum())} of {p[name].size} values"


def _worker_of(owner: np.ndarray) -> np.ndarray:
    """the worker holding each owning cell, a container address with x running fastest"""
    tile = 2 * (owner % NX >= CUTS[0][0]) + (owner // NX >= CUTS[1][0])
    return np.asarray(OWNER)[tile]


def test_three_workers_seed_the_tracers_of_their_own_tiles(tmp_path: Path, script: Path) -> None:
    whole = tmp_path / "whole"
    _go("run", script, whole)
    opening, marks, final = _only(whole, "*000_000*.h5"), _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"
    seeded, ended = _population(opening, GROUP), _population(final, GROUP)
    assert seeded["id"].tolist() == list(range(TRACERS)) and int(seeded["attr/next_id"]) == TRACERS, "one grid seeds another population"
    assert set(seeded["cohort"].tolist()) == {0, 1}, f"the opening population carries the cohorts {set(seeded['cohort'].tolist())}"
    assert not np.array_equal(ended["position"], seeded["position"]) and int(ended["random_counter"].min()) > 0, "the tracers of one grid stood still or drew no noise"
    # the tracers one grid seeds in each worker's tiles
    share = np.bincount(_worker_of(seeded["owner"].astype(np.int64)), minlength=3)
    assert share.sum() == TRACERS and share.min() > 0, f"one grid seeds {share.tolist()} tracers in the three workers' tiles"

    layout = ph.write_layout(tmp_path / "three.toml", 3, cuts=CUTS, owner=OWNER)
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout))
    said = done.stdout + done.stderr
    total = NX * NY
    assert sum(OWNED.values()) == total
    # the gas iterator draws its noise from one sequence: every worker walks every row and label
    rows = {int(worker): (source, int(evaluated), int(owned)) for worker, source, evaluated, _retained, owned, _total, _reason in STATE.findall(said)}
    assert rows == {worker: ("whole-grid-iterator", total, cells) for worker, cells in OWNED.items()}, f"the workers' gas rows {rows}\n{done.stderr[-2000:]}"
    walked = {int(worker): (int(gas), int(cohort)) for worker, gas, cohort in WALKED.findall(said)}
    assert walked == {worker: (total, total) for worker in OWNED}, f"the workers' interpreters yielded {walked}"
    # the seeding builds no whole-grid state and constructs each worker's own tracers alone
    reports = {int(worker): (source, *(int(count) for count in counts)) for worker, source, *counts in SEEDED.findall(said)}
    assert reports == {worker: ("held-rows", 0, total, total, int(share[worker]), int(share[worker])) for worker in OWNED}, f"the workers' tracer seeding {reports} against one grid's shares {share.tolist()}"
    launched = tmp_path / "launched"
    _same(_only(launched, "*000_000*.h5"), opening, "the opening state of three workers against one grid")
    handed = _scheduled(launched)
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the workers' checkpoint {got.name} against one grid's")
    _same(_only(launched, "*final*.h5"), final, "three workers of four uneven tiles against one grid")
    moved = {int(count) for count in MIGRATIONS.findall(said)}
    assert len(moved) == 1 and moved.pop() > 0, "no tracer crossed a cut; the workers never exchanged one"

    # one grid's checkpoint resumed on two workers of three slabs under other cuts
    other = ph.write_layout(tmp_path / "two.toml", 2, cuts=OTHER_CUTS, owner=[0, 1, 0])
    kept = _population(marks[0], GROUP)
    assert int(kept["random_counter"].min()) > 0 and not np.array_equal(kept["position"], seeded["position"]), "the checkpoint holds the opening population"
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(other), "--checkpoint", str(marks[0]))
    said = again.stdout + again.stderr
    # the checkpoint restores the gas and the population: one iterator row a worker, for the
    # row contract, no cohort label, no density summed and no tracer constructed
    rows = {int(worker): (source, int(evaluated)) for worker, source, evaluated, _retained, _owned, _total, _reason in STATE.findall(said)}
    assert rows == {worker: ("checkpoint", 1) for worker in range(2)}, f"the resumed workers' gas rows {rows}\n{again.stderr[-2000:]}"
    walked = {int(worker): (int(gas), int(cohort)) for worker, gas, cohort in WALKED.findall(said)}
    assert walked == {worker: (1, 0) for worker in range(2)}, f"the resumed workers' interpreters yielded {walked}"
    reports = {int(worker): (source, *(int(count) for count in counts)) for worker, source, *counts in SEEDED.findall(said)}
    assert reports == {worker: ("checkpoint", 0, 0, 0, 0, 0) for worker in range(2)}, f"the resumed workers' tracer seeding {reports}"
    moved = {int(count) for count in MIGRATIONS.findall(said)}
    assert len(moved) == 1 and moved.pop() > 0, "no tracer crossed a cut of the resumed run"
    resumed = tmp_path / "resumed"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed workers' checkpoint against one grid's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "one grid's checkpoint resumed on two workers under other cuts")

    # the checkpoint without its tracer group: every worker refuses it by name before reading a row
    bare = tmp_path / "bare.h5"
    shutil.copy(marks[0], bare)
    with h5py.File(bare, "r+") as f:
        del f[GROUP]
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    command = [sys.executable, "-m", "simbi.cli", "launch", str(script), "--data-directory", str(tmp_path / "bare"), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, "--layout", str(other), "--checkpoint", str(bare)]
    refused = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    said = refused.stdout + refused.stderr
    assert refused.returncode != 0 and said.count("records no tracer population; this run configures a continuous one") == 2, f"the workers took a checkpoint without its population:\n{said[-3000:]}"
    walked = {int(worker): (int(gas), int(cohort)) for worker, gas, cohort in WALKED.findall(said)}
    assert walked == {worker: (0, 0) for worker in range(2)}, f"the refused workers' interpreters yielded {walked}"
    assert not list((tmp_path / "bare").glob("*.h5")), "the refused launch wrote a checkpoint"


def _apportioned(masses: np.ndarray, n: int) -> np.ndarray:
    """the tracers of each cell under the systematic apportionment of `n` over the cell masses,
    an array indexed [y, x]: the cells are walked with the last axis fastest, and tracer k takes
    the cell whose cumulative mass interval holds the fraction frac((k + 1) phi) of the total"""
    walked = np.ascontiguousarray(masses.T, dtype=np.float64).ravel()
    total = 0.0
    for mass in walked:
        total += float(mass)
    points = np.sort(np.array([math.modf((k + 1.0) * 0.6180339887498949)[0] * total for k in range(n)]))
    counts = np.zeros(walked.size, dtype=np.int64)
    cumulative, taken = 0.0, 0
    for cell, mass in enumerate(walked):
        cumulative += float(mass)
        while taken < n and points[taken] < cumulative:
            counts[cell] += 1
            taken += 1
    counts[np.flatnonzero(walked > 0.0)[-1]] += n - taken
    return counts.reshape(masses.T.shape).T


def _interior(path: Path, name: str, cells: tuple[int, int]) -> np.ndarray:
    """a level-0 cell field without its halo, indexed [y, x]"""
    with h5py.File(path, "r") as f:
        data = f["level_0"][name][()]
    halo = (data.shape[1] - cells[0]) // 2
    assert data.shape == (cells[1] + 2 * halo, cells[0] + 2 * halo), f"{name} is {data.shape} for {cells} cells"
    return data[halo:-halo, halo:-halo]


def _seeded_by_conserved_density(opening: Path, owner: np.ndarray, cells: tuple[int, int], label: str) -> None:
    """one grid's opening tracers of each cell are the apportionment of the conserved density,
    and the rest density apportions another population"""
    planted = len(owner)
    held = np.bincount(owner.astype(np.int64), minlength=cells[0] * cells[1]).reshape(cells[1], cells[0])
    (rest,) = [name for name in _fields(opening) if name.endswith("/primitives/rho")]
    by_conserved = _apportioned(_interior(opening, "conserved/den", cells), planted)
    by_rest = _apportioned(_interior(opening, rest, cells), planted)
    assert np.array_equal(held, by_conserved), f"{label}: {int((held != by_conserved).sum())} cells hold another count than their conserved density apportions"
    moved = int(np.abs(by_rest - by_conserved).sum()) // 2
    assert moved >= planted // 20, f"{label}: the rest density apportions the conserved density's population but for {moved} of {planted} tracers"


# the regimes whose conserved density is the density their rows state, and the relativistic
# magnetized vortex, whose conserved density carries the lorentz factor
OWN_SHARE = ["IsoDrift", "GradedDrift", "GradedIto2Drift", "TracedNmhd", "TracedImhd", "TracedRmhd"]
SMALL_CUTS = [[10, 21], []]


@pytest.mark.parametrize("problem", OWN_SHARE)
def test_workers_seed_their_own_tracers_by_the_conserved_density(tmp_path: Path, variants: Path, problem: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIMBI_EXPLAIN_PLAN", "1")
    group = {**GROUPS, **MAGNETIZED}[problem]
    want = _run(problem, tmp_path / "single", 1, STEPS)
    seeded = _population(_only(tmp_path / "single", "*000_000*.h5"), group)
    planted = len(seeded["id"])
    assert planted == 400 and seeded["id"].tolist() == list(range(planted)), f"one grid seeds {planted} tracers"
    if problem == "TracedRmhd":
        _seeded_by_conserved_density(_only(tmp_path / "single", "*000_000*.h5"), seeded["owner"], RESOLUTION[:2], problem)
    run = _launch_run(variants, problem, tmp_path / "three", 3, STEPS, cuts=SMALL_CUTS)
    total = RESOLUTION[0] * RESOLUTION[1]
    reports = {int(worker): (source, *(int(count) for count in counts)) for worker, source, *counts in SEEDED.findall(run.stdout + run.stderr)}
    assert sorted(reports) == [0, 1, 2], f"the workers' tracer seeding {reports}\n{run.stderr[-2000:]}"
    kept = [reports[worker][5] for worker in range(3)]
    assert sum(kept) == planted and min(kept) > 0, f"the workers keep {kept} of {planted} tracers"
    assert reports == {worker: ("held-rows", 0, total, 0, kept[worker], kept[worker]) for worker in range(3)}, f"the workers' tracer seeding {reports}"
    ph.disagreement(_assert_same, _only(tmp_path / "three", "*000_000*.h5"), _only(tmp_path / "single", "*000_000*.h5"), group, f"{problem}: the opening population of three uneven workers")
    ph.disagreement(_assert_same, run.final, want, group, f"{problem}: three uneven workers")
