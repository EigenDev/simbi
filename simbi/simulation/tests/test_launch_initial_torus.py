# =============================================================================
# test_launch_initial_torus.py
#
# the initial state of the magnetized fishbone-moncrief torus on the cartesian
# kerr-schild box of a hole spinning at a = 0.9 M, launched on workers that
# each evaluate the cells and the staggered points of their own tiles. the
# config scales its loop by two values reduced over the grid, the peak density
# on the equatorial cells of the torus shell and then the smallest plasma beta
# on the equatorial cells at least half that dense, and the horizon excision
# scales its floors by the smallest positive density and pressure of the
# initial rows over the whole grid. on 24 cells a side, 20 M to each face:
# - three workers over six uneven tiles (x cut at column 9, z at layers 5 and
#   12, the second through the excised cells), one of them holding the three
#   tiles below the equatorial layer and so none of the cells the two
#   reductions select, report the two values and the two scales the one grid's
#   generator gives, evaluate the rows and points of their own tiles, leave
#   the whole-grid factory uncalled, and publish the opening checkpoint, the
#   scheduled checkpoints and the end state of the one grid, bit for bit
# - the divergence of the opening faces, each weighted by the kerr-schild
#   sqrt(det gamma) at its own position, is at rounding; the same faces under
#   weights taken one cell along x are orders of magnitude from it
# - every checkpoint records the two excision scales. a launch resumed from the
#   workers' first scheduled checkpoint under other cuts and another owner map
#   takes the recorded pair, calls no reduction, no cell function and no face
#   function of the config, and ends on the one grid's bits, as does the one
#   grid resumed from the same file
# - the same file with the two scales removed, a file written before they were
#   recorded, resumes with the scales reduced again from the initial rows of
#   each worker's tiles, one row per owned cell and no field point, and ends
#   on the same bits
# - two workers of one tile each, the placement a launch on devices takes, cut
#   at x = 12 through the excised cells: each evaluates the 6,912 rows and the
#   21,888 staggered points of its half and publishes every checkpoint of the
#   one grid, bit for bit; the first scheduled checkpoint resumed by two
#   workers cut at z = 12 evaluates nothing and ends on the one grid's bits
# - a checkpoint that records one scale of the two, or a scale that is not a
#   positive finite number, is refused by name on the workers and on the one
#   grid before any state is applied, and the directory holds no checkpoint
# - a worker whose second reduction raises, or whose face function raises
#   under the agreed values, ends the launch: each peer ends within seconds
#   on a reason naming that worker and what failed, and the directory holds
#   no checkpoint
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_torus.py
# =============================================================================
import importlib.util
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.cellwise import agreed_values, rows_of_block
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

N = 24
END_TIME, INTERVAL = "0.8", "0.3"
# tiles are numbered with the last cut axis fastest: (x, z) = (0, 0), (0, 1), (0, 2), (1, 0), ..
X_CUT, Z_CUTS = 9, (5, 12)
THREE = f"[execution]\nworkers = 3\n\n[partition]\ncuts = [[{X_CUT}], [], [{Z_CUTS[0]}, {Z_CUTS[1]}]]\nowner = [2, 2, 0, 2, 1, 1]\n\n[checkpoint]\nstaging_mb = 1\n"
# the boxes (lo, shape) each worker holds under THREE
X_SPANS, Z_SPANS = ((0, X_CUT), (X_CUT, N - X_CUT)), ((0, Z_CUTS[0]), (Z_CUTS[0], Z_CUTS[1] - Z_CUTS[0]), (Z_CUTS[1], N - Z_CUTS[1]))
BOX = lambda x, z: ([X_SPANS[x][0], 0, Z_SPANS[z][0]], [X_SPANS[x][1], N, Z_SPANS[z][1]])
HELD = {0: [BOX(0, 2)], 1: [BOX(1, 1), BOX(1, 2)], 2: [BOX(0, 0), BOX(0, 1), BOX(1, 0)]}
# the resumed placement: x cut at 14, y at 10, tiles (x, y) = (0, 0), (0, 1), (1, 0), (1, 1)
MOVED = "[execution]\nworkers = 3\n\n[partition]\ncuts = [[14], [10], []]\nowner = [1, 0, 2, 1]\n\n[checkpoint]\nstaging_mb = 1\n"
MOVED_CELLS = {0: 14 * 14 * N, 1: (14 * 10 + 10 * 14) * N, 2: 10 * 10 * N}

# one tile per worker with tile k on worker k, the placement of a launch on devices: the
# halves of the box along one axis
HALVES = lambda axis: f"[execution]\nworkers = 2\n\n[partition]\ncuts = {[[N // 2] if ax == axis else [] for ax in range(3)]}\n\n[checkpoint]\nstaging_mb = 4\n"
HALF = lambda axis, side: ([side * (N // 2) if ax == axis else 0 for ax in range(3)], [N // 2 if ax == axis else N for ax in range(3)])

STATE = re.compile(r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)")
FIELD = re.compile(r"SIMBI initial field: worker=(\d+)/\d+ source=(\S+) points_evaluated=(\d+) points_retained=(\d+) owned_points=(\d+) global_points=(\d+)")
REDUCED = re.compile(r"SIMBI initial reductions: worker=(\d+)/\d+ stages=(\d+) agreed=(\S+) collective_words=(\d+)")
EXCISED = re.compile(r"SIMBI initial excision: worker=(\d+)/\d+ source=(\S+) rho_scale=(\S+) pre_scale=(\S+) rows_reduced=(\d+)")
FACTORY = re.compile(r"SIMBI initial factory: worker=(\d+)/\d+")
CALLS = re.compile(r"TORUS CALLS: worker=(\d+) stages=(\d+) states=(\d+) cells=(\d+) faces=(\d+)")
SCALE_KEYS = ("excision_rho_scale", "excision_pre_scale")

# the example's torus at the thick-torus pair of a = 0.9, on a box whose cells resolve the
# excision surface at r_ks = 1.4 M. every worker counts the calls of the config's reductions,
# of the state under their agreed values, and of its cell and face functions, and reports
# them as it exits. under SIMBI_TEST_SEED_FAULT = "stage:K" worker K's second
# reduction raises; under "faces:K" its face function raises under the agreed values
TORUS = '''
import atexit
import os
import sys
from typing import Annotated

from simbi import ProblemParam
from simbi.simulation.cellwise import ReducedState, Reduction
from simbi_configs.examples.grmhd.gr_fishbone_moncrief_mhd_cartesian import GrFishboneMoncriefMhdCartesian

WORKER = sys.argv[sys.argv.index("--worker") + 1] if "--worker" in sys.argv else None
FAULT = os.environ.get("SIMBI_TEST_SEED_FAULT", "")
CALLS = {"stages": 0, "states": 0, "cells": 0, "faces": 0}
if WORKER is not None:
    atexit.register(lambda: print(f"TORUS CALLS: worker={WORKER} " + " ".join(f"{name}={count}" for name, count in CALLS.items()), file=sys.stderr, flush=True))


def counted(name, function):
    def call(*args):
        CALLS[name] += 1
        return function(*args)

    return call


class Torus(GrFishboneMoncriefMhdCartesian):
    kerr_spin: Annotated[float, ProblemParam(0.9, cli=True, description="spin of the hole")]
    r_in: Annotated[float, ProblemParam(6.0, cli=True, description="inner edge of the torus")]
    kappa: Annotated[float, ProblemParam(1.15, cli=True, description="angular-momentum parameter")]
    half_width: Annotated[float, ProblemParam(20.0, cli=True, description="half-width of the box")]
    resolution: Annotated[tuple[int, int, int], ProblemParam((24, 24, 24), cli=True, description="grid resolution")]
    excision_radius: Annotated[float, ProblemParam(1.4, cli=True, description="excision radius")]

    def initial_reduced_state(self):
        stated = super().initial_reduced_state()

        def counted_state(values):
            CALLS["states"] += 1
            cell, face = stated.state(values)
            return counted("cells", cell), counted("faces", face)

        reduced = ReducedState(stages=tuple(Reduction(stage.kind, counted("stages", stage.local)) for stage in stated.stages), state=counted_state)
        if WORKER is None or FAULT not in (f"stage:{WORKER}", f"faces:{WORKER}"):
            return reduced

        def failing_stage(lo, shape, earlier):
            raise RuntimeError("the fixture fails this worker's second reduction")

        def failing_state(values):
            cell, _ = reduced.state(values)

            def face(component, *index):
                raise RuntimeError("the fixture fails this worker's faces")

            return cell, face

        if FAULT.startswith("stage"):
            return ReducedState(stages=(reduced.stages[0], Reduction("min", failing_stage)), state=reduced.state)
        return ReducedState(stages=reduced.stages, state=failing_state)
'''


def _points(shape) -> int:
    """the staggered points of the three components over a box of cells"""
    return sum(int(np.prod([count + (axis == component) for axis, count in enumerate(shape)])) for component in range(3))


def _go(kind: str, script: Path, out: Path, *flags: str, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env or ph.environment())
    if check:
        assert done.returncode == 0, f"{kind} {script.stem} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _weighted_divergence(path: Path, problem, shifted: int = 0, beside: tuple[int, int] | None = None) -> float:
    """the largest divergence of the stored faces, each weighted by the config's kerr-schild
    sqrt(det gamma) at its own position, over the largest weighted face, in double precision.
    storage order is (z, y, x); the faces of an axis are one longer along it. `shifted` takes
    every weight that many cells further along x. `beside` = (axis, cut) keeps the two layers
    of cells on either side of a cut at that cell index along that axis"""
    fields = _fields(path)
    (lo, hi), d = problem.bounds[0], (problem.bounds[0][1] - problem.bounds[0][0]) / N
    assert all(bound == (lo, hi) for bound in problem.bounds) and tuple(problem.resolution) == (N, N, N)
    total, scale = np.zeros((N, N, N)), 0.0
    for axis in range(3):
        face = np.asarray(fields[f"partition_0/hydro/magnetic/B{axis + 1}/data"], dtype=np.float64)
        counts = [N + (ax == axis) for ax in range(3)]
        assert face.shape == tuple(reversed(counts)), f"B{axis + 1} is stored as {face.shape}"
        at = lambda ax, index: lo + (index + (0.0 if ax == axis else 0.5)) * d
        weight = np.empty_like(face)
        for kk in range(counts[2]):
            for jj in range(counts[1]):
                for ii in range(counts[0]):
                    weight[kk, jj, ii] = problem._sqrtg(at(0, ii + shifted), at(1, jj), at(2, kk))
        weighted = face * weight
        scale = max(scale, float(np.abs(weighted).max()))
        total += np.diff(weighted, axis=2 - axis)
    if beside is not None:
        axis, cut = beside
        total = np.take(total, [cut - 1, cut], axis=2 - axis)
    return float(np.abs(total).max() / scale)


@pytest.fixture
def torus(tmp_path: Path):
    script, three, moved = tmp_path / "torus.py", tmp_path / "three.toml", tmp_path / "moved.toml"
    script.write_text(TORUS)
    three.write_text(THREE)
    moved.write_text(MOVED)
    spec = importlib.util.spec_from_file_location("torus_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return script, three, moved, module.Torus()


def _expected(problem) -> tuple[list[float], tuple[float, float]]:
    """the two reduced values and the two excision scales of the one grid: the reductions over
    the whole grid as one box, and the smallest positive finite density and pressure of every
    row of the gas"""
    whole = ([0, 0, 0], [N, N, N])
    values = agreed_values(problem.initial_reduced_state().stages, [whole])
    width, rows = rows_of_block(problem.gas_cell(), *whole)
    least = lambda column: min(value for value in rows[column::width] if math.isfinite(value) and value > 0.0)
    return values, (least(0), least(width - 1))


def _calls(text: str) -> dict[int, tuple[int, ...]]:
    """per worker: the calls of the config's reductions, of its state under agreed values, of
    its cell function and of its face function"""
    return {int(found[0]): tuple(int(count) for count in found[1:]) for found in CALLS.findall(text)}


def _recorded(path: Path) -> dict[str, float]:
    """the excision scales a checkpoint's metadata records"""
    with h5py.File(path, "r") as f:
        return {key: float(f["metadata"].attrs[key]) for key in SCALE_KEYS if key in f["metadata"].attrs}


def _edited(source: Path, into: Path, edit) -> Path:
    """a copy of checkpoint `source` in directory `into` with its metadata attributes edited"""
    into.mkdir(parents=True)
    copy = Path(shutil.copy(source, into / source.name))
    with h5py.File(copy, "r+") as f:
        edit(f["metadata"].attrs)
    return copy


def _agreed(text: str, workers: list[int], values: list[float], scales: tuple[float, float], reduced_rows: dict[int, int]) -> None:
    """every worker reports the one grid's reduced values and excision scales, to the bit, the
    scales reduced from the rows of its own tiles"""
    reduced = {int(found[0]): (int(found[1]), [float(value) for value in found[2].split(",")], int(found[3])) for found in REDUCED.findall(text)}
    excised = {int(found[0]): (found[1], float(found[2]), float(found[3]), int(found[4])) for found in EXCISED.findall(text)}
    assert sorted(reduced) == sorted(excised) == workers, f"reductions reported by {sorted(reduced)}, excision scales by {sorted(excised)}\n{text[-3000:]}"
    for worker in workers:
        assert reduced[worker] == (2, values, 2 * len(workers)), f"worker {worker} agreed on {reduced[worker]}; the one grid reduces {values}"
        assert excised[worker] == ("owned-cells", *scales, reduced_rows[worker]), f"worker {worker} holds the scales {excised[worker]}; the one grid's are {scales}"


def test_three_workers_agree_on_the_torus_normalization_and_the_excision_scales(tmp_path: Path, torus) -> None:
    script, three, moved, problem = torus
    values, scales = _expected(problem)
    reduced = problem.initial_reduced_state()
    # the premises: the loop is live, the worker below the equator holds no cell either
    # reduction selects while the other two each hold some, and the box holds excised cells on
    # both sides of the z cut at layer 12
    assert values[0] > 0.0 and math.isfinite(values[1]) and values[1] > 0.0, f"the one grid reduces {values}"
    peak, beta = reduced.stages
    local = {worker: [max(peak.local(lo, shape, ()) for lo, shape in boxes), min(beta.local(lo, shape, (values[0],)) for lo, shape in boxes)] for worker, boxes in HELD.items()}
    assert local[2] == [0.0, math.inf], f"the worker below the equator reduces {local[2]}"
    assert all(local[worker][0] > 0.0 and math.isfinite(local[worker][1]) for worker in (0, 1)), f"the workers on the equator reduce {local}"
    # one of them reduces another smallest beta over its own tiles than the grid's
    assert any(local[worker][1] != values[1] for worker in (0, 1)), f"both workers on the equator reduce the grid's own smallest beta {values[1]}"
    center = lambda index: problem.bounds[0][0] + (index + 0.5) * (2.0 * problem.half_width / N)
    excised = [kk for kk in range(N) for jj in range(N) for ii in range(N) if problem.ks_radius(center(ii), center(jj), center(kk)) < problem.excision_radius]
    assert min(excised) < Z_CUTS[1] <= max(excised), f"the excised cells lie on layers {sorted(set(excised))}"
    # one grid seeded from the config's whole-grid generators
    _go("run", script, tmp_path / "whole")
    whole, opening, marks = _only(tmp_path / "whole", "*final*.h5"), _only(tmp_path / "whole", "*000_000*.h5"), _scheduled(tmp_path / "whole")
    steps = _clock(whole)[0]
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < steps, f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    # three workers, each evaluating its own cells and faces under the agreed values
    done = _go("launch", script, tmp_path / "launched", "--layout", str(three), "--explain-plan")
    text = done.stdout + done.stderr
    cells = {worker: sum(int(np.prod(shape)) for _, shape in boxes) for worker, boxes in HELD.items()}
    _agreed(text, [0, 1, 2], values, scales, cells)
    state = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in STATE.findall(text)}
    field = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in FIELD.findall(text)}
    for worker, boxes in HELD.items():
        points = sum(_points(shape) for _, shape in boxes)
        assert state[worker] == ("owned-cells", cells[worker], cells[worker], cells[worker], N**3), f"worker {worker} reports rows {state[worker]}"
        assert field[worker] == ("owned-points", points, points, points, _points((N, N, N))), f"worker {worker} reports points {field[worker]}"
    assert FACTORY.findall(text) == [], "a worker that evaluated its own tiles called the whole-grid factory"
    launched = _only(tmp_path / "launched", "*000_000*.h5")
    _same(launched, opening, "the opening checkpoint of the three workers against the one grid")
    handed = _scheduled(tmp_path / "launched")
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, "the workers' checkpoint against the one grid's of the same step")
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, "the three workers against the one grid")
    # the seeded faces are a discrete curl over the kernel's own sqrt(det gamma): each weighted
    # face is the curl to two roundings, and the curl of the edge potential telescopes to the
    # rounding of its differences
    seeded, off = _weighted_divergence(launched, problem), _weighted_divergence(launched, problem, shifted=1)
    print(f"TORUS SEED: steps {steps}, agreed {values}, scales {scales}, weighted divergence {seeded:e}, under weights one cell along x {off:e}")
    # measured 4.0e-16 against 5.3e-3 under the displaced weights
    assert seeded <= 4.0 * float(np.finfo(np.float64).eps), f"the weighted divergence of the opening checkpoint is {seeded:e}"
    assert off > 1.0e6 * seeded and off > 1.0e-6, f"weights one cell along x leave the divergence at {off:e}; the check cannot see a face's place"
    # every worker called the config: its reductions, its state once, its cells and its faces
    fresh = _calls(text)
    assert sorted(fresh) == [0, 1, 2] and all(count > 0 for counts in fresh.values() for count in counts), f"the fresh workers called the config {fresh}"
    # every checkpoint records the pair the kernels hold
    for written in (launched, *handed, _only(tmp_path / "launched", "*final*.h5"), opening, whole):
        assert _recorded(written) == dict(zip(SCALE_KEYS, scales)), f"{written.name} records {_recorded(written)}"
    # resumed from the workers' first checkpoint under other cuts and another owner map: the
    # recorded scales stand, and the config is asked for nothing
    done = _go("launch", script, tmp_path / "moved", "--layout", str(moved), "--checkpoint", str(handed[0]), "--explain-plan")
    text = done.stdout + done.stderr
    assert _calls(text) == {worker: (0, 0, 0, 0) for worker in range(3)}, f"the resumed workers called the config {_calls(text)}"
    assert sorted((int(found[0]), found[1], int(found[2])) for found in STATE.findall(text)) == [(worker, "checkpoint", 0) for worker in range(3)], text[-3000:]
    assert sorted((int(found[0]), found[1], int(found[2])) for found in FIELD.findall(text)) == [(worker, "checkpoint", 0) for worker in range(3)]
    assert REDUCED.findall(text) == [] and FACTORY.findall(text) == []
    assert sorted((int(found[0]), found[1], float(found[2]), float(found[3]), int(found[4])) for found in EXCISED.findall(text)) == [(worker, "checkpoint", *scales, 0) for worker in range(3)], text[-3000:]
    _same(_only(tmp_path / "moved", "*final*.h5"), whole, "the workers' checkpoint resumed under another placement")
    assert _recorded(_only(tmp_path / "moved", "*final*.h5")) == dict(zip(SCALE_KEYS, scales))
    # the one grid resumed from the workers' file
    _go("run", script, tmp_path / "rerun", "--checkpoint", str(handed[0]))
    _same(_only(tmp_path / "rerun", "*final*.h5"), whole, "the one grid resumed from the workers' checkpoint")
    # the file as written before the scales were recorded: the workers reduce them again from
    # the initial rows of their own tiles
    legacy = _edited(handed[0], tmp_path / "legacy_file", lambda attrs: [attrs.__delitem__(key) for key in SCALE_KEYS])
    assert _recorded(legacy) == {}
    done = _go("launch", script, tmp_path / "legacy", "--layout", str(moved), "--checkpoint", str(legacy), "--explain-plan")
    text = done.stdout + done.stderr
    _agreed(text, [0, 1, 2], values, scales, MOVED_CELLS)
    assert sorted((int(found[0]), found[1], int(found[2])) for found in STATE.findall(text)) == [(worker, "checkpoint", MOVED_CELLS[worker]) for worker in range(3)], text[-3000:]
    assert sorted((int(found[0]), found[1], int(found[2])) for found in FIELD.findall(text)) == [(worker, "checkpoint", 0) for worker in range(3)] and FACTORY.findall(text) == []
    assert {worker: (counts[2], counts[3]) for worker, counts in _calls(text).items()} == {worker: (MOVED_CELLS[worker], 0) for worker in range(3)}, f"the workers of the legacy resume called the config {_calls(text)}"
    _same(_only(tmp_path / "legacy", "*final*.h5"), whole, "the legacy checkpoint resumed under another placement")
    assert _recorded(_only(tmp_path / "legacy", "*final*.h5")) == dict(zip(SCALE_KEYS, scales)), "the resumed legacy run records the scales it reduced"


def test_two_workers_of_one_tile_each_cut_through_the_hole_publish_the_one_grid(tmp_path: Path, torus) -> None:
    script, _, _, problem = torus
    values, scales = _expected(problem)
    along_x, along_z = tmp_path / "x.toml", tmp_path / "z.toml"
    along_x.write_text(HALVES(0))
    along_z.write_text(HALVES(2))
    # the premises: each cut passes through the excised cells, and each half along x holds
    # cells the first reduction selects
    center = lambda index: problem.bounds[0][0] + (index + 0.5) * (2.0 * problem.half_width / N)
    excised = [(ii, jj, kk) for kk in range(N) for jj in range(N) for ii in range(N) if problem.ks_radius(center(ii), center(jj), center(kk)) < problem.excision_radius]
    for axis in (0, 2):
        layers = {cell[axis] for cell in excised}
        assert min(layers) < N // 2 <= max(layers), f"the excised cells lie on layers {sorted(layers)} of axis {axis}"
    peak = problem.initial_reduced_state().stages[0]
    assert all(peak.local(*HALF(0, side), ()) > 0.0 for side in (0, 1)), "a half along x holds no cell of the torus shell"
    _go("run", script, tmp_path / "whole")
    whole, opening, marks = _only(tmp_path / "whole", "*final*.h5"), _only(tmp_path / "whole", "*000_000*.h5"), _scheduled(tmp_path / "whole")
    assert len(marks) == 2 and 0 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(whole)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
    done = _go("launch", script, tmp_path / "halves", "--layout", str(along_x), "--explain-plan")
    text = done.stdout + done.stderr
    cells, points = N**3 // 2, _points(HALF(0, 0)[1])
    _agreed(text, [0, 1], values, scales, {0: cells, 1: cells})
    state = sorted((int(found[0]), found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in STATE.findall(text))
    field = sorted((int(found[0]), found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in FIELD.findall(text))
    assert state == [(worker, "owned-cells", cells, cells, cells, N**3) for worker in range(2)], f"the halves report rows {state}"
    assert field == [(worker, "owned-points", points, points, points, _points((N, N, N))) for worker in range(2)], f"the halves report points {field}"
    assert FACTORY.findall(text) == [], "a worker that evaluated its own tile called the whole-grid factory"
    handed = _scheduled(tmp_path / "halves")
    assert [p.name for p in handed] == [p.name for p in marks], f"the halves wrote {[p.name for p in handed]}"
    for got, want in zip((_only(tmp_path / "halves", "*000_000*.h5"), *handed, _only(tmp_path / "halves", "*final*.h5")), (opening, *marks, whole)):
        _same(got, want, f"{got.name} of the two halves against the one grid")
        assert _recorded(got) == dict(zip(SCALE_KEYS, scales)), f"{got.name} records {_recorded(got)}"
    # the first scheduled checkpoint resumed under the other cut: the config is asked for nothing
    done = _go("launch", script, tmp_path / "turned", "--layout", str(along_z), "--checkpoint", str(handed[0]), "--explain-plan")
    text = done.stdout + done.stderr
    assert _calls(text) == {worker: (0, 0, 0, 0) for worker in range(2)}, f"the resumed halves called the config {_calls(text)}"
    assert sorted((int(found[0]), found[1], int(found[2])) for found in STATE.findall(text)) == [(worker, "checkpoint", 0) for worker in range(2)], text[-3000:]
    assert sorted((int(found[0]), found[1], int(found[2])) for found in FIELD.findall(text)) == [(worker, "checkpoint", 0) for worker in range(2)]
    assert sorted((int(found[0]), found[1], float(found[2]), float(found[3]), int(found[4])) for found in EXCISED.findall(text)) == [(worker, "checkpoint", *scales, 0) for worker in range(2)], text[-3000:]
    assert REDUCED.findall(text) == [] and FACTORY.findall(text) == []
    _same(_only(tmp_path / "turned", "*final*.h5"), whole, "the halves' checkpoint resumed under the cut along z")
    print(f"TORUS HALVES: {cells} rows and {points} points per worker, scales {scales}, clocks {[_clock(p) for p in (opening, *marks, whole)]}")


def _drop_density(attrs) -> None:
    del attrs[SCALE_KEYS[0]]


def _zero_pressure(attrs) -> None:
    attrs[SCALE_KEYS[1]] = 0.0


def _unbounded_density(attrs) -> None:
    attrs[SCALE_KEYS[0]] = float("inf")


@pytest.mark.parametrize(
    "edit, named",
    [
        (_drop_density, "records excision_pre_scale without excision_rho_scale"),
        (_zero_pressure, "records excision_pre_scale = F64(0.0)"),
        (_unbounded_density, "records excision_rho_scale = F64(inf)"),
    ],
)
def test_a_checkpoint_with_half_a_pair_or_an_unusable_scale_is_refused_before_any_state(tmp_path: Path, torus, edit, named: str) -> None:
    script, three, _, _ = torus
    _go("run", script, tmp_path / "whole")
    mark = _scheduled(tmp_path / "whole")[0]
    assert sorted(_recorded(mark)) == sorted(SCALE_KEYS)
    broken = _edited(mark, tmp_path / "broken_file", edit)
    for kind, flags in (("launch", ("--layout", str(three))), ("run", ())):
        out = tmp_path / f"refused_{kind}"
        done = _go(kind, script, out, *flags, "--checkpoint", str(broken), check=False)
        text = " ".join((done.stdout + done.stderr).replace("│", " ").split())
        assert done.returncode != 0, f"{kind} resumed from the broken checkpoint:\n{text[-2000:]}"
        assert named in text, f"{kind} did not name the refusal:\n{text[-3000:]}"
        assert not sorted(out.glob("*.h5")), f"the refused {kind} published {sorted(p.name for p in out.glob('*.h5'))}"


@pytest.mark.parametrize("fault, named", [("stage", "stage 1 of the initial reductions on worker 1"), ("faces", "the initial state of worker 1's tiles")])
def test_a_worker_failing_its_seed_ends_its_peers_on_a_named_reason_before_any_checkpoint(tmp_path: Path, torus, fault: str, named: str) -> None:
    script, three, _, _ = torus
    out = tmp_path / fault
    clock = time.monotonic()
    done = _go("launch", script, out, "--layout", str(three), "--explain-plan", env={**ph.environment(), "SIMBI_TEST_SEED_FAULT": f"{fault}:1"}, check=False)
    elapsed = time.monotonic() - clock
    text = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0, f"the launch with a failing worker succeeded:\n{text[-2000:]}"
    # the session's own waits run to 600 s: peers that end on the failing worker's word end long before
    assert elapsed < 120.0, f"the launch took {elapsed:.0f} s to end"
    assert f"the fixture fails this worker's {'second reduction' if fault == 'stage' else 'faces'}" in text, text[-3000:]
    for peer in (0, 2):
        told = re.search(rf"worker {peer} agreeing on an initial value: WorkerId\(1\) aborted \(\w+\): {re.escape(named)}", text)
        assert told, f"worker {peer} did not end on worker 1's reason:\n{text[-4000:]}"
    assert not sorted(out.glob("*.h5")), f"the failed launch published {sorted(p.name for p in out.glob('*.h5'))}"



AUDITED = re.compile(r"SIMBI launch fallback: worker=(\d+)/3 .* point_audits=(\d+) point_audit_faces=(\d+)")
STEPPED = re.compile(r"SIMBI launch: worker=(\d+)/3 steps=(\d+) rejections=0 ")


def test_a_launch_audited_at_every_exchange_reports_the_audits_it_ran(tmp_path: Path, torus) -> None:
    """each worker closes with the interface audits it ran outside the checkpoints: one as the
    launch primes, and under SIMBI_FABRIC_AUDIT=all one more after each of the two stages of
    every step, each comparing the faces the priming audit compared"""
    script, three, _, _ = torus

    def audits(out: str, every: bool) -> tuple[dict[int, tuple[int, int]], int]:
        env = ph.environment()
        env.pop("SIMBI_FABRIC_AUDIT", None)
        if every:
            env["SIMBI_FABRIC_AUDIT"] = "all"
        text = _go("launch", script, tmp_path / out, "--layout", str(three), env=env).stderr
        (steps,) = {int(steps) for _, steps in STEPPED.findall(text)}
        found = {int(worker): (int(count), int(faces)) for worker, count, faces in AUDITED.findall(text)}
        assert sorted(found) == [0, 1, 2], f"audit counts of workers {sorted(found)}:\n{text[-2000:]}"
        return found, steps

    primed, steps = audits("primed", every=False)
    assert steps > 0 and all(count == 1 for count, _ in primed.values()) and sum(faces for _, faces in primed.values()) > 0, f"audits without the switch: {primed}"
    every, same_steps = audits("every", every=True)
    assert same_steps == steps
    for worker in range(3):
        assert every[worker] == (1 + 2 * steps, (1 + 2 * steps) * primed[worker][1]), f"worker {worker}: {every[worker]} audits and faces over {steps} steps against {primed[worker]} primed"
