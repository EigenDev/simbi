# =============================================================================
# test_tiled_census.py
#
# a census on host tiles and on launched workers records the single grid's (or
# hierarchy's) samples bit for bit: every tile reduces its own cells, the exact
# partial sums merge across tiles and workers into the whole grid's and round
# once, extrema merge exactly, and every tile records the merged sample. so,
# against one device:
# - an additive census binned in radius and an extremal one binned in x, on six
#   uneven host tiles of an unrefined blast and on two and three launched
#   workers, write the same census groups and sampling schedules bit for bit;
# - the same censuses over a refined blast on two host tiles and two workers cut
#   through the patch, every level's leaf cells counted once;
# - a run resumed onto another partition, on host tiles and on workers,
#   continues the sampling schedule: the records of the two segments
#   concatenate to the uninterrupted record, with no duplicate and no extra
#   first sample;
# - a census sampling every refined level's own steps records the single
#   hierarchy's rows, level by level, on two host tiles and on two and three
#   launched workers, the three cutting the root so two workers hold no tile
#   of the refined level, and a run resumed onto another partition continues
#   every level's schedule;
# - a rigid wall cut by the tiles leaves its interior out of every tile's and
#   every worker's census: the counted cells equal an independent count of the
#   leaf cells whose centroid lies outside the wall, unrefined and refined;
# - an extremal census over an expression undefined on part of the grid
#   (sqrt of a negative argument) records NaN wherever a bin holds such a cell,
#   as the single grid's reducer does, on six host tiles and two workers and on
#   the refined grid: a NaN partial absorbs every other in the merge, whatever
#   the partition or the merge order;
# - the excised core of a kerr-schild box cut by two launched workers stays out
#   of the census: the counted cells equal an independent count of the cells
#   whose centroid lies outside the excision sphere, by the excision kernels'
#   own predicate.
# - a stage rejected on one launched worker leaves one row per accepted step:
#   the replayed attempt adds none, the interval census follows the schedule
#   of the accepted steps, and three uneven workers record one worker's rows;
# - an accumulating census folds one sample per due step into its row, counts
#   them, and a run resumed onto another partition continues the row the
#   checkpoint holds to the uninterrupted run's bits.
# the censuses vary over the run and the sampling interval skips steps, so the
# comparisons exercise the merge and the schedule. every arm runs on the
# session's backend and placement (parity_harness), its single-device
# references and host tiles as fresh processes; the arm on host tiles alone
# involves no launch and runs under the local placement.
#
# run: pytest -m simulation simbi/simulation/tests/test_tiled_census.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================
import os
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pytest

import simbi.expression as expr
from simbi import ProblemParam
from simbi.reader.census import read_census
from simbi.simulation.tests import parity_harness as ph
from simbi.types.bodies import BodyCapability, ImmersedBodyConfig, RigidProperties
from simbi.types.shape import Shape
from simbi_configs.examples.newtonian.refined_blast import RefinedBlast

pytestmark = pytest.mark.simulation

RESOLUTION = (24, 24, 1)
STEPS = 8
# the blast's unrefined timestep is near 1e-3 at this resolution: the interval samples every third
# step, so either half of a resumed run holds a sample
INTERVAL = 2.5e-3


def _shells(cadence=expr.Cadence.ROOT_STEP):
    g = expr.ExprGraph()
    x, y = expr.variable("x", g), expr.variable("y", g)
    mass = expr.density(g) * expr.cell_volume(g)
    r = expr.sqrt(x * x + y * y)
    return expr.Census(
        name="shells",
        axes=[expr.BinAxis("r", r, [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.8])],
        values={"mass": mass, "energy": expr.pressure(g) * expr.cell_volume(g), "mass_x": mass * x},
        cadence=cadence,
    ).serialize()


def _peak(cadence=expr.Cadence.ROOT_STEP):
    g = expr.ExprGraph()
    x = expr.variable("x", g)
    return expr.Census(
        name="peak",
        axes=[expr.BinAxis("x", x, [-0.5, -0.2, 0.0, 0.2, 0.5])],
        values={"pressure": expr.pressure(g)},
        op=expr.ReductionOp.MAX,
        sample_interval=INTERVAL,
        cadence=cadence,
    ).serialize()


def _swept():
    """the shells' mass folded over the samples the interval takes into one row, which counts the
    samples it holds"""
    g = expr.ExprGraph()
    x, y = expr.variable("x", g), expr.variable("y", g)
    return expr.Census(
        name="swept",
        axes=[expr.BinAxis("r", expr.sqrt(x * x + y * y), [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.8])],
        values={"mass": expr.density(g) * expr.cell_volume(g)},
        sample_interval=INTERVAL,
        accumulate=True,
    ).serialize()


class CensusedBlast(RefinedBlast):
    @property
    def census_expressions(self):
        return [_shells(), _peak(), _swept()]


def _undefined_extrema():
    """sqrt(x - 0.3) is NaN on every cell left of x = 0.3, so every x bin holds a NaN cell; the
    pressure peak beside it is finite everywhere. the bins leave parts empty: the root tiles right
    of a cut hold no cell of the left bins, and the fine patch [-0.25, 0.25] none left of -0.3, so
    an empty part's identity meets a NaN partial in every merge"""
    g = expr.ExprGraph()
    x = expr.variable("x", g)
    root = expr.sqrt(x - 0.3)
    axes = [expr.BinAxis("x", x, [-0.5, -0.3, -0.1, 0.5])]
    return [
        expr.Census(name="upper", axes=axes, values={"root": root}, op=expr.ReductionOp.MAX).serialize(),
        expr.Census(name="lower", axes=axes, values={"root": root}, op=expr.ReductionOp.MIN).serialize(),
        expr.Census(name="finite", axes=axes, values={"pressure": expr.pressure(g)}, op=expr.ReductionOp.MAX).serialize(),
    ]


class UndefinedExtremaBlast(RefinedBlast):
    @property
    def census_expressions(self):
        return _undefined_extrema()


class FlatUndefinedExtremaBlast(UndefinedExtremaBlast):
    refinement_enabled: Annotated[bool, ProblemParam(False, description="flat")]


UNDEFINED = {False: "FlatUndefinedExtremaBlast", True: "UndefinedExtremaBlast"}


class FlatCensusedBlast(CensusedBlast):
    refinement_enabled: Annotated[bool, ProblemParam(False, description="flat")]


class PerLevelCensusedBlast(RefinedBlast):
    @property
    def census_expressions(self):
        return [_shells(expr.Cadence.PER_LEVEL_STEP), _peak(expr.Cadence.PER_LEVEL_STEP)]


# a wall wholly inside the refined patch [-0.25, 0.25]^2, crossed by the cuts x = 9, 12, 17 and y = 13
WALL_CENTER, WALL_RADIUS = (0.07, -0.04), 0.17


def _gas_cells():
    g = expr.ExprGraph()
    return expr.Census(name="gas", axes=[], values={"cells": expr.constant(1.0, g)}).serialize()


class WalledBlast(RefinedBlast):
    @property
    def census_expressions(self):
        return [_gas_cells()]

    @property
    def immersed_bodies(self):
        return [ImmersedBodyConfig(capability=BodyCapability.RIGID, mass=0.0, radius=WALL_RADIUS, position=WALL_CENTER,
                                   velocity=(0.0, 0.0), rigid=RigidProperties(inertia=1.0, apply_no_slip=True))]


class FlatWalledBlast(WalledBlast):
    refinement_enabled: Annotated[bool, ProblemParam(False, description="flat")]


# a slab spinning about its center inside the refined patch, crossed by the same cuts; its mask
# turns as Rodrigues(z, omega t) between samples
SPIN_CENTER, SPIN_HALF, SPIN_OMEGA = (0.005, -0.01), (0.21, 0.11), 120.0


class SpinningWalledBlast(RefinedBlast):
    @property
    def census_expressions(self):
        return [_gas_cells()]

    @property
    def immersed_bodies(self):
        slab = Shape.box((0.0, 0.0, 0.0), (*SPIN_HALF, 1.0))
        return [ImmersedBodyConfig(capability=BodyCapability.RIGID, mass=0.0, radius=0.24, position=SPIN_CENTER,
                                   velocity=(0.0, 0.0), rigid=RigidProperties(inertia=1.0, apply_no_slip=True,
                                                                              shape=slab, omega=SPIN_OMEGA))]


class FlatSpinningWalledBlast(SpinningWalledBlast):
    refinement_enabled: Annotated[bool, ProblemParam(False, description="flat")]


ARMS = {False: "FlatCensusedBlast", True: "CensusedBlast"}
PER_LEVEL = {True: "PerLevelCensusedBlast"}
WALLED = {False: "FlatWalledBlast", True: "WalledBlast"}
SPINNING = {False: "FlatSpinningWalledBlast", True: "SpinningWalledBlast"}


def _final(out: Path) -> Path:
    (final,) = sorted(out.glob("*final*.h5"))
    return final


def _run(out: Path, gpus: int, refined: bool, steps: int = STEPS, cls=None, **kwargs) -> Path:
    """the blast `cls` on the session's backend in a fresh process, one device or `gpus` host
    tiles; its final checkpoint"""
    name = (cls or globals()[ARMS[refined]]).__name__
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from simbi.simulation.tests.test_tiled_census import RESOLUTION, {name}\n"
        f"p = {name}(resolution=RESOLUTION, gpus={gpus}, data_directory=sys.argv[1], checkpoint_interval=1.0e9, **{kwargs!r})\n"
        f"runner.run(p, compute_mode=sys.argv[2], max_steps={steps})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out), ph.BACKEND), f"{name} on {gpus} device(s) to step {steps}", devices=gpus)
    return _final(out)


def _launch(tmp_path: Path, refined: bool, out: Path, workers: int, cuts: list, steps: int = STEPS, checkpoint: Path | None = None,
            arms: dict = ARMS) -> Path:
    """the final checkpoint of `_launched`"""
    return _launched(tmp_path, refined, out, workers, cuts, steps=steps, checkpoint=checkpoint, arms=arms).final


def _launched(tmp_path: Path, refined: bool, out: Path, workers: int, cuts: list | None, steps: int = STEPS, checkpoint: Path | None = None,
              arms: dict = ARMS, inject: str | None = None, shape: tuple | None = None) -> ph.Launch:
    """the blast `arms[refined]` launched on `workers` workers cut at `cuts`, or in the even
    `shape`, on the session's backend and placement, with no experimental opt-in and the fault
    `inject` names"""
    problem = arms[refined]
    script = tmp_path / f"launched_{problem.lower()}.py"
    script.write_text(f"from simbi.simulation.tests.test_tiled_census import {problem} as Base\n\n\nclass Launched{problem}(Base):\n    pass\n")
    args = ["--max-steps", str(steps), "--resolution", ",".join(str(r) for r in RESOLUTION), "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = ph.environment(inject)
    env["PYTHONPATH"] = os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")])
    return ph.launch(script, out, workers=workers, cuts=cuts, shape=shape, args=args, env=env)


def _census_groups(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def keep(prefix: str, name: str, obj) -> None:
        if isinstance(obj, h5py.Dataset):
            out[f"{prefix}/{name}"] = obj[()]
        for key, value in obj.attrs.items():
            out[f"{prefix}/{name}@{key}"] = np.asarray(value)

    with h5py.File(path, "r") as f:
        for group in ("census", "census_schedule"):
            if group in f:
                f[group].visititems(lambda name, obj, g=group: keep(g, name, obj))
    return out


def _assert_same_census(got: Path, want: Path, label: str) -> None:
    xs, ys = _census_groups(got), _census_groups(want)
    assert ys, f"{label}: the reference wrote no census"
    assert xs.keys() == ys.keys(), f"{label}: census entries differ: {sorted(xs.keys() ^ ys.keys())}"
    for name, x in xs.items():
        np.testing.assert_array_equal(x, ys[name], err_msg=f"{label}: {name}")


def _assert_exercised(path: Path) -> None:
    shells, peak = read_census(str(path), "shells"), read_census(str(path), "peak")
    assert len(shells.time) == STEPS, f"the per-step census holds {len(shells.time)} rows"
    assert 1 < len(peak.time) < STEPS, f"the interval census holds {len(peak.time)} rows; the interval skips nothing"
    assert not np.array_equal(shells.values[0], shells.values[-1]), "the census never changed; the comparison is vacuous"
    swept = read_census(str(path), "swept")
    assert swept.accumulated and len(swept.time) == 1, f"the accumulating census holds {len(swept.time)} rows"
    # one fold per sample the interval takes: the accumulating row counts the interval census's rows
    assert swept.n_samples[0] == len(peak.time) and swept.t_start[0] == peak.time[0] and swept.time[0] == peak.time[-1], (
        f"the accumulating row folds {swept.n_samples[0]} samples over [{swept.t_start[0]}, {swept.time[0]}]; the interval census holds {peak.time}")


def _assert_continues(whole: Path, first: Path, resumed: Path, label: str) -> None:
    for name in ("shells", "peak"):
        want, head, tail = (read_census(str(p), name) for p in (whole, first, resumed))
        assert len(head.time) > 0 and len(tail.time) > 0, f"{label} {name}: a segment recorded nothing"
        np.testing.assert_array_equal(np.concatenate([head.time, tail.time]), want.time, err_msg=f"{label} {name}: sample times")
        np.testing.assert_array_equal(np.concatenate([head.values, tail.values]), want.values, err_msg=f"{label} {name}: samples")
    # the accumulating row continues from the rows the checkpoint holds: the resumed run ends on
    # the uninterrupted run's row, its count of folded samples and its first sample time included
    want, head, tail = (read_census(str(p), "swept") for p in (whole, first, resumed))
    assert 0 < head.n_samples[0] < want.n_samples[0], f"{label} swept: the first segment folded {head.n_samples[0]} of {want.n_samples[0]} samples; the resume folds none"
    for field in ("time", "values", "n_samples", "t_start", "dropped"):
        np.testing.assert_array_equal(getattr(tail, field), getattr(want, field), err_msg=f"{label} swept: {field}")


@ph.local_only
@pytest.mark.parametrize("refined", [False, True])
def test_a_census_on_host_tiles_records_the_single_grids_samples(tmp_path: Path, refined: bool) -> None:
    single = _run(tmp_path / "single", 1, refined)
    _assert_exercised(single)
    # x = 9 and 17 and y = 13 cut six uneven tiles, the blast's center beside the cut at y = 13;
    # x = 12 cuts the refined patch in two
    gpus, cuts = (2, [[12], []]) if refined else (6, [[9, 17], [13]])
    tiles = _run(tmp_path / "tiles", gpus, refined, decompose=cuts)
    ph.disagreement(_assert_same_census, tiles, single, f"{gpus} {'refined ' if refined else ''}host tiles")


@pytest.mark.parametrize("refined", [False, True])
def test_a_census_on_launched_workers_records_the_single_grids_samples(tmp_path: Path, refined: bool) -> None:
    single = _run(tmp_path / "single", 1, refined)
    _assert_exercised(single)
    layouts = [("two", 2, [[12], []])] + ([] if refined else [("three", 3, [[6, 15], []])])
    for tag, workers, cuts in layouts:
        got = _launch(tmp_path, refined, tmp_path / tag, workers, cuts)
        ph.disagreement(_assert_same_census, got, single, f"{'refined ' if refined else ''}census on {workers} workers")


@pytest.mark.parametrize("refined", [False, True])
def test_a_tiled_census_resumed_onto_another_partition_continues_the_schedule(tmp_path: Path, refined: bool) -> None:
    whole = _run(tmp_path / "single", 1, refined)
    first = _run(tmp_path / "first", 2, refined, steps=STEPS // 2 + 1, decompose=[[12], []])
    resumed = _run(tmp_path / "resumed", 3, refined, decompose=[[8, 15], []], checkpoint_file=str(first))
    ph.disagreement(_assert_continues, whole, first, resumed, "host tiles")
    launched_first = _launch(tmp_path, refined, tmp_path / "launched_first", 2, [[12], []], steps=STEPS // 2 + 1)
    launched_resumed = _launch(tmp_path, refined, tmp_path / "launched_resumed", 3, [[8, 15], []], checkpoint=launched_first)
    ph.disagreement(_assert_continues, whole, launched_first, launched_resumed, "launched workers")


REJECTED_STEP = 4


def _due(times: np.ndarray, interval: float) -> np.ndarray:
    """the samples an interval census takes of the accepted steps ending at `times`: the first
    step, then every step at least `interval` past the last sample taken"""
    kept = [times[0]]
    for t in times[1:]:
        if t - kept[-1] >= interval:
            kept.append(t)
    return np.asarray(kept)


def _assert_one_row_per_accepted_step(path: Path, clean: Path, label: str) -> None:
    shells, peak, unrejected = read_census(str(path), "shells"), read_census(str(path), "peak"), read_census(str(clean), "shells")
    assert len(shells.time) == STEPS, f"{label}: the per-step census holds {len(shells.time)} rows over {STEPS} accepted steps"
    assert np.all(np.diff(shells.time) > 0.0), f"{label}: the per-step census repeats a time: {shells.time}"
    # the premise: the rejection changed the accepted steps, so the rejected attempt was replayed
    assert not np.array_equal(shells.time, unrejected.time), f"{label}: the accepted steps are the unrejected run's; the rejection replayed nothing"
    np.testing.assert_array_equal(shells.time[:REJECTED_STEP - 1], unrejected.time[:REJECTED_STEP - 1], err_msg=f"{label}: steps ahead of the rejection")
    np.testing.assert_array_equal(shells.values[:REJECTED_STEP - 1], unrejected.values[:REJECTED_STEP - 1], err_msg=f"{label}: samples ahead of the rejection")
    with h5py.File(path, "r") as f:
        assert shells.time[-1] == float(f["level_0"].attrs["time"]), f"{label}: the last row is apart from the checkpoint's clock"
    want = _due(shells.time, INTERVAL)
    assert 1 < len(want) < STEPS, f"{label}: the interval census is due at {len(want)} of {STEPS} steps; the interval skips nothing"
    np.testing.assert_array_equal(peak.time, want, err_msg=f"{label}: the interval census against the schedule of the accepted steps")
    swept = read_census(str(path), "swept")
    assert swept.n_samples[0] == len(want), f"{label}: the accumulating row folds {swept.n_samples[0]} samples over {len(want)} due steps"


def test_a_stage_rejected_on_one_worker_leaves_one_census_row_per_accepted_step(tmp_path: Path) -> None:
    """the flat blast with a stage of one root step rejected on one worker: every worker replays
    the step, the per-step census holds one row per accepted step with strictly increasing times,
    the interval census holds exactly the rows the schedule gives over those accepted steps, and
    three uneven workers record the single worker's rows bit for bit"""
    clean = _launched(tmp_path, False, tmp_path / "clean", 1, None, shape=(1, 1))
    assert clean.reports() == {0: (STEPS, 0)}, f"(steps, rejections) per worker {clean.reports()}"
    one = _launched(tmp_path, False, tmp_path / "one", 1, None, shape=(1, 1), inject=f"reject:0:{REJECTED_STEP}:1")
    assert one.reports() == {0: (STEPS, 1)}, f"(steps, rejections) per worker {one.reports()}"
    three = _launched(tmp_path, False, tmp_path / "three", 3, [[6, 15], []], inject=f"reject:1:{REJECTED_STEP}:1")
    assert three.reports() == {w: (STEPS, 1) for w in range(3)}, f"(steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    for run, label in ((one, "one worker"), (three, "three workers")):
        _assert_one_row_per_accepted_step(run.final, clean.final, label)
    ph.disagreement(_assert_same_census, three.final, one.final, "a rejected stage on three workers against one")


def _assert_per_level_exercised(path: Path) -> None:
    shells, peak = read_census(str(path), "shells"), read_census(str(path), "peak")
    assert shells.levels == (0, 1), f"the per-level census holds levels {shells.levels}"
    root, fine = shells.for_level(0), shells.for_level(1)
    assert len(root.time) == STEPS and len(fine.time) == 2 * STEPS, f"rows per level: {len(root.time)}, {len(fine.time)}"
    assert 1 < len(peak.for_level(1).time) < 2 * STEPS, "the per-level interval skips no fine substep"
    assert not np.array_equal(fine.values[0], fine.values[-1]), "the fine level's census never changed; the comparison is vacuous"


def test_a_per_level_census_on_refined_tiles_and_workers_records_the_single_hierarchys_rows(tmp_path: Path) -> None:
    single = _run(tmp_path / "single", 1, True, cls=PerLevelCensusedBlast)
    _assert_per_level_exercised(single)
    tiles = _run(tmp_path / "tiles", 2, True, cls=PerLevelCensusedBlast, decompose=[[12], []])
    ph.disagreement(_assert_same_census, tiles, single, "two refined host tiles")
    two = _launch(tmp_path, True, tmp_path / "two", 2, [[12], []], arms=PER_LEVEL)
    ph.disagreement(_assert_same_census, two, single, "two workers")
    # the patch spans root cells 6..18: the cuts at 4 and 20 leave the outer workers no refined tile
    three = _launch(tmp_path, True, tmp_path / "three", 3, [[4, 20], []], arms=PER_LEVEL)
    ph.disagreement(_assert_same_census, three, single, "three workers, two holding no refined tile")


def test_a_per_level_census_resumed_onto_another_partition_continues_every_level(tmp_path: Path) -> None:
    whole = _run(tmp_path / "whole", 1, True, cls=PerLevelCensusedBlast)
    first = _run(tmp_path / "first", 2, True, steps=STEPS // 2 + 1, cls=PerLevelCensusedBlast, decompose=[[12], []])
    resumed = _launch(tmp_path, True, tmp_path / "resumed", 3, [[4, 20], []], checkpoint=first, arms=PER_LEVEL)
    for name in ("shells", "peak"):
        want, head, tail = (read_census(str(p), name) for p in (whole, first, resumed))
        for level in (0, 1):
            w, h, t = want.for_level(level), head.for_level(level), tail.for_level(level)
            assert len(h.time) > 0 and len(t.time) > 0, f"{name} level {level}: a segment recorded nothing"
            ph.disagreement(_assert_concatenates, h, t, w, f"{name} level {level}")


def _assert_concatenates(head, tail, whole, label: str) -> None:
    """the two segments' sample times and samples concatenate to the uninterrupted record"""
    np.testing.assert_array_equal(np.concatenate([head.time, tail.time]), whole.time, err_msg=f"{label}: sample times")
    np.testing.assert_array_equal(np.concatenate([head.values, tail.values]), whole.values, err_msg=f"{label}: samples")


def _leaf_cells_outside(refined: bool, inside) -> int:
    """the leaf cells whose centroid lies outside the body `inside(xx, yy)`, counted from the grid
    alone"""
    def outside(n: int, lo: float, hi: float, keep) -> int:
        h = (hi - lo) / n
        c = lo + (np.arange(n) + 0.5) * h
        xx, yy = np.meshgrid(c, c, indexing="ij")
        return int(np.count_nonzero(keep(xx, yy) & ~inside(xx, yy)))

    everywhere = lambda xx, yy: np.ones_like(xx, dtype=bool)  # noqa: E731
    if not refined:
        return outside(RESOLUTION[0], -0.5, 0.5, everywhere)
    uncovered = lambda xx, yy: ~((np.abs(xx) < 0.25) & (np.abs(yy) < 0.25))  # noqa: E731
    return outside(RESOLUTION[0], -0.5, 0.5, uncovered) + outside(RESOLUTION[0], -0.25, 0.25, everywhere)


def _gas_cell_count(refined: bool) -> int:
    """the leaf cells whose centroid lies outside the round wall"""
    return _leaf_cells_outside(refined, lambda xx, yy: np.hypot(xx - WALL_CENTER[0], yy - WALL_CENTER[1]) < WALL_RADIUS)


def _outside_slab(refined: bool, t: float) -> int:
    """the leaf cells whose centroid lies outside the slab turned by omega t: the body-frame point
    of a centroid is R(omega t)^T (x - center)"""
    c, s = np.cos(SPIN_OMEGA * t), np.sin(SPIN_OMEGA * t)

    def inside(xx, yy):
        dx, dy = xx - SPIN_CENTER[0], yy - SPIN_CENTER[1]
        return (np.abs(c * dx + s * dy) < SPIN_HALF[0]) & (np.abs(-s * dx + c * dy) < SPIN_HALF[1])

    return _leaf_cells_outside(refined, inside)


def _assert_gas_counts(gas, want: np.ndarray, label: str, excluded: str) -> None:
    """the gas census counts `want` cells at every sample and drops none out of its bins"""
    counts = gas.values.reshape(len(gas.time), -1)[:, 0]
    np.testing.assert_array_equal(counts, want, err_msg=label)
    np.testing.assert_array_equal(gas.dropped, 0, err_msg=f"{label}: {excluded} was reported out of the bins")


@pytest.mark.parametrize("refined", [False, True])
def test_a_wall_cut_by_tiles_leaves_its_interior_out_of_the_census(tmp_path: Path, refined: bool) -> None:
    want = _gas_cell_count(refined)
    leaves = RESOLUTION[0] ** 2 + (3 * RESOLUTION[0] ** 2 // 4 if refined else 0)
    assert 0 < want < leaves - 40, f"the wall masks {leaves - want} cells; the gate is vacuous"
    cls = globals()[WALLED[refined]]
    single = _run(tmp_path / "single", 1, refined, cls=cls)
    gpus, cuts = (2, [[12], []]) if refined else (6, [[9, 17], [13]])
    tiles = _run(tmp_path / "tiles", gpus, refined, cls=cls, decompose=cuts)
    launched = _launch(tmp_path, refined, tmp_path / "launched", 2, [[12], []], arms=WALLED)
    for label, path in (("single", single), (f"{gpus} host tiles", tiles), ("two workers", launched)):
        gas = read_census(str(path), "gas")
        assert len(gas.time) == STEPS, f"{label}: {len(gas.time)} rows"
        ph.disagreement(_assert_gas_counts, gas, np.full(STEPS, float(want)), f"{label}: counted gas cells", "a masked cell")


@pytest.mark.parametrize("refined", [False, True])
def test_a_spinning_slab_cut_by_tiles_masks_its_turned_geometry_at_each_sample(tmp_path: Path, refined: bool) -> None:
    cls = globals()[SPINNING[refined]]
    single = _run(tmp_path / "single", 1, refined, cls=cls)
    gpus, cuts = (2, [[12], []]) if refined else (6, [[9, 17], [13]])
    tiles = _run(tmp_path / "tiles", gpus, refined, cls=cls, decompose=cuts)
    launched = _launch(tmp_path, refined, tmp_path / "launched", 2, [[12], []], arms=SPINNING)
    want = np.array([_outside_slab(refined, t) for t in read_census(str(single), "gas").time], dtype=float)
    assert len(np.unique(want)) > 2, f"the slab's count changes {len(np.unique(want)) - 1} times; the turn is vacuous"
    assert want.min() < _leaf_cells_outside(refined, lambda xx, yy: np.zeros_like(xx, dtype=bool)) - 40, "the slab masks too few cells"
    for label, path in (("single", single), (f"{gpus} host tiles", tiles), ("two workers", launched)):
        gas = read_census(str(path), "gas")
        assert len(gas.time) == STEPS, f"{label}: {len(gas.time)} rows"
        ph.disagreement(_assert_gas_counts, gas, np.array([_outside_slab(refined, t) for t in gas.time], dtype=float),
                        f"{label}: counted gas cells against the slab turned to each sample time", "a masked cell")


@pytest.mark.parametrize("refined", [False, True])
def test_an_undefined_extremum_records_the_single_grids_nan_on_tiles_and_workers(tmp_path: Path, refined: bool) -> None:
    cls = globals()[UNDEFINED[refined]]
    single = _run(tmp_path / "single", 1, refined, cls=cls)
    upper, lower, finite = (read_census(str(single), name) for name in ("upper", "lower", "finite"))
    # premise: the reducer propagates a NaN cell into its bin; the pressure peak stays finite
    assert len(upper.time) == STEPS, f"the single grid recorded {len(upper.time)} rows"
    assert np.isnan(upper.values).all() and np.isnan(lower.values).all(), "the single grid left a NaN bin finite"
    assert np.isfinite(finite.values).all(), "the pressure peak is not finite"
    gpus, cuts = (2, [[12], []]) if refined else (6, [[9, 17], [13]])
    tiles = _run(tmp_path / "tiles", gpus, refined, cls=cls, decompose=cuts)
    ph.disagreement(_assert_same_census, tiles, single, f"{gpus} {'refined ' if refined else ''}host tiles")
    launched = _launch(tmp_path, refined, tmp_path / "launched", 2, [[12], []], arms=UNDEFINED)
    ph.disagreement(_assert_same_census, launched, single, "two workers")


EXCISED = '''
import simbi.expression as expr
from simbi_configs.examples.grhd.gr_bondi_cartesian import GrBondiCartesian


class CensusedBondi(GrBondiCartesian):
    """the excised kerr-schild bondi box counting its gas cells"""

    @property
    def census_expressions(self):
        g = expr.ExprGraph()
        return [expr.Census(name="gas", axes=[], values={"cells": expr.constant(1.0, g)}).serialize()]
'''
GR_RES = 24
GR_STEPS = 3
GR_FLAGS = ["--domain-radius", "0.4", "--excision-radius", "1.6"]


def _outside_excision(half_width: float, r_exc: float) -> int:
    """the cells whose centroid lies outside the excision sphere, by the kernels' predicate at zero
    spin: r_ks^2 = d + sqrt(d^2) with d = |x|^2 / 2, excised below r_exc^2"""
    c = -half_width + (np.arange(GR_RES) + 0.5) * (2.0 * half_width / GR_RES)
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    rr2 = x * x + y * y + z * z
    d = 0.5 * rr2
    return int(np.count_nonzero(~(d + np.sqrt(d * d) < r_exc * r_exc)))


def test_an_excised_core_cut_by_workers_stays_out_of_the_census(tmp_path: Path) -> None:
    (tmp_path / "censused_bondi.py").write_text(EXCISED)
    env = ph.environment()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")])
    snippet = (
        "import sys\nfrom simbi.simulation import runner\nfrom censused_bondi import CensusedBondi\n"
        f"p = CensusedBondi(resolution=({GR_RES},) * 3, domain_radius=0.4, excision_radius=1.6, data_directory=sys.argv[1], checkpoint_interval=1e9)\n"
        f"runner.run(p, compute_mode=sys.argv[2], max_steps={GR_STEPS})\n"
        "p.setup()\nprint('HALF', p.bounds[0][1])\n"
    )
    single = ph.python(ph.snippet_args(snippet, str(tmp_path / "single"), ph.BACKEND), "excised bondi on one device", env=env)
    half = float(next(line.split()[1] for line in single.stdout.splitlines() if line.startswith("HALF")))
    want = _outside_excision(half, 1.6)
    assert 0 < want < GR_RES**3 - 20, f"the core excises {GR_RES**3 - want} cells; the gate is vacuous"
    script = tmp_path / "launched_bondi.py"
    script.write_text("from censused_bondi import CensusedBondi as Base\n\n\nclass LaunchedBondi(Base):\n    pass\n")
    args = ["--max-steps", str(GR_STEPS), "--resolution", ",".join([str(GR_RES)] * 3), *GR_FLAGS, "--checkpoint-interval", "1e9"]
    ph.launch(script, tmp_path / "launched", workers=2, cuts=[[GR_RES // 2], [], []], args=args, env=env)
    for label, out in (("one device", tmp_path / "single"), ("two workers", tmp_path / "launched")):
        gas = read_census(str(_final(out)), "gas")
        assert len(gas.time) == GR_STEPS, f"{label}: {len(gas.time)} rows"
        ph.disagreement(_assert_gas_counts, gas, np.full(GR_STEPS, float(want)), f"{label}: counted gas cells", "an excised cell")

