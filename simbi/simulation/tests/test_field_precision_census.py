# =============================================================================
# test_field_precision_census.py
#
# registered censuses on single-precision fields, through the runner and
# `simbi launch`. a census reads each stored f32 value widened exactly to f64
# and evaluates its expressions, its bin edges and its accumulators in f64, so
# its rows are the census of the stored values. the relativistic vortex carries
# three censuses binned on the density: the cells and the summed product of
# density and pressure per bin at every step, the largest product per bin at
# every step, and the cell counts folded over an interval's samples into one
# accumulating row. the interior edges sit a quarter of the way from a density
# the final state stores to the next f32 value, so each edge rounds in f32 onto
# a stored density and separates it from the bin an f32 comparison picks.
# - one grid: the last per-step row is the count of the checkpoint's stored
#   densities, widened, against the f64 edges, and the largest f64 product of
#   the widened density and pressure; an f32 comparison counts otherwise and
#   an f32 product differs
# - four uneven in-process tiles and three uneven launched workers record the
#   single grid's rows bit for bit
# - a stage rejected on one of three uneven workers leaves one row per accepted
#   step and the rows of one worker under the same rejection, whose last row
#   again counts the checkpoint's stored densities
# - a run resumed onto another partition, in process and launched, continues
#   the per-step rows and the accumulating row of the uninterrupted run
# every arm runs on the host backend.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_census.py
# =============================================================================

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.reader.census import read_census
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_tiled_census import _assert_same_census

pytestmark = [pytest.mark.simulation, ph.cpu_only]

NX, NY = 24, 20
STEPS = 8
REJECTED_STEP = 4
BINS = 6
# the sampling interval of the accumulating census: several steps apart, several samples a run
INTERVAL = 0.012
TILE_CUTS = [[7], [5]]
WORKER_CUTS = [[7, 15], []]
ACROSS = [[], [9]]

SCRIPT = '''
import json
import os
from typing import Annotated

import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang as Base

EDGES = json.loads(os.environ["CENSUS_EDGES"])


class CensusedVortex(Base):
    gpus: Annotated[int, ProblemParam(int(os.environ.get("CENSUS_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("CENSUS_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    @property
    def census_expressions(self):
        g = expr.ExprGraph()
        rho, pre = expr.density(g), expr.pressure(g)
        axes = [expr.BinAxis("rho", rho, EDGES)]
        return [
            expr.Census(name="budget", axes=axes, values={"cells": expr.constant(1.0, g), "product": rho * pre}).serialize(),
            expr.Census(name="peak", axes=axes, values={"product": rho * pre}, op=expr.ReductionOp.MAX).serialize(),
            expr.Census(name="swept", axes=axes, values={"cells": expr.constant(1.0, g)}, sample_interval=%r, accumulate=True).serialize(),
        ]
''' % INTERVAL

COMMON = ["--resolution", f"{NX},{NY},1", "--checkpoint-interval", "1e9", "--field-precision", "f32"]


def _environment(edges: list[float], inject: str | None = None, tiles: int = 1, cuts=None) -> dict[str, str]:
    env = dict(ph.environment(inject), CENSUS_EDGES=json.dumps(edges), SYMBI_GPU_OVERSUBSCRIBE="1")
    if tiles > 1:
        env.update(CENSUS_TILES=str(tiles), CENSUS_CUTS=json.dumps(cuts))
    return env


def _final(out: Path) -> Path:
    found = sorted(out.glob("*final*.h5"))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.iterdir()) if out.exists() else 'nothing'}"
    return found[0]


def _run(script: Path, out: Path, edges: list[float], steps: int = STEPS, tiles: int = 1, cuts=None, checkpoint: Path | None = None) -> Path:
    """the censused vortex in single precision on the host in a fresh process, whole or on
    in-process tiles, to `steps` accepted steps, from `checkpoint` when given"""
    resume = "" if checkpoint is None else f", checkpoint_file={str(checkpoint)!r}"
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        "from simbi.simulation import runner\n"
        f"from {script.stem} import CensusedVortex\n"
        f"p = CensusedVortex(resolution=({NX}, {NY}, 1), field_precision='f32', data_directory=sys.argv[1], checkpoint_interval=1.0e9{resume})\n"
        f"runner.run(p, compute_mode='cpu', max_steps={steps})\n"
    )
    done = subprocess.run([sys.executable, "-c", snippet, str(out)], capture_output=True, text=True, timeout=900, env=_environment(edges, tiles=tiles, cuts=cuts))
    assert done.returncode == 0, f"the run to step {steps} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return _final(out)


def _launch(script: Path, out: Path, edges: list[float], workers: int, steps: int = STEPS, inject: str | None = None, checkpoint: Path | None = None, **partition) -> ph.Launch:
    args = ["--max-steps", str(steps), *COMMON]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    return ph.launch(script, out, workers, args=args, env=_environment(edges, inject), **partition)


def _stored(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """the interior density and pressure a checkpoint stores, in their stored precision"""
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["field_precision"] in ("f32", b"f32"), "the checkpoint is no single-precision one"
        found = {}
        f["level_0"].visititems(lambda name, item: found.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) and "/primitives/" in f"/{name}" else None)
    rho = next(data for name, data in found.items() if name.endswith("primitives/rho"))
    pre = next(data for name, data in found.items() if name.endswith("primitives/pre"))

    def interior(a: np.ndarray) -> np.ndarray:
        a = a.reshape(a.shape[-2], a.shape[-1]) if a.ndim == 3 and a.shape[0] == 1 else a
        halo = (a.shape[0] - NY) // 2
        assert a.shape == (NY + 2 * halo, NX + 2 * halo), f"a stored primitive of shape {a.shape}"
        return a[halo : halo + NY, halo : halo + NX]

    rho, pre = interior(rho), interior(pre)
    assert rho.dtype == np.float32 and pre.dtype == np.float32
    return rho, pre


def _edges_beside(rho: np.ndarray) -> list[float]:
    """edges whose interior members each sit a quarter of the way from a stored density to the
    next f32 value, at the densities that cut the stored values into `BINS` equal parts"""
    values = np.unique(rho)
    picks = [values[(len(values) * kk) // BINS] for kk in range(1, BINS)]
    interior = [float(np.float64(v) + 0.25 * (np.float64(np.nextafter(v, np.float32(np.inf))) - np.float64(v))) for v in picks]
    return [0.0, *interior, 1.0e3]


def _host_census(path: Path, edges: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """from the stored values widened to f64: the cells per density bin against the f64 edges,
    the largest f64 product of density and pressure per bin, and the cells per bin against the
    edges rounded to f32"""
    rho, pre = _stored(path)
    wide_rho, wide_pre = rho.astype(np.float64).ravel(), pre.astype(np.float64).ravel()
    at = np.searchsorted(np.asarray(edges), wide_rho, side="right") - 1
    counts = np.bincount(at, minlength=BINS).astype(np.float64)
    peaks = np.array([(wide_rho[at == kk] * wide_pre[at == kk]).max() for kk in range(BINS)])
    rounded = np.asarray(edges, dtype=np.float32).astype(np.float64)
    narrow = np.bincount(np.searchsorted(rounded, wide_rho, side="right") - 1, minlength=BINS).astype(np.float64)
    # the premise of the product: f32 arithmetic on the stored values gives other numbers
    assert ((rho * pre).astype(np.float64).ravel() != wide_rho * wide_pre).mean() > 0.5, "the f32 products equal the f64 ones; the product is no test of the arithmetic"
    return counts, peaks, narrow


def _assert_counts_the_stored_values(path: Path, edges: list[float], label: str) -> None:
    counts, peaks, narrow = _host_census(path, edges)
    assert (counts > 0).all(), f"{label}: a density bin holds no cell: {counts}"
    assert not np.array_equal(counts, narrow), f"{label}: the edges rounded to f32 count the stored densities as the f64 edges do; the comparison is empty"
    budget, peak = read_census(str(path), "budget"), read_census(str(path), "peak")
    with h5py.File(path, "r") as f:
        clock = float(f["level_0"].attrs["time"])
    assert budget.time[-1] == clock and peak.time[-1] == clock, f"{label}: the last rows sit at {budget.time[-1]}, the checkpoint at {clock}"
    cells = budget.values[-1][:, list(budget.value_names).index("cells")]
    np.testing.assert_array_equal(cells, counts, err_msg=f"{label}: the cells per bin against the stored densities widened to f64")
    assert int(budget.dropped[-1]) == 0
    np.testing.assert_array_equal(peak.values[-1][:, 0], peaks, err_msg=f"{label}: the largest product per bin against the f64 product of the widened values")


@pytest.fixture(scope="module")
def vortex(tmp_path_factory) -> dict:
    """the script, the edges cut beside the densities the final state stores, and the single
    grid's run with them"""
    root = tmp_path_factory.mktemp("censused")
    script = root / "censused_vortex.py"
    script.write_text(SCRIPT)
    probe = _run(script, root / "probe", [0.0, 1.0e3])
    edges = _edges_beside(_stored(probe)[0])
    single = _run(script, root / "single", edges)
    # the edges leave the evolution alone: the run with them stores the probe's values
    for got, want in zip(_stored(single), _stored(probe)):
        assert got.tobytes() == want.tobytes(), "the run with the census edges stores other fields than the probe"
    return {"script": script, "edges": edges, "single": single}


def test_a_single_precision_census_counts_the_stored_values_widened(vortex) -> None:
    single, edges = vortex["single"], vortex["edges"]
    _assert_counts_the_stored_values(single, edges, "one grid")
    budget, swept = read_census(str(single), "budget"), read_census(str(single), "swept")
    assert len(budget.time) == STEPS, f"the per-step census holds {len(budget.time)} rows over {STEPS} steps"
    assert not np.array_equal(budget.values[0], budget.values[-1]), "the census never changed over the run"
    assert swept.accumulated and len(swept.time) == 1 and 1 < int(swept.n_samples[0]) < STEPS, f"the accumulating row folds {swept.n_samples} samples"
    # every sample counts every cell
    np.testing.assert_array_equal(swept.values[0].sum(), float(NX * NY * int(swept.n_samples[0])))


def test_tiles_and_workers_record_the_single_grids_single_precision_census(vortex, tmp_path: Path) -> None:
    script, edges, single = vortex["script"], vortex["edges"], vortex["single"]
    tiles = _run(script, tmp_path / "tiles", edges, tiles=4, cuts=TILE_CUTS)
    ph.disagreement(_assert_same_census, tiles, single, "four uneven in-process tiles, single precision")
    launched = _launch(script, tmp_path / "three", edges, 3, cuts=WORKER_CUTS)
    assert launched.reports() == {w: (STEPS, 0) for w in range(3)}, f"(steps, rejections) per worker {launched.reports()}"
    ph.disagreement(_assert_same_census, launched.final, single, "three uneven launched workers, single precision")
    for got, want in zip(_stored(launched.final), _stored(single)):
        assert got.tobytes() == want.tobytes(), "the launched workers store other fields than the single grid"


def test_a_rejected_stage_leaves_one_single_precision_census_row_per_accepted_step(vortex, tmp_path: Path) -> None:
    script, edges, single = vortex["script"], vortex["edges"], vortex["single"]
    one = _launch(script, tmp_path / "one", edges, 1, inject=f"reject:0:{REJECTED_STEP}:1", shape=(1, 1))
    assert one.reports() == {0: (STEPS, 1)}, f"(steps, rejections) per worker {one.reports()}"
    three = _launch(script, tmp_path / "three", edges, 3, inject=f"reject:1:{REJECTED_STEP}:1", cuts=WORKER_CUTS)
    assert three.reports() == {w: (STEPS, 1) for w in range(3)}, f"(steps, rejections) per worker {three.reports()}: a worker kept out of the rollback"
    clean = read_census(str(single), "budget")
    for run, label in ((one, "one worker"), (three, "three uneven workers")):
        budget = read_census(str(run.final), "budget")
        assert len(budget.time) == STEPS and (np.diff(budget.time) > 0).all(), f"{label}: {len(budget.time)} rows at {budget.time} over {STEPS} accepted steps"
        # the rows ahead of the rejected step are the unrejected run's, and the replay moved the clock
        np.testing.assert_array_equal(budget.values[:REJECTED_STEP], clean.values[:REJECTED_STEP], err_msg=f"{label}: rows ahead of the rejected step")
        np.testing.assert_array_equal(budget.time[:REJECTED_STEP], clean.time[:REJECTED_STEP])
        assert budget.time[REJECTED_STEP] < clean.time[REJECTED_STEP], f"{label}: the replayed step ends at {budget.time[REJECTED_STEP]}, the unrejected one at {clean.time[REJECTED_STEP]}"
        # the sample of the last accepted step counts the state the checkpoint stores
        counts, peaks, _ = _host_census(run.final, edges)
        np.testing.assert_array_equal(budget.values[-1][:, 0], counts, err_msg=f"{label}: the last row against the stored densities")
        np.testing.assert_array_equal(read_census(str(run.final), "peak").values[-1][:, 0], peaks, err_msg=f"{label}: the last peak row")
    ph.disagreement(_assert_same_census, three.final, one.final, "a rejected stage on three uneven workers against one, single precision")


def _assert_continues(whole: Path, first: Path, resumed: Path, label: str) -> None:
    for name in ("budget", "peak"):
        want, head, tail = (read_census(str(p), name) for p in (whole, first, resumed))
        assert 0 < len(head.time) < len(want.time), f"{label}: the first segment holds {len(head.time)} of {len(want.time)} {name} rows"
        np.testing.assert_array_equal(np.concatenate([head.time, tail.time]), want.time, err_msg=f"{label}: {name} times across the restart")
        np.testing.assert_array_equal(np.concatenate([head.values, tail.values]), want.values, err_msg=f"{label}: {name} rows across the restart")
    want, head, tail = (read_census(str(p), "swept") for p in (whole, first, resumed))
    assert 0 < int(head.n_samples[0]) < int(want.n_samples[0]), f"{label}: the first segment folds {head.n_samples[0]} of {want.n_samples[0]} samples"
    for field in ("time", "values", "n_samples", "t_start", "dropped"):
        np.testing.assert_array_equal(getattr(tail, field), getattr(want, field), err_msg=f"{label}: the accumulating row's {field}")


def test_a_single_precision_census_continues_across_a_repartitioned_resume(vortex, tmp_path: Path) -> None:
    script, edges, single = vortex["script"], vortex["edges"], vortex["single"]
    half = STEPS // 2 + 1
    # in process: one grid resumed onto four uneven tiles
    first = _run(script, tmp_path / "first", edges, steps=half)
    resumed = _run(script, tmp_path / "resumed", edges, tiles=4, cuts=TILE_CUTS, checkpoint=first)
    _assert_continues(single, first, resumed, "one grid resumed onto four tiles")
    _assert_counts_the_stored_values(resumed, edges, "one grid resumed onto four tiles")
    # launched: two workers cut across y resumed onto three uneven workers cut along x
    head = _launch(script, tmp_path / "two", edges, 2, steps=half, cuts=ACROSS)
    assert head.reports() == {w: (half, 0) for w in range(2)}, f"(steps, rejections) per worker {head.reports()}"
    tail = _launch(script, tmp_path / "three", edges, 3, cuts=WORKER_CUTS, checkpoint=head.final)
    _assert_continues(single, head.final, tail.final, "two workers resumed onto three")
    _assert_counts_the_stored_values(tail.final, edges, "two workers resumed onto three")
