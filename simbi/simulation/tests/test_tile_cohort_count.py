# =============================================================================
# test_tile_cohort_count.py
#
# the count of the tracer cohort labels against the cells of the root grid on
# one grid and on two host tiles. a traced flow of each regime the tiles build
# flat in one process (an adiabatic and an isothermal gas, and a newtonian, a
# relativistic and an isothermal magnetized gas) labels its root cells by a
# generator one label short, exact, and one label long:
# - the short and the long generator are refused by name on both routes, stating
#   the count yielded and the count of root cells, and on two tiles the tile;
#   the caller of the run catches the refusal as an ordinary exception, and the
#   output directory stays empty;
# - with the exact count the two tiles apportion the population over the whole
#   grid's rows, with zero cells of whole-grid state built beside them, and
#   publish at the start the population one grid publishes, tracer by tracer,
#   each tracer carrying the label of the cell that owns it on both sides of
#   the tile cut.
# every run is a fresh process on the session's backend (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_tile_cohort_count.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests import test_launch_tracers as launched
from simbi.simulation.tests import test_tiled_tracers as tiled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = pytest.mark.simulation

NX, NY, _ = tiled.RESOLUTION
CELLS = NX * NY
SEEDED = tiled.SEEDED
STEPS = 2
# the two tiles meet between root cells CUT - 1 and CUT along x, off the grid's middle
CUT = 13
# the labels cycle with a period coprime to the row length, so they vary along both axes
PERIOD = 7
# the status of a run whose caller caught the run's failure as an ordinary exception
CAUGHT = 17
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) ")
SEEDING = re.compile(r"SIMBI initial tracers: tiles=(\d+) source=(\S+) state_cells_built=(\d+) densities_read=(\d+) cohort_values_read=(\d+) tracers_built=(\d+)")
VARIANTS = (
    "import os\n"
    + tiled.VARIANTS
    + launched.EXTRA
    + f'''

def _labels(self):
    """one label a root cell in the generator's order, x running fastest, COHORT_COUNT labels long"""
    return (1 + kk % {PERIOD} for kk in range(int(os.environ["COHORT_COUNT"])))


class LabeledGas(DiscreteDrift):
    tracer_cohort = _labels


class LabeledIsothermalGas(IsoDrift):
    tracer_cohort = _labels


class LabeledNmhd(TracedNmhd):
    tracer_cohort = _labels


class LabeledRmhd(TracedRmhd):
    tracer_cohort = _labels


class LabeledImhd(TracedImhd):
    tracer_cohort = _labels
'''
)
PROBLEMS = {
    "adiabatic-gas": "LabeledGas",
    "isothermal-gas": "LabeledIsothermalGas",
    "newtonian-mhd": "LabeledNmhd",
    "relativistic-mhd": "LabeledRmhd",
    "isothermal-mhd": "LabeledImhd",
}


@pytest.fixture
def variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "variants.py").write_text(VARIANTS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "variants.py"


def _run(regime: str, tiles: int, count: int, out: Path) -> tuple[subprocess.CompletedProcess, str]:
    """the traced flow of `regime` on one grid or on two host tiles with a generator of `count`
    labels; the finished process and what it said. the run is on the driver its plan line names.
    the caller of the run catches an ordinary exception, names its type and its message, and
    leaves with status CAUGHT; a rust panic reaches python as a base exception and passes the
    handler by"""
    cuts = [[CUT], []] if tiles == 2 else []
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from variants import {PROBLEMS[regime]} as Problem\n"
        f"problem = Problem(resolution=({NX}, {NY}, 1), gpus={tiles}, decompose={cuts!r}, checkpoint_interval=1e9, data_directory=sys.argv[1])\n"
        "try:\n"
        f"    runner.run(problem, compute_mode=sys.argv[2], max_steps={STEPS})\n"
        "except Exception as refusal:\n"
        '    print(f"caught {type(refusal).__name__}: {refusal}", file=sys.stderr)\n'
        f"    sys.exit({CAUGHT})\n"
    )
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1", COHORT_COUNT=str(count))
    label = f"{regime} on {tiles} tile(s) with {count} cohort labels"
    done = ph.python(ph.snippet_args(snippet, str(out), ph.BACKEND), label, env=env, devices=tiles, check=False)
    said = done.stdout + done.stderr
    plans = PLAN.findall(said)
    want = ("host-tiles" if tiles == 2 else "single-grid", str(tiles))
    assert plans == [want], f"{label}: the run's plan lines name {plans}, the route is {want}:\n{said[-3000:]}"
    return done, said


def _opening(out: Path) -> Path:
    """the checkpoint a finished run wrote at its start"""
    files = sorted(out.glob("*.h5"))
    opening = [path for path in files if "final" not in path.name]
    assert len(files) == 2 and len(opening) == 1, f"{out} holds {[path.name for path in files]}"
    return opening[0]


# where each route's seeder names the refused list: one grid seeds its own cells, and the tiles
# name the first tile that read the labels
ROUTES = {1: "tracer cohort seeding", 2: "tracer seeding on tile 0"}


@pytest.mark.parametrize("count", [CELLS - 1, CELLS + 1], ids=["one-short", "one-long"])
@pytest.mark.parametrize("tiles", list(ROUTES), ids=["one-grid", "two-host-tiles"])
@pytest.mark.parametrize("regime", list(PROBLEMS))
def test_cohort_labels_of_another_count_than_the_root_cells_are_refused_by_name(tmp_path: Path, variants: Path, regime: str, tiles: int, count: int) -> None:
    out = tmp_path / "out"
    done, said = _run(regime, tiles, count, out)
    label = f"{regime} on {tiles} tile(s)"
    assert done.returncode != 0, f"{label} ran {count} cohort labels over {CELLS} root cells"
    assert "panicked" not in said and "PanicException" not in said, f"{label} panicked:\n{said[-3000:]}"
    # the wrapped lines of the report read as one sentence
    sentence = f"{ROUTES[tiles]}: tracer_cohort yielded {count} values for {CELLS} interior cells"
    assert sentence in " ".join(said.split()), f"{label} refused without its route and the two counts:\n{said[-3000:]}"
    assert f"caught RuntimeError: {sentence}" in " ".join(said.split()) and done.returncode == CAUGHT, (
        f"{label} left with status {done.returncode}; the run's caller catches a refusal as a RuntimeError:\n{said[-3000:]}"
    )
    assert list(out.glob("*.h5")) == [], f"the refused run wrote {[path.name for path in out.glob('*.h5')]}"


@pytest.mark.parametrize("regime", list(PROBLEMS))
def test_cohort_labels_of_the_root_cells_count_land_on_the_tracers_of_two_host_tiles(tmp_path: Path, variants: Path, regime: str) -> None:
    populations = {}
    for tiles in (1, 2):
        out = tmp_path / f"tiles{tiles}"
        done, said = _run(regime, tiles, CELLS, out)
        assert done.returncode == 0, f"{regime} on {tiles} tile(s) refused {CELLS} cohort labels:\n{said[-3000:]}"
        # one grid reads the densities of its own state; the tiles read the whole grid's rows
        # and build zero cells of whole-grid state
        source = ("whole-grid-state", CELLS) if tiles == 1 else ("held-rows", 0)
        seeding = SEEDING.findall(said)
        assert seeding == [(str(tiles), source[0], str(source[1]), str(CELLS), str(CELLS), str(SEEDED))], f"{regime} on {tiles} tile(s) seeded as {seeding}"
        populations[tiles] = tiled._population(_opening(out), "tracers")
    one, two = populations[1], populations[2]
    assert len(one["id"]) == SEEDED, f"one grid opens with {len(one['id'])} tracers"
    assert sorted(two) == sorted(one), f"tracer fields {sorted(set(two) ^ set(one))} differ"
    for name, held in two.items():
        np.testing.assert_array_equal(held, one[name], err_msg=f"{regime}: two tiles against one grid at the start: tracers/{name}")
    # a tracer's owner is its cell's place in the generator's order, x running fastest
    owner, cohort = two["owner"].astype(np.int64), two["cohort"].astype(np.int64)
    column = owner % NX
    for side, held in (("below", column < CUT), ("above", column >= CUT)):
        assert len(set(cohort[held].tolist())) > 1, f"{regime}: the tracers {side} the cut carry one label; the placement there is unchecked"
    np.testing.assert_array_equal(cohort, 1 + owner % PERIOD, err_msg=f"{regime}: each tracer's label against its owning cell's")
