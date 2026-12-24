# =============================================================================
# test_dye_count.py
#
# the count of the passive scalar's values against the cells of the root grid,
# on every driver of one process. a refined blast on a 16 by 16 root, as an
# adiabatic and as an isothermal gas, painted with one distinct concentration a
# root cell by a generator one value short, exact, and one value long:
# - one grid, two host tiles, one refined hierarchy and two refined host tiles
#   refuse the short and the long generator by name, stating the count yielded
#   and the count of root cells, and leave the output directory empty;
# - with the exact count every route stores, for every root cell outside the
#   refined box at the start, the product of the cell's density and its painted
#   concentration, on both sides of the tile cut, and two tiles publish one
#   grid's dye and gas after two steps, every level bit for bit;
# - a run whose config paints nothing carries no dye on two refined host tiles.
# every run is a fresh process on the session's backend (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_dye_count.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_refined_numerics import _all_levels

pytestmark = pytest.mark.simulation

NX = NY = 16
CELLS = NX * NY
STEPS = 2
# the two tiles meet between root cells CUT - 1 and CUT along x, off the grid's middle
CUT = 7
# the refined box [-0.25, 0.25]^2 of the unit square covers root cells 4 to 11 along each axis
BOX = slice(4, 12)
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) .*? refinement=(\S+)")
VARIANTS = '''
import os
from typing import Annotated

from simbi import ProblemParam
from simbi.types import Regime
from simbi_configs.examples.newtonian.refined_blast import RefinedBlast


class CountedBlast(RefinedBlast):
    """the blast painted with one distinct concentration a yielded value, DYE_COUNT values long"""

    def passive_scalar(self):
        count = os.environ["DYE_COUNT"]
        if count == "absent":
            return None
        return (0.25 + kk / 512.0 for kk in range(int(count)))


class CountedIsothermalBlast(CountedBlast):
    regime: Annotated[Regime, ProblemParam(Regime.ISOTHERMAL, description="isothermal gas")]
    sound_speed: Annotated[float, ProblemParam(1.0, description="sound speed")]

    def initial_primitive_state(self):
        gas = super().initial_primitive_state()
        # the blast's overpressure as an overdensity, which sets an isothermal gas in motion
        return lambda: ((rho * (1.0 + pressure), *velocity) for rho, *velocity, pressure in gas())
'''
PROBLEMS = {"adiabatic": "CountedBlast", "isothermal": "CountedIsothermalBlast"}
# the route's name: whether the hierarchy is refined, and the tiles of the one process
ROUTES = {
    "one-grid": (False, 1),
    "two-host-tiles": (False, 2),
    "one-refined-hierarchy": (True, 1),
    "two-refined-host-tiles": (True, 2),
}


@pytest.fixture
def variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "variants.py").write_text(VARIANTS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "variants.py"


def _painted() -> np.ndarray:
    """the concentration the generator states for root cell (jj, ii), x running fastest"""
    return 0.25 + np.arange(CELLS).reshape(NY, NX) / 512.0


def _run(closure: str, route: str, count: int | str, out: Path) -> tuple[subprocess.CompletedProcess, str]:
    """the blast under `closure` on `route` with a generator of `count` values; the finished
    process and what it said. the run is on the route its plan line names"""
    refined, tiles = ROUTES[route]
    cuts = [[CUT], []] if tiles == 2 else []
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from variants import {PROBLEMS[closure]} as Problem\n"
        f"problem = Problem(resolution=({NX}, {NY}, 1), gpus={tiles}, decompose={cuts!r}, refinement_enabled={refined!r}, "
        "checkpoint_interval=1e9, data_directory=sys.argv[1])\n"
        f"runner.run(problem, compute_mode=sys.argv[2], max_steps={STEPS})\n"
    )
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1", DYE_COUNT=str(count))
    label = f"{closure} blast on {route} with {count} dye values"
    done = ph.python(ph.snippet_args(snippet, str(out), ph.BACKEND), label, env=env, devices=tiles, check=False)
    said = done.stdout + done.stderr
    plans = PLAN.findall(said)
    assert len(plans) == 1, f"{label}: the run printed {len(plans)} plan lines:\n{said[-3000:]}"
    want = ("host-tiles" if tiles == 2 else "single-grid", str(tiles), "on" if refined else "off")
    assert plans[0] == want, f"{label}: the run marched as {plans[0]}, the route is {want}"
    return done, said


def _checkpoints(out: Path) -> tuple[Path, Path]:
    """the opening and the final checkpoint of a finished run"""
    files = sorted(out.glob("*.h5"))
    final = [path for path in files if "final" in path.name]
    opening = [path for path in files if "final" not in path.name]
    assert len(final) == 1 and len(opening) == 1, f"{out} holds {[path.name for path in files]}"
    return opening[0], final[0]


def _root(path: Path) -> dict[str, np.ndarray]:
    """the conserved dye, the conserved density and the concentration of the root grid's own cells"""
    fields = _all_levels(path)
    names = {"dye": "level_0/conserved/chi", "density": "level_0/conserved/den", "concentration": "level_0/partition_0/hydro/primitives/chi"}
    assert set(names.values()) <= set(fields), f"{path.name} stores no root dye: {sorted(fields)}"
    return {key: fields[name] for key, name in names.items()}


@pytest.mark.parametrize("count", [CELLS - 1, CELLS + 1], ids=["one-short", "one-long"])
@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("closure", list(PROBLEMS))
def test_a_dye_of_another_count_than_the_root_cells_is_refused_by_name(tmp_path: Path, variants: Path, closure: str, route: str, count: int) -> None:
    out = tmp_path / "out"
    done, said = _run(closure, route, count, out)
    assert done.returncode != 0, f"{closure} on {route} ran a dye of {count} values over {CELLS} root cells"
    assert "panicked" not in said and "PanicException" not in said, f"{closure} on {route} panicked:\n{said[-3000:]}"
    # the wrapped lines of the report read as one sentence
    sentence = f"passive_scalar yielded {count} values for {CELLS} interior cells"
    assert sentence in " ".join(said.split()), f"{closure} on {route} refused without the two counts:\n{said[-3000:]}"
    assert list(out.glob("*.h5")) == [], f"the refused run wrote {[path.name for path in out.glob('*.h5')]}"


@pytest.mark.parametrize("refined", [False, True], ids=["flat", "refined"])
@pytest.mark.parametrize("closure", list(PROBLEMS))
def test_a_dye_of_the_root_cells_count_lands_cell_by_cell_on_every_route(tmp_path: Path, variants: Path, closure: str, refined: bool) -> None:
    painted = _painted()
    # the cells the refined box leaves to the root hold the painted value itself; the covered
    # ones hold the restriction of their children
    own = np.ones((NY, NX), dtype=bool)
    if refined:
        own[BOX, BOX] = False
    flank = own[:, CUT - 1] & own[:, CUT]
    assert flank.any() and np.all(painted[flank, CUT - 1] != painted[flank, CUT]), "the paint is one value across the tile cut; the placement there is unchecked"
    finals = {}
    for tiles in (1, 2):
        route = next(name for name, (fine, held) in ROUTES.items() if (fine, held) == (refined, tiles))
        out = tmp_path / route
        done, said = _run(closure, route, CELLS, out)
        assert done.returncode == 0, f"{closure} on {route} refused a dye of {CELLS} values:\n{said[-3000:]}"
        opening, finals[tiles] = _checkpoints(out)
        with h5py.File(opening, "r") as f:
            levels = sorted(name for name in f if name.startswith("level_"))
        assert len(levels) == (2 if refined else 1), f"{closure} on {route} publishes {levels}"
        start = _root(opening)
        assert start["dye"].shape == painted.shape, f"{closure} on {route} stores a root dye of shape {start['dye'].shape}"
        # the seeded dye of a cell is the one product of its conserved density and its painted
        # concentration
        np.testing.assert_array_equal(start["dye"][own], (start["density"] * painted)[own], err_msg=f"{closure} on {route}: the dye of the root's own cells at the start")
        # the stored concentration is the dye over the density: the painted value under the
        # rounding of one product and one quotient, 2 u relative with u = 2^-53
        np.testing.assert_allclose(start["concentration"][own], painted[own], rtol=2.0**-52, atol=0.0, err_msg=f"{closure} on {route}: the concentration of the root's own cells at the start")
        assert not np.array_equal(_root(finals[tiles])["dye"], start["dye"]), f"{closure} on {route}: {STEPS} steps left the dye where it started"
    xs, ys = _all_levels(finals[2]), _all_levels(finals[1])
    assert any(name.endswith("/chi") for name in ys), "one grid's final file carries no dye; the comparison is vacuous"
    assert xs.keys() == ys.keys(), f"datasets {sorted(set(xs) ^ set(ys))} differ"
    for name, x in xs.items():
        np.testing.assert_array_equal(x, ys[name], err_msg=f"{closure}, {'refined' if refined else 'flat'}: two tiles against one grid: {name}")


@pytest.mark.parametrize("closure", list(PROBLEMS))
def test_an_unpainted_run_carries_no_dye_on_two_refined_host_tiles(tmp_path: Path, variants: Path, closure: str) -> None:
    out = tmp_path / "out"
    done, said = _run(closure, "two-refined-host-tiles", "absent", out)
    assert done.returncode == 0, f"the unpainted {closure} blast failed:\n{said[-3000:]}"
    _, final = _checkpoints(out)
    fields = _all_levels(final)
    assert any(name.endswith("/rho") for name in fields), f"the final file names no density: {sorted(fields)}"
    assert not any(name.endswith("/chi") for name in fields), f"the unpainted run stores {[name for name in fields if name.endswith('/chi')]}"
