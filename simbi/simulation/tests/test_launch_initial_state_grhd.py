# =============================================================================
# test_launch_initial_state_grhd.py
#
# the initial state of a launched relativistic gas in the three-dimensional
# cartesian kerr-schild box: the shipped fishbone-moncrief torus around a
# schwarzschild hole on 40 cells a side, whose config states its gas cell by
# cell.
# with the horizon excision off
# - three workers of four uneven tiles, two of them on one worker, evaluate
#   the cells of their own tiles, leave the whole-grid factory uncalled, and
#   publish the opening checkpoint, the scheduled checkpoints and the end
#   state of one grid, bit for bit
# - the one grid's first scheduled checkpoint resumed on two workers under
#   other cuts evaluates one row a worker and ends on the same bits
# - the same torus with its cell function withheld is seeded by every worker
#   from the whole grid's iterator, to the same bits
# with the excision at its recommended surface, whose floors scale with the
# lowest positive density and pressure of the whole grid
# - the three workers evaluate the cells of their own tiles, agree on the two
#   scales one grid records, to the bit, and publish one grid's checkpoints
# - one grid's checkpoint resumed on two workers takes the scales it records
# - the torus with its cell function withheld reads the scales off the whole
#   grid's rows on every worker, to the same bits
# the excised arm runs around the schwarzschild hole and around a kerr hole of
# spin 0.5, whose excised surface is an oblate spheroid
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_state_grhd.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _fields, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_field_curved import FACTORY, STATE
from simbi.simulation.tests.test_launch_initial_torus import EXCISED, SCALE_KEYS

pytestmark = [pytest.mark.simulation, ph.cpu_only]

N = 40
END_TIME, INTERVAL = "2.4", "0.9"
# four uneven tiles, 18 and 22 cells along x by 21 and 19 along y, numbered with the last cut
# axis fastest: worker 1 holds the two tiles past the y cut, worker 2 the wide tile before it
CUTS = [[18], [21], []]
OWNER = [0, 1, 2, 1]
OWNED = {0: 18 * 21 * N, 1: 18 * 19 * N + 22 * 19 * N, 2: 22 * 21 * N}
OTHER_CUTS = [[25], [], [13]]
# the hole's flags and the spacetime and spin one grid records: at spin 0.5 the default torus
# thins to under a cell at this resolution, and kappa 1.06 restores a resolved annulus
HOLES = {
    "schwarzschild": ((), "schwarzschild_ks", 0.0),
    "kerr": (("--kerr-spin", "0.5", "--kappa", "1.06"), "kerr_ks", 0.5),
}
TORUS = '''
import os

from simbi_configs.examples.grhd.gr_fishbone_moncrief_cartesian import GrFishboneMoncriefCartesian


class Torus(GrFishboneMoncriefCartesian):
    def initial_primitive_cell(self):
        # the torus stated by its whole-grid iterator alone
        return None if os.environ.get("TORUS_ITERATOR") == "1" else super().initial_primitive_cell()
'''


@pytest.fixture(scope="module")
def script(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("grhd-torus") / "torus.py"
    path.write_text(TORUS)
    return path


def _go(kind: str, script: Path, out: Path, excision: str, *flags: str, iterator: bool = False) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    if iterator:
        env["TORUS_ITERATOR"] = "1"
    command = [sys.executable, "-m", "simbi.cli", kind, str(script), "--resolution", f"{N},{N},{N}", f"--excision-radius={excision}", "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _same(got: Path, want: Path, label: str) -> None:
    """every field dataset, its stored halo included, and the clock, bit for bit"""
    a, b = _fields(got), _fields(want)
    assert sorted(a) == sorted(b) and {"conserved/den", "conserved/m1", "conserved/m2", "conserved/m3", "conserved/nrg"} <= set(a), f"{label}: datasets {sorted(a)} against {sorted(b)}"
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{label}: {name} is {a[name].dtype}{a[name].shape} against {b[name].dtype}{b[name].shape}"
        assert a[name].tobytes() == b[name].tobytes(), f"{label}: {name} differs in {int((a[name] != b[name]).sum())} of {a[name].size} values"
    assert _clock(got) == _clock(want), f"{label}: clocks {_clock(got)} against {_clock(want)}"


def _reports(done: subprocess.CompletedProcess) -> dict[int, tuple[str, int, int, int, int, str]]:
    """each worker's (source, rows evaluated, rows retained, own cells, grid cells, reason)"""
    return {int(worker): (source, int(evaluated), int(retained), int(owned), int(total), reason) for worker, source, evaluated, retained, owned, total, reason in STATE.findall(done.stdout + done.stderr)}


def _whole(script: Path, out: Path, excision: str, *hole: str) -> tuple[Path, list[Path], Path]:
    """one grid's opening, scheduled and final checkpoints"""
    _go("run", script, out, excision, *hole)
    opening, marks, final = _only(out, "*000_000*.h5"), _scheduled(out), _only(out, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"
    with_torus = _fields(opening)["conserved/den"]
    assert float(with_torus.max()) > 100.0 * float(with_torus[with_torus > 0].min()), "the grid holds no torus above its corona"
    assert not np.array_equal(_fields(final)["conserved/den"], with_torus), "the run left the opening state as it was"
    return opening, marks, final


def test_three_workers_seed_the_unexcised_torus_from_their_own_cells(tmp_path: Path, script: Path) -> None:
    opening, marks, final = _whole(script, tmp_path / "whole", "0")
    layout = ph.write_layout(tmp_path / "three.toml", 3, cuts=CUTS, owner=OWNER)
    done = _go("launch", script, tmp_path / "launched", "0", "--layout", str(layout))
    total = N**3
    assert sum(OWNED.values()) == total
    reports = _reports(done)
    assert {worker: report[:5] for worker, report in reports.items()} == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in OWNED.items()}, f"the workers' seed reports {reports}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], "a worker that evaluated its own cells called the whole-grid generator"
    launched = tmp_path / "launched"
    _same(_only(launched, "*000_000*.h5"), opening, "the opening state of three workers against one grid")
    handed = _scheduled(launched)
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the workers' checkpoint {got.name} against one grid's")
    _same(_only(launched, "*final*.h5"), final, "three workers of four uneven tiles against one grid")
    # one grid's checkpoint resumed on two workers under other cuts
    other = ph.write_layout(tmp_path / "two.toml", 2, cuts=OTHER_CUTS, owner=[0, 1, 1, 0])
    again = _go("launch", script, tmp_path / "resumed", "0", "--layout", str(other), "--checkpoint", str(marks[0]))
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(2)}, f"the resumed workers' seed reports {_reports(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], "a resumed worker called the whole-grid generator"
    resumed = tmp_path / "resumed"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed workers' checkpoint against one grid's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "one grid's checkpoint resumed on two workers under other cuts")
    # the config with its cell function withheld: every worker walks the whole grid's iterator
    walked = _go("launch", script, tmp_path / "iterator", "0", "--layout", str(layout), iterator=True)
    reports = _reports(walked)
    assert {worker: report[:5] for worker, report in reports.items()} == {worker: ("whole-grid-iterator", total, total, cells, total) for worker, cells in OWNED.items()}, f"the iterator workers' seed reports {reports}"
    assert all("iterator over the whole grid" in report[5] for report in reports.values()), reports
    assert sorted(int(worker) for worker in FACTORY.findall(walked.stdout + walked.stderr)) == [0, 1, 2], "a worker of the iterator config left the whole-grid generator uncalled"
    _same(_only(tmp_path / "iterator", "*final*.h5"), final, "three workers seeded from the whole grid's iterator against one grid")


def _recorded(path: Path) -> tuple[float, float]:
    """the two excision scales a checkpoint's metadata records"""
    with h5py.File(path, "r") as f:
        return tuple(float(f["metadata"].attrs[key]) for key in SCALE_KEYS)


def _scales(done: subprocess.CompletedProcess) -> dict[int, tuple[str, float, float, int]]:
    """each worker's (source, density scale, pressure scale, rows reduced) of the excision floors"""
    return {int(worker): (source, float(rho), float(pre), int(rows)) for worker, source, rho, pre, rows in EXCISED.findall(done.stdout + done.stderr)}


def _hole(path: Path) -> tuple[str, float]:
    """the spacetime and spin a checkpoint's metadata records; a checkpoint around a static hole records no spin"""
    with h5py.File(path, "r") as f:
        spacetime = f["metadata"].attrs["spacetime"]
        return (spacetime.decode() if isinstance(spacetime, bytes) else str(spacetime)), float(f["metadata"].attrs.get("kerr_spin", 0.0))


@pytest.mark.parametrize("name", list(HOLES))
def test_three_workers_agree_on_the_excised_torus_floors_from_their_own_cells(tmp_path: Path, script: Path, name: str) -> None:
    hole, spacetime, spin = HOLES[name]
    # a negative radius asks the config for its recommended surface, 0.7 of the horizon radius
    opening, marks, final = _whole(script, tmp_path / "whole", "-1", *hole)
    assert _hole(final) == (spacetime, spin), f"one grid ran around {_hole(final)}"
    scales = _recorded(final)
    assert all(np.isfinite(scale) and scale > 0.0 for scale in scales) and _recorded(opening) == scales, f"one grid records the scales {scales}"
    layout = ph.write_layout(tmp_path / "three.toml", 3, cuts=CUTS, owner=OWNER)
    done = _go("launch", script, tmp_path / "launched", "-1", "--layout", str(layout), *hole)
    total = N**3
    reports = _reports(done)
    assert {worker: report[:5] for worker, report in reports.items()} == {worker: ("owned-cells", cells, cells, cells, total) for worker, cells in OWNED.items()}, f"the excised workers' seed reports {reports}\n{done.stderr[-2000:]}"
    assert FACTORY.findall(done.stdout + done.stderr) == [], "a worker that evaluated its own cells called the whole-grid generator"
    # every worker holds one grid's scales, to the bit, reduced from the rows of its own tiles
    assert _scales(done) == {worker: ("owned-cells", *scales, cells) for worker, cells in OWNED.items()}, f"the workers' scales {_scales(done)} against one grid's {scales}"
    launched = tmp_path / "launched"
    _same(_only(launched, "*000_000*.h5"), opening, "the opening state of three excised workers against one grid")
    handed = _scheduled(launched)
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the excised workers' checkpoint {got.name} against one grid's")
        assert _recorded(got) == scales, f"{got.name} records {_recorded(got)}"
    _same(_only(launched, "*final*.h5"), final, "three excised workers of four uneven tiles against one grid")
    assert _hole(_only(launched, "*final*.h5")) == (spacetime, spin), "the workers ran around another hole"
    # one grid's checkpoint resumed on two workers under other cuts: its recorded scales stand
    other = ph.write_layout(tmp_path / "two.toml", 2, cuts=OTHER_CUTS, owner=[0, 1, 1, 0])
    again = _go("launch", script, tmp_path / "resumed", "-1", "--layout", str(other), "--checkpoint", str(marks[0]), *hole)
    assert {worker: report[:2] for worker, report in _reports(again).items()} == {worker: ("checkpoint", 1) for worker in range(2)}, f"the resumed workers' seed reports {_reports(again)}"
    assert _scales(again) == {worker: ("checkpoint", *scales, 0) for worker in range(2)}, f"the resumed workers' scales {_scales(again)}"
    assert FACTORY.findall(again.stdout + again.stderr) == [], "a resumed worker called the whole-grid generator"
    _same(_only(tmp_path / "resumed", "*final*.h5"), final, "one grid's excised checkpoint resumed on two workers under other cuts")
    # the config with its cell function withheld: every worker reads the scales off the whole grid's rows
    walked = _go("launch", script, tmp_path / "iterator", "-1", "--layout", str(layout), *hole, iterator=True)
    assert {worker: report[:5] for worker, report in _reports(walked).items()} == {worker: ("whole-grid-iterator", total, total, cells, total) for worker, cells in OWNED.items()}, f"the iterator workers' seed reports {_reports(walked)}"
    assert _scales(walked) == {worker: ("whole-grid-iterator", *scales, total) for worker in OWNED}, f"the iterator workers' scales {_scales(walked)}"
    _same(_only(tmp_path / "iterator", "*final*.h5"), final, "three excised workers seeded from the whole grid's iterator against one grid")
