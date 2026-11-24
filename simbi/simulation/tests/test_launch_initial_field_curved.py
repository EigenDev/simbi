# =============================================================================
# test_launch_initial_field_curved.py
#
# the initial state of a launched relativistic magnetized gas around a
# schwarzschild hole whose config states its gas cell by cell and its field
# point by point: the three-dimensional kerr-schild box of 8 cells a side,
# 1.2 to 2.2 along each axis from a hole of mass 0.2 at the origin, with an x
# field whose strength follows 1 / sqrt(det gamma) across the box.
# in each field precision
# - two workers that cut the box unevenly along x (3 and 5 columns) evaluate
#   the cells and the staggered points of their own tiles, leave the
#   whole-grid factory uncalled, and publish the initial checkpoint and the
#   end state of one grid seeded from the same box stated as nested-loop
#   iterators, bit for bit
# - a launch resumed from the workers' first scheduled checkpoint under
#   another placement (cut at column 5 and row 3, the four tiles interleaved
#   over the two workers) evaluates one row a worker and no field point, and
#   ends on the same bits
# - the divergence of the stored faces, weighted by sqrt(det gamma) at each
#   face's own position, is at the precision's roundoff in the opening
#   checkpoint and stays there beside the cut
# - a worker that evaluates the x faces inside its own tile one index further
#   along x publishes another opening checkpoint: the comparison reports it,
#   and the weighted divergence of that checkpoint leaves roundoff by orders
#   of magnitude
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_initial_field_curved.py
# =============================================================================
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision import CURVED
from simbi.simulation.tests.test_field_precision_curved_launch import CUT, END_TIME, FOUR, INTERVAL, TWO, N, _weighted_divergence
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, _clock, _fields, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

MASS = 0.2
STATE = re.compile(r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)")
FIELD = re.compile(r"SIMBI initial field: worker=(\d+)/\d+ source=(\S+) points_evaluated=(\d+) points_retained=(\d+) owned_points=(\d+) global_points=(\d+)")
FACTORY = re.compile(r"SIMBI initial factory: worker=(\d+)/\d+")

# the box of `CURVED` with its state as functions of one cell and one staggered point, in the
# nested loops' own expressions. under SIMBI_TEST_DISPLACED_WORKER that worker evaluates the x
# faces 5 to 7, inside the upper tile of the cut at column 3, one index further along x
POINTWISE = (
    CURVED.split("    def initial_primitive_state(self):")[0]
    + '''    def cell_state(self, ii, jj, kk):
        d = (HI - LO) / self.resolution[0]
        s = 2.0 * math.pi
        x, y, z = (LO + (c + 0.5) * d for c in (ii, jj, kk))
        return (1.0 + 0.2 * math.sin(s * x), 0.1 * math.sin(s * y), 0.1 * math.sin(s * z), 0.1 * math.sin(s * x), 0.5)

    def face_field(self, component, ii, jj, kk):
        if component != 0:
            return 0.0
        d = (HI - LO) / self.resolution[0]
        # the x face at (x_face, y_center, z_center): sqrt(det gamma) = sqrt(1 + 2M/r)
        x, y, z = LO + (ii + (DISPLACED and 5 <= ii <= 7)) * d, LO + (jj + 0.5) * d, LO + (kk + 0.5) * d
        return B0 / math.sqrt(1.0 + 2.0 * MASS / math.sqrt(x * x + y * y + z * z))

    def initial_primitive_cell(self):
        return self.cell_state

    def initial_magnetic_face(self):
        return self.face_field

    def initial_primitive_state(self):
        from simbi.simulation.cellwise import magnetized_state_from_points

        return magnetized_state_from_points(self.resolution, self.cell_state, self.face_field)


import sys

DISPLACED = "--worker" in sys.argv and os.environ.get("SIMBI_TEST_DISPLACED_WORKER") == sys.argv[sys.argv.index("--worker") + 1]
'''
)


def _points(shape: tuple[int, int, int]) -> int:
    """the staggered points of the three components over a box of cells"""
    return sum(int(np.prod([count + (axis == component) for axis, count in enumerate(shape)])) for component in range(3))


def _go(kind: str, script: Path, out: Path, *flags: str, env: dict | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env or ph.environment())
    assert done.returncode == 0, f"{kind} {script.stem} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _owned(done: subprocess.CompletedProcess, tiles: dict[int, list[tuple[int, int, int]]]) -> None:
    """every worker reports the rows and the points of its own tiles, evaluated and kept, and
    none called the whole-grid factory"""
    text = done.stdout + done.stderr
    state = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5]), found[6]) for found in STATE.findall(text)}
    field = {int(found[0]): (found[1], int(found[2]), int(found[3]), int(found[4]), int(found[5])) for found in FIELD.findall(text)}
    assert sorted(state) == sorted(field) == sorted(tiles), f"initial-state reports from {sorted(state)}, initial-field reports from {sorted(field)}\n{text[-3000:]}"
    for worker, shapes in tiles.items():
        rows, points = sum(int(np.prod(shape)) for shape in shapes), sum(_points(shape) for shape in shapes)
        assert state[worker][:5] == ("owned-cells", rows, rows, rows, N**3), f"worker {worker} reports rows {state[worker]}"
        assert field[worker] == ("owned-points", points, points, points, _points((N, N, N))), f"worker {worker} reports points {field[worker]}"
    assert FACTORY.findall(text) == [], "a worker that evaluated its own tiles called the whole-grid factory"


@pytest.fixture
def boxes(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    iterated, pointwise, two, four = tmp_path / "iterated_box.py", tmp_path / "pointwise_box.py", tmp_path / "two.toml", tmp_path / "four.toml"
    iterated.write_text(CURVED)
    pointwise.write_text(POINTWISE)
    two.write_text(TWO)
    four.write_text(FOUR)
    return iterated, pointwise, two, four


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_two_workers_seed_the_schwarzschild_box_from_their_own_cells_and_faces(tmp_path: Path, boxes, precision: str) -> None:
    iterated, pointwise, two, four = boxes
    flags, epsilon = FLAGS[precision], float(np.finfo(DTYPE[precision]).eps)
    # one grid seeded from the nested-loop iterators
    _go("run", iterated, tmp_path / "whole", *flags)
    whole, opening, marks = _only(tmp_path / "whole", "*final*.h5"), _only(tmp_path / "whole", "*000_000*.h5"), _scheduled(tmp_path / "whole")
    steps = _clock(whole)[0]
    assert len(marks) == 2 and all(data.dtype == DTYPE[precision] for data in _fields(whole).values())
    # the field differs across the cut, so a tile evaluated at another tile's indices holds other values
    bx = np.asarray(_fields(opening)["partition_0/hydro/magnetic/B1/data"], dtype=np.float64)
    assert float(np.abs(bx[:, :, CUT + 1] - bx[:, :, CUT - 1]).max() / np.abs(bx).max()) > 1.0e-3
    # two workers, 3 and 5 columns, each evaluating its own cells and faces
    done = _go("launch", pointwise, tmp_path / "launched", "--layout", str(two), "--explain-plan", *flags)
    _owned(done, {0: [(CUT, N, N)], 1: [(N - CUT, N, N)]})
    launched = _only(tmp_path / "launched", "*000_000*.h5")
    _same(launched, opening, f"{precision}: the opening checkpoint of the two workers against the one grid")
    _same(_only(tmp_path / "launched", "*final*.h5"), whole, f"{precision}: the two workers against the one grid")
    # the seeded field is 1 / sqrt(det gamma) along x at each x face: its weighted divergence is rounding
    seeded = _weighted_divergence(launched, MASS).max()
    assert seeded <= 4.0 * epsilon, f"{precision}: the weighted divergence of the opening checkpoint is {seeded:e}"
    # resumed from the workers' first checkpoint under the other placement, two tiles a worker
    handed = _scheduled(tmp_path / "launched")
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    done = _go("launch", pointwise, tmp_path / "moved", "--layout", str(four), "--checkpoint", str(handed[0]), "--explain-plan")
    # each resumed worker evaluates one row for the contract and takes its fields from the checkpoint
    text = done.stdout + done.stderr
    assert sorted((int(found[0]), found[1], int(found[2])) for found in STATE.findall(text)) == [(0, "checkpoint", 1), (1, "checkpoint", 1)], text[-3000:]
    assert sorted((int(found[0]), found[1], int(found[2])) for found in FIELD.findall(text)) == [(0, "checkpoint", 0), (1, "checkpoint", 0)] and FACTORY.findall(text) == []
    moved = _only(tmp_path / "moved", "*final*.h5")
    _same(moved, whole, f"{precision}: the workers' checkpoint resumed under another placement")
    beside = _weighted_divergence(moved, MASS)[:, :, CUT - 1 : CUT + 1]
    assert beside.max() <= 4.0 * steps * epsilon, f"{precision}: the weighted divergence beside the cut {beside.max():e} after {steps} steps"
    # the upper worker evaluating the x faces inside its tile one index further along x
    env = {**ph.environment(), "SIMBI_TEST_DISPLACED_WORKER": "1"}
    done = _go("launch", pointwise, tmp_path / "displaced", "--layout", str(two), "--explain-plan", "--max-steps", "1", *flags, env=env)
    _owned(done, {0: [(CUT, N, N)], 1: [(N - CUT, N, N)]})
    displaced = _only(tmp_path / "displaced", "*000_000*.h5")
    with pytest.raises(AssertionError, match="conserved/b1 differs"):
        _same(displaced, opening, f"{precision}: the opening checkpoint with the upper worker's field one index off")
    off = _weighted_divergence(displaced, MASS).max()
    print(f"CURVED SEED {precision}: steps {steps}, seeded divergence {seeded:e}, displaced {off:e}, bound {4.0 * epsilon:e}")
    assert off > 100.0 * 4.0 * float(np.finfo(np.float32).eps), f"{precision}: a field one index off leaves the weighted divergence at {off:e}"
