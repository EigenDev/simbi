# =============================================================================
# test_field_precision_curved_launch.py
#
# the relativistic magnetized gas around a schwarzschild hole on launched
# workers, through `simbi run` and `simbi launch`: the three-dimensional
# kerr-schild box of 8 cells a side, outside the horizon, with an x field
# whose strength follows 1 / sqrt(det gamma) across the box, held by two
# worker processes that cut it unevenly along x (3 and 5 columns).
# in each field precision, around a hole of mass 0.2 and for the same gas and
# field on the flat spacetime
# - a fresh launch ends on the bits of the run on one grid, and so does each
#   scheduled checkpoint it writes
# - a launch resumed from the workers' first checkpoint under another
#   placement (the box cut at column 5 and at row 3, its four tiles
#   interleaved over the two workers) ends on the same bits
# - the divergence of the stored faces, weighted by sqrt(det gamma) at each
#   face's own position, stays at the precision's roundoff in the cells on
#   either side of the cut
# the premises, asserted around the hole: the hole moves the pressure of the
# cells the upper worker holds far beyond rounding, the field differs across
# the cut, and the same divergence under weights taken three cells from the
# upper tile's faces, the weights of a tile evaluated at the grid's origin,
# leaves roundoff by orders of magnitude. on the flat spacetime every weight
# is one and that check is blind, which is why the massive arm carries it.
# a stage of the massive box rejected on one of two workers is replayed by both,
# in each precision, to the bits of the clean launch whose step is capped at
# the replay's timestep.
# a spinning hole on single-precision workers is refused by name.
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_curved_launch.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision import CURVED
from simbi.simulation.tests.test_field_precision_launch import DTYPE, FLAGS, REJECTED_STEP, _clock, _fields, _injected, _only, _reports, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

N, LO, D = 8, 1.2, 1.0 / 8
# the column the two workers cut the box at
CUT = 3
# two scheduled checkpoints fall inside the run
END_TIME, INTERVAL = "0.2", "0.07"
# the mass of the hole of each arm, and the spacetime its script names
ARMS = {"hole": (0.2, "Spacetime.SCHWARZSCHILD_KS"), "flat": (0.0, "Spacetime.MINKOWSKI")}
TWO = "[execution]\nworkers = 2\n\n[partition]\ncuts = [[3], [], []]\n\n[checkpoint]\nstaging_mb = 1\n"
# another placement of the same box: cut at column 5 and row 3, the tiles interleaved over the workers
FOUR = "[execution]\nworkers = 2\n\n[partition]\ncuts = [[5], [3], []]\nowner = [1, 0, 0, 1]\n\n[checkpoint]\nstaging_mb = 1\n"


def _go(kind: str, script: Path, out: Path, *flags: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=ph.environment())
    if check:
        assert done.returncode == 0, f"{kind} {script.stem} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def _weighted_divergence(path: Path, mass: float, displaced_from: int | None = None) -> np.ndarray:
    """the metric-weighted divergence of the stored faces by cell, over the largest weighted face
    value, in double precision: the weight of a face is sqrt(1 + 2M/r) at its center. storage
    order is (z, y, x); the faces of an axis are one longer along it. `displaced_from` takes the
    weights of the faces of the cells from that column on at their position less that many cells
    along x: the weights of a tile evaluated at the grid's origin"""
    fields = _fields(path)
    total, scale = np.zeros((N, N, N)), 0.0
    for axis in range(3):
        face = np.asarray(fields[f"partition_0/hydro/magnetic/B{axis + 1}/data"], dtype=np.float64)
        coords = [LO + (np.arange(N + (ax == axis)) + (0.0 if ax == axis else 0.5)) * D for ax in range(3)]
        if displaced_from is not None:
            coords[0] = np.where(np.arange(coords[0].size) >= displaced_from, coords[0] - displaced_from * D, coords[0])
        z, y, x = np.meshgrid(coords[2], coords[1], coords[0], indexing="ij")
        weighted = face * np.sqrt(1.0 + 2.0 * mass / np.sqrt(x * x + y * y + z * z))
        scale = max(scale, float(np.abs(weighted).max()))
        total += np.diff(weighted, axis=2 - axis)
    return np.abs(total) / scale


def _pressure(path: Path) -> np.ndarray:
    """the saved pressure of the box's own cells: the stored rows carry the halo around them"""
    held = _fields(path)
    name = [key for key in held if "/primitives/pre" in key]
    assert len(name) == 1, f"the saved primitives are {sorted(key for key in held if '/primitives/' in key)}"
    stored = np.asarray(held[name[0]], dtype=np.float64)
    halo = (stored.shape[0] - N) // 2
    assert stored.shape == (N + 2 * halo,) * 3, f"the saved pressure is {stored.shape}"
    return stored[halo : halo + N, halo : halo + N, halo : halo + N]


@pytest.fixture
def curved(tmp_path: Path) -> tuple[dict[str, Path], Path, Path]:
    two, four = tmp_path / "two.toml", tmp_path / "four.toml"
    scripts = {}
    for arm, (mass, spacetime) in ARMS.items():
        scripts[arm] = tmp_path / f"{arm}_box.py"
        # the script's mass sets the seeded field's weight as well as the hole's
        text = CURVED.replace("Spacetime.SCHWARZSCHILD_KS", spacetime).replace("MASS, B0 = 1.2, 2.2, 0.2, 0.1", f"MASS, B0 = 1.2, 2.2, {mass!r}, 0.1")
        assert spacetime in text and f"{mass!r}, 0.1" in text
        scripts[arm].write_text(text)
    two.write_text(TWO)
    four.write_text(FOUR)
    return scripts, two, four


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_two_workers_hold_the_schwarzschild_box_to_the_one_grid_bits_and_resume_under_another_placement(tmp_path: Path, curved, precision: str) -> None:
    scripts, two, four = curved
    flags, epsilon = FLAGS[precision], float(np.finfo(DTYPE[precision]).eps)
    wholes = {}
    for arm, (mass, _) in ARMS.items():
        script, root = scripts[arm], tmp_path / arm
        _go("run", script, root / "whole", *flags)
        whole, marks = _only(root / "whole", "*final*.h5"), _scheduled(root / "whole")
        wholes[arm] = whole
        steps = _clock(whole)[0]
        assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < steps, f"{arm}: checkpoints at {[_clock(p) for p in marks]} of {_clock(whole)}"
        assert all(data.dtype == DTYPE[precision] for data in _fields(whole).values())
        # a fresh launch on the two workers, and each scheduled checkpoint it wrote
        done = _go("launch", script, root / "launched", "--layout", str(two), *flags)
        _same(_only(root / "launched", "*final*.h5"), whole, f"{precision} {arm}: the two workers against the one grid")
        handed = _scheduled(root / "launched")
        assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
        for got, want in zip(handed, marks):
            _same(got, want, f"{precision} {arm}: the workers' checkpoint against the one grid's of the same step")
        if precision == "f32":
            # the grid worker march reports its own fields: both workers held f32 and sent halo frames
            reports = _reports(done)
            assert sorted(reports) == [0, 1] and all(report["precision"] == "f32" and report["frames"] > 0 for report in reports.values()), f"the workers' reports: {reports}\n{done.stderr[-3000:]}"
        # resumed from the workers' first checkpoint under the other placement
        _go("launch", script, root / "moved", "--layout", str(four), "--checkpoint", str(handed[0]))
        moved = _only(root / "moved", "*final*.h5")
        _same(moved, whole, f"{precision} {arm}: the workers' checkpoint resumed under another placement")
        # the weighted divergence of the chain's end beside the cut, from the faces' own positions
        beside = _weighted_divergence(moved, mass)[:, :, CUT - 1 : CUT + 1]
        assert beside.shape == (N, N, 2) and beside.max() <= 4.0 * steps * epsilon, f"{precision} {arm}: the weighted divergence beside the cut {beside.max():e} after {steps} steps"
    # the premises of the massive arm
    massive, flat = wholes["hole"], wholes["flat"]
    steps = _clock(massive)[0]
    bent = np.abs(_pressure(massive) / _pressure(flat) - 1.0)[:, :, CUT:].max()
    assert bent > 1.0e-3, f"{precision}: the hole moves the pressure of the upper worker's cells by {bent:e}; the curved terms are idle there"
    bx = np.asarray(_fields(massive)["partition_0/hydro/magnetic/B1/data"], dtype=np.float64)
    across = float(np.abs(bx[:, :, CUT + 1] - bx[:, :, CUT - 1]).max() / np.abs(bx).max())
    assert across > 1.0e-3, f"{precision}: the x field differs by {across:e} across the cut"
    displaced = _weighted_divergence(massive, 0.2, displaced_from=CUT)[:, :, CUT:].max()
    print(f"CURVED LAUNCH {precision}: steps {steps}, pressure moved {bent:e}, field across the cut {across:e}, displaced-weight divergence {displaced:e}, bound {4.0 * steps * epsilon:e}")
    # measured: 2.8e-4 after the 10 steps, 60 times the single-precision bound on the true weights
    assert displaced > 10.0 * 4.0 * steps * float(np.finfo(np.float32).eps), f"{precision}: weights taken {CUT} cells from the upper tile's faces leave the divergence at {displaced:e}; the check cannot see a tile's place"


def test_single_precision_workers_refuse_the_spinning_hole_by_name(tmp_path: Path, curved) -> None:
    _, two, _ = curved
    spinning = tmp_path / "spinning.py"
    spinning.write_text(CURVED.replace("Spacetime.SCHWARZSCHILD_KS", "Spacetime.KERR_KS"))
    out = tmp_path / "spinning"
    done = _go("launch", spinning, out, "--layout", str(two), "--field-precision", "f32", check=False)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0, f"the launch was admitted:\n{said[-1500:]}"
    assert "the kerr_ks spacetime" in said and "runs in f64" in said, said[-2000:]
    assert not list(out.glob("*.h5")) if out.exists() else True, f"a refused launch wrote {sorted(p.name for p in out.glob('*.h5'))}"


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_a_rejected_stage_of_the_schwarzschild_box_is_replayed_to_the_capped_clean_launch(tmp_path: Path, curved, precision: str) -> None:
    """the launch stops after the step whose last stage one worker rejects. both workers count the
    rejection, the replay runs on a reduced timestep, and the fields, the staggered faces and the
    clock equal the clean launch whose step is capped at that timestep, which no rollback touched"""
    script, steps, alone = curved[0]["hole"], REJECTED_STEP + 1, (1, 1, 1)
    clean = _injected(script, tmp_path / "clean", precision, 1, None, shape=alone)
    assert clean.reports() == {0: (steps, 0)}, f"{precision}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(script, tmp_path / "one", precision, 1, f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (steps, 1)}, f"{precision}: (steps, rejections) per worker {one.reports()}"
    assert all(data.dtype == DTYPE[precision] for data in _fields(one.final).values()), f"{precision}: the replayed run stores another precision"
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{precision}: the rejection left the timestep unreduced; the replay is never exercised"
    a, b = _fields(clean.final), _fields(one.final)
    assert any(a[name].tobytes() != b[name].tobytes() for name in a), f"{precision}: the rejection left the run unchanged; the gate is vacuous"
    capped = _injected(script, tmp_path / "capped", precision, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (steps, 0)}, f"{precision}: the capped control rejected a step"
    _same(one.final, capped.final, f"{precision}: one worker, a rejected stage against the capped clean launch")
    two = _injected(script, tmp_path / "two", precision, 2, f"reject:1:{REJECTED_STEP}:1", cuts=[[CUT], [], []])
    assert two.reports() == {w: (steps, 1) for w in range(2)}, f"{precision}: (steps, rejections) per worker {two.reports()}: a worker kept out of the rollback"
    _same(two.final, capped.final, f"{precision}: two workers, a rejected stage against the capped clean launch")

