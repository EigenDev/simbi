# =============================================================================
# test_launch_torus_corrected_cut_face.py
#
# a face the first-order fallback corrects on the curved torus, shared by two
# processes. past t = 0.9 the 24^3 fishbone-moncrief torus on the excised
# cartesian kerr-schild box holds eight troubled cells at the torus edge, two
# layers either side of the equator, and from step 139 eight more. the cuts at
# x = 20 and z = 11 pass along faces of those cells: cell (20, 10, 10) lies in
# the corner the two cuts make, troubled, with clean cells across both. three
# workers hold the four uneven tiles, so every troubled face of a cut joins
# two processes. each worker prints what it holds at those faces after every
# step (SIMBI_CUT_TRACE=1); the control is the one grid.
# - the premises: the launch reports cell (20, 10, 10) troubled on more than a
#   hundred steps, and troubled faces on the cut across x and on the cut
#   across z
# - every troubled face of a cut is reported by its two holders, on two
#   different workers, on every step either reports it
# - the cell on one side is troubled and the cell across is clean, and the
#   clean side holds the troubled side's flag in its ghost: the flag crossed
# - both holders applied the same flux through the face, bit for bit in every
#   component, and that flux differs from the high-order flux each saved there
# - every worker closes with its own fallback counts: the flags crossed the
#   cuts on the same stages for all three, and the fallback cell-stages of
#   the three sum to the one grid's total
# - the launch takes the one grid's steps, rejects none, and every file equals
#   the one grid's in its conserved fields, its saved primitives, its magnetic
#   faces, its iteration and its time, bit for bit
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_torus_corrected_cut_face.py
# =============================================================================
import re
from collections import defaultdict
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _same, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_torus import TORUS, _go

pytestmark = [pytest.mark.simulation, ph.cpu_only]

END = "1.3"
# tiles in x-fastest order: (x < 20, z < 11), (x >= 20, z < 11), (x < 20, z >= 11), (x >= 20, z >= 11)
CORNER = "[execution]\nworkers = 3\n\n[partition]\ncuts = [[20], [], [11]]\nowner = [0, 1, 2, 0]\n\n[checkpoint]\nstaging_mb = 1\n"
TROUBLED = "20,10,10"
CELL = re.compile(r"SIMBI cut trace: worker=(\d)/3 step=(\d+) cell at=(\S+)")
FACE = re.compile(r"SIMBI cut trace: worker=(\d)/3 step=(\d+) face axis=(\d) at=(\S+) side=(lower|upper) own=([01]) ghost=([01]) flux=(\S+) high_order=(\S+)")
FELL_BACK = re.compile(r"FOFC total: (\d+) first-order fallback cell-steps, (\d+) freezes")
CORRECTED = re.compile(r"SIMBI launch fallback: worker=(\d)/3 troubled_exchanges=(\d+) neighbor_corrections=(\d+) troubled_cells=(\d+) frozen_cells=(\d+) point_audits=(\d+)")
CLOSED = re.compile(r"SIMBI launch: worker=(\d+)/3 steps=(\d+) rejections=(\d+)")


def _files(out: Path) -> list[Path]:
    return [_only(out, "*000_000*.h5"), *_scheduled(out), _only(out, "*final*.h5")]


def test_a_corrected_face_of_the_torus_is_shared_by_two_processes(tmp_path: Path) -> None:
    script, corner = tmp_path / "torus.py", tmp_path / "corner.toml"
    script.write_text(TORUS)
    corner.write_text(CORNER)

    one = _go("run", script, tmp_path / "one", "--end-time", END)
    assert "SIMBI cut trace" not in one.stdout + one.stderr
    told = FELL_BACK.findall(one.stdout + one.stderr)
    assert len(told) == 1 and int(told[0][0]) > 1000 and int(told[0][1]) == 0, (one.stdout + one.stderr)[-3000:]
    control = _files(tmp_path / "one")
    steps = _clock(control[-1])[0]

    env = ph.environment()
    env["SIMBI_CUT_TRACE"] = "1"
    launched = _go("launch", script, tmp_path / "corner", "--layout", str(corner), "--end-time", END, env=env)
    text = launched.stdout + launched.stderr
    assert sorted(CLOSED.findall(text)) == [(str(worker), str(steps), "0") for worker in range(3)], f"{CLOSED.findall(text)} against {steps} steps of the one grid"

    # the premises: the chosen cell is troubled, and both cuts carry troubled faces
    troubled_steps = {int(step) for _, step, at in CELL.findall(text) if at == TROUBLED}
    assert len(troubled_steps) > 100, f"cell ({TROUBLED}) is troubled on {len(troubled_steps)} steps: the cuts miss the correction"
    held: dict[tuple[int, int, str], list[tuple]] = defaultdict(list)
    for worker, step, axis, at, side, own, ghost, flux, high_order in FACE.findall(text):
        held[(int(step), int(axis), at)].append((int(worker), side, int(own), int(ghost), flux, high_order))
    across = {axis: sum(1 for key in held if key[1] == axis) for axis in (0, 1, 2)}
    assert across[0] > 100 and across[2] > 100 and across[1] == 0, f"troubled faces by cut axis: {across}"
    assert all((step, 0, TROUBLED) in held and (step, 2, "20,10,11") in held for step in troubled_steps), "a face of the troubled corner cell is missing from a step it is troubled on"

    for (step, axis, at), holders in sorted(held.items()):
        name = f"step {step}, face across axis {axis} below cell ({at})"
        assert len(holders) == 2 and {side for _, side, *_ in holders} == {"lower", "upper"}, f"{name}: held by {holders}"
        (above, _, above_own, above_ghost, above_flux, above_high), (below, _, below_own, below_ghost, below_flux, below_high) = sorted(holders, key=lambda h: h[1])
        assert above != below, f"{name}: both holders are worker {above}"
        assert above_own + below_own == 1, f"{name}: troubled on both sides or on neither ({above_own}, {below_own}); the fixture moved"
        assert (above_ghost, below_ghost) == (below_own, above_own), f"{name}: the flag did not cross: own ({above_own}, {below_own}), ghosts ({above_ghost}, {below_ghost})"
        assert above_flux == below_flux, f"{name}: worker {above} applied {above_flux} and worker {below} applied {below_flux}"
        assert above_flux != above_high and below_flux != below_high, f"{name}: the applied flux is the high-order one"
    pairs = {tuple(sorted(worker for worker, *_ in holders)) for holders in held.values()}
    assert pairs == {(0, 1), (0, 2)}, f"the troubled faces join worker pairs {pairs}"

    # the workers' own counts: two stages a step exchange the flags on every troubled step, and
    # the cell-stages each worker corrected sum to the one grid's
    counts = {int(worker): (int(exchanges), int(cells), int(frozen)) for worker, exchanges, _, cells, frozen, _ in CORRECTED.findall(text)}
    assert sorted(counts) == [0, 1, 2], f"fallback lines of workers {sorted(counts)}"
    assert {exchanges for exchanges, _, _ in counts.values()} == {2 * len(troubled_steps)}, f"flag exchanges {counts} against {len(troubled_steps)} troubled steps of two stages"
    assert all(cells > 0 and frozen == 0 for _, cells, frozen in counts.values()) and sum(cells for _, cells, _ in counts.values()) == int(told[0][0]), f"fallback cell-stages {counts} against the one grid's {told[0][0]}"

    written = _files(tmp_path / "corner")
    assert [p.name for p in written] == [p.name for p in control], f"{[p.name for p in written]} against {[p.name for p in control]}"
    for got, want in zip(written, control):
        _same(got, want, f"{got.name} of three workers cut on the corrected faces against the one grid")
    print(f"TORUS CORRECTED CUT FACE: {len(held)} face-steps over {len({key[1:] for key in held})} faces, {across}; cell ({TROUBLED}) troubled on {len(troubled_steps)} of {steps} steps")
