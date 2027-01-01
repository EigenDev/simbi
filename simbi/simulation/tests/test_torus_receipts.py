# =============================================================================
# test_torus_receipts.py
#
# the production conservation receipts of the viscous torus and its outward-only outer wall,
# through the python frontend on a small grid of the Stone, Pringle & Begelman configuration
# (simbi_configs/examples/newtonian/spb_torus.py, run D: R_B = 0.02):
# - the outward-only outer wall passes no mass inward at any stage, while the plain outflow wall
#   of the same setup draws ambient gas in
# - mass, angular momentum and E + rho Phi close against the ledger at every checkpoint: the wall
#   transport, the viscous torque and the stress work through the walls
# - the shear moves angular momentum and heats the gas; without it the viscous terms are zero
# - a restart continues the receipts bit for bit; the attempted totals start anew with each run
#   and hold the stages the resumed run took itself
# rejected attempts stay out of the accepted totals: the step transaction's own tests in
# symbi-sim/src/step_transaction.rs book receipts through a scripted retried step
# - the batched kernels book the per-channel kernels' receipts bit for bit
#   (SIMBI_LEDGER_REFERENCE=channels), on a bit-identical state
# - the host reference (SIMBI_LEDGER_REFERENCE=host) books receipts on the same evolved state as
#   the kernel path, each closing at roundoff
# - the frontend refuses the wall outside the planes it is baked for
# - four uneven host tiles book the single grid's receipts bit for bit at every checkpoint, on a
#   bit-identical state, with and without the shear and with the outward-only wall, and the
#   tiles' own totals close against them
# - a run that changes partition at each restart (one grid, four tiles, one grid) ends with the
#   uninterrupted run's receipts, which cover it from its start
# - tiles whose receipts take the host sums book none and every checkpoint they write says so; a
#   run resumed from such a checkpoint says at which root iteration its receipts start, and the
#   closure series refuses both
# - every run decides its receipts before its opening checkpoint: a run that books them writes
#   totals of zero covering the run from its start, a run that books none writes its reason
# - totals in a file without a coverage record are counted against the file's steps: a complete
#   run's are established from its start by their stage count and a restart records that basis;
#   partial totals have unknown coverage, which every later restart hands on with the totals and
#   which the closure series refuses
# - a coverage record without the mark that it was verified is checked against the stage count:
#   partial totals under an explicit 0 have unknown coverage, handed on through restarts with the
#   totals unchanged, while a record whose count is that of its steps stands as written
# - launched workers book the single grid's receipts bit for bit at every checkpoint on a
#   bit-identical state, the coordinator writing totals every worker holds, and the launched
#   run's own totals close against them; a run that goes from one grid to two workers to three
#   ends with the uninterrupted run's receipts, covering it from its start; a stage rejected on
#   a worker other than the coordinator leaves the accepted totals closing at roundoff and equal
#   to those of one worker under the same rejection. the torus plane lies outside the launch's
#   gated grids, so these launches run under the experimental opt-in
# - the state and the receipts follow the grid and its cuts under any assignment of the tiles to
#   workers, named in the layout file: the launcher's map, a permuted one whose first tile sits
#   away from the coordinator with one worker held ahead of a halo exchange its peers complete
#   only once it has entered, and three workers resumed from that run with the coordinator
#   holding two tiles, each bit for bit the single grid's
# - scheduler-started workers, one process per rank reading the layout file, take its assignment
#   and a resume on three ranks under another reaches the single grid's end time and final state
# - the launched workers' production merge, the reduction to the coordinator, writes the totals,
#   attempted totals, correction counts and window minima the gathered reference
#   (SYMBI_RECEIPT_MERGE=gather) writes at every checkpoint, with a stage rejected away from
#   the coordinator and the viscous receipt; its workers receive one word per operation
#
# run: pytest -m simulation simbi/simulation/tests/test_torus_receipts.py
# =============================================================================
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph

pytestmark = pytest.mark.simulation

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import torus_receipts  # noqa: E402

ORBIT = 2.0 * math.pi
# 38 x 24 cells over [0.02, 4] x [0, pi]; 0.008 orbits is a few hundred steps
GRID = "run={run!r}, zones_per_decade=16, polar_zones=24, orbits={orbits}, snapshot_orbits=0.002"


# four host tiles cut unevenly on both axes of the 38 x 24 grid
TILES = ", gpus=4, decompose=[[25], [9]]"


def _run(out: Path, run: str, orbits: float = 0.008, extra: str = "", checkpoint: Path | None = None, env: dict | None = None, devices: int = 1,
         receipts: bool | None = True) -> Path:
    """the torus on one process. `receipts` states the run's conservation receipts: asked for,
    refused, or left unstated (None), where a fresh run books none and a resumed one continues
    its checkpoint's choice"""
    restart = f", checkpoint_file={str(checkpoint)!r}" if checkpoint else ""
    restart += "" if receipts is None else f", conservation_receipts={receipts}"
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO / 'simbi_configs/examples/newtonian')!r})\n"
        "from spb_torus import SpbTorus\n"
        "from simbi.simulation import runner\n"
        f"runner.run(SpbTorus(data_directory=sys.argv[1], {GRID.format(run=run, orbits=orbits)}{extra}{restart}), compute_mode={ph.BACKEND!r})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), f"spb {run} {extra}", env=env, devices=devices)
    return out


def _numbered(run: Path) -> list[Path]:
    return sorted(p for p in run.glob("*.chkpt.*.h5") if ".final." not in p.name)


def _assert_same_receipts_and_state(got: Path, want: Path, label: str) -> None:
    from spb_torus_analysis import read

    (tg, fg, mg), (tw, fw, mw) = read(got), read(want)
    assert tg == tw, f"{label}: times {tg} and {tw}"
    assert "conservation_ledger" in mg, f"{label}: {got.name} carries no receipts"
    assert str(mg["conservation_ledger"]) == str(mw["conservation_ledger"]), f"{label}: the receipts of {got.name} differ"
    assert str(mg.get("conservation_corrections", "")) == str(mw.get("conservation_corrections", "")), f"{label}: the correction counts of {got.name} differ"
    assert fg.keys() == fw.keys()
    for name in fg:
        assert np.array_equal(fg[name], fw[name]), f"{label}: field {name} of {got.name} differs"


def test_the_outward_only_outer_wall_passes_no_mass_inward(tmp_path: Path) -> None:
    _, plain = torus_receipts.closure_series(_run(tmp_path / "plain", "N"))
    _, outward = torus_receipts.closure_series(_run(tmp_path / "outward", "N", extra=", outward_outer=True"))
    # the plain outflow wall of this setup draws the ambient gas inward; the comparison needs it
    assert plain[-1].ledger.mass_in[1] > 0.0, "the plain outer wall drew no mass inward; the setup tests nothing"
    for row in outward[1:]:
        assert row.ledger.mass_in[1] == 0.0, f"t = {row.time}: {row.ledger.mass_in[1]} entered through the outward-only wall"
        assert row.ledger.mass[1] >= 0.0
    # the wall leaves the inner wall's condition as it was: the inner wall still books its transport
    assert outward[-1].ledger.mass[0] != 0.0 and plain[-1].ledger.mass[0] != 0.0


@pytest.mark.parametrize("run", ["D", "N"])
def test_the_receipts_close_mass_angular_momentum_and_energy(tmp_path: Path, run: str) -> None:
    _, rows = torus_receipts.closure_series(_run(tmp_path / run, run))
    first = rows[0]
    assert len(rows) >= 4 and rows[-1].time > 0.0
    for row in rows[1:]:
        dm, dl, de = torus_receipts.residuals(first, row)
        # the bound is round-off: each of the run's few hundred steps rounds the totals of its
        # 912 cells at relative 1e-16, so the drift stays below 1e-12 of each initial total
        assert abs(dm) <= 1e-12 * first.totals[0], f"t = {row.time}: mass residual {dm}"
        assert abs(dl) <= 1e-12 * first.totals[1], f"t = {row.time}: angular momentum residual {dl}"
        assert abs(de) <= 1e-12 * abs(first.totals[2]), f"t = {row.time}: energy residual {de}"
    last = rows[-1].ledger
    assert last.mass[0] != 0.0 and last.energy[0] != 0.0, "no transport through the inner wall; the closure checks the interior alone"


def test_the_shear_transports_and_heats_and_its_absence_books_nothing(tmp_path: Path) -> None:
    # runs A and N share the torus, the grid and the walls; only the stress differs
    grid, viscous = torus_receipts.closure_series(_run(tmp_path / "A", "A"))
    _, inviscid = torus_receipts.closure_series(_run(tmp_path / "N", "N"))
    v, n = viscous[-1].ledger, inviscid[-1].ledger
    assert viscous[-1].time == inviscid[-1].time
    assert v.viscous_steps > 0 and v.viscous_heating > 0.0, f"{v.viscous_steps} viscous steps heated {v.viscous_heating}"
    # the stress carries angular momentum out of the inner torus
    from spb_torus_analysis import read

    def inner_angular_momentum(run: str) -> float:
        final = sorted(p for p in (tmp_path / run).glob("*.chkpt.*.h5"))[-1]
        fields = read(final)[1]
        lever = grid.r[None, :] * np.sin(grid.theta_centroid)[:, None]
        return float((fields["m3"] * lever * grid.volume * (grid.r[None, :] < 1.0)).sum())

    assert inner_angular_momentum("A") < inner_angular_momentum("N"), "the shear moved no angular momentum out of r < 1"
    # the operator's total energy change is the stress work through the walls. each viscous step
    # differences two volume sums of E, each rounded at relative 2.2e-16, so the receipt carries
    # at most 4 x 2.2e-16 x sum(E V) per step
    energy = float((read(sorted((tmp_path / "A").glob("*.chkpt.*.h5"))[-1])[1]["nrg"] * grid.volume).sum())
    assert abs(v.viscous_energy_change - v.viscous_work_in) <= v.viscous_steps * 4.0 * 2.2e-16 * energy
    assert (n.viscous_steps, n.viscous_heating, n.viscous_torque_in, n.viscous_work_in, n.viscous_energy_change) == (0, 0.0, 0.0, 0.0, 0.0)


def test_a_restart_continues_the_receipts_bit_for_bit(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    whole = _run(tmp_path / "whole", "D")
    # a mid-run checkpoint of the same run is an exact prefix of it; a shorter run's end time would
    # clamp its last step and give another state
    numbered = sorted(p for p in whole.glob("*.chkpt.*.h5") if ".final." not in p.name)
    resume = numbered[len(numbered) // 2]
    seeded = torus_receipts.ledger(read(resume)[2])
    assert seeded is not None and seeded.stages > 0, f"{resume.name} carries no receipts to continue"
    resumed = _run(tmp_path / "resumed", "D", checkpoint=resume)
    a_final, b_final = whole / numbered[-1].name, resumed / numbered[-1].name
    ta, _, meta_a = read(a_final)
    tb, _, meta_b = read(b_final)
    assert ta == tb, (ta, tb)
    assert torus_receipts.ledger(meta_b).stages > seeded.stages, "the resumed run booked nothing"
    assert str(meta_a["conservation_ledger"]) == str(meta_b["conservation_ledger"]), "the resumed receipts differ from the uninterrupted run's"
    # the accepted totals continue from the checkpoint's; the attempted totals belong to the run
    # scope and start anew with it, so the resumed run's hold the stages it took itself. this run
    # rejects no attempt, so the uninterrupted run's attempted stages are its accepted ones
    accepted, attempted = torus_receipts.ledger(meta_b), torus_receipts.ledger(meta_b, "conservation_attempted")
    assert attempted.stages == accepted.stages - seeded.stages, f"the resumed run attempted {attempted.stages} stages; {accepted.stages} are accepted, {seeded.stages} of them before the restart"
    assert torus_receipts.ledger(meta_a, "conservation_attempted").stages == torus_receipts.ledger(meta_a).stages
    # the body diagnostics history of a resumed run holds the steps the resumed run took
    ph.same_checkpoint(b_final, a_final, "the resumed state against the uninterrupted run", exclude=("body_diagnostics",), expect=("level_0",))
    # the final checkpoint carries the same receipts, so a restart from it continues them too
    assert str(read(resumed / "38x24.chkpt.final.h5")[2]["conservation_ledger"]) == str(meta_b["conservation_ledger"])


DISABLED = "absent: disabled by configuration"


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _iteration(path: Path) -> int:
    import h5py

    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"])


def _assert_same_clock_and_fields(got: Path, want: Path, label: str) -> None:
    from spb_torus_analysis import read

    (tg, fg, _), (tw, fw, _) = read(got), read(want)
    assert (tg, _iteration(got)) == (tw, _iteration(want)), f"{label}: clocks {(tg, _iteration(got))} and {(tw, _iteration(want))}"
    for name in fw:
        assert np.array_equal(fg[name], fw[name]), f"{label}: field {name} of {got.name} differs"


def test_a_run_books_receipts_only_when_asked_and_evolves_the_same_state_either_way(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # run A: the viscous torus, whose receipts hold wall transport, viscous work and the minima
    asked, unstated = _run(tmp_path / "asked", "A"), _run(tmp_path / "unstated", "A", receipts=None)
    # the last numbered checkpoint of a run to its end time holds its end state
    names = [p.name for p in _numbered(asked)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(unstated)], f"checkpoints {names}"
    booked = torus_receipts.ledger(read(asked / names[-1])[2])
    assert booked.stages > 0 and booked.mass.any(), "premise: the run that asked for its receipts booked wall transport"
    assert _iteration(asked / names[-1]) > 20, "premise: the run takes steps"
    for name in names:
        meta_on, meta_off = read(asked / name)[2], read(unstated / name)[2]
        assert _text(meta_on["conservation_receipts_requested"]) == "on" and "conservation_ledger" in meta_on, f"{name}: the run that asked records {sorted(k for k in meta_on if 'conserv' in k)}"
        assert _text(meta_off["conservation_receipts_requested"]) == "off" and _text(meta_off["conservation_receipts"]) == DISABLED, f"{name}: {meta_off.get('conservation_receipts')!r}"
        assert not [key for key in meta_off if key.startswith("conservation_") and key not in ("conservation_receipts", "conservation_receipts_requested")], f"{name}: a run that books none wrote {sorted(meta_off)}"
        # the timestep, the recovery, the correction and the clock are the same run
        _assert_same_clock_and_fields(unstated / name, asked / name, f"receipts unstated against asked, {name}")
    # the same on three launched workers, whose retry vote carries the receipts where they are booked
    cuts = [[13, 25], []]
    launched_on = _launch(tmp_path / "launched-on", "A", 3, cuts)
    launched_off = _launch(tmp_path / "launched-off", "A", 3, cuts, receipts=False)
    for name in names:
        assert "conservation_ledger" in read(launched_on / name)[2], f"{name}: the launch that asked wrote no receipts"
        assert _text(read(launched_off / name)[2]["conservation_receipts"]) == DISABLED
        _assert_same_clock_and_fields(launched_off / name, asked / name, f"three workers, receipts unstated, {name}")
        _assert_same_clock_and_fields(launched_on / name, asked / name, f"three workers, receipts asked, {name}")


def test_a_resumed_run_continues_its_checkpoints_choice_of_receipts_unless_it_states_its_own(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    asked, silent = _run(tmp_path / "asked", "N"), _run(tmp_path / "silent", "N", receipts=None)
    marks = _numbered(asked)
    # the last numbered checkpoint of a run to its end time holds its end state
    mid, final = marks[len(marks) // 2].name, marks[-1].name
    at = _iteration(asked / mid)
    assert 0 < at < _iteration(asked / final), f"the resume point is step {at} of {_iteration(asked / final)}"
    # the choice unstated on the restart: the booked run goes on booking, to the uninterrupted receipts
    continued = _run(tmp_path / "continued", "N", checkpoint=asked / mid, receipts=None)
    _assert_same_receipts_and_state(continued / final, asked / final, "a booked checkpoint resumed with the choice unstated")
    assert torus_receipts.coverage(read(continued / final)[2]) == torus_receipts.Coverage(0, "recorded")
    # and the run that booked none goes on booking none
    quiet = _run(tmp_path / "quiet", "N", checkpoint=silent / mid, receipts=None)
    assert _text(read(quiet / final)[2]["conservation_receipts"]) == DISABLED
    _assert_same_clock_and_fields(quiet / final, asked / final, "an unbooked checkpoint resumed with the choice unstated")
    # refused on the restart: the booked run stops booking there
    stopped = _run(tmp_path / "stopped", "N", checkpoint=asked / mid, receipts=False)
    meta = read(stopped / final)[2]
    assert _text(meta["conservation_receipts"]) == DISABLED and "conservation_ledger" not in meta, f"the run that refused its receipts records {sorted(k for k in meta if 'conserv' in k)}"
    _assert_same_clock_and_fields(stopped / final, asked / final, "a booked checkpoint resumed without receipts")
    # asked for on the restart: the totals cover the steps from the restart on, and say so
    begun = _run(tmp_path / "begun", "N", checkpoint=silent / mid, receipts=True)
    meta = read(begun / final)[2]
    covered = torus_receipts.coverage(meta)
    assert covered.start == at, f"receipts begun at step {at} record their coverage as {covered}"
    whole, part = torus_receipts.ledger(read(asked / final)[2]), torus_receipts.ledger(meta)
    assert 0 < part.stages < whole.stages, f"the receipts begun midway hold {part.stages} stages of the run's {whole.stages}"
    assert part.stages == whole.stages - torus_receipts.ledger(read(asked / mid)[2]).stages, "the receipts begun midway hold other stages than the steps after the restart"
    _assert_same_clock_and_fields(begun / final, asked / final, "an unbooked checkpoint resumed with receipts")


def test_the_host_reference_books_the_same_receipts_on_the_same_state(tmp_path: Path) -> None:
    import os

    from spb_torus_analysis import read

    kernel = _run(tmp_path / "kernel", "A")
    host = _run(tmp_path / "host", "A", env={**os.environ, "SIMBI_LEDGER_REFERENCE": "host"})
    finals = [sorted(p for p in d.glob("*.chkpt.*.h5") if ".final." not in p.name)[-1] for d in (kernel, host)]
    # the receipts read the state; they leave it untouched under either path
    ph.same_checkpoint(finals[1], finals[0], "the host reference's state against the kernel path's", exclude=("metadata", "body_diagnostics"),
                       expect=("level_0",))
    ledgers = [torus_receipts.ledger(read(p)[2]) for p in finals]
    assert ledgers[0].stages == ledgers[1].stages > 0
    for d in (kernel, host):
        _, rows = torus_receipts.closure_series(d)
        for row in rows[1:]:
            dm, dl, de = torus_receipts.residuals(rows[0], row)
            assert abs(dm) <= 1e-12 * rows[0].totals[0] and abs(dl) <= 1e-12 * rows[0].totals[1] and abs(de) <= 1e-12 * abs(rows[0].totals[2]), (d.name, dm, dl, de)
    assert ledgers[0].viscous_heating > 0.0 and ledgers[1].viscous_heating > 0.0


def test_the_batched_receipts_equal_the_per_channel_kernels_bit_for_bit(tmp_path: Path) -> None:
    import os

    from spb_torus_analysis import read

    batched = _run(tmp_path / "batched", "A")
    channels = _run(tmp_path / "channels", "A", env={**os.environ, "SIMBI_LEDGER_REFERENCE": "channels"})
    finals = [sorted(p for p in d.glob("*.chkpt.*.h5") if ".final." not in p.name)[-1] for d in (batched, channels)]
    ph.same_checkpoint(finals[1], finals[0], "the per-channel receipts' state against the batched path's", exclude=("metadata", "body_diagnostics"),
                       expect=("level_0",))
    metas = [read(p)[2] for p in finals]
    assert torus_receipts.ledger(metas[0]).stages > 0, "the batched run booked no receipts"
    for key in ("conservation_ledger", "conservation_attempted", "conservation_window", "conservation_corrections"):
        if key == "conservation_ledger":
            assert key in metas[0], "the checkpoint carries no receipts"
        if key in metas[0] or key in metas[1]:
            assert str(metas[0][key]) == str(metas[1][key]), f"{key}: the batched receipts differ from the per-channel kernels'"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("flags", "outward_only_walls names one flag per face of the plane, four"),
        ("components", "the wall is baked for the adiabatic newtonian gas on the spherical and cylindrical planes with three velocity components"),
    ],
)
def test_the_wall_outside_its_baked_planes_is_refused_by_name(tmp_path: Path, change: str, message: str) -> None:
    out = tmp_path / "run"
    edit = {
        "flags": "p.outward_only_walls = [False, True]\n",
        "components": "p.velocity_components = 2\n",
    }[change]
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO / 'simbi_configs/examples/newtonian')!r})\n"
        "from spb_torus import SpbTorus\n"
        "from simbi.simulation import runner\n"
        f"p = SpbTorus(data_directory=sys.argv[1], {GRID.format(run='N', orbits=0.008)}, outward_outer=True)\n"
        f"{edit}"
        f"runner.run(p, compute_mode={ph.BACKEND!r})\n"
    )
    done = ph.python(ph.snippet_args(snippet, str(out)), f"outward wall {change}, expecting a refusal", check=False)
    flat = " ".join(done.stderr.split())
    assert done.returncode != 0, f"{change}: the run succeeded"
    assert message in flat, f"{change}: {flat[-1500:]}"
    assert not list(out.glob("*.h5")), f"{change}: output was written before the refusal"


@pytest.mark.parametrize("run,extra", [("A", ""), ("N", ""), ("N", ", outward_outer=True")])
def test_uneven_tiles_book_the_single_grids_receipts(tmp_path: Path, run: str, extra: str) -> None:
    one = _run(tmp_path / "one", run, extra=extra)
    tiles = _run(tmp_path / "tiles", run, extra=extra + TILES, devices=4)
    names = [p.name for p in _numbered(one)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(tiles)]
    for name in names[1:]:
        _assert_same_receipts_and_state(tiles / name, one / name, f"four uneven tiles against one grid, run {run}{extra}")
    # the tiles' own totals close against the receipts they booked
    _, rows = torus_receipts.closure_series(tiles)
    first, last = rows[0], rows[-1]
    assert last.ledger.stages > 0 and last.ledger.mass[0] != 0.0, "the tiles booked no wall transport"
    if run == "A":
        assert last.ledger.viscous_steps > 0 and last.ledger.viscous_heating > 0.0, "the tiles booked no viscous receipt"
    for total, residual in zip(first.totals, torus_receipts.residuals(first, last)):
        assert abs(residual) <= 1e-12 * abs(total), f"run {run}{extra}: residual {residual} against the total {total}"


def test_the_receipts_continue_across_changes_of_partition(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    whole = _run(tmp_path / "whole", "A")
    names = [p.name for p in _numbered(whole)]
    assert len(names) >= 4
    # one grid to the first checkpoint, four tiles to the next, one grid to the end
    on_tiles = _run(tmp_path / "tiles", "A", extra=TILES, checkpoint=whole / names[1], devices=4)
    assert (on_tiles / names[2]).exists(), f"the tiled segment wrote no {names[2]}"
    _assert_same_receipts_and_state(on_tiles / names[2], whole / names[2], "resumed on four tiles")
    back = _run(tmp_path / "back", "A", checkpoint=on_tiles / names[2])
    _assert_same_receipts_and_state(back / names[-1], whole / names[-1], "resumed on one grid after the tiles")
    meta = read(back / names[-1])[2]
    assert torus_receipts.coverage(meta) == torus_receipts.Coverage(0, "recorded"), f"the receipts of the repartitioned run cover {torus_receipts.coverage(meta)}"
    assert torus_receipts.ledger(meta).stages > torus_receipts.ledger(read(on_tiles / names[2])[2]).stages, "the last segment booked nothing"


def test_absent_and_partial_receipts_are_marked(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # the host sums round as they accumulate, so tiles under that reference book none
    host = {**os.environ, "SIMBI_LEDGER_REFERENCE": "host"}
    tiles = _run(tmp_path / "tiles", "N", extra=TILES, env=host, devices=4)
    names = [p.name for p in _numbered(tiles)]
    meta = read(tiles / names[2])[2]
    absent = torus_receipts.coverage(meta).absent
    assert absent is not None and absent.startswith("absent: 4 tiles"), f"the tiles' checkpoint says {absent!r}"
    # the run decided before its first checkpoint, which says the same
    opening = read(tiles / names[0])[2]
    assert int(opening["iteration"]) == 0 and torus_receipts.coverage(opening).absent == absent, f"the opening checkpoint says {torus_receipts.coverage(opening)}"
    assert "conservation_ledger" not in meta, "tiles that book none wrote a ledger"
    with pytest.raises(AssertionError, match="booked no receipts"):
        torus_receipts.closure_series(tiles)
    # one grid resumes that checkpoint: its receipts start at the checkpoint's root iteration
    resumed = _run(tmp_path / "resumed", "N", checkpoint=tiles / names[2])
    final = read(resumed / names[-1])[2]
    covered = torus_receipts.coverage(final)
    import h5py

    with h5py.File(tiles / names[2], "r") as f:
        iteration = int(f["level_0"].attrs["iteration"])
    assert iteration > 0 and covered == torus_receipts.Coverage(iteration, "recorded"), f"the resumed run's receipts cover {covered}; the checkpoint was written at root iteration {iteration}"
    assert torus_receipts.ledger(final).stages > 0
    with pytest.raises(AssertionError, match="receipts start at root iteration"):
        torus_receipts.closure_series(resumed)


def _without_coverage_record(source: Path, target: Path) -> Path:
    """a copy of a checkpoint as a build that recorded no coverage wrote it: the totals and no
    `conservation_receipts_from`"""
    import shutil

    import h5py

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)
    with h5py.File(target, "r+") as f:
        del f["metadata"].attrs["conservation_receipts_from"]
        del f["metadata"].attrs["conservation_receipts_verified"]
    return target


def _with_unverified_record(source: Path, target: Path, record: str) -> Path:
    """a copy of a checkpoint as a build wrote it that recorded coverage ahead of the stage-count
    rule: the totals, `record` as their coverage, and no mark that the record was verified"""
    import shutil

    import h5py

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)
    with h5py.File(target, "r+") as f:
        f["metadata"].attrs["conservation_receipts_from"] = record
        del f["metadata"].attrs["conservation_receipts_verified"]
    return target


def _recorded(path: Path) -> str:
    from spb_torus_analysis import read

    value = read(path)[2]["conservation_receipts_from"]
    return value.decode() if isinstance(value, bytes) else str(value)


def test_a_fresh_run_records_its_coverage_from_the_opening_checkpoint(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    run = _run(tmp_path / "one", "N", orbits=0.004)
    names = [p.name for p in _numbered(run)]
    opening = read(run / names[0])[2]
    assert int(opening["iteration"]) == 0
    assert torus_receipts.coverage(opening) == torus_receipts.Coverage(0, "recorded"), f"the opening checkpoint says {torus_receipts.coverage(opening)}"
    assert torus_receipts.ledger(opening).stages == 0 and not torus_receipts.ledger(opening).mass.any(), "the opening checkpoint carries booked totals"
    # a restart from the opening checkpoint ends with the uninterrupted run's receipts
    again = _run(tmp_path / "again", "N", orbits=0.004, checkpoint=run / names[0])
    _assert_same_receipts_and_state(again / names[-1], run / names[-1], "resumed from the opening checkpoint")
    assert torus_receipts.coverage(read(again / names[-1])[2]) == torus_receipts.Coverage(0, "recorded")


def test_totals_without_a_coverage_record_are_counted_against_the_files_steps(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    whole = _run(tmp_path / "whole", "N")
    names = [p.name for p in _numbered(whole)]
    assert len(names) >= 5
    # a complete run's file without the record: its stage count is that of every step it took
    complete = _without_coverage_record(whole / names[2], tmp_path / "complete" / names[2])
    meta = read(complete)[2]
    iteration = int(meta["iteration"])
    assert iteration > 0 and torus_receipts.ledger(meta).stages == 2 * iteration
    assert torus_receipts.coverage(meta) == torus_receipts.Coverage(0, "stage count")
    counted = _run(tmp_path / "counted", "N", checkpoint=complete)
    _assert_same_receipts_and_state(counted / names[-1], whole / names[-1], "resumed from complete totals without a record")
    assert _recorded(counted / names[-1]) == f"0 counted at {iteration}", f"the resumed run records {_recorded(counted / names[-1])!r}"
    assert torus_receipts.coverage(read(counted / names[-1])[2]) == torus_receipts.Coverage(0, "stage count")

    # partial totals without the record: tiles that book none, then one grid from their checkpoint
    host = {**os.environ, "SIMBI_LEDGER_REFERENCE": "host"}
    tiles = _run(tmp_path / "tiles", "N", extra=TILES, env=host, devices=4)
    resumed = _run(tmp_path / "resumed", "N", checkpoint=tiles / names[1])
    partial = _without_coverage_record(resumed / names[2], tmp_path / "partial" / names[2])
    meta = read(partial)[2]
    booked, iteration = torus_receipts.ledger(meta).stages, int(meta["iteration"])
    assert 0 < booked < 2 * iteration, f"the totals hold {booked} stages at iteration {iteration}; the fixture is not partial"
    assert torus_receipts.coverage(meta) == torus_receipts.Coverage(None, "unknown")
    # a restart continues the totals as they are and says their coverage is unknown
    again = _run(tmp_path / "again", "N", checkpoint=partial)
    _assert_same_receipts_and_state(again / names[-1], resumed / names[-1], "resumed from partial totals without a record")
    assert _recorded(again / names[-1]) == "unknown"
    with pytest.raises(AssertionError, match="cover unknown steps"):
        torus_receipts.closure_series(again)
    # and a second restart hands the unknown coverage on
    once_more = _run(tmp_path / "once_more", "N", checkpoint=again / names[3])
    _assert_same_receipts_and_state(once_more / names[-1], resumed / names[-1], "resumed twice from partial totals")
    assert _recorded(once_more / names[-1]) == "unknown"


def test_an_unverified_record_is_checked_against_the_files_steps(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # partial totals: tiles that book none, then one grid from their checkpoint
    host = {**os.environ, "SIMBI_LEDGER_REFERENCE": "host"}
    tiles = _run(tmp_path / "tiles", "N", extra=TILES, env=host, devices=4)
    names = [p.name for p in _numbered(tiles)]
    assert len(names) >= 5
    resumed = _run(tmp_path / "resumed", "N", checkpoint=tiles / names[1])
    meta = read(resumed / names[2])[2]
    start, iteration, booked = int(read(tiles / names[1])[2]["iteration"]), int(meta["iteration"]), torus_receipts.ledger(meta).stages
    assert 0 < start < iteration and booked == 2 * (iteration - start), f"{booked} stages between iterations {start} and {iteration}"
    assert _recorded(resumed / names[2]) == str(start)

    # the same totals under an explicit 0, as a writer recorded them that took totals without a
    # record as covering the run: the stage count is that of the steps since `start` alone
    wrong = _with_unverified_record(resumed / names[2], tmp_path / "wrong" / names[2], "0")
    assert torus_receipts.coverage(read(wrong)[2]) == torus_receipts.Coverage(None, "unknown")
    assert str(read(wrong)[2]["conservation_ledger"]) == str(meta["conservation_ledger"]), "the totals stay readable"
    again = _run(tmp_path / "again", "N", checkpoint=wrong)
    _assert_same_receipts_and_state(again / names[-1], resumed / names[-1], "resumed from partial totals under an explicit 0")
    assert _recorded(again / names[3]) == "unknown" and _recorded(again / names[-1]) == "unknown"
    with pytest.raises(AssertionError, match="cover unknown steps"):
        torus_receipts.closure_series(again)
    once_more = _run(tmp_path / "once_more", "N", checkpoint=again / names[3])
    _assert_same_receipts_and_state(once_more / names[-1], resumed / names[-1], "resumed twice from partial totals under an explicit 0")
    assert _recorded(once_more / names[-1]) == "unknown"

    # the valid explicit record of the same kind of writer stands: the count is that of its steps
    right = _with_unverified_record(resumed / names[2], tmp_path / "right" / names[2], str(start))
    assert torus_receipts.coverage(read(right)[2]) == torus_receipts.Coverage(start, "recorded")
    kept = _run(tmp_path / "kept", "N", checkpoint=right)
    _assert_same_receipts_and_state(kept / names[-1], resumed / names[-1], "resumed from a valid unverified record")
    assert _recorded(kept / names[-1]) == str(start)
    assert torus_receipts.coverage(read(kept / names[-1])[2]) == torus_receipts.Coverage(start, "recorded")
    # and a complete run's explicit 0 from such a writer stands
    whole = _run(tmp_path / "whole", "N", orbits=0.004)
    complete = _with_unverified_record(whole / names[1], tmp_path / "complete" / names[1], "0")
    assert torus_receipts.coverage(read(complete)[2]) == torus_receipts.Coverage(0, "recorded")
    counted = _run(tmp_path / "counted", "N", orbits=0.004, checkpoint=complete)
    _assert_same_receipts_and_state(counted / names[2], whole / names[2], "resumed from a complete unverified record")
    assert _recorded(counted / names[2]) == "0"


TORUS = REPO / "simbi_configs/examples/newtonian/spb_torus.py"


def _launch(out: Path, run: str, workers: int, cuts: list[list[int]], orbits: float = 0.008, checkpoint: Path | None = None, inject: str | None = None,
            merge: str | None = None, traffic: dict | None = None, rejections: dict | None = None, receipts: bool = True) -> Path:
    """the torus of `_run` through `simbi launch` on `workers` local worker processes, the
    workers' receipts merged as `merge` names (the reduction by default). `traffic` receives each
    worker's receipt traffic, by worker, and `rejections` the attempts the step transaction
    rejected, as each worker's launch summary states them"""
    args = ["--run", run, "--zones-per-decade", "16", "--polar-zones", "24", "--orbits", str(orbits), "--snapshot-orbits", "0.002", "--receipts"]
    if not receipts:
        args.remove("--receipts")
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = ph.environment(inject=inject, opt_in=True)
    env.pop("SYMBI_RECEIPT_MERGE", None)
    if merge is not None:
        env["SYMBI_RECEIPT_MERGE"] = merge
    done = ph.launch(TORUS, out, workers, cuts=cuts, args=args, env=env, timeout=600)
    assert sorted(done.exits) == list(range(workers)) and all(code == 0 for code in done.exits.values()), f"worker exit codes {done.exits}"
    import re

    if rejections is not None:
        rejections.update({int(worker): int(count) for worker, count in re.findall(r"SIMBI launch: worker=(\d+)/\d+ steps=\d+ rejections=(\d+)", done.stderr)})
        assert sorted(rejections) == list(range(workers)), f"the workers reported rejections for {sorted(rejections)}"
    if traffic is not None:

        for line in re.findall(r"SIMBI launch receipts: worker=(\d+)/\d+ (.*)", done.stderr):
            traffic[int(line[0])] = {key: int(value) for key, value in (pair.split("=") for pair in line[1].split())}
        assert sorted(traffic) == list(range(workers)), f"the workers reported receipt traffic for {sorted(traffic)}"
    return out


def _assert_closes(run: Path, label: str) -> None:
    _, rows = torus_receipts.closure_series(run)
    first, last = rows[0], rows[-1]
    assert last.ledger.stages > 0 and last.ledger.mass[0] != 0.0, f"{label}: no wall transport was booked"
    for row in rows[1:]:
        for total, residual in zip(first.totals, torus_receipts.residuals(first, row)):
            assert abs(residual) <= 1e-12 * abs(total), f"{label}, t = {row.time}: residual {residual} against the total {total}"


@pytest.mark.parametrize("run", ["A", "N"])
def test_launched_workers_book_the_single_grids_receipts(tmp_path: Path, run: str) -> None:
    from spb_torus_analysis import read

    one = _run(tmp_path / "one", run)
    launched = _launch(tmp_path / "four", run, workers=4, cuts=[[25], [9]])
    names = [p.name for p in _numbered(one)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(launched)]
    opening = read(launched / names[0])[2]
    assert torus_receipts.coverage(opening) == torus_receipts.Coverage(0, "recorded") and torus_receipts.ledger(opening).stages == 0
    for name in names[1:]:
        _assert_same_receipts_and_state(launched / name, one / name, f"four launched workers against one grid, run {run}")
        assert torus_receipts.coverage(read(launched / name)[2]) == torus_receipts.Coverage(0, "recorded")
    last = torus_receipts.ledger(read(launched / names[-1])[2])
    if run == "A":
        assert last.viscous_steps > 0 and last.viscous_heating > 0.0, "the launched run booked no viscous receipt"
    _assert_closes(launched, f"four launched workers, run {run}")


@pytest.mark.parametrize("merge", [None, "gather"])
def test_the_receipts_continue_across_changes_of_worker_count(tmp_path: Path, merge: str | None) -> None:
    from spb_torus_analysis import read

    whole = _run(tmp_path / "whole", "A")
    names = [p.name for p in _numbered(whole)]
    assert len(names) >= 5
    # one grid to the first checkpoint, two workers to the next, three uneven workers to the end
    two = _launch(tmp_path / "two", "A", workers=2, cuts=[[25], []], checkpoint=whole / names[1], merge=merge)
    _assert_same_receipts_and_state(two / names[2], whole / names[2], "resumed on two workers")
    three = _launch(tmp_path / "three", "A", workers=3, cuts=[[11, 30], []], checkpoint=two / names[2], merge=merge)
    _assert_same_receipts_and_state(three / names[-1], whole / names[-1], "resumed on three workers after two")
    meta = read(three / names[-1])[2]
    assert torus_receipts.coverage(meta) == torus_receipts.Coverage(0, "recorded"), f"the receipts of the run cover {torus_receipts.coverage(meta)}"
    assert torus_receipts.ledger(meta).stages > torus_receipts.ledger(read(two / names[2])[2]).stages, "the last segment booked nothing"
    # and one grid continues what the workers wrote
    back = _run(tmp_path / "back", "A", checkpoint=two / names[2])
    _assert_same_receipts_and_state(back / names[-1], whole / names[-1], "resumed on one grid after two workers")


def test_a_stage_rejected_away_from_the_coordinator_stays_out_of_the_accepted_receipts(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # worker 1 rejects the first stage of step 40; worker 0, the coordinator, writes the files
    rejected = {}
    four = _launch(tmp_path / "four", "N", workers=4, cuts=[[25], [9]], inject="reject:1:40:0", rejections=rejected)
    assert rejected == {0: 1, 1: 1, 2: 1, 3: 1}, f"the step transaction rejected {rejected} attempts by worker"
    one = _launch(tmp_path / "one", "N", workers=1, cuts=[[], []], inject="reject:0:40:0")
    clean = _launch(tmp_path / "clean", "N", workers=4, cuts=[[25], [9]])
    names = [p.name for p in _numbered(four)]
    assert len(names) >= 4
    meta = read(four / names[-1])[2]
    accepted, attempted = torus_receipts.ledger(meta), torus_receipts.ledger(meta, "conservation_attempted")
    # the injected rejection flips the vote after every tile finished the stage, so the attempted
    # totals hold the whole rejected stage here
    assert attempted.stages == accepted.stages + 1, f"{attempted.stages} attempted and {accepted.stages} accepted stages"
    assert attempted.mass[0] != accepted.mass[0], "the rejected stage booked no wall mass of its own"
    assert str(meta["conservation_ledger"]) != str(read(clean / names[-1])[2]["conservation_ledger"]), "the rejection left the receipts of the clean run"
    for name in names[1:]:
        _assert_same_receipts_and_state(four / name, one / name, "a rejection on worker 1 of four against the same rejection on one worker")
    _assert_closes(four, "four launched workers with a rejected stage")


def test_the_reduction_books_the_gathered_references_receipts(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # the viscous torus with a stage rejected on worker 1: the wall parts, the viscous sums and
    # a discarded attempt travel under both merges
    reduced_traffic, gathered_traffic = {}, {}
    rejected = {}
    reduced = _launch(tmp_path / "reduced", "A", workers=4, cuts=[[25], [9]], inject="reject:1:40:0", traffic=reduced_traffic, rejections=rejected)
    assert rejected == {0: 1, 1: 1, 2: 1, 3: 1}, f"the step transaction rejected {rejected} attempts by worker"
    gathered = _launch(tmp_path / "gathered", "A", workers=4, cuts=[[25], [9]], inject="reject:1:40:0", merge="gather", traffic=gathered_traffic)
    names = [p.name for p in _numbered(reduced)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(gathered)]
    for name in names:
        got, want = read(reduced / name)[2], read(gathered / name)[2]
        for key in ("conservation_ledger", "conservation_attempted", "conservation_corrections", "conservation_window", "conservation_receipts_from"):
            assert str(got[key]) == str(want[key]), f"{name}: {key} under the reduction differs from the gathered reference's"
    _assert_same_receipts_and_state(reduced / names[-1], gathered / names[-1], "the reduction against the gathered reference")
    last = read(reduced / names[-1])[2]
    accepted, attempted = torus_receipts.ledger(last), torus_receipts.ledger(last, "conservation_attempted")
    assert attempted.stages == accepted.stages + 1 and accepted.viscous_steps > 0, "the rejected stage is missing from the attempted totals or the run booked no viscous receipt"
    # the accepted totals count one viscous receipt and the scheme's stages for every accepted
    # step, the replayed one included; the stage rejected ahead of the viscous pass leaves the
    # attempted viscous count at the accepted one
    assert int(last["iteration"]) > 40, f"the run ended at iteration {last['iteration']}, short of the rejected step"
    for name in names:
        meta = read(reduced / name)[2]
        steps, booked = int(meta["iteration"]), torus_receipts.ledger(meta)
        per_step = torus_receipts.STAGES_PER_STEP[meta["timestepping"].decode() if isinstance(meta["timestepping"], bytes) else str(meta["timestepping"])]
        assert (booked.viscous_steps, booked.stages) == (steps, steps * per_step), f"{name}: {booked.viscous_steps} viscous receipts and {booked.stages} stages accepted over {steps} steps of {per_step} stages"
    assert attempted.viscous_steps == accepted.viscous_steps, f"{attempted.viscous_steps} viscous receipts attempted and {accepted.viscous_steps} accepted"
    _assert_closes(reduced, "four launched workers under the reduction")
    # the reduction's workers other than the coordinator receive one word per operation and hold
    # their own part alone; the gathered reference delivers every worker's part to each
    for worker in (1, 2, 3):
        mine, theirs = reduced_traffic[worker], gathered_traffic[worker]
        assert mine["words_received"] == mine["rounds"], f"worker {worker} under the reduction: {mine}"
        assert mine["peak_payload_words"] < mine["largest_payload"] and mine["largest_payload"] < 200, f"worker {worker} under the reduction: {mine}"
        assert mine["peak_decoded_words"] == 0, f"worker {worker} under the reduction decoded parts: {mine}"
        assert theirs["peak_payload_words"] >= 4 * 2148 and theirs["words_received"] > 20 * mine["words_received"], f"worker {worker}: {theirs} against {mine}"
    # the coordinator holds the workers' compact parts and one stage's sums decoded: five sums of
    # 71 words for each of the plane's four walls, the head and minima, and the sum being read
    coordinator = reduced_traffic[0]
    assert coordinator["peak_payload_words"] <= sum(t["largest_payload"] for t in reduced_traffic.values())
    assert 0 < coordinator["peak_decoded_words"] <= 12 + (4 * 5 + 1) * 71, f"the coordinator under the reduction: {coordinator}"


def test_a_correction_books_the_same_receipts_under_both_merges(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    # a cell beside both cuts raised troubled at the first stage of step 30
    inject = "trouble:30:0:24:9"
    reduced = _launch(tmp_path / "reduced", "N", workers=4, cuts=[[25], [9]], inject=inject)
    gathered = _launch(tmp_path / "gathered", "N", workers=4, cuts=[[25], [9]], inject=inject, merge="gather")
    clean = _launch(tmp_path / "clean", "N", workers=4, cuts=[[25], [9]])
    names = [p.name for p in _numbered(reduced)]
    last = read(reduced / names[-1])[2]
    assert torus_receipts.ledger(last).corrected_cell_stages > 0 and (24, 9) in torus_receipts.corrections(last), f"the correction never fired: {torus_receipts.corrections(last)}"
    assert str(last["conservation_ledger"]) != str(read(clean / names[-1])[2]["conservation_ledger"]), "the correction left the clean run's receipts"
    for name in names:
        got, want = read(reduced / name)[2], read(gathered / name)[2]
        for key in ("conservation_ledger", "conservation_attempted", "conservation_corrections", "conservation_window"):
            assert str(got[key]) == str(want[key]), f"{name}: {key} under the reduction differs from the gathered reference's"
    _assert_same_receipts_and_state(reduced / names[-1], gathered / names[-1], "a correction under the reduction against the gathered reference")
    _assert_closes(reduced, "four launched workers with a corrected cell")


def _place(out: Path, run: str, owner: list[int], cuts: list[list[int]], orbits: float = 0.008, checkpoint: Path | None = None,
           inject: str | None = None, switches: dict[str, str] | None = None, flags: list[str] | None = None, stderr: list[str] | None = None,
           ) -> tuple[Path, dict[int, list[int]], dict[int, tuple[int, int, int]], set[str]]:
    """the torus of `_run` through `simbi launch --layout`, the layout file naming the worker of
    each tile: tile `k` on worker `owner[k]`. returns the output directory, the tiles each worker
    reported holding, each worker's report of a held exchange (its holds, then when it entered
    and completed that exchange in microseconds of the host's clock), and the placement digests
    the workers reported"""
    import re

    workers = max(owner) + 1
    args = ["--run", run, "--zones-per-decade", "16", "--polar-zones", "24", "--orbits", str(orbits), "--snapshot-orbits", "0.002", "--receipts"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    env = ph.environment(inject=inject, opt_in=True)
    env.pop("SYMBI_RECEIPT_MERGE", None)
    env.pop("SYMBI_TILE_SCHEDULE", None)
    env.pop("SIMBI_EXPLAIN_PLAN", None)
    env.update(switches or {})
    args += flags or []
    done = ph.launch(TORUS, out, workers, cuts=cuts, owner=owner, args=args, env=env, timeout=600)
    assert sorted(done.exits) == list(range(workers)) and all(code == 0 for code in done.exits.values()), f"worker exit codes {done.exits}"
    if stderr is not None:
        stderr.append(done.stderr)
    placed = re.findall(r"SIMBI launch placement: worker=(\d+)/\d+ tiles=(\S+) placement=([0-9a-f]{16})", done.stderr)
    held = {int(worker): [int(tile) for tile in tiles.split(",")] for worker, tiles, _ in placed}
    assert sorted(held) == list(range(workers)), f"the workers reported tiles for {sorted(held)}"
    timed = {
        int(worker): (int(holds), int(entered), int(completed))
        for worker, holds, entered, completed in re.findall(
            r"SIMBI launch faults: worker=(\d+)/\d+ exchange_holds=(\d+) entered_us=(\d+) completed_us=(\d+)", done.stderr
        )
    }
    return out, held, timed, {digest for _, _, digest in placed}


@ph.cpu_only
@ph.local_only
def test_the_state_and_receipts_follow_the_grid_under_any_assignment_of_tiles_to_workers(tmp_path: Path) -> None:
    from spb_torus_analysis import read

    cuts = [[25], [9]]
    one = _run(tmp_path / "one", "A")
    names = [p.name for p in _numbered(one)]
    assert len(names) >= 5
    # the launcher's own map, tile k on worker k, for two checkpoints
    _, held, timed, identity = _place(tmp_path / "identity", "A", [0, 1, 2, 3], cuts, orbits=0.004)
    assert not timed, f"a clean launch reported a held exchange: {timed}"
    assert held == {0: [0], 1: [1], 2: [2], 3: [3]}
    # the tiles dealt to other workers, the first tile away from the coordinator, and worker 2
    # held three seconds ahead of the halo exchange of the first stage of step 40
    hold = 3.0
    permuted, held, timed, dealt = _place(tmp_path / "permuted", "A", [3, 1, 0, 2], cuts, inject=f"hold:2:40:0:{int(hold * 1000)}")
    assert held == {0: [2], 1: [1], 2: [3], 3: [0]}, f"the workers hold {held}"
    assert len(identity) == 1 and len(dealt) == 1 and identity != dealt, f"placements {identity} and {dealt}"
    assert sorted(timed) == [0, 1, 2, 3] and {worker: holds for worker, (holds, _, _) in timed.items()} == {0: 0, 1: 0, 2: 1, 3: 0}, f"the held exchange by worker: {timed}"
    # that one exchange, on the clock the four processes of this host share: every other worker
    # was inside it before worker 2 entered, and completed it only after worker 2 had entered. the
    # held worker's neighbors wait on its strips and grants, the fourth worker on a neighbor that
    # is waiting
    _, joined, finished = timed[2]
    assert finished >= joined
    for worker in (0, 1, 3):
        _, entered, completed = timed[worker]
        assert entered < joined, f"worker {worker} entered the exchange at {entered}, after the held worker at {joined}: {timed}"
        assert completed > joined, f"worker {worker} completed the exchange at {completed}, ahead of the held worker's entry at {joined}: {timed}"
        assert joined - entered >= 0.5e6 * hold, f"worker {worker} waited {joined - entered} us of a {hold} s hold: {timed}"
    for name in names[1:]:
        _assert_same_receipts_and_state(permuted / name, one / name, "four workers under a permuted assignment, one held, against one grid")
        assert torus_receipts.coverage(read(permuted / name)[2]) == torus_receipts.Coverage(0, "recorded")
    # the shorter run's last checkpoint sits at its own clamped end time; the ones before it are
    # the single grid's
    early = [p.name for p in _numbered(tmp_path / "identity")][1:-1]
    assert early, "the launcher's assignment wrote no checkpoint ahead of its end"
    for name in early:
        _assert_same_receipts_and_state(tmp_path / "identity" / name, one / name, "the launcher's assignment against one grid")
    _assert_closes(permuted, "four workers under a permuted assignment")
    # the same tiles on three workers, the coordinator holding two, resumed from the permuted
    # run's second checkpoint
    grouped, held, timed, gathered = _place(tmp_path / "grouped", "A", [2, 0, 0, 1], cuts, checkpoint=permuted / names[1])
    assert held == {0: [1, 2], 1: [3], 2: [0]} and not timed, f"the workers hold {held}, held exchanges {timed}"
    assert len(gathered) == 1 and gathered != dealt and gathered != identity
    for name in names[2:]:
        _assert_same_receipts_and_state(grouped / name, one / name, "three workers resumed from four under another assignment, against one grid")
        assert torus_receipts.coverage(read(grouped / name)[2]) == torus_receipts.Coverage(0, "recorded")
    last = torus_receipts.ledger(read(grouped / names[-1])[2])
    assert last.stages > torus_receipts.ledger(read(permuted / names[1])[2]).stages and last.viscous_steps > 0, "the resumed segment booked nothing"


@ph.cpu_only
@ph.local_only
@pytest.mark.parametrize(
    ("case", "inject"),
    [
        # a cell beside both cuts raised troubled at the first stage of step 30
        ("corrected", "trouble:30:0:24:9"),
        # worker 1 rejects the first stage of step 40
        ("rejected", "reject:1:40:0"),
    ],
)
@pytest.mark.parametrize("schedule", ["flux", "flux+update", "together", None], ids=["fluxes", "fluxes-and-updates", "fluxes-updates-and-recoveries", "chosen"])
def test_fluxes_computed_one_tile_to_a_thread_leave_the_state_and_receipts_of_tile_order(tmp_path: Path, case: str, inject: str, schedule: str | None) -> None:
    """a worker holding three uneven tiles computes each stage's face fluxes one tile to a pool
    thread, and makes the stage's conserved updates and its recoveries the same way, as far as
    the schedule named allows and, with none named, as the worker itself chooses; every
    checkpoint's fields, receipts, attempted totals and correction counts are the ones the same
    launch leaves with every tile folded in order, through a corrected and through a rejected
    step"""
    import re

    from spb_torus_analysis import read

    cuts, owner = [[25], [9]], [0, 0, 0, 1]
    in_order_log, together_log = [], []
    explain = {"SIMBI_EXPLAIN_PLAN": "1"}
    in_order, held, _, _ = _place(tmp_path / "in-order", "N", owner, cuts, inject=inject, switches=explain | {"SYMBI_TILE_SCHEDULE": "order"}, stderr=in_order_log)
    assert held == {0: [0, 1, 2], 1: [3]}, f"the workers hold {held}"
    # a named schedule is set in the workers' environment; the worker's own choice is asked to
    # explain itself on the launcher's command line
    if schedule is None:
        together, held, _, _ = _place(tmp_path / "together", "N", owner, cuts, inject=inject, flags=["--explain-plan"], stderr=together_log)
    else:
        together, held, _, _ = _place(tmp_path / "together", "N", owner, cuts, inject=inject, switches=explain | {"SYMBI_TILE_SCHEDULE": schedule}, stderr=together_log)
    assert held == {0: [0, 1, 2], 1: [3]}, f"the workers hold {held}"
    line = r"SIMBI plan: worker=(\d+)/\d+ tiles=(\d+) pool_threads=\d+ schedule=(\S+) phases=(\S+) stages=(\d+) updates=(\d+) recoveries=(\d+) reason: (.+)"
    ordered = {int(found[0]): found[1:] for found in re.findall(line, in_order_log[0])}
    assert {worker: found[:6] for worker, found in ordered.items()} == {0: ("3", "tile-order", "none", "0", "0", "0"), 1: ("1", "tile-order", "none", "0", "0", "0")}, f"the launch in tile order planned {ordered}"
    assert all("requested" in found[6] for found in ordered.values()), f"the reasons of the launch in tile order: {ordered}"
    plans = {int(found[0]): found[1:] for found in re.findall(line, together_log[0])}
    assert sorted(plans) == [0, 1], f"the workers' plans: {plans}"
    phases = {"flux": 1, "flux+update": 2, "together": 3, None: 3}[schedule]
    assert plans[0][:3] == ("3", "tiles-together", "+".join(["flux", "update", "recovery"][:phases])), f"worker 0 planned {plans[0]}"
    assert plans[1][:3] == ("1", "tile-order", "none") and "one tile" in plans[1][6], f"worker 1 planned {plans[1]}"
    stages = {worker: int(found[3]) for worker, found in plans.items()}
    updated = {worker: int(found[4]) for worker, found in plans.items()}
    recovered = {worker: int(found[5]) for worker, found in plans.items()}
    # the updates, and the recoveries, were made together at every stage whose fluxes were, where
    # the schedule reaches them
    assert updated == ({0: stages.get(0), 1: 0} if phases >= 2 else {0: 0, 1: 0}), f"stages with updates made together, by worker: {updated}"
    assert recovered == ({0: stages.get(0), 1: 0} if phases >= 3 else {0: 0, 1: 0}), f"stages with recoveries made together, by worker: {recovered}"
    # the worker holding three tiles computed every stage's fluxes together, over several pool
    # threads; the worker holding one tile has nothing to compute beside it
    assert sorted(stages) == [0, 1] and stages[1] == 0, f"stages with fluxes computed together, by worker: {stages}"
    pools = {int(worker): int(threads) for worker, threads in re.findall(r"SIMBI launch startup: worker=(\d+)/\d+ .* pool_threads=(\d+) run_thread=pool", together_log[0])}
    assert pools.get(0, 0) > 1, f"worker 0 marched in a pool of {pools}"
    names = [p.name for p in _numbered(together)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(in_order)]
    last = read(together / names[-1])[2]
    accepted, attempted = torus_receipts.ledger(last), torus_receipts.ledger(last, "conservation_attempted")
    assert stages[0] >= attempted.stages > 0, f"worker 0 computed {stages[0]} stages' fluxes together of {attempted.stages} attempted"
    if case == "corrected":
        assert accepted.corrected_cell_stages > 0 and (24, 9) in torus_receipts.corrections(last), f"the correction never fired: {torus_receipts.corrections(last)}"
    else:
        rejections = {int(worker): int(count) for worker, count in re.findall(r"SIMBI launch: worker=(\d+)/\d+ steps=\d+ rejections=(\d+)", together_log[0])}
        assert rejections == {0: 1, 1: 1}, f"the step transaction rejected {rejections} attempts by worker"
        assert attempted.stages == accepted.stages + 1, f"{attempted.stages} attempted and {accepted.stages} accepted stages"
    for name in names:
        got, want = read(together / name)[2], read(in_order / name)[2]
        for key in ("conservation_ledger", "conservation_attempted", "conservation_corrections", "conservation_window"):
            assert str(got[key]) == str(want[key]), f"{name}: {key} with the fluxes computed together differs from tile order's"
        _assert_same_receipts_and_state(together / name, in_order / name, f"a {case} step with the fluxes computed together against tile order")
    _assert_closes(together, f"fluxes computed together through a {case} step")


@ph.cpu_only
@ph.local_only
def test_scheduler_started_workers_take_the_layouts_assignment_and_resume_under_another(tmp_path: Path, monkeypatch) -> None:
    from spb_torus_analysis import read

    cuts = [[25], [9]]
    one = _run(tmp_path / "one", "A")
    names = [p.name for p in _numbered(one)]
    assert len(names) >= 5
    finals = sorted(one.glob("*final*.h5"))
    assert len(finals) == 1
    target = read(finals[0])[0]
    assert target == pytest.approx(0.008 * ORBIT, rel=1e-12), f"the single grid ended at {target}"
    # every launch below is one process per rank under the scheduler's rank and size variables,
    # each reading the layout file itself
    monkeypatch.setattr(ph, "PLACEMENT", "scheduler")
    monkeypatch.setattr(ph, "SRUN", False)
    # four ranks, the first tile on rank 3 and the coordinator holding tile 2
    four, held, _, dealt = _place(tmp_path / "four", "A", [3, 1, 0, 2], cuts)
    assert 'mode = "scheduler"' in (tmp_path / "four.harness-layout.toml").read_text() and "owner = [3, 1, 0, 2]" in (tmp_path / "four.harness-layout.toml").read_text()
    assert held == {0: [2], 1: [1], 2: [3], 3: [0]}, f"the ranks hold {held}"
    for name in names[1:]:
        _assert_same_receipts_and_state(four / name, one / name, "four scheduler-started workers under an assigned map against one grid")
    # three ranks from the second checkpoint, the coordinator holding two tiles
    three, held, _, grouped = _place(tmp_path / "three", "A", [2, 0, 0, 1], cuts, checkpoint=four / names[1])
    assert held == {0: [1, 2], 1: [3], 2: [0]}, f"the ranks hold {held}"
    assert len(dealt) == 1 and len(grouped) == 1 and dealt != grouped, f"placements {dealt} and {grouped}"
    # the resumed run reaches the single grid's end time and writes its final state
    ended = sorted(three.glob("*final*.h5"))
    assert len(ended) == 1, f"the resumed run published {ended}"
    assert read(ended[0])[0] == target, f"the resumed run ended at {read(ended[0])[0]}, the single grid at {target}"
    _assert_same_receipts_and_state(ended[0], finals[0], "the final state of three scheduler-started workers resumed from four")
    for name in names[2:]:
        _assert_same_receipts_and_state(three / name, one / name, "three scheduler-started workers resumed from four, against one grid")
        assert torus_receipts.coverage(read(three / name)[2]) == torus_receipts.Coverage(0, "recorded")
    last = torus_receipts.ledger(read(three / names[-1])[2])
    assert last.stages > torus_receipts.ledger(read(four / names[1])[2]).stages and last.viscous_steps > 0, "the resumed segment booked nothing"


@ph.cpu_only
def test_the_torus_workers_evaluate_their_own_cells_and_publish_the_single_grids_states(tmp_path: Path) -> None:
    """the torus states its initial state cell by cell on its log-radial mesh: four workers
    under uneven cuts and a permuted owner map each evaluate the cells of their own tiles, and
    every checkpoint from the initial one on holds the single grid's fields"""
    import re

    from spb_torus_analysis import read

    # the cuts cross the torus along both axes, so each of the four tiles holds torus cells
    cuts, owner, log = [[33], [12]], [3, 1, 0, 2], []
    one = _run(tmp_path / "one", "A")
    four, held, _, _ = _place(tmp_path / "four", "A", owner, cuts, flags=["--explain-plan"], stderr=log)
    assert held == {0: [2], 1: [1], 2: [3], 3: [0]}, f"the workers hold {held}"
    line = r"SIMBI initial state: worker=(\d+)/\d+ source=(\S+) rows_evaluated=(\d+) rows_retained=(\d+) owned_cells=(\d+) global_cells=(\d+) reason: (.+)"
    reports = {int(found[0]): found[1:] for found in re.findall(line, log[0])}
    assert sorted(reports) == [0, 1, 2, 3], f"initial-state reports from workers {sorted(reports)}"
    for worker, (source, evaluated, retained, owned, _, reason) in reports.items():
        assert source == "owned-cells" and evaluated == retained == owned, f"worker {worker} reports {reports[worker]}: {reason}"
    whole = int(reports[0][4])
    evaluated = {worker: int(report[1]) for worker, report in reports.items()}
    # the tiles are numbered with the polar axis fastest: tiles 0 and 1 hold 33 x 12 cells each,
    # tiles 2 and 3 hold 10 x 12, and the owner map deals them to workers 3, 1, 0, 2
    assert sum(evaluated.values()) == whole and evaluated == {0: 120, 1: 396, 2: 120, 3: 396}, f"the four tiles evaluated {evaluated} of {whole} cells"
    names = [p.name for p in _numbered(one)]
    assert len(names) >= 4 and names == [p.name for p in _numbered(four)]
    # the initial state: every tile holds cells of the torus, whose density varies along both
    # axes, so a tile evaluated at another's indices holds other values
    (_, initial, _), (_, placed, _) = read(one / names[0]), read(four / names[0])
    assert initial.keys() == placed.keys()
    density = initial["den"]
    ambient = density.min()
    for theta in (slice(0, 12), slice(12, None)):
        for radius in (slice(0, 33), slice(33, None)):
            tile = density[theta, radius]
            assert len(np.unique(tile[tile > ambient])) >= 3, f"the tile at {theta}, {radius} holds {int((tile > ambient).sum())} torus cells; the comparison places nothing there"
    for name in initial:
        assert np.array_equal(initial[name], placed[name]), f"the initial {name} of four workers differs from the single grid's"
    for name in names[1:]:
        _assert_same_receipts_and_state(four / name, one / name, "four workers evaluating their own cells against one grid")


@pytest.mark.parametrize("key,bad", [
    ("conservation_ledger", "zz"),
    ("conservation_ledger", "0000000000000000"),
    ("conservation_ledger", 123),
    ("conservation_ledger", "negative steps"),
    ("conservation_ledger", "fractional coordinate"),
    ("conservation_corrections", "0,0,0,1 0,0,0,2"),
    ("conservation_corrections", "0,0,0"),
    ("conservation_corrections", "0,0,0,-1"),
    ("conservation_receipts_from", "damaged"),
])
def test_malformed_receipts_stop_restart_before_publication(tmp_path, key, bad):
    import h5py

    out = tmp_path / "resumed"
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO / 'simbi_configs/examples/newtonian')!r})\n"
        "from spb_torus import SpbTorus\n"
        "from simbi.simulation import runner\n"
        "restart = dict(checkpoint_file=sys.argv[2]) if len(sys.argv) == 3 else {}\n"
        f"problem = SpbTorus(data_directory=sys.argv[1], {GRID.format(run='D', orbits=0.008)}, conservation_receipts=True, **restart)\n"
        f"runner.run(problem, compute_mode={ph.BACKEND!r}, max_steps=3 if restart else 2)\n"
    )
    initial = tmp_path / "initial"
    ph.python(ph.snippet_args(snippet, str(initial)), "receipt seed", timeout=60)
    checkpoint, = initial.glob("*.final.h5")
    with h5py.File(checkpoint, "r+") as file:
        attrs = file["metadata"].attrs
        assert len(_text(attrs["conservation_ledger"]).split()) > 1
        if bad in ("negative steps", "fractional coordinate"):
            words = _text(attrs[key]).split()
            if bad == "negative steps":
                words[37] = "bff0000000000000"
            else:
                words[30] = "3fe0000000000000"
            bad = " ".join(words)
        attrs[key] = bad
    run = ph.python(ph.snippet_args(snippet, str(out), str(checkpoint)), "damaged receipts", check=False, timeout=60)
    text = run.stdout + run.stderr
    assert run.returncode != 0, text[-1500:]
    assert "PanicException" not in text and "panicked at" not in text
    assert key in text and checkpoint.name in text
    assert not list(out.glob("*.h5"))
