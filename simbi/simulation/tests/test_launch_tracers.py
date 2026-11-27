# =============================================================================
# test_launch_tracers.py
#
# tracer populations on launched workers against the single grid. a 2d gas
# drifting across a box with outflow faces carries a seeded population; gas
# entering through the inner x face injects new tracers. for the discrete
# scheme (newtonian and isothermal gas) and the second- and third-order ito
# schemes, dense, two-seed and geometrically graded, two workers, a 2x2 launch and a
# launch resumed onto three uneven workers publish the single grid's gas and
# tracer population bit for bit, compared by id: positions, ownership, noise
# counters, the injection remainder and the id counter. ito tracers crossing a
# cut and a corner of an uneven 2x2 launch land as on the single grid, and the
# traced kelvin-helmholtz example (ito-3, cohorts, periodic) launches as it
# runs on one grid. a troubled cell flagged against a cut corrects alike on one
# worker and on three. a stage rejected after tracers crossed a cut replays as
# the clean launch capped at the accepted timestep: every id once, the count,
# the id counter, the injection remainder and the noise counters as if the
# rejected attempt never ran. tracers in the cells an accreting sink drains cross into
# its reservoir on host tiles and launched workers as on one grid, discrete
# and ito alike. the newtonian, relativistic and isothermal magnetized
# orszag-tang vortices carry the discrete population, and the newtonian one
# the ito-3 population, on host tiles and launched workers as on one grid.
# with mesh refinement, the discrete and the second-order ito populations on two
# workers, a 2x2 launch and three uneven workers publish the single hierarchy's
# population bit for bit. across regimes, schemes and depths (isothermal and
# relativistic gas, ito-3, two nested boxes with workers holding level 1
# without level 2, newtonian magnetized ito-2, relativistic and isothermal
# magnetized discrete), two and three uneven host tiles and launched workers
# publish the single hierarchy's population. every arm runs on the session's
# backend and placement (parity_harness), its single-device references and host
# tiles as fresh processes.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_tracers.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_tiled_tracers import GROUP, INJECTING, RESOLUTION, STEPS, VARIANTS, _assert_same, _final, _iteration, _population, _run

pytestmark = pytest.mark.simulation

LAUNCHED = ["DiscreteDrift", "IsoDrift", "SparseDrift", "Ito2Drift", "Ito3Drift", "SparseIto2Drift", "GradedDrift", "GradedIto2Drift"]
EXTRA = '''
import simbi.expression as expr
from simbi_configs.examples.isothermal.imhd_orszag_tang import IsothermalOrszagTang
from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang as RmhdOrszagTang
from simbi_configs.examples.newtonian.refined_mhd_blast import RefinedMhdBlast
from simbi_configs.examples.srmhd.refined_rmhd_blast import RefinedRmhdBlast
from simbi_configs.examples.isothermal.refined_imhd_orszag_tang import RefinedIsothermalOrszagTang

class SinkDrift(DiscreteDrift):
    """the drift through an accreting point mass at the box center: tracers in the drained cells
    cross into the sink's reservoir"""

    @computed_field
    @property
    def immersed_bodies(self) -> list:
        from simbi.types.bodies import AccretionProperties, BodyCapability, GravitationalProperties, ImmersedBodyConfig

        return [
            ImmersedBodyConfig(
                capability=BodyCapability.ACCRETION | BodyCapability.GRAVITATIONAL,
                mass=0.01,
                radius=0.0,
                position=(0.0, 0.0, 0.0),
                velocity=(0.0, 0.0, 0.0),
                gravitational=GravitationalProperties(softening_length=0.02),
                accretion=AccretionProperties(accretion_radius=0.1),
            )
        ]


class SinkIto2Drift(SinkDrift, Ito2Drift):
    """the ito drift through the accreting sink"""


class RefinedTracedDrift(DiscreteDrift):
    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]


class TracedNmhd(NewtonianOrszagTang):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class TracedRmhd(RmhdOrszagTang):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class TracedImhd(IsothermalOrszagTang):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class Ito3Nmhd(TracedNmhd):
    @computed_field
    @property
    def tracer_scheme(self) -> TracerScheme:
        return TracerScheme.ITO3


class RefinedIsoDrift(IsoDrift):
    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]


class RefinedIto3Drift(Ito3Drift):
    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]


class RefinedRhdDrift(Drift):
    """the drift at relativistic speeds: v_x = 0.5, a cross flow of 0.1"""

    regime: Annotated[Regime, ProblemParam(Regime.RHD, description="relativistic")]
    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]

    def initial_primitive_state(self):
        def gas():
            nx, ny, _ = self.resolution
            for jj in range(ny):
                for ii in range(nx):
                    x, y = (ii + 0.5) / nx, (jj + 0.5) / ny
                    yield (1.0 + 0.3 * math.sin(2.0 * math.pi * y), 0.5, 0.1 * math.sin(2.0 * math.pi * x), 1.0)

        return gas


class NestedDiscreteDrift(DiscreteDrift):
    """the drift under two nested fine boxes: level 1 over root cells 8..24, level 2 over 12..20"""

    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]
    refinement_max_levels: Annotated[int, ProblemParam(3, description="levels")]
    refinement_regions: Annotated[list[list[float]], ProblemParam([[-0.25, 0.25, -0.25, 0.25], [-0.125, 0.125, -0.125, 0.125]], description="boxes")]
    refinement_ratios: Annotated[list[int], ProblemParam([2, 2], description="ratios")]


class NestedIto2Drift(NestedDiscreteDrift, Ito2Drift):
    """the ito drift under the nested boxes"""


class TracedRefinedNmhd(RefinedMhdBlast):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class TracedRefinedNmhdIto2(TracedRefinedNmhd):
    @computed_field
    @property
    def tracer_scheme(self) -> TracerScheme:
        return TracerScheme.ITO2


class TracedRefinedRmhd(RefinedRmhdBlast):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class TracedRefinedImhd(RefinedIsothermalOrszagTang):
    @computed_field
    @property
    def n_tracers(self) -> int:
        return 400


class DiagonalIto3Drift(Ito3Drift):
    """a dense ito-3 population in gas drifting along the diagonal: tracers within a step of the
    corner of two cuts cross both in one migration"""

    @computed_field
    @property
    def n_tracers(self) -> int:
        return 20000

    def initial_primitive_state(self):
        def gas():
            nx, ny, _ = self.resolution
            for jj in range(ny):
                for ii in range(nx):
                    y = (jj + 0.5) / ny
                    yield (1.0 + 0.3 * math.sin(2.0 * math.pi * y), 1.0, 1.0, 1.0)

        return gas


class ExpandingIto3Drift(Ito3Drift):
    """the ito-3 population on a homologous mesh expanding as a(t) = 1 + 2 t + 30 t^2"""

    @computed_field
    @property
    def scale_factor_expressions(self) -> dict:
        t = expr.variable("t", expr.ExprGraph())
        a = 1.0 + 2.0 * t + 30.0 * t * t
        return t._graph.compile([a, a.diff(t)]).serialize_motion()
'''
GROUP = {**GROUP, "ExpandingIto3Drift": "continuous_tracers"}


@pytest.fixture
def variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "variants.py").write_text(VARIANTS + EXTRA)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "variants.py"


def _launch_run(variants: Path, problem: str, out: Path, workers: int, steps: int, cuts: list | None = None, shape: tuple | None = None,
                checkpoint: Path | None = None, inject: str | None = None) -> ph.Launch:
    """`problem` launched on `workers` workers partitioned by `cuts` (else `shape`) on the session's
    backend and placement, with no experimental opt-in; every worker exits zero"""
    script = variants.parent / f"launched_{problem.lower()}.py"
    script.write_text(f"from variants import {problem} as Base\n\n\nclass Launched{problem}(Base):\n    pass\n")
    args = ["--max-steps", str(steps), "--resolution", ",".join(str(r) for r in RESOLUTION), "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    return ph.launch(script, out, workers=workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject))


def _launch(variants: Path, problem: str, out: Path, workers: int, steps: int, cuts: list | None = None, shape: tuple | None = None,
            checkpoint: Path | None = None, inject: str | None = None) -> Path:
    return _launch_run(variants, problem, out, workers, steps, cuts, shape, checkpoint, inject).final


@pytest.mark.parametrize("problem", LAUNCHED)
def test_launched_workers_carry_the_single_grid_tracer_population(tmp_path: Path, variants: Path, problem: str) -> None:
    group = GROUP[problem]
    want = _run(problem, tmp_path / "single", 1, STEPS)
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "two", 2, STEPS, shape=(2, 1)), want, group, f"{problem}: two workers")
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "four", 4, STEPS, shape=(2, 2)), want, group, f"{problem}: a 2x2 launch")
    first = _launch(variants, problem, tmp_path / "first", 2, STEPS // 2, shape=(2, 1))
    if group == "continuous_tracers" and problem in INJECTING:
        # the resume carries the stochastic continuation, not positions alone
        with h5py.File(first, "r") as f:
            g = f[group]
            assert np.any(g["random_counter"][:] > 0), "no tracer drew noise before the checkpoint; the resume arm is vacuous"
            assert float(g.attrs["injection_remainder"]) != 0.0, "the checkpoint carries no injection remainder"
            assert int(g.attrs["next_id"]) > int(g.attrs["n_tracers"]) - 1
    resumed = _launch(variants, problem, tmp_path / "resumed", 3, STEPS, cuts=[[10, 21], []], checkpoint=first)
    assert _iteration(resumed) == STEPS
    ph.disagreement(_assert_same, resumed, want, group, f"{problem}: resumed onto three uneven workers")


MAGNETIZED = {"TracedNmhd": "tracers", "TracedRmhd": "tracers", "TracedImhd": "tracers", "Ito3Nmhd": "continuous_tracers"}


@pytest.mark.parametrize("problem", list(MAGNETIZED))
def test_magnetized_tiles_and_workers_carry_the_single_grid_tracer_population(tmp_path: Path, variants: Path, problem: str) -> None:
    group = MAGNETIZED[problem]
    want = _run(problem, tmp_path / "single", 1, STEPS)
    ph.disagreement(_assert_same, _run(problem, tmp_path / "tiles", 2, STEPS), want, group, f"{problem}: two host tiles")
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "two", 2, STEPS, shape=(2, 1)), want, group, f"{problem}: two workers")
    first = _launch(variants, problem, tmp_path / "first", 2, STEPS // 2, shape=(2, 1))
    resumed = _launch(variants, problem, tmp_path / "resumed", 3, STEPS, cuts=[[10, 21], []], checkpoint=first)
    ph.disagreement(_assert_same, resumed, want, group, f"{problem}: resumed onto three uneven workers")
    # the population moved: the gate compares a population the magnetized transport displaced
    start, end = _population(first, group), _population(want, group)
    assert not np.array_equal(start["owner"], end["owner"]), f"{problem}: no tracer changed cell; the arm is vacuous"


def test_a_troubled_cell_against_a_cut_moves_the_tracers_alike(tmp_path: Path, variants: Path) -> None:
    # the inflow cell beside the cut at y index 10, in the first stage of step 3: its first-order
    # flux changes the mass entering through the inner x face, which the injection books
    inject = "trouble:3:0:0:9"
    clean = _launch(variants, "DiscreteDrift", tmp_path / "clean", 1, STEPS, shape=(1, 1))
    flagged = _launch(variants, "DiscreteDrift", tmp_path / "flagged", 1, STEPS, shape=(1, 1), inject=inject)
    a, b = _population(clean, "tracers"), _population(flagged, "tracers")
    assert any(not np.array_equal(x, b[n]) for n, x in a.items()), "the flag left the population unchanged; the correction arm is vacuous"
    corrected = _launch(variants, "DiscreteDrift", tmp_path / "corrected", 3, STEPS, cuts=[[], [10, 21]], inject=inject)
    ph.disagreement(_assert_same, corrected, flagged, "tracers", "corrected on three")


MIGRATIONS = re.compile(r"SIMBI launch tracers: worker=\d+/\d+ migrations=(\d+) corner_migrations=(\d+)")


def test_ito_tracers_crossing_a_cut_and_a_corner_land_as_on_the_single_grid(tmp_path: Path, variants: Path) -> None:
    want = _run("DiagonalIto3Drift", tmp_path / "single", 1, STEPS)
    done = _launch_run(variants, "DiagonalIto3Drift", tmp_path / "four", 4, STEPS, cuts=[[12], [12]])
    ph.disagreement(_assert_same, done.final, want, "continuous_tracers", "DiagonalIto3Drift: an uneven 2x2 launch")
    # every worker counts the session's moves from the same assembled records
    counts = {(int(m), int(c)) for m, c in MIGRATIONS.findall(done.stderr)}
    assert len(counts) == 1, f"the workers report different migration counts: {counts}"
    moved, corner = counts.pop()
    assert moved > 0, "no ito tracer crossed a cut; the cut arm is vacuous"
    assert corner > 0, f"no single migration crossed both cuts ({moved} crossed one); the corner arm is vacuous"


def test_the_traced_kelvin_helmholtz_example_launches_as_it_runs(tmp_path: Path) -> None:
    from simbi_configs.examples.newtonian.traced_kh import TracedKelvinHelmholtz

    module = TracedKelvinHelmholtz.__module__
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from {module} import TracedKelvinHelmholtz\n"
        "runner.run(TracedKelvinHelmholtz(resolution=(32, 32), tracers=400, checkpoint_interval=1e9, data_directory=sys.argv[1]), compute_mode=sys.argv[2], max_steps=6)\n"
    )
    ph.python(ph.snippet_args(snippet, str(tmp_path / "single"), ph.BACKEND), "traced kelvin-helmholtz on one device")
    want = _final(tmp_path / "single")
    script = str(Path(module.replace(".", "/") + ".py"))
    args = ["--max-steps", "6", "--resolution", "32,32", "--tracers", "400", "--checkpoint-interval", "1e9"]
    got = ph.launch(script, tmp_path / "two", workers=2, shape=(2, 1), args=args, env=ph.environment()).final
    ph.disagreement(_assert_same, got, want, "continuous_tracers", "traced kelvin-helmholtz on two workers")


SINKS = {"SinkDrift": "tracers", "SinkIto2Drift": "continuous_tracers"}


@pytest.mark.parametrize("problem", list(SINKS))
def test_tracers_cross_into_a_sink_on_tiles_and_workers_as_on_the_single_grid(tmp_path: Path, variants: Path, problem: str) -> None:
    group = SINKS[problem]
    want = _run(problem, tmp_path / "single", 1, STEPS)
    with h5py.File(want, "r") as f:
        absorbed = int(np.count_nonzero(f[group]["crossed_sink"][:]))
    assert absorbed > 0, f"{problem}: no tracer crossed into the sink; the arm is vacuous"
    # a tracer the sink absorbed is frozen at its crossing: its position, crossing time and
    # noise counter at the half-way checkpoint hold to the end
    half, end = _population(_run(problem, tmp_path / "half", 1, STEPS // 2), group), _population(want, group)
    frozen = np.nonzero(half["crossed_sink"])[0]
    assert frozen.size > 0, f"{problem}: no tracer was absorbed by the half-way checkpoint; the freeze arm is vacuous"
    at = np.searchsorted(end["id"], half["id"][frozen])
    for name in ["position", "crossing_time"] + (["random_counter"] if group == "continuous_tracers" else []):
        np.testing.assert_array_equal(end[name][at], half[name][frozen], err_msg=f"{problem}: an absorbed tracer's {name} moved")
    ph.disagreement(_assert_same, _run(problem, tmp_path / "tiles", 2, STEPS), want, group, f"{problem}: two host tiles")
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "two", 2, STEPS, shape=(2, 1)), want, group, f"{problem}: two workers")
    first = _launch(variants, problem, tmp_path / "first", 2, STEPS // 2, shape=(2, 1))
    resumed = _launch(variants, problem, tmp_path / "resumed", 3, STEPS, cuts=[[10, 21], []], checkpoint=first)
    ph.disagreement(_assert_same, resumed, want, group, f"{problem}: resumed onto three uneven workers")


@pytest.mark.parametrize(("problem", "group"), [("RefinedDiscreteDrift", "tracers"), ("RefinedIto2Drift", "continuous_tracers")])
def test_launched_refined_workers_carry_the_single_hierarchy_population(tmp_path: Path, variants: Path, problem: str, group: str) -> None:
    want = _run(problem, tmp_path / "single", 1, STEPS)
    with h5py.File(want, "r") as f:
        levels = (f[group]["owner"][:].astype(np.uint64) >> np.uint64(56)).tolist()
        assert {0, 1} <= set(levels), "the records do not span both levels; the comparison is vacuous"
        assert int(f[group].attrs["n_tracers"]) > 400, "no tracer was injected; the spawn arm is vacuous"
    layouts = [
        ("two", 2, {"shape": (2, 1)}),
        ("four", 4, {"shape": (2, 2)}),
        ("three", 3, {"cuts": [[12, 20], []]}),
    ]
    for name, workers, partition in layouts:
        got = _launch(variants, problem, tmp_path / name, workers, STEPS, **partition)
        ph.disagreement(_assert_same, got, want, group, f"{problem} on {name} workers")


# refined populations across regimes, schemes and depths: (group, levels the records span, whether
# the inflow injects, three-worker cuts). the single boxes cover root cells 8..24 of 32; the nested
# level 2 covers 12..20, and the cuts at 10 and 22 leave the first and third workers holding level 1
# without level 2
REFINED_REGIMES = {
    "RefinedIsoDrift": ("tracers", {0, 1}, True, [[12, 20], []]),
    "RefinedRhdDrift": ("tracers", {0, 1}, True, [[12, 20], []]),
    "RefinedIto3Drift": ("continuous_tracers", {0, 1}, True, [[12, 20], []]),
    "NestedDiscreteDrift": ("tracers", {0, 1, 2}, True, [[10, 22], []]),
    "NestedIto2Drift": ("continuous_tracers", {0, 1, 2}, True, [[10, 22], []]),
    "TracedRefinedNmhdIto2": ("continuous_tracers", {0, 1}, False, [[12, 20], []]),
    "TracedRefinedRmhd": ("tracers", {0, 1}, False, [[12, 20], []]),
    "TracedRefinedImhd": ("tracers", {0, 1}, False, [[12, 20], []]),
}


@pytest.mark.parametrize("problem", list(REFINED_REGIMES))
def test_refined_tiles_and_workers_carry_the_single_hierarchy_population_across_regimes(tmp_path: Path, variants: Path, problem: str) -> None:
    group, levels, injects, cuts = REFINED_REGIMES[problem]
    want = _run(problem, tmp_path / "single", 1, STEPS)
    with h5py.File(want, "r") as f:
        spanned = set((f[group]["owner"][:].astype(np.uint64) >> np.uint64(56)).tolist())
        assert levels <= spanned, f"{problem}: the records span levels {sorted(spanned)}, short of {sorted(levels)}; the comparison is vacuous"
        if injects:
            assert int(f[group].attrs["n_tracers"]) > 400, f"{problem}: no tracer was injected; the spawn arm is vacuous"
    ph.disagreement(_assert_same, _run(problem, tmp_path / "tiles2", 2, STEPS), want, group, f"{problem} on two host tiles")
    ph.disagreement(_assert_same, _run(problem, tmp_path / "tiles3", 3, STEPS, extra=f", decompose={cuts!r}"), want, group, f"{problem} on three uneven host tiles")
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "two", 2, STEPS, shape=(2, 1)), want, group, f"{problem} on two workers")
    ph.disagreement(_assert_same, _launch(variants, problem, tmp_path / "three", 3, STEPS, cuts=cuts), want, group, f"{problem} on three uneven workers")


# a rejection forced on worker 1 in the corrector of step 3, after the predictor carried tracers
# across the cuts: every worker restores its own tiles' step-entry populations, so each migrated
# record returns to the tile that held it, and three uneven workers reach the one worker's run
# under the same rejection, tracers included, bit for bit
@pytest.mark.parametrize("problem", ["DiscreteDrift", "Ito3Drift"])
def test_a_rejection_with_tracers_rolls_every_worker_back(tmp_path: Path, variants: Path, problem: str) -> None:
    group = GROUP[problem]
    clean = _launch(variants, problem, tmp_path / "clean", 1, STEPS, shape=(1, 1))
    want = _launch(variants, problem, tmp_path / "one", 1, STEPS, shape=(1, 1), inject="reject:0:3:1")
    a, b = _population(clean, group), _population(want, group)
    assert any(not np.array_equal(x, b[n]) for n, x in a.items()), f"{problem}: the rejection left the population unchanged; the arm is vacuous"
    done = _launch_run(variants, problem, tmp_path / "three", 3, STEPS, cuts=[[10, 21], []], inject="reject:1:3:1")
    counts = {(int(m), int(c)) for m, c in MIGRATIONS.findall(done.stderr)}
    assert counts and all(m > 0 for m, _ in counts), f"{problem}: no tracer crossed a cut; the restore arm is vacuous ({counts})"
    ph.disagreement(_assert_same, done.final, want, group, f"{problem}: three uneven workers under the rejection")


REPLAYED_STEP = 3
REPLAYED_CUTS = [[10, 21], []]


def _owning_worker(path: Path, group: str) -> dict[int, int]:
    """the worker of `REPLAYED_CUTS` that owns each tracer's cell, by id"""
    with h5py.File(path, "r") as f:
        ids, column = f[group]["id"][:], f[group]["owner"][:] % RESOLUTION[0]
    worker = sum((column >= cut).astype(int) for cut in REPLAYED_CUTS[0])
    return dict(zip(ids.tolist(), worker.tolist()))


@pytest.mark.parametrize("problem", ["DiscreteDrift", "Ito3Drift", "ExpandingIto3Drift"])
def test_a_stage_rejected_after_tracers_crossed_a_cut_replays_as_the_capped_run(tmp_path: Path, variants: Path, problem: str) -> None:
    """the launch stops after the step whose corrector worker 1 rejects. the clean launch takes
    the same step from the same state on the same timestep, so the tracers it carries across a
    cut and the tracers it injects in that step are the ones the rejected attempt carried and
    injected ahead of the rollback. the replayed run equals the clean launch capped at the
    accepted timestep in the gas and in every tracer record. the discrete population moves with
    every stage, so the rollback returns each record to the worker that held it; the ito
    populations move at the accepted tail from the face masses the stages fold, and on the
    expanding mesh the replay folds them at the scale factor of the step's entry"""
    group, steps = GROUP[problem], REPLAYED_STEP + 1

    def launch(name: str, workers: int, count: int, inject: str | None) -> ph.Launch:
        layout = {"cuts": REPLAYED_CUTS} if workers == 3 else {"shape": (1, 1)}
        return _launch_run(variants, problem, tmp_path / name, workers, count, inject=inject, **layout)

    entry = launch("entry", 3, REPLAYED_STEP, None)
    clean = launch("clean", 3, steps, None)
    assert clean.reports() == {w: (steps, 0) for w in range(3)}, f"(steps, rejections) per worker {clean.reports()}"
    before, after = _owning_worker(entry.final, group), _owning_worker(clean.final, group)
    crossed = [tracer for tracer, worker in before.items() if after.get(tracer, worker) != worker]
    born = sorted(set(after) - set(before))
    assert crossed, f"{problem}: no tracer changed its owning worker in the step the rejection discards; the restore arm is vacuous"
    assert born, f"{problem}: the step the rejection discards injected no tracer; the id counter arm is vacuous"

    rejected = launch("rejected", 3, steps, f"reject:1:{REPLAYED_STEP}:1")
    assert rejected.reports() == {w: (steps, 1) for w in range(3)}, f"(steps, rejections) per worker {rejected.reports()}: a worker kept out of the rollback"
    with h5py.File(rejected.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{problem}: the rejection left the timestep unreduced; the replay is never exercised"
        ids, counted, next_id = fr[group]["id"][:], int(fr[group].attrs["n_tracers"]), int(fr[group].attrs["next_id"])
    # every tracer once, and the id counter one past the largest id handed out
    assert len(np.unique(ids)) == len(ids) == counted, f"{problem}: {len(ids)} records, {len(np.unique(ids))} ids, {counted} counted"
    assert next_id == int(ids.max()) + 1, f"{problem}: the id counter stands at {next_id} above the largest id {int(ids.max())}"
    a, b = _population(clean.final, group), _population(rejected.final, group)
    assert a.keys() != b.keys() or any(not np.array_equal(x, b[n]) for n, x in a.items()), f"{problem}: the rejection left the population unchanged; the gate is vacuous"

    capped = launch("capped", 1, steps, f"cap:{REPLAYED_STEP}:{int(np.float64(accepted).view(np.uint64))}")
    assert capped.reports() == {0: (steps, 0)}, f"{problem}: the capped control rejected a step"
    ph.disagreement(_assert_same, rejected.final, capped.final, group, f"{problem}: three uneven workers, a rejected stage against the capped clean launch")
    one = launch("one", 1, steps, f"reject:0:{REPLAYED_STEP}:1")
    assert one.reports() == {0: (steps, 1)}, f"(steps, rejections) per worker {one.reports()}"
    ph.disagreement(_assert_same, one.final, capped.final, group, f"{problem}: one worker, a rejected stage against the capped clean launch")

