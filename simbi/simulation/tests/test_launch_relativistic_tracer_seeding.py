# =============================================================================
# test_launch_relativistic_tracer_seeding.py
#
# the seeding of the tracer population of a special-relativistic gas on
# launched workers: a shear layer on a uniform 256 x 256 cartesian plane, of
# one rest density everywhere, the layer moving at 0.9 c and the ambient gas at
# -0.1 c, stated by an iterator that draws its noise from one random sequence,
# with 2000 third-order ito tracers labeled by an initial-material cohort.
# the tracers are apportioned by the conserved density, the rest density times
# the lorentz factor: the layer, half the cells, starts with about 0.70 of the
# population where the rest density alone would give it half.
# - three workers of four uneven tiles, two of them on one worker, with the
#   layer and the noise crossing both cuts, each walk the iterator's 65,536
#   rows and labels, build no whole-grid state for the seeding, and construct
#   the tracers of their own tiles alone, 2000 between them
# - every tracer of the opening checkpoint equals one grid's by id: position,
#   owner, cohort, flags, noise counter, weight, id counter and seed; the gas
#   and the population of the scheduled and final checkpoints equal one grid's
#   after every tracer drew noise and tracers crossed the cuts
# - the workers' first scheduled checkpoint resumed on two workers of three
#   slabs under other cuts constructs no tracer and ends on one grid's gas and
#   population
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_relativistic_tracer_seeding.py
# =============================================================================
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _scheduled
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_initial_field_curved import STATE
from simbi.simulation.tests.test_launch_initial_tracers import CUTS, GROUP, MIGRATIONS, NX, NY, OTHER_CUTS, OWNED, OWNER, SEEDED, TRACERS, WALKED, _same, _seeded_by_conserved_density, _worker_of
from simbi.simulation.tests.test_tiled_tracers import _population

pytestmark = [pytest.mark.simulation, ph.cpu_only]

FAST, SLOW = 0.9, -0.1
# about thirty steps, with scheduled checkpoints near steps 12 and 24
END_TIME, INTERVAL = "0.012", "0.005"
# the shear layer at relativistic speeds under one rest density, counting the rows and labels
# each worker's interpreter yields
TRACED = '''
import atexit
import sys
from typing import Annotated

import numpy as np

from simbi import ProblemParam
from simbi.types import Regime
from simbi_configs.examples.newtonian.traced_kh import PEEK_TO_PEEK, SEED, TracedKelvinHelmholtz

YIELDED = {"gas": 0, "cohort": 0}


def _report():
    if "--worker" in sys.argv:
        worker = sys.argv[sys.argv.index("--worker") + 1]
        sys.stderr.write(f"TRACED python: worker={worker} gas_rows={YIELDED['gas']} cohort_values={YIELDED['cohort']}\\n")


atexit.register(_report)


class Traced(TracedKelvinHelmholtz):
    regime: Annotated[Regime, ProblemParam(Regime.RHD, description="special-relativistic gas")]
    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]

    def tracer_cohort(self):
        for label in super().tracer_cohort():
            YIELDED["cohort"] += 1
            yield label

    def initial_primitive_state(self):
        def gas():
            rng = np.random.default_rng(SEED)
            nx, ny = self.resolution
            ymin, ymax = self.bounds[1]
            dy = (ymax - ymin) / ny
            for jj in range(ny):
                y = ymin + (jj + 0.5) * dy
                for _ii in range(nx):
                    vx_noise = PEEK_TO_PEEK * np.sin(2 * np.pi * rng.normal())
                    vy_noise = PEEK_TO_PEEK * np.sin(2 * np.pi * rng.normal())
                    YIELDED["gas"] += 1
                    yield (1.0, (FAST if self._in_layer(y) else SLOW) + vx_noise, vy_noise, 2.5)

        return gas
'''.replace("FAST", str(FAST)).replace("SLOW", str(SLOW))


def _go(kind: str, script: Path, out: Path, *flags: str) -> subprocess.CompletedProcess:
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    command = [sys.executable, "-m", "simbi.cli", kind, str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{kind} {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    return done


def test_three_workers_seed_a_relativistic_gas_by_its_conserved_density(tmp_path: Path) -> None:
    script = tmp_path / "traced.py"
    script.write_text(TRACED)
    whole = tmp_path / "whole"
    _go("run", script, whole)
    opening, marks, final = _only(whole, "*000_000*.h5"), _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"
    seeded, ended = _population(opening, GROUP), _population(final, GROUP)
    assert seeded["id"].tolist() == list(range(TRACERS)) and int(seeded["attr/next_id"]) == TRACERS, "one grid seeds another population"
    assert not np.array_equal(ended["position"], seeded["position"]) and int(ended["random_counter"].min()) > 0, "the tracers of one grid stood still or drew no noise"

    # the layer holds half the cells under one rest density: the lorentz factor alone carries
    # its share of the population away from the half the rest density would give it
    lorentz = [1.0 / math.sqrt(1.0 - speed * speed) for speed in (FAST, SLOW)]
    by_conserved = lorentz[0] / sum(lorentz)
    in_layer = float((seeded["cohort"] == 1).mean())
    assert by_conserved - 0.5 > 0.15, f"the conserved density gives the layer {by_conserved} of the population"
    assert abs(in_layer - by_conserved) < 0.01, f"the layer starts with {in_layer} of the population where its conserved density is {by_conserved} of the whole and its rest density half"
    _seeded_by_conserved_density(opening, seeded["owner"], (NX, NY), "the shear layer")

    # the tracers one grid seeds in each worker's tiles
    share = np.bincount(_worker_of(seeded["owner"].astype(np.int64)), minlength=3)
    assert share.sum() == TRACERS and share.min() > 0, f"one grid seeds {share.tolist()} tracers in the three workers' tiles"

    layout = ph.write_layout(tmp_path / "three.toml", 3, cuts=CUTS, owner=OWNER)
    done = _go("launch", script, tmp_path / "launched", "--layout", str(layout))
    said = done.stdout + done.stderr
    total = NX * NY
    rows = {int(worker): (source, int(evaluated), int(owned)) for worker, source, evaluated, _retained, owned, _total, _reason in STATE.findall(said)}
    assert rows == {worker: ("whole-grid-iterator", total, cells) for worker, cells in OWNED.items()}, f"the workers' gas rows {rows}\n{done.stderr[-2000:]}"
    walked = {int(worker): (int(gas), int(cohort)) for worker, gas, cohort in WALKED.findall(said)}
    assert walked == {worker: (total, total) for worker in OWNED}, f"the workers' interpreters yielded {walked}"
    # the seeding builds no whole-grid state and constructs each worker's own tracers alone
    reports = {int(worker): (source, *(int(count) for count in counts)) for worker, source, *counts in SEEDED.findall(said)}
    assert reports == {worker: ("held-rows", 0, total, total, int(share[worker]), int(share[worker])) for worker in OWNED}, f"the workers' tracer seeding {reports} against one grid's shares {share.tolist()}"
    launched = tmp_path / "launched"
    _same(_only(launched, "*000_000*.h5"), opening, "the opening state of three workers against one grid")
    handed = _scheduled(launched)
    assert len(handed) == 2, f"the workers wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the workers' checkpoint {got.name} against one grid's")
    _same(_only(launched, "*final*.h5"), final, "three workers of four uneven tiles against one grid")
    moved = {int(count) for count in MIGRATIONS.findall(said)}
    assert len(moved) == 1 and moved.pop() > 0, "no tracer crossed a cut; the workers never exchanged one"

    # the workers' first scheduled checkpoint resumed on two workers of three slabs under other cuts
    other = ph.write_layout(tmp_path / "two.toml", 2, cuts=OTHER_CUTS, owner=[0, 1, 0])
    kept = _population(handed[0], GROUP)
    assert int(kept["random_counter"].min()) > 0 and not np.array_equal(kept["position"], seeded["position"]), "the checkpoint holds the opening population"
    assert int((ended["random_counter"] > kept["random_counter"]).sum()) == TRACERS, "a tracer drew no noise past the checkpoint"
    again = _go("launch", script, tmp_path / "resumed", "--layout", str(other), "--checkpoint", str(handed[0]))
    said = again.stdout + again.stderr
    reports = {int(worker): (source, *(int(count) for count in counts)) for worker, source, *counts in SEEDED.findall(said)}
    assert reports == {worker: ("checkpoint", 0, 0, 0, 0, 0) for worker in range(2)}, f"the resumed workers' tracer seeding {reports}"
    moved = {int(count) for count in MIGRATIONS.findall(said)}
    assert len(moved) == 1 and moved.pop() > 0, "no tracer crossed a cut of the resumed run"
    resumed = tmp_path / "resumed"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed workers' checkpoint against one grid's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "the workers' checkpoint resumed on two workers under other cuts against one grid")
