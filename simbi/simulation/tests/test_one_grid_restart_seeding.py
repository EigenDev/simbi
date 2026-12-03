# =============================================================================
# test_one_grid_restart_seeding.py
#
# the work one grid does before a checkpoint replaces it: the shipped traced
# kelvin-helmholtz example through `simbi run`, a newtonian gas on a uniform
# 256 x 256 plane stated by an iterator that draws its noise from one random
# sequence, with 2000 third-order ito tracers seeded in proportion to cell
# mass and labeled by an initial-material cohort.
# - started fresh, the grid walks the iterator's 65,536 rows and its 65,536
#   cohort labels, reads every cell's density for the apportionment and builds
#   2000 tracers with ids 0..1999 and both cohorts
# - resumed from its first scheduled checkpoint, the grid takes its gas and
#   its population from the checkpoint: the run reads one row of the gas
#   iterator, for the row contract, and no cohort label, reads no density and
#   builds no tracer, and publishes the uninterrupted run's next scheduled and
#   final checkpoints: step, clock, gas with its stored halo, and every tracer
#   by id with its position, cohort, weight and noise counter, the run seed
#   and the next id, after every tracer drew noise past the checkpoint
# - resumed from a checkpoint of the same gas without tracers, the run is
#   refused by name before any output
#
# run: pytest -m simulation simbi/simulation/tests/test_one_grid_restart_seeding.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _scheduled
from simbi.simulation.tests.test_launch_initial_tracers import END_TIME, GROUP, INTERVAL, NX, NY, TRACERS, _same
from simbi.simulation.tests.test_tiled_restart_seeding import TRACED, _counts, _go
from simbi.simulation.tests.test_tiled_tracers import _population

pytestmark = [pytest.mark.simulation, ph.cpu_only, ph.local_only]

# the same gas with no tracer and no cohort
UNTRACED = '''
from typing import Annotated

from simbi import ProblemParam
from simbi_configs.examples.newtonian.traced_kh import TracedKelvinHelmholtz


class Untraced(TracedKelvinHelmholtz):
    tracers: Annotated[int, ProblemParam(0, checkpoint_safe=True, description="tracer count")]

    def tracer_cohort(self):
        return None
'''


def test_a_resumed_grid_takes_the_gas_and_the_population_from_the_checkpoint(tmp_path: Path) -> None:
    script = tmp_path / "traced.py"
    script.write_text(TRACED)
    total = NX * NY

    # the fresh start: the whole grid's rows, labels and seeding, once
    whole = tmp_path / "whole"
    counts = _counts(_go(script, whole, None))
    assert counts == {"rows_read": total, "rows_yielded": total, "labels_yielded": total, "source": "whole-grid-state", "state_cells": total, "densities": total, "labels_read": total, "tracers_built": TRACERS}, f"the fresh grid's seeding {counts}"
    opening, marks, final = _only(whole, "*000_000*.h5"), _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"
    seeded = _population(opening, GROUP)
    assert seeded["id"].tolist() == list(range(TRACERS)) and int(seeded["attr/next_id"]) == TRACERS, "the fresh grid seeds another population"
    assert set(seeded["cohort"].tolist()) == {0, 1}, f"the opening population carries the cohorts {set(seeded['cohort'].tolist())}"

    # the first scheduled checkpoint resumed on one grid
    kept, ended = _population(marks[0], GROUP), _population(final, GROUP)
    assert len(kept["id"]) == TRACERS and int(kept["random_counter"].min()) > 0, "the checkpoint holds the opening population"
    assert int((ended["random_counter"] > kept["random_counter"]).sum()) == TRACERS, "a tracer drew no noise past the checkpoint"
    resumed = tmp_path / "resumed"
    counts = _counts(_go(script, resumed, None, "--checkpoint", str(marks[0])))
    # the checkpoint restores the gas and the population: one iterator row, for the row
    # contract, no cohort label, no density read for an apportionment and no tracer
    assert counts == {"rows_read": 1, "rows_yielded": 1, "labels_yielded": 0, "source": "checkpoint", "state_cells": 0, "densities": 0, "labels_read": 0, "tracers_built": 0}, f"the resumed grid's seeding {counts}"
    (second,) = _scheduled(resumed)
    assert _clock(second) == _clock(marks[1]) and _clock(_only(resumed, "*final*.h5")) == _clock(final), "the resumed run's checkpoints stand at other steps or clocks"
    _same(second, marks[1], "the resumed grid's checkpoint against the uninterrupted run's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "the resumed grid against the uninterrupted run")
    drawn = _population(_only(resumed, "*final*.h5"), GROUP)
    assert int((drawn["random_counter"] > kept["random_counter"]).sum()) == TRACERS, "a tracer of the resumed run drew no noise"


def test_a_traced_grid_resumed_from_a_checkpoint_without_tracers_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "traced.py"
    script.write_text(TRACED)
    untraced = tmp_path / "untraced.py"
    untraced.write_text(UNTRACED)
    bare = tmp_path / "bare"
    _go(untraced, bare, None)
    mark = _scheduled(bare)[0]
    with h5py.File(mark, "r") as f:
        assert GROUP not in f and "tracers" not in f, "the untraced run wrote a population"
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    out = tmp_path / "refused"
    command = [sys.executable, "-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, "--checkpoint", str(mark)]
    refused = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    said = " ".join((refused.stdout + refused.stderr).split())
    assert refused.returncode != 0, "the traced run resumed a checkpoint without its population"
    assert "records no tracer population" in said and "a resumed run continues the population its checkpoint carries" in said, said[-2000:]
    assert not list(out.glob("*.h5")), "output was written before the refusal"
