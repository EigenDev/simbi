# =============================================================================
# test_tiled_restart_seeding.py
#
# the work in-process tiles do before a checkpoint replaces it: the shipped
# traced kelvin-helmholtz example, a newtonian gas on a uniform 256 x 256
# plane stated by an iterator that draws its noise from one random sequence,
# with 2000 third-order ito tracers seeded in proportion to cell mass and
# labeled by an initial-material cohort.
# - four uneven tiles started fresh walk the iterator's 65,536 rows and its
#   65,536 cohort labels, apportion 2000 tracers over the densities of the rows
#   they hold with zero cells of whole-grid state built beside them, and
#   publish one grid's opening, scheduled and final gas and population
# - their first scheduled checkpoint resumed on three uneven slabs under other
#   cuts takes its gas and its population from the checkpoint: the run reads
#   one row of the gas iterator, for the row contract, and no cohort label,
#   builds no whole-grid state and no tracer, and publishes one grid's next
#   scheduled and final checkpoints: step, clock, gas with its stored halo,
#   and every tracer by id with its noise counter, after tracers drew noise
#   and crossed the new cuts
#
# run: pytest -m simulation simbi/simulation/tests/test_tiled_restart_seeding.py
# =============================================================================
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_field_precision_launch import _clock, _only, _scheduled
from simbi.simulation.tests.test_launch_initial_tracers import END_TIME, GROUP, INTERVAL, NX, NY, TRACERS, _same
from simbi.simulation.tests.test_tiled_tracers import _population

pytestmark = [pytest.mark.simulation, ph.cpu_only, ph.local_only]

# four uneven tiles, 100 and 156 cells along x by 140 and 116 along y
CUTS = [[100], [140]]
# three uneven slabs along x
OTHER_CUTS = [[70, 190], []]
PLAN = re.compile(r"SIMBI plan: driver=(\S+) tiles=(\d+) .* seed=(\S+) rows=(\d+)")
SEEDED = re.compile(r"SIMBI initial tracers: tiles=(\d+) source=(\S+) state_cells_built=(\d+) densities_read=(\d+) cohort_values_read=(\d+) tracers_built=(\d+)")
WALKED = re.compile(r"TRACED python: gas_rows=(\d+) cohort_values=(\d+)")
# the shipped example under the cuts TRACED_CUTS names, counting the rows and labels the
# interpreter yields
TRACED = '''
import atexit
import json
import os
import sys
from typing import Annotated

from simbi import ProblemParam
from simbi_configs.examples.newtonian.traced_kh import TracedKelvinHelmholtz

YIELDED = {"gas": 0, "cohort": 0}
atexit.register(lambda: sys.stderr.write(f"TRACED python: gas_rows={YIELDED['gas']} cohort_values={YIELDED['cohort']}\\n"))


class Traced(TracedKelvinHelmholtz):
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("TRACED_CUTS", "[]")), checkpoint_safe=True, description="tile cuts")]

    def tracer_cohort(self):
        for label in super().tracer_cohort():
            YIELDED["cohort"] += 1
            yield label

    def initial_primitive_state(self):
        rows = super().initial_primitive_state()

        def counted():
            for row in rows():
                YIELDED["gas"] += 1
                yield row

        return counted
'''


def _go(script: Path, out: Path, cuts: list[list[int]] | None, *flags: str) -> str:
    """the script through `simbi run`, on one grid or on the host tiles `cuts` names; what it said"""
    env = ph.environment()
    env.update(SIMBI_EXPLAIN_PLAN="1", RAYON_NUM_THREADS="1")
    tiles = 1
    if cuts is not None:
        tiles = int(np.prod([len(axis) + 1 for axis in cuts]))
        env.update(TRACED_CUTS=json.dumps(cuts), SYMBI_GPU_OVERSUBSCRIBE="1")
        flags = ("--ngpus", str(tiles), *flags)
    command = [sys.executable, "-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"run {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-4000:]}"
    said = done.stdout + done.stderr
    (plan,) = PLAN.findall(said)
    assert (plan[0], int(plan[1])) == ("single-grid" if tiles == 1 else "host-tiles", tiles), f"the run marched as {plan}"
    return said


def _counts(said: str) -> dict[str, object]:
    (plan,) = PLAN.findall(said)
    (walked,) = WALKED.findall(said)
    (seeded,) = SEEDED.findall(said)
    return {
        "rows_read": int(plan[3]),
        "rows_yielded": int(walked[0]),
        "labels_yielded": int(walked[1]),
        "source": seeded[1],
        "state_cells": int(seeded[2]),
        "densities": int(seeded[3]),
        "labels_read": int(seeded[4]),
        "tracers_built": int(seeded[5]),
    }


def _slab(owner: np.ndarray) -> np.ndarray:
    """the slab of the other cuts holding each owning cell, a container address with x running fastest"""
    return np.digitize(owner.astype(np.int64) % NX, OTHER_CUTS[0])


def test_resumed_tiles_take_the_gas_and_the_population_from_the_checkpoint(tmp_path: Path) -> None:
    script = tmp_path / "traced.py"
    script.write_text(TRACED)
    total = NX * NY
    whole = tmp_path / "whole"
    _go(script, whole, None)
    opening, marks, final = _only(whole, "*000_000*.h5"), _scheduled(whole), _only(whole, "*final*.h5")
    assert len(marks) == 2 and 2 < _clock(marks[0])[0] < _clock(marks[1])[0] < _clock(final)[0], f"checkpoints at {[_clock(p) for p in marks]} of {_clock(final)}"

    # four uneven tiles started fresh: the whole grid's rows and labels read once, the densities
    # taken from the rows the tiles hold with zero cells of whole-grid state built beside them
    fresh = tmp_path / "fresh"
    counts = _counts(_go(script, fresh, CUTS))
    assert counts == {"rows_read": total, "rows_yielded": total, "labels_yielded": total, "source": "held-rows", "state_cells": 0, "densities": total, "labels_read": total, "tracers_built": TRACERS}, f"the fresh tiles' seeding {counts}"
    _same(_only(fresh, "*000_000*.h5"), opening, "the opening state of four uneven tiles against one grid")
    handed = _scheduled(fresh)
    assert len(handed) == 2, f"the tiles wrote {[p.name for p in handed]}"
    for got, want in zip(handed, marks):
        _same(got, want, f"the tiles' checkpoint {got.name} against one grid's")
    _same(_only(fresh, "*final*.h5"), final, "four uneven tiles against one grid")

    # the tiles' first scheduled checkpoint resumed on three uneven slabs under other cuts
    kept, ended = _population(handed[0], GROUP), _population(final, GROUP)
    assert len(kept["id"]) == TRACERS and int(kept["random_counter"].min()) > 0, "the checkpoint holds the opening population"
    assert int((ended["random_counter"] > kept["random_counter"]).sum()) == TRACERS, "a tracer drew no noise past the checkpoint"
    crossed = int((_slab(ended["owner"]) != _slab(kept["owner"])).sum())
    assert crossed > 0, "no tracer crossed a cut of the resumed run"
    resumed = tmp_path / "resumed"
    counts = _counts(_go(script, resumed, OTHER_CUTS, "--checkpoint", str(handed[0])))
    # the checkpoint restores the gas and the population: one iterator row, for the row
    # contract, no cohort label, no whole-grid state and no tracer
    assert counts == {"rows_read": 1, "rows_yielded": 1, "labels_yielded": 0, "source": "checkpoint", "state_cells": 0, "densities": 0, "labels_read": 0, "tracers_built": 0}, f"the resumed tiles' seeding {counts}"
    (second,) = _scheduled(resumed)
    _same(second, marks[1], "the resumed tiles' checkpoint against one grid's of the same step")
    _same(_only(resumed, "*final*.h5"), final, "four tiles' checkpoint resumed on three slabs against the uninterrupted grid")
