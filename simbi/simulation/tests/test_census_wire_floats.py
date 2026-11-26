# =============================================================================
# test_census_wire_floats.py
#
# the floats of a registered census cross from the problem script to the run
# with their bits, and an accumulating census continues on its stored bins
# alone. the flat blast registers, on the edges 10^(-2 + 0.2 k) of a density
# axis: a per-step census, an accumulating census, and a census whose value is
# one expression constant.
# - the edges each census stores in the checkpoint are the script's floats bit
#   for bit, and the constant's row is the script's float
# - a run resumed from its checkpoint continues the accumulating row
# - the same checkpoint with one stored edge of the accumulating census moved
#   to the neighboring float is refused on resume by the census, the axis and
#   the edge, with both values, ahead of any output
#
# run: pytest -m simulation simbi/simulation/tests/test_census_wire_floats.py
# =============================================================================

import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.reader.census import read_census
from simbi.simulation.tests import parity_harness as ph

pytestmark = [pytest.mark.simulation, ph.cpu_only]

STEPS = 8
EDGES = [10.0 ** (-2.0 + 0.2 * kk) for kk in range(21)]
# an edge of the family whose decimal a parser without correct rounding reads one float away
CONSTANT = 10.0 ** (-2.0 + 0.2 * 2)
MOVED_EDGE = 3

SCRIPT = '''
import json
import os
from typing import Annotated

import simbi.expression as expr
from simbi import ProblemParam
from simbi_configs.examples.newtonian.refined_blast import RefinedBlast

EDGES = json.loads(os.environ["CENSUS_EDGES"])
CONSTANT = json.loads(os.environ["CENSUS_CONSTANT"])


class WireBlast(RefinedBlast):
    refinement_enabled: Annotated[bool, ProblemParam(False, description="flat")]

    @property
    def census_expressions(self):
        g = expr.ExprGraph()
        axes = [expr.BinAxis("rho", expr.density(g), EDGES)]
        mass = {"mass": expr.density(g) * expr.cell_volume(g)}
        return [
            expr.Census(name="shells", axes=axes, values=mass).serialize(),
            expr.Census(name="swept", axes=axes, values=mass, sample_interval=1.0e-3, accumulate=True).serialize(),
            expr.Census(name="constant", axes=[], values={"c": expr.constant(CONSTANT, g)}, op=expr.ReductionOp.MAX).serialize(),
        ]
'''


def _run(script: Path, out: Path, steps: int, checkpoint: Path | None = None) -> subprocess.CompletedProcess:
    """the blast of `script` on the host in a fresh process, to `steps` accepted steps, from `checkpoint` when given"""
    resume = "" if checkpoint is None else f", checkpoint_file={str(checkpoint)!r}"
    snippet = (
        "import sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        "from simbi.simulation import runner\n"
        f"from {script.stem} import WireBlast\n"
        f"p = WireBlast(data_directory=sys.argv[1], checkpoint_interval=1.0e9{resume})\n"
        f"runner.run(p, compute_mode='cpu', max_steps={steps})\n"
    )
    # json writes each float in python's shortest round-trip form
    env = dict(ph.environment(), CENSUS_EDGES=json.dumps(EDGES), CENSUS_CONSTANT=json.dumps(CONSTANT))
    return subprocess.run([sys.executable, "-c", snippet, str(out)], capture_output=True, text=True, timeout=900, env=env)


def _final(done: subprocess.CompletedProcess, out: Path) -> Path:
    assert done.returncode == 0, f"{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    found = sorted(out.glob("*final*.h5"))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.iterdir())}"
    return found[0]


def _bits(values) -> list[int]:
    return np.asarray(values, dtype=np.float64).view(np.uint64).tolist()


@pytest.fixture(scope="module")
def blast(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("wire")
    script = root / "wire_blast.py"
    script.write_text(SCRIPT)
    whole = _final(_run(script, root / "whole", STEPS), root / "whole")
    first = _final(_run(script, root / "first", STEPS // 2 + 1), root / "first")
    return {"script": script, "whole": whole, "first": first}


def test_the_edges_and_constants_of_a_census_reach_the_run_with_the_scripts_bits(blast) -> None:
    # the premise: the wire carries the floats in a decimal that reads back to them
    assert _bits(json.loads(json.dumps(EDGES))) == _bits(EDGES)
    with h5py.File(blast["whole"], "r") as f:
        for name in ("shells", "swept"):
            stored = f[f"census/{name}/axis0_edges"][()]
            off = [kk for kk, (got, want) in enumerate(zip(_bits(stored), _bits(EDGES))) if got != want]
            assert len(stored) == len(EDGES) and not off, f"census '{name}': edges {off} of {len(EDGES)} are stored with other bits than the script's"
    constant = read_census(str(blast["whole"]), "constant")
    assert len(constant.time) == STEPS
    assert set(_bits(constant.values.ravel())) == set(_bits([CONSTANT])), f"the constant's rows hold {set(constant.values.ravel())}, the script {CONSTANT!r}"
    shells = read_census(str(blast["whole"]), "shells")
    assert (shells.values[-1] > 0).sum() > 1, "the density census fills one bin; the edges cut nothing"


def test_a_resumed_accumulating_census_continues_on_its_stored_edges(blast, tmp_path: Path) -> None:
    resumed = _final(_run(blast["script"], tmp_path / "resumed", STEPS, checkpoint=blast["first"]), tmp_path / "resumed")
    want, head, tail = (read_census(str(p), "swept") for p in (blast["whole"], blast["first"], resumed))
    assert 0 < int(head.n_samples[0]) < int(want.n_samples[0]), f"the first segment folds {head.n_samples[0]} of {want.n_samples[0]} samples"
    for field in ("time", "values", "n_samples", "t_start", "dropped"):
        np.testing.assert_array_equal(getattr(tail, field), getattr(want, field), err_msg=f"the accumulating row's {field} across the restart")


def test_an_accumulating_census_stored_on_other_edges_is_refused_on_resume(blast, tmp_path: Path) -> None:
    moved = tmp_path / "moved.h5"
    shutil.copyfile(blast["first"], moved)
    with h5py.File(moved, "r+") as f:
        edges = f["census/swept/axis0_edges"]
        stored = float(edges[MOVED_EDGE])
        neighbor = float(np.nextafter(stored, np.inf))
        edges[MOVED_EDGE] = neighbor
    assert _bits([neighbor])[0] == _bits([stored])[0] + 1
    out = tmp_path / "refused"
    done = _run(blast["script"], out, STEPS, checkpoint=moved)
    said = " ".join((done.stdout + done.stderr).replace("│", " ").split())
    assert done.returncode != 0, "a resume on other edges than the stored ones ran"
    for part in ("census 'swept'", "axis 'rho'", f"edge {MOVED_EDGE}: stored {neighbor!r}, registered {stored!r}", "continues on the stored bins alone"):
        assert part in said, f"the refusal lacks `{part}`: {said[-1500:]}"
    assert not out.exists() or not list(out.glob("*.h5")), f"the refused resume wrote {sorted(p.name for p in out.glob('*.h5'))}"
