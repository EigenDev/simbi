# =============================================================================
# test_restart_reads.py
#
# what the frontend reads of a checkpoint when a run resumes from it. the merge
# of the configuration with the checkpoint needs the file's metadata and the
# cell counts of its base level; the backend loads the fields, each worker of
# a launch the block of its own tiles.
# - the merge reads no value of a field dataset, where the reader of a whole
#   checkpoint reads at least one value per cell of the same file
# - the metadata and the cell counts it returns equal those the reader of the
#   whole checkpoint returns
#
# run: pytest -m simulation simbi/simulation/tests/test_restart_reads.py
# =============================================================================
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.reader import read_simulation
from simbi.simulation import runner
from simbi.simulation.checkpoint import load_checkpoint_metadata, merge_with_checkpoint
from simbi_configs.examples.newtonian.kh import KelvinHelmholtz

pytestmark = pytest.mark.simulation

CELLS = (48, 32)


class FieldReads:
    """the bytes read through h5py from datasets of at least one value per cell"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bytes = 0
        getitem, direct = h5py.Dataset.__getitem__, h5py.Dataset.read_direct
        fields = self

        def counted_getitem(dataset, args, *more, **kw):
            value = getitem(dataset, args, *more, **kw)
            if dataset.size >= CELLS[0] * CELLS[1]:
                fields.bytes += np.asarray(value).nbytes
            return value

        def counted_direct(dataset, dest, source_sel=None, dest_sel=None):
            if dataset.size >= CELLS[0] * CELLS[1]:
                fields.bytes += dest.nbytes
            return direct(dataset, dest, source_sel, dest_sel)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", counted_getitem)
        monkeypatch.setattr(h5py.Dataset, "read_direct", counted_direct)


def test_the_restart_merge_reads_the_metadata_and_leaves_the_fields_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem = KelvinHelmholtz(resolution=CELLS, data_directory=tmp_path)
    runner.run(problem, compute_mode="cpu", max_steps=3)
    (final,) = sorted(tmp_path.glob("*final*.h5"))
    reads = FieldReads(monkeypatch)
    # the counter sees the reader of a whole checkpoint take every cell of a field
    whole = read_simulation(str(final), unpad=False)
    assert reads.bytes >= 8 * CELLS[0] * CELLS[1], f"premise: the whole-checkpoint reader read {reads.bytes} field bytes"
    reads.bytes = 0
    metadata, shape = load_checkpoint_metadata(final)
    merged = merge_with_checkpoint(KelvinHelmholtz(resolution=CELLS, data_directory=tmp_path), final)
    assert reads.bytes == 0, f"the restart merge read {reads.bytes} bytes of field datasets"
    assert metadata == whole.metadata and tuple(shape) == tuple(whole.mesh.shape)
    assert tuple(merged.resolution[:2]) == CELLS and merged.start_time == float(whole.metadata.time) > 0.0
