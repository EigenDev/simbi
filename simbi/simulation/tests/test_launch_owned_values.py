# =============================================================================
# test_launch_owned_values.py
#
# the gas and the field a launched worker seeds from the rows and the points of
# its own tiles, against the config's formulas evaluated here at each cell
# center and each face. the orszag-tang vortex, newtonian and relativistic, on
# four workers under uneven cuts, where two workers hold two tiles each, of
# unequal sides and sizes, with another worker's tile numbered between them:
# - the opening checkpoint stores the field stated at every face bit for bit,
#   with its sign, and at every cell the mean of the cell's two faces
# - it stores the density, the pressure and the velocities stated at every cell
#   center, each velocity with its sign, to the roundoff of the conversion to
#   the conserved state and back
# - the tiles of each worker that holds two carry both signs of both velocities
#   and of both face components, and every one of them varies from cell to
#   cell, so a value read at another tile's place or another cell's holds
#   another number
# the expected arrays are filled here point by point from the config's cell
# function and face function, each called with the point's own indices.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_owned_values.py
# =============================================================================
import importlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests import test_launch_initial_field as launched
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = [pytest.mark.simulation, ph.cpu_only]

NX, NY = launched.RESOLUTION
# three tiles along x and two along y, numbered with y running fastest: workers 2 and 0 hold
# tiles 0 and 3 and tiles 1 and 5
CUTS, OWNER = [[9, 30], [13]], [2, 0, 3, 2, 1, 0]
EDGES = ([0, *CUTS[0], NX], [0, *CUTS[1], NY])
# the largest departure of a stored primitive from the stated one, in units of the largest stated
# magnitude of the quantity. a checkpoint stores the primitives recovered from the conserved
# state. measured on this launch: 6.3e-16 in the pressure and 1.1e-16 in the velocities of the
# newtonian gas, whose recovery is algebraic, and 3.3e-12 in the relativistic one, whose
# recovery iterates. a row of another cell differs by the vortex's change from cell to cell,
# 1e-2 of its amplitude or more away from its turning points
RECOVERED = {"nmhd": 1e-14, "rmhd": 1e-10}


def _tile(number: int) -> tuple[slice, slice]:
    """the rows and the columns of a tile's cells in a stored (y, x) array"""
    tx, ty = number // 2, number % 2
    return slice(EDGES[1][ty], EDGES[1][ty + 1]), slice(EDGES[0][tx], EDGES[0][tx + 1])


def _stated(regime: str) -> dict[str, np.ndarray]:
    """the vortex at every cell center and every face of the whole grid, laid out as a
    checkpoint stores it, (y, x): the config's cell function and face function called with each
    point's own indices"""
    module, name, _, _ = launched.VORTEX[regime]
    problem = getattr(importlib.import_module(module), name)(resolution=(NX, NY, 1))
    cells = np.array([[problem.cell_state(ii, jj) for ii in range(NX)] for jj in range(NY)])
    return {
        "rho": cells[..., 0],
        "v1": cells[..., 1],
        "v2": cells[..., 2],
        "v3": cells[..., 3],
        "pre": cells[..., 4],
        "B1": np.array([[problem.face_field(0, ii, jj) for ii in range(NX + 1)] for jj in range(NY)]),
        "B2": np.array([[problem.face_field(1, ii, jj) for ii in range(NX)] for jj in range(NY + 1)]),
    }


def _stored(path: Path) -> dict[str, np.ndarray]:
    """the primitives over the grid's own cells and the two face arrays of a checkpoint"""
    with h5py.File(path, "r") as fh:
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        inner = (slice(halo, -halo), slice(halo, -halo))
        hydro = fh["level_0/partition_0/hydro"]
        out = {name: np.asarray(hydro["primitives"][name][()])[inner] for name in hydro["primitives"]}
        out.update({name: np.asarray(hydro["magnetic"][name]["data"][()]) for name in ("B1", "B2")})
    assert out["rho"].shape == (NY, NX), f"the stored density covers {out['rho'].shape}"
    return out


@pytest.mark.parametrize("regime", launched.REGIMES)
def test_workers_holding_two_tiles_store_the_stated_gas_and_field_at_every_cell_and_face(tmp_path: Path, regime: str) -> None:
    stated = _stated(regime)
    # the workers that hold two tiles: unequal sides, unequal sizes, another worker's tile between
    pairs = {worker: [number for number in range(6) if OWNER[number] == worker] for worker in (2, 0)}
    assert pairs == {2: [0, 3], 0: [1, 5]}
    for worker, held in pairs.items():
        shapes = [stated["rho"][_tile(number)].shape for number in held]
        assert shapes[0] != shapes[1] and all(rows != columns for rows, columns in shapes), f"worker {worker} holds tiles of {shapes}"
        for name in ("v1", "v2", "B1", "B2"):
            # a face array reaches one point past the cells along its own axis; the tile's cells index its low faces
            values = np.concatenate([stated[name][_tile(number)].ravel() for number in held])
            assert values.min() < 0.0 < values.max(), f"worker {worker}'s tiles hold one sign of {name}"
    # each quantity along the axis it varies on: 33 to 38 distinct values over the 36 rows or the
    # 44 columns in both regimes
    for name, axis in (("v1", 0), ("v2", 1), ("B1", 0), ("B2", 1)):
        line = np.take(stated[name], 0, axis=1 - axis)
        assert 4 * len(np.unique(line)) > 3 * len(line), f"{name} takes {len(np.unique(line))} values over {len(line)} points along its axis"

    run, state, field = launched._launched(launched._script(regime), tmp_path / "four", 1, 4, cuts=CUTS, owner=OWNER)
    rows, _ = launched._owned(run, state, field)
    assert rows == {2: 9 * 13 + 21 * 23, 0: 9 * 23 + 14 * 23, 3: 21 * 13, 1: 14 * 13}, f"the owner map gives {rows}"
    stored = _stored(launched._files(tmp_path / "four")[0])

    for name in ("B1", "B2"):
        np.testing.assert_array_equal(stored[name], stated[name], err_msg=f"{regime}: the {name} faces against the face function")
    np.testing.assert_array_equal(stored["b1"], 0.5 * (stated["B1"][:, :-1] + stated["B1"][:, 1:]), err_msg=f"{regime}: b1 against the mean of each cell's x faces")
    np.testing.assert_array_equal(stored["b2"], 0.5 * (stated["B2"][:-1, :] + stated["B2"][1:, :]), err_msg=f"{regime}: b2 against the mean of each cell's y faces")
    for name in ("rho", "pre", "v1", "v2"):
        scale = np.abs(stated[name]).max()
        gap = np.abs(stored[name] - stated[name]).max() / scale
        assert gap < RECOVERED[regime], f"{regime}: {name} departs from the cell function by {gap:.3e} of {scale:.3e}"
    np.testing.assert_array_equal(stored["v3"], stated["v3"], err_msg=f"{regime}: v3 against the cell function")
