# =============================================================================
# cellwise.py
#
# an initial state stated as a function of one cell: the cell function takes a
# cell's global index (ii[, jj[, kk]]) on the whole grid and returns that
# cell's primitive row (rho, v.., p). one such function serves every layout:
# - gas_state_from_cells walks the whole grid in the generator order (axis 0
#   fastest) and yields each cell's row, the iterator a single grid consumes
# - rows_of_block evaluates the cells of one index box, the cells a worker
#   owns, in the same order
# both call the cell function with the same global index, so a cell holds the
# same row wherever it is evaluated.
# usage:
#  def initial_primitive_cell(self):
#      return self._cell
#  def initial_primitive_state(self):
#      return gas_state_from_cells(self.resolution, self._cell)
# =============================================================================
from itertools import product
from typing import Callable, Iterator, Sequence

CellFunction = Callable[..., Sequence[float]]


def _indices(lo: Sequence[int], shape: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """the global indices of the box [lo, lo + shape), axis 0 fastest"""
    ranges = [range(start, start + count) for start, count in zip(lo, shape)]
    for reversed_index in product(*reversed(ranges)):
        yield reversed_index[::-1]


def gas_state_from_cells(resolution: Sequence[int], cell: CellFunction) -> Callable[[], Iterator[Sequence[float]]]:
    """the whole grid's gas-state generator function from its cell function"""

    def gas_state() -> Iterator[Sequence[float]]:
        for index in _indices([0] * len(resolution), resolution):
            yield cell(*index)

    return gas_state


def rows_of_block(cell: CellFunction, lo: Sequence[int], shape: Sequence[int]) -> tuple[int, list[float]]:
    """the rows of the cells in the box [lo, lo + shape) of global indices: the row width and
    the rows end to end, axis 0 fastest"""
    flat: list[float] = []
    width = 0
    for index in _indices(lo, shape):
        row = cell(*index)
        if width == 0:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"the cell at {index} has {len(row)} entries where the first cell of its block has {width}")
        flat.extend(float(value) for value in row)
    return width, flat
