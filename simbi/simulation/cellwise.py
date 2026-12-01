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
#
# a magnetic field is stated the same way, as a function of one staggered
# point: the face function takes a component (0, 1, 2) and a global index and
# returns that component there. a component along a grid axis lives on the
# faces across that axis: its index runs over the cells along the other axes
# and over one more point along its own, index ii naming the lower face of
# cell ii. a component out of the grid (the third of a plane) lives at the
# cell centers. values_of_points evaluates one index box of one component, and
# magnetized_state_from_points builds the whole grid's four generators.
# a face two tiles share is evaluated by each at the one global index, so both
# hold one value.
#
# a passive scalar is stated the same way, as a function of one cell returning
# that cell's concentration: scalar_from_cells walks the whole grid and
# values_of_block evaluates one index box.
#
# a state scaled by values reduced over the whole grid (a peak density, a
# smallest plasma beta) is stated as a ReducedState: an ordered list of
# reductions, each the largest or the smallest of a quantity over a box of
# cells given the agreed values of the earlier ones, and the cell and face
# functions under the agreed values. the largest and the smallest of a set are
# the same whatever boxes the set is split into, so one grid, the tiles of one
# process and the workers of a launch agree on the same values, and
# state_from_reductions builds the whole grid's generators from them.
# usage:
#  def initial_primitive_cell(self):
#      return self._cell
#  def initial_primitive_state(self):
#      return gas_state_from_cells(self.resolution, self._cell)
# =============================================================================
from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterator, Optional, Sequence

CellFunction = Callable[..., Sequence[float]]
FaceFunction = Callable[..., float]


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


def scalar_from_cells(resolution: Sequence[int], cell: Callable[..., float]) -> Iterator[float]:
    """the whole grid's values of a scalar stated cell by cell, axis 0 fastest"""
    for index in _indices([0] * len(resolution), resolution):
        yield cell(*index)


def values_of_block(cell: Callable[..., float], lo: Sequence[int], shape: Sequence[int]) -> list[float]:
    """a scalar stated cell by cell at the cells of the box [lo, lo + shape) of global
    indices, axis 0 fastest"""
    return [float(cell(*index)) for index in _indices(lo, shape)]


def staggered_shape(component: int, cells: Sequence[int]) -> list[int]:
    """the points of one magnetic component over a box of `cells` cells per axis: one more
    along the component's own axis where that axis is a grid axis, the cells themselves for
    a component out of the grid"""
    return [count + (axis == component) for axis, count in enumerate(cells)]


def values_of_points(face: FaceFunction, component: int, lo: Sequence[int], shape: Sequence[int]) -> list[float]:
    """one magnetic component at the points of the box [lo, lo + shape) of global indices,
    axis 0 fastest"""
    return [float(face(component, *index)) for index in _indices(lo, shape)]


def magnetized_state_from_points(resolution: Sequence[int], cell: CellFunction, face: FaceFunction):
    """the whole grid's gas-state generator function and its three staggered-field generator
    functions from the cell function and the face function"""
    origin = [0] * len(resolution)

    def component(which: int) -> Callable[[], Iterator[float]]:
        def values() -> Iterator[float]:
            for index in _indices(origin, staggered_shape(which, resolution)):
                yield face(which, *index)

        return values

    return (gas_state_from_cells(resolution, cell), component(0), component(1), component(2))


@dataclass(frozen=True)
class Reduction:
    """one value reduced over the grid: `kind` is "max" or "min", and `local(lo, shape,
    earlier)` is the value over the cells of the box [lo, lo + shape) of global indices given
    the agreed values of the earlier reductions. a box that holds no cell the reduction
    selects returns the value the reduction starts from"""

    kind: str
    local: Callable[[Sequence[int], Sequence[int], Sequence[float]], float]


@dataclass(frozen=True)
class ReducedState:
    """an initial state scaled by reduced values: the reductions in order, and
    `state(values)`, the cell function and the face function (None for a gas alone) under
    the agreed values"""

    stages: Sequence[Reduction]
    state: Callable[[Sequence[float]], tuple[CellFunction, Optional[FaceFunction]]]


def agreed_values(stages: Sequence[Reduction], boxes: Sequence[tuple[Sequence[int], Sequence[int]]]) -> list[float]:
    """each reduction's value over the boxes together, in order"""
    values: list[float] = []
    for stage in stages:
        if stage.kind not in ("max", "min"):
            raise ValueError(f"an initial reduction of kind {stage.kind!r}; the kinds are 'max' and 'min'")
        combine = max if stage.kind == "max" else min
        values.append(combine(float(stage.local(lo, shape, tuple(values))) for lo, shape in boxes))
    return values


def state_from_reductions(resolution: Sequence[int], reduced: ReducedState):
    """the whole grid's generator functions of a reduced state: the reductions run over the
    whole grid as one box, and the gas (and field) generators walk the state under them"""
    cell, face = reduced.state(tuple(agreed_values(reduced.stages, [([0] * len(resolution), list(resolution))])))
    if face is None:
        return gas_state_from_cells(resolution, cell)
    return magnetized_state_from_points(resolution, cell, face)
