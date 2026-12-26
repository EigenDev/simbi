"""
Pure functions for robust data slicing and transformation.

This implementation assumes a "logical" coordinate system (x1, x2, x3)
and maps it to a "data" array index system (axis 0, 1, 2).
"""

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Sequence

import numpy as np

from simbi.reader.adapter import SimData

from ..config import VisualizationConfig
from ..figure import Figure
from ..types import Array, CoordSystem, FieldData, PolygonData
from .panels import group_by_field, is_sectorable, place_in_sector

# maps logical axis names (user-facing) to the data's array index.
# this example assumes data is stored (nz, ny, nx) or (x3, x2, x1).
AXIS_MAP = {"x1": 2, "x2": 1, "x3": 0}
INV_AXIS_MAP = {v: k for k, v in AXIS_MAP.items()}

# -----------------------------
FIELD_ALIASES = {
    # "Sigma": "rho",
    "b1": "b1_mean",
    "b2": "b2_mean",
    "b3": "b3_mean",
    "mdot": "accretion_rate",
    "maccr": "accreted_mass",
}


@dataclass
class SlicePlan:
    """A complete, explicit plan for slicing and reordering data."""

    # the tuple to index the NumPy array, e.g., (5, slice(None), slice(None))
    index_tuple: tuple

    # the *original* indices of the domain arrays to keep,
    # already in the new logical order (e.g., [2, 1] for [x1_arr, x2_arr])
    final_domain_indices: list[int]

    # the transpose order to apply to the data *after* slicing
    # e.g., (1, 0) to turn (ny, nx) -> (nx, ny)
    transpose_order: tuple[int, ...]

    # the logical names of the final axes, e.g., ["x1", "x2"]
    final_axis_names: list[str]


def find_slice_index(coord_array: Array, position: float) -> int:
    """Find the index closest to the specified position in a coordinate array.

    the coordinate array may be the VERTEX array (n+1 entries for n cells): a
    position at or past the upper edge argmins to index n, which overflows the
    n-cell values array. clamp to the last CELL index, and refuse a position
    outside the domain with a message naming the bounds."""
    lo, hi = float(coord_array[0]), float(coord_array[-1])
    if not (min(lo, hi) <= position <= max(lo, hi)):
        raise ValueError(
            f"slice position {position} is outside the domain [{lo:g}, {hi:g}] "
            "— check the --slice value"
        )
    idx = int(np.abs(coord_array - position).argmin())
    # a vertex array has one more entry than the cell-value axis it indexes.
    return min(idx, len(coord_array) - 2) if len(coord_array) >= 2 else 0


def plan_slice(
    domain: Sequence[Array] | Array, slice_spec: Optional[dict[str, float]]
) -> SlicePlan:
    """
    Creates a comprehensive slice plan from a simple specification.

    Args:
        domain: The *full* list of coordinate arrays, in the same
                order as the data dimensions (e.g., [x3_arr, x2_arr, x1_arr]).
        slice_spec: A dict of {axis_name: position}, e.g., {"x3": 0.0, "x2": 0.1}.
                    If None or empty, a pass-through plan is created.
    """
    ndim = len(domain)

    if not slice_spec:
        # pass-through plan (e.g., full 3D)
        logical_names = [INV_AXIS_MAP.get(i, f"dim_{i}") for i in range(ndim)]
        return SlicePlan(
            index_tuple=tuple(slice(None) for _ in range(ndim)),
            final_domain_indices=list(range(ndim)),
            transpose_order=tuple(range(ndim)),
            final_axis_names=logical_names,
        )

    # slicing plan
    index_tuple_list: list[Any] = [slice(None)] * ndim
    sliced_axes_indices = set()

    # build the index tuple
    for axis_name, position in slice_spec.items():
        if axis_name not in AXIS_MAP:
            raise KeyError(f"Invalid axis name '{axis_name}' in slice config.")

        axis_index = AXIS_MAP[axis_name]

        if axis_index >= ndim:
            raise IndexError(
                f"Axis {axis_name} (index {axis_index}) out of bounds "
                f"for {ndim}D data."
            )

        coord_array = domain[axis_index]
        slice_index = find_slice_index(coord_array, position)

        index_tuple_list[axis_index] = slice_index
        sliced_axes_indices.add(axis_index)

    # the surviving axes in data-axis order (ascending index). `sliced_values` keeps its
    # axes in this order, and the domain holds the same order, which makes domain[k] the
    # coordinate array of values axis k -- the plotter reads domain[0] as the
    # outer/slower axis (vertical) and domain[1] as the inner/faster (horizontal),
    # matching the unsliced/native path. reordering the domain into logical (x1,x2,x3)
    # order travels with a matching value transpose; on its own it transposes a
    # non-square slice, leaving the domain claiming (x1,x2) while the values stay
    # (x2,x1), so the coordinate lengths disagree with the value grid.
    remaining_indices = sorted(set(range(ndim)) - sliced_axes_indices)
    final_domain_indices = remaining_indices
    transpose_order = tuple(range(len(remaining_indices)))
    # axis labels, by contrast, are the logical names in forward (x1,x2,x3) order: the
    # labeler pairs axis_names[0] with the horizontal axis, which is domain[1] = the
    # inner axis = the lowest-numbered surviving logical axis. this mirrors the native
    # convention (domain reversed, names forward), so a slice labels like an unsliced plot.
    final_axis_names = sorted(INV_AXIS_MAP[i] for i in remaining_indices)
    return SlicePlan(
        index_tuple=tuple(index_tuple_list),
        final_domain_indices=final_domain_indices,
        transpose_order=transpose_order,
        final_axis_names=final_axis_names,
    )


def execute_slice(
    values: Array, domain: Sequence[Array] | Array, plan: SlicePlan
) -> tuple[Array, Sequence[Array]]:
    """Executes a pre-computed slice plan."""

    sliced_values = values[plan.index_tuple]

    # reorder (transpose) the data to match logical order
    # for a 1D slice, sliced_values is (e.g.,) 100-long,
    # transpose_order is (0,), so this does nothing, which is correct.
    transposed_values = sliced_values.transpose(plan.transpose_order)

    # reorder the domain to match
    new_domain = [domain[i] for i in plan.final_domain_indices]

    return transposed_values, new_domain


def prepare_field_level(
    data: SimData,
    field_name: str,
    level: int,
    effective_dim: int,
    crop_to_owned: bool = False,
) -> FieldData:
    """
    Prepares a single FieldData object for a specific level.
    Automatically squeezes singleton dimensions for quasi-1D/2D data.

    If crop_to_owned=True and level > 0, returns only the refined region
    with appropriate coordinate bounds.
    """
    values = data.get_field(field_name, level, crop_to_owned=crop_to_owned)
    mesh = data.level_mesh(level, crop_to_owned=crop_to_owned)

    # detect if field is face-centered by comparing shape to mesh
    # mesh shape is (nz, ny, nx) in storage order
    mesh_shape = mesh.shape
    is_face_centered = any(
        values.shape[i] == mesh_shape[i] + 1 for i in range(values.ndim)
    )

    if is_face_centered:
        # average face-centered field to cell centers
        # determine which axis is staggered
        for axis in range(values.ndim):
            if values.shape[axis] == mesh_shape[axis] + 1:
                # average along this axis
                slices_left = [slice(None)] * values.ndim
                slices_right = [slice(None)] * values.ndim
                slices_left[axis] = slice(None, -1)
                slices_right[axis] = slice(1, None)
                values = 0.5 * (
                    values[tuple(slices_left)] + values[tuple(slices_right)]
                )
                break

    # get the domain, in data-storage order (e.g., nz, ny, nx)
    # if crop_to_owned=True, mesh already has cropped coordinates
    # use vertices (edges) for the domain
    # polygon plots need edges; other plots will extract centers if needed
    full_domain = [getattr(mesh, f"x{i}v") for i in range(values.ndim, 0, -1)]

    assert values.ndim == len(full_domain), (
        f"Data dim ({values.ndim}) mismatch with domain dim ({len(full_domain)})"
    )

    # squeeze singleton dimensions for quasi-1D/2D cases
    # keep only dimensions where size > 1
    non_singleton_axes = [i for i in range(values.ndim) if values.shape[i] > 1]

    if len(non_singleton_axes) != values.ndim:
        # squeeze the values
        values = values.squeeze()

        # keep only non-singleton domain axes
        full_domain = [full_domain[i] for i in non_singleton_axes]

    name = f"{field_name}_L{level}" if level > 0 else field_name

    # if effective dim is less than current dim, further squeeze
    # the axis map matters here: a 3D problem with symmetry reduces to a
    # quasi-2D or quasi-1D dataset, so the axis names are selected accordingly.
    axis_names = [INV_AXIS_MAP[i] for i in non_singleton_axes]
    if effective_dim == 1:
        axis_names = ["x1"]
    if effective_dim == 2:
        axis_names = ["x1", "x2"]

    # extract spacing types for non-singleton axes
    mesh_spacing_types = mesh.spacing_types
    spacing_types = [mesh_spacing_types[i] for i in non_singleton_axes]

    # return dimensionally-reduced data for quasi-1D/2D
    return FieldData(
        name=name,
        values=values,
        domain=list(full_domain),
        spacing_types=spacing_types,
        axis_names=axis_names,
        coord_system=CoordSystem(data.metadata.coord_system),
        time=data.metadata.time,
    )


def prepare_figure(
    config: VisualizationConfig,
    nfiles: int = 1,
    projection: Literal["polar", "cartesian"] | None = None,
    nlvls: int = 1,
    coord_system: CoordSystem = CoordSystem.CARTESIAN,
    formatter: Optional[object] = None,
    overlay_mode: bool = False,
) -> Figure:
    """Create and prepare a figure based on configuration.

    Accepts an optional `formatter` argument which will be forwarded to the
    Figure constructor. This allows callers (and tests) to inject a custom
    formatter instance or policy.
    """
    import matplotlib.pyplot as plt

    # pass optional formatter into the Figure so it can control layout policy
    figure = Figure(config, formatter=formatter)

    figure.theme_rc = config.theme.rc_params(
        nfiles=nfiles,
        nfields=len(config.plot.fields) * nlvls,
        overlay_mode=overlay_mode,
    )

    if config.theme.font_serif:
        # backends resolve the serif family when a canvas is drawn or exported.
        plt.rcParams["font.family"] = config.theme.font_family
        plt.rcParams["font.serif"] = [config.theme.font_serif]

    with figure.styled():
        polar = projection == "polar"
        fig = plt.figure(
            figsize=config.figure.fig_size,
            layout="constrained" if polar else None,
        )
        ax = fig.add_subplot(111, projection="polar" if polar else None)

    figure.fig = fig
    figure.axes["main"] = ax
    figure.coord_system = coord_system

    return figure


def extract_field(field_name: str) -> Callable[[SimData], Array]:
    """Extract a named field from simulation data."""
    return lambda data: data[FIELD_ALIASES.get(field_name, field_name)]


def load_data(file_path: str) -> SimData:
    """
    load simulation data from a file using io.

    Args:
        file_path: path to the checkpoint file

    Returns:
        SimData adapter wrapping Checkpoint
    """
    from simbi.reader import read_checkpoint
    from simbi.reader.adapter import SimData

    checkpoint = read_checkpoint(file_path).unwrap()
    return SimData(checkpoint)


def get_effective_dimensions(data: SimData, config: VisualizationConfig) -> int:
    """Determine the effective number of dimensions to use based on data and config."""
    x = sum(r > 1 for r in data.mesh.shape)
    return min(config.plot.ndim, x)


def _block_average(arr: Array, block_shape: tuple[int, ...]) -> Array:
    """N-dimensional block averaging (downsampling)."""
    if len(arr.shape) != len(block_shape):
        raise ValueError("Array shape and block shape must have same ndim.")

    new_shape = []
    for i, dim in enumerate(arr.shape):
        block_size = block_shape[i]
        if dim % block_size != 0:
            raise ValueError(
                f"Axis {i} (size {dim}) not divisible by block size {block_size}"
            )
        new_shape.extend([dim // block_size, block_size])

    reshaped = arr.reshape(tuple(new_shape))
    avg_axes = tuple(range(1, len(new_shape), 2))
    return np.mean(reshaped, axis=avg_axes)


# a fine boundary edge lies on a base edge when it is within this fraction of
# the adjacent base cell width: the reader rebuilds both edge arrays from
# their stored bounds, which agree to a few ulps, and a patch off the base
# edges sits at least half a fine cell away
EDGE_MATCH_FRACTION = 1.0e-6


def _matching_edge(base_edges: Array, edge: float) -> Optional[int]:
    """the index of the base edge at `edge`, or None when no base edge lies
    within EDGE_MATCH_FRACTION of the adjacent base cell width."""
    base_edges = np.asarray(base_edges)
    index = int(np.argmin(np.abs(base_edges - edge)))
    neighbor = index + 1 if index + 1 < base_edges.size else index - 1
    width = abs(base_edges[neighbor] - base_edges[index])
    if abs(base_edges[index] - edge) > EDGE_MATCH_FRACTION * width:
        return None
    return index


def _covered_block(
    base_edges: Array, fine_edges: Array, fine_cells: int
) -> tuple[slice, int]:
    """the base cells [start, end) a fine level spans along one axis and the
    refinement ratio across them. raises ValueError, stating the reason, when
    an outer edge of the level lies off the base edges, the level spans no
    base cell, or its cells divide the span unevenly."""
    start = _matching_edge(base_edges, fine_edges[0])
    if start is None:
        raise ValueError(f"its edge {float(fine_edges[0])!r} lies off the base edges")
    end = _matching_edge(base_edges, fine_edges[-1])
    if end is None:
        raise ValueError(f"its edge {float(fine_edges[-1])!r} lies off the base edges")
    if end <= start:
        raise ValueError("it spans no base cell")
    coarse_cells = end - start
    if fine_cells % coarse_cells != 0:
        raise ValueError(
            f"its {fine_cells} cells divide the {coarse_cells} base cells it"
            " spans unevenly"
        )
    return slice(start, end), fine_cells // coarse_cells


def _compose_pcolormesh(fields_2d: list[FieldData]) -> FieldData:
    """
    composes the levels of one quantity onto the base grid.

    the first field is the base level. each finer level replaces the base
    cells it spans with the block average of its own cells. the domain and
    the values share storage order (on a cartesian chart, y edges then x
    edges, and values of shape (ny, nx)), so each axis of the domain indexes
    the same axis of the values. a level whose outer edges lie off the base
    edges, or whose cells divide its span unevenly, leaves the base values in
    place and raises a UserWarning naming the level, the axis and the reason.
    a single field is returned unchanged.
    """
    # unigrid case: just return the single 2D field.
    if len(fields_2d) == 1:
        return fields_2d[0]

    # refined case: start with the base level (L0)
    base_field = fields_2d[0]
    composited_values = base_field.values.copy()

    for fine_field in fields_2d[1:]:
        fine_values = fine_field.values
        blocks = []
        for axis, (base_edges, fine_edges, fine_cells) in enumerate(
            zip(base_field.domain, fine_field.domain, fine_values.shape)
        ):
            try:
                blocks.append(_covered_block(base_edges, fine_edges, fine_cells))
            except ValueError as reason:
                warnings.warn(
                    f"'{fine_field.name}' is left out of the composite on the"
                    f" '{base_field.name}' grid, which keeps its base values"
                    f" there: along storage axis {axis}, {reason}",
                    stacklevel=2,
                )
                break
        else:
            cells = tuple(block[0] for block in blocks)
            ratios = tuple(block[1] for block in blocks)
            composited_values[cells] = _block_average(fine_values, ratios)

    # return a new 2D FieldData object
    return FieldData(
        name=base_field.name,
        time=base_field.time,
        values=composited_values,
        domain=base_field.domain,
        spacing_types=base_field.spacing_types,
        axis_names=base_field.axis_names,
        coord_system=base_field.coord_system,
    )


def _compose_polygons(fields_2d: Sequence[FieldData]) -> PolygonData:
    """
    Composes 2D fields for polygon rendering.

    Converts all cells from all levels into a list of patches and values.
    Returns a 1D FieldData object adhering to the "Polygon Contract".
    """
    all_patches = []
    all_values = []

    # bounding boxes of the levels already laid down, which are finer than
    # whatever comes next and take precedence where they overlap it
    refined_regions: list[tuple[float, float, float, float]] = []

    # finest level first, so a coarse cell is dropped wherever a finer one
    # already covers it
    for field in reversed(fields_2d):
        # field.domain is in data-storage order (slow..fast = [y, x] for 2D), matching the
        # values array shape (ny, nx) -- see prepare_field_level. unpack it the same way, as
        # [y, x]: unpacking as (x, y) makes the y-edges drive the x-loop and `values[j, i]` run off axis 0 on a
        # non-square (refined) patch. a square level hides the swap (both edge arrays are equal).
        y_edges, x_edges = (np.asarray(edges) for edges in field.domain)
        values = field.values

        keep = _uncovered_cells(x_edges, y_edges, refined_regions)
        if keep.any():
            all_patches.append(_cell_corners(x_edges, y_edges)[keep])
            all_values.append(values[keep])

        refined_regions.append(
            (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])
        )

    # coarsest-to-finest, the order the levels are numbered in
    level_bounds = list(reversed(refined_regions))

    return PolygonData(
        name=fields_2d[0].name,
        patches=(
            np.concatenate(all_patches)
            if all_patches
            else np.empty((0, 4, 2))
        ),
        values=np.concatenate(all_values) if all_values else np.array([]),
        axis_names=fields_2d[0].axis_names,
        coord_system=fields_2d[0].coord_system,
        time=fields_2d[0].time,
        level_bounds=level_bounds if len(level_bounds) > 1 else None,
    )


def _cell_corners(x_edges: Array, y_edges: Array) -> Array:
    """the four corners of every cell of a logically-rectangular mesh.

    shaped (ny, nx, 4, 2) and wound anticlockwise from the lower-left corner,
    which is the vertex order a polygon collection draws."""
    x_lo, y_lo = np.meshgrid(x_edges[:-1], y_edges[:-1])
    x_hi, y_hi = np.meshgrid(x_edges[1:], y_edges[1:])

    return np.stack(
        [
            np.stack([x_lo, y_lo], axis=-1),
            np.stack([x_hi, y_lo], axis=-1),
            np.stack([x_hi, y_hi], axis=-1),
            np.stack([x_lo, y_hi], axis=-1),
        ],
        axis=-2,
    )


def _uncovered_cells(
    x_edges: Array,
    y_edges: Array,
    regions: Sequence[tuple[float, float, float, float]],
) -> Array:
    """which cells of this level a finer one leaves for it to draw.

    a cell belongs to whichever region holds its center; a corner test would
    drop a coarse cell that merely abuts a refined patch."""
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    covered = np.zeros((y_centers.size, x_centers.size), dtype=bool)
    for x_min, x_max, y_min, y_max in regions:
        inside_x = (x_min <= x_centers) & (x_centers <= x_max)
        inside_y = (y_min <= y_centers) & (y_centers <= y_max)
        covered |= inside_y[:, None] & inside_x[None, :]

    return ~covered


def _compose_one_field(
    levels: Sequence[FieldData], config: "VisualizationConfig"
) -> list[FieldData]:
    """composes the levels of a SINGLE plotted quantity into what gets drawn.

    composition merges a level hierarchy into one artist, so it runs per
    quantity: handed two different quantities at once it would read the second
    as a refinement of the first and paint one over the other."""
    nlvls = 1 + sum("_L" in f.name for f in levels)
    is_refined = nlvls > 1

    # refined data renders as polygons; a pcolormesh quadmesh carries one grid
    if is_refined:
        use_polygons = True
    else:
        use_polygons = config.refinement.render_mode == "polygons"

    is_2d = levels[0].ndim == 2
    if is_2d and use_polygons:
        return [_compose_polygons(list(levels))]
    else:
        return list(levels)


def compose_fields_for_render(
    fields: Sequence[FieldData], config: "VisualizationConfig"
) -> Sequence[FieldData]:
    """
    pure function: applies composition logic based on refinement and dimensionality.

    returns fields ready for component dispatch (may be polygons, pcolormesh, or unchanged).

    several quantities drawn on one curvilinear chart share its radial axis and
    divide its circle between them, one sector each.
    """
    if not fields:
        return fields

    groups = group_by_field(fields)

    if len(groups) > 1 and is_sectorable(fields[0]):
        groups = [
            [place_in_sector(field, index, len(groups)) for field in group]
            for index, group in enumerate(groups)
        ]

    composed: list[FieldData] = []
    for group in groups:
        composed.extend(_compose_one_field(group, config))

    return composed
