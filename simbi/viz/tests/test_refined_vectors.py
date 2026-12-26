# =============================================================================
# test_refined_vectors.py
#
# a vector overlay on refined cartesian data draws one arrow per base cell, and
# a base cell a finer level spans carries the mean of the fine cells inside it.
# the domain of a level stores y edges then x edges and its values have shape
# (ny, nx), so the composite indexes both in that order:
# - unit gates compose a 4 by 6 base (y [0, 4], x [0, 6]) with a 2 to 1 patch
#   whose fine pattern changes under a transpose, a flip and a sign change;
#   each covered base cell equals a mean computed cell by cell here, and every
#   uncovered cell keeps its base value bit for bit
# - a level off the base edges, with an uneven ratio, or spanning no base cell
#   keeps the base values beneath it and raises a warning that names the
#   level, the storage axis and the reason; an aligned level raises none
# - reader gates write a two-level checkpoint through h5py, read it with the
#   production reader and compare both components of the pair, the quiver U
#   and V and its cell-center positions, and the scalar backdrop, on a still
#   plot and on two frames of a movie
#
# no movie writer runs.
# =============================================================================
import re
import warnings

import h5py
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.quiver import Quiver

from simbi.reader import read_checkpoint
from simbi.reader.adapter import SimData
from simbi.viz import api
from simbi.viz.components.polygons import PolygonPlotComponent
from simbi.viz.components.quiver import QuiverPlotComponent, QuiverPlotProps
from simbi.viz.config import PlotConfig, RefinementConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.pipeline.transforms import _compose_pcolormesh
from simbi.viz.types import CoordSystem, FieldData
from simbi.viz.vector import vector_pair

BASE_SHAPE = (4, 6)
RATIO = 2
EVERY_CELL = {"quiver": QuiverPlotProps(skip=1)}


def pattern(shape: tuple[int, int], scale: float) -> np.ndarray:
    """values that change under a transpose, either flip and a sign change."""
    jj, ii = np.indices(shape, dtype=float)
    return scale * (1000.0 * jj + ii**2 + 0.5 * jj * ii - 7.0)


def level(name: str, values: np.ndarray, y_edges, x_edges) -> FieldData:
    return FieldData(
        name=name,
        values=values,
        domain=[np.asarray(y_edges, dtype=float), np.asarray(x_edges, dtype=float)],
        coord_system=CoordSystem.CARTESIAN,
        axis_names=["x1", "x2"],
    )


def expected_composite(
    base: np.ndarray, fine: np.ndarray, y_cells: tuple[int, int], x_cells: tuple[int, int]
) -> np.ndarray:
    """the base array with each base cell in [y0, y1) x [x0, x1) replaced by
    the mean of the RATIO by RATIO fine cells inside it, summed one by one."""
    result = base.copy()
    for jj in range(y_cells[0], y_cells[1]):
        for ii in range(x_cells[0], x_cells[1]):
            fj, fi = RATIO * (jj - y_cells[0]), RATIO * (ii - x_cells[0])
            total = 0.0
            for dj in range(RATIO):
                for di in range(RATIO):
                    total += fine[fj + dj, fi + di]
            result[jj, ii] = total / RATIO**2
    return result


def covered_mask(y_cells, x_cells) -> np.ndarray:
    mask = np.zeros(BASE_SHAPE, dtype=bool)
    mask[y_cells[0] : y_cells[1], x_cells[0] : x_cells[1]] = True
    return mask


# --- the composite on synthetic levels ----------------------------------------

BASE_Y, BASE_X = np.arange(5.0), np.arange(7.0)

# base cells spanned along y and along x: the two patches of the reported
# defect, an off-center non-square patch against the far corner, and a patch
# that spans the whole x range
PATCHES = [
    pytest.param((1, 3), (2, 4), id="y1-3_x2-4"),
    pytest.param((1, 3), (2, 5), id="y1-3_x2-5"),
    pytest.param((1, 4), (3, 6), id="off-center-far-corner"),
    pytest.param((0, 1), (0, 6), id="one-row-every-column"),
]


@pytest.mark.parametrize("y_cells,x_cells", PATCHES)
@pytest.mark.parametrize("scale", [1.0, -3.0])
def test_a_fine_patch_replaces_the_base_cells_it_spans(y_cells, x_cells, scale) -> None:
    base_values = pattern(BASE_SHAPE, 0.25) + 0.125
    fine_shape = (RATIO * (y_cells[1] - y_cells[0]), RATIO * (x_cells[1] - x_cells[0]))
    fine_values = pattern(fine_shape, scale)
    fine = level(
        "v1_L1",
        fine_values,
        np.linspace(*y_cells, fine_shape[0] + 1),
        np.linspace(*x_cells, fine_shape[1] + 1),
    )
    base = level("v1", base_values, BASE_Y, BASE_X)
    expected = expected_composite(base_values, fine_values, y_cells, x_cells)
    covered = covered_mask(y_cells, x_cells)
    # the patch changes every cell it covers, so a cell left at its base value
    # or a block written one cell over shows in the comparison
    assert np.all(expected[covered] != base_values[covered])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composed = _compose_pcolormesh([base, fine])

    np.testing.assert_array_equal(composed.values, expected)
    np.testing.assert_array_equal(composed.values[~covered], base_values[~covered])
    assert composed.name == "v1"
    for drawn, stored in zip(composed.domain, base.domain):
        np.testing.assert_array_equal(drawn, stored)


def test_a_single_level_is_returned_unchanged() -> None:
    base = level("v1", pattern(BASE_SHAPE, 1.0), BASE_Y, BASE_X)

    assert _compose_pcolormesh([base]) is base


def test_patch_edges_equal_to_rounding_still_select_their_base_cells() -> None:
    # the reader builds each level's edges from its own stored bounds: the
    # base x edges over [0, 0.6] put 0.6 / 6 * 2 = 0.19999999999999998 where
    # the patch stores 0.2
    base_x = np.linspace(0.0, 0.6, 7)
    fine_x = np.linspace(0.2, 0.5, 7)
    assert base_x[2] != fine_x[0], "edges agree exactly; the gate tests no rounding"
    base_values = pattern(BASE_SHAPE, 1.0)
    fine_values = pattern((4, 6), -2.0)
    base = level("v2", base_values, BASE_Y, base_x)
    fine = level("v2_L1", fine_values, np.linspace(1.0, 3.0, 5), fine_x)

    composed = _compose_pcolormesh([base, fine])

    np.testing.assert_array_equal(
        composed.values, expected_composite(base_values, fine_values, (1, 3), (2, 5))
    )


# fine edges along y and along x, the storage axis that refuses them and the
# reason the warning states
LEFT_OUT = [
    pytest.param(np.linspace(1.5, 3.0, 4), np.linspace(2.0, 4.0, 5), 0,
                 "its edge 1.5 lies off the base edges", id="y-start-off-the-edges"),
    pytest.param(np.linspace(1.0, 3.0, 5), np.linspace(2.0, 4.5, 6), 1,
                 "its edge 4.5 lies off the base edges", id="x-end-off-the-edges"),
    pytest.param(np.linspace(1.0, 3.0, 4), np.linspace(2.0, 4.0, 5), 0,
                 "its 3 cells divide the 2 base cells it spans unevenly", id="uneven-ratio"),
    pytest.param(np.linspace(1.0, 3.0, 5), np.linspace(4.0, 2.0, 5), 1,
                 "it spans no base cell", id="reversed-edges"),
]


@pytest.mark.parametrize("y_edges,x_edges,axis,reason", LEFT_OUT)
def test_a_level_left_out_of_the_composite_is_named_in_a_warning(
    y_edges, x_edges, axis, reason
) -> None:
    base_values = pattern(BASE_SHAPE, 1.0)
    base = level("v1", base_values, BASE_Y, BASE_X)
    fine = level("v1_L1", pattern((y_edges.size - 1, x_edges.size - 1), -2.0), y_edges, x_edges)

    message = (
        "'v1_L1' is left out of the composite on the 'v1' grid, which keeps its"
        f" base values there: along storage axis {axis}, {reason}"
    )
    with pytest.warns(UserWarning, match=f"^{re.escape(message)}$") as caught:
        composed = _compose_pcolormesh([base, fine])

    assert len(caught) == 1
    np.testing.assert_array_equal(composed.values, base_values)


# --- the production reader, plot and movie ------------------------------------

# the patch spans base cells y [1, 3) and x [2, 5): off center and non-square
PATCH_Y, PATCH_X = (1, 3), (2, 5)
FINE_SHAPE = (RATIO * 2, RATIO * 3)

# each frame scales the velocity pattern and the density by its own factor
FRAME_SCALES = (1.0, -2.5)


def frame_values(name: str, lev: int, scale: float) -> np.ndarray:
    shape = BASE_SHAPE if lev == 0 else FINE_SHAPE
    if name == "rho":
        return abs(scale) * (1.0 + pattern(shape, 0.001) - pattern(shape, 0.001).min()) + lev
    if name == "v1":
        return pattern(shape, scale) + 50.0 * lev
    return -pattern(shape, 0.5 * scale) + 3.0 * lev


def refined_checkpoint(folder, scale: float) -> str:
    """a two-level cartesian checkpoint laid out as the writer lays out a
    refined run: one partition per level, the level's own cell count in
    global_cells and its own face range in the geometry bounds, slowest
    axis first."""
    folder.mkdir()
    path = folder / "refined.h5"
    bounds = {
        0: ((0.0, 4.0), (0.0, 6.0)),
        1: (tuple(map(float, PATCH_Y)), tuple(map(float, PATCH_X))),
    }
    with h5py.File(path, "w") as file:
        file.attrs["format_version"] = "2.0"
        meta = file.create_group("metadata")
        meta.attrs.update(
            time=0.0, dt=0.01, dlogt=0.0, tend=1.0, iteration=0,
            checkpoint_index=0, gamma=1.0, cfl=0.3, plm_theta=1.5,
            dimensions=2, coord_system="cartesian", halo_radius=1,
            is_mhd=False, regime="isothermal", eos="ideal", solver="hlle",
            reconstruction="plm", timestepping="rk2", sound_speed=2.0,
        )
        for lev, ((y0, y1), (x0, x1)) in bounds.items():
            shape = BASE_SHAPE if lev == 0 else FINE_SHAPE
            group = file.create_group(f"level_{lev}")
            mesh = group.create_group("mesh")
            mesh["global_cells"] = shape
            mesh.attrs["halo_width"] = 1
            geometry = mesh.create_group("geometry")
            geometry.attrs["metric"] = "cartesian"
            geometry.create_group("dim_0").attrs.update(start=y0, end=y1)
            geometry.create_group("dim_1").attrs.update(start=x0, end=x1)
            partition = group.create_group("partition_0")
            partition["owned_start"] = (0, 0)
            partition["owned_fin"] = shape
            primitives = partition.create_group("hydro/primitives")
            for name in ("rho", "v1", "v2"):
                primitives[name] = np.pad(
                    frame_values(name, lev, scale), 1, constant_values=99.0
                )
    return str(path)


def composite(name: str, scale: float) -> np.ndarray:
    return expected_composite(
        frame_values(name, 0, scale), frame_values(name, 1, scale), PATCH_Y, PATCH_X
    )


def polygon_values(name: str, scale: float) -> np.ndarray:
    """the scalar backdrop of a refined frame: every fine cell, then each base
    cell whose center lies outside the patch."""
    outside = ~covered_mask(PATCH_Y, PATCH_X)
    return np.concatenate(
        [frame_values(name, 1, scale).ravel(), frame_values(name, 0, scale)[outside]]
    )


@pytest.fixture
def frames(tmp_path) -> list[str]:
    return [
        refined_checkpoint(tmp_path / f"frame_{index}", scale)
        for index, scale in enumerate(FRAME_SCALES)
    ]


def config(norm=None) -> VisualizationConfig:
    return VisualizationConfig(
        plot=PlotConfig(plot_type="multidim", fields=["rho"], ndim=2, norm=norm),
        refinement=RefinementConfig(render_mode="pcolormesh"),
    )


def test_the_reader_hands_the_composite_both_levels_slow_axis_first(frames) -> None:
    data = SimData(read_checkpoint(frames[0]).unwrap())
    assert data.num_levels == 2

    pair = vector_pair(data, ["v1", "v2"], config())

    assert [component.name for component in pair] == ["v1", "v2"]
    for component, name in zip(pair, ["v1", "v2"]):
        np.testing.assert_array_equal(component.values, composite(name, FRAME_SCALES[0]))
        np.testing.assert_array_equal(component.domain[0], np.arange(5.0))
        np.testing.assert_array_equal(component.domain[1], np.arange(7.0))


def assert_frame(figure: Figure, frame: int, norm: float = 1.0) -> None:
    scale = FRAME_SCALES[frame]
    *panels, (overlay, pair) = figure._components
    assert [(type(component), payload.name) for component, payload in panels] == [
        (PolygonPlotComponent, "rho")
    ]
    assert type(overlay) is QuiverPlotComponent
    assert [component.name for component in pair] == ["v1", "v2"]

    collections = figure.axes["main"].collections
    [backdrop] = [
        artist for artist in collections
        if not isinstance(artist, Quiver) and artist.get_array() is not None
    ]
    np.testing.assert_array_equal(
        np.asarray(backdrop.get_array()).ravel(), polygon_values("rho", scale) / norm
    )

    [arrows] = [artist for artist in collections if isinstance(artist, Quiver)]
    np.testing.assert_array_equal(np.asarray(arrows.U), composite("v1", scale).ravel())
    np.testing.assert_array_equal(np.asarray(arrows.V), composite("v2", scale).ravel())
    centers_x, centers_y = np.meshgrid(np.arange(6) + 0.5, np.arange(4) + 0.5)
    np.testing.assert_array_equal(np.asarray(arrows.X), centers_x.ravel())
    np.testing.assert_array_equal(np.asarray(arrows.Y), centers_y.ravel())


@pytest.mark.parametrize("norm", [None, "4"])
def test_a_still_plot_draws_the_composite_pair_over_the_refined_backdrop(frames, norm) -> None:
    viz_config = config(norm)

    figure = api.plot(
        viz_config, frames[0], ["rho"], vector_fields=["v1", "v2"],
        component_props=EVERY_CELL, show=False,
    )

    assert_frame(figure, frame=0, norm=float(norm or 1))
    assert viz_config.plot.fields == ["rho"]


@pytest.mark.parametrize("norm", [None, "4"])
def test_every_movie_frame_draws_the_composite_pair_of_its_checkpoint(frames, animate, norm) -> None:
    figure = animate(
        config(norm), frames, ["rho"], vector_fields=["v1", "v2"],
        component_props=EVERY_CELL, show=False,
    )

    assert figure._frame_failures == 0
    assert_frame(figure, frame=0, norm=float(norm or 1))

    # the second checkpoint goes through the builder and draw path that the
    # animation drives for every frame after the first
    figure._animate_frame(frames[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    assert_frame(figure, frame=1, norm=float(norm or 1))
