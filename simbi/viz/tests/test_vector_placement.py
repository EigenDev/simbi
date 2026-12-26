# =============================================================================
# test_vector_placement.py
#
# a vector overlay on a cartesian chart places each cell's vector at that
# cell's center. the gates read isothermal checkpoints of a 4 by 6 grid on
# [-1, 1]^2 through the hdf5 reader: six cells along x and four along y, so a
# swap of the two axes is visible in the positions. the quiver gates give
# every cell its own velocity and compare the position and both components of
# every arrow, at full sampling and downsampled. the stream gates set the sign
# of the vertical velocity by the side of x = 0 a cell lies on and read the
# direction of the streamline segments on each side.
#
# a movie is carried through a second frame by the figure's own frame path;
# no movie writer runs.
# =============================================================================
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.quiver import Quiver

from simbi.viz import api
from simbi.viz.components.quiver import QuiverPlotProps
from simbi.viz.components.stream import StreamPlotProps
from simbi.viz.config import PlotConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.tests.test_movie_vectors import velocity_checkpoint

NY, NX = 4, 6
X_CENTERS = np.linspace(-1.0, 1.0, NX + 1)[:-1] + 1.0 / NX
Y_CENTERS = np.linspace(-1.0, 1.0, NY + 1)[:-1] + 1.0 / NY

# a velocity that names its cell: 10 * row + column
CELL = 10.0 * np.arange(NY)[:, None] + np.arange(NX)[None, :]

# +1 left of x = 0 and -1 right of it, in every row
LEFT_UP = np.where(X_CENTERS < 0.0, 1.0, -1.0)[None, :] * np.ones((NY, 1))


def config() -> VisualizationConfig:
    return VisualizationConfig(
        plot=PlotConfig(plot_type="multidim", fields=["rho"], ndim=2)
    )


# --- quiver ------------------------------------------------------------------


def arrows(figure: Figure) -> np.ndarray:
    """(x, y, u, v) of every arrow of the one quiver on the main axes."""
    [quiver] = [
        artist
        for artist in figure.axes["main"].collections
        if isinstance(artist, Quiver)
    ]
    return np.column_stack(
        [np.ravel(quiver.X), np.ravel(quiver.Y), np.ravel(quiver.U), np.ravel(quiver.V)]
    )


def expected_arrows(v1: np.ndarray, v2: np.ndarray, skip: int) -> np.ndarray:
    """each sampled cell's center and velocity, rows outermost."""
    x, y = np.meshgrid(X_CENTERS[::skip], Y_CENTERS[::skip])
    return np.column_stack(
        [x.ravel(), y.ravel(), v1[::skip, ::skip].ravel(), v2[::skip, ::skip].ravel()]
    )


@pytest.mark.parametrize("skip", [1, 2])
def test_a_still_quiver_sits_on_the_cell_centers(tmp_path, skip) -> None:
    path = velocity_checkpoint(tmp_path / "frame", 2.0, CELL, -CELL)

    figure = api.plot(
        config(),
        path,
        ["rho"],
        vector_fields=["v1", "v2"],
        component_props={"quiver": QuiverPlotProps(skip=skip)},
        show=False,
    )

    drawn = arrows(figure)
    np.testing.assert_allclose(drawn, expected_arrows(CELL, -CELL, skip), atol=1e-12)
    if skip == 1:
        assert len(set(drawn[:, 0])) == NX
        assert len(set(drawn[:, 1])) == NY


@pytest.mark.parametrize("skip", [1, 2])
def test_a_movie_quiver_sits_on_the_cell_centers(tmp_path, animate, skip) -> None:
    files = [
        velocity_checkpoint(tmp_path / "frame_0", 2.0, CELL, -CELL),
        velocity_checkpoint(tmp_path / "frame_1", 3.0, CELL + 100.0, CELL - 100.0),
    ]

    figure = animate(
        config(),
        files,
        ["rho"],
        vector_fields=["v1", "v2"],
        component_props={"quiver": QuiverPlotProps(skip=skip)},
        show=False,
    )

    np.testing.assert_allclose(
        arrows(figure), expected_arrows(CELL, -CELL, skip), atol=1e-12
    )

    figure._animate_frame(files[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    np.testing.assert_allclose(
        arrows(figure),
        expected_arrows(CELL + 100.0, CELL - 100.0, skip),
        atol=1e-12,
    )


# --- stream ------------------------------------------------------------------


def streamlines(figure: Figure) -> tuple[np.ndarray, np.ndarray]:
    """(midpoint, step) of every stretch between consecutive vertices of the
    one streamline set on the main axes, each of shape (n, 2)."""
    [lines] = [
        artist
        for artist in figure.axes["main"].collections
        if isinstance(artist, LineCollection)
    ]
    paths = [np.asarray(path) for path in lines.get_segments()]
    middle = np.concatenate([0.5 * (path[1:] + path[:-1]) for path in paths])
    step = np.concatenate([np.diff(path, axis=0) for path in paths])
    # matplotlib repeats a vertex where a streamline starts, exactly or to
    # roundoff; such a stretch carries no direction. the integrator's real
    # steps are of order 1e-2.
    moving = np.hypot(step[:, 0], step[:, 1]) > 1e-12
    return middle[moving], step[moving]


def assert_flow(figure: Figure, left_sign: float) -> None:
    """streamlines run rightward throughout, and vertically by the side of
    x = 0 they lie on: `left_sign` on the left, its opposite on the right.

    the vertical velocity changes sign between the cell centers at x = -1/6
    and x = 1/6, so stretches within that band are left out."""
    middle, step = streamlines(figure)

    assert np.abs(middle).max() <= 1.0
    assert (step[:, 0] > 0.0).all()

    left = middle[:, 0] < -0.2
    right = middle[:, 0] > 0.2
    assert left.any() and right.any(), "no streamline reaches one side of x = 0"
    assert (left_sign * step[left, 1] > 0.0).all()
    assert (left_sign * step[right, 1] < 0.0).all()


def stream_call(call, files, **kwargs) -> Figure:
    return call(
        config(),
        files,
        ["rho"],
        vector_fields=["v1", "v2"],
        vector_type="stream",
        component_props={"stream": StreamPlotProps(density=0.6)},
        show=False,
        **kwargs,
    )


def test_a_still_stream_plot_follows_the_cell_velocities(tmp_path) -> None:
    path = velocity_checkpoint(tmp_path / "frame", 2.0, np.ones((NY, NX)), LEFT_UP)

    figure = stream_call(api.plot, path)

    assert_flow(figure, left_sign=1.0)


def test_a_stream_movie_redraws_each_frame(tmp_path, animate) -> None:
    files = [
        velocity_checkpoint(tmp_path / "frame_0", 2.0, np.ones((NY, NX)), LEFT_UP),
        velocity_checkpoint(tmp_path / "frame_1", 3.0, np.ones((NY, NX)), -LEFT_UP),
    ]

    figure = stream_call(animate, files)

    assert figure._frame_failures == 0
    assert_flow(figure, left_sign=1.0)
    arrowheads = len(figure.axes["main"].patches)
    assert arrowheads > 0

    figure._animate_frame(files[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    # the first frame's lines and arrowheads are gone: one line set remains,
    # all of it following the second frame's flow
    assert_flow(figure, left_sign=-1.0)

    figure._animate_frame(files[0], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    assert_flow(figure, left_sign=1.0)
    assert len(figure.axes["main"].patches) == arrowheads
