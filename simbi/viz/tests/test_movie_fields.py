# =============================================================================
# test_movie_fields.py
#
# a movie draws the quantities its call names, each in its own panel, in every
# frame. the gates read two isothermal checkpoints through the hdf5 reader:
# density runs 1 through 24 on a 4 by 6 grid in both, and the sound speed is 2
# in the first and 3 in the second, so total pressure cs^2 rho separates the
# quantities and the frames. each gate compares the component attached to a
# quantity and the full array its matplotlib artist holds, on the first frame
# and on a second frame built and drawn by the figure's own frame path.
#
# no movie writer runs.
# =============================================================================
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from simbi.viz import api
from simbi.viz.components.polygons import PolygonPlotComponent
from simbi.viz.components.quad import QuadPlotComponent
from simbi.viz.config import PlotConfig, RefinementConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.tests.test_isothermal import checkpoint

SOUND_SPEEDS = (2.0, 3.0)
RHO = np.arange(24, dtype=float).reshape(4, 6) + 1.0

# the array of each quantity in each checkpoint
EXPECTED = {
    "rho": [RHO for _ in SOUND_SPEEDS],
    "ptot": [cs**2 * RHO for cs in SOUND_SPEEDS],
}

# the extremes of each quantity over both checkpoints
SWEPT = {"rho": (1.0, 24.0), "ptot": (4.0, 216.0)}

COMPONENTS = {"pcolormesh": QuadPlotComponent, "polygons": PolygonPlotComponent}


@pytest.fixture
def movie(tmp_path) -> list[str]:
    """two checkpoints of one grid whose sound speed differs."""
    files = []
    for index, cs in enumerate(SOUND_SPEEDS):
        folder = tmp_path / f"frame_{index}"
        folder.mkdir()
        checkpoint(folder, cs=cs, ndim=2)
        files.append(str(folder / "isothermal.h5"))
    return files


def config(names: list[str], render_mode: str) -> VisualizationConfig:
    return VisualizationConfig(
        plot=PlotConfig(plot_type="multidim", fields=list(names), ndim=2),
        refinement=RefinementConfig(render_mode=render_mode),
    )


def drawn(figure: Figure) -> list[np.ndarray]:
    """the value arrays held by the artists on the main axes, in draw order."""
    return [
        np.asarray(artist.get_array()).ravel()
        for artist in figure.axes["main"].collections
        if artist.get_array() is not None
    ]


def assert_drawn(figure: Figure, names: list[str], frame: int) -> None:
    arrays = drawn(figure)
    assert len(arrays) == len(names)
    for name, array in zip(names, arrays):
        np.testing.assert_array_equal(array, EXPECTED[name][frame].ravel())


# the config's field list against the list handed to the call; a call list of
# None leaves the argument at its default, which names density.
CASES = [
    pytest.param("polygons", ["rho", "ptot"], ["rho", "ptot"], id="polygons-same"),
    pytest.param("polygons", ["rho", "ptot"], ["ptot", "rho"], id="polygons-reversed"),
    pytest.param("polygons", ["rho"], ["ptot"], id="polygons-other"),
    pytest.param("pcolormesh", ["rho", "ptot"], ["rho", "ptot"], id="quad-same"),
    pytest.param("pcolormesh", ["rho", "ptot"], ["ptot", "rho"], id="quad-reversed"),
    pytest.param("pcolormesh", ["rho"], ["ptot"], id="quad-other"),
    pytest.param("pcolormesh", ["rho"], ["rho", "ptot"], id="quad-more"),
    pytest.param("pcolormesh", ["rho", "ptot"], ["ptot"], id="quad-fewer"),
    pytest.param("pcolormesh", ["ptot"], None, id="quad-default"),
]


@pytest.mark.parametrize("render_mode,configured,requested", CASES)
def test_every_frame_draws_the_quantities_of_the_call(
    movie, animate, render_mode, configured, requested
) -> None:
    viz_config = config(configured, render_mode)
    names = requested if requested is not None else ["rho"]
    call = {} if requested is None else {"fields": requested}

    figure = animate(viz_config, movie, show=False, **call)

    assert [
        (type(component), payload.name) for component, payload in figure._components
    ] == [(COMPONENTS[render_mode], name) for name in names]
    assert [
        (component.props.color_range.min, component.props.color_range.max)
        for component, _ in figure._components
    ] == [SWEPT[name] for name in names]
    assert_drawn(figure, names, frame=0)

    # the second checkpoint goes through the builder and draw path that the
    # animation drives for every frame after the first
    figure._animate_frame(movie[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    assert_drawn(figure, names, frame=1)
    assert viz_config.plot.fields == configured


@pytest.mark.parametrize("render_mode,configured,requested", CASES)
def test_a_still_plot_draws_the_quantities_of_the_call(
    movie, render_mode, configured, requested
) -> None:
    viz_config = config(configured, render_mode)
    names = requested if requested is not None else ["rho"]
    call = {} if requested is None else {"fields": requested}

    figure = api.plot(viz_config, movie[0], show=False, **call)

    assert [
        (type(component), payload.name) for component, payload in figure._components
    ] == [(COMPONENTS[render_mode], name) for name in names]
    assert_drawn(figure, names, frame=0)
    assert viz_config.plot.fields == configured
