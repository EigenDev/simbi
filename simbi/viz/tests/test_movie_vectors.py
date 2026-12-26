# =============================================================================
# test_movie_vectors.py
#
# a vector overlay draws the two components its call names, in the order
# given, in every frame, whatever the scalar panels beneath it show. the gates
# read two isothermal checkpoints through the hdf5 reader: density runs 1
# through 24 on a 4 by 6 grid in both, total pressure is cs^2 rho with cs = 2
# then 3, and the velocity is (-3, 4) in the first and (7, -8) in the second.
# each gate compares the components attached, the scalar arrays and ranges,
# and the full U and V arrays of the matplotlib quiver, on the first frame and
# on a second frame built and drawn by the figure's own frame path.
#
# a frame that lacks a quantity a component was set up for is refused by name.
#
# no movie writer runs.
# =============================================================================
import h5py
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.quiver import Quiver

import simbi.viz.pipeline as pipeline_module
import simbi.viz.pipeline.coord_binning as coord_binning_module
from simbi.simulation.problem import ConfigError
from simbi.viz import api, formatting
from simbi.viz.components import CoordinateProfileComponent
from simbi.viz.components.polygons import PolygonPlotComponent
from simbi.viz.components.quad import QuadPlotComponent, QuadPlotProps
from simbi.viz.components.quiver import QuiverPlotComponent, QuiverPlotProps
from simbi.viz.config import PlotConfig, RefinementConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.pipeline.transforms import prepare_figure
from simbi.viz.tests.test_isothermal import checkpoint
from simbi.viz.tests.test_scalar_attachment import (  # noqa: F401
    checkpoints,
    field,
)
from simbi.viz.types import PlotData

SHAPE = (4, 6)
SOUND_SPEEDS = (2.0, 3.0)
VELOCITIES = ((-3.0, 4.0), (7.0, -8.0))
RHO = np.arange(24, dtype=float).reshape(SHAPE) + 1.0

# the array of each quantity in each checkpoint
EXPECTED = {
    "rho": [RHO for _ in SOUND_SPEEDS],
    "ptot": [cs**2 * RHO for cs in SOUND_SPEEDS],
    "v1": [np.full(SHAPE, v1) for v1, _ in VELOCITIES],
    "v2": [np.full(SHAPE, v2) for _, v2 in VELOCITIES],
}

# the extremes of each quantity over both checkpoints
SWEPT = {
    "rho": (1.0, 24.0),
    "ptot": (4.0, 216.0),
    "v1": (-3.0, 7.0),
    "v2": (-8.0, 4.0),
}

COMPONENTS = {"pcolormesh": QuadPlotComponent, "polygons": PolygonPlotComponent}
EVERY_CELL = {"quiver": QuiverPlotProps(skip=1)}


def velocity_checkpoint(folder, cs: float, v1, v2) -> str:
    """an isothermal checkpoint whose owned cells carry the velocity (v1, v2).

    the halo keeps the values the base checkpoint wrote."""
    folder.mkdir()
    checkpoint(folder, cs=cs, ndim=2)
    path = folder / "isothermal.h5"
    with h5py.File(path, "r+") as file:
        primitives = file["level_0/partition_0/hydro/primitives"]
        primitives["v1"][1:-1, 1:-1] = v1
        primitives["v2"][1:-1, 1:-1] = v2
    return str(path)


@pytest.fixture
def movie(tmp_path) -> list[str]:
    """two checkpoints of one grid whose sound speed and velocity differ."""
    return [
        velocity_checkpoint(tmp_path / f"frame_{index}", cs, v1, v2)
        for index, (cs, (v1, v2)) in enumerate(zip(SOUND_SPEEDS, VELOCITIES))
    ]


def config(names: list[str], render_mode: str = "pcolormesh") -> VisualizationConfig:
    return VisualizationConfig(
        plot=PlotConfig(plot_type="multidim", fields=list(names), ndim=2),
        refinement=RefinementConfig(render_mode=render_mode),
    )


def scalars_drawn(figure: Figure) -> list[np.ndarray]:
    """the value arrays of the scalar artists on the main axes, in draw order."""
    return [
        np.asarray(artist.get_array()).ravel()
        for artist in figure.axes["main"].collections
        if not isinstance(artist, Quiver) and artist.get_array() is not None
    ]


def arrows_drawn(figure: Figure) -> list[tuple[np.ndarray, np.ndarray]]:
    """(U, V) of each quiver on the main axes."""
    return [
        (np.asarray(artist.U), np.asarray(artist.V))
        for artist in figure.axes["main"].collections
        if isinstance(artist, Quiver)
    ]


def assert_frame(figure: Figure, scalars: list[str], vectors: list[str], frame: int) -> None:
    drawn = scalars_drawn(figure)
    assert len(drawn) == len(scalars)
    for name, array in zip(scalars, drawn):
        np.testing.assert_array_equal(array, EXPECTED[name][frame].ravel())

    [(u_drawn, v_drawn)] = arrows_drawn(figure)
    np.testing.assert_array_equal(u_drawn, EXPECTED[vectors[0]][frame].ravel())
    np.testing.assert_array_equal(v_drawn, EXPECTED[vectors[1]][frame].ravel())

    # one colorbar axes per scalar panel beside the main axes
    assert len(figure.fig.axes) == 1 + len(scalars)


def assert_attached(figure: Figure, render_mode: str, scalars, vectors) -> None:
    *panels, (overlay, pair) = figure._components
    assert [(type(component), payload.name) for component, payload in panels] == [
        (COMPONENTS[render_mode], name) for name in scalars
    ]
    assert type(overlay) is QuiverPlotComponent
    assert [component.name for component in pair] == list(vectors)


# render mode, scalar panels, whether the config also lists the vector names,
# and the ordered vector pair.
CASES = [
    pytest.param("pcolormesh", ["rho", "ptot"], True, ["v1", "v2"], id="two-panels-config-lists-vectors"),
    pytest.param("pcolormesh", ["rho", "ptot"], False, ["v1", "v2"], id="two-panels"),
    pytest.param("pcolormesh", ["rho"], True, ["v1", "v2"], id="one-panel-config-lists-vectors"),
    pytest.param("pcolormesh", ["rho"], False, ["v1", "v2"], id="one-panel"),
    pytest.param("pcolormesh", ["rho", "ptot"], False, ["v2", "v1"], id="reversed-pair"),
    pytest.param("pcolormesh", ["rho", "v1"], False, ["v1", "v2"], id="panel-shares-a-component"),
    pytest.param("pcolormesh", ["rho", "ptot"], False, ["rho", "v2"], id="scalar-as-a-component"),
    pytest.param("polygons", ["rho", "ptot"], False, ["v1", "v2"], id="polygon-panels"),
    pytest.param("polygons", ["rho", "v1"], False, ["v1", "v2"], id="polygon-panel-shares-a-component"),
]


@pytest.mark.parametrize("render_mode,scalars,listed,vectors", CASES)
def test_every_frame_draws_the_vector_pair_of_the_call(
    movie, animate, render_mode, scalars, listed, vectors
) -> None:
    configured = scalars + vectors if listed else scalars
    viz_config = config(configured, render_mode)

    figure = animate(
        viz_config,
        movie,
        scalars,
        vector_fields=vectors,
        component_props=EVERY_CELL,
        show=False,
    )

    assert_attached(figure, render_mode, scalars, vectors)
    assert [
        (component.props.color_range.min, component.props.color_range.max)
        for component, _ in figure._components[:-1]
    ] == [SWEPT[name] for name in scalars]
    assert figure._frame_failures == 0
    assert_frame(figure, scalars, vectors, frame=0)

    # the second checkpoint goes through the builder and draw path that the
    # animation drives for every frame after the first
    figure._animate_frame(movie[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 0
    assert_frame(figure, scalars, vectors, frame=1)
    assert viz_config.plot.fields == configured


@pytest.mark.parametrize("render_mode,scalars,listed,vectors", CASES)
def test_a_still_plot_draws_the_vector_pair_of_the_call(
    movie, render_mode, scalars, listed, vectors
) -> None:
    configured = scalars + vectors if listed else scalars
    viz_config = config(configured, render_mode)

    figure = api.plot(
        viz_config,
        movie[0],
        scalars,
        vector_fields=vectors,
        component_props=EVERY_CELL,
        show=False,
    )

    assert_attached(figure, render_mode, scalars, vectors)
    assert_frame(figure, scalars, vectors, frame=0)
    assert viz_config.plot.fields == configured


@pytest.mark.parametrize("entry", ["plot", "animate"])
@pytest.mark.parametrize("vectors", [["v1"], ["v1", "v2", "rho"]])
def test_a_vector_overlay_takes_exactly_two_components(movie, entry, vectors) -> None:
    files = movie if entry == "animate" else movie[:1]

    with pytest.raises(ValueError) as refusal:
        getattr(api, entry)(
            config(["rho"]), files, ["rho"], vector_fields=vectors, show=False
        )

    assert str(refusal.value) == (
        "--vector-fields needs exactly 2 component names (vi, vj); got "
        f"{len(vectors)}: {vectors}"
    )


# --- which fields make a vector component ---------------------------------------
#
# the synthetic reader serves every field of a checkpoint whatever was asked of
# it, so each field also takes a scalar panel; the gates read the overlay.


def overlay_pair(figure: Figure) -> list:
    component, pair = figure._components[-1]
    assert type(component) is QuiverPlotComponent
    return list(pair)


@pytest.mark.parametrize("entry", ["plot", "animate"])
def test_a_component_is_the_field_of_that_name(checkpoints, animate, entry) -> None:  # noqa: F811
    # v10 shares a prefix with v1 and stands ahead of it in the checkpoint.
    frame = [
        field("rho", (4, 4)),
        field("v10", (4, 4), 50.0),
        field("v1", (4, 4), 3.0),
        field("v2", (4, 4), 5.0),
    ]
    files = checkpoints(frame, frame)
    call = animate if entry == "animate" else api.plot

    figure = call(
        config(["rho"]),
        files if entry == "animate" else files[:1],
        ["rho"],
        vector_fields=["v1", "v2"],
        component_props=EVERY_CELL,
        show=False,
    )

    pair = overlay_pair(figure)
    assert pair[0] is frame[2]
    assert pair[1] is frame[3]
    [(u_drawn, v_drawn)] = arrows_drawn(figure)
    np.testing.assert_array_equal(u_drawn, frame[2].values.ravel())
    np.testing.assert_array_equal(v_drawn, frame[3].values.ravel())


@pytest.mark.parametrize("entry", ["plot", "animate"])
def test_a_longer_name_does_not_stand_in_for_a_component(checkpoints, entry) -> None:  # noqa: F811
    frame = [field("rho", (4, 4)), field("v10", (4, 4)), field("v2", (4, 4))]
    files = checkpoints(frame, frame)

    with pytest.raises(ConfigError, match="'v1'"):
        getattr(api, entry)(
            config(["rho"]),
            files if entry == "animate" else files[:1],
            ["rho"],
            vector_fields=["v1", "v2"],
            show=False,
        )


# --- a frame that lacks what a component was set up for -------------------------


def frame_of(*fields, vectors=None) -> PlotData:
    return PlotData(fields=list(fields), time=0.0, dimensions=2, vectors=vectors)


def figure_drawing(payload, component) -> Figure:
    """a prepared figure holding one component set up against `payload`."""
    figure = prepare_figure(config(["rho"]))
    component.initialize(figure.fig, figure.axes["main"])
    figure.add_component(component, payload)
    return figure


@pytest.mark.parametrize(
    "wanted,present",
    [
        pytest.param("p", ["ptot"], id="longer-name-sharing-the-prefix"),
        pytest.param("rho", ["ptot"], id="unrelated-first-field"),
        pytest.param("rho_L1", ["rho", "rho_L2"], id="another-level"),
        pytest.param("rho", ["rho_L1"], id="finer-level-of-the-root"),
    ],
)
def test_a_missing_scalar_is_refused_by_name(wanted, present) -> None:
    figure = figure_drawing(field(wanted, (4, 4)), QuadPlotComponent(QuadPlotProps()))
    frame = frame_of(*(field(name, (4, 4)) for name in present))

    with pytest.raises(ConfigError, match=f"'{wanted}'"):
        figure.draw_frame(frame)

    assert not figure.axes["main"].collections


@pytest.mark.parametrize(
    "present,missing",
    [
        pytest.param(["v1"], "v2", id="partial-pair"),
        pytest.param(["v10", "v2"], "v1", id="longer-name-sharing-the-prefix"),
        pytest.param(None, "v1", id="frame-without-vectors"),
    ],
)
def test_a_missing_vector_component_is_refused_by_name(present, missing) -> None:
    pair = [field("v1", (4, 4)), field("v2", (4, 4))]
    figure = figure_drawing(pair, QuiverPlotComponent(QuiverPlotProps(skip=1)))
    vectors = None if present is None else [field(name, (4, 4)) for name in present]
    # the scalar fields of the frame carry both names; the overlay reads the
    # vector slot alone.
    frame = frame_of(field("v1", (4, 4)), field("v2", (4, 4)), vectors=vectors)

    with pytest.raises(ConfigError, match=f"'{missing}'"):
        figure.draw_frame(frame)

    assert not figure.axes["main"].collections


def test_a_movie_stops_on_a_frame_that_lacks_a_panel(checkpoints, animate) -> None:  # noqa: F811
    # the second checkpoint holds ptot where the first held p.
    files = checkpoints(
        [field("rho", (4, 4)), field("p", (4, 4))],
        [field("rho", (4, 4)), field("ptot", (4, 4), 9.0)],
    )
    figure = animate(config(["rho", "p"]), files, ["rho", "p"], show=False)
    before = scalars_drawn(figure)

    with pytest.raises(ConfigError, match="'p'"):
        figure._animate_frame(files[1], figure._field_frame_data, full=False)

    for kept, drawn in zip(before, scalars_drawn(figure)):
        np.testing.assert_array_equal(kept, drawn)


def test_an_unreadable_frame_is_reported_and_passed_over(  # noqa: F811
    checkpoints, animate, monkeypatch
) -> None:
    frame = [field("rho", (4, 4))]
    files = checkpoints(frame, frame)
    figure = animate(config(["rho"]), files, ["rho"], show=False)

    def unreadable(path):
        raise OSError(f"cannot read {path}")

    # a failure is reported once per process; this gate starts from none
    monkeypatch.setattr(formatting, "_WARNED", set())

    with pytest.warns(UserWarning, match="animation frame failed: cannot read t1"):
        figure._animate_frame(files[1], unreadable, full=False)

    assert figure._frame_failures == 1


# --- a profile movie ---------------------------------------------------------


def test_a_profile_movie_redraws_each_profile_by_name(monkeypatch, animate) -> None:
    bins = np.linspace(0.5, 3.5, 4)

    def profiles(scale: float) -> PlotData:
        return PlotData(
            fields=[
                field("rho", (4,)).model_copy(
                    update={"values": scale * np.arange(1.0, 5.0), "domain": [bins]}
                ),
                field("p", (4,)).model_copy(
                    update={"values": 10.0 * scale * np.arange(1.0, 5.0), "domain": [bins]}
                ),
            ],
            time=0.0,
            dimensions=1,
        )

    table = {"t0": profiles(1.0), "t1": profiles(2.0)}

    def binned(data, fields, viz_config):
        return table[data]

    for module in (api, pipeline_module):
        monkeypatch.setattr(module, "load_data", lambda path: path)
    for module in (api, coord_binning_module):
        monkeypatch.setattr(module, "create_coordinate_profile_data", binned)

    viz_config = VisualizationConfig(
        plot=PlotConfig(plot_type="coordinate_bin", fields=["rho", "p"])
    )
    figures: list[Figure] = []
    try:
        figures.append(
            api.animate_coordinate_profile(
                viz_config, ["t0", "t1"], ["rho", "p"], show=False
            )
        )
        [figure] = figures

        assert [
            (type(component), payload.name) for component, payload in figure._components
        ] == [(CoordinateProfileComponent, "rho"), (CoordinateProfileComponent, "p")]

        def heights() -> list[list[float]]:
            return [
                list(line.get_ydata())
                for line in figure.axes["main"].lines
                if len(line.get_ydata())
            ]

        assert heights() == [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]

        figure._animate_frame(
            "t1", lambda path: binned(path, ["rho", "p"], viz_config), full=False
        )

        assert figure._frame_failures == 0
        assert heights() == [[2.0, 4.0, 6.0, 8.0], [20.0, 40.0, 60.0, 80.0]]
    finally:
        for figure in figures:
            figure.fig.canvas.draw()
