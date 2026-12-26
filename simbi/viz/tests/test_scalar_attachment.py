# =============================================================================
# test_scalar_attachment.py
#
# a still plot and a movie turn the same prepared scalar fields into the same
# artists. each field takes one component, chosen by what the field is: a
# composed polygon set, a line, or a two-dimensional mesh drawn as quads or
# polygons. the gates drive both public calls on synthetic fields and read
# back the component class, the field it holds, its props and its position.
#
# a movie is carried to its drawn first frame; no encoder runs.
# =============================================================================
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import simbi.viz.pipeline as pipeline_module
import simbi.viz.pipeline.plot_data as plot_data_module
import simbi.viz.pipeline.transforms as transforms_module
from simbi.viz import api
from simbi.viz.components.line import LinePlotComponent, LinePlotProps
from simbi.viz.components.polygons import PolygonPlotComponent, PolygonPlotProps
from simbi.viz.components.quad import QuadPlotComponent, QuadPlotProps
from simbi.viz.config import PlotConfig, RefinementConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.types import ColorRange, CoordSystem, FieldData, PlotData, PolygonData

ENTRY_POINTS = ("plot", "animate")


def field(name: str, shape: tuple[int, ...], scale: float = 1.0) -> FieldData:
    """a cartesian field on the unit box with values in (0, scale]."""
    size = int(np.prod(shape))
    values = scale * np.arange(1, size + 1, dtype=float).reshape(shape) / size
    return FieldData(
        name=name,
        values=values,
        domain=[np.linspace(0.0, 1.0, nn + 1) for nn in shape],
        coord_system=CoordSystem.CARTESIAN,
        time=0.0,
    )


def fine_level(name: str) -> FieldData:
    """a refined patch over the lower-left quarter of the unit box."""
    edges = np.linspace(0.0, 0.5, 5)
    return FieldData(
        name=name,
        values=np.full((4, 4), 2.0),
        domain=[edges, edges],
        coord_system=CoordSystem.CARTESIAN,
        time=0.0,
    )


def config(
    names,
    render_mode: str = "pcolormesh",
    plot_type: str = "multidim",
    color_scale: str = "frame",
) -> VisualizationConfig:
    """a config naming `names`, with the color scale left to each frame unless
    a gate asks for a sweep."""
    return VisualizationConfig(
        plot=PlotConfig(
            plot_type=plot_type, fields=list(names), color_scale=color_scale
        ),
        refinement=RefinementConfig(render_mode=render_mode),
    )


@pytest.fixture
def checkpoints(monkeypatch):
    """serve synthetic fields for named checkpoints, with the disk left alone.

    returns a function installing the frames of a sequence and giving back its
    paths. every reader the two public calls reach is redirected: their own
    load, the per-frame load of a movie, and the sweep of the color scale."""
    table: dict[str, list[FieldData]] = {}

    def load(path):
        return SimpleNamespace(
            path=path, metadata=SimpleNamespace(coord_system="cartesian")
        )

    def plot_data(data, fields, viz_config):
        frames = table[data.path]
        return PlotData(fields=frames, time=0.0, dimensions=frames[0].ndim)

    for module in (api, pipeline_module, transforms_module):
        monkeypatch.setattr(module, "load_data", load)
    for module in (api, pipeline_module, plot_data_module):
        monkeypatch.setattr(module, "create_plot_data", plot_data)

    def install(*frames: list[FieldData]) -> list[str]:
        table.clear()
        table.update({f"t{ii}": frame for ii, frame in enumerate(frames)})
        return list(table)

    return install


@pytest.fixture
def prepared(monkeypatch):
    """the figures the public calls prepare, kept for inspection after a
    refusal."""
    figures: list[Figure] = []
    prepare = api.prepare_figure

    def recording(*args, **kwargs):
        figures.append(prepare(*args, **kwargs))
        return figures[-1]

    monkeypatch.setattr(api, "prepare_figure", recording)
    return figures


@pytest.fixture
def unprepared(monkeypatch):
    """the public calls receive figures that hold no canvas."""
    figures: list[Figure] = []

    def bare(viz_config, *args, **kwargs):
        figures.append(Figure(viz_config))
        return figures[-1]

    monkeypatch.setattr(api, "prepare_figure", bare)
    return figures


def draw(entry: str, viz_config, files, **kwargs) -> Figure:
    """one of the two public calls, on the fields the config names."""
    call = getattr(api, entry)
    figure = call(
        viz_config,
        files if entry == "animate" else files[:1],
        viz_config.plot.fields,
        show=False,
        **kwargs,
    )
    if figure._anim is not None:
        # matplotlib warns when an animation is collected before its canvas
        # has been drawn; drawing the agg canvas starts it.
        figure.fig.canvas.draw()
    return figure


def attached(figure: Figure) -> list[tuple[type, str, object]]:
    """(component class, field name, props) for each component, in order."""
    return [
        (type(component), payload.name, component.props)
        for component, payload in figure._components
    ]


def assert_first_frame_drawn(entry: str, figure: Figure) -> None:
    assert all(component.initialized for component, _ in figure._components)
    if entry == "animate":
        assert figure._anim is not None
        assert figure._frame_failures == 0


# --- which component a field takes -------------------------------------------


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_plane_field_is_drawn_as_a_quad_mesh(checkpoints, entry) -> None:
    rho = field("rho", (4, 4))
    files = checkpoints([rho], [rho])

    figure = draw(entry, config(["rho"]), files)

    assert attached(figure) == [(QuadPlotComponent, "rho", QuadPlotProps())]
    assert figure._components[0][1] is rho
    assert_first_frame_drawn(entry, figure)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_plane_field_is_drawn_as_polygons_on_request(checkpoints, entry) -> None:
    rho = field("rho", (4, 4))
    files = checkpoints([rho], [rho])
    pinned = PolygonPlotProps(cmap="inferno")

    figure = draw(
        entry,
        config(["rho"], render_mode="polygons"),
        files,
        component_props={"polygon": pinned, "quad": QuadPlotProps(cmap="gray")},
    )

    [(kind, name, props)] = attached(figure)
    assert (kind, name) == (PolygonPlotComponent, "rho")
    assert props is pinned
    assert isinstance(figure._components[0][1], PolygonData)
    assert_first_frame_drawn(entry, figure)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_composed_hierarchy_is_drawn_as_polygons(checkpoints, entry) -> None:
    # the request is a quad mesh; two levels compose to one polygon set, and a
    # polygon set takes the polygon component whatever was requested.
    levels = [field("rho", (4, 4)), fine_level("rho_L1")]
    files = checkpoints(levels, levels)

    figure = draw(entry, config(["rho"], render_mode="pcolormesh"), files)

    assert attached(figure) == [(PolygonPlotComponent, "rho", PolygonPlotProps())]
    assert isinstance(figure._components[0][1], PolygonData)
    assert_first_frame_drawn(entry, figure)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(
    "render_mode,plane_component",
    [("pcolormesh", QuadPlotComponent), ("polygons", PolygonPlotComponent)],
)
def test_the_rendering_choice_decides_how_a_plane_is_drawn(
    checkpoints, prepared, monkeypatch, entry, render_mode, plane_component
) -> None:
    # composition is replaced by a pass-through so that a plane reaches
    # attachment as a mesh field, where the rendering choice alone picks its
    # component. the undrawable last field stops both calls after attachment,
    # ahead of any drawing.
    frame = [field("rho", (8,)), field("p", (4, 4)), field("bad", (2, 2, 2))]
    files = checkpoints(frame, frame)
    monkeypatch.setattr(
        transforms_module,
        "compose_fields_for_render",
        lambda fields, viz_config: list(fields),
    )

    with pytest.raises(ValueError, match="field 'bad' is 3D"):
        draw(entry, config(["rho", "p", "bad"], render_mode=render_mode), files)

    [figure] = prepared
    assert [(kind, name) for kind, name, _ in attached(figure)] == [
        (LinePlotComponent, "rho"),
        (plane_component, "p"),
    ]
    assert isinstance(figure._components[1][1], FieldData), (
        "the plane was composed before attachment; the rendering choice went"
        " unexercised"
    )


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_plane_after_a_line_is_composed_to_polygons(checkpoints, entry) -> None:
    frame = [field("rho", (8,)), field("p", (4, 4))]
    files = checkpoints(frame, frame)

    figure = draw(entry, config(["rho", "p"], render_mode="polygons"), files)

    assert [(kind, name) for kind, name, _ in attached(figure)] == [
        (LinePlotComponent, "rho"),
        (PolygonPlotComponent, "p"),
    ]
    assert figure._components[0][1] is frame[0]
    assert isinstance(figure._components[1][1], PolygonData)
    assert_first_frame_drawn(entry, figure)


def test_a_polygon_set_outranks_the_rendering_choice(checkpoints, monkeypatch) -> None:
    # composition is replaced so that a polygon set arrives while the
    # rendering choice asks for a quad mesh; the two only disagree here.
    rho = field("rho", (4, 4))
    polygons = transforms_module._compose_polygons([rho])
    files = checkpoints([rho])
    monkeypatch.setattr(
        transforms_module,
        "compose_fields_for_render",
        lambda fields, viz_config: [polygons],
    )

    figure = draw("plot", config(["rho"], render_mode="pcolormesh"), files)

    assert attached(figure) == [(PolygonPlotComponent, "rho", PolygonPlotProps())]
    assert figure._components[0][1] is polygons


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize("render_mode", ["pcolormesh", "polygons"])
def test_a_line_keeps_the_line_component(checkpoints, entry, render_mode) -> None:
    rho = field("rho", (8,))
    files = checkpoints([rho], [rho])
    line = LinePlotProps(linewidth=3.5, drawstyle="steps")

    figure = draw(
        entry,
        config(["rho"], render_mode=render_mode, plot_type="line"),
        files,
        component_props={"line": line, "polygon": PolygonPlotProps(cmap="gray")},
    )

    [(kind, name, props)] = attached(figure)
    assert (kind, name) == (LinePlotComponent, "rho")
    assert props is line
    assert figure._components[0][1] is rho
    assert_first_frame_drawn(entry, figure)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_line_without_props_takes_the_defaults(checkpoints, entry) -> None:
    rho = field("rho", (8,))
    files = checkpoints([rho], [rho])

    figure = draw(entry, config(["rho"], plot_type="line"), files)

    assert attached(figure) == [(LinePlotComponent, "rho", LinePlotProps())]


# --- several quantities and levels ----------------------------------------------


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_each_quantity_takes_a_panel_in_field_order(checkpoints, entry) -> None:
    frame = [field("rho", (4, 4)), field("p", (4, 4)), field("v1", (4, 4))]
    files = checkpoints(frame, frame)

    figure = draw(entry, config(["rho", "p", "v1"]), files)

    found = attached(figure)
    assert [kind for kind, _, _ in found] == [QuadPlotComponent] * 3
    assert [name for _, name, _ in found] == ["rho", "p", "v1"]
    assert [props.cmap for _, _, props in found] == ["viridis", "magma", "cividis"]
    assert [payload for _, payload in figure._components] == frame
    assert_first_frame_drawn(entry, figure)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_quantity_takes_the_styling_asked_of_it(checkpoints, entry) -> None:
    frame = [field("rho", (4, 4)), field("p", (4, 4))]
    files = checkpoints(frame, frame)

    figure = draw(
        entry,
        config(["rho", "p"]),
        files,
        component_props={
            "quad": QuadPlotProps(cmap="inferno", alpha=0.5),
            "quad:p": QuadPlotProps(cmap="gray", log_scale=True),
        },
    )

    rho_props, p_props = (props for _, _, props in attached(figure))
    assert (rho_props.cmap, rho_props.alpha, rho_props.log_scale) == (
        "inferno",
        0.5,
        False,
    )
    assert (p_props.cmap, p_props.alpha, p_props.log_scale) == ("gray", 0.5, True)


def refined_frame(scale: float = 1.0) -> list[FieldData]:
    """two quantities, each on a root grid and a refined patch."""
    return [
        field("rho", (4, 4), scale),
        fine_level("rho_L1"),
        field("p", (4, 4), 10.0 * scale),
        fine_level("p_L1"),
    ]


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_each_refined_quantity_takes_a_polygon_panel(checkpoints, entry) -> None:
    files = checkpoints(refined_frame(), refined_frame())

    figure = draw(
        entry,
        config(["rho", "p"]),
        files,
        component_props={"polygon:p": PolygonPlotProps(alpha=0.5)},
    )

    found = attached(figure)
    assert [kind for kind, _, _ in found] == [PolygonPlotComponent] * 2
    assert [name for _, name, _ in found] == ["rho", "p"]
    assert [props.cmap for _, _, props in found] == ["viridis", "magma"]
    assert [props.alpha for _, _, props in found] == [1.0, 0.5]
    assert all(
        isinstance(payload, PolygonData) for _, payload in figure._components
    )
    assert_first_frame_drawn(entry, figure)


def test_each_refined_quantity_takes_its_own_movie_scale(checkpoints) -> None:
    # the refined patch holds 2 throughout; the root grids peak at 100 and 10
    # for rho and at 1000 and 100 for p.
    files = checkpoints(refined_frame(100.0), refined_frame(10.0))

    figure = draw("animate", config(["rho", "p"], color_scale="sequence"), files)

    assert [name for _, name, _ in attached(figure)] == ["rho", "p"]
    assert color_ranges(figure) == [(10.0 / 16.0, 100.0), (2.0, 1000.0)]


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_each_level_of_a_line_takes_a_line_component_in_level_order(checkpoints, entry) -> None:
    levels = [field("rho", (8,)), field("rho_L1", (8,))]
    files = checkpoints(levels, levels)

    figure = draw(entry, config(["rho"], plot_type="line"), files)

    found = attached(figure)
    assert [(kind, name) for kind, name, _ in found] == [
        (LinePlotComponent, "rho"),
        (LinePlotComponent, "rho_L1"),
    ]


# --- the color scale of a movie -------------------------------------------------


def decaying_sequence(checkpoints) -> list[str]:
    """three frames of two quantities whose peaks fall by a decade a frame."""
    return checkpoints(
        *(
            [field("rho", (4, 4), scale), field("p", (4, 4), 10.0 * scale)]
            for scale in (100.0, 10.0, 1.0)
        )
    )


def color_ranges(figure: Figure) -> list[tuple]:
    return [
        (props.color_range.min, props.color_range.max)
        for _, _, props in attached(figure)
    ]


def test_a_movie_scale_spans_the_sequence(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw("animate", config(["rho", "p"], color_scale="sequence"), files)

    assert color_ranges(figure) == [(1.0 / 16.0, 100.0), (10.0 / 16.0, 1000.0)]


def test_a_movie_scale_can_be_taken_from_the_first_frame(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw("animate", config(["rho", "p"], color_scale="first"), files)

    assert color_ranges(figure) == [(100.0 / 16.0, 100.0), (1000.0 / 16.0, 1000.0)]


def test_a_movie_scale_can_be_left_to_each_frame(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw("animate", config(["rho", "p"], color_scale="frame"), files)

    assert color_ranges(figure) == [(None, None), (None, None)]


def test_a_still_plot_leaves_the_scale_to_its_data(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw("plot", config(["rho", "p"], color_scale="sequence"), files)

    assert color_ranges(figure) == [(None, None), (None, None)]


def test_a_pinned_range_outranks_the_movie_sweep(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw(
        "animate",
        config(["rho", "p"], color_scale="sequence"),
        files,
        component_props={
            "quad": QuadPlotProps(color_range=ColorRange(min=2.0, max=None))
        },
    )

    assert color_ranges(figure) == [(2.0, None), (2.0, None)]


def test_a_quantity_override_outranks_the_movie_sweep(checkpoints) -> None:
    files = decaying_sequence(checkpoints)

    figure = draw(
        "animate",
        config(["rho", "p"], color_scale="sequence"),
        files,
        component_props={
            "quad:p": QuadPlotProps(color_range=ColorRange(min=3.0, max=7.0))
        },
    )

    assert color_ranges(figure) == [(1.0 / 16.0, 100.0), (3.0, 7.0)]


# --- refusals ----------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(
    "shape,message",
    [
        ((2, 2, 2), "field 'bad' is 3D. use --slice to reduce."),
        ((2, 2, 2, 2), "field 'bad' has unsupported ndim=4"),
    ],
)
def test_an_undrawable_field_is_refused_where_it_stands(
    checkpoints, prepared, entry, shape, message
) -> None:
    frame = [field("rho", (4, 4)), field("bad", shape), field("p", (4, 4))]
    files = checkpoints(frame, frame)

    with pytest.raises(ValueError) as refusal:
        draw(entry, config(["rho", "bad", "p"]), files)

    assert str(refusal.value) == message
    # the fields ahead of it are attached and initialized; the ones after it
    # are never reached, and nothing has been drawn.
    [figure] = prepared
    assert [(kind, name) for kind, name, _ in attached(figure)] == [
        (QuadPlotComponent, "rho")
    ]
    assert figure._components[0][0].initialized
    assert figure._anim is None
    assert not figure.axes["main"].collections


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_figure_without_a_canvas_is_refused(checkpoints, unprepared, entry) -> None:
    rho = field("rho", (4, 4))
    files = checkpoints([rho], [rho])

    with pytest.raises(RuntimeError) as refusal:
        draw(entry, config(["rho"]), files)

    assert str(refusal.value) == "figure not initialized"
    [figure] = unprepared
    assert figure._components == []


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_an_undrawable_field_is_named_before_a_missing_canvas(
    checkpoints, unprepared, entry
) -> None:
    bad = field("bad", (2, 2, 2))
    files = checkpoints([bad], [bad])

    with pytest.raises(ValueError, match="field 'bad' is 3D"):
        draw(entry, config(["bad"]), files)
