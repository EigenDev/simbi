# =============================================================================
# test_magnetized_overlays.py
#
# a magnetized checkpoint carries two in-plane vectors, the velocity (v1, v2)
# and the magnetic field (b1, b2). an overlay of either one is drawn by the
# same quiver and stream components, as arrows at the cell centers or as the
# field lines of that checkpoint's in-plane field.
#
# the gates read two isothermal mhd checkpoints of a 4 by 6 cartesian grid on
# [-1, 1]^2 through the hdf5 reader. each request is made twice: through the
# `simbi plot` command, from its argument parser to the renderer, and through
# the python api. a gate compares the scalar arrays beneath the overlay, the
# position and both components of every arrow, and the direction of every
# stretch of every streamline, on the first frame and on a second frame built
# and drawn by the figure's own frame path.
#
# no movie writer runs.
# =============================================================================
import shutil
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

import h5py
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.quiver import Quiver

from simbi.cli.commands import plot as plot_command
from simbi.reader.computation import FieldComputationError
from simbi.simulation.problem import ConfigError
from simbi.viz import api, formatting
from simbi.viz.components.quad import QuadPlotComponent
from simbi.viz.components.quiver import QuiverPlotComponent, QuiverPlotProps
from simbi.viz.components.stream import StreamPlotComponent
from simbi.viz.config import PlotConfig, VisualizationConfig
from simbi.viz.figure import Figure
from simbi.viz.tests.test_isothermal import checkpoint
from simbi.viz.tests.test_vector_placement import (
    CELL,
    LEFT_UP,
    NX,
    NY,
    X_CENTERS,
    arrows,
    assert_flow,
    expected_arrows,
    streamlines,
)

SOUND_SPEEDS = (2.0, 3.0)
RHO = np.arange(NY * NX, dtype=float).reshape(NY, NX) + 1.0

# the component names of each vector, and its uniform in-plane value in the
# first and the second checkpoint
NAMES = {"velocity": ["v1", "v2"], "magnetic": ["b1", "b2"]}
UNIFORM = {
    "velocity": ((-3.0, 4.0), (7.0, -8.0)),
    "magnetic": ((2.0, -1.0), (-4.0, 3.0)),
}
KINDS = list(NAMES)
ROUTES = ["command", "python"]
OVERLAYS = {"quiver": QuiverPlotComponent, "stream": StreamPlotComponent}


def magnetized_checkpoint(folder, cs: float, velocity, magnetic) -> str:
    """an isothermal mhd checkpoint whose owned cells carry the in-plane
    velocity and magnetic field given, each a pair of scalars or of arrays.

    the magnetic datasets take the halo width and halo value of the density,
    and the field has no component out of the plane."""
    folder.mkdir()
    checkpoint(folder, regime="imhd", cs=cs, ndim=2)
    path = folder / "isothermal.h5"
    with h5py.File(path, "r+") as file:
        primitives = file["level_0/partition_0/hydro/primitives"]
        for name, component in zip(("v1", "v2"), velocity):
            primitives[name][1:-1, 1:-1] = component
        for name, component in zip(("b1", "b2", "b3"), (*magnetic, 0.0)):
            owned = np.broadcast_to(np.asarray(component, dtype=float), (NY, NX))
            primitives[name] = np.pad(owned, 1, constant_values=99.0)
    return str(path)


def frames_of(kind: str, first, second) -> tuple[dict, dict]:
    """the two checkpoints' vectors: `kind` takes `first` then `second`, and
    the other vector keeps its uniform values."""
    return tuple(
        {**{other: UNIFORM[other][index] for other in KINDS}, kind: value}
        for index, value in enumerate((first, second))
    )


# both vectors uniform in both checkpoints
UNIFORM_FRAMES = frames_of("velocity", *UNIFORM["velocity"])


@pytest.fixture
def movie(tmp_path):
    """writes the two checkpoints of a movie and returns their paths."""

    def write(frames=UNIFORM_FRAMES) -> list[str]:
        return [
            magnetized_checkpoint(
                tmp_path / f"frame_{index}", cs, vectors["velocity"], vectors["magnetic"]
            )
            for index, (cs, vectors) in enumerate(zip(SOUND_SPEEDS, frames))
        ]

    return write


def total_pressure(cs: float, magnetic) -> np.ndarray:
    """gas plus magnetic pressure of the isothermal gas: cs^2 rho + |b|^2 / 2."""
    b1, b2 = (np.asarray(component, dtype=float) for component in magnetic)
    return cs**2 * RHO + 0.5 * (b1**2 + b2**2)


# --- the two routes to a figure --------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    """the figures and requests of every `api.plot` and `api.animate` call.

    the command returns nothing, so its figure is taken where the command
    hands its parsed request to the api. matplotlib warns when an animation
    is collected before its canvas has been drawn, so each one is drawn when
    the gate ends."""
    calls: list[tuple[str, dict, Figure]] = []

    def recording(entry: str):
        call = getattr(api, entry)

        def record(*args, **kwargs) -> Figure:
            figure = call(*args, **kwargs)
            calls.append((entry, kwargs, figure))
            return figure

        return record

    for entry in ("plot", "animate"):
        monkeypatch.setattr(api, entry, recording(entry))

    yield calls
    for _, _, figure in calls:
        if figure._anim is not None:
            figure.fig.canvas.draw()


def through_the_command(
    recorded,
    files,
    fields,
    vectors,
    vector_type,
    skip: Optional[int],
    animate: bool,
    plot_options: dict,
) -> Figure:
    """run `simbi plot` on its own argument parser and return the figure the
    command drew."""
    parser = ArgumentParser()
    plot_command.setup_parser(parser.add_subparsers())
    arguments = ["plot", *files, "--fields", *fields, "--no-show"]
    arguments += ["--vector-type", vector_type]
    if vectors is not None:
        arguments += ["--vector-fields", *vectors]
    if animate:
        arguments += ["--animate"]
    if skip is not None:
        arguments += ["--props", f"quiver.skip={skip}"]
    for option, value in plot_options.items():
        arguments += [f"--{option.replace('_', '-')}", str(value)]

    namespace = parser.parse_args(arguments)
    namespace.func(namespace)

    [(entry, request, figure)] = recorded
    assert entry == ("animate" if animate else "plot")
    assert request["fields"] == list(fields)
    assert request["vector_fields"] == vectors
    assert request["vector_type"] == vector_type
    return figure


def through_python(
    recorded,
    files,
    fields,
    vectors,
    vector_type,
    skip: Optional[int],
    animate: bool,
    plot_options: dict,
) -> Figure:
    """the same request made of the python api."""
    props = {} if skip is None else {"quiver": QuiverPlotProps(skip=skip)}
    return (api.animate if animate else api.plot)(
        VisualizationConfig(
            plot=PlotConfig(
                plot_type="multidim", fields=list(fields), ndim=2, **plot_options
            )
        ),
        files if animate else files[0],
        list(fields),
        vector_fields=vectors,
        vector_type=vector_type,
        component_props=props,
        show=False,
    )


@pytest.fixture(params=ROUTES)
def overlay(request, recorded):
    """draws scalar panels and a vector overlay by one of the two routes.

    `vectors` of None leaves the overlay out. `skip` samples every skip-th
    arrow; None leaves the quiver at its default of every fifth. the plot
    options are the command's `--norm` and `--color-scale`, which are the
    fields of the same names on the plot config."""
    route = through_the_command if request.param == "command" else through_python

    def draw(
        files, fields, vectors, vector_type, skip=None, animate=True, **plot_options
    ) -> Figure:
        return route(
            recorded, files, fields, vectors, vector_type, skip, animate, plot_options
        )

    return draw


def advance(figure: Figure, path: str) -> None:
    """build and draw the next frame as the animation does."""
    figure._animate_frame(path, figure._field_frame_data, full=False)
    assert figure._frame_failures == 0


# --- what a frame shows ------------------------------------------------------


def assert_attached(figure: Figure, fields, vectors, vector_type) -> None:
    *panels, (component, pair) = figure._components
    assert [(type(panel), payload.name) for panel, payload in panels] == [
        (QuadPlotComponent, name) for name in fields
    ]
    assert type(component) is OVERLAYS[vector_type]
    assert [field.name for field in pair] == list(vectors)


def assert_panel_arrays(figure: Figure, expected) -> None:
    """the scalar panels hold the arrays given, in order, with one colorbar
    axes apiece."""
    drawn = [
        np.asarray(artist.get_array()).ravel()
        for artist in figure.axes["main"].collections
        if not isinstance(artist, (Quiver, LineCollection))
        and artist.get_array() is not None
    ]
    assert len(drawn) == len(expected)
    for array, wanted in zip(drawn, expected):
        np.testing.assert_array_equal(array, np.ravel(wanted))
    assert len(figure.fig.axes) == 1 + len(expected)


def assert_panels(figure: Figure, fields, cs: float, magnetic) -> None:
    """each scalar panel holds its quantity, with one colorbar axes apiece."""
    quantities = {"rho": RHO, "ptot": total_pressure(cs, magnetic)}
    assert_panel_arrays(figure, [quantities[name] for name in fields])


def uniform(pair) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.full((NY, NX), component) for component in pair)


def assert_field_lines(figure: Figure, pair) -> None:
    """every stretch of every streamline points along the uniform vector
    `pair`, and the line set lies within the grid.

    a field line of a uniform field is straight, so the cross product of a
    stretch with the vector vanishes to roundoff: at most 1.2e-13 of the
    product of their lengths on these fixtures, whose shortest stretch is
    3.7e-4. the bound of 1e-9 sits four decades above that and nine below
    the order-one value a swap of the components or of the axes produces."""
    middle, step = streamlines(figure)
    vector = np.asarray(pair, dtype=float)

    assert len(step) > 0
    assert np.abs(middle).max() <= 1.0
    along = step @ vector
    across = step[:, 0] * vector[1] - step[:, 1] * vector[0]
    scale = np.hypot(step[:, 0], step[:, 1]) * np.hypot(*vector)
    assert (along > 0.0).all()
    assert np.abs(across / scale).max() < 1e-9


# --- arrows ------------------------------------------------------------------


@pytest.mark.parametrize("fields", [["rho", "ptot"], ["rho"]], ids=["two-panels", "density"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_quiver_movie_draws_the_vector_of_each_frame(movie, overlay, kind, fields) -> None:
    files = movie()

    figure = overlay(files, fields, NAMES[kind], "quiver", skip=1)

    assert_attached(figure, fields, NAMES[kind], "quiver")
    assert figure._frame_failures == 0
    for index, (cs, pair) in enumerate(zip(SOUND_SPEEDS, UNIFORM[kind])):
        if index:
            advance(figure, files[index])
        assert_panels(figure, fields, cs, UNIFORM["magnetic"][index])
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*uniform(pair), skip=1), atol=1e-12
        )


@pytest.mark.parametrize("skip", [1, 2, None], ids=["every-cell", "every-second", "default"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_quiver_movie_places_each_cell_vector_at_its_center(
    movie, overlay, kind, skip
) -> None:
    first, second = (CELL, -CELL), (CELL + 100.0, CELL - 100.0)
    files = movie(frames_of(kind, first, second))
    sampled = 5 if skip is None else skip

    figure = overlay(files, ["rho"], NAMES[kind], "quiver", skip=skip)

    assert figure._frame_failures == 0
    np.testing.assert_allclose(
        arrows(figure), expected_arrows(*first, skip=sampled), atol=1e-12
    )
    if skip == 1:
        assert len(set(arrows(figure)[:, 0])) == NX
        assert len(set(arrows(figure)[:, 1])) == NY

    advance(figure, files[1])

    np.testing.assert_allclose(
        arrows(figure), expected_arrows(*second, skip=sampled), atol=1e-12
    )


# --- field lines -------------------------------------------------------------


@pytest.mark.parametrize("fields", [["rho", "ptot"], ["rho"]], ids=["two-panels", "density"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_stream_movie_follows_the_vector_of_each_frame(movie, overlay, kind, fields) -> None:
    files = movie()

    figure = overlay(files, fields, NAMES[kind], "stream")

    assert_attached(figure, fields, NAMES[kind], "stream")
    assert figure._frame_failures == 0
    for index, (cs, pair) in enumerate(zip(SOUND_SPEEDS, UNIFORM[kind])):
        if index:
            advance(figure, files[index])
        assert_panels(figure, fields, cs, UNIFORM["magnetic"][index])
        assert_field_lines(figure, pair)


@pytest.mark.parametrize("kind", KINDS)
def test_a_stream_movie_reads_each_side_of_the_grid(movie, overlay, kind) -> None:
    ones = np.ones((NY, NX))
    files = movie(frames_of(kind, (ones, LEFT_UP), (ones, -LEFT_UP)))

    figure = overlay(files, ["rho"], NAMES[kind], "stream")

    assert figure._frame_failures == 0
    assert_flow(figure, left_sign=1.0)
    arrowheads = len(figure.axes["main"].patches)
    assert arrowheads > 0

    advance(figure, files[1])

    # one line set remains, all of it following the second frame's vector
    assert_flow(figure, left_sign=-1.0)

    advance(figure, files[0])

    assert_flow(figure, left_sign=1.0)
    assert len(figure.axes["main"].patches) == arrowheads


# --- a single checkpoint -----------------------------------------------------


@pytest.mark.parametrize("vector_type", list(OVERLAYS))
@pytest.mark.parametrize("kind", KINDS)
def test_a_still_overlay_draws_the_vector_of_its_checkpoint(
    movie, overlay, kind, vector_type
) -> None:
    files = movie()
    pair = UNIFORM[kind][0]

    figure = overlay(
        files[:1], ["rho", "ptot"], NAMES[kind], vector_type, skip=1, animate=False
    )

    assert_attached(figure, ["rho", "ptot"], NAMES[kind], vector_type)
    assert_panels(figure, ["rho", "ptot"], SOUND_SPEEDS[0], UNIFORM["magnetic"][0])
    if vector_type == "quiver":
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*uniform(pair), skip=1), atol=1e-12
        )
    else:
        assert_field_lines(figure, pair)


# --- normalization -----------------------------------------------------------
#
# `--norm` divides each scalar panel by a number or by that panel's own
# extremum. a vector overlay keeps the units of the checkpoint: its two
# components share one direction, which a divisor per component would turn.


def normalized(array: np.ndarray, norm: str) -> np.ndarray:
    """a scalar panel under `--norm`: divided by its own extremum, or by the
    number given."""
    if norm == "max":
        return array / float(np.max(array))
    if norm == "min":
        return array / float(np.min(array))
    return array / float(norm)


@pytest.mark.parametrize("norm", ["max", "min", "2"])
def test_a_norm_divides_the_scalar_panels_and_leaves_the_arrows(movie, overlay, norm) -> None:
    files = movie()

    figure = overlay(
        files, ["rho", "ptot"], NAMES["magnetic"], "quiver", skip=1, norm=norm
    )

    assert figure._frame_failures == 0
    for index, (cs, pair) in enumerate(zip(SOUND_SPEEDS, UNIFORM["magnetic"])):
        if index:
            advance(figure, files[index])
        assert_panel_arrays(
            figure,
            [normalized(RHO, norm), normalized(total_pressure(cs, pair), norm)],
        )
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*uniform(pair), skip=1), atol=1e-12
        )


@pytest.mark.parametrize("norm", ["max", "-2"])
def test_a_norm_leaves_the_field_lines_along_the_vector(movie, overlay, norm) -> None:
    files = movie()

    figure = overlay(files, ["rho"], NAMES["magnetic"], "stream", norm=norm)

    assert figure._frame_failures == 0
    for index, pair in enumerate(UNIFORM["magnetic"]):
        if index:
            advance(figure, files[index])
        assert_panel_arrays(figure, [normalized(RHO, norm)])
        assert_field_lines(figure, pair)


def test_a_norm_draws_a_vector_with_a_vanishing_component(movie, overlay) -> None:
    # the second component vanishes in the first checkpoint and the first in
    # the second, while the density beneath has a maximum of 24 in both.
    first, second = (2.0, 0.0), (0.0, -3.0)
    files = movie(frames_of("magnetic", first, second))

    figure = overlay(files, ["rho"], NAMES["magnetic"], "quiver", skip=1, norm="max")

    assert figure._frame_failures == 0
    for index, pair in enumerate((first, second)):
        if index:
            advance(figure, files[index])
        assert_panel_arrays(figure, [normalized(RHO, "max")])
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*uniform(pair), skip=1), atol=1e-12
        )


def test_a_quantity_is_normalized_as_a_panel_and_stored_as_a_component(
    movie, overlay
) -> None:
    # b1 is a scalar panel and the first vector component at once. it is
    # positive in the first checkpoint and negative in the second, where its
    # maximum is -1.
    first, second = (CELL + 1.0, -(CELL + 1.0)), (-(CELL + 1.0), CELL + 1.0)
    files = movie(frames_of("magnetic", first, second))

    figure = overlay(
        files, ["rho", "b1"], NAMES["magnetic"], "quiver", skip=1, norm="max"
    )

    assert figure._frame_failures == 0
    for index, pair in enumerate((first, second)):
        if index:
            advance(figure, files[index])
        assert_panel_arrays(
            figure, [normalized(RHO, "max"), normalized(pair[0], "max")]
        )
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*pair, skip=1), atol=1e-12
        )


def test_a_norm_leaves_a_sliced_overlay_in_checkpoint_units(tmp_path) -> None:
    # a 2 by 4 by 6 isothermal box on [-1, 1]^3 cut at x2 = 0. the plane holds
    # x1 across and x3 up, and every cell moves with (v1, v3) = (-3, 12).
    _, rho = checkpoint(tmp_path, ndim=3)
    plane = rho[:, 2, :]

    figure = api.plot(
        VisualizationConfig(
            plot=PlotConfig(
                plot_type="multidim",
                fields=["rho"],
                ndim=3,
                slice={"x2": 0.0},
                norm="max",
            )
        ),
        str(tmp_path / "isothermal.h5"),
        ["rho"],
        vector_fields=["v1", "v3"],
        component_props={"quiver": QuiverPlotProps(skip=1)},
        show=False,
    )

    assert_panel_arrays(figure, [normalized(plane, "max")])
    across, up = np.meshgrid(X_CENTERS, [-0.5, 0.5])
    np.testing.assert_allclose(
        arrows(figure),
        np.column_stack(
            [across.ravel(), up.ravel(), np.full(12, -3.0), np.full(12, 12.0)]
        ),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "fields,norm,refusal,message",
    [
        pytest.param(
            ["rho"], "0", ConfigError, "--norm 0 requires a finite, nonzero divisor",
            id="zero",
        ),
        pytest.param(
            ["rho"], "half", ValueError,
            "--norm must be a number, 'max', or 'min'; got 'half'",
            id="not-a-number",
        ),
        pytest.param(
            ["rho", "b3"], "max", ConfigError,
            "--norm max requires a finite, nonzero divisor",
            id="panel-with-a-zero-maximum",
        ),
    ],
)
def test_an_unusable_scalar_divisor_is_refused(
    movie, overlay, fields, norm, refusal, message
) -> None:
    files = movie()

    with pytest.raises(refusal) as raised:
        overlay(files, fields, NAMES["magnetic"], "quiver", norm=norm)

    assert str(raised.value) == message


# --- a checkpoint that cannot supply a frame -------------------------------------
#
# a readable checkpoint that lacks a requested quantity ends the movie with
# the quantity named. a checkpoint that cannot be read at all is reported and
# passed over, and the movie goes on from the next one.


def without(path: str, name: str) -> str:
    """a copy of the checkpoint at `path` that holds no primitive `name`."""
    copy = Path(path).with_name(f"without_{name}.h5")
    shutil.copyfile(path, copy)
    with h5py.File(copy, "r+") as file:
        del file[f"level_0/partition_0/hydro/primitives/{name}"]
    return str(copy)


def truncated(path: str) -> str:
    """the first half of the bytes of the checkpoint at `path`."""
    copy = Path(path).with_name("truncated.h5")
    content = Path(path).read_bytes()
    copy.write_bytes(content[: len(content) // 2])
    return str(copy)


@pytest.mark.parametrize(
    "missing,vector_type", [("b1", "quiver"), ("b2", "quiver"), ("b2", "stream")]
)
def test_a_movie_stops_on_a_checkpoint_without_a_vector_component(
    movie, overlay, missing, vector_type
) -> None:
    first, second = movie()
    files = [first, without(second, missing)]
    pair = UNIFORM["magnetic"][0]

    figure = overlay(files, ["rho"], NAMES["magnetic"], vector_type, skip=1)

    with pytest.raises(
        FieldComputationError, match=f"field '{missing}' is not available"
    ):
        figure._animate_frame(files[1], figure._field_frame_data, full=False)

    # the first frame stays as drawn
    if vector_type == "quiver":
        np.testing.assert_allclose(
            arrows(figure), expected_arrows(*uniform(pair), skip=1), atol=1e-12
        )
    else:
        assert_field_lines(figure, pair)


def test_a_movie_stops_on_a_checkpoint_without_a_scalar(movie, overlay) -> None:
    first, second = movie()
    files = [first, without(second, "b2")]

    # each frame takes its own color scale, so the first reading of the
    # second checkpoint is the building of its frame
    figure = overlay(files, ["rho", "b2"], None, "quiver", color_scale="frame")

    with pytest.raises(FieldComputationError, match="field 'b2' is not available"):
        figure._animate_frame(files[1], figure._field_frame_data, full=False)

    assert_panel_arrays(figure, [RHO, np.full((NY, NX), UNIFORM["magnetic"][0][1])])


def test_the_color_sweep_refuses_a_checkpoint_without_a_scalar(movie, overlay) -> None:
    first, second = movie()
    files = [first, without(second, "b2")]

    # the sweep of the sequence reads every checkpoint before the first frame
    with pytest.raises(FieldComputationError, match="field 'b2' is not available"):
        overlay(files, ["rho", "b2"], None, "quiver", color_scale="sequence")


def test_a_truncated_checkpoint_is_reported_and_the_movie_goes_on(
    movie, recorded, monkeypatch
) -> None:
    # the command reads the dimensions of every checkpoint while it builds
    # its config, so a truncated one reaches a frame through the python api.
    first, second = movie()
    files = [first, truncated(second), second]
    figure = through_python(
        recorded,
        files,
        ["rho"],
        NAMES["magnetic"],
        "quiver",
        skip=1,
        animate=True,
        plot_options={"color_scale": "frame"},
    )
    # a failure is reported once per process; this gate starts from none
    monkeypatch.setattr(formatting, "_WARNED", set())

    with pytest.warns(UserWarning, match="animation frame failed: .*failed to read"):
        figure._animate_frame(files[1], figure._field_frame_data, full=False)

    assert figure._frame_failures == 1
    np.testing.assert_allclose(
        arrows(figure),
        expected_arrows(*uniform(UNIFORM["magnetic"][0]), skip=1),
        atol=1e-12,
    )

    advance(figure, files[2])

    np.testing.assert_allclose(
        arrows(figure),
        expected_arrows(*uniform(UNIFORM["magnetic"][1]), skip=1),
        atol=1e-12,
    )
