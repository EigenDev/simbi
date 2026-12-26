"""
Stream plot component for visualization.

This component is a simple renderer. It expects to be given
a list of two 2D FieldData objects (U, V) and will render them
as a stream plot.

The lines are the field lines of the in-plane vector (U, V) of one
checkpoint: the integral curves of that instantaneous field, for a
velocity and a magnetic field alike. A movie redraws them from the
field of each checkpoint.
"""

from typing import List, Optional, Tuple

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.streamplot import StreamplotSet
from pydantic import ValidationInfo, field_validator

from ..config import FigureConfig
from ..types import Array, FieldData, RenderResult
from .interface import Component, ComponentProps


class StreamPlotProps(ComponentProps):
    """Properties for a stream plot component."""

    color: str = "white"
    linewidth: float = 0.5
    density: float | Tuple[float, float] = 1.0
    arrowstyle: str = "->"
    arrowsize: float = 1.0
    alpha: float = 0.6

    @field_validator("alpha")
    @classmethod
    def validate_alpha(cls, v: float, _: ValidationInfo) -> float:
        if v < 0 or v > 1:
            raise ValueError(f"Alpha must be between 0 and 1, got {v}")
        return v


class StreamPlotComponent(Component):
    """
    A simple renderer for a 2D stream plot.
    Expects list[FieldData] with [U, V] components.
    """

    def __init__(self, props: StreamPlotProps):
        self.props = props
        self._streamplot: Optional[StreamplotSet] = None
        # the arrowhead patches of the streamlines on the axes
        self._arrowheads: list[Patch] = []
        self._initialized: bool = False

    def initialize(self, fig: Figure, ax: Axes) -> None:
        self.fig = fig
        self.ax = ax
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def update(self, props: StreamPlotProps) -> None:
        """Update component properties."""
        self.props = props
        # stream plots must be fully redrawn on render

    def _validate_and_prep_data(
        self, data: List[FieldData]
    ) -> tuple[Array, Array, Array, Array]:
        """Validate data and prepare it for plotting."""
        if not data or len(data) < 2:
            raise ValueError(
                "StreamPlotComponent requires at least two fields (U, V)."
            )

        u_field, v_field = data[0], data[1]

        if u_field.ndim != 2 or v_field.ndim != 2:
            raise ValueError("StreamPlotComponent fields must be 2D.")

        # streamplot needs 1D coordinate arrays.
        # the pipeline provides pcolormesh-style "edge" coordinates, stored
        # slow axis first: on a cartesian chart the domain is (y edges, x
        # edges) and the values have shape (ny, nx). a polar chart reads the
        # domain in stored order.
        if self.ax.name == "polar":
            x, y = u_field.domain
        else:
            y, x = u_field.domain
        u_values, v_values = u_field.values, v_field.values

        # matplotlib convention: U and V are (N, M) with x of length M and y of length N
        return x, y, u_values, v_values

    def render(
        self, data: List[FieldData], style: FigureConfig
    ) -> RenderResult:
        """
        Render the stream plot.
        `data` is a *list* of FieldData objects [U, V].
        """

        if not self._initialized:
            raise RuntimeError(
                "Component not initialized. Call initialize() first."
            )

        x, y, u, v = self._validate_and_prep_data(data)

        # stream plots are static and must be cleared and redrawn
        self.cleanup()
        x = 0.5 * (x[1:] + x[:-1])
        y = 0.5 * (y[1:] + y[:-1])

        patches_before = set(self.ax.patches)
        self._streamplot = self.ax.streamplot(
            x,
            y,
            u,
            v,
            color=self.props.color,
            linewidth=self.props.linewidth,
            density=self.props.density,
            arrowstyle=self.props.arrowstyle,
            arrowsize=self.props.arrowsize,
        )
        self._streamplot.lines.set_alpha(self.props.alpha)
        # matplotlib adds each arrowhead to the axes as a patch of its own;
        # the collection it returns in `arrows` stays off the axes
        self._arrowheads = [
            patch for patch in self.ax.patches if patch not in patches_before
        ]

        return RenderResult(
            artists={"streamplot": self._streamplot},
            is_vector=True,
        )

    def cleanup(self) -> None:
        """remove the streamlines and their arrowheads from the axes."""
        if self._streamplot:
            self._streamplot.lines.remove()
        for patch in self._arrowheads:
            patch.remove()

        self._streamplot = None
        self._arrowheads = []
