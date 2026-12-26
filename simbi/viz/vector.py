# =============================================================================
# vector.py
#
# prepares the two components of a vector overlay and attaches the component
# that draws them. a still plot and every frame of a movie take the pair from
# one preparation:
# - the request names exactly two components, (vi, vj), in drawing order
# - a component is every level of the field carrying exactly that name; the
#   levels are squashed onto the root grid, so a component is one mesh field
#   whatever the scalar panels beneath it are drawn as
# - a component absent from the checkpoint is refused by name
# - the pair keeps the units of the checkpoint: the plot's normalization
#   divides the scalar panels alone, and the quiver `scale` prop sets the
#   drawn length of the arrows
#
# usage:
#   pair = vector_pair(sim_data, ["v1", "v2"], config)
#   attach_vector_component(figure, pair, "quiver", component_props)
# =============================================================================
from typing import Optional, Sequence

from simbi.reader.adapter import SimData
from simbi.simulation.problem import ConfigError

from .components.interface import Component, ComponentProps
from .components.quiver import QuiverPlotComponent
from .components.stream import StreamPlotComponent
from .config import VisualizationConfig
from .figure import Figure
from .props_registry import PROPS_REGISTRY, get_props
from .types import FieldData


def vector_pair(
    sim_data: SimData,
    vector_fields: Sequence[str],
    config: VisualizationConfig,
) -> list[FieldData]:
    """the (vi, vj) mesh fields of one checkpoint, in the order requested."""
    from .pipeline.panels import base_field_name
    from .pipeline.plot_data import create_plot_data
    from .pipeline.transforms import _compose_pcolormesh

    if len(vector_fields) != 2:
        raise ValueError(
            f"--vector-fields needs exactly 2 component names (vi, vj); got "
            f"{len(vector_fields)}: {list(vector_fields)}"
        )

    # a divisor taken per field would scale the two components apart and
    # turn the vector, so the pair is prepared with the normalization unset;
    # the slice and every other plot setting carry over.
    in_checkpoint_units = config.model_copy(
        update={"plot": config.plot.model_copy(update={"norm": None})}
    )
    prepared = create_plot_data(
        sim_data, vector_fields, in_checkpoint_units
    ).fields

    pair = []
    for name in vector_fields:
        levels = [
            level for level in prepared if base_field_name(level.name) == name
        ]
        if not levels:
            raise ConfigError(
                f"vector component '{name}' is absent from the checkpoint;"
                f" it holds {[level.name for level in prepared]}"
            )
        pair.append(_compose_pcolormesh(levels))

    return pair


def attach_vector_component(
    figure: Figure,
    pair: list[FieldData],
    vector_type: str,
    component_props: Optional[dict[str, ComponentProps]],
) -> None:
    """initialize the quiver or stream component on the main axes and attach
    it with the pair it draws."""
    component: Component
    if vector_type == "quiver":
        component = QuiverPlotComponent(
            get_props(component_props, "quiver", PROPS_REGISTRY["quiver"])
        )
    else:
        component = StreamPlotComponent(
            get_props(component_props, "stream", PROPS_REGISTRY["stream"])
        )

    if figure.fig is None:
        raise RuntimeError("figure not initialized")

    component.initialize(figure.fig, figure.axes["main"])
    figure.add_component(component, pair)
