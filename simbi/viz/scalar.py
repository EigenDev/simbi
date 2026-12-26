# =============================================================================
# scalar.py
#
# turns prepared scalar fields into the components that draw them.
# each field takes one component, chosen by what the field is:
# - a composed polygon set takes the polygon component
# - a one-dimensional field takes the line component
# - a two-dimensional field takes the polygon or the quad component,
#   according to the rendering choice
# the panel props give each quantity on a shared chart its own colormap,
# then a color scale swept over a sequence, then the styling requested
# for that quantity.
#
# usage:
#   attach_scalar_components(
#       figure, final_fields, npanels, use_polygons, component_props
#   )
# =============================================================================
from typing import Optional, Sequence

from .components.interface import Component, ComponentProps
from .components.line import LinePlotComponent
from .components.polygons import PolygonPlotComponent
from .components.quad import QuadPlotComponent
from .figure import Figure
from .props_registry import PROPS_REGISTRY, get_props
from .types import FieldData, PolygonData

# colormaps handed to successive panels of a shared chart. two quantities that
# share a chart and a colormap read as one field, so each panel takes a
# different one; they are perceptually uniform, so the structure a panel shows
# is the structure its data holds.
PANEL_CMAPS = ("viridis", "magma", "cividis", "plasma")


def _panel_cmap(base: str, index: int) -> str:
    """the default colormap for panel `index`.

    the first panel keeps the configured map and the rest take distinct ones."""
    if index == 0:
        return base
    alternatives = [cmap for cmap in PANEL_CMAPS if cmap != base]
    return alternatives[(index - 1) % len(alternatives)]


def _panel_props(
    component_props: Optional[dict[str, ComponentProps]],
    key: str,
    default_factory,
    field_name: str,
    index: int,
    npanels: int,
    color_ranges: Optional[dict] = None,
) -> ComponentProps:
    """props for the panel drawing `field_name`.

    the shared component props carry a distinct colormap per panel, then a
    colour scale swept over the sequence if one was taken, then whatever the
    user asked for that specific quantity: two quantities on one chart rarely
    want the same scaling, and an explicit request outranks anything derived
    from the data."""
    from .pipeline.panels import base_field_name

    quantity = base_field_name(field_name)
    props = get_props(component_props, key, default_factory)

    if npanels > 1:
        props = props.model_copy(
            update={"cmap": _panel_cmap(props.cmap, index)}
        )

    swept = (color_ranges or {}).get(quantity)
    if swept is not None and not _has_color_range(props):
        props = props.model_copy(update={"color_range": swept})

    override = (component_props or {}).get(f"{key}:{quantity}")
    if override is not None:
        props = props.model_copy(
            update={
                name: getattr(override, name)
                for name in override.model_fields_set
            }
        )

    return props


def _has_color_range(props: ComponentProps) -> bool:
    """whether the caller pinned the colour scale themselves."""
    color_range = getattr(props, "color_range", None)
    return color_range is not None and (
        color_range.min is not None or color_range.max is not None
    )


def scalar_component(
    field_data: FieldData | PolygonData,
    panel: int,
    npanels: int,
    use_polygons: bool,
    component_props: Optional[dict[str, ComponentProps]],
    color_ranges: Optional[dict] = None,
) -> Component:
    """the component that draws `field_data` in panel `panel`.

    a composed polygon set is recognized by its type ahead of any reading of
    its dimension."""
    component_cls: type
    if isinstance(field_data, PolygonData):
        key, component_cls = "polygon", PolygonPlotComponent
    elif field_data.ndim == 1:
        return LinePlotComponent(
            get_props(component_props, "line", PROPS_REGISTRY["line"])
        )
    elif field_data.ndim == 2 and use_polygons:
        key, component_cls = "polygon", PolygonPlotComponent
    elif field_data.ndim == 2:
        key, component_cls = "quad", QuadPlotComponent
    elif field_data.ndim == 3:
        raise ValueError(
            f"field '{field_data.name}' is 3D. use --slice to reduce."
        )
    else:
        raise ValueError(
            f"field '{field_data.name}' has unsupported ndim={field_data.ndim}"
        )

    return component_cls(
        _panel_props(
            component_props,
            key,
            PROPS_REGISTRY[key],
            field_data.name,
            panel,
            npanels,
            color_ranges,
        )
    )


def attach_scalar_components(
    figure: Figure,
    final_fields: Sequence[FieldData | PolygonData],
    npanels: int,
    use_polygons: bool,
    component_props: Optional[dict[str, ComponentProps]],
    color_ranges: Optional[dict] = None,
) -> None:
    """initialize one component per field on the main axes and attach it with
    its field, in field order.

    `color_ranges` maps a quantity to the color scale swept over a sequence;
    a still plot passes none and each panel scales to its own data."""
    for panel, field_data in enumerate(final_fields):
        component = scalar_component(
            field_data, panel, npanels, use_polygons, component_props, color_ranges
        )

        if figure.fig is None:
            raise RuntimeError("figure not initialized")

        component.initialize(figure.fig, figure.axes["main"])
        figure.add_component(component, field_data)
