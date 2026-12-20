# =============================================================================
# chart.py
#
# the coordinate chart of a checkpoint: which coordinate each grid axis runs
# along, which coordinate each stored vector component belongs to, where the
# cell coordinates sit, and the flat differential operators of the chart.
#
# conventions of the stored data, on every regime:
# - coordinates are numbered in the order (x, y, z), (R, phi, z), (r, theta, phi)
# - a grid of fewer than three axes runs along the leading coordinates, except
#   the cylindrical (R, z) plane, whose second grid axis runs along z
# - arrays are stored with the first grid axis last: shape (n3, n2, n1)
# - a vector stored with three components (v1, v2, v3 or b1, b2, b3) is in
#   coordinate order; a vector stored with one component per grid axis holds
#   the component along each grid axis in turn
# - on a flat background the components are physical (orthonormal) ones; on a
#   curved background they are contravariant components in the coordinate
#   basis, and frames.py holds the metric that contracts them
#
# usage:
#   chart = chart_of(metadata.dimensions, metadata.coord_system, metadata.cyl_plane)
#   v = embed(chart, [v1, v2])                 # three slots in coordinate order
#   q = coordinates(chart, mesh)               # three broadcastable coordinates
#   div = divergence(chart, mesh, v)
#   omega = curl(chart, mesh, v)
# =============================================================================
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]

SYSTEMS = ("cartesian", "cylindrical", "spherical")
COORDINATE_NAMES = {
    "cartesian": ("x", "y", "z"),
    "cylindrical": ("R", "phi", "z"),
    "spherical": ("r", "theta", "phi"),
}
# the value of a coordinate the grid does not run along: the plane z = 0, the half-plane
# phi = 0 and the equator theta = pi / 2
UNGRIDDED = {
    "cartesian": (0.0, 0.0, 0.0),
    "cylindrical": (0.0, 0.0, 0.0),
    "spherical": (0.0, 0.5 * np.pi, 0.0),
}


@dataclass(frozen=True)
class chart_t:
    """a coordinate system and the coordinate each grid axis runs along."""

    system: str
    grid_axes: tuple[int, ...]

    @property
    def ndim(self) -> int:
        return len(self.grid_axes)

    def storage_axis(self, coordinate: int) -> Optional[int]:
        """the array axis a coordinate varies along; None for a coordinate off the grid."""
        if coordinate not in self.grid_axes:
            return None
        return self.ndim - 1 - self.grid_axes.index(coordinate)

    def describe(self) -> str:
        names = COORDINATE_NAMES[self.system]
        return f"{self.system} ({', '.join(names[c] for c in self.grid_axes)})"


def system_of(coord_system: str) -> str:
    """the coordinate system of a stored coord_system name; the three cylindrical names
    (cylindrical, axis_cylindrical, planar_cylindrical) are one system."""
    for system in SYSTEMS:
        if system in coord_system:
            return system
    raise ValueError(f"unknown coordinate system {coord_system!r}")


def chart_of(dimensions: int, coord_system: str, cyl_plane: str = "") -> Optional[chart_t]:
    """
    the chart of a checkpoint from its metadata.

    a two-axis cylindrical grid is the (R, z) plane or the (R, phi) disk, named by the
    attribute cyl_plane or by the coord_system planar_cylindrical. `None` for a two-axis
    cylindrical file that names neither.
    """
    system = system_of(coord_system)
    if system == "cylindrical" and dimensions == 2:
        plane = cyl_plane or ("rphi" if coord_system == "planar_cylindrical" else "")
        axes = {"rz": (0, 2), "rphi": (0, 1)}.get(plane)
        return None if axes is None else chart_t(system, axes)
    return chart_t(system, tuple(range(dimensions)))


def vector_slots(chart: chart_t, count: int) -> tuple[int, ...]:
    """the coordinate of each of `count` stored vector components, in stored order."""
    if count == 3:
        return (0, 1, 2)
    if count == chart.ndim:
        return chart.grid_axes
    raise ValueError(
        f"a vector of {count} components on the {chart.describe()} grid: the stored "
        f"layouts hold three components or one per grid axis"
    )


def embed(chart: chart_t, components: Sequence[Array]) -> list[Array]:
    """a stored vector as three components in coordinate order, zero where none is stored."""
    slots = vector_slots(chart, len(components))
    out = [np.zeros_like(np.asarray(components[0], dtype=float)) for _ in range(3)]
    for slot, component in zip(slots, components):
        out[slot] = np.asarray(component)
    return out


def _edges(chart: chart_t, mesh: Any, coordinate: int) -> Array:
    """the cell edges along a gridded coordinate."""
    return getattr(mesh, ("x1v", "x2v", "x3v")[chart.grid_axes.index(coordinate)])


def _along(chart: chart_t, values: Array, coordinate: int) -> Array:
    """a one-axis array reshaped to broadcast along the storage axis of its coordinate."""
    shape = [1] * chart.ndim
    shape[chart.storage_axis(coordinate)] = -1
    return np.asarray(values).reshape(shape)


def _centroid(system: str, coordinate: int, lo: Array, hi: Array) -> Array:
    """the volume-weighted mean of a coordinate over a cell: the mean under the measure
    R dR on the cylindrical radius, r^2 dr on the spherical radius and sin(theta) dtheta
    on the polar angle; the midpoint on every other coordinate."""
    if system == "cylindrical" and coordinate == 0:
        return (2.0 / 3.0) * (hi**3 - lo**3) / (hi**2 - lo**2)
    if system == "spherical" and coordinate == 0:
        return 0.75 * (hi**4 - lo**4) / (hi**3 - lo**3)
    if system == "spherical" and coordinate == 1:
        return ((np.sin(hi) - hi * np.cos(hi)) - (np.sin(lo) - lo * np.cos(lo))) / (np.cos(lo) - np.cos(hi))
    return 0.5 * (lo + hi)


def coordinates(chart: chart_t, mesh: Any, sample: str = "midpoint") -> tuple[Array, Array, Array]:
    """
    the three coordinates of the cells, each broadcastable against a cell array.

    `sample` is "midpoint", the middle of each cell, or "centroid", its volume-weighted
    mean. a coordinate off the grid is its constant `UNGRIDDED` value.
    """
    if sample not in ("midpoint", "centroid"):
        raise ValueError(f"sample must be 'midpoint' or 'centroid', got {sample!r}")
    out = []
    for coordinate in range(3):
        if coordinate not in chart.grid_axes:
            out.append(np.full((1,) * chart.ndim, UNGRIDDED[chart.system][coordinate]))
            continue
        edges = _edges(chart, mesh, coordinate)
        lo, hi = edges[:-1], edges[1:]
        centers = 0.5 * (lo + hi) if sample == "midpoint" else _centroid(chart.system, coordinate, lo, hi)
        out.append(_along(chart, centers, coordinate))
    return out[0], out[1], out[2]


def scale_factors(chart: chart_t, q: Sequence[Array]) -> tuple[Any, Any, Any]:
    """the scale factors (h1, h2, h3) of the flat chart: the length of a unit step of each
    coordinate."""
    if chart.system == "cylindrical":
        return 1.0, q[0], 1.0
    if chart.system == "spherical":
        return 1.0, q[0], q[0] * np.sin(q[1])
    return 1.0, 1.0, 1.0


def _measure(system: str, coordinate: int, power: int, q: Array) -> tuple[Any, Array]:
    """a weight w(q) along a coordinate and its antiderivative: the cylindrical or
    spherical radius to a power, or the sine of the polar angle."""
    if power == 0:
        return 1.0, q
    if coordinate == 0 and system in ("cylindrical", "spherical"):
        return q**power, q ** (power + 1) / (power + 1)
    if coordinate == 1 and system == "spherical" and power == 1:
        return np.sin(q), -np.cos(q)
    raise ValueError(f"no weight of power {power} along coordinate {coordinate} of the {system} chart")


def weighted_derivative(chart: chart_t, mesh: Any, field: Array, coordinate: int, power: int = 0) -> Array:
    """
    (1 / w) d(w f) / dq along a coordinate, at the cell midpoints, with w the weight of
    `_measure`: second-order differences of w f against the antiderivative of w.

    differencing against the antiderivative makes the result exact for f proportional to
    q where w is a power of q, which is the uniform expansion and the rigid rotation.
    zero along a coordinate the grid does not run along, where the state is symmetric.
    """
    axis = chart.storage_axis(coordinate)
    field = np.asarray(field)
    if axis is None:
        return np.zeros_like(field, dtype=float)
    edges = _edges(chart, mesh, coordinate)
    centers = 0.5 * (edges[1:] + edges[:-1])
    weight, measure = _measure(chart.system, coordinate, power, centers)
    if power == 0:
        return np.gradient(field, measure, axis=axis)
    return np.gradient(field * _along(chart, weight, coordinate), measure, axis=axis)


# the power of the coordinate in the product of the other two scale factors, which
# weights a vector component inside the divergence: R along the cylindrical radius,
# r^2 along the spherical radius, sin(theta) along the polar angle
_DIVERGENCE_POWER = {
    "cartesian": (0, 0, 0),
    "cylindrical": (1, 0, 0),
    "spherical": (2, 1, 0),
}


def divergence(chart: chart_t, mesh: Any, vector: Sequence[Array]) -> Array:
    """
    the divergence of a vector of physical components on the flat chart,
    sum_c (1 / h_c) (1 / w_c) d(w_c v_c) / dq_c:
      cartesian    dvx/dx + dvy/dy + dvz/dz
      cylindrical  (1/R) d(R v_R)/dR + (1/R) dv_phi/dphi + dv_z/dz
      spherical    (1/r^2) d(r^2 v_r)/dr + (1/(r sin)) d(sin v_theta)/dtheta
                   + (1/(r sin)) dv_phi/dphi
    """
    h = scale_factors(chart, coordinates(chart, mesh))
    total = None
    for coordinate in chart.grid_axes:
        power = _DIVERGENCE_POWER[chart.system][coordinate]
        term = weighted_derivative(chart, mesh, vector[coordinate], coordinate, power) / h[coordinate]
        total = term if total is None else total + term
    return np.asarray(total)


# the power of coordinate b in the scale factor h_c, for each system: _SCALE_POWER[system][c][b]
_SCALE_POWER = {
    "cartesian": ((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    "cylindrical": ((0, 0, 0), (1, 0, 0), (0, 0, 0)),
    "spherical": ((0, 0, 0), (1, 0, 0), (1, 1, 0)),
}


def curl(chart: chart_t, mesh: Any, vector: Sequence[Array]) -> list[Array]:
    """
    the three physical components of the curl of a vector of physical components on the
    flat chart, in coordinate order:
      (curl v)_a = (1 / (h_b h_c)) (d(h_c v_c)/dq_b - d(h_b v_b)/dq_c),  (a, b, c) cyclic.
    each term is (1 / h_b) (1 / w) d(w v_c) / dq_b with w the part of h_c that varies
    along q_b.
    """
    h = scale_factors(chart, coordinates(chart, mesh))
    powers = _SCALE_POWER[chart.system]

    def term(b: int, c: int) -> Array:
        return weighted_derivative(chart, mesh, vector[c], b, powers[c][b]) / h[b]

    return [np.asarray(term(b, c) - term(c, b)) for b, c in ((1, 2), (2, 0), (0, 1))]


def gradient(chart: chart_t, mesh: Any, field: Array) -> list[Array]:
    """the physical components (1 / h_c) df/dq_c of the gradient of a scalar on the flat
    chart, one per grid axis in grid order."""
    h = scale_factors(chart, coordinates(chart, mesh))
    return [weighted_derivative(chart, mesh, field, c) / h[c] for c in chart.grid_axes]
