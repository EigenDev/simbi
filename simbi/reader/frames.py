# =============================================================================
# frames.py
#
# the observer a stored field is measured against, and the transformations
# between observers on a curved background.
#
# simbi stores the valencia velocity: the fluid three-velocity as measured by the
# EULERIAN (normal) observer, the one whose worldline is orthogonal to the
# constant-time slices. on a flat background that observer is at rest and every
# frame-dependent field means what it looks like it means. on a horizon-penetrating
# chart it is not: the normal observer of ingoing kerr-schild falls inward, and a
# pressure-supported accretion flow always falls SLOWER than free fall, so its speed
# relative to that observer stays small however fast it is moving in any frame an
# observer at infinity would recognize. a michel solution onto a schwarzschild hole
# peaks near mach 0.2 in the valencia frame and never reaches its own sound speed,
# while the transonic surface it does cross is where a STATIC observer measures unity.
#
# this module carries the ADM pieces (lapse, shift, spatial metric) each supported
# background needs, the inner product of stored vectors, and the observer changes
# built on them. it reads only the metric parameters a checkpoint already records,
# so a derived field can ask for a quantity in a named frame instead of inheriting
# whichever frame the storage happens to use.
#
# stored vector components on a curved background are contravariant components in
# the coordinate basis of the chart: (x, y, z), (R, phi, z) or (r, theta, phi). the
# spatial metric of ingoing kerr-schild is gamma_ij = flat_ij + H l_i l_j on each
# chart, with flat_ij the diagonal metric of the flat chart, diag(1, R^2, 1) or
# diag(1, r^2, r^2 sin^2 theta), and l_i = d_i r the radial covector. on a flat
# background the stored components are orthonormal and the inner product is the
# plain sum, which `inner(a, b, None)` returns.
#
# usage:
#   adm = adm_decomposition("schwarzschild_ks", mass=1.0, coords=(x, y, z))
#   adm = adm_decomposition("schwarzschild_ks", 1.0, (R, phi, z), system="cylindrical")
#   vsq = inner(v, v, adm)                # gamma_ij v^i v^j
#   W   = eulerian_lorentz(valencia_velocity, adm)
#   u   = four_velocity_from_valencia(valencia_velocity, adm)
#   Ws  = static_lorentz(u, adm)          # NaN where no static observer exists
# =============================================================================
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]

# the backgrounds whose ADM pieces this module carries. a chart outside this set is
# refused by name rather than silently treated as flat, which would report the
# valencia frame under a static observer's label.
SUPPORTED = ("minkowski", "schwarzschild_ks")


class UnsupportedSpacetime(ValueError):
    """the background of a checkpoint has no ADM decomposition in this module."""


@dataclass(frozen=True)
class Adm:
    """the 3+1 pieces of a background, broadcast against the field arrays.

    `alpha` is the lapse, `beta` the contravariant shift `beta^i`, and the spatial metric
    is `gamma_ij = flat_ij + h l_i l_j`: `flat` the diagonal of the flat metric of the
    chart, `l` the radial covector `l_i = d_i r` and `h = 2M/r`. every chart here is a
    flat chart plus that rank-one radial term, so the three pieces are exact and avoid
    materializing a full tensor per cell. `f` is `-g_tt`, which is what a static observer
    normalizes against and what vanishes at the horizon."""

    alpha: Array
    beta: tuple[Array, ...]
    l: tuple[Array, ...]
    h: Array
    f: Array
    radius: Array
    flat: tuple[Array, ...] = ()


def _chart_pieces(
    system: str, coords: Sequence[Array]
) -> tuple[Array, tuple[Array, ...], tuple[Array, ...]]:
    """the areal radius, the radial covector `l_i = d_i r` and the diagonal of the flat
    metric at the coordinates of a chart."""
    q = [np.asanyarray(c, dtype=float) for c in coords]
    if system == "cartesian":
        r = np.sqrt(sum(c**2 for c in q))
        # the origin is a coordinate singularity of the radial covector; the excised
        # interior is masked downstream, so leaving it NaN keeps it out of the arithmetic.
        r_safe = np.where(r > 0.0, r, np.nan)
        return r, tuple(c / r_safe for c in q), tuple(np.ones_like(r) for _ in q)
    if len(q) != 3:
        raise ValueError(f"the {system} chart takes its three coordinates, got {len(q)}")
    if system == "cylindrical":
        big_r, _, z = q
        r = np.sqrt(big_r**2 + z**2)
        r_safe = np.where(r > 0.0, r, np.nan)
        zero, one = np.zeros_like(r), np.ones_like(r)
        return r, (big_r / r_safe, zero, z / r_safe), (one, big_r**2 * one, one)
    if system == "spherical":
        r = q[0] * np.ones_like(q[1])
        zero, one = np.zeros_like(r), np.ones_like(r)
        return r, (one, zero, zero), (one, r**2, (r * np.sin(q[1])) ** 2)
    raise ValueError(f"frames: unknown coordinate system {system!r}")


def adm_decomposition(
    spacetime: str, mass: float, coords: Sequence[Array], system: str = "cartesian"
) -> Adm:
    """the lapse, shift and spatial metric of `spacetime` at the coordinates `coords` of
    the chart `system`: cartesian (x, y, z), cylindrical (R, phi, z) or spherical
    (r, theta, phi).

    ingoing kerr-schild for a schwarzschild hole is `g = eta + H l l` with `H = 2M/r`
    and `l_mu = (1, d_i r)`, giving `alpha = 1/sqrt(1+H)`, `beta^i = H l^i/(1+H)` and
    `gamma_ij = flat_ij + H l_i l_j`, with `l^i = l_i / flat_ii`.
    the chart is regular across `r = 2M`, which is what lets the grid carry the horizon."""
    if spacetime not in SUPPORTED:
        raise UnsupportedSpacetime(
            f"frames: no ADM decomposition for spacetime {spacetime!r}; "
            f"supported: {', '.join(SUPPORTED)}. a kerr background needs the "
            "spin-dependent kerr-schild form, whose shift carries an azimuthal "
            "component this module does not build"
        )
    r, l, flat = _chart_pieces(system, coords)
    if spacetime == "minkowski" or mass <= 0.0:
        zero = np.zeros_like(r)
        one = np.ones_like(r)
        return Adm(one, tuple(zero for _ in l), l, zero, one, r, flat)
    h = 2.0 * mass / np.where(r > 0.0, r, np.nan)
    alpha = 1.0 / np.sqrt(1.0 + h)
    beta = tuple(h * li / fi / (1.0 + h) for li, fi in zip(l, flat))
    return Adm(alpha, beta, l, h, 1.0 - h, r, flat)


def lower(v: Sequence[Array], adm: Adm) -> tuple[Array, ...]:
    """the covariant components `gamma_ij v^j` of a stored contravariant vector."""
    vl = sum(vi * li for vi, li in zip(v, adm.l))
    flat = adm.flat or tuple(1.0 for _ in adm.l)
    return tuple(fi * vi + adm.h * li * vl for vi, li, fi in zip(v, adm.l, flat))


def inner(a: Sequence[Array], b: Sequence[Array], adm: "Adm | None" = None) -> Array:
    """the inner product of two stored vectors: `gamma_ij a^i b^j` on a curved
    background, and the plain sum of products for the orthonormal components of a flat
    one (`adm` None)."""
    if adm is None:
        return np.sum([a[ii] * b[ii] for ii in range(len(a))], axis=0)
    return np.asanyarray(sum(ai * bi for ai, bi in zip(a, lower(b, adm))))


def eulerian_lorentz(v: Sequence[Array], adm: Adm) -> Array:
    """the lorentz factor of the stored valencia velocity against the normal observer,
    `W = 1/sqrt(1 - gamma_ij v^i v^j)`. the spatial metric is what makes this differ from
    the flat expression: a radial velocity is stretched by `sqrt(1 + H)` in proper length."""
    v_low = lower(v, adm)
    vsq = sum(a * b for a, b in zip(v, v_low))
    return np.asanyarray(1.0 / np.sqrt(np.maximum(1.0 - vsq, 1.0e-300)))


def four_velocity_from_valencia(
    v: Sequence[Array], adm: Adm
) -> tuple[Array, tuple[Array, ...]]:
    """the four-velocity `(u^t, u^i)` of a fluid whose valencia velocity is `v`.

    `u^mu = W (n^mu + v^mu)` with the normal `n^mu = (1/alpha, -beta^i/alpha)`, so
    `u^t = W/alpha` and `u^i = W (v^i - beta^i/alpha)`. the shift term is the whole
    difference between this and the flat `W v^i`, and it is what a frame-blind field
    silently drops on a horizon-penetrating chart."""
    w = eulerian_lorentz(v, adm)
    ut = w / adm.alpha
    ui = tuple(w * (vi - bi / adm.alpha) for vi, bi in zip(v, adm.beta))
    return np.asanyarray(ut), ui


def static_lorentz(
    ut: Array, ui: Sequence[Array], adm: Adm
) -> Array:
    """the lorentz factor a STATIC observer measures, `W_s = -u_t / sqrt(f)`.

    the static observer follows the timelike killing vector, so `u_static^mu` is
    `(1/sqrt(f), 0, 0, 0)` and the contraction reduces to the conserved `u_t`. in
    kerr-schild that is `u_t = -(1 - H) u^t + H l_i u^i`, the off-diagonal term being
    the chart's own; in schwarzschild coordinates the same quantity is `-f u^t`.

    static observers exist only outside the horizon: `f <= 0` at and inside `r = 2M`,
    where the killing vector is null or spacelike and no worldline stays at fixed r.
    the factor is NaN there rather than continued, so a field built on it reports the
    absence of the frame instead of a number belonging to no observer."""
    u_t = -(1.0 - adm.h) * ut + adm.h * sum(li * uii for li, uii in zip(adm.l, ui))
    with np.errstate(invalid="ignore", divide="ignore"):
        w_static = -u_t / np.sqrt(adm.f)
    return np.asanyarray(np.where(adm.f > 0.0, w_static, np.nan))


def speed_from_lorentz(w: Array) -> Array:
    """the three-speed `|v| = sqrt(1 - 1/W^2)` of a lorentz factor, clamped at rest."""
    return np.asanyarray(np.sqrt(np.maximum(1.0 - 1.0 / (w * w), 0.0)))
