# =============================================================================
# frames.py
#
# the metric of a curved background at the cells of a checkpoint, and the
# observers a stored field is measured against.
#
# conventions, which are those of the run:
# - a curved background is the kerr geometry in ingoing kerr-schild
#   coordinates, g = eta + 2H l l with l_mu = (1, l_i) null, mass M and spin
#   a = J / M about +z in the units of M (a > 0 rotates from +x toward +y).
#   schwarzschild_ks is a = 0; minkowski is M = 0, a = 0
# - three charts of the same geometry: cartesian (x, y, z), cylindrical
#   (R, phi, z) and spherical (r, theta, phi). the spherical coordinates are the
#   kerr-schild spheroidal ones, x + i y = (r + i a) sin(theta) exp(i phi),
#   z = r cos(theta), with r the kerr-schild radius; at a = 0 they are the
#   ordinary spherical coordinates
# - stored vector components on a curved background are contravariant
#   components in the coordinate basis of the chart: v^i is the valencia
#   velocity, measured by the normal observer n = (1 / alpha, -beta^i / alpha),
#   and B^i the field of the same observer. their inner product is
#   gamma_ij a^i b^j
# - on a flat background the stored components are orthonormal and the inner
#   product is the plain sum, which `inner(a, b, None)` returns
#
# one function, `adm_decomposition`, builds the lapse, the shift and the spatial
# metric for every background and chart; every contraction in the reader goes
# through `lower` and `inner`. the normal observer of a horizon-penetrating
# chart falls inward, so a pressure-supported inflow moves slowly against it
# (a michel inflow peaks near mach 0.2 there); `static_lorentz` gives the
# lorentz factor a static observer measures, where one exists.
#
# extending the reader with a background, with kerr_ks as the worked example:
# - the forms: copy the lapse, shift and spatial metric of each chart from the
#   metric the run evaluates (symbi-geometry, metric.rs), with its coordinate
#   order, its radius and its clamps, into `adm_decomposition`, and add the name
#   to SUPPORTED. kerr_ks shares the rank-one form of schwarzschild_ks on the
#   cartesian and cylindrical charts (`_rank_one` with the spinning r, H and l)
#   and has its own closed form on the spheroidal chart. every derived quantity
#   declared CONTRACTION in computation.py then reads the background through
#   `inner` and `lower`, with no change of its own; `refusal_of` there refuses
#   a contraction on any name outside SUPPORTED.
# - the metadata: list the scalars the writer records for the background in
#   io.BACKGROUND_SCALARS (kerr_ks: schwarzschild_mass, kerr_spin), state the
#   range a run starts with in io.background_refusal (|a| <= M), and pass each
#   scalar from the metadata to `adm_decomposition` in computation.py.
# - the stored layout: io.admitted_velocity_counts lists the velocity components
#   a run stores on each grid of the background (the kerr (r, theta) plane
#   stores three).
# - the evidence: a reference built by a separate route. tests/kerr_reference.py
#   holds one cartesian four-metric, pulls it back through the jacobian of each
#   chart and splits it by linear algebra; test_kerr_metric.py compares every
#   piece and the closed forms g_tt, g_t_phi, g^rr; test_kerr_contractions.py
#   reads synthetic checkpoints; test_reader_conserved_consistency.py rebuilds
#   the conserved state a run stored, which fixes the point of the cell where
#   the run evaluates its metric and whether it stores sqrt(det gamma). include
#   a control that reads the same state with a wrong parameter (the opposite
#   spin) and fails.
#
# usage:
#   adm = adm_decomposition("kerr_ks", 1.0, (R, phi, z), system="cylindrical", spin=0.5)
#   adm = adm_decomposition("schwarzschild_ks", 1.0, (x, y, z))
#   vsq = inner(v, v, adm)                # gamma_ij v^i v^j
#   v_i = lower(v, adm)                   # gamma_ij v^j
#   W   = eulerian_lorentz(v, adm)
#   ut, ui = four_velocity_from_valencia(v, adm)
#   Ws  = static_lorentz(ut, ui, adm)     # NaN where no static observer exists
# =============================================================================
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]

# the backgrounds of a checkpoint whose metric this module builds; a contraction on any
# other name is refused
SUPPORTED = ("minkowski", "schwarzschild_ks", "kerr_ks")
# the areal schwarzschild chart (t, r, theta, phi): alpha = sqrt(1 - 2M/r), zero shift,
# gamma = diag(1 / (1 - 2M/r), r^2, r^2 sin^2(theta)), singular at r = 2M. analytic
# solutions are stated in it (michel 1972); a run evolves the kerr-schild charts
AREAL = "schwarzschild"


class UnsupportedSpacetime(ValueError):
    """the background of a checkpoint has no ADM decomposition in this module."""


@dataclass(frozen=True)
class Adm:
    """the 3+1 pieces of a background at the cells of a level, each broadcast against
    the field arrays.

    `alpha` is the lapse, `beta` the contravariant shift `beta^i`, `gamma` the covariant
    spatial metric `gamma_ij` as three rows of three arrays, `h` the kerr-schild scalar
    2H (2M/r on a schwarzschild background), and `radius` the kerr-schild radius r.
    indices follow the coordinate order of the chart."""

    alpha: Array
    beta: tuple[Array, Array, Array]
    gamma: tuple[tuple[Array, Array, Array], ...]
    h: Array
    radius: Array

    @property
    def beta_low(self) -> tuple[Array, ...]:
        """the covariant shift `beta_i = gamma_ij beta^j`, which is `g_ti`."""
        return lower(self.beta, self)

    @property
    def f(self) -> Array:
        """`-g_tt = 1 - 2H`: what a static observer normalizes against. positive where a
        static observer exists, outside the horizon of a schwarzschild hole and outside
        the ergosphere of a kerr one."""
        return 1.0 - self.h


def kerr_schild_radius(rho_sq: Array, z: Array, spin: float) -> Array:
    """the kerr-schild radius r of a point at distance^2 `rho_sq` = x^2 + y^2 + z^2 from
    the origin and height z: the positive root of r^4 - (rho^2 - a^2) r^2 - a^2 z^2 = 0,
    which is the distance itself at zero spin."""
    half = 0.5 * (rho_sq - spin * spin)
    return np.sqrt(half + np.sqrt(half * half + (spin * z) ** 2))


def _rank_one(base: Sequence[Array], l: Sequence[Array], two_h: Array) -> tuple:
    """lapse, shift and spatial metric of `gamma_ij = base_i delta_ij + 2H l_i l_j`, with
    `base` the diagonal of the flat metric of the chart and `l` a covector:
    alpha^2 = 1 / (1 + 2H |l|^2), beta^i = alpha^2 2H l_i / base_i, |l|^2 = l_i^2 / base_i.
    the forms keep the measured |l|^2, which is 1 wherever l is null."""
    norm = sum(li * li / bi for li, bi in zip(l, base))
    alpha_sq = 1.0 / (1.0 + two_h * norm)
    beta = tuple(alpha_sq * two_h * li / bi for li, bi in zip(l, base))
    gamma = tuple(
        tuple((base[ii] if ii == jj else 0.0) + two_h * l[ii] * l[jj] for jj in range(3))
        for ii in range(3)
    )
    return np.sqrt(alpha_sq), beta, gamma


def adm_decomposition(
    spacetime: str,
    mass: float,
    coords: Sequence[Array],
    system: str = "cartesian",
    spin: float = 0.0,
) -> Adm:
    """
    the lapse, shift and spatial metric of `spacetime` at the coordinates `coords` of
    the chart `system`: cartesian (x, y, z), cylindrical (R, phi, z) or spherical
    (r, theta, phi). `spin` is read on kerr_ks; schwarzschild_ks is its zero-spin case
    and minkowski its zero-mass, zero-spin case. the areal chart `AREAL` is built on
    the spherical chart, outside r = 2M.

    the forms are those of the run (the kerr-schild metric of each chart):

    cartesian and cylindrical, `gamma_ij = flat_ij + 2H l_i l_j` on the flat metric of
    the chart, diag(1, 1, 1) or diag(1, R^2, 1), with r the kerr-schild radius and
        2H = 2 M r^3 / (r^4 + a^2 z^2)
        l  = ((r x + a y) / (r^2 + a^2), (r y - a x) / (r^2 + a^2), z / r)   cartesian
        l  = (r R / (r^2 + a^2), -a R^2 / (r^2 + a^2), z / r)                cylindrical
    the radius is held at r >= M / 2 on the cartesian chart and on the cylindrical kerr
    chart, deep inside the horizon, as the run holds it.

    spherical, with Sigma = r^2 + a^2 cos^2(theta) and b = 2 M r / Sigma:
        alpha = 1 / sqrt(1 + b),  beta^i = (b / (1 + b), 0, 0)
        gamma_rr = 1 + b,  gamma_r_phi = -a sin^2(theta) (1 + b),  gamma_theta_theta = Sigma
        gamma_phi_phi = sin^2(theta) (Sigma + a^2 sin^2(theta) (1 + b))
    the spherical coordinates are the kerr-schild spheroidal ones:
    x + i y = (r + i a) sin(theta) exp(i phi), z = r cos(theta).
    """
    if spacetime == AREAL:
        if system != "spherical":
            raise UnsupportedSpacetime(
                f"frames: the areal schwarzschild chart is spherical; got the {system} chart"
            )
        r, theta, _ = np.broadcast_arrays(*[np.asanyarray(c, dtype=float) for c in coords])
        f = 1.0 - 2.0 * mass / r
        zero = np.zeros(r.shape)
        gamma = (
            (1.0 / f, zero, zero),
            (zero, r * r, zero),
            (zero, zero, (r * np.sin(theta)) ** 2),
        )
        return Adm(np.sqrt(f), (zero, zero, zero), gamma, 1.0 - f, r)
    if spacetime not in SUPPORTED:
        raise UnsupportedSpacetime(
            f"frames: no ADM decomposition for spacetime {spacetime!r}; "
            f"supported: {', '.join(SUPPORTED)}"
        )
    if spacetime == "minkowski":
        mass = 0.0
    if spacetime != "kerr_ks":
        spin = 0.0
    q = [np.asanyarray(c, dtype=float) for c in coords]
    # a cartesian line or plane is the slice of the box at zero along its other axes
    q += [np.zeros_like(q[0])] * (3 - len(q)) if system == "cartesian" else []
    if len(q) != 3:
        raise ValueError(f"the {system} chart takes its three coordinates, got {len(q)}")
    shape = np.broadcast_shapes(*(c.shape for c in q))
    one = np.ones(shape)

    if system == "spherical":
        r, theta = q[0] * one, q[1] * one
        sin_sq = np.sin(theta) ** 2
        sigma = r * r + (spin * np.cos(theta)) ** 2
        hb = 1.0 + 2.0 * mass * r / sigma
        zero = np.zeros(shape)
        g_rp = -spin * sin_sq * hb
        gamma = (
            (hb, zero, g_rp),
            (zero, sigma, zero),
            (g_rp, zero, sin_sq * (sigma + spin * spin * sin_sq * hb)),
        )
        return Adm(1.0 / np.sqrt(hb), ((hb - 1.0) / hb, zero, zero), gamma, hb - 1.0, r)

    if system == "cartesian":
        x, y, z = (c * one for c in q)
        rho_sq = x * x + y * y + z * z
        clamped = True
    elif system == "cylindrical":
        big_r, z = q[0] * one, q[2] * one
        rho_sq = big_r * big_r + z * z
        clamped = spacetime == "kerr_ks"
    else:
        raise ValueError(f"frames: unknown coordinate system {system!r}")
    r = kerr_schild_radius(rho_sq, z, spin)
    if clamped:
        r = np.maximum(r, 0.5 * mass)
    # the origin of a massless chart keeps a finite, flat metric: 2H = 0 there
    r_safe = np.where(r > 0.0, r, np.nan)
    two_h = np.where(mass > 0.0, 2.0 * mass * r_safe**3 / (r_safe**4 + (spin * z) ** 2), 0.0)
    denominator = r * r + spin * spin
    with np.errstate(invalid="ignore", divide="ignore"):
        if system == "cartesian":
            l = ((r * x + spin * y) / denominator, (r * y - spin * x) / denominator, z / r_safe)
            base = (one, one, one)
        else:
            l = (r * big_r / denominator, -spin * big_r * big_r / denominator, z / r_safe)
            base = (one, big_r * big_r, one)
    if mass == 0.0:
        # no kerr-schild term: the flat metric of the chart, at the origin too
        l = tuple(np.where(np.isfinite(li), li, 0.0) for li in l)
    alpha, beta, gamma = _rank_one(base, l, two_h)
    return Adm(alpha, beta, gamma, two_h * one, r)


def lower(v: Sequence[Array], adm: Adm) -> tuple[Array, ...]:
    """the covariant components `gamma_ij v^j` of a stored contravariant vector. a vector
    of fewer than three components holds the leading coordinates and is zero along the
    rest."""
    return tuple(sum(adm.gamma[ii][jj] * v[jj] for jj in range(len(v))) for ii in range(3))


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
    """the lorentz factor a static observer measures, `W_s = -u_t / sqrt(f)`.

    the static observer follows the timelike killing vector, so `u_static^mu` is
    `(1 / sqrt(f), 0, 0, 0)` with `f = -g_tt`, and the contraction reduces to the
    conserved `u_t = g_tt u^t + g_ti u^i = -f u^t + beta_i u^i`.

    static observers exist where `f > 0`: outside the horizon r = 2M of a schwarzschild
    hole and outside the ergosphere r = M + sqrt(M^2 - a^2 cos^2(theta)) of a kerr one.
    the factor is NaN elsewhere, so a field built on it reports the absence of the frame
    in place of a number belonging to no observer."""
    f = adm.f
    u_t = -f * ut + sum(bi * uii for bi, uii in zip(adm.beta_low, ui))
    with np.errstate(invalid="ignore", divide="ignore"):
        w_static = -u_t / np.sqrt(f)
    return np.asanyarray(np.where(f > 0.0, w_static, np.nan))


def speed_from_lorentz(w: Array) -> Array:
    """the three-speed `|v| = sqrt(1 - 1/W^2)` of a lorentz factor, clamped at rest."""
    return np.asanyarray(np.sqrt(np.maximum(1.0 - 1.0 / (w * w), 0.0)))
