# =============================================================================
# kerr_reference.py
#
# the kerr geometry in ingoing kerr-schild coordinates, built for tests by a
# route separate from simbi.reader.frames: one four-dimensional metric in the
# cartesian chart, pulled back to the cylindrical and spheroidal charts through
# the jacobian of the coordinate map, and split into lapse, shift and spatial
# metric with linear algebra.
#
#   g_mu_nu = eta_mu_nu + 2H l_mu l_nu            (Kerr 1963; Visser 2007 eq. 46)
#   H = M r^3 / (r^4 + a^2 z^2)
#   l = (1, (r x + a y) / (r^2 + a^2), (r y - a x) / (r^2 + a^2), z / r)
#   r: (x^2 + y^2) / (r^2 + a^2) + z^2 / r^2 = 1
#
# charts, each with coordinates q in the order the reader stores:
#   cartesian    (x, y, z)
#   cylindrical  (R, phi, z):      x = R cos(phi), y = R sin(phi)
#   spherical    (r, theta, phi):  x = (r cos(phi) - a sin(phi)) sin(theta)
#                                  y = (r sin(phi) + a cos(phi)) sin(theta)
#                                  z = r cos(theta)
#
# 3+1 split of a metric g with time first:
#   gamma_ij = g_ij,  beta_i = g_ti,  beta^i = gamma^ij beta_j,
#   alpha^2 = beta^i beta_i - g_tt
#
# usage:
#   g = four_metric("spherical", (r, theta, phi), mass, spin)    # (..., 4, 4)
#   alpha, beta, gamma = three_plus_one(g)                       # (...), (..., 3), (..., 3, 3)
#   r_e = ergosphere_radius(mass, spin, theta)
# =============================================================================

import numpy as np


def cartesian_point(system, q, spin):
    """(x, y, z) of the chart coordinates q, broadcast together."""
    q = np.broadcast_arrays(*[np.asarray(c, dtype=float) for c in q])
    if system == "cartesian":
        return q
    if system == "cylindrical":
        big_r, phi, z = q
        return [big_r * np.cos(phi), big_r * np.sin(phi), z]
    r, theta, phi = q
    return [
        (r * np.cos(phi) - spin * np.sin(phi)) * np.sin(theta),
        (r * np.sin(phi) + spin * np.cos(phi)) * np.sin(theta),
        r * np.cos(theta),
    ]


def jacobian(system, q, spin):
    """d(x, y, z)[ii] / d q[jj] as an array (..., 3, 3)."""
    q = np.broadcast_arrays(*[np.asarray(c, dtype=float) for c in q])
    out = np.zeros(q[0].shape + (3, 3))
    if system == "cartesian":
        out[..., 0, 0] = out[..., 1, 1] = out[..., 2, 2] = 1.0
    elif system == "cylindrical":
        big_r, phi, _ = q
        out[..., 0, 0], out[..., 0, 1] = np.cos(phi), -big_r * np.sin(phi)
        out[..., 1, 0], out[..., 1, 1] = np.sin(phi), big_r * np.cos(phi)
        out[..., 2, 2] = 1.0
    else:
        r, theta, phi = q
        sin_t, cos_t, sin_p, cos_p = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
        out[..., 0, 0] = cos_p * sin_t
        out[..., 0, 1] = (r * cos_p - spin * sin_p) * cos_t
        out[..., 0, 2] = (-r * sin_p - spin * cos_p) * sin_t
        out[..., 1, 0] = sin_p * sin_t
        out[..., 1, 1] = (r * sin_p + spin * cos_p) * cos_t
        out[..., 1, 2] = (r * cos_p - spin * sin_p) * sin_t
        out[..., 2, 0] = cos_t
        out[..., 2, 1] = -r * sin_t
    return out


def radius(x, y, z, spin):
    """the positive root r of (x^2 + y^2) / (r^2 + a^2) + z^2 / r^2 = 1."""
    half = 0.5 * (x * x + y * y + z * z - spin * spin)
    return np.sqrt(half + np.sqrt(half * half + spin * spin * z * z))


def null_covector(x, y, z, spin):
    """the spatial part l_i of the kerr-schild null covector, as (..., 3)."""
    r = radius(x, y, z, spin)
    return np.stack(
        [(r * x + spin * y) / (r * r + spin * spin), (r * y - spin * x) / (r * r + spin * spin), z / r], -1
    )


def four_metric(system, q, mass, spin):
    """g_mu_nu in the chart (t, q), as (..., 4, 4)."""
    x, y, z = cartesian_point(system, q, spin)
    r = radius(x, y, z, spin)
    two_h = 2.0 * mass * r**3 / (r**4 + spin * spin * z * z)
    l = np.concatenate([np.ones(x.shape + (1,)), null_covector(x, y, z, spin)], -1)
    cartesian = np.zeros(x.shape + (4, 4))
    cartesian[...] = np.diag([-1.0, 1.0, 1.0, 1.0])
    cartesian = cartesian + two_h[..., None, None] * l[..., :, None] * l[..., None, :]
    # the coordinate map leaves time alone
    full = np.zeros(x.shape + (4, 4))
    full[..., 0, 0] = 1.0
    full[..., 1:, 1:] = jacobian(system, q, spin)
    return np.einsum("...ma,...mn,...nb->...ab", full, cartesian, full)


def three_plus_one(g):
    """lapse (...), contravariant shift (..., 3) and spatial metric (..., 3, 3) of g."""
    gamma = g[..., 1:, 1:]
    beta_low = g[..., 0, 1:]
    beta = np.linalg.solve(gamma, beta_low[..., None])[..., 0]
    alpha = np.sqrt(np.einsum("...i,...i->...", beta, beta_low) - g[..., 0, 0])
    return alpha, beta, gamma


def horizon_radius(mass, spin):
    """the outer horizon r_+ = M + sqrt(M^2 - a^2)."""
    return mass + np.sqrt(mass * mass - spin * spin)


def ergosphere_radius(mass, spin, theta):
    """the static limit r = M + sqrt(M^2 - a^2 cos^2(theta)), where g_tt = 0."""
    return mass + np.sqrt(mass * mass - (spin * np.cos(theta)) ** 2)
