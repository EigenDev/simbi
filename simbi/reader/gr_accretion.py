# =============================================================================
# gr_accretion.py
#
# the rest-mass accretion rate of a black-hole flow as a surface flux, extracted
# at several radii. in steady state the rate is the same through every surface
# outside the horizon; the spread between extraction radii is the error bar.
#
#   Mdot(r_ex) = - oint rho u^r sqrt(-g) dtheta dphi,   sqrt(-g) = r^2 sin(theta)
#
# conventions:
# - the stored velocity is the contravariant valencia velocity v^i in the
#   coordinate basis, measured by the normal observer. the lorentz factor and the
#   coordinate four-velocity are
#     W = 1 / sqrt(1 - gamma_ij v^i v^j),   u^i = W (v^i - beta^i / alpha)
#   with every stored component in the norm. the metric and both formulas are
#   those of frames.py (`adm_decomposition`, `eulerian_lorentz`,
#   `four_velocity_from_valencia`).
# - a checkpoint is read through `computation.stored_valencia_frame`: the
#   complete stored velocity vector of the layout, and the metric at the point of
#   each cell where the run evaluates it (the volume centroid for the magnetized
#   gas, the midpoint for the gas). the current rho u^r built this way equals
#   D (v^r - beta^r / alpha) of the stored conserved density D.
# - quadrature of the spherical reducer: the area r^2 sin(theta) dtheta dphi is
#   taken at the volume-centroid radius of each radial cell and the midpoint of
#   each polar cell.
# - charts: schwarzschild_ks (ingoing kerr-schild, the chart a run evolves) and
#   the areal schwarzschild chart, in which analytic solutions are stated. both
#   have sqrt(-g) = r^2 sin(theta). kerr has its own area element and frame
#   dragging and is refused.
# - the spherical reducer takes a spherical checkpoint on (r) or (r, theta); the
#   ring reducer takes a two-axis cartesian slice (x, y) through the hole and
#   measures a flux per unit length of z. a checkpoint on three grid axes has no
#   reducer here.
# - a certificate states the radii asked for and the radii of the shells used.
#   every radius is finite and inside the grid, and the request selects two or
#   more shells, each once.
#
# usage:
#   mdot, cert = accretion_from_checkpoint(read_simulation("sph.h5"), radii=[4, 6, 8])
#   cert["requested_radii"], cert["actual_radii"], cert["relative_spread"]
#   mdot, cert = ring_accretion_from_checkpoint(read_simulation("slice.h5"))
#   ledger = horizon_ledger("box.h5")
# =============================================================================

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from . import frames
from .computation import stored_valencia_frame

Array = np.ndarray

_SUPPORTED_CHARTS = (frames.AREAL, "schwarzschild_ks")


def _require_chart(spacetime: str, who: str) -> None:
    if spacetime not in _SUPPORTED_CHARTS:
        raise ValueError(
            f"{who}: unsupported spacetime '{spacetime}'; expected one of {_SUPPORTED_CHARTS}"
        )


def _require_mass(mass: float, who: str) -> None:
    if not (np.isfinite(mass) and mass > 0.0):
        raise ValueError(
            f"{who}: black-hole mass must be positive and finite; got {mass}"
            " (pass mass=... for a checkpoint without the attr)"
        )


def _coordinate_four_velocity(
    velocity: Sequence[Array], adm: "frames.Adm"
) -> tuple[tuple[Array, ...], Array]:
    """(u^i, W) of a stored valencia velocity of three components under the metric
    `adm`; a velocity at or above the speed of light is refused."""
    if np.any(frames.inner(velocity, velocity, adm) >= 1.0):
        raise ValueError("valencia 3-velocity is superluminal: gamma_ij v^i v^j >= 1")
    _, u_space = frames.four_velocity_from_valencia(velocity, adm)
    return u_space, frames.eulerian_lorentz(velocity, adm)


def coordinate_u_r(
    v_contra: Sequence[Array],
    r: Array,
    mass: float,
    spacetime: str,
    theta: Array | None = None,
) -> tuple[Array, Array]:
    """the coordinate radial 4-velocity u^r and lorentz factor W from the contravariant
    valencia velocity components (v^r, [v^theta], [v^phi]) at radius r. a component the
    list leaves out is zero. `theta` is the polar angle, the equator where none is
    given; it is required beside v^phi, whose norm carries sin^2(theta)."""
    _require_chart(spacetime, "gr_accretion")
    components = [np.asarray(c, dtype=float) for c in v_contra]
    if len(components) >= 3 and theta is None:
        raise ValueError("coordinate_u_r: v^phi present but theta not supplied")
    polar = 0.5 * np.pi if theta is None else theta
    velocity = components + [np.zeros_like(components[0])] * (3 - len(components))
    adm = frames.adm_decomposition(spacetime, mass, (r, polar, 0.0), system="spherical")
    u_space, lorentz = _coordinate_four_velocity(velocity, adm)
    return u_space[0], lorentz


def shell_integral(
    current: Array,
    r: Array,
    theta: Array | None = None,
    dtheta: Array | float | None = None,
    dphi: float = 2.0 * np.pi,
) -> Array:
    """- oint current r^2 sin(theta) dtheta dphi on every radial shell.

    `current` is rho u^r shaped `(nr,)` or `(nr, ntheta)`; `r` the radius of each shell
    and `theta`, `dtheta` the center and width of each polar cell. one axis integrates
    the whole sphere, 4 pi r^2."""
    current = np.asarray(current, dtype=float)
    r = np.asarray(r, dtype=float)
    if current.ndim == 1:
        return -4.0 * np.pi * r * r * current
    if current.ndim != 2:
        raise ValueError(f"shell_integral: expected a current of ndim 1 or 2, got {current.ndim}")
    if theta is None:
        raise ValueError("shell_integral: a 2D current requires theta cell centers")
    theta = np.asarray(theta, dtype=float)
    if dtheta is None:
        dtheta = np.gradient(theta)
    widths = np.broadcast_to(np.asarray(dtheta, dtype=float), theta.shape)
    integrand = current * (r * r)[:, None] * np.sin(theta)[None, :]
    return -np.sum(integrand * widths[None, :], axis=1) * dphi


def accretion_rate(
    rho: Array,
    v_contra: Sequence[Array],
    r: Array,
    theta: Array | None,
    mass: float,
    spacetime: str = "schwarzschild_ks",
    *,
    dtheta: Array | float | None = None,
    dphi: float = 2.0 * np.pi,
) -> Array:
    """the rest-mass accretion rate Mdot(r_ex) at every radial shell.

    `rho` has shape `(nr, ntheta)` (axisymmetric) or `(nr,)` (spherical 1D). `v_contra`
    is the list of contravariant valencia velocity component arrays with the same shape,
    every stored component included. `r` is the radial cell centers `(nr,)`; `theta` the
    polar cell centers `(ntheta,)` or None for 1D. `dtheta`/`dphi` are the coordinate
    cell widths (1D uses the full sphere). `spacetime` selects the chart. the metric and
    the area are both taken at `r`. Returns `Mdot` of shape `(nr,)`.
    """
    rho = np.asarray(rho, dtype=float)
    r = np.asarray(r, dtype=float)
    if rho.ndim == 1:
        u_r, _ = coordinate_u_r(v_contra, r, mass, spacetime)
        return shell_integral(rho * u_r, r)
    if rho.ndim != 2:
        raise ValueError(f"accretion_rate: expected rho of ndim 1 or 2, got {rho.ndim}")
    if theta is None:
        raise ValueError("accretion_rate: 2D rho requires theta cell centers")
    theta = np.asarray(theta, dtype=float)
    u_r, _ = coordinate_u_r(v_contra, r[:, None], mass, spacetime, theta=theta[None, :])
    return shell_integral(rho * u_r, r, theta, dtheta, dphi)


def _radial_centroids(x1v: Array) -> Array:
    """the volume-weighted radius of each radial cell from its edges,
    r_vw = (3/4)(rh^4 - rl^4)/(rh^3 - rl^3): the radius of the area element."""
    rl = x1v[:-1]
    rh = x1v[1:]
    return 0.75 * (rh**4 - rl**4) / (rh**3 - rl**3)


def _default_radii(r: Array, n: int = 4) -> list[float]:
    """up to n shell radii spanning the interior, biased off the boundary cells, each
    shell once."""
    idx = np.linspace(0.1, 0.9, n) * (len(r) - 1)
    return [float(r[ii]) for ii in sorted({int(round(value)) for value in idx})]


def shell_accretion(
    rho: Array,
    v_contra: Sequence[Array],
    x1v: Array,
    x2v: Array | None,
    mass: float,
    spacetime: str,
    *,
    radii: Sequence[float] | None = None,
) -> tuple[Array, dict[str, Any]]:
    """the accretion certificate from mesh-native arrays: `rho`/`v_contra` in checkpoint
    storage order (radial = last axis), `x1v`/`x2v` the radial/polar vertex coordinates.
    the metric and the area are taken at the volume-centroid radius of each radial cell
    and the midpoint of each polar cell. Returns `(mdot_per_shell, certificate)`."""
    rho = np.asarray(rho, dtype=float)
    x1v = np.asarray(x1v, dtype=float)
    r = _radial_centroids(x1v)
    if rho.ndim == 1:
        mdot = accretion_rate(rho, v_contra, r, None, mass, spacetime=spacetime)
    elif rho.ndim == 2:
        if x2v is None:
            raise ValueError("shell_accretion: 2D field requires polar vertices x2v")
        x2v = np.asarray(x2v, dtype=float)
        theta = 0.5 * (x2v[:-1] + x2v[1:])
        dtheta = np.diff(x2v)
        # storage (ntheta, nr) -> reducer (nr, ntheta).
        comps = [np.asarray(c, dtype=float).T for c in v_contra]
        mdot = accretion_rate(
            rho.T, comps, r, theta, mass, spacetime=spacetime, dtheta=dtheta
        )
    else:
        raise NotImplementedError(
            f"shell_accretion: {rho.ndim}D reduction not supported (1D/2D only)"
        )
    cert = rex_invariance(
        mdot, r, list(radii) if radii is not None else _default_radii(r), domain=(x1v[0], x1v[-1])
    )
    return mdot, cert


def _spherical_background(
    data: Any, mass: float | None, spacetime: str | None, who: str
) -> tuple[str, float]:
    """the chart and mass of a spherical checkpoint on (r) or (r, theta), from its
    metadata or the overrides; any other layout or background is refused by name."""
    meta = data.metadata
    chart = spacetime if spacetime is not None else meta.spacetime
    if chart not in _SUPPORTED_CHARTS:
        raise ValueError(
            f"{who}: chart '{chart}' unsupported; the certificate needs a diagonal GR"
            f" chart {_SUPPORTED_CHARTS}"
        )
    if meta.coord_system != "spherical" or meta.dimensions not in (1, 2):
        raise ValueError(
            f"{who}: needs a spherical checkpoint on (r) or (r, theta); got"
            f" (coords={meta.coord_system}, grid axes={meta.dimensions})"
        )
    bh_mass = float(mass if mass is not None else meta.schwarzschild_mass)
    _require_mass(bh_mass, who)
    return chart, bh_mass


def radial_mass_current(
    data: Any, *, mass: float | None = None, spacetime: str | None = None
) -> Array:
    """rho u^r on the cells of a spherical checkpoint (`SimData`), in storage order.

    u^r = W (v^r - beta^r / alpha) with W from the complete stored velocity vector and
    the metric at the point where the run evaluates it, so the current equals
    D (v^r - beta^r / alpha) of the stored conserved density D = rho W."""
    chart, bh_mass = _spherical_background(data, mass, spacetime, "radial_mass_current")
    velocity, adm = stored_valencia_frame(data, spacetime=chart, mass=bh_mass)
    u_space, _ = _coordinate_four_velocity(velocity, adm)
    return np.asarray(data.get_field("rho"), dtype=float) * u_space[0]


def accretion_from_checkpoint(
    data: Any,
    *,
    mass: float | None = None,
    spacetime: str | None = None,
    radii: Sequence[float] | None = None,
) -> tuple[Array, dict[str, Any]]:
    """the accretion certificate from an opened spherical checkpoint (`SimData`) on (r)
    or (r, theta). the chart and black-hole mass default to the metadata; pass them for
    a checkpoint that records none. the current is `radial_mass_current`; the area is
    taken at the volume-centroid radius of each radial cell and the midpoint of each
    polar cell."""
    current = radial_mass_current(data, mass=mass, spacetime=spacetime)
    mesh = data.mesh
    x1v = np.asarray(mesh.x1v, dtype=float)
    r = _radial_centroids(x1v)
    if current.ndim == 1:
        mdot = shell_integral(current, r)
    else:
        x2v = np.asarray(mesh.x2v, dtype=float)
        # storage (ntheta, nr) -> reducer (nr, ntheta)
        mdot = shell_integral(current.T, r, 0.5 * (x2v[:-1] + x2v[1:]), np.diff(x2v))
    cert = rex_invariance(
        mdot, r, list(radii) if radii is not None else _default_radii(r), domain=(x1v[0], x1v[-1])
    )
    return mdot, cert


def cartesian_ks_u_xy(
    v_x: Array,
    v_y: Array,
    x: Array,
    y: Array,
    mass: float,
    v_z: Array | None = None,
) -> tuple[Array, Array, Array]:
    """(u^x, u^y, W) from the stored contravariant valencia velocity on the cartesian
    kerr-schild slice z = 0. the spatial metric is non-diagonal,
    gamma_ij = delta_ij + 2H l_i l_j with H = M/r and l = x_i/r, so the norm carries
    the cross term; `v_z`, where the slice stores it, enters the norm."""
    v_x = np.asarray(v_x, dtype=float)
    velocity = [v_x, np.asarray(v_y, dtype=float), np.zeros_like(v_x) if v_z is None else np.asarray(v_z, dtype=float)]
    adm = frames.adm_decomposition("schwarzschild_ks", mass, (x, y), system="cartesian")
    u_space, lorentz = _coordinate_four_velocity(velocity, adm)
    return u_space[0], u_space[1], lorentz


def _bilinear(field: Array, xc: Array, yc: Array, xs: Array, ys: Array) -> Array:
    """bilinear sample of `field` (storage (ny, nx), x fastest) at points (xs, ys),
    given the cell-center coordinate axes xc (nx,) and yc (ny,)."""
    fx = np.clip((xs - xc[0]) / (xc[1] - xc[0]), 0.0, len(xc) - 1.0 - 1e-9)
    fy = np.clip((ys - yc[0]) / (yc[1] - yc[0]), 0.0, len(yc) - 1.0 - 1e-9)
    i0 = fx.astype(int)
    j0 = fy.astype(int)
    tx = fx - i0
    ty = fy - j0
    return (
        field[j0, i0] * (1 - tx) * (1 - ty)
        + field[j0, i0 + 1] * tx * (1 - ty)
        + field[j0 + 1, i0] * (1 - tx) * ty
        + field[j0 + 1, i0 + 1] * tx * ty
    )


def ring_accretion_rate(
    rho: Array,
    v_x: Array,
    v_y: Array,
    xc: Array,
    yc: Array,
    mass: float,
    radii: Sequence[float],
    *,
    n_phi: int = 256,
    v_z: Array | None = None,
) -> Array:
    """the rest-mass flux through coordinate circles on the cartesian kerr-schild
    slice z = 0, per unit length of z (the two-axis surrogate of Mdot):

        Mdot(r_ex) = - oint sqrt(gamma) alpha rho W (v^i - beta^i/alpha) n_i dl
                   = - oint rho (u^x x + u^y y) dphi

    the second form uses alpha sqrt(gamma) = 1 of the kerr-schild chart and
    n_i dl = x_i dphi on a coordinate circle. fields are sampled onto each ring by
    bilinear interpolation between the cell centers (`xc`/`yc` the axis coordinates,
    storage (ny, nx) with x fastest), so every ring lies inside the rectangle of cell
    centers; a ring that leaves it, a radius that is not finite and positive, and a
    field that is not a two-axis array on that grid are refused. in steady state the
    continuity equation makes the result the same for every ring outside the horizon."""
    rho = np.asarray(rho, dtype=float)
    xc, yc = np.asarray(xc, dtype=float), np.asarray(yc, dtype=float)
    fields = {"rho": rho, "v_x": np.asarray(v_x, dtype=float), "v_y": np.asarray(v_y, dtype=float)}
    if v_z is not None:
        fields["v_z"] = np.asarray(v_z, dtype=float)
    for name, field in fields.items():
        if field.shape != (len(yc), len(xc)):
            raise ValueError(
                f"ring_accretion_rate: {name} has shape {field.shape}; the ring reducer"
                f" takes a two-axis cartesian slice of shape (ny, nx) = {(len(yc), len(xc))}"
            )
    radii = np.asarray(list(radii), dtype=float)
    reach = float(min(-xc[0], xc[-1], -yc[0], yc[-1]))
    for r_ex in radii:
        if not (np.isfinite(r_ex) and r_ex > 0.0):
            raise ValueError(f"ring_accretion_rate: ring radius {r_ex} is not finite and positive")
        if r_ex > reach:
            raise ValueError(
                f"ring_accretion_rate: the ring of radius {r_ex} leaves the cell centers"
                f" of the grid, x in [{xc[0]}, {xc[-1]}], y in [{yc[0]}, {yc[-1]}];"
                f" the largest ring about the origin has radius {reach}"
            )
    phi = (np.arange(n_phi) + 0.5) * (2.0 * np.pi / n_phi)
    dphi = 2.0 * np.pi / n_phi
    out = np.empty(len(radii))
    for kk, r_ex in enumerate(radii):
        xs = r_ex * np.cos(phi)
        ys = r_ex * np.sin(phi)
        sampled = {name: _bilinear(field, xc, yc, xs, ys) for name, field in fields.items()}
        u_x, u_y, _ = cartesian_ks_u_xy(sampled["v_x"], sampled["v_y"], xs, ys, mass, sampled.get("v_z"))
        out[kk] = -np.sum(sampled["rho"] * (u_x * xs + u_y * ys)) * dphi
    return out


def ring_accretion_from_checkpoint(
    data: Any,
    *,
    mass: float | None = None,
    radii: Sequence[float] | None = None,
    n_phi: int = 256,
) -> tuple[Array, dict[str, Any]]:
    """the ring fluxes of an opened two-axis cartesian kerr-schild checkpoint
    (`SimData`), the slice (x, y) through the hole: fluxes per unit length of z at
    `radii` (default: four radii between the horizon and half the domain edge) and the
    r_ex-invariance summary. a checkpoint on any other chart, background or number of
    grid axes is refused before a field is read; a box on three axes has a sphere for
    its extraction surface, which this reducer does not integrate."""
    meta = data.metadata
    if meta.spacetime != "schwarzschild_ks" or meta.coord_system != "cartesian" or meta.dimensions != 2:
        raise ValueError(
            "ring_accretion_from_checkpoint: needs a two-axis cartesian kerr-schild slice"
            f" (x, y); got (coords={meta.coord_system}, spacetime={meta.spacetime},"
            f" grid axes={meta.dimensions})"
        )
    bh_mass = float(mass if mass is not None else meta.schwarzschild_mass)
    _require_mass(bh_mass, "ring_accretion_from_checkpoint")
    mesh = data.mesh
    x1v = np.asarray(mesh.x1v, dtype=float)
    x2v = np.asarray(mesh.x2v, dtype=float)
    xc = 0.5 * (x1v[:-1] + x1v[1:])
    yc = 0.5 * (x2v[:-1] + x2v[1:])
    rho = data.get_field("rho")
    # the complete stored velocity in coordinate order, v_z included where stored
    (v_x, v_y, v_z), _ = stored_valencia_frame(data, mass=bh_mass)

    r_plus = 2.0 * bh_mass
    if radii is None:
        r_edge = 0.5 * min(abs(x1v[0]), x1v[-1], abs(x2v[0]), x2v[-1])
        radii = list(np.linspace(1.25 * r_plus, max(r_edge, 1.5 * r_plus), 4))
    mdot = ring_accretion_rate(rho, v_x, v_y, xc, yc, bh_mass, radii, n_phi=n_phi, v_z=v_z)
    cert = rex_invariance(mdot, np.asarray(radii, dtype=float), list(radii))
    return mdot, cert


def rex_invariance(
    mdot: Array,
    r: Array,
    radii: Sequence[float],
    *,
    domain: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """the certificate: the rate at the shell nearest each requested radius and the
    relative spread between them. a well-posed steady flow has a spread near truncation
    error. `mdot`/`r` are the per-shell arrays from `accretion_rate`.

    `domain` is the radial extent a request may fall in, the first to the last shell
    radius where none is given. a radius that is not finite or lies outside it, two
    radii that select one shell, and a request that leaves fewer than two shells are
    refused: a certificate holds two or more independent samples. the result states the
    requested radii beside the radii of the shells used (`actual_radii`), in the order
    of the request."""
    r = np.asarray(r, dtype=float)
    mdot = np.asarray(mdot, dtype=float)
    requested = [float(value) for value in radii]
    lo, hi = (float(np.min(r)), float(np.max(r))) if domain is None else (float(domain[0]), float(domain[1]))
    for r_ex in requested:
        if not np.isfinite(r_ex):
            raise ValueError(f"rex_invariance: extraction radius {r_ex} is not finite; requested {requested}")
        if not lo <= r_ex <= hi:
            raise ValueError(
                f"rex_invariance: extraction radius {r_ex} lies outside the measurable"
                f" domain [{lo}, {hi}]; requested {requested}"
            )
    shells = [int(np.argmin(np.abs(r - r_ex))) for r_ex in requested]
    for position, shell in enumerate(shells):
        if shell in shells[:position]:
            first = requested[shells.index(shell)]
            raise ValueError(
                f"rex_invariance: extraction radii {first} and {requested[position]} select"
                f" the same shell, r = {float(r[shell])}; each requested radius needs its"
                f" own shell"
            )
    if len(shells) < 2:
        raise ValueError(
            f"rex_invariance: a certificate compares two or more shells; requested {requested}"
        )
    actual = [float(r[shell]) for shell in shells]
    vals = mdot[shells]
    mean = float(np.mean(vals))
    spread = float((np.max(vals) - np.min(vals)) / abs(mean)) if mean != 0.0 else float("inf")
    return {
        "requested_radii": requested,
        "actual_radii": actual,
        "samples": {radius: float(value) for radius, value in zip(actual, vals)},
        "mean": mean,
        "relative_spread": spread,
    }


# =============================================================================
# the horizon ledger of a run
#
# an excised cartesian kerr-schild box that asks for its horizon ledger
# (`horizon_ledger`) carries one massless body, the horizon, in the `bodies`
# group of its checkpoints. once per accepted step the run sums its own
# densitized numerical fluxes of rest mass and of covariant (killing) energy, as
# the last stage of the step left them, through the cell faces that bound the
# cells with kerr-schild radius below 3 M = 1.5 r_+, and adds the inward sum
# times the step to the totals of that body. the surface is the stair-step of
# cell faces around the sphere r = 3 M; a positive mass total is accretion.
# this is a flux through a closed surface of a box on three axes, booked while
# the run advances; the reducers earlier in this file integrate stored
# primitives of spherical checkpoints and two-axis slices after the run.
# =============================================================================


def horizon_ledger(checkpoint: str) -> dict[str, float]:
    """the horizon ledger from the `bodies` group of a checkpoint: the running totals
    `total_accreted_mass` and `total_accreted_energy` (covariant energy) booked through
    the diagnostic surface since the start of the run, and the stored rates `mdot`,
    `edot` of the body. the rate over an interval is the difference of the totals of two
    checkpoints over the time between them. the horizon is the massless body (its
    gravity is the fixed metric, so `mass == 0` tells it from a newtonian sink)."""
    import h5py

    with h5py.File(checkpoint, "r") as f:
        if "bodies" not in f:
            raise ValueError(f"horizon_ledger: '{checkpoint}' has no bodies group")
        g = f["bodies"]
        mass = np.asarray(g["mass"], dtype=float)
        if mass.size == 0:
            raise ValueError("horizon_ledger: no bodies in the checkpoint")
        h = int(np.argmin(mass))  # the massless horizon (metric gravity)
        return {
            "mdot": float(np.asarray(g["accretion_rate"])[h]),
            "edot": float(np.asarray(g["accretion_energy_rate"])[h]),
            "total_accreted_mass": float(np.asarray(g["total_accreted_mass"])[h]),
            "total_accreted_energy": float(np.asarray(g["total_accreted_energy"])[h]),
        }


def horizon_ledger_series(checkpoints: Sequence[str]) -> dict[str, Array]:
    """the horizon accretion time series `(mdot, edot, totals)` over an ORDERED list of
    checkpoint files -- the Mdot(t) / Edot(t) record for the steady-state approach."""
    keys = ("mdot", "edot", "total_accreted_mass", "total_accreted_energy")
    rows = [horizon_ledger(cp) for cp in checkpoints]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
