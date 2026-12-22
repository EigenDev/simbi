# =============================================================================
# test_michel_monopole_seed.py
#
# the staggered seed of the 2D magnetized michel fixture and the divergence
# checker of its test, read as arrays before any solver runs.
#
# the fixture evolves on the kerr-schild chart at zero spin, whose spatial metric
# is diag(1 + 2M/r, r^2, r^2 sin^2(theta)). a radial monopole is divergence-free
# there when sqrt(gamma) B^r = r^2 sin(theta) sqrt(1 + 2M/r) B^r is the same on
# every radial face. the static schwarzschild slice has the measure
# r^2 sin(theta) / sqrt(1 - 2M/r) instead; a field that is divergence-free under
# one measure carries a divergence of relative size 4 M / r under the other.
#
# the measure is written out in this file, separately from the fixture and from
# the checker, so the three agree only when each is the kerr-schild measure.
# each test builds the generated arrays, sums the flux over all four faces of
# every cell of the logarithmic mesh, and compares with the largest face flux:
# - the fixture's seed balances and carries the same flux through the inner and
#   the outer boundary face, at unit mass and at mass 0.6
# - the checker reads zero on a kerr-schild monopole written here and reads the
#   predicted imbalance on the static-slice monopole
# - the field loop seed, a control with both face families nonzero, balances
#
# usage:
#   .venv/bin/python -m pytest simbi/simulation/tests/test_michel_monopole_seed.py
# =============================================================================
import numpy as np
import pytest

from simbi.simulation.tests.fixtures.gr_field_loop import GrFieldLoop
from simbi.simulation.tests.fixtures.gr_michel_magnetized_2d import (
    GrMichelMagnetized2D,
)
from simbi.simulation.tests.test_schwarzschild_michel_magnetized_2d import (
    _w_div_max_of_faces,
)

_MASSES = (1.0, 0.6)
_B_REF = 0.5
# rounding, relative to the largest face flux. the field loop divides a difference
# of potentials by the face weight, so its rounding is that of the potential;
# a wrong measure reads 9e-4 or more.
_BALANCED = 1.0e-12


def _kerr_schild_measure(mass: float, r, theta):
    return r * r * np.sin(theta) * np.sqrt(1.0 + 2.0 * mass / r)


def _static_slice_measure(mass: float, r, theta):
    return r * r * np.sin(theta) / np.sqrt(1.0 - 2.0 * mass / r)


def _problem(mass: float) -> GrMichelMagnetized2D:
    return GrMichelMagnetized2D.from_cli(
        [
            "--nr", "128",
            "--npolar", "16",
            "--b-ref", str(_B_REF),
            "--schwarzschild-mass", str(mass),
        ]
    )


def _mesh(p):
    """radial faces, polar faces of the problem's own grid."""
    r_f = np.array(p.radial_faces())
    (t_lo, t_hi) = p.bounds[1]
    th_f = np.linspace(t_lo, t_hi, p.npolar + 1)
    return r_f, th_f


def _seed(p):
    """the generated face arrays, shaped (npolar, nr + 1) and (npolar + 1, nr)."""
    _, b1, b2, _ = p.initial_primitive_state()
    radial = np.fromiter(b1(), float).reshape(p.npolar, p.nr + 1)
    polar = np.fromiter(b2(), float).reshape(p.npolar + 1, p.nr)
    return radial, polar


def _face_fluxes(measure, r_f, th_f, radial, polar):
    """flux through every radial and polar face: measure at the face center
    times the coordinate width of the face times the stored component."""
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    th_c = 0.5 * (th_f[:-1] + th_f[1:])
    d_r = np.diff(r_f)
    d_th = np.diff(th_f)
    through_radial = measure(r_f[None, :], th_c[:, None]) * d_th[:, None] * radial
    through_polar = measure(r_c[None, :], th_f[:, None]) * d_r[None, :] * polar
    return through_radial, through_polar


def _imbalance(measure, r_f, th_f, radial, polar) -> tuple[float, float]:
    """(largest net flux out of a cell, largest face flux)."""
    assert np.isfinite(radial).all() and np.isfinite(polar).all()
    through_radial, through_polar = _face_fluxes(measure, r_f, th_f, radial, polar)
    net = np.diff(through_radial, axis=1) + np.diff(through_polar, axis=0)
    assert net.shape == (len(th_f) - 1, len(r_f) - 1)
    scale = max(np.abs(through_radial).max(), np.abs(through_polar).max())
    return float(np.abs(net).max()), float(scale)


@pytest.mark.parametrize("mass", _MASSES)
def test_the_seed_carries_one_flux_through_every_radial_face(mass: float) -> None:
    p = _problem(mass)
    r_f, th_f = _mesh(p)
    radial, polar = _seed(p)
    assert radial.shape == (p.npolar, p.nr + 1) and polar.shape == (p.npolar + 1, p.nr)
    assert np.all(polar == 0.0)
    # the parameter b_ref is the stored component on the inner boundary face.
    assert np.all(radial[:, 0] == _B_REF)
    # the mesh is logarithmic: the widths grow by one ratio and span the bounds.
    widths = np.diff(r_f)
    assert r_f[0] == p.bounds[0][0] and abs(r_f[-1] / p.bounds[0][1] - 1.0) < 1e-13
    assert np.allclose(widths[1:] / widths[:-1], r_f[1] / r_f[0], rtol=1e-12)
    net, scale = _imbalance(
        lambda r, th: _kerr_schild_measure(mass, r, th), r_f, th_f, radial, polar
    )
    assert net <= _BALANCED * scale, (
        f"mass {mass}: net flux {net:.3e} of the face flux {scale:.3e}"
    )
    through_radial, _ = _face_fluxes(
        lambda r, th: _kerr_schild_measure(mass, r, th), r_f, th_f, radial, polar
    )
    outer_over_inner = through_radial[:, -1] / through_radial[:, 0]
    assert np.abs(outer_over_inner - 1.0).max() <= 1.0e-13, (
        f"mass {mass}: outer face flux is {outer_over_inner.max():.8f} of the inner"
    )
    # the closed form, face by face: B^r r^2 sqrt(1 + 2M/r) keeps its inner value.
    invariant = radial * r_f**2 * np.sqrt(1.0 + 2.0 * mass / r_f)
    assert np.abs(invariant / invariant[0, 0] - 1.0).max() <= 1.0e-13


@pytest.mark.parametrize("mass", _MASSES)
def test_the_checker_reads_the_kerr_schild_divergence(mass: float) -> None:
    p = _problem(mass)
    r_f, th_f = _mesh(p)
    polar = np.zeros((p.npolar + 1, p.nr))
    balanced = np.broadcast_to(
        _B_REF
        * _kerr_schild_measure(mass, r_f[0], 1.0)
        / _kerr_schild_measure(mass, r_f, 1.0),
        (p.npolar, p.nr + 1),
    )
    static = np.broadcast_to(
        _B_REF
        * _static_slice_measure(mass, r_f[0], 1.0)
        / _static_slice_measure(mass, r_f, 1.0),
        (p.npolar, p.nr + 1),
    )
    net, scale = _w_div_max_of_faces(p, balanced, polar)
    assert net <= _BALANCED * scale, (
        f"mass {mass}: the checker reads {net:.3e} on a balanced monopole"
    )
    # the static-slice monopole on the kerr-schild slice: the flux through a
    # radial face grows as sqrt((1 + 2M/r)(1 - 2M/r)) = sqrt(1 - 4M^2/r^2).
    growth = np.sqrt(1.0 - 4.0 * mass * mass / r_f**2)
    th_c = 0.5 * (th_f[:-1] + th_f[1:])
    inner = _B_REF * _kerr_schild_measure(mass, r_f[0], th_c) * np.diff(th_f)
    predicted = np.abs(inner[:, None] * np.diff(growth / growth[0])[None, :]).max()
    assert predicted > 1.0e-3 * scale
    net, scale = _w_div_max_of_faces(p, static, polar)
    assert abs(net / predicted - 1.0) <= 1.0e-10, (
        f"mass {mass}: the checker reads {net:.6e} on the static-slice monopole, "
        f"predicted {predicted:.6e}"
    )
    own, _ = _imbalance(
        lambda r, th: _kerr_schild_measure(mass, r, th), r_f, th_f, static, polar
    )
    assert abs(own / predicted - 1.0) <= 1.0e-10


def test_the_field_loop_seed_balances_with_both_face_families() -> None:
    p = GrFieldLoop.from_cli(["--nr", "128", "--npolar", "64", "--inflow", "0.3"])
    r_f = np.array(p.radial_faces())
    th_f = np.array(p.theta_faces())
    radial, polar = _seed(p)
    assert np.abs(radial).max() > 0.0 and np.abs(polar).max() > 0.0
    mass = p.schwarzschild_mass
    net, scale = _imbalance(
        lambda r, th: _kerr_schild_measure(mass, r, th), r_f, th_f, radial, polar
    )
    assert net <= _BALANCED * scale, f"net flux {net:.3e} of the face flux {scale:.3e}"
    wrong, _ = _imbalance(
        lambda r, th: _static_slice_measure(mass, r, th), r_f, th_f, radial, polar
    )
    # the two measures differ by a factor that changes by 9.4e-4 across one cell
    # of this grid; eight orders above the balance read with the chart's measure.
    assert wrong > 1.0e-4 * scale, (
        f"the static-slice measure reads {wrong:.3e} of {scale:.3e}: this seed "
        "cannot tell the two measures apart"
    )
