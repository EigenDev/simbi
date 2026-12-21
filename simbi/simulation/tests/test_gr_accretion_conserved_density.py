# =============================================================================
# test_gr_accretion_conserved_density.py
#
# the radial rest-mass current of the accretion reducer against the conserved
# density a schwarzschild run stores, on the initial checkpoint and on the
# checkpoint after one step.
#
# the rest-mass current through a sphere is rho u^r = D (v^r - beta^r / alpha)
# with D = rho W. a run stores D for the magnetized gas, with its metric at the
# volume centroid of each cell, and sqrt(det gamma) D for the gas, with its
# metric at the midpoint. the reference is built from the raw datasets of the
# file (the conserved `den` and the primitive `v1`) and closed forms written
# here,
#   h = 1 + 2M/r,  beta^r / alpha = 2M / (r sqrt(h)),
#   sqrt(det gamma) = sqrt(h) r^2 sin(theta),  alpha sqrt(det gamma) = r^2 sin(theta)
# so it holds no lorentz factor and reads no velocity component but the radial
# one: the reducer agrees only where its W carries every stored component.
#
# the rate integrates the current over r^2 sin(theta) dtheta dphi. the reducer
# takes that area at the radius where the run evaluates the metric and the
# conserved state of the cell: the volume centroid r_c for the magnetized gas,
# the arithmetic midpoint r_m for the gas, whose conserved density carries the
# area at r_m. the reference rate is built from the raw `den` and `v1` alone,
#   -oint den (alpha v^r - beta^r) dtheta dphi   for the gas (den = sqrt(det gamma) D),
#   -oint den (v^r - beta^r / alpha) r_c^2 sin(theta) dtheta dphi   for the magnetized gas,
# 4 pi on the line, which lies on the equator. the reducer equals it to
# rounding. negative control on the same files: the gas rate with the area at
# the centroid differs by (r_c / r_m)^2, more than 1e-4. a requested radius
# between the half-way points of two midpoints and of two centroids selects the
# outer shell of a gas file and the inner shell of a magnetized one, and the
# certificate reports the radius asked for beside the radius used.
#
# cases: gas on the spherical line and on the (r, theta) plane with two and with
# three stored velocity components, magnetized gas on the spherical line with
# both transverse components, linear and logarithmic radial spacing, with and
# without transverse motion.
#
# run: pytest -m simulation simbi/simulation/tests/test_gr_accretion_conserved_density.py
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.gr_accretion import accretion_from_checkpoint, radial_mass_current
from simbi.reader.io import read_checkpoint
from simbi.simulation import runner
from simbi.simulation.tests.test_reader_conserved_consistency import (
    ADVANCED,
    MASS,
    PRE,
    RHO,
    TOLERANCE,
    departure,
    problem_class,
    raw_conserved,
)
from simbi.types import CellSpacing, CoordSystem, Regime, Spacetime

pytestmark = pytest.mark.simulation

BOUNDS_R, BOUNDS_THETA = (3.0, 9.0), (0.6, 2.4)
LINE, PLANE = 16, (12, 10)
FIELD = (0.03, 0.01, 0.008)

# velocity: the stored components in stored order. dropped: a lower bound on the largest
# error over the cells that leaving the transverse components out of the lorentz factor
# makes in the current; measured 22% on the magnetized line and 18% on the rotating plane
CASES = {
    "rhd r linear": dict(regime=Regime.RHD, cells=LINE, spacing=CellSpacing.LINEAR, velocity=(-0.1,)),
    "rhd r log": dict(regime=Regime.RHD, cells=LINE, spacing=CellSpacing.LOG, velocity=(-0.1,)),
    "rhd (r, theta), two components": dict(regime=Regime.RHD, cells=PLANE, spacing=CellSpacing.LINEAR, velocity=(-0.1, 0.02)),
    "rhd (r, theta), three components": dict(
        regime=Regime.RHD, cells=PLANE, spacing=CellSpacing.LINEAR, velocity=(-0.1, 0.02, 0.065), dropped=0.1,
    ),
    "rhd (r, theta), three components at rest across": dict(
        regime=Regime.RHD, cells=PLANE, spacing=CellSpacing.LINEAR, velocity=(-0.1, 0.0, 0.0),
    ),
    "rhd (r, theta), log": dict(
        regime=Regime.RHD, cells=PLANE, spacing=CellSpacing.LOG, velocity=(-0.1, 0.02, 0.065), dropped=0.1,
    ),
    "rmhd r linear": dict(
        regime=Regime.RMHD, cells=LINE, spacing=CellSpacing.LINEAR, velocity=(-0.1, 0.055, 0.045), dropped=0.2,
    ),
    "rmhd r log": dict(
        regime=Regime.RMHD, cells=LINE, spacing=CellSpacing.LOG, velocity=(-0.1, 0.055, 0.045), dropped=0.2,
    ),
    "rmhd r radial": dict(regime=Regime.RMHD, cells=LINE, spacing=CellSpacing.LINEAR, velocity=(-0.1, 0.0, 0.0)),
}


def run(case, directory):
    plane = isinstance(case["cells"], tuple)
    bounds = [BOUNDS_R, BOUNDS_THETA] if plane else [BOUNDS_R]
    problem = problem_class(case["cells"], bounds).from_cli([])
    problem.regime, problem.coord_system = case["regime"], CoordSystem.SPHERICAL
    problem.spacetime = Spacetime.SCHWARZSCHILD_KS
    problem.x1_spacing = case["spacing"]
    problem.row = (RHO, *case["velocity"], PRE)
    problem.field = FIELD if case["regime"] == Regime.RMHD else ()
    problem.data_directory = str(directory) + "/"
    runner.run(problem, compute_mode="cpu", max_steps=1)
    initial, final = sorted(directory.glob("*000_000.h5")), sorted(directory.glob("*final*.h5"))
    assert len(initial) == 1 and len(final) == 1, sorted(directory.iterdir())
    return [("initial", initial[0], 0), ("evolved", final[0], 1)]


def raw_primitive(path, name, ndim):
    with h5py.File(path, "r") as fh:
        halo = int(fh["level_0/mesh"].attrs["halo_width"])
        return np.asarray(fh[f"level_0/partition_0/hydro/primitives/{name}"][()])[(slice(halo, -halo),) * ndim]


def radial_edges(case):
    cells = case["cells"][0] if isinstance(case["cells"], tuple) else case["cells"]
    fraction = np.arange(cells + 1) / cells
    lo, hi = BOUNDS_R
    return lo * (hi / lo) ** fraction if case["spacing"] == CellSpacing.LOG else lo + (hi - lo) * fraction


@pytest.mark.parametrize("label", sorted(CASES))
def test_radial_current_follows_the_stored_conserved_density(tmp_path, label):
    case = CASES[label]
    plane = isinstance(case["cells"], tuple)
    ndim = 2 if plane else 1
    magnetized = case["regime"] == Regime.RMHD
    edges = radial_edges(case)
    lo, hi = edges[:-1], edges[1:]
    middle, centroid = 0.5 * (lo + hi), 0.75 * (hi**4 - lo**4) / (hi**3 - lo**3)
    # the radius at which the run evaluates its metric
    r = centroid if magnetized else middle
    if plane:
        theta_edges = BOUNDS_THETA[0] + (BOUNDS_THETA[1] - BOUNDS_THETA[0]) * np.arange(PLANE[1] + 1) / PLANE[1]
        sine = np.sin(0.5 * (theta_edges[:-1] + theta_edges[1:]))[:, None]
        width = np.diff(theta_edges)[:, None]
    else:
        sine = 1.0
    h = 1.0 + 2.0 * MASS / r
    shift_over_lapse = 2.0 * MASS / (r * np.sqrt(h))
    conserved = []
    for stage, path, iteration in run(case, tmp_path):
        data = SimData(read_checkpoint(str(path)).unwrap())
        assert data.metadata.spacetime == "schwarzschild_ks" and data.metadata.regime == case["regime"].value
        # the radial edges of the file are those of the requested spacing
        assert np.max(np.abs(np.asarray(data.mesh.x1v) / edges - 1.0)) < 1e-14
        assert case["spacing"].value in data.mesh.spacing_types
        stored = [name for name in ("v1", "v2", "v3") if name in data.available_fields()]
        assert len(stored) == len(case["velocity"]), stored
        den = raw_conserved(path, ndim, iteration)["den"]
        conserved.append(den)
        v_r = raw_primitive(path, "v1", ndim)
        density = den if magnetized else den / (np.sqrt(h) * r**2 * sine)
        current = density * (v_r - shift_over_lapse)
        # the gas rate from the raw fields with no area of the test's own: the conserved
        # density is densitized, alpha = 1 / sqrt(h) and beta^r = (2M / r) / h
        if not magnetized:
            integrand = den * (v_r / np.sqrt(h) - 2.0 * MASS / (r * h))
            densitized = -2.0 * np.pi * np.sum(width * integrand, axis=0) if plane else -4.0 * np.pi * integrand

        measured = radial_mass_current(data)
        mdot, cert = accretion_from_checkpoint(data)
        errors = {"current": departure(current, measured)}
        # the rate of the raw fields, with the area the conserved density carries
        if plane:
            raw_rate = -2.0 * np.pi * np.sum(width * r**2 * sine * current, axis=0)
        else:
            raw_rate = -4.0 * np.pi * r**2 * current
        errors["rate"] = departure(raw_rate, mdot)
        if not magnetized:
            errors["densitized rate"] = departure(densitized, mdot)
        # the area at the other radius of the cell: the centroid for the gas, the midpoint
        # for the magnetized gas
        other = middle if magnetized else centroid
        area_ratio = (other / r) ** 2
        print(label, stage, errors, "other area ratio - 1", float(np.max(np.abs(area_ratio - 1.0))))
        assert max(errors.values()) < TOLERANCE, (stage, errors)
        # negative control: the rate with the area at the other radius misses on every shell
        assert np.min(np.abs(area_ratio - 1.0)) > 1e-4, stage
        assert departure(raw_rate * area_ratio, mdot) > 1e-4, stage
        assert len(cert["actual_radii"]) == 4 and cert["requested_radii"] == cert["actual_radii"]
        assert all(np.min(np.abs(r / radius - 1.0)) < 1e-14 for radius in cert["actual_radii"]), cert["actual_radii"]

        # a radius between the half-way point of two midpoints and that of two centroids:
        # the nearest midpoint is the outer cell, the nearest centroid the inner one
        inner = 1
        turn = 0.5 * (middle[inner] + middle[inner + 1]), 0.5 * (centroid[inner] + centroid[inner + 1])
        asked = 0.5 * (turn[0] + turn[1])
        assert turn[1] - turn[0] > 1e-4 * asked, turn
        assert int(np.argmin(np.abs(middle - asked))) == inner + 1 and int(np.argmin(np.abs(centroid - asked))) == inner
        chosen = inner if magnetized else inner + 1
        far = float(r[-2])
        _, asked_cert = accretion_from_checkpoint(data, radii=[asked, far])
        assert asked_cert["requested_radii"] == [asked, far]
        assert abs(asked_cert["actual_radii"][0] / r[chosen] - 1.0) < 1e-14, (asked_cert["actual_radii"], r[chosen])
        assert asked_cert["samples"][asked_cert["actual_radii"][0]] == float(mdot[chosen])

        # the lorentz factor of the radial (and, on a plane, polar) motion alone, at the
        # metric sample of the run: what a reading without the other components gives
        partial = h * v_r**2
        if plane and len(stored) >= 2:
            partial = partial + r**2 * raw_primitive(path, "v2", ndim) ** 2
        short = raw_primitive(path, "rho", ndim) * (v_r - shift_over_lapse) / np.sqrt(1.0 - partial)
        dropped = float(np.max(np.abs(short / current - 1.0)))
        print(label, stage, "error of the reading without the transverse components", dropped)
        if "dropped" in case:
            assert dropped > case["dropped"], (stage, dropped)
        elif stage == "initial":
            assert dropped < TOLERANCE, (stage, dropped)
    # the second checkpoint holds a later state
    change = departure(conserved[0], conserved[1])
    assert change > ADVANCED, change
