# =============================================================================
# test_spherical_face_seeding_convention.py
#
# the seeding convention of the staggered field on a flat spherical grid of
# three axes, on a refinement sequence of the shipped polar shell example:
# - a face seeded with the circulation of the vector potential around it over
#   the induction weight (r^2 sin(theta_mid) dtheta dphi on a radial face)
#   has zero weighted face sum over every cell, before and after steps
# - the same faces summed with the exact radial area
#   r^2 (cos(theta_lo) - cos(theta_hi)) dphi leave (kappa - 1) times the
#   radial term, kappa = sin(dtheta / 2) / (dtheta / 2), which falls four
#   times per halving of dtheta
# - a radial face seeded with the exact-area mean of the same flux carries a
#   weighted face sum of that size, which the step conserves
# the rows beside the poles are left out: their polar faces lie on the axis.
# =============================================================================

import math

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi_configs.examples.newtonian.nmhd_polar_shell_3d import NewtonianPolarShell3D

GRIDS = [(8, 12, 8), (16, 24, 16), (32, 48, 32)]


def face_sums(b, bounds, cells, b0):
    """the largest over the cells away from the poles of abs(sum of weight times face value)
    over the cell volume, times dr / b0: with the induction weight on the radial faces, with
    the exact radial area, and the difference of the latter from (kappa - 1) times the
    radial term. `b` holds the three face arrays indexed (r, theta, phi)."""
    nr, nt, nphi = cells
    (r_lo, r_hi), (t_lo, t_hi), (p_lo, p_hi) = bounds
    dr, dt, dp = (r_hi - r_lo) / nr, (t_hi - t_lo) / nt, (p_hi - p_lo) / nphi
    r_face = r_lo + dr * np.arange(nr + 1)
    r_mid = 0.5 * (r_face[1:] + r_face[:-1])
    t_face = t_lo + dt * np.arange(nt + 1)
    t_mid = 0.5 * (t_face[1:] + t_face[:-1])
    rows = slice(1, nt - 1)
    radial = (r_face[1:, None, None] ** 2 * b[0][1:] - r_face[:-1, None, None] ** 2 * b[0][:-1])[:, rows]
    polar = (r_mid[:, None, None] * dr * dp * (np.sin(t_face[None, 1:, None]) * b[1][:, 1:] - np.sin(t_face[None, :-1, None]) * b[1][:, :-1]))[:, rows]
    azimuthal = (r_mid[:, None, None] * dr * dt * (b[2][:, :, 1:] - b[2][:, :, :-1]))[:, rows]
    induction = np.sin(t_mid)[None, rows, None] * dt * dp
    exact = (np.cos(t_face[:-1]) - np.cos(t_face[1:]))[None, rows, None] * dp
    volume = ((r_face[1:] ** 3 - r_face[:-1] ** 3) / 3.0)[:, None, None] * exact
    scale = dr / b0 / volume
    kappa = math.sin(0.5 * dt) / (0.5 * dt)
    weighted = np.abs((radial * induction + polar + azimuthal) * scale).max()
    by_area = np.abs((radial * exact + polar + azimuthal) * scale).max()
    remainder = np.abs((radial * exact + polar + azimuthal - (kappa - 1.0) * radial * induction) * scale).max()
    return weighted, by_area, remainder, dt


def seeded_faces(problem):
    nr, nt, nphi = problem.resolution
    generators = problem.initial_primitive_state()[1:]
    shapes = [(nphi, nt, nr + 1), (nphi, nt + 1, nr), (nphi + 1, nt, nr)]
    return [np.fromiter(gen(), dtype=float).reshape(shape).transpose(2, 1, 0) for gen, shape in zip(generators, shapes)]


def stored_faces(name):
    with h5py.File(name, "r") as fh:
        mag = fh["level_0/partition_0/hydro/magnetic"]
        return [np.asarray(mag[f"B{d + 1}/data"][()]).transpose(2, 1, 0) for d in range(3)]


def test_both_divergence_measures_on_a_refinement_sequence(tmp_path):
    by_area_seed, by_area_end = [], []
    for cells in GRIDS:
        p = NewtonianPolarShell3D.from_cli([])
        p.resolution = cells
        directory = tmp_path / "x".join(str(n) for n in cells)
        directory.mkdir()
        p.data_directory = str(directory) + "/"
        p.end_time = 10.0
        p.checkpoint_interval = 10.0
        seed = face_sums(seeded_faces(p), p.bounds, cells, p.b0)
        runner.run(p, compute_mode="cpu", max_steps=4)
        end = face_sums(stored_faces(sorted(directory.glob("*final*.h5"))[-1]), p.bounds, cells, p.b0)
        print(f"MEASURES {cells}: dtheta^2 / 24 = {seed[3] ** 2 / 24.0:.3e}; seed weighted {seed[0]:.3e} exact-area {seed[1]:.3e} remainder {seed[2]:.3e}; after 4 steps weighted {end[0]:.3e} exact-area {end[1]:.3e} remainder {end[2]:.3e}")
        for weighted, by_area, remainder, dt in (seed, end):
            # the weighted sum sits at rounding; the exact-area sum is the predicted
            # multiple of the radial term, below dtheta^2 / 24 and far above rounding
            assert weighted < 1.0e-12, (cells, weighted)
            assert remainder < 1.0e-12, (cells, remainder)
            assert 1.0e-3 * dt * dt / 24.0 < by_area < dt * dt / 24.0 * 1.5, (cells, by_area)
        by_area_seed.append(seed[1])
        by_area_end.append(end[1])
    # the sums above carry a factor dr, which halves along the sequence with dtheta: over dr
    # the exact-area sum is the divergence in units of b0, of order dtheta^2. measured, it
    # falls 3.63 then 3.87 times per halving, the largest cell lying in the second row from a
    # pole on every grid
    for series in (by_area_seed, by_area_end):
        per_width = [value * cells[0] for value, cells in zip(series, GRIDS)]
        for coarse, fine in zip(per_width, per_width[1:]):
            assert 3.4 < coarse / fine < 4.4, per_width


class _ExactAreaSeed(NewtonianPolarShell3D):
    """the same field with each radial face holding the flux over its exact area."""

    def initial_primitive_state(self):
        gas, bx, by, bz = super().initial_primitive_state()
        (t_lo, t_hi) = self.bounds[1]
        nr, nt, nphi = self.resolution
        dt = (t_hi - t_lo) / nt

        def radial():
            for _kk in range(nphi):
                for jj in range(nt):
                    t1, t2 = t_lo + jj * dt, t_lo + (jj + 1) * dt
                    for _ii in range(nr + 1):
                        yield self.b0 * (math.sin(t2) ** 2 - math.sin(t1) ** 2) / (2.0 * (math.cos(t1) - math.cos(t2)))

        return (gas, radial, by, bz)


def test_an_exact_area_seed_carries_a_weighted_face_sum_that_the_step_conserves(tmp_path):
    cells = GRIDS[0]
    p = _ExactAreaSeed.from_cli([])
    p.resolution = cells
    p.data_directory = str(tmp_path) + "/"
    p.end_time = 10.0
    p.checkpoint_interval = 10.0
    seed = face_sums(seeded_faces(p), p.bounds, cells, p.b0)
    runner.run(p, compute_mode="cpu", max_steps=4)
    end = face_sums(stored_faces(sorted(tmp_path.glob("*final*.h5"))[-1]), p.bounds, cells, p.b0)
    print(f"EXACT-AREA SEED {cells}: seed weighted {seed[0]:.3e} exact-area {seed[1]:.3e}; after 4 steps weighted {end[0]:.3e} exact-area {end[1]:.3e}")
    # the exact-area sum of this seed is at rounding and its weighted sum is not; the run
    # accepts it, and the step keeps the weighted sum where the seed left it
    assert seed[1] < 1.0e-12 and seed[0] > 1.0e-5, seed
    assert end[0] == pytest.approx(seed[0], rel=1.0e-9), (seed, end)
