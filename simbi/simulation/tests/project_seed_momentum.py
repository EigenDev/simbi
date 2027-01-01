# =============================================================================
# project_seed_momentum.py
#
# check residual drift and spin in the seed across refinement levels.
# usage:
#  python -m pytest simbi/simulation/tests/project_seed_momentum.py
# =============================================================================
import numpy as np

from simbi_configs.science.projects.porous_turbulent_accretor import PorousTurbulentAccretor


def test_the_seed_carries_no_coherent_drift_or_spin() -> None:
    """the backend applies the declared delta verbatim, so a net linear or angular
    momentum in the seed survives into the run -- and net L is CONSERVED while the
    random pool decays, so a coherent axis only grows in relative terms. random
    phases keep both far below the scale where they could contaminate the support
    measurement; a mode table built with correlated phases or directions would not,
    and would show up here rather than as a slow spin-up mid-run."""
    problem = PorousTurbulentAccretor(seed_epsilon=1.0 / 16.0, initial_profile="hydrostatic")
    rows = np.asarray(problem._seed_mode_table())
    onset, width = problem._seed_taper()
    gamma, gm = problem.adiabatic_index, problem.central_mass
    rho_inf, cs_inf = problem.ambient_density, problem.ambient_sound_speed

    def ramp(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t)

    def field(points):
        radius = np.linalg.norm(points, axis=1)
        step, dstep = ramp((radius - onset) / width)
        envelope, d_envelope = 1.0 - step, -dstep / width
        rhat = points / np.maximum(radius, 1e-300)[:, None]
        out = np.zeros_like(points)
        for row in rows:
            kk, ee, amp, phase, r_cut = row[:3], row[3:6], row[6], row[7], row[8]
            ff, dff = envelope.copy(), d_envelope.copy()
            if r_cut > 0.0:
                half = 0.5 * r_cut
                cut, dcut = ramp((radius - half) / half)
                dff = dff * (1.0 - cut) + ff * (-dcut / half)
                ff = ff * (1.0 - cut)
            theta = points @ kk + phase
            out += amp * (
                ff[:, None] * np.cross(kk, ee) * np.cos(theta)[:, None]
                + dff[:, None] * np.cross(rhat, ee) * np.sin(theta)[:, None]
            )
        return out

    # the composite the backend seeds: root plus each level, minus covered cells.
    regions = problem.refinement_regions or []
    box = problem.domain_radius * problem.bondi_radius
    cells = 24  # coarse per level; the ratio is a bulk statistic, not a resolved one
    l_net, l_pool = np.zeros(3), 0.0
    p_net, p_pool = np.zeros(3), 0.0
    for level in range(len(regions) + 1):
        half = box if level == 0 else regions[level - 1][1]
        dx = 2.0 * half / cells
        axis = -half + (np.arange(cells) + 0.5) * dx
        zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
        points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
        if level < len(regions):
            points = points[~np.all(np.abs(points) < regions[level][1], axis=1)]
        radius = np.linalg.norm(points, axis=1)
        rho = rho_inf * (
            1.0 + (gamma - 1.0) * gm / (cs_inf**2 * np.maximum(radius, 1e-12))
        ) ** (1.0 / (gamma - 1.0))
        mass = rho * dx**3
        vel = field(points)
        ang = np.cross(points, vel)
        l_net += (mass[:, None] * ang).sum(axis=0)
        l_pool += (mass * np.linalg.norm(ang, axis=1)).sum()
        p_net += (mass[:, None] * vel).sum(axis=0)
        p_pool += (mass * np.linalg.norm(vel, axis=1)).sum()

    spin = np.linalg.norm(l_net) / l_pool
    drift = np.linalg.norm(p_net) / p_pool
    assert l_pool > 0.0 and p_pool > 0.0, "the seed carries no circulation to measure"
    assert spin < 0.05, (
        f"the seed carries a coherent angular momentum of {spin:.3%} of its "
        "circulation pool; net L is conserved while the pool decays, so this sets a "
        "floor on the measured support"
    )
    assert drift < 0.10, (
        f"the seed carries a coherent drift of {drift:.3%} of its momentum pool, "
        "which acts as an imposed wind on the accretor"
    )
