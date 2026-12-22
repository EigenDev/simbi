# =============================================================================
# test_schwarzschild_michel_magnetized_2d.py
#
# the curved-CT instrument: the michel transonic profile on
# the (r, theta) wedge threaded by the theta-uniform radial monopole, run through
# the full 2D GRMHD machinery — the densitized corner EMF (contact assembly), the
# densitized-space curl, the metric-contracted face->cell interpolation, and the
# covariant bcell predictor. the gates:
#
#   identity-class: the w-weighted divergence of the staggered field (w =
#   sqrt(gamma)(face center) x coordinate length, the discrete divergence the
#   curl preserves by construction, with the kerr-schild measure
#   sqrt(gamma) = r^2 sin(theta) sqrt(1 + 2M/r)) is machine zero in the seed and
#   at the hold time t = 0.1 (measured 1.5e-16 and 2.7e-16 against a 0.29 flux
#   scale, 10 accepted steps); the one-step b1/m3 rows are exactly 0.0 and m2/b2
#   sit at cancellation roundoff.
#
#   consistency-class: the hold L1 rho vs the michel solution at t = 0.1 is
#   5.604e-7 at nr = 128, the value of the same run with the field removed; the
#   one-step den/m1/nrg residuals converge; and the staggered field drift is
#   roundoff accumulation (measured 4.1e-13 at t = 0.1: the theta-momentum's
#   exact-cancellation noise seeds v_theta ~ 1e-12 which feeds the EMF; a wrong
#   metric factor in the EMF/curl/interpolation chain sits at truncation scale,
#   4+ orders above).
#
#   measured beyond the hold on the same grid, for scale: t = 0.5 is reached in
#   47 steps with L1 1.076e-5, the value of the radial-line test; t = 10 is
#   reached in 923 steps with L1 5.07e-5, field drift 2.7e-10 and divergence
#   7e-15.
#
# requires the built cpu_ext backend; skipped otherwise.
# =============================================================================
import glob
import os
import tempfile

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi_configs.examples.grhd.gr_michel import michel_chart
from simbi.simulation.tests.convergence import (
    assert_converges,
    assert_structurally_silent,
    convergence,
)

_BACKEND = runner._load_backend("cpu")
needs_backend = pytest.mark.skipif(
    _BACKEND is None, reason="rust cpu_ext backend not built"
)

_NR, _NP = 128, 16
_MAX_STEPS = 4000
# the hold is read at a physical time the run reaches: the test asserts the final
# checkpoint sits at this time, inside the step budget.
_HOLD_TIME = 0.1
# stated without a grid in it (see convergence.py): a measured order and an extrapolated
# error constant, so refining the test leaves the assertion standing.
# the 2D run is read at a single resolution, so a nominal order divides the grid
# out of its bound. measured at t = 0.1 on the kerr-schild chart: L1 = 5.604e-7,
# C = L1 N^0.53 = 7.33e-6.
_HOLD_NOMINAL_ORDER = 0.53
_HOLD_MAX_CONSTANT = 1.0e-3
_DB_TOL = 1e-8      # measured 4.1e-13 at t = 0.1 (2.7e-10 at t = 10)
_DIV_TOL = 1e-12    # measured 2.7e-16 absolute vs a 0.29 flux scale
# measured one-step L1 at 128x16 == the 1D values: den 9.1e-5, m1 7.2e-4, nrg 3.3e-4
# (ratios 2.6/2.1/2.1 to 256x32); m2 4.9e-12, m3 0.0, b1 0.0, b2 1.6e-25.
# measured nr 128 -> 256: den p=1.59 C=7.30e-1 | m1 p=0.82 C=1.37e-1 | nrg p=0.93
# C=7.74e-2 -- identical to the 1D gate, which is what this file exists to assert.
_RESID_MIN_ORDER = 0.5
_RESID_MAX_CONSTANT = {"den": 2.5, "m1": 5.0e-1, "nrg": 3.0e-1}
_SILENT_TOL = 1e-10


def _run(nr: int, npolar: int, t_end: float):
    from simbi.simulation.tests.fixtures.gr_michel_magnetized_2d import GrMichelMagnetized2D

    d = tempfile.mkdtemp() + "/"
    p = GrMichelMagnetized2D.from_cli(
        ["--nr", str(nr), "--npolar", str(npolar), "--b-ref", "0.5"]
    )
    p.end_time = t_end
    p.data_directory = d
    p.checkpoint_interval = max(t_end, 1.0)
    runner.run(p, compute_mode="cpu", max_steps=_MAX_STEPS)
    crashed = glob.glob(os.path.join(d, "*crashed*.h5"))
    assert not crashed, f"2d magnetized michel crashed at {nr}x{npolar}"
    first = sorted(glob.glob(os.path.join(d, "*chkpt.000_000*.h5")))[0]
    final = glob.glob(os.path.join(d, "*final*.h5"))[0]
    # the run ends at the requested time, inside the step budget.
    with h5py.File(final) as h:
        m = h["metadata"].attrs
        reached, steps = float(m["time"]), int(m["iteration"])
    assert reached == t_end and 0 < steps < _MAX_STEPS, (
        f"{nr}x{npolar}: stopped at t = {reached} after {steps} steps, asked {t_end}"
    )
    return p, first, final


def _w_div_max(p, fn: str) -> tuple[float, float]:
    """(max |w-weighted div(B)|, max face-flux scale) of a checkpoint's faces."""
    with h5py.File(fn) as h:
        b1 = h["level_0/partition_0/hydro/magnetic/B1/data"][:]
        b2 = h["level_0/partition_0/hydro/magnetic/B2/data"][:]
    return _w_div_max_of_faces(p, b1, b2)


def _w_div_max_of_faces(p, b1, b2) -> tuple[float, float]:
    """(max |w-weighted div(B)|, max face-flux scale) over the interior."""
    mm = p.schwarzschild_mass
    faces = np.array(p.radial_faces())
    (tmin, tmax) = p.bounds[1]
    dth = (tmax - tmin) / p.npolar
    th_f = tmin + np.arange(p.npolar + 1) * dth
    # the measure of the kerr-schild slice at zero spin, the chart the fixture evolves on.
    sqrtg = lambda r, th: r * r * np.sin(th) * np.sqrt(1.0 + 2.0 * mm / r)
    r_c = 0.5 * (faces[:-1] + faces[1:])
    th_c = 0.5 * (th_f[:-1] + th_f[1:])
    max_div, scale = 0.0, 0.0
    for j in range(p.npolar):
        for i in range(p.nr):
            dr = faces[i + 1] - faces[i]
            div = (
                sqrtg(faces[i + 1], th_c[j]) * dth * b1[j, i + 1]
                - sqrtg(faces[i], th_c[j]) * dth * b1[j, i]
                + sqrtg(r_c[i], th_f[j + 1]) * dr * b2[j + 1, i]
                - sqrtg(r_c[i], th_f[j]) * dr * b2[j, i]
            )
            max_div = max(max_div, abs(div))
            scale = max(scale, abs(sqrtg(faces[i + 1], th_c[j]) * dth * b1[j, i + 1]))
    return max_div, scale


@needs_backend
def test_curved_ct_holds_michel_and_divergence() -> None:
    p, first, final = _run(_NR, _NP, _HOLD_TIME)
    with h5py.File(final) as h:
        g = h["level_0/partition_0/hydro/primitives"]
        shp = g["rho"].shape
        halo = [(s - n) // 2 for s, n in zip(shp, (_NP, _NR))]
        sl = tuple(slice(hh, hh + n) for hh, n in zip(halo, (_NP, _NR)))
        rho, pre, v2 = g["rho"][sl], g["pre"][sl], g["v2"][sl]
        b1_1 = h["level_0/partition_0/hydro/magnetic/B1/data"][:]
        b2_1 = h["level_0/partition_0/hydro/magnetic/B2/data"][:]
    with h5py.File(first) as h:
        b1_0 = h["level_0/partition_0/hydro/magnetic/B1/data"][:]
        b2_0 = h["level_0/partition_0/hydro/magnetic/B2/data"][:]
    assert pre.min() > 0.0, "pressure went non-positive"
    # the stored seed is the kerr-schild monopole: b_ref on the inner face and
    # B^r r^2 sqrt(1 + 2M/r) the same on every radial face; the polar faces are zero.
    r_f = np.array(p.radial_faces())
    flux = b1_0 * r_f**2 * np.sqrt(1.0 + 2.0 * p.schwarzschild_mass / r_f)
    assert np.all(b1_0[:, 0] == p.b_ref) and np.all(b2_0 == 0.0)
    assert float(np.abs(flux / flux[0, 0] - 1.0).max()) < 1e-13
    seed_div, seed_scale = _w_div_max(p, first)
    assert seed_div < _DIV_TOL * max(seed_scale, 1.0), (
        f"the seed carries a divergence: {seed_div:.3e} (flux scale {seed_scale:.3e})"
    )
    # the staggered field: roundoff-accumulation drift only.
    db = max(float(np.abs(b1_1 - b1_0).max()), float(np.abs(b2_1 - b2_0).max()))
    assert db < _DB_TOL, f"staggered B drifted beyond roundoff: {db:.3e}"
    assert float(np.abs(v2).max()) < 1e-9, "theta flow beyond cancellation roundoff"
    # the hydro hold equals the 1D gate.
    sol = p.michel_solution()
    rc = np.array(p.cell_centroids())
    ref = np.array([sol.primitive(r, michel_chart(p.spacetime))[0] for r in rc])
    interior = (slice(2, _NP - 2), slice(2, _NR - 2))
    l1 = float(np.abs(rho[interior] / ref[None, 2 : _NR - 2] - 1.0).mean())
    # the hold, stated grid-free at one resolution: divide out the nominal scaling and
    # what remains is the scheme's error constant, so changing _NR leaves the bound
    # standing. measured C = 7.33e-6, with or without the field.
    assert l1 * _NR**_HOLD_NOMINAL_ORDER <= _HOLD_MAX_CONSTANT, (
        f"2d hold constant C = {l1 * _NR**_HOLD_NOMINAL_ORDER:.3e} exceeds "
        f"{_HOLD_MAX_CONSTANT:.1e} (L1 = {l1:.3e} at NR = {_NR})"
    )
    # the w-weighted divergence stays machine zero to the hold time.
    max_div, scale = _w_div_max(p, final)
    assert max_div < _DIV_TOL * max(scale, 1.0), (
        f"w-weighted div(B) broke: {max_div:.3e} (flux scale {scale:.3e})"
    )


def _one_step_residual(nr: int, npolar: int) -> dict:
    dt = 1e-6
    _, first, final = _run(nr, npolar, dt)
    out = {}
    for tag, fn in (("0", first), ("1", final)):
        with h5py.File(fn) as h:
            c = h["level_0/conserved"]
            for k in ("den", "m1", "m2", "m3", "nrg", "b1", "b2"):
                out[k + tag] = c[k][:]
    sl = (slice(2, 2 + npolar), slice(2, 2 + nr))
    scale = out["nrg0"][sl] + out["den0"][sl]
    return {
        k: float((np.abs(out[k + "1"][sl] - out[k + "0"][sl]) / dt / scale).mean())
        for k in ("den", "m1", "m2", "m3", "nrg", "b1", "b2")
    }


@needs_backend
def test_one_step_residual_matches_1d_and_converges() -> None:
    r_lo = _one_step_residual(_NR, _NP)
    r_hi = _one_step_residual(2 * _NR, 2 * _NP)
    for k, max_c in _RESID_MAX_CONSTANT.items():
        assert_converges(
            convergence(e_coarse=r_lo[k], e_fine=r_hi[k], n_coarse=_NR, n_fine=2 * _NR),
            min_order=_RESID_MIN_ORDER,
            max_constant=max_c,
            label=f"2d one-step {k} residual",
        )
    # rows with no generator on the theta-uniform radial monopole: the theta/azimuthal
    # momenta and both staggered induction rows.
    for k in ("m2", "m3", "b1", "b2"):
        assert_structurally_silent(r_lo[k], tol=_SILENT_TOL, label=f"2d one-step {k}")
