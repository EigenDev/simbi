# =============================================================================
# test_dispatch_guard.py
#
# the dims/coords dispatch macros must fail loud on a non-minkowski spacetime
# that has no baked GR kernel, never silently fall through to a flat
# `(dims, coords)` arm and run on a Minkowski metric — wrong physics with zero
# warning.
#
# strategy: take a baked GR config (GrMichel: 1D spherical Schwarzschild) and
# flip its spacetime to one that is unbaked for that (dims, coords). the IC stays
# valid (still spherical, r-based), so the run reaches the dispatch and must raise
# the dispatch guard.
#
# the sibling rejection is also covered here: a curved spacetime on a
# non-relativistic regime (the non-relativistic kernel rows are never baked with a
# spacetime slug) must be rejected before dispatch — dropping that guard would
# silently run flat gravity-free physics on a config that asked for GR.
# =============================================================================
import pytest

from simbi.simulation import runner
from simbi.types import Solver, Spacetime

_BACKEND = runner._load_backend("cpu")
needs_backend = pytest.mark.skipif(
    _BACKEND is None, reason="rust cpu_ext backend not built"
)

from simbi_configs.examples.grhd.gr_michel import GrMichel
from simbi_configs.examples.newtonian.sod import SodProblem


def test_horizon_penetrating_spacetime_names_identify_the_solution() -> None:
    assert Spacetime.SCHWARZSCHILD_KS.value == "schwarzschild_ks"
    assert Spacetime.KERR_KS.value == "kerr_ks"
    assert "KERR_SCHILD" not in Spacetime.__members__
    assert "KERR" not in Spacetime.__members__


class _UnbakedKerrMichel(GrMichel):
    # (1, spherical, kerr) is not a baked GR-hydro arm (only 2D spherical kerr is);
    # the dispatch guard must reject it before it can reach the flat (1, spherical) arm.
    spacetime: Spacetime = Spacetime.KERR_KS


@needs_backend
def test_dispatch_rejects_unbaked_gr_spacetime():
    p = _UnbakedKerrMichel.from_cli(["--resolution", "16"])
    with pytest.raises(Exception, match="no baked GR|refusing to run silently|Minkowski"):
        runner.run(p, compute_mode="cpu", max_steps=400)


@needs_backend
def test_baked_gr_spacetime_still_dispatches():
    # regression: the guard must not reject a genuinely baked GR combo. the default
    # GrMichel (1D spherical Schwarzschild) is baked; run a couple of steps and assert
    # it does not raise the dispatch guard (it gets past it into real evolution).
    p = GrMichel.from_cli(["--resolution", "16", "--end-time", "0.001"])
    # any exception here must not be the dispatch guard (baked combos dispatch fine).
    try:
        runner.run(p, compute_mode="cpu", max_steps=400)
    except Exception as e:  # pragma: no cover - only trips on a real regression
        assert "no baked GR" not in str(e) and "refusing to run silently" not in str(e), (
            f"the dispatch guard wrongly rejected a BAKED GR combo: {e}"
        )


class _NewtonianOnSchwarzschild(SodProblem):
    # a non-relativistic regime (newtonian) with a curved spacetime: the non-relativistic kernel rows
    # are never baked with a spacetime slug, so the regime-vs-spacetime guard must reject this before
    # dispatch. the mass is positive so the GR-parameter check, which rejects a curved
    # spacetime with M = 0, stays silent and does not mask the regime-vs-spacetime
    # rejection this test exercises.
    spacetime: Spacetime = Spacetime.SCHWARZSCHILD_KS
    schwarzschild_mass: float = 1.0


@needs_backend
def test_dispatch_rejects_gr_spacetime_on_nonrelativistic_regime():
    p = _NewtonianOnSchwarzschild.from_cli(["--resolution", "16"])
    with pytest.raises(Exception, match="requires a relativistic regime"):
        runner.run(p, compute_mode="cpu", max_steps=400)


def _michel_with(solver: Solver, data_dir: str) -> GrMichel:
    # the smallest admitted curved gas grid: the 1D spherical schwarzschild kerr-schild michel
    # flow on 16 cells
    p = GrMichel.from_cli(["--resolution", "16"])
    p.solver = solver
    p.end_time = 10.0
    p.checkpoint_interval = 10.0
    p.data_directory = data_dir
    return p


@needs_backend
@pytest.mark.parametrize("solver", [Solver.HLLC, Solver.HLLC_PLUS])
def test_curved_gas_refuses_a_solver_without_a_curved_flux(solver, tmp_path):
    # the curved gas flux is baked for hlle alone. a request for a contact-resolving solver is
    # refused by name at validation and leaves no crashed-state file behind
    p = _michel_with(solver, str(tmp_path) + "/")
    with pytest.raises(Exception) as caught:
        runner.run(p, compute_mode="cpu", max_steps=4)
    message = str(caught.value)
    assert f"solver '{solver.value}' has no flux on the curved spacetime 'schwarzschild_ks'" in message, message
    assert "use solver = 'hlle'" in message and "no AOT kernel" not in message, message
    assert not list(tmp_path.glob("*crashed*")), "the refused request reached the first step"


@needs_backend
def test_curved_gas_hlle_evolves_on_the_refused_grid(tmp_path):
    # the control: the same grid under hlle takes its four steps and writes its checkpoints
    p = _michel_with(Solver.HLLE, str(tmp_path) + "/")
    runner.run(p, compute_mode="cpu", max_steps=4)
    written = sorted(tmp_path.glob("*.h5"))
    assert written and not list(tmp_path.glob("*crashed*")), written


def _magnetized_michel_with(solver, data_dir):
    from simbi_configs.examples.grmhd.gr_michel_magnetized import GrMichelMagnetized

    p = GrMichelMagnetized.from_cli(["--resolution", "16"])
    p.solver = solver
    p.end_time = 10.0
    p.checkpoint_interval = 10.0
    p.data_directory = data_dir
    return p


def _final_density(directory):
    import h5py
    import numpy as np

    with h5py.File(sorted(directory.glob("*final*.h5"))[-1], "r") as fh:
        found = []
        fh.visititems(lambda name, obj: found.append(np.array(obj)) if name.split("/")[-1] == "rho" else None)
    assert found, "the final checkpoint holds no density"
    return found[0]


@needs_backend
def test_curved_magnetized_gas_refuses_hllc_by_name(tmp_path):
    # the curved magnetized flux is baked for hlle and hlld, and the curved flux name carries
    # a tag for hlld alone, so an hllc request with the tag empty names the hlle kernel. the
    # request is refused by name at validation and writes nothing
    p = _magnetized_michel_with(Solver.HLLC, str(tmp_path) + "/")
    with pytest.raises(Exception) as caught:
        runner.run(p, compute_mode="cpu", max_steps=4)
    message = str(caught.value)
    assert "solver 'hllc' has no flux on the curved spacetime 'schwarzschild_ks'" in message, message
    assert "use solver = 'hlle' or 'hlld'" in message, message
    assert not list(tmp_path.glob("*.h5")), "the refused request reached the first step"


@needs_backend
def test_curved_magnetized_gas_evolves_under_hlle_and_hlld_to_distinct_states(tmp_path):
    # the control: the same grid takes its four steps under each admitted solver, and the two
    # fans leave different densities, so the request selects the flux
    density = {}
    for solver in (Solver.HLLE, Solver.HLLD):
        directory = tmp_path / solver.value
        directory.mkdir()
        runner.run(_magnetized_michel_with(solver, str(directory) + "/"), compute_mode="cpu", max_steps=4)
        assert not list(directory.glob("*crashed*")), solver
        density[solver] = _final_density(directory)
    assert density[Solver.HLLE].shape == density[Solver.HLLD].shape
    assert (density[Solver.HLLE] != density[Solver.HLLD]).any(), "hlle and hlld left the same density"
