# =============================================================================
# test_launch_rejected_replay.py
#
# a rejected stage through `simbi launch` on the families whose step depends on
# something a rollback has to carry back to the entry of the step. each launch
# stops after the step whose last stage one worker rejects; every worker counts
# the rejection, the replay runs on a reduced timestep, and the whole
# checkpoint, on one worker and on uneven workers, equals the clean launch
# whose step is capped at that timestep, which no rollback touched.
# - the isothermal shear layer and the isothermal magnetized vortex: the
#   pressure the kernels derive from the density
# - the rayleigh-taylor layer, the gradient box and the magnetized rotor on
#   four uneven workers: the wall ghosts at the corners where a cut meets a
#   reflecting, a neumann, a robin and an outflow wall
# - the tabulated heating, the relativistic shock tube and the magnetized
#   vortex under the UCT edge EMF in three dimensions, on four uneven workers
#   cut along x and z: the halo edges where two cuts meet, the source read at
#   each cell's global position and the staggered faces
# - the newtonian, isothermal and relativistic shock tubes on the line
# - the constant-nu viscous pass on four uneven workers: the newtonian
#   spherical shell spanning both poles, the magnetized disk plane, the
#   isothermal cylindrical annulus in three dimensions and the isothermal
#   magnetized spherical shell
# - the inviscid spherical shell over both poles with the polar axis and the
#   periodic azimuth cut unevenly: the ghost band beyond a pole, filled from
#   the tiles half a turn away
# every launch runs on the session's backend and placement (parity_harness).
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_rejected_replay.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard

pytestmark = pytest.mark.simulation

REJECTED_STEP = 3
STEPS = REJECTED_STEP + 1
# name: (module, resolution, extra launch flags, uneven cuts, the worker whose stage is rejected)
CASES = {
    "isothermal-shear": ("simbi_configs.examples.isothermal.isothermal_kh", (32, 32), [], [[10, 21], []], 1),
    "isothermal-vortex": ("simbi_configs.examples.isothermal.imhd_orszag_tang", (32, 32, 1), [], [[10, 21], []], 1),
    "reflecting-walls": ("simbi_configs.examples.newtonian.rt", (16, 48), [], [[7], [20]], 2),
    "gradient-walls": ("simbi_configs.examples.newtonian.gradient_box", (32, 32), [], [[13], [20]], 3),
    "outflow-walls": ("simbi_configs.examples.newtonian.nmhd_rotor", (32, 32, 1), [], [[13], [20]], 0),
    "heated-box": ("simbi_configs.examples.newtonian.tabulated_source_3d", (12, 10, 8), [], [[5], [], [3]], 3),
    "shock-box": ("simbi_configs.examples.srhd.marti_muller_3d", (16, 16, 16), [], [[7], [], [9]], 1),
    "vortex-box": ("simbi_configs.examples.newtonian.nmhd_orszag_tang_3d", (16, 16, 16), ["--ct-method", "uct"], [[7], [], [9]], 2),
    "newtonian-line": ("simbi_configs.examples.newtonian.sod", (128,), [], [[64, 100]], 1),
    "isothermal-line": ("simbi_configs.examples.isothermal.isothermal_sod", (128,), [], [[64, 100]], 1),
    "relativistic-line": ("simbi_configs.examples.srhd.marti_muller", (128,), [], [[64, 100]], 2),
    "viscous-sphere": ("simbi_configs.examples.newtonian.viscous_spherical_pulse", (32, 32), [], [[13], [20]], 3),
    "viscous-magnetized-disk": ("simbi_configs.examples.newtonian.viscous_nmhd_rotor_cyl", (32, 32, 1), [], [[7], [20]], 1),
    "viscous-annulus": ("simbi_configs.examples.isothermal.viscous_isothermal_cylindrical_pulse_3d", (16, 16, 16), [], [[7], [], [9]], 2),
    "viscous-magnetized-shell": ("simbi_configs.examples.isothermal.viscous_imhd_spherical_field", (32, 32, 1), [], [[13], [20]], 0),
    "polar-shell": ("simbi_configs.examples.newtonian.spherical_pulse_3d", (16, 16, 16), [], [[], [7], [9]], 3),
}


def _launched(name: str, out: Path, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    """the case launched to STEPS accepted steps under the injected fault when given"""
    module, resolution, flags, _, _ = CASES[name]
    args = ["--max-steps", str(STEPS), "--resolution", ",".join(str(r) for r in resolution), "--checkpoint-interval", "1e9", *flags]
    return ph.launch(module.replace(".", "/") + ".py", out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=900)


def _root(path: Path) -> tuple[float, np.ndarray]:
    """the timestep and the conserved density the root level records"""
    with h5py.File(path, "r") as f:
        return float(f["level_0"].attrs["dt"]), f["level_0/conserved/den"][()]


@pytest.mark.parametrize("name", list(CASES))
def test_a_rejected_stage_is_replayed_to_the_clean_launch_capped_at_its_timestep(tmp_path: Path, name: str) -> None:
    _, resolution, _, uneven, rejected = CASES[name]
    # a trailing unit axis of a 2.5d grid stays whole
    alone = (1,) * len(uneven)
    clean = _launched(name, tmp_path / "clean", 1, None, shape=alone)
    assert clean.reports() == {0: (STEPS, 0)}, f"{name}: (steps, rejections) per worker {clean.reports()}"
    one = _launched(name, tmp_path / "one", 1, f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (STEPS, 1)}, f"{name}: (steps, rejections) per worker {one.reports()}"
    (clean_dt, clean_den), (accepted, replayed) = _root(clean.final), _root(one.final)
    assert accepted < clean_dt, f"{name}: the rejection left the timestep unreduced; the replay is never exercised"
    assert not np.array_equal(clean_den, replayed), f"{name}: the rejection left the run unchanged; the gate is vacuous"
    capped = _launched(name, tmp_path / "capped", 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (STEPS, 0)}, f"{name}: the capped control rejected a step"
    ph.same_checkpoint(one.final, capped.final, f"{name}: one worker, a rejected stage against the capped clean launch")
    workers = int(np.prod([len(cuts) + 1 for cuts in uneven]))
    assert rejected < workers
    many = _launched(name, tmp_path / "many", workers, f"reject:{rejected}:{REJECTED_STEP}:1", cuts=uneven)
    assert many.reports() == {w: (STEPS, 1) for w in range(workers)}, f"{name}: (steps, rejections) per worker {many.reports()}: a worker kept out of the rollback"
    ph.same_checkpoint(many.final, capped.final, f"{name}: a rejected stage on {workers} uneven workers against the capped clean launch")
