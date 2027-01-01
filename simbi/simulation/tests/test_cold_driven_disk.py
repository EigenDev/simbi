# =============================================================================
# test_cold_driven_disk.py
#
# drive all four disk faces with the sponge reference and check the cold
# locally isothermal closure through the corners of the viscous stencil.
# usage:
#  python -m pytest -m simulation simbi/simulation/tests/test_cold_driven_disk.py
# =============================================================================
import h5py
import numpy as np
import pytest
from pydantic import computed_field

import simbi.expression as expr
from simbi.simulation import runner
from simbi.types import BoundaryCondition
from simbi_configs.examples.isothermal.dittmann_single_disk import DittmannSingleDisk


class ColdDrivenDisk(DittmannSingleDisk):
    @computed_field
    @property
    def locally_isothermal(self) -> bool:
        return True

    def initial_primitive_state(self):
        # a temperature gradient on each axis distinguishes clamping from
        # a constant fill, an axis swap and a periodic wrap.
        gas = super().initial_primitive_state()
        nx, ny = self.resolution

        def rows():
            for index, (rho, vx, vy, pressure) in enumerate(gas()):
                jj, ii = divmod(index, nx)
                yield rho, vx, vy, pressure * (1 + ii / nx + 2 * jj / ny) / 4

        return rows

    def _target(self) -> dict:
        return expr.boundary(self.sponge_terms(*expr.coords(2))[1:], dim=2)

    @computed_field
    @property
    def bx1_inner_expressions(self) -> dict:
        return self._target()

    @computed_field
    @property
    def bx1_outer_expressions(self) -> dict:
        return self._target()

    @computed_field
    @property
    def bx2_inner_expressions(self) -> dict:
        return self._target()

    @computed_field
    @property
    def bx2_outer_expressions(self) -> dict:
        return self._target()


@pytest.mark.simulation
def test_cold_disk_keeps_the_local_temperature_through_driven_corners(tmp_path):
    problem = ColdDrivenDisk(
        resolution=(64, 64),
        boundary_conditions=BoundaryCondition.DYNAMIC,
        data_directory=tmp_path,
        checkpoint_interval=1.0e30,
    )
    assert problem.locally_isothermal and problem.use_sponge and problem.viscosity > 0
    assert problem.ambient_sound_speed**2 < 0.05
    runner.run(problem, compute_mode="cpu", max_steps=5)
    assert not list(tmp_path.glob("*crashed*.h5"))
    final, = tmp_path.glob("*final*.h5")
    with h5py.File(final) as checkpoint:
        level = checkpoint["level_0"]
        assert level.attrs["iteration"] == 5
        density = level["partition_0/hydro/primitives/rho"][:]
        temperature = level["iso_cs2"][:]
        halo = int(level["mesh"].attrs["halo_width"])
        assert halo > 0 and density.shape == temperature.shape
        assert np.isfinite(density).all() and density.min() > 0
        pressure = density * temperature
        assert np.isfinite(pressure).all() and pressure.min() > 0
        nx, ny = problem.resolution
        yy, xx = np.indices((ny, nx))
        interior = problem.ambient_sound_speed**2 * (1 + xx / nx + 2 * yy / ny) / 4
        np.testing.assert_allclose(temperature, np.pad(interior, halo, mode="edge"), rtol=1e-12)
