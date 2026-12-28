# =============================================================================
# rmhd_vortex_3d.py
#
# lift the periodic vortex with vertical flow into the relativistic regime.
# usage: simbi launch simbi/simulation/tests/fixtures/rmhd_vortex_3d.py --layout layout.toml
# =============================================================================

from typing import Annotated

from simbi import ProblemParam
from simbi.types import Regime
from simbi_configs.examples.newtonian.nmhd_orszag_tang_3d import NewtonianOrszagTang3D


class RelativisticVortex3D(NewtonianOrszagTang3D):
    regime: Annotated[Regime, ProblemParam(Regime.RMHD, description="physics regime")]
    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]
    v0: Annotated[float, ProblemParam(0.35, description="subluminal velocity scale")]
