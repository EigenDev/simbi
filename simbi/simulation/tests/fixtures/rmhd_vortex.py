# =============================================================================
# rmhd_vortex.py
#
# periodic relativistic vortex for CT energy transport across partition cuts.
# usage: simbi launch simbi/simulation/tests/fixtures/rmhd_vortex.py --layout layout.toml
# =============================================================================

from typing import Annotated

from simbi import ProblemParam
from simbi.types import Solver
from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang


class RelativisticVortex(OrszagTang):
    adiabatic_index: Annotated[float, ProblemParam(4.0 / 3.0, description="adiabatic index")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLD, description="numerical solver")]
