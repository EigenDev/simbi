# =============================================================================
# isothermal_kh.py
#
# a kelvin-helmholtz shear layer in isothermal newtonian hydro on a periodic
# cartesian plane: a dense band moving right between light gas moving left,
# with a smooth, deterministic transverse perturbation seeded on the two
# interfaces. the state is a function of one cell's global index, so one
# grid, in-process tiles and launched workers build the same numbers, each
# worker from its own cells.
#
# usage:
#   simbi run simbi_configs/examples/isothermal/isothermal_kh.py --resolution 64,64
# =============================================================================

import math
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.simulation.cellwise import gas_state_from_cells
from simbi.types import BoundaryCondition, CoordSystem, Regime
from simbi.types.typing import InitialStateType


class IsothermalKelvinHelmholtz(SimbiProblem):
    """isothermal kelvin-helmholtz shear layer on a periodic plane."""

    sound_speed: Annotated[
        float, ProblemParam(1.0, cli=True, description="isothermal sound speed")
    ]
    resolution: Annotated[
        tuple[int, int],
        ProblemParam((128, 128), cli=True, description="grid resolution"),
    ]
    bounds: Annotated[
        list[tuple[float, float]],
        ProblemParam([(0.0, 1.0), (0.0, 1.0)], description="domain boundaries"),
    ]
    coord_system: Annotated[
        CoordSystem,
        ProblemParam(CoordSystem.CARTESIAN, description="coordinate system"),
    ]
    regime: Annotated[
        Regime, ProblemParam(Regime.ISOTHERMAL, description="physics regime")
    ]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam(
            [BoundaryCondition.PERIODIC], description="boundary conditions"
        ),
    ]
    end_time: Annotated[
        float,
        ProblemParam(
            2.0, cli=True, checkpoint_safe=True, description="simulation end time"
        ),
    ]
    shear_speed: Annotated[
        float, ProblemParam(0.5, cli=True, description="half the velocity jump")
    ]

    def cell_state(self, ii: int, jj: int) -> tuple[float, float, float]:
        """the primitive (rho, vx, vy) of the cell at global index (ii, jj): a band of
        density 2 moving right between density 1 moving left, the transverse velocity
        perturbed on both interfaces by a smooth bump times a sinusoid."""
        nx, ny = self.resolution
        (xmin, xmax), (ymin, ymax) = self.bounds
        dx = (xmax - xmin) / nx
        dy = (ymax - ymin) / ny
        u = self.shear_speed
        y = ymin + (jj + 0.5) * dy
        inside = 0.25 <= y < 0.75
        rho = 2.0 if inside else 1.0
        vx = u if inside else -u
        bump = math.exp(-((y - 0.25) ** 2) / 0.005) + math.exp(
            -((y - 0.75) ** 2) / 0.005
        )
        x = xmin + (ii + 0.5) * dx
        vy = 0.01 * bump * math.sin(4.0 * math.pi * x)
        return (rho, vx, vy)

    def initial_primitive_cell(self):
        return self.cell_state

    def initial_primitive_state(self) -> InitialStateType:
        """every cell's state in the generator order, the first index fastest"""
        return gas_state_from_cells(self.resolution, self.cell_state)
