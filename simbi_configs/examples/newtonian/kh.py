# =============================================================================
# kh.py
#
# kelvin-helmholtz instability in newtonian fluid.
# 2d shear flow problem with density contrast.
# =============================================================================
import math
from pathlib import Path
from typing import Annotated

import numpy as np

from simbi import ProblemParam, SimbiProblem
from simbi.simulation.cellwise import gas_state_from_cells
from simbi.types import (
    BoundaryCondition,
    CellSpacing,
    CoordSystem,
    Regime,
    Solver,
)
from simbi.types.typing import GasStateGenerator, InitialStateType

# constants for initial conditions
SEED = 12345
rng = np.random.default_rng(SEED)
PEEK_TO_PEEK = 0.01
MASK64 = (1 << 64) - 1


def _mixed(key: int) -> int:
    """the splitmix64 finalizer: a 64-bit word from a 64-bit key"""
    key = (key + 0x9E3779B97F4A7C15) & MASK64
    key = ((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    key = ((key ^ (key >> 27)) * 0x94D049BB133111EB) & MASK64
    return key ^ (key >> 31)


def cell_normal(ii: int, jj: int, stream: int) -> float:
    """a standard normal deviate fixed by the cell's global index and a stream number: two
    uniform deviates from hashed words, through the box-muller transform"""
    word = _mixed(_mixed(_mixed(SEED + stream) ^ ii) ^ jj)
    first = ((word >> 11) + 1) / float(1 << 53)
    second = (_mixed(word) >> 11) / float(1 << 53)
    return math.sqrt(-2.0 * math.log(first)) * math.cos(2.0 * math.pi * second)


class KelvinHelmholtz(SimbiProblem):
    """kelvin-helmholtz instability in newtonian fluid."""

    # physics
    adiabatic_index: Annotated[
        float, ProblemParam(5.0 / 3.0, description="adiabatic index")
    ]
    rhoL: Annotated[
        float, ProblemParam(2.0, description="density in the central layer")
    ]
    rhoR: Annotated[
        float, ProblemParam(1.0, description="density in the outer regions")
    ]
    vxT: Annotated[
        float, ProblemParam(0.5, description="x-velocity in the central layer")
    ]
    vxB: Annotated[
        float, ProblemParam(-0.5, description="x-velocity in the outer regions")
    ]
    pL: Annotated[
        float, ProblemParam(2.5, description="pressure in the central layer")
    ]
    pR: Annotated[
        float, ProblemParam(2.5, description="pressure in the outer regions")
    ]

    # domain
    resolution: Annotated[
        tuple[int, int],
        ProblemParam(
            (256, 256), cli=True, description="number of zones in x and y"
        ),
    ]
    bounds: Annotated[
        list[tuple[float, float]],
        ProblemParam(
            [(-0.5, 0.5), (-0.5, 0.5)], description="domain boundaries"
        ),
    ]
    coord_system: Annotated[
        CoordSystem,
        ProblemParam(CoordSystem.CARTESIAN, description="coordinate system"),
    ]
    regime: Annotated[
        Regime, ProblemParam(Regime.NEWTONIAN, description="physics regime")
    ]
    x1_spacing: Annotated[
        CellSpacing,
        ProblemParam(
            CellSpacing.LINEAR, description="grid spacing in x1 direction"
        ),
    ]

    cell_noise: Annotated[
        bool,
        ProblemParam(
            False,
            cli=True,
            description="draw each cell's velocity perturbation from its global index, "
            "so the initial state is a function of the cell alone; the default draws from "
            "one random stream in the order the grid is walked",
        ),
    ]

    # numerics
    boundary_conditions: Annotated[
        BoundaryCondition,
        ProblemParam(
            BoundaryCondition.PERIODIC, description="boundary conditions"
        ),
    ]
    solver: Annotated[
        Solver, ProblemParam(Solver.HLLC, description="numerical solver")
    ]

    # simulation control
    data_directory: Annotated[
        Path,
        ProblemParam(
            Path("data/kh_config"),
            cli=True,
            checkpoint_safe=True,
            description="output data directory",
        ),
    ]
    end_time: Annotated[
        float,
        ProblemParam(
            20.0, cli=True, checkpoint_safe=True, description="end time"
        ),
    ]

    def layer(self, jj: int, vx_noise: float, vy_noise: float) -> tuple[float, float, float, float]:
        """the shear layer's state in row `jj` under a velocity perturbation"""
        ny = self.resolution[1]
        ymin, ymax = self.bounds[1]
        y = ymin + jj * (ymax - ymin) / ny
        if abs(y) < 0.25:
            return (self.rhoL, self.vxT + vx_noise, 0.0 + vy_noise, self.pL)
        return (self.rhoR, self.vxB + vx_noise, 0.0 + vy_noise, self.pR)

    def cell_state(self, ii: int, jj: int) -> tuple[float, float, float, float]:
        """the state of the cell at global index (ii, jj), its perturbation drawn from the index"""
        vx_noise = PEEK_TO_PEEK * math.sin(2.0 * math.pi * cell_normal(ii, jj, 0))
        vy_noise = PEEK_TO_PEEK * math.sin(2.0 * math.pi * cell_normal(ii, jj, 1))
        return self.layer(jj, vx_noise, vy_noise)

    def initial_primitive_cell(self):
        return self.cell_state if self.cell_noise else None

    def initial_primitive_state(self) -> InitialStateType:
        """generate initial primitive state for kelvin-helmholtz instability."""
        if self.cell_noise:
            return gas_state_from_cells(self.resolution, self.cell_state)

        def gas_state() -> GasStateGenerator:
            nx, ny = self.resolution
            xmin, xmax = self.bounds[0]
            ymin, ymax = self.bounds[1]

            dx = (xmax - xmin) / nx
            dy = (ymax - ymin) / ny

            for jj in range(ny):
                y = ymin + jj * dy
                for ii in range(nx):
                    vx_noise = PEEK_TO_PEEK * np.sin(2 * np.pi * rng.normal())
                    vy_noise = PEEK_TO_PEEK * np.sin(2 * np.pi * rng.normal())

                    if abs(y) < 0.25:
                        rho = self.rhoL
                        vx = self.vxT + vx_noise
                        vy = 0.0 + vy_noise
                        p = self.pL
                    else:
                        rho = self.rhoR
                        vx = self.vxB + vx_noise
                        vy = 0.0 + vy_noise
                        p = self.pR

                    yield (rho, vx, vy, p)

        return gas_state
