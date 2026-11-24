# =============================================================================
# orszag_tang.py
#
# the orszag-tang vortex test case.
# =============================================================================
import math
from typing import Annotated

from pydantic import model_validator

from simbi import ProblemParam, SimbiProblem
from simbi.types import (
    BoundaryCondition,
    CellSpacing,
    CoordSystem,
    Regime,
    Solver,
)
from simbi.simulation.cellwise import magnetized_state_from_points
from simbi.types.typing import InitialStateType

# domain constants
XMIN = 0.0
XMAX = 1.0


class OrszagTang(SimbiProblem):
    """the orszag-tang vortex test case."""

    # physics
    adiabatic_index: Annotated[
        float, ProblemParam(5.0 / 3.0, description="adiabatic index")
    ]
    v0: Annotated[
        float, ProblemParam(0.5, cli=True, description="velocity scale")
    ]
    b0: Annotated[
        float, ProblemParam(1.0, cli=True, description="magnetic field scale")
    ]

    # domain
    resolution: Annotated[
        tuple[int, int, int],
        ProblemParam((256, 256, 1), cli=True, description="grid resolution"),
    ]
    bounds: Annotated[
        list[tuple[float, float]],
        ProblemParam(
            [(XMIN, XMAX), (XMIN, XMAX)], description="domain boundaries"
        ),
    ]
    coord_system: Annotated[
        CoordSystem,
        ProblemParam(CoordSystem.CARTESIAN, description="coordinate system"),
    ]
    regime: Annotated[
        Regime, ProblemParam(Regime.RMHD, description="physics regime")
    ]

    # numerics
    solver: Annotated[
        Solver, ProblemParam(Solver.HLLE, description="numerical solver")
    ]
    boundary_conditions: Annotated[
        list[BoundaryCondition],
        ProblemParam(
            [BoundaryCondition.PERIODIC], description="boundary conditions"
        ),
    ]
    x1_spacing: Annotated[
        CellSpacing,
        ProblemParam(
            CellSpacing.LINEAR, description="grid spacing in x1 direction"
        ),
    ]

    # simulation control
    start_time: Annotated[
        float, ProblemParam(0.0, description="simulation start time")
    ]
    end_time: Annotated[
        float,
        ProblemParam(
            0.0,
            cli=True,
            checkpoint_safe=True,
            description="simulation end time (auto if 0)",
        ),
    ]

    @model_validator(mode="after")
    def compute_defaults(self) -> "OrszagTang":
        """set end time if not specified."""
        if self.end_time == 0.0:
            self.end_time = (XMAX - XMIN) / self.cs
        return self

    @property
    def cs(self) -> float:
        """sound speed parameter."""
        return (self.adiabatic_index - 1.0) / self.adiabatic_index

    def cell_state(self, ii: int, jj: int) -> tuple[float, float, float, float, float]:
        """the gas of cell (ii, jj): rho = gamma^2 and p = gamma, with the v0-scaled vortex
        sampled at the cell center"""
        ni, nj, _ = self.resolution
        xbounds, ybounds = self.bounds[0], self.bounds[1]
        dx = (xbounds[1] - xbounds[0]) / ni
        dy = (ybounds[1] - ybounds[0]) / nj
        x = xbounds[0] + (ii + 0.5) * dx
        y = ybounds[0] + (jj + 0.5) * dy
        vx = -self.v0 * math.sin(2.0 * math.pi * y)
        vy = +self.v0 * math.sin(2.0 * math.pi * x)
        return (float(self.adiabatic_index) ** 2, vx, vy, 0.0, float(self.adiabatic_index))

    def face_field(self, component: int, ii: int, jj: int) -> float:
        """one magnetic component at its staggered point (ii, jj). bx lives on the x-face and
        samples the transverse y at the cell center (jj + 0.5), by lives on the y-face and
        samples x at the cell center, so the discrete field keeps the vortex's 180-degree
        point symmetry about the domain center and stays aligned with the cell-centered
        velocity. each depends on the transverse coordinate alone, so the discrete divergence
        is zero. bz is zero."""
        ni, nj, _ = self.resolution
        xbounds, ybounds = self.bounds[0], self.bounds[1]
        dx = (xbounds[1] - xbounds[0]) / ni
        dy = (ybounds[1] - ybounds[0]) / nj
        if component == 0:
            y = ybounds[0] + (jj + 0.5) * dy
            return -self.b0 * math.sin(2.0 * math.pi * y)
        if component == 1:
            x = xbounds[0] + (ii + 0.5) * dx
            return +self.b0 * math.sin(4.0 * math.pi * x)
        return 0.0

    def initial_primitive_cell(self):
        return self.cell_state

    def initial_magnetic_face(self):
        return self.face_field

    def initial_primitive_state(self) -> InitialStateType:
        """the whole grid's generators, built from the cell and the face functions"""
        return magnetized_state_from_points(self.resolution[:2], self.cell_state, self.face_field)
