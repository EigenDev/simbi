# =============================================================================
# gr_fishbone_moncrief_mhd_cartesian.py
#
# the magnetized fishbone-moncrief torus on the full 3D cartesian kerr-schild
# grid (the MRI seed configuration, pole-free): the hydro torus of the
# unmagnetized cartesian config threaded by a weak poloidal loop, exactly
# divergence-free in the densitized sense the GR constrained transport
# preserves. the azimuthal vector potential A_phi(r, theta) = max(rho/rho_max
# - rho_cut, 0) becomes the cartesian edge potential via dphi = (-y dx + x dy)
# / (x^2 + y^2); the staggered field is its discrete edge curl divided by the
# face's own sqrt(gamma) = sqrt(1 + 2H |l|^2), so d_i(sqrt(gamma) B^i) telescopes
# to machine zero on the staggered mesh. the amplitude is set by the minimum
# plasma beta over the dense torus core (rho > 0.5 of the resolved peak),
# excluding the low-pressure surface where beta is small for any field.
#
# usage:
#   simbi run gr_fishbone_moncrief_mhd_cartesian --target-beta 100
# =============================================================================
import math
from typing import Annotated

from simbi import ProblemParam
from simbi.types import Regime
from simbi.simulation.cellwise import ReducedState, Reduction, state_from_reductions
from simbi.types.typing import InitialStateType

from simbi_configs.examples.grhd.gr_fishbone_moncrief_cartesian import (
    GrFishboneMoncriefCartesian,
)


class GrFishboneMoncriefMhdCartesian(GrFishboneMoncriefCartesian):
    """the magnetized FM torus on the pole-free 3d cartesian kerr-schild grid."""

    kerr_spin: Annotated[
        float,
        ProblemParam(
            0.9,
            cli=True,
            description="dimensionless kerr spin",
        ),
    ]
    kappa: Annotated[
        float,
        ProblemParam(
            1.3,
            cli=True,
            description="FM angular-momentum parameter for a resolved thick torus",
        ),
    ]
    half_width: Annotated[
        float,
        ProblemParam(
            35.0,
            cli=True,
            description="cube half-width in M enclosing the thick torus",
        ),
    ]
    regime: Annotated[
        Regime, ProblemParam(Regime.RMHD, description="physics regime (GRMHD)")
    ]
    resolution: Annotated[
        tuple[int, int, int],
        ProblemParam((96, 96, 96), cli=True, description="grid resolution"),
    ]
    target_beta: Annotated[
        float,
        ProblemParam(100.0, cli=True, description="minimum plasma beta p_gas/(b^2/2)"),
    ]
    rho_cut: Annotated[
        float,
        ProblemParam(
            0.2, cli=True, description="A_phi = max(rho/rho_max - rho_cut, 0)"
        ),
    ]
    excision_radius: Annotated[
        float,
        ProblemParam(
            -1.0,
            cli=True,
            description="horizon excision KS radius; negative = auto (0.7 r_+), "
            "0 disables. the gas primitives fill by onion sweep and the conserved "
            "state rebuilds with the cell's own B; the staggered faces stay "
            "CT-owned, so the densitized div(B) is untouched by excision",
        ),
    ]

    def _sqrtg(self, x: float, y: float, z: float) -> float:
        # the kernel's sqrt(gamma) = sqrt(1 + 2H |l|^2) including its r >= M/2
        # clamp, so the seeded densitized field satisfies the constraint in the
        # same weights the CT curl divides by: 2H = 2 M r^3 / (r^4 + a^2 z^2),
        # l = ((r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r) with the
        # clamped kerr-schild radius. a = 0 reduces to sqrt(1 + 2M/max(r, M/2))
        # (moot for the torus-confined loop, kept for exactness).
        mm, a = self.schwarzschild_mass, self.kerr_spin
        r = max(self.ks_radius(x, y, z), 0.5 * mm)
        rr = r * r
        az = a * z
        two_h = 2.0 * mm * rr * r / (rr * rr + az * az)
        den = 1.0 / (rr + a * a)
        lx = (r * x + a * y) * den
        ly = (r * y - a * x) * den
        lz = z / r
        return math.sqrt(1.0 + two_h * (lx * lx + ly * ly + lz * lz))

    def initial_reduced_state(self) -> ReducedState:
        """the torus gas and the loop scaled to the target beta, as two reductions over the
        grid and the cell and face functions under them: the peak density on the equatorial
        cells of the torus shell, then the smallest plasma beta of the unit-amplitude loop
        over the equatorial cells at least half as dense as that peak"""
        torus = self.torus()
        nx, ny, nz = self.resolution
        (xlo, _), (ylo, _), (zlo, _) = self.bounds
        dx = (self.bounds[0][1] - xlo) / nx
        dy = (self.bounds[1][1] - ylo) / ny
        dz = (self.bounds[2][1] - zlo) / nz
        xf = lambda i: xlo + i * dx
        yf = lambda j: ylo + j * dy
        zf = lambda k: zlo + k * dz
        xc = lambda i: xlo + (i + 0.5) * dx
        yc = lambda j: ylo + (j + 0.5) * dy
        zc = lambda k: zlo + (k + 0.5) * dz

        # the scalar potential amplitude at a point: A_phi(r, theta) from the torus
        # density (r = the kerr-schild radius at spin), zero outside a cheap torus
        # bounding shell so the expensive lnh evaluation only runs over the torus
        # volume.
        r_lo, r_hi = self.r_in, 2.0 * torus.r_max

        def aphi(x: float, y: float, z: float) -> float:
            r = self.ks_radius(x, y, z)
            if r < r_lo or r > r_hi:
                return 0.0
            theta = math.acos(max(-1.0, min(1.0, z / r)))
            state = torus.primitive(r, theta)
            if state is None:
                return 0.0
            return max(state[0] / self.rho_torus_max - self.rho_cut, 0.0)

        # the cartesian edge potential: A_i dx^i = A_phi dphi with
        # dphi = (-y dx + x dy) / rho_c^2; A_z = 0.
        def a_x(x: float, y: float, z: float) -> float:
            rc2 = max(x * x + y * y, 1.0e-20)
            return -y * aphi(x, y, z) / rc2

        def a_y(x: float, y: float, z: float) -> float:
            rc2 = max(x * x + y * y, 1.0e-20)
            return x * aphi(x, y, z) / rc2

        # unit-amplitude staggered field: the discrete edge curl of A divided by the
        # face's sqrt(gamma), so sqrt(gamma) B is an exact discrete curl and the
        # densitized divergence telescopes to zero. A_z = 0 kills two curl terms.
        #   sqrtg Bx(i-1/2,j,k) = -[A_y(x_f, y_c, z_f(k+1)) - A_y(x_f, y_c, z_f(k))]/dz
        #   sqrtg By(i,j-1/2,k) = +[A_x(x_c, y_f, z_f(k+1)) - A_x(x_c, y_f, z_f(k))]/dz
        #   sqrtg Bz(i,j,k-1/2) = [A_y(x_f(i+1),y_c,z_f) - A_y(x_f(i),y_c,z_f)]/dx
        #                       - [A_x(x_c,y_f(j+1),z_f) - A_x(x_c,y_f(j),z_f)]/dy
        def bx_unit(i: int, j: int, k: int) -> float:
            x, y = xf(i), yc(j)
            d = -(a_y(x, y, zf(k + 1)) - a_y(x, y, zf(k))) / dz
            return d / self._sqrtg(x, y, zc(k))

        def by_unit(i: int, j: int, k: int) -> float:
            x, y = xc(i), yf(j)
            d = (a_x(x, y, zf(k + 1)) - a_x(x, y, zf(k))) / dz
            return d / self._sqrtg(x, y, zc(k))

        def bz_unit(i: int, j: int, k: int) -> float:
            z = zf(k)
            d = (a_y(xf(i + 1), yc(j), z) - a_y(xf(i), yc(j), z)) / dx
            d -= (a_x(xc(i), yf(j + 1), z) - a_x(xc(i), yf(j), z)) / dy
            return d / self._sqrtg(xc(i), yc(j), z)

        # beta normalization over the dense core of the equatorial plane: the full 3d
        # scan is O(n^3) expensive and the minimum beta of an equatorial loop sits on
        # the equator by the torus's reflection symmetry.
        k_eq = nz // 2
        mm, a = self.schwarzschild_mass, self.kerr_spin
        held: dict = {}

        def equatorial(lo, shape):
            """the cells (ii, jj, state) of the box on the equatorial layer, inside the torus
            shell, where the torus solution exists"""
            if not lo[2] <= k_eq < lo[2] + shape[2]:
                return
            for j in range(lo[1], lo[1] + shape[1]):
                for i in range(lo[0], lo[0] + shape[0]):
                    if (i, j) not in held:
                        x, y, z = xc(i), yc(j), zc(k_eq)
                        r = math.sqrt(x * x + y * y + z * z)
                        if r < r_lo or r > r_hi:
                            held[(i, j)] = None
                        else:
                            theta = math.acos(max(-1.0, min(1.0, z / r)))
                            held[(i, j)] = torus.primitive(r, theta)
                    state = held[(i, j)]
                    if state is not None:
                        yield i, j, state

        def peak_density(lo, shape, earlier) -> float:
            rho_peak = 0.0
            for _, _, state in equatorial(lo, shape):
                rho_peak = max(rho_peak, state[0])
            return rho_peak

        def smallest_beta(lo, shape, earlier) -> float:
            rho_peak = earlier[0]
            beta_min = math.inf
            for i, j, state in equatorial(lo, shape):
                if state[0] < 0.5 * rho_peak:
                    continue
                x, y, z = xc(i), yc(j), zc(k_eq)
                bcx = 0.5 * (bx_unit(i, j, k_eq) + bx_unit(i + 1, j, k_eq))
                bcy = 0.5 * (by_unit(i, j, k_eq) + by_unit(i, j + 1, k_eq))
                bcz = 0.5 * (bz_unit(i, j, k_eq) + bz_unit(i, j, k_eq + 1))
                # b^2 = gamma_ij B^i B^j = |B|^2 + 2H (l . B)^2 (the rank-1 lowering).
                r = self.ks_radius(x, y, z)
                rr = r * r
                az = a * z
                two_h = 2.0 * mm * rr * r / (rr * rr + az * az)
                den = 1.0 / (rr + a * a)
                ldotb = (
                    (r * x + a * y) * den * bcx
                    + (r * y - a * x) * den * bcy
                    + (z / r) * bcz
                )
                bsq = bcx * bcx + bcy * bcy + bcz * bcz + two_h * ldotb * ldotb
                if bsq <= 0.0:
                    continue
                beta_min = min(beta_min, state[3] / (0.5 * bsq))
            return beta_min

        unit = (bx_unit, by_unit, bz_unit)

        def state(values):
            # a grid whose dense core carries no field keeps the loop at zero amplitude
            beta_min = values[1]
            a0 = math.sqrt(beta_min / self.target_beta) if math.isfinite(beta_min) else 0.0
            print(
                f"fm-mhd cartesian: r_max={torus.r_max:.3f} A0={a0:.4e} "
                f"(min equatorial-core plasma beta -> {self.target_beta})"
            )

            def face(component: int, ii: int, jj: int, kk: int) -> float:
                return a0 * unit[component](ii, jj, kk)

            return self.gas_cell(), face

        return ReducedState(
            stages=(Reduction("max", peak_density), Reduction("min", smallest_beta)),
            state=state,
        )

    def initial_primitive_state(self) -> InitialStateType:
        """the whole grid's generators: the reductions over the grid as one box, and the
        cell and face functions under them"""
        return state_from_reductions(self.resolution, self.initial_reduced_state())
