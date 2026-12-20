# =============================================================================
# computation.py
#
# derived field computation for simulation data.
# - the closures and the physics formulas (lorentz factor, energy, momentum,
#   magnetic pressure), each taking the spatial metric of a curved background
# - create_computation_pipeline: the functions of the derived quantities and
#   the table that declares, for each, the stored fields it reads and its basis
# the chart of a checkpoint (grid axes, stored component order, coordinates,
# flat operators) is in chart.py; the spatial metric and the observers of a
# curved background are in frames.py.
#
# usage:
#   pipeline = create_computation_pipeline(checkpoint)
#   pmag = pipeline["pmag"].evaluate(level=0)
# =============================================================================
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Callable, Sequence

import numpy as np

from ..types import Array
from .chart import chart_of, coordinates, curl, divergence, embed, gradient, vector_slots
from .io import MAGNETIC_COMPONENTS, Checkpoint, velocity_layout

ComputeFunc = Callable[[dict[str, Any]], Any]

ISOTHERMAL_REGIMES = ("isothermal", "imhd")
NEWTONIAN_REGIMES = ("newtonian", "nmhd", *ISOTHERMAL_REGIMES)


class FieldComputationError(ValueError):
    """a derived field could not be computed from the checkpoint's stored
    datasets (e.g. a pressure-dependent field on a file with no pressure).
    it derives from ValueError, which keeps it clear of the KeyError that
    callers swallow when skipping fields absent from a level, so this
    surfaces as a hard failure."""


class CheckpointIntegrityError(FieldComputationError):
    """the datasets a derived field reads are absent from the checkpoint or contradict
    one another. the quantity is defined on this checkpoint; the file is incomplete."""


# =============================================================================
# physics primitives
# =============================================================================
class VectorComponent(IntEnum):
    X1 = 0
    X2 = 1
    X3 = 2


class VectorMode(Enum):
    Magnitude = "magnitude"
    All = "all"


from simbi.reader import frames


def _dot_product(
    a: Sequence[Array], b: Sequence[Array], metric: "frames.Adm | None" = None
) -> Array:
    """inner product of two stored vector fields: the plain sum for the orthonormal
    components of a flat background, gamma_ij a^i b^j with the spatial metric of a
    curved one."""
    return frames.inner(a, b, metric)


def _norm_sq(v: Sequence[Array], metric: "frames.Adm | None" = None) -> Array:
    """the squared norm of a stored vector field under the same inner product."""
    if metric is None:
        return sum(c**2 for c in v)
    return frames.inner(v, v, metric)


def _vector_dof(regime: str, ndim: int) -> int:
    """number of stored velocity / magnetic vector components. an mhd field is a 3-vector no
    matter the spatial dimensionality: a 2.5D (D=2) or 1.75D (D=1) run still evolves and stores the
    out-of-plane components (the toroidal v_phi and b_phi), so reading only the ndim in-plane ones
    drops real data — zeroing the magnetic pressure of a purely toroidal field and corrupting the
    lorentz factor and v.B of any rotating flow. a hydro velocity has one component per axis."""
    return 3 if "mhd" in regime else ndim


def lorentz_factor(
    velocity: Sequence[Array],
    regime: str,
    using_gamma_beta: bool = False,
    metric: "frames.Adm | None" = None,
) -> Array | float:
    """compute lorentz factor from velocity."""
    if regime in NEWTONIAN_REGIMES:
        return 1.0
    vsquared = _dot_product(velocity, velocity, metric)
    if np.any(vsquared >= 1.0):
        raise ValueError("velocity exceeds speed of light")

    if not using_gamma_beta:
        return np.asarray(1.0 / np.sqrt(1.0 - vsquared))
    else:
        return np.asarray(np.sqrt(1.0 + vsquared))


def four_velocity(
    velocity: Sequence[Array], regime: str, component: int
) -> Array:
    """the lorentz factor times a stored velocity component, W v_i, on a flat background."""
    W = lorentz_factor(velocity, regime)
    return np.asarray(velocity[component] * W)


@dataclass(frozen=True)
class gamma_law_t:
    """p = (gamma - 1) rho e at a constant adiabatic index."""

    gamma: float

    def specific_enthalpy(self, rho: Array, pre: Array) -> Array:
        return np.asarray(1.0 + self.gamma / (self.gamma - 1.0) * pre / rho)

    def sound_speed_sq(self, rho: Array, pre: Array) -> Array:
        """the newtonian-form a^2 = dp/drho|_s. the relativistic sound speed of the same
        gas is this divided by the specific enthalpy."""
        return np.asarray(self.gamma * pre / rho)

    def internal_energy(self, rho: Array, pre: Array) -> Array:
        """specific internal energy e = p / ((gamma - 1) rho)."""
        return np.asarray(pre / ((self.gamma - 1.0) * rho))


@dataclass(frozen=True)
class taub_mathews_t:
    """the taub-mathews approximation to the synge relativistic perfect gas
    (mignone, plewa & bodo 2005): h = 2.5 theta + sqrt(2.25 theta^2 + 1), with
    theta = p / rho. it saturates the taub inequality as an identity, and carries NO
    adiabatic index — its effective one walks from 5/3 cold to 4/3 hot."""

    def specific_enthalpy(self, rho: Array, pre: Array) -> Array:
        theta = np.asarray(pre / rho)
        return np.asarray(2.5 * theta + np.sqrt(2.25 * theta**2 + 1.0))

    def sound_speed_sq(self, rho: Array, pre: Array) -> Array:
        """the newtonian-form a^2 = theta (5h - 8 theta) / (3 (h - theta)), which tends
        to (5/3) theta cold and to 4 theta / 3 hot."""
        theta = np.asarray(pre / rho)
        h = self.specific_enthalpy(rho, pre)
        return np.asarray(theta * (5.0 * h - 8.0 * theta) / (3.0 * (h - theta)))

    def internal_energy(self, rho: Array, pre: Array) -> Array:
        """specific internal energy e = h - 1 - theta = 1.5 theta + (sqrt(2.25 theta^2
        + 1) - 1), with the sqrt-minus-one in conjugate form: the direct subtraction
        cancels ~11 digits in the cold limit (the correction is theta^2-small against 1)
        and the lost digits surface as a relative error ~ ulp / theta in e."""
        theta = np.asarray(pre / rho)
        x_sq = 2.25 * theta**2
        return np.asarray(1.5 * theta + x_sq / (np.sqrt(x_sq + 1.0) + 1.0))


@dataclass(frozen=True)
class isothermal_t:
    """p = cs^2 rho, with no evolved energy equation."""

    def sound_speed_sq(self, rho: Array, pre: Array) -> Array:
        return np.asarray(pre / rho)

    def specific_enthalpy(self, rho: Array, pre: Array) -> Array:
        raise FieldComputationError(
            "the isothermal closure does not specify thermal enthalpy"
        )

    def internal_energy(self, rho: Array, pre: Array) -> Array:
        raise FieldComputationError(
            "the isothermal closure has no energy equation"
        )


closure_t = gamma_law_t | taub_mathews_t | isothermal_t


def closure_of(metadata: Any) -> closure_t:
    """the equation of state a checkpoint was integrated with. the synge closure is
    parameter-free, so the `gamma` attribute of a synge run carries a reporting value alone;
    reading it as an adiabatic index computes a different gas than the one that was evolved.
    isothermal regimes use p = cs^2 rho independently of the reporting gamma.
    an empty eos slug on an energy regime defaults to gamma-law."""
    if getattr(metadata, "regime", "") in ISOTHERMAL_REGIMES:
        return isothermal_t()
    if getattr(metadata, "eos", "") == "synge":
        return taub_mathews_t()
    return gamma_law_t(metadata.gamma)


def _newtonian_gamma(eos: closure_t) -> float:
    """the adiabatic index of a newtonian checkpoint. the parameter-free relativistic
    closure is refused on a newtonian regime at configuration time, so meeting one here
    means the file's regime and eos attributes disagree."""
    if not isinstance(eos, gamma_law_t):
        raise FieldComputationError(
            f"the checkpoint declares a newtonian regime under the "
            f"{type(eos).__name__} closure, which carries no adiabatic index"
        )
    return eos.gamma


def spec_enthalpy(
    eos: closure_t, rho: Array, pressure: Array, regime: str
) -> Array | float:
    """compute specific enthalpy."""
    if regime in ISOTHERMAL_REGIMES:
        return 1.0
    if regime in NEWTONIAN_REGIMES:
        if _newtonian_gamma(eos) == 1.0:
            return 1.0 + pressure / rho
        return 1.0
    return eos.specific_enthalpy(rho, pressure)


def _enthalpy(
    rho: Array, pre: Array, eos: closure_t, regime: str
) -> Array | float:
    """compute enthalpy per particle."""
    if regime in NEWTONIAN_REGIMES:
        return 1.0
    return eos.specific_enthalpy(rho, pre)


def sound_speed(rho: Array, pre: Array, eos: closure_t, regime: str) -> Array:
    """sound speed for the run's closure; relativistic regimes use a^2 / h."""
    a_sq = eos.sound_speed_sq(rho, pre)
    if regime in NEWTONIAN_REGIMES:
        return np.asarray(np.sqrt(a_sq))
    return np.asarray(np.sqrt(a_sq / eos.specific_enthalpy(rho, pre)))


def labframe_density(
    rho: Array,
    velocity: Sequence[Array],
    regime: str,
    metric: "frames.Adm | None" = None,
) -> Array:
    """compute lab-frame density."""
    return rho * lorentz_factor(velocity, regime, metric=metric)


def labframe_energy_density(
    rho: Array,
    pre: Array,
    vel: Sequence[Array],
    bfield: Sequence[Array],
    eos: closure_t,
    regime: str = "newtonian",
    metric: "frames.Adm | None" = None,
) -> Array:
    """the energy density the normal observer measures, less the rest mass in the
    relativistic regimes: tau = rho h W^2 - p - D, plus the field energy
    B^2 - b^2 / 2 with b^2 = B^2 / W^2 + (v.B)^2 in rmhd. every inner product goes
    through `metric` on a curved background. the conserved energy a curved run stores is
    a different quantity, alpha tau + (alpha - 1) D - beta^i S_i."""
    if regime in ISOTHERMAL_REGIMES:
        raise FieldComputationError(
            f"'energy' is unavailable: the {regime} regime has no energy equation"
        )
    vsq = _norm_sq(vel, metric)

    if regime in NEWTONIAN_REGIMES:
        gamma = _newtonian_gamma(eos)
        if gamma == 1.0:
            return pre / rho
        energy = pre / (gamma - 1.0) + 0.5 * rho * vsq
        if regime == "nmhd":
            energy = energy + 0.5 * _dot_product(bfield, bfield)
        return energy

    W = 1.0 / np.sqrt(1.0 - vsq)
    h = _enthalpy(rho, pre, eos, regime)

    if regime == "rhd":
        return np.asarray(rho * W**2 * h - pre - rho * W)

    if regime == "rmhd":
        bsq = _norm_sq(bfield, metric)
        vdb = _dot_product(vel, bfield, metric)
        return np.asarray(
            rho * W**2 * h - pre - rho * W + 0.5 * (bsq + vsq * bsq - vdb**2)
        )

    raise NotImplementedError(f"regime '{regime}' not implemented")


def labframe_momentum(
    rho: Array,
    pre: Array,
    vel: Sequence[Array],
    bfield: Sequence[Array],
    eos: closure_t,
    regime: str = "newtonian",
    mode: VectorMode | VectorComponent = VectorMode.All,
) -> Array:
    """compute lab-frame momentum."""
    if regime in NEWTONIAN_REGIMES:
        mom_vec = np.asarray(rho) * np.asarray(vel)
    elif regime in ("rhd", "rmhd"):
        h = _enthalpy(rho, pre, eos, regime)
        D = labframe_density(rho, vel, regime).squeeze()
        W = lorentz_factor(vel, regime)
        if isinstance(h, np.ndarray):
            h = h.squeeze()
        if isinstance(D, np.ndarray):
            D = D.squeeze()
        if isinstance(W, np.ndarray):
            W = W.squeeze()

        magnetic_part: Array | float = 0.0
        vel = [v.squeeze() for v in vel]
        if regime == "rmhd":
            bsq = np.array(sum(b**2 for b in bfield), dtype=float)
            vdb = _dot_product(vel, bfield)
            magnetic_part = np.array(
                [bsq * v - vdb * b for v, b in zip(vel, bfield)]
            ).squeeze()

        mom_vec = D * h * W * np.asarray(vel) + magnetic_part
    else:
        raise NotImplementedError(f"regime '{regime}' not implemented")

    if mode == VectorMode.Magnitude:
        return np.asarray(np.sqrt(np.sum(mom_vec**2, axis=0)))
    elif mode == VectorMode.All:
        return mom_vec
    else:
        return np.asarray(mom_vec[int(mode.value)])


def magnetic_pressure(
    bfields: Sequence[Array],
    velocity: Sequence[Array],
    regime: str,
    metric: "frames.Adm | None" = None,
) -> Array:
    """the magnetic pressure: B^2 / 2 in the newtonian regimes and b^2 / 2 with
    b^2 = B^2 / W^2 + (v.B)^2, the norm of the comoving field, in rmhd. B^2, v^2 and v.B
    are inner products through `metric` on a curved background."""
    if metric is None:
        bsq: Array = np.sum([b**2 for b in bfields], axis=0)
    else:
        bsq = _norm_sq(bfields, metric)
    if regime == "rmhd":
        W = 1.0 / np.sqrt(1.0 - _dot_product(velocity, velocity, metric))
        vdb = _dot_product(velocity, bfields, metric)
        bsq = bsq / W**2 + vdb**2
    return 0.5 * bsq


def total_pressure(
    pre: Array,
    bfields: Sequence[Array],
    velocity: Sequence[Array],
    regime: str,
    metric: "frames.Adm | None" = None,
) -> Array:
    """compute total pressure (gas + magnetic)."""
    if "mhd" not in regime:
        return pre
    return pre + magnetic_pressure(bfields, velocity, regime, metric)


def enthalpy_density(
    rho: Array,
    pre: Array,
    bfields: Sequence[Array],
    velocity: Sequence[Array],
    eos: closure_t,
    regime: str = "newtonian",
    metric: "frames.Adm | None" = None,
) -> Array:
    """compute enthalpy density."""
    if regime in NEWTONIAN_REGIMES:
        return rho
    elif regime == "rhd":
        return rho * _enthalpy(rho, pre, eos, regime)
    elif regime == "rmhd":
        return rho * _enthalpy(
            rho, pre, eos, regime
        ) + 2.0 * magnetic_pressure(bfields, velocity, regime, metric)
    raise NotImplementedError(f"regime '{regime}' not implemented")


def magnetization(
    rho: Array, bfields: Sequence[Array], metric: "frames.Adm | None" = None
) -> Array:
    """the magnetization B^2 / rho of the field the normal observer measures."""
    return np.asarray(_dot_product(bfields, bfields, metric) / rho)


def valencia_momentum(
    rho: Array,
    pre: Array,
    vel: Sequence[Array],
    bfield: Sequence[Array],
    eos: closure_t,
    regime: str,
    metric: "frames.Adm",
) -> list[Array]:
    """the covariant momentum density of a relativistic gas on a curved background, in
    coordinate order: S_i = rho h W^2 v_i, and S_i = (rho h W^2 + B^2) v_i - (v.B) B_i
    in rmhd, with v_i = gamma_ij v^j and B_i = gamma_ij B^j. `vel` and `bfield` hold the
    three stored contravariant components. this is the momentum a curved run conserves."""
    W = lorentz_factor(vel, regime, metric=metric)
    inertia = rho * eos.specific_enthalpy(rho, pre) * W**2
    v_low = frames.lower(vel, metric)
    if regime == "rhd":
        return [np.asarray(inertia * v) for v in v_low]
    if regime == "rmhd":
        bsq = _norm_sq(bfield, metric)
        vdb = _dot_product(vel, bfield, metric)
        b_low = frames.lower(bfield, metric)
        return [np.asarray((inertia + bsq) * v - vdb * b) for v, b in zip(v_low, b_low)]
    raise NotImplementedError(f"regime '{regime}' has no curved background")


# =============================================================================
# derived quantities
#
# a derived quantity is one `derived_t` entry in the table at the end of
# create_computation_pipeline: a name, the function that computes it, the stored
# fields it reads and the way it treats vectors and positions.
#
# worked example, the lab-frame magnetic energy density `emag` = B^2 / 2:
# - definition: half the squared norm of the field the normal observer measures.
#   B^2 is an inner product of the stored vector with itself, so it goes through
#   `dot`, which is the plain sum on a flat background and gamma_ij B^i B^j on a
#   curved one. a quantity that squares stored components by hand is right on a
#   flat background alone.
# - function:     def compute_magnetic_energy(fields):
#                     b = get_b_fields(fields)
#                     return 0.5 * dot(fields, b, b)
# - declaration:  derived_t("emag", compute_magnetic_energy, (MAGNETIC,), CONTRACTION)
#   `needs` names every stored field the function reads; a checkpoint that lacks
#   one fails with the name of the quantity and of the field. `basis` is one of
#   the constants below and decides where the quantity is defined.
# - verification: write a state whose answer is known in closed form and assert
#   it. test_derived_quantity_example.py does this for `emag`: a uniform field on
#   a cartesian box gives the sum of squares, and a toroidal field B^phi on the
#   schwarzschild (R, z) plane gives g_phiphi (B^phi)^2 / 2 = R^2 (B^phi)^2 / 2.
#   include a state that separates the definition from its nearest wrong form
#   (here the curved one, where the plain sum is R^2 times too small). on the
#   kerr (r, theta) plane the same function picks up the cross term
#   2 gamma_r_phi B^r B^phi, with the sign of the spin, through `dot` alone.
# a quantity that needs the lapse or the shift reads `fields.metric`, the
# frames.Adm of the level (`mach_static` does); the header of frames.py walks
# through adding a background.
# =============================================================================
VELOCITY = "velocity"
MAGNETIC = "magnetic"

# reads scalars and stored components as they are: every chart, every background
SCALAR = "scalar"
# inner products of stored vectors through `dot`: every chart, and the backgrounds
# frames.py builds a metric for
CONTRACTION = "contraction"
# a component of a relativistic four-vector in the stored basis: flat backgrounds
FLAT_COMPONENT = "flat component"
# a differential operator of the flat chart or a quantity built from the position:
# every chart on a flat background
CHART = "chart"
# the velocity-gradient tensor in cartesian components: the cartesian chart on a flat
# background
CARTESIAN = "cartesian"

# the point of each cell at which a curved run evaluates its metric: the volume centroid
# for the magnetized gas and the midpoint for the gas
METRIC_SAMPLE = {"rmhd": "centroid", "rhd": "midpoint"}


@dataclass(frozen=True)
class derived_t:
    """one derived quantity: its name, the function that computes it from the fields of
    a level, the stored fields it reads (names of primitives, or VELOCITY / MAGNETIC for
    the whole stored vector) and its basis, one of SCALAR, CONTRACTION, FLAT_COMPONENT,
    CHART, CARTESIAN. `composite` marks a quantity defined on the base level alone.
    `undefined` lists the grids inside its basis that leave the quantity without a
    definition, each as (coordinate system or ANY_SYSTEM, number of grid axes, reason),
    and `undefined_regimes` the regimes whose closure leaves it without one, each as
    (regimes, reason). `refusal_of` turns the basis and the two lists into the refusal a
    checkpoint gets: the one reason a caller reads before evaluating the quantity and
    the reason the evaluation raises."""

    name: str
    compute: Callable[..., Any]
    needs: tuple[str, ...]
    basis: str
    composite: bool = False
    undefined: tuple[tuple[str, int, str], ...] = ()
    undefined_regimes: tuple[tuple[tuple[str, ...], str], ...] = ()


ANY_SYSTEM = "any"


def refusal_of(spec: derived_t, chart: Any, spacetime: str, regime: str) -> str | None:
    """why a declared quantity is undefined on a chart, background and regime; None
    where it is defined. `chart` is None for a two-axis cylindrical file that records no
    plane."""
    curved = spacetime != "minkowski"
    for regimes, reason in spec.undefined_regimes:
        if regime in regimes:
            return f"derived field '{spec.name}' is undefined in the {regime} regime: {reason}"
    if spec.basis in (FLAT_COMPONENT, CHART, CARTESIAN) and curved:
        reason = {
            FLAT_COMPONENT: (
                "the component of the four-vector in the coordinate basis carries a"
                " shift term whose inclusion is undecided"
            ),
            CHART: "its flat operator or position formula leaves out the spatial metric",
            CARTESIAN: "its flat operator leaves out the spatial metric",
        }[spec.basis]
        return (
            f"derived field '{spec.name}' is defined on a flat background; this"
            f" checkpoint is on {spacetime}, where {reason}"
        )
    if spec.basis == CONTRACTION and spacetime not in frames.SUPPORTED:
        return (
            f"derived field '{spec.name}' contracts stored vectors with the spatial"
            f" metric, which this reader builds for {', '.join(frames.SUPPORTED)}; this"
            f" checkpoint is on {spacetime}"
        )
    if spec.basis in (CHART, CARTESIAN, CONTRACTION) and chart is None and (
        curved or spec.basis != CONTRACTION
    ):
        return (
            f"derived field '{spec.name}' needs the coordinate of each grid axis; this"
            f" two-axis cylindrical checkpoint records no plane (metadata attribute"
            f" 'cyl_plane', 'rz' or 'rphi')"
        )
    if chart is None:
        return None
    if spec.basis == CARTESIAN and chart.system != "cartesian":
        return (
            f"derived field '{spec.name}' is defined on the cartesian chart; this"
            f" checkpoint is on the {chart.describe()} chart, where the velocity-gradient"
            f" tensor carries connection terms this reader does not build"
        )
    for system, axes, reason in spec.undefined:
        if system in (ANY_SYSTEM, chart.system) and axes == chart.ndim:
            return (
                f"derived field '{spec.name}' is undefined on the {chart.describe()}"
                f" grid of this checkpoint: {reason}"
            )
    return None


def stored_valencia_frame(
    data: Any, *, spacetime: str | None = None, mass: float | None = None
) -> tuple[list[Array], "frames.Adm"]:
    """
    the stored velocity of the base level of an opened checkpoint (`SimData`) with the
    lapse, shift and spatial metric it is measured against.

    the velocity is the complete stored vector as three contravariant components in
    coordinate order, zero where the layout stores none (`io.velocity_layout` and
    `chart.embed`, the reading every derived quantity uses). the metric is evaluated at
    the point of each cell where the run evaluates it (METRIC_SAMPLE), so
    `frames.eulerian_lorentz(velocity, adm)` is the derived quantity `W`. `spacetime`
    and `mass` replace the recorded background for a checkpoint that records none.

    a velocity layout the checkpoint contradicts and a stored component the layout
    names and the file lacks raise CheckpointIntegrityError with the names.
    """
    meta = data.metadata
    chart = chart_of(meta.dimensions, meta.coord_system, getattr(meta, "cyl_plane", "") or "")
    if chart is None:
        raise FieldComputationError(
            "the stored velocity needs the coordinate of each grid axis; this two-axis"
            " cylindrical checkpoint records no cyl_plane"
        )
    count, contradiction = velocity_layout(data.checkpoint.levels[0], meta)
    if contradiction is not None:
        raise CheckpointIntegrityError(
            f"the stored velocity has a layout this checkpoint contradicts: {contradiction}"
        )
    names = [f"v{ii}" for ii in range(1, count + 1)]
    available = data.available_fields()
    for name in names:
        if name not in available:
            raise CheckpointIntegrityError(
                f"the stored velocity needs base field '{name}', which this {meta.regime}"
                f" checkpoint does not store; its layout holds {', '.join(names)}"
            )
    velocity = embed(chart, [np.asarray(data.get_field(name), dtype=float) for name in names])
    background = spacetime if spacetime is not None else (meta.spacetime or "minkowski")
    adm = frames.adm_decomposition(
        background,
        float(mass if mass is not None else meta.schwarzschild_mass),
        coordinates(chart, data.mesh, METRIC_SAMPLE.get(meta.regime, "midpoint")),
        system=chart.system,
        spin=float(getattr(meta, "kerr_spin", 0.0) or 0.0),
    )
    return velocity, adm


def create_computation_pipeline(data: Checkpoint) -> dict[str, Any]:
    """
    create a pipeline of derived field computations.

    returns a dict mapping field names to derived-field objects.
    each derived-field exposes evaluate(level) -> array.
    """
    ndim = data.metadata.dimensions
    regime = data.metadata.regime
    eos = closure_of(data.metadata)
    spacetime = str(getattr(data.metadata, "spacetime", "minkowski") or "minkowski")
    mass = float(getattr(data.metadata, "schwarzschild_mass", 0.0) or 0.0)
    spin = float(getattr(data.metadata, "kerr_spin", 0.0) or 0.0)
    curved = spacetime != "minkowski"
    # None for a two-axis cylindrical file that records no plane
    chart = chart_of(
        ndim,
        str(getattr(data.metadata, "coord_system", "cartesian") or "cartesian"),
        str(getattr(data.metadata, "cyl_plane", "") or ""),
    )

    # level context object passed into compute functions.
    # it behaves like a mapping for field access and exposes mesh as attribute.
    class level_context_t:
        def __init__(self, fields: dict[str, Array], mesh, metric_factory, velocity_count):
            self._fields = fields
            self.velocity_count = velocity_count
            self.mesh = mesh
            self._metric_factory = metric_factory
            self._metric: Any = None

        @property
        def metric(self) -> "frames.Adm | None":
            """the spatial metric at the cells of this level on a curved background;
            None on a flat one, whose stored components are orthonormal."""
            if curved and self._metric is None:
                self._metric = self._metric_factory()
            return self._metric

        def __getitem__(self, key: str) -> Array:
            return self._fields[key]

        def get(self, key: str, default=None):
            return self._fields.get(key, default)

        def __contains__(self, key: str) -> bool:
            # `key in ctx` answers from the field mapping. the fallback path,
            # integer __getitem__ iteration, raises KeyError: 0 and takes out
            # every b*_mean derived field on MHD checkpoints.
            return key in self._fields

        def __iter__(self):
            return iter(self._fields)

        def __getattr__(self, name: str):
            # forward attribute access to mesh for convenience
            if hasattr(self.mesh, name):
                return getattr(self.mesh, name)
            raise AttributeError(name)

    def stored_velocity(level: int = 0) -> tuple[int, str | None]:
        """the number of velocity components a level stores and, where its velocity and
        momentum datasets contradict one another, the reason: `io.velocity_layout`."""
        levels = getattr(data, "levels", None) or []
        if level >= len(levels):
            return _vector_dof(regime, ndim), None
        return velocity_layout(levels[level], data.metadata)

    def stored_velocity_count(level: int = 0) -> int:
        return stored_velocity(level)[0]

    def reads_velocity(spec: derived_t) -> bool:
        """whether a declaration reads the stored velocity vector or one of its
        components."""
        return any(need == VELOCITY or need in ("v1", "v2", "v3") for need in spec.needs)

    def needed_fields(needs: tuple[str, ...], level: int = 0) -> list[str]:
        """the stored field names a declaration reads on this regime and dimension."""
        names: list[str] = []
        for need in needs:
            if need == VELOCITY:
                names += [f"v{ii}" for ii in range(1, stored_velocity_count(level) + 1)]
            elif need == MAGNETIC:
                names += list(MAGNETIC_COMPONENTS) if "mhd" in regime else []
            else:
                names.append(need)
        return names

    # simple wrapper representing a derived field
    class derived_field_t:
        def __init__(self, spec: derived_t):
            self.spec = spec
            self._name = spec.name
            self._func = spec.compute
            self._requires_composite = spec.composite

        def refusal(self) -> str | None:
            """why this quantity is undefined on this checkpoint; None where it is defined."""
            return refusal_of(self.spec, chart, spacetime, regime)

        def evaluate(self, level: int) -> Array:
            # check if this field requires composite/base-level-only computation
            if level > 0 and self._requires_composite:
                raise ValueError(
                    f"field '{self._func.__name__}' requires base level computation. "
                    f"use level=0 or enable composite view"
                )
            refused = self.refusal()
            if refused is not None:
                raise FieldComputationError(refused)

            # assemble fields and mesh for the requested level
            from simbi.reader.adapter import MeshAdapter

            level_data = data.levels[level]

            # derived fields are computed on a single contiguous partition
            if level_data.num_partitions != 1:
                raise NotImplementedError(
                    "multi-partition support not implemented"
                )

            partition = level_data.partitions[0]

            # create mesh adapter with coordinate generation
            owned_domain = None
            if level > 0:
                owned_domain = (
                    partition.owned_domain.start,
                    partition.owned_domain.fin,
                )

            mesh = MeshAdapter(level_data.mesh, owned_domain=owned_domain)
            halo = mesh.halo_radius

            # build base field mapping from FieldData objects, every entry over the
            # physical cells: the primitives, with b1, b2, b3 the cell-centered magnetic
            # components
            from simbi.reader.io import cell_centered_b, cell_values

            cells = tuple(level_data.mesh.global_cells)
            mapping: dict[str, Array] = {}

            for name, field in partition.hydro.primitives.items():
                mapping[name] = cell_values(field, cells, halo)

            # a file that stores the staggered faces alone gives the mean of the two
            # faces of each cell
            for name in partition.hydro.magnetic or {}:
                if name not in mapping:
                    mapping[name] = cell_centered_b(partition.hydro, name, cells, halo)

            # the local closure field includes halos, just like the primitives.
            # older checkpoints carry only a constant sound speed in metadata.
            if "p" not in mapping and regime in ISOTHERMAL_REGIMES:
                if level_data.iso_cs2 is not None:
                    cs2 = level_data.iso_cs2.interior(halo).data
                    if cs2.shape != mapping["rho"].shape:
                        raise FieldComputationError(
                            f"level {level}: iso_cs2 shape {cs2.shape} does not"
                            f" match density shape {mapping['rho'].shape}"
                        )
                    mapping["p"] = cs2 * mapping["rho"]
                elif data.metadata.sound_speed is not None:
                    mapping["p"] = data.metadata.sound_speed**2 * mapping["rho"]

            def missing(name: str, cause: BaseException | None) -> FieldComputationError:
                hint = ""
                if name == "p" and regime in ISOTHERMAL_REGIMES:
                    hint = (
                        " (this isothermal checkpoint has neither 'iso_cs2'"
                        " nor 'sound_speed' metadata, so p = cs^2 rho cannot"
                        " be reconstructed)"
                    )
                momenta = level_data.conserved_momenta
                if momenta and name in tuple(f"v{ii + 1}" for ii in range(len(momenta))):
                    hint = (
                        f" (the level conserves {', '.join(momenta)}, one momentum"
                        f" component per stored velocity component)"
                    )
                error = CheckpointIntegrityError(
                    f"derived field '{self._name}' needs base field"
                    f" '{name}', which this {regime} checkpoint does not"
                    f" store; available: {sorted(mapping)}{hint}"
                )
                error.__cause__ = cause
                return error

            contradiction = stored_velocity(level)[1]
            if contradiction is not None and reads_velocity(self.spec):
                raise CheckpointIntegrityError(
                    f"derived field '{self._name}' reads the stored velocity, whose layout"
                    f" this checkpoint contradicts: {contradiction}"
                )
            for name in needed_fields(self.spec.needs, level):
                if name not in mapping:
                    raise missing(name, None)

            def metric_factory() -> "frames.Adm":
                sample = METRIC_SAMPLE.get(regime, "midpoint")
                return frames.adm_decomposition(
                    spacetime, mass, coordinates(chart, mesh, sample), system=chart.system, spin=spin
                )

            # provide context to compute function
            ctx = level_context_t(mapping, mesh, metric_factory, stored_velocity_count(level))
            try:
                result = self._func(ctx)
            except KeyError as exc:
                raise missing(exc.args[0] if exc.args else "?", exc) from exc
            result = np.asarray(result)
            # a quantity that is one number on every cell (the lorentz factor of a
            # newtonian gas) fills the cells of the level
            if result.ndim == 0:
                result = np.full(mapping["rho"].shape, float(result))
            return result

    # -------------------------------------------------------------------------
    # stored vectors
    # -------------------------------------------------------------------------
    def get_velocities(fields: dict[str, Array]) -> list[Array]:
        """the stored velocity. a magnetized gas stores three components on every grid
        and a gas one per grid axis, or three where it carries the azimuthal momentum of
        an axisymmetric plane. on a flat background the list is the stored components in
        stored order; on a curved one it is three components in coordinate order, zero
        where none is stored, ready for the metric."""
        count = fields.velocity_count
        stored = [fields[f"v{ii}"] for ii in range(1, count + 1)]
        return embed(chart, stored) if curved else stored

    def get_b_fields(fields: dict[str, Array]) -> list[Array]:
        """
        the cell-centered magnetic vector [b1, b2, b3] of a magnetized checkpoint, each
        shaped like fields['rho'], in coordinate order.

        the mapping holds each component over the physical cells: the stored cell field,
        or the mean of the faces that carry it. a component the file determines by
        neither raises KeyError with its name, which the caller reports as the base field
        the derived quantity needs. a gas without a field gives zeros, one an axis.
        """
        rho_shape = tuple(np.asarray(fields["rho"]).shape)
        if "mhd" not in regime:
            return [np.zeros(rho_shape, dtype=float).squeeze() for _ in range(ndim)]
        out: list[Array] = []
        for ii in range(1, 4):
            arr = np.asarray(fields[f"b{ii}"])
            if arr.shape != rho_shape:
                raise FieldComputationError(
                    f"magnetic component 'b{ii}' has shape {arr.shape}; the density"
                    f" has shape {rho_shape}"
                )
            out.append(arr.squeeze())
        return out

    def get_b_fields_of(needed: bool, fields: dict[str, Array]) -> list[Array]:
        """the magnetic vector where the quantity reads it, and no field where it does not."""
        return get_b_fields(fields) if needed else []

    def dot(fields: Any, a: Sequence[Array], b: Sequence[Array]) -> Array:
        """the inner product of two stored vectors of this level: the plain sum on a flat
        background, gamma_ij a^i b^j on a curved one."""
        return _dot_product(a, b, fields.metric)

    def momentum(fields: Any) -> Array | list[Array]:
        """the momentum density in stored component order: rho v in the newtonian
        regimes, the relativistic S on a flat background, and the covariant S_i of
        `valencia_momentum` on a curved one."""
        if curved:
            s3 = valencia_momentum(
                fields["rho"],
                fields["p"],
                get_velocities(fields),
                get_b_fields_of(regime == "rmhd", fields),
                eos,
                regime,
                fields.metric,
            )
            count = fields.velocity_count
            return [s3[slot] for slot in vector_slots(chart, count)]
        return labframe_momentum(
            fields["rho"],
            fields["p"],
            get_velocities(fields),
            get_b_fields_of(regime == "rmhd", fields),
            eos,
            regime,
            VectorMode.All,
        )

    def flat_vector(components: Sequence[Array]) -> list[Array]:
        """a stored vector of a flat background as three physical components in
        coordinate order."""
        return embed(chart, list(components))

    # -------------------------------------------------------------------------
    # scalars and contractions
    # -------------------------------------------------------------------------
    def compute_W(fields: dict[str, Array]) -> Array | float:
        return lorentz_factor(get_velocities(fields), regime, metric=fields.metric)

    def compute_D(fields: dict[str, Array]) -> Array:
        return fields["rho"] * compute_W(fields)

    def compute_velocity_magnitude(fields: dict[str, Array]) -> Array:
        """the speed against the normal observer, sqrt(v.v)."""
        vel = get_velocities(fields)
        if fields.metric is None:
            return np.sqrt(sum(v**2 for v in vel))
        return np.sqrt(dot(fields, vel, vel))

    def compute_four_velocity_magnitude(fields: dict[str, Array]) -> Array:
        """W |v|, the norm of the spatial part of the four-velocity in the frame of the
        normal observer."""
        return compute_velocity_magnitude(fields) * compute_W(fields)

    def compute_u_component(
        component: int,
    ) -> Callable[[dict[str, Array]], Array]:
        def _compute(fields: dict[str, Array]) -> Array:
            return four_velocity(get_velocities(fields), regime, component)

        return _compute

    def compute_momentum_component(
        component: int,
    ) -> Callable[[dict[str, Array]], Array]:
        def _compute(fields: dict[str, Array]) -> Array:
            return np.asarray(momentum(fields)[component])

        return _compute

    def compute_b_labframe_component(
        component: int,
    ) -> Callable[[dict[str, Array]], Array]:
        """cell-centered lab-frame magnetic field component b_i. face-centered values are
        averaged to the cell center by get_b_fields, which also accepts the out-of-plane
        component of a 2.5d / 1.75d run as-is (it carries no face in the missing axis)."""

        def _compute(fields: dict[str, Array]) -> Array:
            return np.asarray(get_b_fields(fields)[component])

        return _compute

    def compute_b_four_component(
        component: int,
    ) -> Callable[[dict[str, Array]], Array]:
        """spatial component of the comoving magnetic four-vector on a flat background,
        b^i = B^i / W + W (v.B) v^i, with B the cell-centered lab-frame field, v the
        three-velocity, and W the lorentz factor. its norm b_mu b^mu = |B|^2 / W^2 +
        (v.B)^2 equals twice the relativistic magnetic pressure."""

        def _compute(fields: dict[str, Array]) -> Array:
            vel = get_velocities(fields)
            b = get_b_fields(fields)
            W = lorentz_factor(vel, regime)
            vdb = _dot_product(vel, b)
            return np.asarray(b[component] / W + W * vdb * vel[component])

        return _compute

    def compute_energy(fields: dict[str, Array]) -> Array:
        return labframe_energy_density(
            fields["rho"],
            fields["p"],
            get_velocities(fields),
            get_b_fields_of(regime in ("nmhd", "rmhd"), fields),
            eos,
            regime,
            fields.metric,
        )

    def compute_enthalpy(fields: dict[str, Array]) -> Array | float:
        return spec_enthalpy(eos, fields["rho"], fields["p"], regime)

    def compute_enthalpy_density(fields: dict[str, Array]) -> Array:
        return enthalpy_density(
            fields["rho"],
            fields["p"],
            get_b_fields_of(regime == "rmhd", fields),
            get_velocities(fields),
            eos,
            regime,
            fields.metric,
        )

    def compute_magnetization(fields: dict[str, Array]) -> Array:
        return magnetization(fields["rho"], get_b_fields(fields), fields.metric)

    def compute_total_pressure(fields: dict[str, Array]) -> Array:
        return total_pressure(
            fields["p"],
            get_b_fields_of("mhd" in regime, fields),
            get_velocities(fields),
            regime,
            fields.metric,
        )

    def compute_magnetic_pressure(fields: dict[str, Array]) -> Array:
        return magnetic_pressure(
            get_b_fields(fields), get_velocities(fields), regime, fields.metric
        )

    def compute_magnetic_energy(fields: dict[str, Array]) -> Array:
        """lab-frame magnetic energy density 1/2 |B|^2 (cell-centered B). distinct from `pmag`,
        which carries the relativistic (comoving) magnetic pressure for rmhd."""
        b = get_b_fields(fields)
        return np.asarray(0.5 * dot(fields, b, b))

    def compute_mach_number(fields: dict[str, Array]) -> Array:
        """the speed against the normal observer over the sound speed."""
        v_mag = compute_velocity_magnitude(fields)
        cs = sound_speed(fields["rho"], fields["p"], eos, regime)
        return np.asanyarray(v_mag / cs)

    def compute_static_mach_number(fields: dict[str, Array]) -> Array:
        """the mach number a STATIC observer measures — what locates a transonic surface
        on a curved background.

        the stored `mach` is the valencia one, against the normal observer, which on a
        horizon-penetrating chart is itself infalling: a michel inflow peaks near 0.2
        there and never reaches its own sound speed, while the surface it does cross is
        where this field reads unity. NaN at and inside the horizon, where no static
        observer exists. identical to `mach` on a flat background."""
        if not curved or mass <= 0.0:
            return compute_mach_number(fields)
        adm = fields.metric
        ut, ui = frames.four_velocity_from_valencia(get_velocities(fields), adm)
        speed = frames.speed_from_lorentz(frames.static_lorentz(ut, ui, adm))
        cs = sound_speed(fields["rho"], fields["p"], eos, regime)
        return np.asanyarray(speed / cs)

    def compute_chi_density(fields: dict[str, Array]) -> Array:
        return fields["rho"] * fields["chi"] * compute_W(fields)

    # -------------------------------------------------------------------------
    # positions on a flat chart
    # -------------------------------------------------------------------------
    def axis_angular_momentum(level_data: Any) -> Array:
        """the density of angular momentum about the z axis: x S_y - y S_x on the
        cartesian chart, R S_phi on the cylindrical one and r sin(theta) S_phi on the
        spherical one, with the coordinates off the grid at y = 0, z = 0 and the equator.
        a gas that stores no component across its line or its axisymmetric plane has
        none."""
        mesh = getattr(level_data, "mesh")
        q = coordinates(chart, mesh)
        s3 = flat_vector(momentum(level_data))
        if chart.system == "cartesian":
            return np.asarray(q[0] * s3[1] - q[1] * s3[0])
        if chart.system == "cylindrical":
            return np.asarray(q[0] * s3[1])
        return np.asarray(q[0] * np.sin(q[1]) * s3[2])

    def angular_momentum_density(level_data: dict[str, Array]) -> Array:
        return axis_angular_momentum(level_data)

    def specific_angular_momentum(level_data: dict[str, Array]) -> Array:
        """angular momentum about the z axis per unit mass: the ratio of the two
        densities on a line or plane, and of their integrals along z on three axes."""
        mesh = getattr(level_data, "mesh")
        Lz = axis_angular_momentum(level_data)
        den = level_data["rho"]

        if den.ndim == 3:
            dz = (mesh.x3v[1:] - mesh.x3v[:-1])[:, None, None]
            Sigma = np.sum(den * dz, axis=0)
            Lz_int = np.sum(Lz * dz, axis=0)
            return np.asarray(Lz_int / (Sigma + np.finfo(float).tiny))
        return np.asarray(Lz / (den + np.finfo(float).tiny))

    def surface_density(level_data: dict[str, Any]) -> Array:
        """the density integrated along z on three axes; the density itself on fewer."""
        den = level_data["rho"]
        if den.ndim == 3:
            mesh = getattr(level_data, "mesh")
            dz = (mesh.x3v[1:] - mesh.x3v[:-1])[:, None, None]
            return np.asarray(np.sum(den * dz, axis=0))
        return np.asarray(den)

    def mass_flux(level_data: dict[str, Any]) -> Array:
        """4 pi r^2 rho v_r, with r the distance from the origin and v_r the velocity
        along it, at the position of each cell (coordinates off the grid at zero, or at
        the equator): the rate at which a newtonian spherically symmetric flow carries
        mass through the sphere of each cell. the density is the stored rest-mass
        density rho in every regime."""
        mesh = getattr(level_data, "mesh")
        q = coordinates(chart, mesh)
        vel = flat_vector(get_velocities(level_data))
        if chart.system == "spherical":
            r, vr = q[0], vel[0]
        elif chart.system == "cylindrical":
            r = np.sqrt(q[0] ** 2 + q[2] ** 2)
            vr = (q[0] * vel[0] + q[2] * vel[2]) / (r + np.finfo(float).tiny)
        else:
            r = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
            vr = (q[0] * vel[0] + q[1] * vel[1] + q[2] * vel[2]) / (r + np.finfo(float).tiny)
        return np.asarray(4.0 * np.pi * r**2 * level_data["rho"] * vr)

    # -------------------------------------------------------------------------
    # differential operators of the flat chart
    # -------------------------------------------------------------------------
    def compute_divergence(level_data: dict[str, Array]) -> Array:
        """the divergence of the velocity, `chart.divergence`."""
        mesh = getattr(level_data, "mesh")
        return divergence(chart, mesh, flat_vector(get_velocities(level_data)))

    def vorticity_vector(level_data: dict[str, Array]) -> list[Array]:
        """the three physical components of curl v in coordinate order, `chart.curl`."""
        mesh = getattr(level_data, "mesh")
        return curl(chart, mesh, flat_vector(get_velocities(level_data)))

    def compute_vorticity_component(
        component: int,
    ) -> Callable[[dict[str, Array]], Array]:
        def _compute(level_data: dict[str, Array]) -> Array:
            return vorticity_vector(level_data)[component]

        return _compute

    def compute_vorticity_z(level_data: dict[str, Array]) -> Array:
        """the physical component of curl v along the z axis: the third component on the
        cartesian and cylindrical charts, and cos(theta) omega_r - sin(theta) omega_theta
        on the spherical one, with theta = pi / 2 on a radial line."""
        omega = vorticity_vector(level_data)
        if chart.system != "spherical":
            return omega[2]
        theta = coordinates(chart, getattr(level_data, "mesh"))[1]
        return np.asarray(np.cos(theta) * omega[0] - np.sin(theta) * omega[1])

    def compute_vorticity_magnitude(level_data: dict[str, Array]) -> Array:
        """the norm of curl v over its three components. a velocity component stored out
        of the plane of a two-axis grid contributes its in-plane curl."""
        omega_x, omega_y, omega_z = vorticity_vector(level_data)
        return np.asarray(np.sqrt(omega_x**2 + omega_y**2 + omega_z**2))

    def compute_q_criterion(level_data: dict[str, Array]) -> Array:
        """
        q-criterion for vortex identification.

        q = 0.5 * (||\\Omega||^2 - ||S||^2)

        where:
        \\Omega = antisymmetric part of \nabla v = (\nabla v - \nabla v^T) / 2
        S = symmetric part of \nabla v = (\nabla v + \nabla v^T) / 2

        q > 0: rotation-dominated regions (vortex cores)
        q < 0: strain-dominated regions (shear layers)
        """
        mesh = getattr(level_data, "mesh")
        # get_velocities returns ndim entries: pad the out-of-plane components
        # with zeros so the 2d (and 1d) branches below unpack a full 3-vector;
        # unpacking fewer than three would raise a bare ValueError.
        vels = get_velocities(level_data)
        while len(vels) < 3:
            vels.append(np.zeros_like(vels[0]))
        vx, vy, vz = vels

        # cell-centered coordinates
        coords = []
        if ndim >= 1:
            x = 0.5 * (mesh.x1v[1:] + mesh.x1v[:-1])
            coords.append(x)
        if ndim >= 2:
            y = 0.5 * (mesh.x2v[1:] + mesh.x2v[:-1])
            coords.append(y)
        if ndim >= 3:
            z = 0.5 * (mesh.x3v[1:] + mesh.x3v[:-1])
            coords.append(z)

        if ndim == 2:
            # 2d velocity gradient tensor components
            # note: axis indices are reversed (storage order)
            dvx_dx = np.gradient(vx, coords[0], axis=1)  # x is axis 1
            dvx_dy = np.gradient(vx, coords[1], axis=0)  # y is axis 0
            dvy_dx = np.gradient(vy, coords[0], axis=1)
            dvy_dy = np.gradient(vy, coords[1], axis=0)

            # symmetric part (strain rate tensor)
            s11 = dvx_dx
            s12 = 0.5 * (dvx_dy + dvy_dx)
            s22 = dvy_dy

            # antisymmetric part (rotation rate tensor)
            omega12 = 0.5 * (dvy_dx - dvx_dy)

            # frobenius norms
            s_norm_sq = s11**2 + 2 * s12**2 + s22**2
            omega_norm_sq = 2 * omega12**2

            q = 0.5 * (omega_norm_sq - s_norm_sq)

        elif ndim == 3:
            # 3d velocity gradient tensor (all 9 components)
            dvx_dx = np.gradient(vx, coords[0], axis=2)  # x is axis 2
            dvx_dy = np.gradient(vx, coords[1], axis=1)  # y is axis 1
            dvx_dz = np.gradient(vx, coords[2], axis=0)  # z is axis 0

            dvy_dx = np.gradient(vy, coords[0], axis=2)
            dvy_dy = np.gradient(vy, coords[1], axis=1)
            dvy_dz = np.gradient(vy, coords[2], axis=0)

            dvz_dx = np.gradient(vz, coords[0], axis=2)
            dvz_dy = np.gradient(vz, coords[1], axis=1)
            dvz_dz = np.gradient(vz, coords[2], axis=0)

            # symmetric part (strain rate tensor)
            s11 = dvx_dx
            s12 = 0.5 * (dvx_dy + dvy_dx)
            s13 = 0.5 * (dvx_dz + dvz_dx)
            s22 = dvy_dy
            s23 = 0.5 * (dvy_dz + dvz_dy)
            s33 = dvz_dz

            # antisymmetric part (rotation rate tensor)
            omega12 = 0.5 * (dvy_dx - dvx_dy)
            omega13 = 0.5 * (dvz_dx - dvx_dz)
            omega23 = 0.5 * (dvz_dy - dvy_dz)

            # frobenius norms
            s_norm_sq = (
                s11**2 + s22**2 + s33**2 + 2 * (s12**2 + s13**2 + s23**2)
            )
            omega_norm_sq = 2 * (omega12**2 + omega13**2 + omega23**2)

            q = 0.5 * (omega_norm_sq - s_norm_sq)
        else:
            # one axis: the gradient tensor holds d v_i / dx alone, of which the normal
            # strain d v_x / dx is the one term on the diagonal of its square
            q = -0.5 * np.gradient(vx, coords[0]) ** 2

        return np.asarray(q)

    def compute_okubo_weiss(level_data: dict[str, Array]) -> Array:
        """
        okubo-weiss parameter for 2d flow structure identification.

        ow = s_n^2 + s_s^2 - \\omega^2

        where:
        s_n = \\partial v_x / \\partial x - \\partial v_y / \\partial y  (normal strain)
        s_s = \\partial v_x / \\partial y + \\partial v_y / \\partial x  (shear strain)
        \\omega =\\partial v_y /\\partial x -\\partial v_x /\\partial y  (vorticity)

        ow < 0: vortex-dominated (rotation exceeds strain)
        ow > 0: strain-dominated (hyperbolic/elliptic regions)

        commonly used in 2d turbulence and geophysical flows.
        for 3d data, computes ow on each z-slice.
        """
        mesh = getattr(level_data, "mesh")
        vx, vy = level_data["v1"], level_data["v2"]

        # cell-centered coordinates
        x = 0.5 * (mesh.x1v[1:] + mesh.x1v[:-1])
        y = 0.5 * (mesh.x2v[1:] + mesh.x2v[:-1])

        # velocity gradients (note: axis order reversed for storage)
        dvx_dx = np.gradient(vx, x, axis=ndim - 1)
        dvx_dy = np.gradient(vx, y, axis=ndim - 2)
        dvy_dx = np.gradient(vy, x, axis=ndim - 1)
        dvy_dy = np.gradient(vy, y, axis=ndim - 2)

        # strain components
        s_n = dvx_dx - dvy_dy  # normal strain
        s_s = dvx_dy + dvy_dx  # shear strain

        # vorticity
        omega_z = dvy_dx - dvx_dy

        # okubo-weiss parameter
        ow = s_n**2 + s_s**2 - omega_z**2

        return np.asarray(ow)

    def compute_schlieren(level_data: dict[str, Array]) -> Array:
        """
        numerical schlieren: the norm of the gradient of log(density) in the flat metric
        of the chart, `chart.gradient`. highlights shocks and contact discontinuities.
        """
        mesh = getattr(level_data, "mesh")
        log_rho = np.log(level_data["rho"] + 1e-20)  # avoid log(0)
        grads = gradient(chart, mesh, log_rho)
        return np.asarray(np.sqrt(sum(g**2 for g in grads)))

    # -------------------------------------------------------------------------
    # declarations
    # -------------------------------------------------------------------------
    magnetic_in_mhd = (MAGNETIC,) if "mhd" in regime else ()
    magnetic_in_rmhd = (MAGNETIC,) if regime == "rmhd" else ()
    magnetic_with_energy = (MAGNETIC,) if regime in ("nmhd", "rmhd") else ()
    gas = ("rho", "p", VELOCITY)

    # the column of a spherical grid and the plane of a line have no definition here
    no_spherical_column = (
        (
            "spherical",
            3,
            "it integrates along z, and the third axis of a spherical grid is the azimuth",
        ),
    )
    needs_a_plane = (
        (ANY_SYSTEM, 1, "it is built from the velocity gradients across a plane"),
    )

    no_energy_equation = ((ISOTHERMAL_REGIMES, "its closure has no energy equation"),)

    declarations: list[derived_t] = [
        derived_t("W", compute_W, (VELOCITY,), CONTRACTION),
        derived_t("D", compute_D, ("rho", VELOCITY), CONTRACTION),
        derived_t("v", compute_velocity_magnitude, (VELOCITY,), CONTRACTION),
        derived_t("u", compute_four_velocity_magnitude, (VELOCITY,), CONTRACTION),
        derived_t("energy", compute_energy, gas + magnetic_with_energy, CONTRACTION,
                  undefined_regimes=no_energy_equation),
        derived_t("enthalpy", compute_enthalpy, ("rho", "p"), SCALAR),
        derived_t("enthalpy_density", compute_enthalpy_density, gas + magnetic_in_rmhd, CONTRACTION),
        derived_t("sigma", compute_magnetization, ("rho", MAGNETIC), CONTRACTION),
        derived_t("ptot", compute_total_pressure, ("p", VELOCITY) + magnetic_in_mhd, CONTRACTION),
        derived_t("pmag", compute_magnetic_pressure, (VELOCITY, MAGNETIC), CONTRACTION),
        derived_t("emag", compute_magnetic_energy, (MAGNETIC,), CONTRACTION),
        derived_t("mach", compute_mach_number, gas, CONTRACTION),
        derived_t("mach_static", compute_static_mach_number, gas, CONTRACTION),
        derived_t("chi_dens", compute_chi_density, ("rho", "chi", VELOCITY), CONTRACTION),
        # positions: integrals and coordinate formulas that hold on the base level
        derived_t("j", angular_momentum_density, gas + magnetic_in_rmhd, CHART, composite=True),
        derived_t("j_spec", specific_angular_momentum, gas + magnetic_in_rmhd, CHART, composite=True,
                  undefined=no_spherical_column),
        derived_t("mass_flux", mass_flux, ("rho", VELOCITY), CHART, composite=True),
        derived_t("Sigma", surface_density, ("rho",), CHART, composite=True,
                  undefined=no_spherical_column),
        # operators of the flat chart
        derived_t("div_v", compute_divergence, (VELOCITY,), CHART),
        derived_t("vorticity", compute_vorticity_z, (VELOCITY,), CHART),
        derived_t("vorticity_magnitude", compute_vorticity_magnitude, (VELOCITY,), CHART),
        derived_t("schlieren", compute_schlieren, ("rho",), CHART),
        derived_t("q_criterion", compute_q_criterion, (VELOCITY,), CARTESIAN),
        derived_t("okubo_weiss", compute_okubo_weiss, ("v1", "v2"), CARTESIAN,
                  undefined=needs_a_plane),
    ]
    declarations += [
        derived_t(f"vorticity{ii + 1}", compute_vorticity_component(ii), (VELOCITY,), CHART)
        for ii in range(3)
    ]

    # component fields. an mhd velocity / momentum is a 3-vector regardless of the spatial
    # dimensionality (a 2.5d / 1.75d run still evolves the out-of-plane component), so the
    # component count follows the stored vector dof: 3 for mhd, ndim for hydro, and 3 for
    # a gas that stores the azimuthal velocity of an axisymmetric plane.
    vector_dof = stored_velocity_count()
    for ii in range(vector_dof):
        declarations.append(derived_t(f"u{ii + 1}", compute_u_component(ii), (VELOCITY,), FLAT_COMPONENT))
        declarations.append(
            derived_t(f"m{ii + 1}", compute_momentum_component(ii), gas + magnetic_in_rmhd, CONTRACTION)
        )

    if data.metadata.is_mhd:
        # cell-centered lab-frame magnetic field under the names b1_mean / b2_mean / b3_mean,
        # equal to the plain b1 / b2 / b3; the staggered faces are b1_face / b2_face / b3_face.
        for ii in range(vector_dof):
            declarations.append(
                derived_t(f"b{ii + 1}_mean", compute_b_labframe_component(ii), (MAGNETIC,), SCALAR)
            )
        # spatial components of the comoving magnetic four-vector, defined only for the
        # relativistic mhd regime.
        if regime == "rmhd":
            for ii in range(vector_dof):
                declarations.append(
                    derived_t(
                        f"bmu{ii + 1}", compute_b_four_component(ii), (VELOCITY, MAGNETIC), FLAT_COMPONENT
                    )
                )

    return {spec.name: derived_field_t(spec) for spec in declarations}
