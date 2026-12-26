# Source terms, immersed bodies, and moving meshes

## Source terms

Add gravity or custom hydro sources as expressions. Constant downward gravity is one line:

```python
from simbi import expression as expr

@computed_field
@property
def source_expressions(self) -> list[ExpressionDict]:
    return [expr.force([0.0, -0.1], dim=2)]
```

For position-dependent sources, `coords` returns the spatial variables. These expressions support
ordinary arithmetic with one another and with numeric constants:

```python
@computed_field
@property
def source_expressions(self) -> list[ExpressionDict]:
    x, y = expr.coords(2)
    r_sq = x * x + y * y
    kappa = expr.where(r_sq > 0.64, 2.0, 0.0)          # damp the outer annulus
    # [kappa, rho_ref, vel_ref_x, vel_ref_y, pre_ref], as primitives
    return [expr.sponge([kappa, 1.0, 0.0, 0.0, 1.0], dim=2)]
```

The available constructors are `force`, `rotating_frame`, `cooling`,
`velocity_relaxation`, `sponge`, `inject`, and `raw`, along with `boundary` for
a driven Dirichlet face and `equilibrium` for a stationary target.
`velocity_relaxation` changes momentum and its associated kinetic work without
relaxing density or internal energy; `sponge` relaxes a full primitive reference
state. The old `relax` constructor remains a deprecated input alias. Each
constructor validates its arguments in Python. All of them accept a `region=`
mask, and `raw` also accepts `target=`.

Reference states are given as primitive variables and converted by the conservation law for the
selected regime. The same sponge interface therefore works for Newtonian, relativistic, and curved
spacetime problems. See `newtonian/rt.py`, `newtonian/rotating_sponge.py`, and
`grhd/gr_bondi_cartesian.py` for examples.

Problem configurations that expose an outer sponge use the canonical names
`use_sponge`, `sponge_time_fraction`, `sponge_parameters`, and `sponge_terms`.
The former `buffer` spellings remain accepted temporarily as deprecated input;
serialized compatibility keys are unchanged.

## Immersed bodies

Each immersed body has one `capability`:

- `GRAVITATIONAL` — a fixed-potential (softened) point mass
- `ACCRETION` — an immersed-boundary accretor. By default, a mollified spherical mask applies the
  volume drain described above. `porosity` mixes that drain with no-penetration and no-slip wall
  channels. The optional `torque_free_xi` parameter changes the tangential momentum channel using
  the idea from [Dittmann & Ryan (2021)](https://arxiv.org/abs/2102.05684); at `xi = 1`, the masked
  drain removes mass without transferring its angular momentum to the body
- `RIGID` — a solid wall, spherical by default or described by a CSG `Shape` in the body frame.
  Available operations include boxes, spheres, unions, intersections, and rotations. `k_eta_n`
  controls the no-penetration penalty, while `k_eta_t` controls tangential drag when
  `apply_no_slip` is enabled

The simplest case, a gravitating mass:

```python
from simbi.types import ImmersedBodyConfig, BodyCapability, GravitationalProperties

@computed_field
@property
def immersed_bodies(self) -> list[ImmersedBodyConfig]:
    return [
        ImmersedBodyConfig(
            capability=BodyCapability.GRAVITATIONAL,
            mass=1.0,
            radius=0.05,
            position=(0.0, 0.0),
            velocity=(0.0, 0.0),
            gravitational=GravitationalProperties(softening_length=0.01),
        )
    ]
```

With `two_way_coupling=True`, the gas force and torque evolve the body's translation and rotation.
Rotation follows Euler's equations and supports an anisotropic inertia tensor, so off-axis spins
can precess and asymmetric bodies can tumble. Here is a card in a wind tunnel:

```python
from simbi.types import ImmersedBodyConfig, BodyCapability, RigidProperties, Shape

card = Shape.box((0.0, 0.0, 0.0), (0.45, 0.22, 0.15))   # half-extents, body frame
ImmersedBodyConfig(
    capability=BodyCapability.RIGID,
    mass=1.0,
    radius=1.0,                 # the mask-gate scale; the CSG defines the geometry
    position=(0.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    two_way_coupling=True,      # evolve the body from the fluid force and torque
    rigid=RigidProperties(
        inertia=1.0,
        apply_no_slip=True,     # tangential drag on (free-slip if False)
        k_eta_n=50.0,           # no-penetration stiffness
        k_eta_t=50.0,           # no-slip stiffness
        shape=card,
        omega=2.0,              # spin rate
        spin_axis=(0.3, 1.0, 0.2),          # arbitrary axis
        inertia_principal=(1.0, 3.0, 3.8),  # unequal moments -> precession / nutation
    ),
)
```

Gas–body energy exchange is conservative. Drag heats the gas, while an isothermal wall transfers
that heat to its reservoir. Every body reports its force, torque, and accreted mass each step.
Bodies can also orbit as gravitational binaries, and MHD runs can give a body Ohmic `magnetic`
coupling.

## Dynamic mesh motion

For domains that expand or contract, expose the scale factor `a(t)` and its derivative as plain
`@property` hooks returning a callable of time (they return a closure, so they stay plain
properties):

```python
@property
def scale_factor(self) -> Optional[Callable[[float], float]]:
    return lambda time: 1.0 + 0.1 * time

@property
def scale_factor_derivative(self) -> Optional[Callable[[float], float]]:
    return lambda time: 0.1
```

---

[Previous · Writing your own problem](configuration.md)  |  [Next · Regimes, spacetimes, and coordinates](physics.md)
