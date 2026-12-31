# =============================================================================
# runner.py
#
# functional simulation runner for simbi.
# converts SimbiProblem to backend format and executes simulation.
#
# usage:
#   from simbi.simulation import run
#   problem = SodProblem(resolution=1000, end_time=0.2)
#   run(problem, compute_mode="cpu")
# =============================================================================
from __future__ import annotations

import hashlib
import importlib
import inspect
import math
import os
import warnings
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from simbi.simulation.results import RunResult, from_native_diagnostics
from simbi.types.bodies import body_payload
from simbi.types.input import BoundaryCondition, Regime

from simbi.types.typing import (
    GasStateFunction,
    GasStateGenerator,
    StaggeredBFieldGenerator,
)

if TYPE_CHECKING:
    from .problem import SimbiProblem


# =============================================================================
# execution dict conversion
# =============================================================================
def _format_param_value(v: Any) -> Optional[str]:
    """render a custom-param value for the dashboard, or None to skip (callables / complex objects)."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return v if len(v) <= 32 else v[:29] + "..."
    if (
        isinstance(v, (list, tuple))
        and 0 < len(v) <= 4
        and all(isinstance(x, (int, float, bool)) for x in v)
    ):
        return "[" + ", ".join(_format_param_value(x) or "?" for x in v) + "]"
    return None


def _collect_custom_params(problem: SimbiProblem) -> list[list[str]]:
    """the config author's OWN params (subclass fields beyond the SimbiProblem base), for the live
    dashboard's grouped 'problem setup' panel. each row is [group, humanized name, value]; the group
    comes from `ProblemParam(group=...)` (default 'Parameters')."""
    from .problem import SimbiProblem
    from .param import get_param_metadata

    base_fields = set(SimbiProblem.model_fields)
    rows: list[list[str]] = []
    for fname, finfo in type(problem).model_fields.items():
        if fname in base_fields:
            continue
        formatted = _format_param_value(getattr(problem, fname, None))
        if formatted is None:
            continue
        group = get_param_metadata(finfo).group or "Parameters"
        rows.append([group, fname.replace("_", " "), formatted])
    # the config's derived quantities (the summary() hook): same panel, own
    # groups — the declared dials and the numbers computed from them side by
    # side, rendered by the dashboard.
    for group, label, value in problem.summary():
        rows.append([str(group), str(label), str(value)])
    return rows


def _config_source_identity(problem: SimbiProblem) -> tuple[str, str]:
    """Return the readable path and SHA-256 of the problem's defining source file.

    The backend commit identifies compiled numerics; this identifies the Python
    configuration, which can change without rebuilding that backend. Dynamically
    defined problems have no file and are recorded explicitly as such.
    """
    source = inspect.getsourcefile(type(problem))
    if source is None:
        return "<dynamic>", "unavailable"
    path = Path(source).resolve()
    try:
        display = str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        display = str(path)
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        digest = "unavailable"
    return display, digest


def to_execution_dict(problem: SimbiProblem) -> dict[str, Any]:
    """
    convert problem config to dict for the rust backend.

    this produces the exact format expected by backend.run_simulation().
    """
    import warnings

    # silence the benign pydantic serialization warnings for numpy scalar types (e.g. np.uint64
    # cell counts) crossing into the rust backend. the warning is emitted from
    # `pydantic._internal._serializers` (a module filter on `pydantic.main` would miss it), so
    # match by message across all modules and scope it to the dump so nothing else is suppressed.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*[Pp]ydantic serializer warnings.*",
            category=UserWarning,
        )
        # get all model fields
        model_dict = problem.model_dump()
        # the synge closure is parameter-free; the model carries adiabatic_index = None. the
        # kernel ABI still binds a gamma scalar (taub-mathews never reads it), so the inert
        # placeholder enters here, on the wire dict alone -- the model itself never holds it.
        if model_dict.get("adiabatic_index") is None:
            model_dict["adiabatic_index"] = 5.0 / 3.0

    _validate_expression_payloads(model_dict)

    # the backend selects the van leer limiter from plm_theta < 0 and reads no limiter field;
    # the model keeps the user's positive compression, so the selection is spelled here
    limiter = model_dict.get("limiter")
    if getattr(limiter, "value", limiter) == "vanleer":
        model_dict["plm_theta"] = -1.0

    # the problem's class name — shown in the rust run dashboard header.
    model_dict["name"] = type(problem).__name__
    config_source, config_sha256 = _config_source_identity(problem)
    model_dict["config_source"] = config_source
    model_dict["config_sha256"] = config_sha256

    # ensure data_directory is string with trailing slash
    data_dir = model_dict.get("data_directory", "data/")
    if isinstance(data_dir, Path):
        data_dir = str(data_dir)
    if not data_dir.endswith("/"):
        data_dir += "/"
    model_dict["data_directory"] = data_dir
    checkpoint_file = model_dict.get("checkpoint_file")
    if isinstance(checkpoint_file, Path):
        model_dict["checkpoint_file"] = str(checkpoint_file)

    # add computed fields (honor explicit problem attributes, then derive sensible defaults)
    computed_fields = [
        "dimensionality",
        "is_mhd",
        "isothermal",
        "nvars",
        "is_relativistic",
        "mesh_motion",
        "is_homologous",
        "dlogt",
        "locally_isothermal",
        "ambient_sound_speed",
        "shakura_sunyaev_alpha",
        "viscosity",
        "resistivity",
    ]
    for field in computed_fields:
        if hasattr(problem, field):
            model_dict[field] = getattr(problem, field)
    _resolve_alpha_alias(model_dict, type(problem).__name__)

    # the config author's own params, grouped, for the live dashboard's problem-setup panel.
    model_dict["custom_params"] = _collect_custom_params(problem)

    # normalize regime to a lowercase string and put back into model_dict
    regime = model_dict.get("regime")
    if hasattr(regime, "value"):
        regime = regime.value
    if isinstance(regime, bytes):
        try:
            regime = regime.decode("utf-8")
        except Exception:
            regime = str(regime)
    regime = (regime or "").lower()
    model_dict["regime"] = regime

    # derive is_mhd / is_relativistic from regime when not explicitly provided
    # - any regime string containing 'mhd' is considered mhd
    # - regimes starting with 'sr' or containing 'relativ' or 'rmhd' are considered relativistic
    model_dict.setdefault("is_mhd", "mhd" in regime)
    model_dict.setdefault(
        "is_relativistic",
        bool(
            regime.startswith("sr") or "relativ" in regime or "rmhd" in regime
        ),
    )


    # ensure dimensionality exists (prefer explicit dimensionality, else infer from resolution)
    if (
        "dimensionality" not in model_dict
        or model_dict.get("dimensionality") is None
    ):
        res = model_dict.get("resolution")
        if isinstance(res, (list, tuple)):
            # if resolution provided as [nx, ny, nz] or similar
            # effective dimensionality is number of entries >1 up to 3
            eff = sum(1 for x in res if x and int(x) > 1)
            model_dict["dimensionality"] = max(1, eff)
        else:
            model_dict["dimensionality"] = int(
                model_dict.get("dimensionality", 1)
            )

    # derive a conservative nvars if missing:
    # density (1) + momentum (dim) + energy (1) [+ bfields (3) if mhd] [+ chi (1) if present]
    if "nvars" not in model_dict or model_dict.get("nvars") is None:
        dim = int(model_dict.get("dimensionality", 1))
        nvars = 1 + dim + 1
        if model_dict.get("is_mhd"):
            nvars += 3
        if "chi" in model_dict or hasattr(problem, "chi"):
            nvars += 1
        model_dict["nvars"] = nvars

    # bodies: model_dump carries the raw computed-field values; replace them with
    # the backend wire from the single serialization ssot (simbi.types.bodies).
    model_dict.pop("body_system", None)
    model_dict.pop("immersed_bodies", None)
    model_dict.pop("bonded_assembly", None)
    model_dict.update(
        body_payload(
            problem.body_system,
            problem.immersed_bodies,
            getattr(problem, "bonded_assembly", None),
        )
    )

    # process bounds to separate x1, x2, x3 bounds
    bounds = problem.bounds
    dim = problem.dimensionality

    x1bounds = bounds[0] if len(bounds) > 0 else (0.0, 1.0)
    x2bounds = bounds[1] if len(bounds) > 1 else (0.0, 1.0)
    x3bounds = bounds[2] if len(bounds) > 2 else (0.0, 1.0)

    model_dict.pop("bounds", None)
    model_dict["x1_bounds"] = x1bounds
    model_dict["x2_bounds"] = x2bounds
    model_dict["x3_bounds"] = x3bounds

    # process boundary conditions
    bcs = _process_boundary_conditions(problem.boundary_conditions, dim)
    model_dict["boundary_conditions"] = bcs

    # convert paths to strings
    for key, value in list(model_dict.items()):
        if isinstance(value, Path):
            model_dict[key] = str(value)

    # nullify callables (the backend carries its own implementations)
    for key, value in list(model_dict.items()):
        if callable(value):
            model_dict[key] = None

    # normalize resolution to 3d array
    resolution = model_dict["resolution"]
    if isinstance(resolution, int):
        model_dict["resolution"] = [resolution, 1, 1]
    elif len(resolution) == 1:
        model_dict["resolution"] = [resolution[0], 1, 1]
    elif len(resolution) == 2:
        model_dict["resolution"] = [resolution[0], resolution[1], 1]

    return model_dict


def _resolve_alpha_alias(model_dict: dict[str, Any], name: str) -> None:
    """the alpha viscosity's one wire name is `viscosity_alpha`; `shakura_sunyaev_alpha` is its
    deprecated alias, read into it with a warning. the base problem declares no
    `viscosity_alpha`, so a problem carrying it declares or passes it itself, a zero included,
    and a nonzero alias beside a different value of it is refused by name."""
    alias = model_dict.pop("shakura_sunyaev_alpha", None) or 0.0
    if alias == 0.0:
        return
    if "viscosity_alpha" in model_dict and model_dict["viscosity_alpha"] != alias:
        canonical = model_dict["viscosity_alpha"]
        raise ValueError(
            f"{name} sets viscosity_alpha = {canonical!r} and its deprecated alias "
            f"shakura_sunyaev_alpha = {alias!r}; set viscosity_alpha alone"
        )
    warnings.warn(
        f"{name}: shakura_sunyaev_alpha is a deprecated alias of viscosity_alpha; the run uses "
        f"viscosity_alpha = {alias!r}",
        DeprecationWarning,
        stacklevel=3,
    )
    model_dict["viscosity_alpha"] = alias


def _validate_census_payloads(model_dict: dict[str, Any]) -> None:
    """reject malformed census registrations before rust.

    a census carries no `kind` (there is no conservation law to wrap), so it is
    checked on its own terms: a name, a reduce op the backend implements, and one
    label per accumulator. a binning that reaches the grid malformed has already
    cost a queue slot; one that reaches it SILENTLY wrong is worse, because an
    under-covering census reads exactly like a physics result.
    """
    seen: set[str] = set()
    for index, payload in enumerate(model_dict.get("census_expressions", ()) or ()):
        field = f"census_expressions[{index}]"
        if not isinstance(payload, dict):
            raise ValueError(f"{field} must be a serialized census dictionary")
        for key in ("name", "values", "value_names", "op", "nodes"):
            if key not in payload:
                raise ValueError(
                    f"{field} is missing `{key}`; use Census(...).serialize() instead "
                    "of serialize()"
                )
        name = str(payload["name"])
        if name in seen:
            raise ValueError(
                f"{field} reuses the census name {name!r}; each names its own output "
                "group"
            )
        seen.add(name)

        op = str(payload["op"]).lower()
        if op not in {"add", "min", "max"}:
            raise ValueError(
                f"{field} has unknown reduce op {op!r} (expected add, min or max). a "
                "mean or variance is not order-agnostic; register the sums and divide "
                "when reading"
            )
        values = payload["values"]
        names = payload["value_names"]
        if not isinstance(values, list) or not isinstance(names, list):
            raise ValueError(f"{field} must contain `values` and `value_names` lists")
        if not values:
            raise ValueError(f"{field} registers no values")
        if len(values) != len(names):
            raise ValueError(
                f"{field} has {len(values)} value expressions against {len(names)} "
                "labels"
            )
        for axis_index, axis in enumerate(payload.get("axes", ()) or ()):
            edges = axis.get("edges")
            if not isinstance(edges, list) or len(edges) < 2:
                raise ValueError(
                    f"{field} axis {axis_index} needs at least 2 edges to define a bin"
                )


def _validate_equilibrium_payload(model_dict: dict[str, Any]) -> None:
    """reject a malformed stationary-target wire before rust.

    the target is a STATE, so it carries no `kind` and no conserved-slot `target` — what has
    to be checked is that it supplies exactly the primitive components the regime evolves.
    whether the state is genuinely stationary is a question about the equations, not about
    the payload, and the backend answers it by refining.
    """
    payload = model_dict.get("equilibrium_expressions")
    if not payload:
        if model_dict.get("seed_from_equilibrium", False):
            raise ValueError(
                "seed_from_equilibrium is set but no equilibrium_expressions declares the "
                "target to seed from"
            )
        return
    if not isinstance(payload, dict):
        raise ValueError(
            "equilibrium_expressions must be a serialized expression dictionary; use "
            "serialize_equilibrium()"
        )
    outputs = payload.get("outputs")
    if not isinstance(outputs, list):
        raise ValueError("equilibrium_expressions must contain an `outputs` list")
    if model_dict.get("is_mhd", False):
        raise ValueError(
            "equilibrium_expressions is unavailable on an mhd regime: a cell-centered "
            "primitive cannot seed the staggered face field, so a magnetized target's "
            "interface flux is undefined"
        )

    run_dim = int(model_dict.get("dimensionality", payload.get("dim", 1)))
    dim = int(payload.get("dim", run_dim))
    if dim != run_dim:
        raise ValueError(
            f"equilibrium_expressions was built for a {dim}-dimensional grid, but this run "
            f"is {run_dim}-dimensional"
        )
    has_energy = not bool(model_dict.get("isothermal", False))
    expected = 1 + dim + int(has_energy)
    if len(outputs) != expected:
        raise ValueError(
            f"equilibrium_expressions has {len(outputs)} outputs; expected {expected} "
            f"primitive components for dim={dim} — density, {dim} velocity component(s)"
            + (", and pressure" if has_energy else " (isothermal: no pressure)")
        )


def _stored_velocity_counts(
    model_dict: dict[str, Any], dim: int, has_energy: bool
) -> list[int]:
    """the velocity component counts the run may store, as far as the model alone tells.

    the grid dimension, except on a flat two-dimensional newtonian or isothermal grid
    whose plane can carry a third velocity: the cartesian plane, the spherical
    (r, theta) plane and the cylindrical (R, z) plane under either of its names. the
    cylindrical (R, phi) disk stores its two. an isothermal plane and the cartesian
    newtonian plane store the third velocity exactly when `velocity_components = 3`
    declares it. a newtonian (r, theta) or (R, z) plane takes its layout from the width
    of the primitive rows, so both counts stand there unless `velocity_components`
    names one; `_validate_perturbation_against_row` resolves the pair from a row.
    """
    regime, spacetime, coord = (
        getattr(model_dict.get(key), "value", model_dict.get(key))
        for key in ("regime", "spacetime", "coord_system")
    )
    if dim != 2 or regime not in ("newtonian", "isothermal") or spacetime != "minkowski":
        return [dim]
    if coord == "planar_cylindrical":
        return [dim]
    declared = model_dict.get("velocity_components")
    if not has_energy or coord == "cartesian":
        return [3] if declared == 3 else [2]
    return [declared] if declared in (2, 3) else [2, 3]


def _validate_perturbation_payload(model_dict: dict[str, Any]) -> None:
    """reject a malformed initial-perturbation wire before rust.

    the payload is a STATE DELTA, so like the stationary target it carries no `kind`
    and no conserved-slot `target`. the backend reads it positionally: density, one
    delta per stored velocity component in primitive order, then the pressure on an
    energy-evolving gas. the grid dimension fixes where each expression is evaluated
    and the stored velocity layout fixes what it changes, so a missing entry would
    silently shift every component after it.

    an isothermal run that stores more velocities than the grid has axes also takes
    the short tuple of density and one delta per grid axis, which writes the first
    stored velocities and leaves the rest as seeded. an energy gas has the complete
    tuple alone: one entry fewer would read as a last velocity or as the pressure.

    where the stored layout follows from the primitive rows, this check admits each
    complete width such a grid can take; `validate_problem` resolves the one the rows
    take from the first row it reads, and the backend makes that check on launch.
    """
    payload = model_dict.get("perturbation_expressions")
    if not payload:
        return
    if not isinstance(payload, dict):
        raise ValueError(
            "perturbation_expressions must be a serialized expression dictionary; use "
            "serialize_equilibrium()"
        )
    outputs = payload.get("outputs")
    if not isinstance(outputs, list):
        raise ValueError("perturbation_expressions must contain an `outputs` list")
    if model_dict.get("is_mhd", False):
        raise ValueError(
            "perturbation_expressions is unavailable on an mhd regime: a cell-centered "
            "primitive rewrite cannot update the staggered face field, so div(B) = 0 "
            "would not survive it"
        )

    run_dim = int(model_dict.get("dimensionality", payload.get("dim", 1)))
    dim = int(payload.get("dim", run_dim))
    if dim != run_dim:
        raise ValueError(
            f"perturbation_expressions was built for a {dim}-dimensional grid, but this "
            f"run is {run_dim}-dimensional"
        )
    has_energy = not bool(model_dict.get("isothermal", False))
    stored_counts = _stored_velocity_counts(model_dict, dim, has_energy)
    complete = [1 + stored + int(has_energy) for stored in stored_counts]
    short = [1 + dim] if not has_energy and stored_counts[-1] > dim else []
    if len(outputs) in complete + short:
        return
    closure = ", and pressure" if has_energy else " (isothermal: no pressure)"
    if len(complete) > 1:
        layout = (
            f"expected {complete[0]} or {complete[1]} primitive components for dim={dim} "
            f"— density, one delta per stored velocity component "
            f"({stored_counts[0]} or {stored_counts[1]} on this grid){closure}"
        )
    else:
        layout = (
            f"expected {complete[0]} primitive components for dim={dim} — density, "
            f"{stored_counts[0]} velocity component(s){closure}"
        )
        if short:
            layout += (
                f" — or {short[0]}: density and the first {dim} stored velocity "
                "component(s)"
            )
    raise ValueError(f"perturbation_expressions has {len(outputs)} outputs; {layout}")


def _validate_perturbation_against_row(
    model_dict: dict[str, Any], row: Sequence[float]
) -> None:
    """resolve the width of a declared perturbation against one primitive row.

    on a newtonian (r, theta) or (R, z) plane without a `velocity_components`
    declaration the rows select the stored layout, and the wire check admits the
    complete width of either. `row` is one such row: rho, the stored velocities, the
    pressure. its width names the stored velocity count, and the payload must be the
    complete tuple of that layout, the check the backend makes on launch. a layout the
    wire check fixed and a row of any other width pass through: the wire check and the
    backend's row check own those verdicts.
    """
    payload = model_dict.get("perturbation_expressions")
    if not payload:
        return
    outputs = payload["outputs"]
    dim = int(payload.get("dim", model_dict.get("dimensionality", 1)))
    has_energy = not bool(model_dict.get("isothermal", False))
    stored_counts = _stored_velocity_counts(model_dict, dim, has_energy)
    stored = len(row) - 1 - int(has_energy)
    if len(stored_counts) == 1 or stored not in stored_counts:
        return
    expected = 1 + stored + int(has_energy)
    if len(outputs) != expected:
        raise ValueError(
            f"perturbation_expressions has {len(outputs)} outputs; expected {expected} "
            f"primitive components for dim={dim} — density, {stored} velocity "
            f"component(s)" + (", and pressure" if has_energy else "")
            + f": the primitive rows carry {stored} velocity component(s)"
        )


def _validate_expression_payloads(model_dict: dict[str, Any]) -> None:
    """reject backend-invalid expression wires before rust."""
    _validate_census_payloads(model_dict)
    _validate_equilibrium_payload(model_dict)
    _validate_perturbation_payload(model_dict)
    source_payloads = [
        (f"source_expressions[{index}]", payload)
        for index, payload in enumerate(model_dict.get("source_expressions", ()))
        if payload
    ]

    boundary_fields = (
        "bx1_inner_expressions",
        "bx1_outer_expressions",
        "bx2_inner_expressions",
        "bx2_outer_expressions",
        "bx3_inner_expressions",
        "bx3_outer_expressions",
    )
    payloads = source_payloads + [
        (field, model_dict.get(field))
        for field in (*boundary_fields, "scale_factor_expressions")
    ]
    for field, payload in payloads:
        if not payload:
            continue
        if not isinstance(payload, dict):
            raise ValueError(
                f"{field} must be a serialized expression dictionary"
            )
        if "kind" not in payload:
            raise ValueError(
                f"{field} is missing `kind`; use serialize_source(), "
                "serialize_boundary(), or serialize_motion() instead of serialize()"
            )
        outputs = payload.get("outputs")
        if not isinstance(outputs, list):
            raise ValueError(f"{field} must contain an `outputs` list")

        kind = str(payload["kind"]).lower()
        dim = int(payload.get("dim", model_dict.get("dimensionality", 1)))
        has_energy = not bool(model_dict.get("isothermal", False))
        if field.startswith("source_expressions["):
            known_kinds = {
                "force",
                "rotating_frame",
                "cooling",
                "relax",
                "sponge",
                "inject",
                "raw",
            }
            if kind not in known_kinds:
                raise ValueError(
                    f"{field} has unknown source kind {kind!r}"
                )
            if model_dict.get("is_relativistic", False) and kind in {
                "force",
                "rotating_frame",
                "cooling",
                "relax",
            }:
                raise ValueError(
                    f"{field} kind={kind!r} bakes a Newtonian conservation law "
                    "and is invalid for a relativistic regime; use raw or inject"
                )
            if kind == "cooling" and not has_energy:
                raise ValueError(
                    f"{field} cooling requires an energy equation"
                )
            if kind == "rotating_frame":
                coord_system = model_dict.get("coord_system", "")
                coord_value = getattr(coord_system, "value", coord_system)
                if str(coord_value).lower() != "cartesian":
                    raise ValueError(
                        f"{field} rotating_frame requires cartesian coordinates"
                    )
                if dim not in {2, 3}:
                    raise ValueError(
                        f"{field} rotating_frame requires dim 2 or 3"
                    )
                if len(outputs) != 3:
                    raise ValueError(
                        f"{field} rotating_frame requires "
                        "[omega, origin_x, origin_y]"
                    )
            if kind == "raw":
                target = payload.get("target")
                if target not in {"den", "mom", "nrg"}:
                    raise ValueError(
                        f"{field} raw source requires target den, mom, or nrg"
                    )
                if target == "nrg" and not has_energy:
                    raise ValueError(
                        f"{field} raw target nrg requires an energy equation"
                    )
            expected = {
                "force": dim,
                "cooling": 1,
                "relax": 1 + dim,
                # [kappa, rho_ref, vel_ref.., pre_ref] — primitives, converted to the
                # conserved reference by the regime itself.
                "sponge": (3 if has_energy else 2) + dim,
                "inject": (2 if has_energy else 1) + dim,
            }.get(kind)
            if kind == "raw":
                expected = dim if target == "mom" else 1
            if expected is not None and len(outputs) != expected:
                raise ValueError(
                    f"{field} kind={kind!r} has {len(outputs)} outputs; "
                    f"expected {expected} for dim={dim}"
                )
        elif field in boundary_fields:
            if kind != "dirichlet":
                raise ValueError(
                    f"{field} must use kind='dirichlet', got {kind!r}"
                )
            # every magnetized regime carries three-component velocity and field on any grid
            # (2.5d on a plane), and its driven-face fill writes all three of each
            if model_dict.get("is_mhd", False) and dim != 3:
                raise ValueError(
                    f"{field} prescribes {dim}-component vectors, but a magnetized regime carries "
                    "three-component velocity and field on every grid; serialize the face with "
                    "dim=3 as [rho, v_0..v_2, pre, B_0..B_2]"
                )
            expected = 1 + dim + int(has_energy)
            if model_dict.get("is_mhd", False):
                expected += dim
            if len(outputs) != expected:
                raise ValueError(
                    f"{field} has {len(outputs)} outputs; expected {expected} "
                    f"primitive values for dim={dim}"
                )


def _process_boundary_conditions(
    boundary_conditions: str | Sequence[str],
    effective_dim: int,
) -> list[str]:
    """process and normalize boundary conditions."""
    if isinstance(boundary_conditions, str):
        return [boundary_conditions] * (2 * effective_dim)
    # a single non-list bc (a lone Neumann/Robin gradient wall) applies to every face.
    if not isinstance(boundary_conditions, (list, tuple)):
        return [boundary_conditions] * (2 * effective_dim)

    bcs = list(boundary_conditions)
    num_bcs = len(bcs)
    num_faces = 2 * effective_dim

    # one bc per dimension (same for inner and outer)
    if num_bcs == effective_dim:
        return [bc for bc in bcs for _ in range(2)]

    # one bc for each face
    if num_bcs == num_faces:
        return bcs

    # single bc for all faces
    if num_bcs == 1:
        return bcs * num_faces

    # extrapolate missing
    missing = num_faces - num_bcs
    return bcs + [BoundaryCondition.OUTFLOW] * missing


# =============================================================================
# generator handling
# =============================================================================
def _is_mhd_generator(gen: Any) -> bool:
    """check if generator is mhd (tuple of 4 generators)."""
    return not callable(gen) and len(gen) == 4


def _get_iterators(
    problem: SimbiProblem,
) -> tuple[GasStateGenerator, list[StaggeredBFieldGenerator]]:
    """the gas iterator + the staggered-B iterators (empty for hydro), from ONE
    initial_primitive_state() call. the one-call contract matters: a STOCHASTIC
    initial condition invoked twice hands the gas and the magnetic field
    different random draws — silently inconsistent data unless the config
    happens to fix its rng seed."""
    initial_state = problem.initial_primitive_state()

    if _is_mhd_generator(initial_state):
        gas_gen_func, bx_gen, by_gen, bz_gen = initial_state
        return gas_gen_func(), [bx_gen(), by_gen(), bz_gen()]
    gas_gen_func: GasStateFunction = initial_state
    return gas_gen_func(), []


# =============================================================================
# backend loading
# =============================================================================
def _enable_gpu_page_migration() -> None:
    """make managed allocations device-resident on amd.

    fields are allocated as unified/managed memory, which only migrates onto the gpu
    when the device can fault on an absent page. that mechanism is XNACK, and it is
    disabled by default on gfx90a (MI250X). without it a managed allocation stays
    host-resident for the life of the run and every kernel access crosses the host
    bus instead of hitting hbm -- a ~24x throughput loss on a memory-bound stencil,
    with no error and no warning. the amd runtime reads this variable once when it
    initializes, so it must be set before the gpu extension is imported.

    nvidia ignores the variable entirely and page-migrates on fault unconditionally,
    so setting it is inert there. an explicit value from the environment is left
    alone, which keeps the disabling case reachable.
    """
    os.environ.setdefault("HSA_XNACK", "1")


def _load_backend(compute_mode: str) -> Optional[ModuleType]:
    """load the appropriate backend extension. a MISSING extension (never built for this
    mode) returns None -> the caller's demo mode (config inspection, CI without a build). an
    extension that EXISTS but fails to load -- typically a GPU runtime version mismatch
    between build and run, surfacing as an undefined symbol -- raises: silently demoting a
    scheduled GPU job to a config dump wastes the whole allocation."""
    lib_mode = "cpu" if compute_mode == "cpu" else "gpu"
    if lib_mode == "gpu":
        _enable_gpu_page_migration()
    try:
        return importlib.import_module(f"simbi.libs.{lib_mode}_ext")
    except ModuleNotFoundError as e:
        print(f"warning: {lib_mode} backend not built ({e}); entering demo mode")
        return None
    except ImportError as e:
        raise RuntimeError(
            f"the {lib_mode} backend is built but failed to load: {e}\n"
            f"this is almost always a GPU runtime version mismatch between build and run -- "
            f"load the SAME ROCm/CUDA module the extension was built against (e.g. the exact "
            f"`rocm/<version>` from the session where the build + a test run succeeded), so "
            f"the HIP/HSA (or CUDA/NVRTC) runtime versions agree."
        ) from e


def _require_backend_features(problem: SimbiProblem, backend: ModuleType) -> None:
    """the FEATURE HANDSHAKE. the backend absorbs unknown config keys through its
    defaulting readers, so a front end newer than the installed extension would
    have an off-default knob silently DROPPED — the run executes different physics
    than the config declares and nothing says so (an `eos = synge` run silently
    becoming ideal gamma-law, with the inert placeholder gamma turned live). every
    knob whose silent loss changes the physics is checked against the backend's
    declared FEATURES list; an extension too old to declare one refuses with the
    rebuild instruction instead of running the wrong equations."""
    from simbi.types.input import Eos, Reconstruction

    required = []
    if problem.eos != Eos.IDEAL:
        required.append("eos")
    if problem.reconstruction == Reconstruction.PPM:
        required.append("reconstruction")
    if getattr(problem, "ppm_flatten_full", 0.0) > 0.0:
        required.append("ppm_flatten")
    if getattr(problem, "regime", None) == Regime.RMHD:
        required.append("ct_energy_transport")
    if getattr(problem, "coupled_rk3", False):
        required.append("coupled_rk3")
    features = getattr(backend, "FEATURES", [])
    missing = [knob for knob in required if knob not in features]
    if missing:
        raise RuntimeError(
            f"the installed backend extension predates the {missing} knob(s) this "
            f"config declares; running would silently execute different physics "
            f"(the backend drops unknown config keys). rebuild the extension: "
            f"`python dev.py install` (add --cuda/--hip for a gpu build)."
        )


def _configure_gpu_blocks(dimensionality: int) -> tuple[int, int, int]:
    """configure gpu block dimensions if not already set."""
    dims = {1: (128, 1, 1), 2: (16, 16, 1), 3: (4, 4, 4)}
    dim = min(3, dimensionality)
    default_blocks = dims[dim]

    if "BLOCK_X" not in os.environ:
        os.environ["BLOCK_X"] = str(default_blocks[0])
        os.environ["BLOCK_Y"] = str(default_blocks[1])
        os.environ["BLOCK_Z"] = str(default_blocks[2])

    return (
        int(os.environ.get("BLOCK_X", default_blocks[0])),
        int(os.environ.get("BLOCK_Y", default_blocks[1])),
        int(os.environ.get("BLOCK_Z", default_blocks[2])),
    )


# =============================================================================
# main entry point
# =============================================================================
def _resolve_restart(problem: SimbiProblem) -> SimbiProblem:
    from .checkpoint import merge_with_checkpoint

    if not problem.checkpoint_file:
        return problem
    path = Path(problem.checkpoint_file)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return merge_with_checkpoint(problem, path)


def validate_problem(problem: SimbiProblem, compute_mode: str = "cpu") -> None:
    """validate a complete run without allocating its grid or writing output."""
    if getattr(problem, "checkpoint_file", None) and problem.regime == Regime.RMHD:
        problem = _resolve_restart(problem)
    errors = _validate_generator(problem)
    if errors:
        raise ValueError(f"generator validation failed: {errors}")

    exec_dict = to_execution_dict(problem)
    prim_iterator, bfield_iterators = _get_iterators(problem)
    checked = _check_first_tuple(problem, prim_iterator)
    row_layout: dict[str, int] = {}
    if exec_dict.get("perturbation_expressions"):
        # the checked iterator replays the row the check read: its first value comes
        # from memory, and the serialized payload is the one the backend will receive
        first_row = next(checked)
        _validate_perturbation_against_row(exec_dict, first_row)
        if not exec_dict.get("checkpoint_file"):
            # a fresh start lays the perturbation on the layout its rows store; the
            # backend reads that layout, and its refusals, from the width of a row
            row_layout["first_row_width"] = len(first_row)
    for name, iterator in zip(("Bx", "By", "Bz"), bfield_iterators):
        _check_first_scalar(type(problem).__name__, name, iterator)
    chi_field = problem.passive_scalar()
    if chi_field is not None:
        _check_first_scalar(type(problem).__name__, "passive scalar", chi_field)
    cohort_field = problem.tracer_cohort()
    if cohort_field is not None:
        _check_first_scalar(type(problem).__name__, "tracer cohort", cohort_field)

    backend = _load_backend(compute_mode)
    if backend is None:
        raise RuntimeError(
            f"{compute_mode} backend is required for production Rust validation"
        )
    _require_backend_features(problem, backend)
    backend.validate_simulation(sim_info=exec_dict, **row_layout)
    # the registered binned reductions, reported alongside the validation because every number in
    # them is fixed at registration and each one decides a cost paid for the whole job. the report is
    # a courtesy: the backend has already returned its verdict, so a malformed payload surfaces here
    # as a note on the report and leaves that verdict standing.
    from ..expression.census import describe as describe_censuses

    try:
        print(describe_censuses(getattr(problem, "census_expressions", ())))
    except Exception as exc:  # noqa: BLE001 - a report may not overturn a passed validation
        print(f"census report unavailable: {type(exc).__name__}: {exc}")
    print(f"{type(problem).__name__}: validation passed")


def _check_first_scalar(problem_name: str, field_name: str, iterator: Any) -> float:
    """peek one scalar generator value and require it to be numeric and finite."""
    import math

    try:
        raw = next(iterator)
    except StopIteration:
        raise ValueError(
            f"{problem_name}.{field_name}: generator yielded nothing"
        ) from None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{problem_name}.{field_name}: generator values must be numeric: {exc}"
        ) from None
    if not math.isfinite(value):
        raise ValueError(
            f"{problem_name}.{field_name}: first value must be finite, got {value}"
        )
    return value


def run(
    problem: SimbiProblem,
    compute_mode: str = "cpu",
    validate: bool = False,
    live_monitor: bool = False,
    max_steps: int = 0,
) -> "RunResult | None":
    """
    run a simulation with the given problem configuration.

    args:
        problem: the problem configuration
        compute_mode: "cpu" or "gpu"
        validate: if True, validate generator output before running
        live_monitor: if True, write a read-only snapshot each cadence so
            `simbi attach <data_directory>` can monitor a headless run
        max_steps: stop at this root iteration (0 = run to end_time). the cap counts
            from the start of the simulation, so a run resumed from a checkpoint at
            iteration k takes max_steps - k further steps and none when k has reached
            it. the final checkpoint is written either way — a bounded run is a
            truncated but otherwise ordinary run (smoke tests, profiling probes)

    example:
        >>> from simbi.simulation import SimbiProblem, ProblemParam, run
        >>> class Sod(SimbiProblem):
        ...     resolution: int = ProblemParam(1000, cli=True)
        ...     # ... other fields ...
        ...     def initial_primitive_state(self):
        ...         def gen():
        ...             for i in range(self.resolution):
        ...                 yield (1.0, 0.0, 1.0) if i < 500 else (0.125, 0.0, 0.1)
        ...         return gen
        >>> run(Sod(bounds=[(0, 1)], ...), compute_mode="cpu")
    """
    problem = _resolve_restart(problem)

    # ensure data directory exists
    data_dir = Path(problem.data_directory)
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)

    # deep generator validation is opt-in: it consumes fresh iterators. the
    # zero-cost first-tuple contract check always runs.
    if validate:
        errors = _validate_generator(problem)
        if errors:
            raise ValueError(f"generator validation failed: {errors}")

    # convert to execution dict
    exec_dict = to_execution_dict(problem)
    exec_dict["live_monitor"] = live_monitor
    if max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {max_steps}")
    exec_dict["max_steps"] = max_steps

    # configure gpu if needed
    gpu_blocks = None
    if compute_mode == "gpu":
        gpu_blocks = _configure_gpu_blocks(problem.dimensionality)

    # load backend
    backend = _load_backend(compute_mode)
    if backend is None:
        print("demo mode: simulation would execute with:")
        for key, value in sorted(exec_dict.items()):
            print(f"  {key}: {value}")
        # a dry run produces no solution, so it carries no diagnostics.
        return None
    _require_backend_features(problem, backend)

    # forward gpu block dims to the backend. the run dashboard — problem setup,
    # live benchmarks, progress, messages — is rendered by the rust backend
    # (symbi_display::Table), so no python-side summary is printed.
    if gpu_blocks is not None:
        exec_dict["gpu_block_dims"] = tuple(gpu_blocks)

    # get fresh iterators — one initial_primitive_state() call for both, so a
    # stochastic IC seeds gas and B from the same draw.
    prim_iterator, bfield_iterators = _get_iterators(problem)
    # first-tuple contract check, always on: one tuple costs nothing and catches
    # the classic generator-contract violations (calling gen() where gen itself
    # must be passed, wrong tuple arity, NaN or non-positive density/pressure)
    # with a message naming the contract.
    prim_iterator = _check_first_tuple(problem, prim_iterator)

    # get scale factor functions
    scale_factor = problem.scale_factor or (lambda t: 1.0)
    scale_factor_derivative = problem.scale_factor_derivative or (lambda t: 0.0)

    # run simulation. the backend returns this run's own accepted diagnostics as
    # a typed transport; assemble the public frozen result from it, resolved
    # against the same data directory the run wrote to. an exception propagates
    # and produces no result.
    native = backend.run_simulation(
        prim_gen=prim_iterator,
        staggered_bfields=bfield_iterators,
        sim_info=exec_dict,
        a=scale_factor,
        adot=scale_factor_derivative,
        chi_field=problem.passive_scalar(),
        cohort_field=problem.tracer_cohort(),
    )
    return from_native_diagnostics(native, data_dir)


def launch_worker(
    problem: SimbiProblem,
    worker: int,
    workers: int,
    owner: Sequence[int],
    cuts: Sequence[Sequence[int]],
    rendezvous: str,
    credential: int | None,
    staging_cells: int,
    max_steps: int = 0,
    compute_mode: str = "cpu",
    bind: str = "127.0.0.1",
    advertise: str | None = None,
) -> None:
    """
    evolve this worker's tiles of `problem` through the fabric: one process of a
    `simbi launch` session. the problem is prepared exactly as `run` prepares it;
    the partition is `cuts` per axis, `owner` names the worker holding each tile,
    and the coordinator (worker 0) announces its advertised address and, when no
    credential is given, a fresh session credential in the restricted file
    `rendezvous`; every worker listens on `bind` and is reached at `advertise`.
    """
    import sys
    import time

    clock = time.monotonic()
    entered = time.time()
    problem = _resolve_restart(problem)
    data_dir = Path(problem.data_directory)
    data_dir.mkdir(parents=True, exist_ok=True)
    exec_dict = to_execution_dict(problem)
    exec_dict["live_monitor"] = False
    if max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {max_steps}")
    exec_dict["max_steps"] = max_steps
    if compute_mode == "gpu":
        exec_dict["gpu_block_dims"] = tuple(_configure_gpu_blocks(problem.dimensionality))
    backend = _load_backend(compute_mode)
    if backend is None:
        raise RuntimeError("no backend is available for launch")
    _require_backend_features(problem, backend)
    explain = os.environ.get("SIMBI_EXPLAIN_PLAN") == "1"

    def whole_grid_state():
        if explain:
            print(f"SIMBI initial factory: worker={worker}/{workers} called the config's whole-grid initial_primitive_state", file=sys.stderr, flush=True)
        return _get_iterators(problem)

    prim_iterator, bfield_iterators = _on_first_pull(whole_grid_state)
    # a config that states its initial state cell by cell lets the backend ask for the cells
    # of the tiles this worker owns; the backend decides whether the run takes that path, and
    # the row contract is checked on the path it takes: on the first row of the first block
    # it asks for, or on the first row it pulls from the whole-grid iterator. an iterator
    # config is checked here, before the backend starts
    cell = problem.initial_primitive_cell()
    # a config that scales its state by values reduced over the grid states the reductions and
    # the cell and face functions under their agreed values: the backend reduces each over
    # this worker's tiles, agrees on it with the other workers, binds the agreed values, and
    # then asks for cells and faces as of any config that states them
    reduced = problem.initial_reduced_state()
    reductions = None
    bound: dict = {}
    if reduced is not None:

        def cell(*index):
            return bound["cell"](*index)

        def under_agreed(values):
            bound["cell"], bound["face"] = reduced.state(tuple(values))

        reductions = {
            "kinds": [stage.kind for stage in reduced.stages],
            "local": lambda stage, lo, shape, earlier: float(reduced.stages[stage].local(lo, shape, tuple(earlier))),
            "bind": under_agreed,
        }
    prim_cells = None
    if cell is None:
        prim_iterator = _check_first_tuple(problem, prim_iterator)
    else:
        from .cellwise import rows_of_block

        prim_iterator = _checked_on_first_pull(problem, prim_iterator)
        checked = []

        def prim_cells(lo, shape):
            width, rows = rows_of_block(cell, lo, shape)
            if not checked:
                checked.append(True)
                try:
                    _check_row(problem, rows[:width])
                except ValueError as exc:
                    raise ValueError(f"{exc} (the cell at global index {tuple(lo)}, the first this worker owns)") from None
            return width, rows

    # a config that also states its passive scalar cell by cell answers for the concentrations
    # of one tile the same way
    chi_cells = None
    dye_cell = problem.passive_scalar_cell() if cell is not None else None
    if dye_cell is not None:
        from .cellwise import values_of_block

        def chi_cells(lo, shape):
            return values_of_block(dye_cell, lo, shape)

    # a magnetized config that also states its field point by point answers for the faces of
    # one tile the same way
    face = problem.initial_magnetic_face() if cell is not None else None
    if reduced is not None:

        def face(component, *index):
            return bound["face"](component, *index)

    face_points = None
    if face is not None:
        from .cellwise import values_of_points

        def face_points(component, lo, shape):
            return values_of_points(face, component, lo, shape)

    # the python side of the startup timeline; the backend reports the drain, build, and
    # rendezvous on its own line
    # `entered` is the epoch time this call began: against the process start it measures
    # the imports and the problem construction, which come before it
    print(
        f"SIMBI launch startup: worker={worker}/{workers} host={__import__('socket').gethostname()} entered={entered:.3f} "
        f"python={time.monotonic() - clock:.3f}s cpus_visible={os.cpu_count()}",
        file=sys.stderr,
        flush=True,
    )
    backend.launch_worker(
        prim_gen=prim_iterator,
        prim_cells=prim_cells,
        chi_cells=chi_cells,
        face_points=face_points,
        reductions=reductions,
        staggered_bfields=bfield_iterators,
        chi_field=problem.passive_scalar(),
        a=problem.scale_factor,
        adot=problem.scale_factor_derivative,
        cohort_field=problem.tracer_cohort(),
        sim_info=exec_dict,
        launch={
            "worker": int(worker),
            "workers": int(workers),
            "owner": [int(o) for o in owner],
            "cuts": [[int(c) for c in axis] for axis in cuts],
            "rendezvous": str(rendezvous),
            "credential": int(credential) if credential is not None else 0,
            "bind": str(bind),
            "advertise": str(advertise or bind),
            "staging_cells": int(staging_cells),
        },
    )


def _on_first_pull(state: Callable[[], tuple[GasStateGenerator, list[StaggeredBFieldGenerator]]]):
    """the gas iterator and the staggered-field iterators of `state`, which is called once,
    when a consumer pulls its first value from either: a run that reads neither leaves the
    config's whole-grid factory uncalled, and a run that reads both reads one call's
    iterators, so a stochastic config hands the gas and the field one draw"""
    held: list = []

    def once():
        if not held:
            held.append(state())
        return held[0]

    def gas():
        yield from once()[0]

    def fields():
        yield from once()[1]

    return gas(), fields()


def _check_first_tuple(problem: SimbiProblem, it: GasStateGenerator) -> GasStateGenerator:
    """peek the generator's first yielded tuple, validate the contract, and
    return an iterator that replays it: `initial_primitive_state` must return a
    zero-argument callable (or the 4-tuple of them for MHD) whose iterator
    yields per-cell numeric tuples (rho, v.., p) with finite entries and
    positive density (and pressure, when the regime carries energy)."""
    import itertools

    name = type(problem).__name__
    try:
        first = next(it)
    except StopIteration:
        raise ValueError(
            f"{name}.initial_primitive_state: the gas generator yielded nothing — "
            "it must yield one (rho, v.., p) tuple per cell"
        ) from None
    except TypeError as exc:
        raise ValueError(
            f"{name}.initial_primitive_state: expected an ITERATOR of per-cell "
            f"tuples; check that the config returns the generator function itself "
            f"(not gen()) or vice versa at the call boundary: {exc}"
        ) from None
    _check_row(problem, first)
    return itertools.chain([first], it)


def _checked_on_first_pull(problem: SimbiProblem, it: GasStateGenerator) -> GasStateGenerator:
    """the iterator of `_check_first_tuple`, its first tuple pulled and checked when the
    consumer pulls its first row: an iterator left unread evaluates no cell"""
    yield from _check_first_tuple(problem, it)


def _check_row(problem: SimbiProblem, first: Sequence[float]) -> None:
    """require one per-cell row to meet the contract of `initial_primitive_state`: a numeric
    (rho, v.., p) sequence of the regime's width with finite entries and positive density"""
    name = type(problem).__name__
    # where the regime fixes the width exactly, pin it: the reader maps the tuple
    # positionally, so a too-long tuple silently shifts a trailing field (e.g.
    # pressure) into an ignored slot without erroring. regimes whose width is
    # not uniquely determined (isothermal's optional p, relativistic hydro's
    # chart-dependent velocity dof) return None and get a lower-bound check.
    if not hasattr(first, "__len__"):
        raise ValueError(
            f"{name}.initial_primitive_state: each yield must be a (rho, v.., p) "
            f"sequence, got a scalar {first!r}"
        )
    arity_fn = getattr(problem, "expected_primitive_arity", lambda: None)
    expected = arity_fn()
    if expected is not None:
        arity, signature = expected
        if len(first) != arity:
            raise ValueError(
                f"{name}.initial_primitive_state: each yielded tuple must have "
                f"EXACTLY {arity} entries {signature} for a "
                f"{problem.dimensionality}d {problem.regime} run — got "
                f"{len(first)}: {first!r}. mhd always carries the full 3-velocity "
                f"even in 2.5d; pure hydro carries one velocity per spatial "
                f"dimension. a longer tuple silently shifts the trailing field "
                f"(e.g. pressure) into an ignored slot."
            )
    else:
        # velocities are never optional: every regime carries at least one velocity
        # per spatial dimension (curvilinear/relativistic charts may carry more —
        # transverse components — which is why this is a floor).
        # only the trailing pressure is optional, and only for isothermal.
        isothermal = getattr(problem, "isothermal", False)
        ndim = getattr(problem, "dimensionality", 1)
        min_len = 1 + ndim + (0 if isothermal else 1)
        shape = "(rho, v..)" if isothermal else "(rho, v.., p)"
        if len(first) < min_len:
            raise ValueError(
                f"{name}.initial_primitive_state: each yield must be a {shape} "
                f"sequence of >= {min_len} numbers for a {ndim}d run, got {first!r}"
            )
    try:
        vals = [float(v) for v in first]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name}.initial_primitive_state: non-numeric entry in the first "
            f"yielded tuple {first!r}: {exc}"
        ) from None
    import math

    if any(not math.isfinite(v) for v in vals):
        raise ValueError(
            f"{name}.initial_primitive_state: non-finite entry in the first "
            f"yielded tuple {tuple(vals)}"
        )
    if vals[0] <= 0.0:
        raise ValueError(
            f"{name}.initial_primitive_state: the first cell's density is "
            f"{vals[0]} — density must be positive"
        )


def _validate_generator(
    problem: SimbiProblem, num_samples: int = 10
) -> Optional[str]:
    """validate that generator produces correctly-shaped output."""
    try:
        initial_state = problem.initial_primitive_state()

        expected = problem.expected_primitive_arity()

        if _is_mhd_generator(initial_state):
            gas_gen_func, bx_gen, by_gen, bz_gen = initial_state
            gas_iter = gas_gen_func()

            for _ in range(num_samples):
                values = next(gas_iter)
                if not hasattr(values, "__len__"):
                    return f"generator must yield sequences, got {type(values)}"
                if expected is not None and len(values) != expected[0]:
                    return (
                        f"mhd generator must yield exactly {expected[0]} values "
                        f"{expected[1]}, got {len(values)}"
                    )
                if expected is None and len(values) < 4:
                    return f"mhd generator must yield at least 4 values, got {len(values)}"
                try:
                    [float(v) for v in values]
                except (ValueError, TypeError) as e:
                    return f"all values must be numeric: {e}"

            for name, gen_func in [
                ("Bx", bx_gen),
                ("By", by_gen),
                ("Bz", bz_gen),
            ]:
                b_iter = gen_func()
                for _ in range(num_samples):
                    value = next(b_iter)
                    try:
                        float(value)
                    except (ValueError, TypeError):
                        return f"{name} generator must yield numeric values"
        else:
            gas_gen_func: GasStateFunction = initial_state
            gas_iter = gas_gen_func()

            # isothermal carries no mandatory pressure (min rho + dim velocities);
            # an energy regime adds pressure (min rho + dim velocities + p).
            expected_min = problem.dimensionality + (
                1 if getattr(problem, "isothermal", False) else 2
            )
            for _ in range(num_samples):
                values = next(gas_iter)
                if not hasattr(values, "__len__"):
                    return f"generator must yield sequences, got {type(values)}"
                if expected is not None and len(values) != expected[0]:
                    return (
                        f"generator must yield exactly {expected[0]} values "
                        f"{expected[1]}, got {len(values)}"
                    )
                if expected is None and len(values) < expected_min:
                    return f"generator must yield at least {expected_min} values, got {len(values)}"
                try:
                    [float(v) for v in values]
                except (ValueError, TypeError) as e:
                    return f"all values must be numeric: {e}"

        return None

    except StopIteration:
        return f"generator exhausted after {num_samples} samples"
    except Exception as e:
        return f"unexpected error: {e}"
