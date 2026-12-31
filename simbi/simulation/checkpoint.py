# =============================================================================
# checkpoint.py
#
# checkpoint loading and config merging for simbi simulations.
# the actual state data is loaded by the rust backend - python just handles metadata
# and config merging with checkpoint_safe field validation. the merge reads the file's
# metadata group and the base level's mesh group; every field dataset stays on disk.
#
# usage:
#   problem = SodProblem(end_time=10.0)  # user wants to extend runtime
#   merged = merge_with_checkpoint(problem, Path("data/checkpoint.h5"))
# =============================================================================
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from simbi.reader.io import read_mesh_geometry, read_metadata
from simbi.types.input import (
    BoundaryCondition,
    CellSpacing,
    CoordSystem,
    CtMethod,
    Eos,
    Limiter,
    Metadata,
    Reconstruction,
    Regime,
    Solver,
    TimeStepping,
    normalize_regime,
)

if TYPE_CHECKING:
    from .problem import SimbiProblem


def load_checkpoint_metadata(
    checkpoint_path: Path,
) -> tuple[Metadata, tuple[int, ...]]:
    """
    load metadata from checkpoint file.

    returns:
        tuple of (metadata, mesh_shape)
    """
    import h5py

    with h5py.File(checkpoint_path, "r") as f:
        version = f.attrs.get("format_version", "unknown")
        version = version.decode("utf-8") if isinstance(version, bytes) else str(version)
        if not version.startswith("2"):
            raise RuntimeError(f"checkpoint '{checkpoint_path}': unsupported format version {version}; only v2.0 is supported")
        if "metadata" not in f or "level_0" not in f or "mesh" not in f["level_0"]:
            raise RuntimeError(f"checkpoint '{checkpoint_path}' holds no metadata group or no mesh of its base level")
        metadata = read_metadata(f["metadata"]).unwrap()
        # the cells of the base level in storage order, read from its mesh group
        mesh_shape = read_mesh_geometry(f["level_0"]["mesh"], f["level_0"]).unwrap().shape
    return metadata, mesh_shape


def metadata_to_config_dict(
    metadata: Metadata, mesh_shape: tuple[int, ...]
) -> dict[str, Any]:
    """
    convert checkpoint metadata to config dictionary format.

    these are the fields that define the physics state and must be
    preserved from checkpoint.

    args:
        metadata: checkpoint metadata
        mesh_shape: mesh shape from data.mesh.shape (includes ghost zones)
    """
    # mesh_shape is in storage order (x_n, ..., x2, x1) — reversed, matching the bounds/spacing
    # `[::-1]` the parser applies. un-reverse to the forward (x1, x2, x3) the config expects, and pad
    # a lower-dimensional run (2D / 2.5D) up to the 3-tuple resolution field with trailing 1s.
    resolution = tuple(int(n) for n in reversed(tuple(mesh_shape)))
    resolution = resolution + (1,) * (3 - len(resolution))

    # a checkpoint may carry a legacy regime slug (srhd, srmhd); map it to the current name so the
    # run restarts cleanly.
    regime_str = normalize_regime(str(metadata.regime))

    config = {
        "resolution": resolution,
        "start_time": float(metadata.time),
        "adiabatic_index": float(metadata.gamma),
        "coord_system": CoordSystem(metadata.coord_system),
        "regime": Regime(regime_str),
        "solver": Solver(metadata.solver),
        "reconstruction": Reconstruction(metadata.reconstruction),
        # the backend records first-order time stepping as "euler", the name its parser reads as rk1
        "timestepping": TimeStepping("rk1" if str(metadata.timestepping) == "euler" else str(metadata.timestepping)),
        "cfl_number": float(metadata.cfl),
        "checkpoint_index": int(metadata.checkpoint_index),
    }

    # the backend stores the kernel spelling of the limiter choice: plm_theta < 0
    # means van leer (the model field itself is constrained to (0, 2], so the raw
    # -1 must map back to the limiter selection).
    if float(metadata.plm_theta) < 0.0:
        config["limiter"] = Limiter.VAN_LEER
    else:
        config["limiter"] = Limiter.MINMOD
        config["plm_theta"] = float(metadata.plm_theta)

    # the ppm flatten dials shape every face of a ppm run, so a resume continues the recorded
    # pair. they are recorded on every checkpoint new enough to carry them and act under ppm
    # alone, where the dials of any other scheme sit at the configuration's inert defaults.
    if str(metadata.reconstruction) == Reconstruction.PPM.value:
        for dial in ("ppm_flatten_onset", "ppm_flatten_full"):
            recorded = getattr(metadata, dial, None)
            if recorded is not None:
                config[dial] = float(recorded)

    config.update({
        "checkpoint_interval": float(metadata.checkpoint_interval),
        "x1_spacing": CellSpacing(metadata.x1_spacing),
        "x1_spacing_ratio": float(getattr(metadata, "x1_spacing_ratio", 1.0)),
        "x2_spacing": CellSpacing(metadata.x2_spacing),
        "x2_spacing_ratio": float(getattr(metadata, "x2_spacing_ratio", 1.0)),
        "x3_spacing": CellSpacing(metadata.x3_spacing),
        "x3_spacing_ratio": float(getattr(metadata, "x3_spacing_ratio", 1.0)),
        # the recorded names; a restart resolves them against the configuration's own
        # specifications, since a gradient or robin face is recorded by kind alone
        "boundary_conditions": [str(b) for b in metadata.boundary_conditions],
        "cyl_plane": str(getattr(metadata, "cyl_plane", "") or ""),
    })

    # amr fields if present
    if metadata.level_dts:
        config["refinement_level_dts"] = list(metadata.level_dts)
    if metadata.level_substeps:
        config["refinement_level_substeps"] = list(metadata.level_substeps)
    # the closure the run was written with. only recorded on checkpoints new enough to
    # carry the attribute — an empty slug means "not recorded", and the restart then keeps
    # whatever closure the config declares (asserting "ideal" would silently swap the
    # equations of state on an older synge run).
    recorded_eos = str(getattr(metadata, "eos", "") or "")
    if recorded_eos:
        config["eos"] = Eos(recorded_eos)

    # the reconstruction-balance flag and the low-mach ramp threshold are scheme
    # parameters, not fields: a resumed run silently changing either integrates
    # different numerics on the same series. only recorded on checkpoints new
    # enough to carry the attributes.
    recorded_wb = getattr(metadata, "wb_reconstruction", None)
    if recorded_wb is not None:
        config["wb_reconstruction"] = recorded_wb

    # the edge EMF of a magnetized run, recorded on checkpoints new enough to carry it; the
    # file's faces continue under the scheme that evolved them
    config["coupled_rk3"] = bool(getattr(metadata, "coupled_rk3", False))
    recorded_ct = str(getattr(metadata, "ct_method", "") or "")
    if recorded_ct:
        config["ct_method"] = CtMethod(recorded_ct)

    if metadata.subcycling_mode and metadata.subcycling_mode != "none":
        from simbi.types import SubCycleMode

        config["refinement_subcycling_mode"] = SubCycleMode(
            metadata.subcycling_mode
        )

    return config


def _without_trailing_units(seq: Any) -> tuple:
    """`seq` with its trailing entries equal to one removed, one entry kept at least."""
    items = list(seq)
    while len(items) > 1 and items[-1] == 1:
        items.pop()
    return tuple(items)


def _values_agree(a: Any, b: Any) -> bool:
    """order- and container-insensitive equality for the restart conflict check:
    a CLI tuple must match a checkpoint list, an enum its value string, a numpy
    scalar its python twin. false only for a REAL disagreement."""
    av = getattr(a, "value", a)
    bv = getattr(b, "value", b)
    if isinstance(av, (list, tuple)) and isinstance(bv, (list, tuple)):
        # a grid shape spelled at its own dimension and the checkpoint's three-axis form
        # name the same grid: trailing unit axes carry no information.
        av, bv = _without_trailing_units(av), _without_trailing_units(bv)
        return len(av) == len(bv) and all(_values_agree(x, y) for x, y in zip(av, bv))
    if isinstance(av, float) or isinstance(bv, float):
        try:
            return float(av) == float(bv)
        except (TypeError, ValueError):
            return False
    return av == bv


def _assert_same_equilibrium_target(
    problem: SimbiProblem, metadata: Metadata
) -> None:
    """refuse a restart whose declared stationary target differs from the one the checkpoint
    was written with.

    the target is not a field, so it leaves no trace in the file's data and a changed one is
    invisible: the resumed run integrates different equations — a different imbalance is
    subtracted at every stage, and a different state is held exactly — while every plot looks
    the way it should. the ordinary immutable-field merge cannot catch this because the target
    is a computed expression graph rather than a model field.

    the comparison is structural, on the parsed payloads, so whitespace or key ordering from
    two different json writers does not read as a physics change.
    """
    import json

    from .problem import ConfigError

    # scheme-change guard. the acoustic-speed ramp family was retired on 2026-08-17: it
    # scaled the signal speeds, which damps the pressure jump along with the velocity jump,
    # so a stagnant stratified column lost the dissipation holding its hydrostatic residual
    # down and the residual grew with resolution. a series recorded under one of those names
    # cannot be continued under hllc_plus, which rescales the velocity jumps instead --
    # different numerics, and nothing downstream could tell.
    recorded_solver = str(getattr(metadata, "solver", "") or "")
    if recorded_solver.replace("-", "_") in ("hllc_lm", "hllc_acoustic"):
        raise ConfigError(
            f"this checkpoint was written by the retired '{recorded_solver}' scheme, which "
            "scaled the acoustic signal speeds. continuing the series under hllc_plus would "
            "silently change the numerics mid-run. start a fresh series, or pin the "
            "pre-2026-08-17 binary to continue this one."
        )

    declared = getattr(problem, "equilibrium_expressions", {}) or {}
    recorded_raw = getattr(metadata, "equilibrium_target", "") or ""
    try:
        recorded = json.loads(recorded_raw) if recorded_raw else {}
    except json.JSONDecodeError:
        recorded = {"unparsable": recorded_raw}

    if declared == recorded:
        return

    if recorded and not declared:
        raise ConfigError(
            "this checkpoint was written with a declared stationary target and the config "
            "now declares none. the run it resumes subtracted that target's imbalance at "
            "every stage; continuing without it integrates different equations. restore the "
            "`equilibrium_expressions` the run started with, or start a fresh run."
        )
    if declared and not recorded:
        raise ConfigError(
            "the config declares a stationary target but this checkpoint was written "
            "without one. adding a target mid-run changes the equations being integrated. "
            "start a fresh run to introduce it."
        )
    raise ConfigError(
        "the declared stationary target differs from the one this checkpoint was written "
        "with. the target sets which state the scheme holds exactly and which imbalance it "
        "subtracts every stage, so resuming against a different one silently integrates "
        "different equations. restore the original target, or start a fresh run."
    )


CYLINDRICAL_FAMILY = frozenset(
    {CoordSystem.CYLINDRICAL, CoordSystem.PLANAR_CYLINDRICAL, CoordSystem.AXIS_CYLINDRICAL}
)


def chart_on_restart(recorded: CoordSystem | str, plane: str, declared: CoordSystem) -> CoordSystem:
    """the chart a restart runs on. a checkpoint records the chart family and, for a
    two-dimensional cylindrical grid, its plane ("rz" for the axisymmetric plane, "rphi"
    for the disk). the configuration's cylindrical variant is kept when it names the
    recorded plane, or when the checkpoint predates the plane attribute, since the family
    alone reads the same for the disk and for the axisymmetric plane; a recorded plane
    the configuration contradicts selects the variant of that plane."""
    recorded_chart = CoordSystem(recorded)
    if recorded_chart != CoordSystem.CYLINDRICAL or declared not in CYLINDRICAL_FAMILY:
        return recorded_chart
    declared_plane = "rphi" if declared == CoordSystem.PLANAR_CYLINDRICAL else "rz"
    if plane in ("", declared_plane):
        return declared
    return CoordSystem.PLANAR_CYLINDRICAL if plane == "rphi" else CoordSystem.CYLINDRICAL


def boundaries_on_restart(recorded: Sequence[str], declared: Any) -> list[Any]:
    """the boundary condition of every face on a restart: the vocabulary member for a
    recorded name the vocabulary knows, and the configuration's own specification for a
    face the checkpoint records by kind alone (a gradient "neumann" wall, a "robin" wall),
    since the file carries the kind and the configuration carries the coefficients. a
    recorded kind the configuration's face contradicts is refused."""
    from .problem import ConfigError
    from .runner import _process_boundary_conditions

    faces = _process_boundary_conditions(declared, max(len(recorded) // 2, 1))
    known = {member.value for member in BoundaryCondition}
    resolved = []
    for index, name in enumerate(recorded):
        if name in known:
            resolved.append(BoundaryCondition(name))
            continue
        face = faces[index] if index < len(faces) else None
        if getattr(face, "value", None) != name:
            raise ConfigError(
                f"face {index}: the checkpoint records a '{name}' boundary but the "
                f"configuration declares {face!r}; a restart takes the coefficients of a "
                f"gradient or robin wall from the configuration, so declare the same kind "
                f"there or start a fresh run (no --checkpoint)."
            )
        resolved.append(face)
    return resolved


def recorded_physics_identity(checkpoint_path: Path) -> dict[str, Any]:
    """the physics a checkpoint records as metadata attributes and its run cannot change: the
    background spacetime with its mass and spin, and the isothermal sound speed. only the
    attributes the file carries are returned, so a file written before one existed keeps the
    configuration's value."""
    import h5py

    from simbi.types import Spacetime

    recorded: dict[str, Any] = {}
    with h5py.File(checkpoint_path, "r") as f:
        if "metadata" not in f:
            return recorded
        attrs = f["metadata"].attrs
        if "spacetime" in attrs:
            value = attrs["spacetime"]
            recorded["spacetime"] = Spacetime(value.decode() if isinstance(value, bytes) else str(value))
        for name in ("schwarzschild_mass", "kerr_spin", "sound_speed"):
            if name in attrs:
                recorded[name] = float(attrs[name])
    return recorded


def recorded_receipts(checkpoint_path: Path) -> bool | None:
    """whether the run that wrote a checkpoint asked for its conservation receipts: the choice
    the file records, or for a file written before the choice was recorded, whether it carries
    the receipts' totals. None for a file that says nothing of its receipts."""
    import h5py

    with h5py.File(checkpoint_path, "r") as f:
        attrs = f["metadata"].attrs if "metadata" in f else {}
        text = lambda name: attrs[name].decode() if isinstance(attrs[name], bytes) else str(attrs[name])
        if "conservation_receipts_requested" in attrs:
            return text("conservation_receipts_requested") == "on"
        if "conservation_ledger" in attrs:
            return True
        if "conservation_receipts" in attrs:
            return False
    return None


def verify_tracer_population(problem: SimbiProblem, checkpoint_path: Path) -> None:
    """a resumed run carries the tracer population its checkpoint records, of the same kind: a
    discrete population, a continuous (ito) one, or none. a run that adds, drops or changes the
    kind of a population is refused, since no driver can continue a population the file lacks."""
    import h5py

    from .problem import ConfigError
    from simbi.types import TracerScheme

    with h5py.File(checkpoint_path, "r") as f:
        recorded = "discrete" if "tracers" in f else "continuous" if "continuous_tracers" in f else "none"
    if problem.n_tracers == 0:
        configured = "none"
    else:
        configured = "discrete" if problem.tracer_scheme == TracerScheme.DISCRETE else "continuous"
    if recorded != configured:
        raise ConfigError(
            f"the checkpoint {checkpoint_path} records {'no' if recorded == 'none' else 'a ' + recorded} "
            f"tracer population; this run configures {'none' if configured == 'none' else 'a ' + configured + ' one'}. "
            "a resumed run continues the population its checkpoint carries"
        )


def merge_with_checkpoint(
    problem: SimbiProblem,
    checkpoint_path: Path,
) -> SimbiProblem:
    """
    merge user problem config with checkpoint metadata.

    - checkpoint_safe=True fields: user value is kept
    - checkpoint_safe=False fields: checkpoint value is used

    raises ConfigError if the user EXPLICITLY passed a flag for an immutable
    field with a value that disagrees with the checkpoint (a class default that
    differs is not an override — the checkpoint wins silently).

    args:
        problem: user-provided problem configuration
        checkpoint_path: path to checkpoint file

    returns:
        new problem instance with merged configuration
    """
    metadata, mesh_shape = load_checkpoint_metadata(checkpoint_path)
    checkpoint_config = metadata_to_config_dict(metadata, mesh_shape)
    checkpoint_config.update(recorded_physics_identity(checkpoint_path))
    verify_tracer_population(problem, checkpoint_path)
    checkpoint_config["coord_system"] = chart_on_restart(
        checkpoint_config["coord_system"], checkpoint_config.pop("cyl_plane"), problem.coord_system
    )
    checkpoint_config["boundary_conditions"] = boundaries_on_restart(
        checkpoint_config["boundary_conditions"], problem.boundary_conditions
    )

    # get field classifications
    immutable_fields = problem.get_checkpoint_immutable_fields()
    safe_fields = problem.get_checkpoint_safe_fields()

    # build merged config
    merged_data: dict[str, Any] = {}

    def normalize_value(val):
        """normalize value for pydantic validation."""
        if isinstance(val, Path):
            return str(val)
        elif hasattr(val, "value"):  # enum
            return val
        elif hasattr(val, "dtype"):  # numpy scalar
            return val.item()
        return val

    def coerce_to_field_type(value, field_info):
        """
        coerce checkpoint value to match field's expected type.
        uses pydantic validation to try each union member.
        """
        from pydantic import TypeAdapter, ValidationError

        annotation = field_info.annotation
        args = get_args(annotation)

        # the value as recorded, then with trailing unit axes dropped one at a time: a
        # lower-dimensional run's shape is recorded padded to three axes, and the padding
        # carries no information.
        candidates = [value]
        if isinstance(value, (list, tuple)) and len(value) > 1:
            trimmed = list(value)
            while len(trimmed) > 1 and trimmed[-1] == 1:
                trimmed.pop()
                candidates.append(tuple(trimmed))
        for candidate in candidates:
            try:
                return TypeAdapter(annotation).validate_python(candidate)
            except (ValidationError, TypeError):
                continue

        # filter out NoneType from optional fields
        union_members = [a for a in args if a is not type(None)] if args else []

        if len(union_members) > 1:
            # union type - try each member with pydantic validation
            for member_type in union_members:
                try:
                    adapter = TypeAdapter(member_type)
                    return adapter.validate_python(value)
                except (ValidationError, TypeError):
                    continue

            # failed - if single-element sequence, try unwrapping
            if isinstance(value, (list, tuple)) and len(value) == 1:
                for member_type in union_members:
                    try:
                        adapter = TypeAdapter(member_type)
                        return adapter.validate_python(value[0])
                    except (ValidationError, TypeError):
                        continue

            return value

        # not a union - try direct validation
        try:
            adapter = TypeAdapter(annotation)
            return adapter.validate_python(value)
        except (ValidationError, TypeError):
            if (
                isinstance(value, (list, tuple))
                and len(value) > 1
                and all(v == 1 for v in value[1:])
            ):
                try:
                    adapter = TypeAdapter(annotation)
                    return adapter.validate_python(value[0])
                except (ValidationError, TypeError):
                    pass
            # validation failed - try unwrapping sequences
            if isinstance(value, (list, tuple)):
                # if all elements are identical, extract first
                if len(value) > 0 and all(v == value[0] for v in value):
                    try:
                        adapter = TypeAdapter(annotation)
                        return adapter.validate_python(value[0])
                    except (ValidationError, TypeError):
                        pass
                # single-element sequence
                elif len(value) == 1:
                    try:
                        adapter = TypeAdapter(annotation)
                        return adapter.validate_python(value[0])
                    except (ValidationError, TypeError):
                        pass
            return value

    # the flags the user explicitly chose: from_cli records the argv-provided
    # dests; a directly-constructed problem carries the same fact in
    # model_fields_set. a class default that merely differs from the checkpoint
    # is not an override — the checkpoint wins silently.
    cli_explicit = getattr(problem, "_cli_explicit", None)
    explicit = cli_explicit if cli_explicit is not None else problem.model_fields_set

    for field_name, field_info in type(problem).model_fields.items():
        user_value = normalize_value(getattr(problem, field_name))

        if field_name in checkpoint_config:
            checkpoint_value = checkpoint_config[field_name]

            if field_name in immutable_fields:
                # must use checkpoint value, but coerce to field's expected type
                coerced = coerce_to_field_type(checkpoint_value, field_info)
                # an explicit user demand for a different value on an immutable
                # field cannot be honored — refuse loudly; silently running the
                # checkpoint's setting under the user's flag would hide the conflict.
                # the checkpoint stores one condition per face. expand the
                # run's shorthand with the same rule used to seed the grid.
                compared = user_value
                if field_name == "boundary_conditions":
                    from .runner import _process_boundary_conditions

                    compared = _process_boundary_conditions(user_value, max(len(checkpoint_value) // 2, 1))
                agrees = _values_agree(compared, coerced)
                if field_name in explicit and not agrees:
                    from .problem import ConfigError

                    raise ConfigError(
                        f"'{field_name}' cannot be changed on restart: the checkpoint "
                        f"was written with {coerced!r} but the command line asks for "
                        f"{user_value!r}. drop the flag to continue the run as "
                        f"recorded, or start a fresh run (no --checkpoint) to change it."
                    )
                # a sequence the user spells at its own length that names the checkpoint's value (a
                # grid shape without the trailing unit axes of the three-axis form) keeps the user's
                # spelling: the problem reads its rank from that length
                same_value_own_spelling = isinstance(user_value, (list, tuple)) and agrees
                merged_data[field_name] = user_value if same_value_own_spelling else coerced
            else:
                # user can override
                merged_data[field_name] = user_value
        else:
            # field not in checkpoint, use user value
            merged_data[field_name] = user_value

    # the receipts continue as the checkpoint's run chose them where this run states no choice
    # of its own; a run that states one books from its restart on, or stops booking there
    if "conservation_receipts" in merged_data and "conservation_receipts" not in explicit:
        recorded = recorded_receipts(checkpoint_path)
        if recorded is not None:
            merged_data["conservation_receipts"] = recorded

    # the closure is not a knob a restart may drift on: the state in the file was integrated
    # under one equation of state, and continuing it under another is a different physics
    # problem wearing the same file name. unlike every other immutable field this refuses even
    # when the config merely defaults to the other closure — a config edited between the
    # original run and the restart (gamma-law -> synge, say) carries no explicit flag to catch,
    # and the silent checkpoint-wins rule would resume the old equations under a source file
    # that reads as the new ones.
    recorded_closure = checkpoint_config.get("eos")
    if recorded_closure is not None and recorded_closure != problem.eos:
        from .problem import ConfigError

        # the repair is a config edit, not a flag: `--eos` alone flips the closure without
        # the adiabatic_index that has to appear (ideal) or disappear (synge) alongside it,
        # so the model validator refuses the problem before the merge is ever reached.
        if recorded_closure == Eos.SYNGE:
            repair = "set `eos = Eos.SYNGE` in the config and drop its adiabatic_index"
        else:
            gamma = checkpoint_config.get("adiabatic_index")
            repair = (
                f"set `eos = Eos.IDEAL` and `adiabatic_index = {gamma!r}` in the config"
            )
        raise ConfigError(
            f"the closure cannot change on restart: the checkpoint was integrated with "
            f"eos = '{recorded_closure.value}' but this config declares "
            f"'{problem.eos.value}'. resuming would continue the file's state under "
            f"different equations of state. to continue the run as recorded, {repair}; "
            f"to use the new closure, start a fresh run (no --checkpoint)."
        )

    # the synge (taub-mathews) closure declares no adiabatic index: the model validator
    # refuses a user-supplied one and then writes the inert placeholder 5/3 itself, purely
    # so the plumbing has a float to carry. the backend records that placeholder as the
    # checkpoint's `gamma`, so the merge above hands it straight back to the constructor —
    # where it reads as a declared index and the validator kills the restart. drop it and
    # let the closure re-supply its own placeholder. a gamma-law restart is untouched:
    # its checkpoint gamma is real physics and stays immutable.
    if merged_data.get("eos") == Eos.SYNGE:
        merged_data.pop("adiabatic_index", None)

    _assert_same_equilibrium_target(problem, metadata)

    # resume at the checkpoint's physical time. start_time is the
    # sim clock (sim.time): a restart must continue from where the checkpoint left off, regardless
    # of what the config (or its validators) set start_time to. the log-checkpoint anchor is a
    # separate field (checkpoint_log_anchor) so the cadence stays fixed across the restart.
    if "start_time" in checkpoint_config:
        merged_data["start_time"] = checkpoint_config["start_time"]

    # the checkpoint index is resume state: the next dump must continue the
    # monotonic numbering from where the run stopped (chkpt.030 -> chkpt.031), so force it from the
    # checkpoint like start_time. it is checkpoint_safe (serializable, user-visible), so the generic
    # field merge would otherwise reset it to the config default 0 and re-number every restart from
    # zero — silently overwriting the earlier checkpoints on disk.
    if "checkpoint_index" in checkpoint_config:
        merged_data["checkpoint_index"] = checkpoint_config["checkpoint_index"]

    # special handling for end_time: allow extending
    if "end_time" in safe_fields:
        user_end = getattr(problem, "end_time")
        checkpoint_start = checkpoint_config.get("start_time", 0.0)
        merged_data["end_time"] = max(user_end, checkpoint_start)

    # normalize types for pydantic validation
    # convert all Path objects to strings
    for key, value in merged_data.items():
        if isinstance(value, Path):
            merged_data[key] = str(value)

    # convert numpy integers to python ints
    for key, value in merged_data.items():
        if hasattr(value, "dtype"):  # numpy scalar
            merged_data[key] = value.item()
        elif isinstance(value, (list, tuple)):
            # check if list contains numpy types
            if value and hasattr(value[0], "dtype"):
                merged_data[key] = [
                    v.item() if hasattr(v, "dtype") else v for v in value
                ]

    # create new instance with merged config
    return type(problem)(**merged_data)
