// =============================================================================
// metadata.rs
//
// encode mesh geometry, physics, units and clock in HDF5 metadata and recover the
// restart header.
//
// usage:
//   let metadata = read_checkpoint_meta(path)?;
// =============================================================================

use super::{
    Attr, CheckpointMeta, FIELD_PRECISION_ATTR, FieldScalar, GlobalGrid, IoError, MeshFacts,
    Metadata, PLANE_OPERATOR_ATTR, PhysicsIdentity, Result,
};
use crate::state::{FieldStore, Timestepping};
use std::path::Path;
use symbi_hydro::regime::Regime;
use symbi_io::{DataRef, Dataset, Hdf5Backend, IoBackend, Tree, TreeBuf};
use symbi_xpu::MemorySpace;

/// the homologous mesh-motion factor applied to axis `ax` of a `d`-dimensional
/// grid: cartesian expands every axis, spherical the radius only, cylindrical
/// the in-plane r and axial z slots. shared by the checkpoint writer (which
/// stores physical, scaled bounds) and the restart region check (which must
/// unscale them back to the comoving grid) so the two cannot disagree about
/// which axes a stored bound was scaled by.
pub(super) fn motion_axis_scale(
    geometry: symbi_geometry::Geometry,
    ax: usize,
    d: usize,
    a: f64,
) -> f64 {
    match geometry {
        symbi_geometry::Geometry::Cartesian => a,
        symbi_geometry::Geometry::Spherical => {
            if ax == 0 {
                a
            } else {
                1.0
            }
        }
        symbi_geometry::Geometry::Cylindrical => {
            if ax == 0 || ax == d - 1 {
                a
            } else {
                1.0
            }
        }
    }
}

// =============================================================================
// build_tree — the schema description SimState contributes. one place that
// owns the on-disk layout; the Hdf5Backend (or any other) walks it.
// =============================================================================

pub(super) fn regime_name<R: Regime<Sc, D>, const D: usize, Sc: symbi_carrier::Scalar>(
    r: &R,
) -> &'static str {
    // the checkpoint carries the regime in the configuration vocabulary (newtonian, isothermal,
    // rhd, rmhd, nmhd, imhd), so a restart parses it back into the same enum the run was
    // configured from. `has_energy() == false` marks the isothermal (IsoModel) regimes, which
    // carry no energy equation.
    if r.is_mhd() {
        if r.is_relativistic() {
            "rmhd"
        } else if r.has_energy() {
            "nmhd"
        } else {
            "imhd"
        }
    } else if r.is_relativistic() {
        "rhd"
    } else if r.has_energy() {
        "newtonian"
    } else {
        "isothermal"
    }
}

pub(super) fn coord_name(g: symbi_geometry::Geometry) -> &'static str {
    match g {
        symbi_geometry::Geometry::Cartesian => "cartesian",
        symbi_geometry::Geometry::Spherical => "spherical",
        symbi_geometry::Geometry::Cylindrical => "cylindrical",
    }
}

/// the name a configuration and a checkpoint give the spacetime
pub fn spacetime_name(s: symbi_geometry::Spacetime) -> &'static str {
    match s {
        symbi_geometry::Spacetime::Minkowski => "minkowski",
        symbi_geometry::Spacetime::SchwarzschildKS => "schwarzschild_ks",
        symbi_geometry::Spacetime::KerrKS => "kerr_ks",
    }
}

fn timestepping_name(t: Timestepping) -> &'static str {
    match t {
        Timestepping::Euler => "euler",
        Timestepping::Rk2 => "rk2",
        Timestepping::Rk3 => "rk3",
    }
}

pub(super) fn build_metadata_group<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: FieldScalar,
>(
    identity: &'a PhysicsIdentity,
    store: &'a FieldStore<D, DOF, Mem, Sc>,
    facts: &'a MeshFacts,
    extras: &'a Metadata,
) -> Tree<'a> {
    // builtins. user extras can override any name here — explicit win.
    let mut builtins: Vec<(&str, Attr)> = vec![
        ("gamma", Attr::F64(identity.gamma)),
        // the element type of every field dataset this file holds
        (FIELD_PRECISION_ATTR, Attr::Str(Sc::DTYPE.name().into())),
        ("cfl", Attr::F64(store.cfl)),
        ("time", Attr::F64(store.time)),
        ("dt", Attr::F64(store.dt)),
        ("iteration", Attr::U64(store.iteration as u64)),
        ("dimensions", Attr::U64(D as u64)),
        ("halo_radius", Attr::U64(store.geom.ng as u64)),
        ("scale_factor", Attr::F64(store.motion.a)),
        ("scale_factor_dot", Attr::F64(store.motion.a_dot)),
        ("homologous", Attr::Bool(store.motion.homologous)),
        ("regime", Attr::Str(identity.regime.into())),
        ("is_mhd", Attr::Bool(identity.is_mhd)),
        ("is_relativistic", Attr::Bool(identity.is_relativistic)),
        (
            "timestepping",
            Attr::Str(timestepping_name(store.timestepping).into()),
        ),
        (
            "coord_system",
            Attr::Str(coord_name(identity.geometry).into()),
        ),
        // the background spacetime chart — orthogonal to coord_system. GR readers need
        // this to select the metric (lapse, shift, densitization) when reducing fluxes.
        (
            "spacetime",
            Attr::Str(spacetime_name(store.geom.spacetime).into()),
        ),
    ];
    // the curved-spacetime scalar params (schwarzschild_mass, kerr_spin) ride as
    // named attrs so a reader can reconstruct the metric; empty on a flat background.
    for (name, value) in &store.geom.spacetime_scalars {
        builtins.push((name.as_str(), Attr::F64(*value)));
    }
    // isothermal regimes close with p = cs^2 rho at a constant sound speed
    // and store no pressure dataset; record cs so readers can reconstruct
    // pressure-dependent fields.
    if let Some(cs) = identity.sound_speed {
        builtins.push(("sound_speed", Attr::F64(cs)));
    }
    if let Some(plane) = identity.cyl_plane {
        builtins.push(("cyl_plane", Attr::Str(plane.into())));
    }
    if let Some(operator) = identity.plane_operator {
        builtins.push((PLANE_OPERATOR_ATTR, Attr::Str(operator.into())));
    }
    // the retry guard's thresholds and the consecutive severely reduced root steps, so a resumed
    // run continues the streak instead of restarting it
    builtins.push((
        "retry_max_rejections",
        Attr::U64(store.retry_guard.max_rejections as u64),
    ));
    builtins.push((
        "retry_severe_ratio",
        Attr::F64(store.retry_guard.severe_ratio),
    ));
    builtins.push((
        "retry_sustained_steps",
        Attr::U64(store.retry_guard.sustained_steps as u64),
    ));
    builtins.push(("retry_severe_streak", Attr::U64(store.severe_streak as u64)));
    let mut meta = Tree::new("metadata");
    // explicit user extras win. start with them, then fill in any built-in
    // the user didn't override.
    for (k, v) in extras {
        meta.push_attr(k.to_string(), v.clone());
    }
    for (k, v) in builtins {
        if extras.get(k).is_some() {
            continue;
        }
        meta.push_attr(k.to_string(), v);
    }
    // coarsest-level mesh info (backward compat with single-level readers).
    meta.push_dataset(Dataset::new(
        "resolution",
        vec![D],
        DataRef::U64(&facts.resolution),
    ));
    meta.push_dataset(Dataset::new("dx", vec![D], DataRef::F64(&facts.dx_phys)));
    meta.push_dataset(Dataset::new(
        "x_lo",
        vec![D],
        DataRef::F64(&facts.x_lo_phys),
    ));
    meta
}

/// root attribute naming the measure the stored conserved state carries. absent means the
/// undensitized Valencia state (`D`, `S_i`, `ehat` per unit coordinate volume).
pub(super) const CONSERVED_DENSITIZATION_ATTR: &str = "conserved_densitization";

/// the value written for the free-index-down GR-hydro state
/// `sqrt(-g)[rho u^t, T^t_i, -(T^t_t + rho u^t)]`.
const SQRT_MINUS_G: &str = "sqrt_minus_g";

/// the measure the run's conserved state carries, or `None` when it is undensitized. relativistic
/// hydro on a curved spacetime stores the fully densitized state; every other configuration —
/// flat spacetime, and GR MHD, whose induction and CT seam are still Valencia — does not. the two
/// states differ by a per-cell factor `sqrt(-g)(x)`, so reloading one as the other is silently
/// wrong rather than loud, which is why the file records which it holds.
pub(super) fn conserved_densitization<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: FieldScalar,
>(
    store: &FieldStore<D, DOF, Mem, Sc>,
) -> Option<&'static str> {
    store.conserved_is_densitized().then_some(SQRT_MINUS_G)
}

pub(super) fn reduction_op_tag(op: symbi_ir::emit::ReductionOp) -> String {
    match op {
        symbi_ir::emit::ReductionOp::Add => "add",
        symbi_ir::emit::ReductionOp::Min => "min",
        symbi_ir::emit::ReductionOp::Max => "max",
        symbi_ir::emit::ReductionOp::Mul => {
            unreachable!("a product is refused at census registration")
        }
    }
    .to_string()
}

pub(super) fn read_meta_from(tree: &TreeBuf) -> Result<CheckpointMeta> {
    let m = tree
        .find_group("metadata")
        .ok_or_else(|| IoError::MissingPath("metadata".into()))?;
    Ok(CheckpointMeta {
        time: m
            .find_attr("time")
            .ok_or_else(|| IoError::MissingPath("metadata/time".into()))?
            .as_f64("metadata/time")?,
        dt: m
            .find_attr("dt")
            .ok_or_else(|| IoError::MissingPath("metadata/dt".into()))?
            .as_f64("metadata/dt")?,
        iteration: m
            .find_attr("iteration")
            .ok_or_else(|| IoError::MissingPath("metadata/iteration".into()))?
            .as_u64("metadata/iteration")?,
        gamma: m
            .find_attr("gamma")
            .ok_or_else(|| IoError::MissingPath("metadata/gamma".into()))?
            .as_f64("metadata/gamma")?,
        dimensions: m
            .find_attr("dimensions")
            .ok_or_else(|| IoError::MissingPath("metadata/dimensions".into()))?
            .as_u64("metadata/dimensions")?,
        // strings live as byte-array datasets (on-disk convention)
        regime: read_str_dataset(m, "regime").unwrap_or_else(|_| "unknown".into()),
        coord_system: read_str_dataset(m, "coord_system").unwrap_or_else(|_| "unknown".into()),
    })
}

fn read_str_dataset(tree: &TreeBuf, name: &str) -> Result<String> {
    let ds = tree
        .find_dataset(name)
        .ok_or_else(|| IoError::MissingPath(name.into()))?;
    match &ds.data {
        symbi_io::DataBuf::U8(b) => Ok(String::from_utf8_lossy(b).into_owned()),
        other => Err(IoError::TypeMismatch {
            path: name.into(),
            expected: "u8 (string)",
            actual: match other {
                symbi_io::DataBuf::F64(_) => "f64",
                _ => "?",
            },
        }),
    }
}

pub fn read_checkpoint_meta(path: &str) -> Result<CheckpointMeta> {
    let tree = Hdf5Backend.read(Path::new(path))?;
    read_meta_from(&tree)
}

/// the level's mesh facts for the metadata group: global interior counts, physical widths and
/// lower bounds scaled by the mesh motion, in grid axis order.
pub(super) fn mesh_facts<const D: usize>(
    geometry: symbi_geometry::Geometry,
    a: f64,
    grid: &GlobalGrid<D>,
) -> MeshFacts {
    let scale = |ax: usize| motion_axis_scale(geometry, ax, D, a);
    MeshFacts {
        resolution: grid.cells.iter().map(|&c| c as u64).collect(),
        dx_phys: (0..D).map(|ax| grid.dx[ax] * scale(ax)).collect(),
        x_lo_phys: (0..D).map(|ax| grid.x_lo[ax] * scale(ax)).collect(),
    }
}

/// the physical lower bound of a uniform axis at global interior index `lo_index`.
pub(super) fn facts_x_lo(x_lo: &[f64], dx: f64, lo_index: isize, ax: usize, scale: f64) -> f64 {
    x_lo[ax] * scale + lo_index as f64 * dx * scale
}
