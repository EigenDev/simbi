// =============================================================================
// validation.rs
//
// check restart eligibility and level geometry against the requested grid before
// changing the store.
//
// usage:
//   require_restartable(path)?;
// =============================================================================

use super::body_restore::check_bodies;
use super::metadata::{facts_x_lo, motion_axis_scale};
use super::partitioned_restore::attr_of;
use super::tracer_restore::read_continuous_population;
use super::{Attr, CheckpointMeta, GlobalGrid, IoError, Result};
use crate::state::{ImmersedBodies, SimStateGeneric};
use std::path::Path;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_io::TreeBuf;

/// where the edges a checkpoint stores for a census axis part from the registration's, compared
/// bit for bit: the count, or the first edge that differs with both values in round-trip form.
/// `None` when the two lists are the same floats
pub(super) fn edges_apart(stored: &[f64], registered: &[f64]) -> Option<String> {
    if stored.len() != registered.len() {
        return Some(format!(
            "{} stored edges, {} registered",
            stored.len(),
            registered.len()
        ));
    }
    stored
        .iter()
        .zip(registered)
        .position(|(s, r)| s.to_bits() != r.to_bits())
        .map(|k| {
            format!(
                "edge {k}: stored {:?}, registered {:?}",
                stored[k], registered[k]
            )
        })
}

/// how many refinement levels a checkpoint carries.
///
/// a restart may run deeper than the file it resumes from — that is the whole point of a
/// bootstrap ladder, where each rung converges at its own resolution and the next adds one. the
/// levels the file has are loaded; the rest are initialized from their parents. counting them is
/// what tells the two apart, and the count comes from the file rather than from the config so a
/// hand-edited or truncated checkpoint cannot make a level silently start from zeros.
pub fn checkpoint_level_count(path: &str) -> Result<usize> {
    // the level groups are counted from the file's links; no field is read
    let mut n = 0usize;
    while symbi_io::has_link(Path::new(path), &format!("level_{n}"))? {
        n += 1;
    }
    if n == 0 {
        return Err(IoError::MissingPath("level_0".into()));
    }
    Ok(n)
}

/// refuse a checkpoint written as the diagnostic snapshot of a failed step, marked
/// `restartable = false` in its metadata: it holds the state the failure left, which no accepted
/// step produced. every loader's check pass applies it; a restart site states it once through
/// `require_restartable`, which also names an uncertified crash file
pub fn refuse_diagnostic(
    path: &str,
    metadata: &[(String, Attr)],
) -> std::result::Result<(), String> {
    if matches!(attr_of(metadata, "restartable"), Some(Attr::Bool(false))) {
        return Err(format!(
            "checkpoint '{path}' is the diagnostic snapshot of a failed step (restartable = false): \
             it holds the state the failure left, which no accepted step produced. resume from the \
             last step-boundary checkpoint of the run."
        ));
    }
    Ok(())
}

/// the restart site's admission of `path`: a diagnostic snapshot is refused. a crash file that
/// carries no `restartable` attribute predates the mark, so nothing certifies which state it holds
/// (a freeze-limit halt or another step panic wrote its mid-attempt state): it is admitted, as
/// every unmarked file is, with a notice naming it uncertified
pub fn require_restartable(path: &str) -> std::result::Result<(), String> {
    let attrs = symbi_io::read_attrs(Path::new(path), "metadata")
        .map_err(|e| format!("checkpoint '{path}': {e}"))?;
    refuse_diagnostic(path, &attrs)?;
    let crash_file = Path::new(path)
        .file_name()
        .is_some_and(|name| name.to_string_lossy().to_lowercase().contains(".crashed"));
    if crash_file && attr_of(&attrs, "restartable").is_none() {
        eprintln!(
            "warning: checkpoint '{path}' is a crash file written before crash files were marked; \
             nothing certifies that it holds the last accepted state rather than a failed step's \
             mid-attempt state. it is admitted; prefer the last numbered checkpoint of the run."
        );
    }
    Ok(())
}

/// check that a checkpoint's level `level_index` describes the same grid this run built for it.
///
/// a deeper restart only works because level `i` occupies the same region at every depth — true
/// when a config's refinement regions are fixed geometry, false for any schedule that derives them
/// from the level count. in the second case the loaded data would be laid over a different region
/// and produce a field that is smooth, finite and wrong everywhere, with the error appearing as an
/// unexplained profile rather than as a failure.
///
/// so the property is verified rather than assumed: cell counts and physical bounds per axis, from
/// the file's own mesh description.
pub fn verify_checkpoint_level_geometry<
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    Sc: super::FieldScalar,
>(
    sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: symbi_geometry::Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: symbi_xpu::ExecutionSpace,
    Mem: symbi_xpu::MemorySpace,
{
    // the level's mesh group and the metadata attributes alone are read
    let name = format!("level_{level_index}");
    let mesh = symbi_io::read_group(Path::new(path), &format!("{name}/mesh"))
        .map_err(|_| IoError::MissingPath(format!("{name}/mesh")))?;
    let a_checkpoint = match symbi_io::has_link(Path::new(path), "metadata")? {
        true => symbi_io::read_attrs(Path::new(path), "metadata")?
            .into_iter()
            .find_map(|(key, attr)| match attr {
                Attr::F64(v) if key == "scale_factor" => Some(v),
                _ => None,
            }),
        false => None,
    }
    .unwrap_or(1.0);
    verify_level_region(
        &mesh,
        path,
        level_index,
        &GlobalGrid::of_state(&sim.store),
        sim.physics.metric.geometry(),
        a_checkpoint,
    )
}

/// a level's comoving face range on one axis, by the writer's face arithmetic: the coordinate maps
/// when present, the uniform formula otherwise, scaled by `scale` on the expanding axes
pub(super) fn grid_face_range<const D: usize>(
    grid: &GlobalGrid<D>,
    ax: usize,
    scale: f64,
) -> (f64, f64) {
    let lo_index = grid.interior_lo[ax];
    let hi_index = lo_index + grid.cells[ax] as isize;
    match &grid.maps {
        Some(maps) => (
            maps[ax].face(lo_index) * scale,
            maps[ax].face(hi_index) * scale,
        ),
        None => {
            let start = facts_x_lo(&grid.x_lo, grid.dx[ax], lo_index, ax, scale);
            (start, start + grid.dx[ax] * scale * grid.cells[ax] as f64)
        }
    }
}

/// the level a checkpoint stores occupies the grid this run builds for it: the same cells on every
/// axis and the same comoving region (the stored physical faces divided by the checkpoint's own
/// scale factor). every loader applies it, the single grid's and the partitioned one alike
pub(super) fn verify_level_region<const D: usize>(
    mesh: &TreeBuf,
    path: &str,
    level_index: usize,
    grid: &GlobalGrid<D>,
    geometry_kind: symbi_geometry::Geometry,
    a_checkpoint: f64,
) -> Result<()> {
    let name = format!("level_{level_index}");
    let cells = match mesh.find_dataset("global_cells").map(|d| &d.data) {
        Some(symbi_io::DataBuf::U64(v)) => v.clone(),
        _ => return Err(IoError::MissingPath(format!("{name}/mesh/global_cells"))),
    };
    for ax in 0..D {
        let built = grid.cells[ax];
        // `mesh/global_cells` is written in reversed (storage) axis order, matching the reversed
        // dataset shapes so a reader's plot axes are not transposed — see `mesh_cells`
        let stored = *cells.get(D - 1 - ax).unwrap_or(&0) as usize;
        if stored != built || cells.len() != D {
            return Err(IoError::LevelGridMismatch {
                path: path.to_string(),
                level: level_index,
                axis: ax,
                stored,
                built,
            });
        }
    }
    let geometry = mesh
        .find_group("geometry")
        .ok_or_else(|| IoError::MissingPath(format!("{name}/mesh/geometry")))?;
    for ax in 0..D {
        // the geometry groups are named by storage slot, `(0..D).rev().enumerate()` in the writer,
        // so slot `D - 1 - ax` holds axis `ax`
        let slot = D - 1 - ax;
        let dim = geometry
            .find_group(&format!("dim_{slot}"))
            .ok_or_else(|| IoError::MissingPath(format!("{name}/mesh/geometry/dim_{slot}")))?;
        let bound = |key: &str| match dim.find_attr(key) {
            Some(Attr::F64(v)) => Some(*v),
            _ => None,
        };
        let (Some(start), Some(end)) = (bound("start"), bound("end")) else {
            return Err(IoError::MissingPath(format!(
                "{name}/mesh/geometry/dim_{slot}/start|end"
            )));
        };
        let unscale = motion_axis_scale(geometry_kind, ax, D, a_checkpoint);
        let (start, end) = (start / unscale, end / unscale);
        let (lo, hi) = grid_face_range(grid, ax, 1.0);
        // relative to the level's own extent: an absolute tolerance would be meaningless across a
        // ladder whose finest level is orders of magnitude smaller than its root
        let scale = (hi - lo).abs().max(1.0e-300);
        if (start - lo).abs() / scale > 1.0e-9 || (end - hi).abs() / scale > 1.0e-9 {
            return Err(IoError::Backend(format!(
                "{path}: level {level_index} axis {ax} spans [{start:e}, {end:e}] in the checkpoint \
                 (comoving, unscaled by its a = {a_checkpoint}) but [{lo:e}, {hi:e}] in this run. \
                 level {level_index} must occupy the same comoving region at every depth for a \
                 restart to be meaningful."
            )));
        }
    }
    Ok(())
}

/// the reads of a check pass past the fields: the continuous tracer population and the body
/// records parse, onto a copy of the bodies where the store carries them
pub(super) fn finish_check<const D: usize>(
    tree: &TreeBuf,
    immersed: Option<&ImmersedBodies<D>>,
    chart: symbi_geometry::Geometry,
    meta: CheckpointMeta,
) -> Result<CheckpointMeta> {
    if let Some(group) = tree.find_group("continuous_tracers") {
        read_continuous_population::<D, symbi_xpu::HostMemory>(group)?;
    }
    if let (Some(bodies_g), Some(im)) = (tree.find_group("bodies"), immersed) {
        check_bodies::<D>(bodies_g, im, chart)?;
    }
    Ok(meta)
}
