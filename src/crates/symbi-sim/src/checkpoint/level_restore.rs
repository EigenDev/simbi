// =============================================================================
// level_restore.rs
//
// read one whole level and check or apply its conserved fields, magnetic faces and
// associated state.
//
// usage:
//   load_checkpoint_level(sim, path, level)?;
// =============================================================================

use super::body_restore::restore_bodies;
use super::metadata::{CONSERVED_DENSITIZATION_ATTR, conserved_densitization, read_meta_from};
use super::partitioned_restore::restore_retry_guard;
use super::tracer_restore::{read_continuous_population, read_tracer_population};
use super::validation::finish_check;
use super::{
    Attr, CheckpointMeta, IoError, RestorePass, Result, for_each_cell_axis0, refuse_diagnostic,
};
use crate::state::SimStateGeneric;
use crate::tracers as symbi_sim_tracers;
use std::path::Path;
use symbi_geometry::Metric;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_io::{Hdf5Backend, IoBackend, TreeBuf};
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub fn load_checkpoint_level<
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    Sc: super::FieldScalar,
>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
) -> Result<CheckpointMeta>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    checkpoint_level_pass(sim, path, level_index, RestorePass::Check)?;
    checkpoint_level_pass(sim, path, level_index, RestorePass::Apply)
}

/// every read and check `load_checkpoint_level` performs, with no write to the store
pub fn check_checkpoint_level<
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    Sc: super::FieldScalar,
>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    checkpoint_level_pass(sim, path, level_index, RestorePass::Check).map(|_| ())
}

fn checkpoint_level_pass<
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    Sc: super::FieldScalar,
>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    pass: RestorePass,
) -> Result<CheckpointMeta>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    let tree = Hdf5Backend.read(Path::new(path))?;
    // the conserved group is the restart primary, so its measure must match what this run
    // evolves. a densitized GR-hydro run reading an undensitized file (or the reverse) differs by
    // a per-cell sqrt(-g) and would restart onto a physically different state without any symptom
    // the first step could not explain away.
    let stored = match tree.find_attr(CONSERVED_DENSITIZATION_ATTR) {
        Some(Attr::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let expected = conserved_densitization(&sim.store);
    if stored != expected {
        return Err(IoError::Backend(format!(
            "{path}: the checkpoint stores a {} conserved state but this run evolves a {} one",
            stored.unwrap_or("undensitized"),
            expected.unwrap_or("undensitized"),
        )));
    }
    let metadata_attrs: Vec<(String, Attr)> = tree
        .find_group("metadata")
        .map(|group| {
            group
                .attrs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();
    refuse_diagnostic(path, &metadata_attrs).map_err(IoError::Backend)?;
    let meta = read_meta_from(&tree)?;
    if pass.writes() {
        sim.time = meta.time;
        sim.dt = meta.dt;
        sim.iteration = meta.iteration;
    }
    if let Some(group) = tree.find_group("metadata") {
        restore_retry_guard(&mut sim.store, |name| group.find_attr(name).cloned(), pass)?;
    }

    let level_name = format!("level_{level_index}");
    let level_0 = tree
        .find_group(&level_name)
        .ok_or_else(|| IoError::MissingPath(level_name.clone()))?;
    // the level's own clock, when the file carries one; older files hold the root's clock alone.
    if let Some(a) = level_0.find_attr("time") {
        let time = a.as_f64(&format!("{level_name}/time"))?;
        if pass.writes() {
            sim.time = time;
        }
    }
    if let Some(a) = level_0.find_attr("dt") {
        let dt = a.as_f64(&format!("{level_name}/dt"))?;
        if pass.writes() {
            sim.dt = dt;
        }
    }
    if let Some(a) = level_0.find_attr("iteration") {
        let iteration = a.as_u64(&format!("{level_name}/iteration"))?;
        if pass.writes() {
            sim.iteration = iteration;
        }
    }
    // the isothermal closure's cs^2(x), when the file carries it; older files leave the
    // constructor's uniform value.
    if let Some(cs2) = sim.fields.cs2.as_ref() {
        if level_0.find_dataset("iso_cs2").is_some() {
            restore_field(level_0, "iso_cs2", cs2, cs2.domain(), pass)?;
        }
    }
    let interior = sim.geom.interior.clone();

    // conserved (primary — c2p will derive prims on restart). RegimeSpec-driven.
    let cons = level_0
        .find_group("conserved")
        .ok_or_else(|| IoError::MissingPath("level_0/conserved".into()))?;
    for fs in R::SPEC.fields {
        let n = symbi_io::component_count(fs, DOF);
        for idx in 0..n {
            let name = symbi_io::dataset_name(fs, idx);
            match fs.name {
                "den" => restore_field(
                    cons,
                    &name,
                    &sim.fields.cons.den,
                    sim.fields.cons.den.domain(),
                    pass,
                )?,
                "mom" => restore_field(
                    cons,
                    &name,
                    &sim.fields.cons.mom[idx],
                    sim.fields.cons.mom[idx].domain(),
                    pass,
                )?,
                "nrg" => {
                    if let Some(nrg) = sim.fields.cons.nrg_field() {
                        restore_field(cons, &name, nrg, nrg.domain(), pass)?;
                    }
                }
                "mag" => {
                    if let Some(ref mhd) = sim.fields.mhd {
                        restore_field(cons, &name, &mhd.bcell[idx], mhd.bcell[idx].domain(), pass)?;
                    }
                }
                other => panic!("checkpoint read: unknown conserved field '{other}'"),
            }
        }
    }
    // the passive scalar rides outside the spec iteration (run-level opt-in): a dyed run restores
    // the dye its checkpoint carries, and a file without one is refused, as the partitioned loader
    // refuses it
    if let Some(chi) = sim.fields.cons.chi_field() {
        if cons.find_dataset("chi").is_none() {
            return Err(IoError::Backend(format!(
                "checkpoint '{path}' records no passive scalar (conserved/chi); this run carries one, \
                 which would restart from its initial concentration over the restored gas"
            )));
        }
        restore_field(cons, "chi", chi, chi.domain(), pass)?;
    }

    // primitives (optional). the canonical v2 tree nests visualization fields
    // under partition_0/hydro; accept the former flat location for old files.
    let hydro = level_0
        .find_group("partition_0")
        .and_then(|partition| partition.find_group("hydro"));
    let primitives = hydro
        .and_then(|group| group.find_group("primitives"))
        .or_else(|| level_0.find_group("primitives"));
    if let Some(prim) = primitives {
        for fs in R::SPEC.primitive_fields {
            let n = symbi_io::component_count(fs, DOF);
            for idx in 0..n {
                let name = symbi_io::dataset_name(fs, idx);
                match fs.name {
                    "rho" => restore_field(
                        prim,
                        &name,
                        &sim.fields.prim.rho,
                        sim.fields.prim.rho.domain(),
                        pass,
                    )?,
                    "vel" => restore_field(
                        prim,
                        &name,
                        &sim.fields.prim.vel[idx],
                        sim.fields.prim.vel[idx].domain(),
                        pass,
                    )?,
                    "pre" => {
                        if let Some(pre) = sim.fields.prim.pre_field() {
                            restore_field(prim, &name, pre, pre.domain(), pass)?;
                        }
                    }
                    "bcell" => {
                        if let Some(ref mhd) = sim.fields.mhd {
                            if prim.find_dataset(&name).is_some() {
                                restore_field(
                                    prim,
                                    &name,
                                    &mhd.bcell[idx],
                                    mhd.bcell[idx].domain(),
                                    pass,
                                )?;
                            }
                        }
                    }
                    other => panic!("checkpoint read: unknown primitive field '{other}'"),
                }
            }
        }
        // the passive-scalar concentration, outside the spec iteration like its
        // conserved counterpart.
        if let Some(chi) = sim.fields.prim.chi_field() {
            if prim.find_dataset("chi").is_some() {
                restore_field(prim, "chi", chi, chi.domain(), pass)?;
            }
        }
    }

    // face-centered B (CT truth — restores div(B)=0 exactly)
    if let Some(ref mhd) = sim.fields.mhd {
        let magnetic = hydro
            .and_then(|group| group.find_group("magnetic"))
            .or_else(|| level_0.find_group("magnetic"));
        if let Some(mag) = magnetic {
            let mut all_ok = true;
            for d in 0..D {
                let face_dom = interior.extend(d, 0, 1);
                let name = format!("B{}", d + 1);
                let restored = mag.find_group(&name).map_or_else(
                    || restore_field(mag, &name, &mhd.bface[d], &face_dom, pass),
                    |face| restore_field(face, "data", &mhd.bface[d], &face_dom, pass),
                );
                if restored.is_err() {
                    all_ok = false;
                }
            }
            if all_ok && pass.writes() {
                mhd.bface_initialized
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    // restore per-body kinematic + accretion state over the config-attached
    // collection: without this, a restart resets a moving body's orbit phase
    // and a sink's cumulative accreted mass (the diagnostics.dat ledger would
    // step down at the seam). checkpoints written before the group exists
    // restore fields only — bodies keep their config values.
    // the tracer population: restored whenever the file carries the group —
    // the run continues the previous population (flags, ids, weight intact)
    // regardless of what the fresh-run config would have seeded.
    if let Some(tg) = tree.find_group("tracers") {
        let population = read_tracer_population::<D>(tg)?;
        if !pass.writes() {
            return finish_check(&tree, sim.immersed.as_ref(), sim.geom.coords, meta);
        }
        sim.tracers = Some(population);
        let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
        let layout = symbi_sim_tracers::TransportLayout::single(&sim.geom.interior);
        symbi_sim_tracers::refresh_derived_positions_store(&mut sim.store, &geometry, layout);
    }
    if !pass.writes() {
        return finish_check(&tree, sim.immersed.as_ref(), sim.geom.coords, meta);
    }
    if let Some(group) = tree.find_group("continuous_tracers") {
        sim.continuous_tracers = Some(read_continuous_population::<D, Mem>(group)?);
    }

    if let (Some(bodies_g), Some(im)) = (tree.find_group("bodies"), sim.immersed.as_mut()) {
        restore_bodies::<D>(bodies_g, im)?;
    }

    Ok(meta)
}

fn restore_field<const D: usize, Mem: MemorySpace, Sc: super::FieldScalar>(
    tree: &TreeBuf,
    name: &str,
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    pass: RestorePass,
) -> Result<()> {
    let ds = tree
        .find_dataset(name)
        .ok_or_else(|| IoError::MissingPath(name.into()))?;
    let data = Sc::values(&ds.data).ok_or_else(|| IoError::TypeMismatch {
        path: name.into(),
        expected: Sc::DTYPE.name(),
        actual: ds.data.dtype().name(),
    })?;
    let vol = domain.volume();
    if data.len() != vol {
        return Err(IoError::ShapeMismatch {
            path: name.into(),
            expected: vec![vol],
            actual: vec![data.len()],
        });
    }
    if !pass.writes() {
        return Ok(());
    }
    let mut view = field.view_mut();
    // same axis-0-fastest walk as `extract_field` — written-then-loaded is the identity by
    // construction. a `(0..D).rev()` walk would transpose every D>=2 restart.
    let mut ii = 0usize;
    for_each_cell_axis0(domain, |coord| {
        view.set(coord, data[ii]);
        ii += 1;
    });
    Ok(())
}
