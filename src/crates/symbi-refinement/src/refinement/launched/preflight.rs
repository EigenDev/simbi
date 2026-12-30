// =============================================================================
// preflight.rs
//
// verify the held levels and their exchange plans before initializing the session.
//
// usage:
//   let refined = prepare(tiles, held, plans, fabric, cfg)?;
// =============================================================================

use super::super::hierarchy::{Hierarchy, RATIO};
use super::correction::refuse_transported_registers;
use super::session::{Held, RefinedConfig, RefinedPlans};
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::plan_exchange::PlanRole;
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{WorkerError, fail, refuse};
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub(super) fn prepare<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    fabric: &mut Fabric<L>,
    cfg: &RefinedConfig,
) -> Result<Vec<usize>, WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let n = tiles.len();
    assert_eq!(n, held.root_ids.len(), "tiles/root ids length mismatch");
    assert_eq!(n, held.fine_ids.len(), "tiles/fine ids length mismatch");
    assert_eq!(plans.root.role(), PlanRole::RootState);
    assert_eq!(plans.seed.role(), PlanRole::RootSeed);
    assert_eq!(plans.fine.role(), PlanRole::Fine);
    if let Some(flux) = plans.flux.as_ref() {
        assert_eq!(flux.role(), PlanRole::FluxContribution);
    }
    if let Some(emf) = plans.emf.as_ref() {
        assert_eq!(emf.role(), PlanRole::EmfContribution);
    }
    if let Some(faces) = plans.faces.as_ref() {
        assert_eq!(faces.role(), PlanRole::InterfaceFace);
    }
    if let Some(corrected) = plans.corrected.as_ref() {
        assert_eq!(corrected.role(), PlanRole::CorrectedFace);
    }
    assert_eq!(
        plans.emf.is_some(),
        plans.faces.is_some(),
        "the EMF contributions and the interface faces travel together"
    );
    if let Some((old, new)) = plans.stencil.as_ref() {
        assert_eq!(
            (old.role(), new.role()),
            (PlanRole::FaceStencil, PlanRole::FaceStencil)
        );
    }
    for (i, nested) in plans.nested.iter().enumerate() {
        let level = (i + 2) as u8;
        assert_eq!(
            (nested.state.role(), nested.seed.role()),
            (PlanRole::Nested { level }, PlanRole::NestedSeed { level })
        );
        if let Some(flux) = nested.flux.as_ref() {
            assert_eq!(flux.role(), PlanRole::NestedFluxContribution { level });
        }
        if let Some((old, new)) = nested.prim_stencil.as_ref() {
            assert_eq!(
                (old.role(), new.role()),
                (
                    PlanRole::NestedPrimStencil { level },
                    PlanRole::NestedPrimStencil { level }
                )
            );
        }
    }
    assert_eq!(
        held.nested.len(),
        plans.nested.len(),
        "one held level per nested plan"
    );
    // the levels of the session: the root, the fine level, and every nested one
    let depth = 2 + plans.nested.len();
    // a nested patch face on a cut of its parent level carries its flux-register units on the level's
    // contribution plan; its edge-field units ride no launched plan
    let unplanned = tiles.iter().any(|h| {
        h.flux_registers
            .iter()
            .enumerate()
            .skip(1)
            .any(|(parent, r)| {
                (r.has_contributing() || r.has_receiving())
                    && plans
                        .nested
                        .get(parent - 1)
                        .is_none_or(|n| n.flux.is_none())
            })
            || h.emf_registers
                .iter()
                .skip(1)
                .flatten()
                .any(|r| r.has_contributing() || r.has_receiving())
    });
    if unplanned {
        return Err(fail(
            fabric,
            WorkerError::Refused("a nested patch face on a cut of its parent level carries register units no launched plan moves".into()),
        ));
    }
    // a nested level reading a parent prim stencil gathers it on its level's plan; the primed point
    // gathers every stencil in one phase, so the session carries them on one level alone: a finer
    // stencil reads its parent's coarse-fine ghosts, which a coarser stencil re-prolongs after it
    let unplanned_stencil = tiles.iter().any(|h| {
        (2..h.levels.len()).any(|level| {
            h.prim_stencil_at(level).is_some() && plans.nested[level - 2].prim_stencil.is_none()
        })
    });
    if unplanned_stencil {
        return Err(fail(
            fabric,
            WorkerError::Refused(
                "a nested tile reads a parent prim stencil the session carries no plan for: its patch face on a cut of \
                 its parent level prolongs past that level's halo"
                    .into(),
            ),
        ));
    }
    // a gas run refluxes the tiles beside a neighbor's patch before the root's bands; a
    // magnetized run applies its units around the corrected-faces exchange after the subcycle
    let gas_reflux_first = plans.emf.is_none()
        && plans.corrected.is_none()
        && tiles.iter().all(|h| h.levels[0].state.fields.mhd.is_none());
    let band_start = plans
        .band_seams
        .iter()
        .any(|b| b.level == 0 && b.start_across_cut);
    if band_start && !gas_reflux_first {
        return Err(fail(
            fabric,
            WorkerError::Refused(
                "a balanced band starting across a cut on a magnetized refined launch".into(),
            ),
        ));
    }

    let base = &cfg.base;
    let stages = base.timestepping.stages();
    let nstages = stages.len();
    let table = plans.root.table();
    if table.stages() as usize != nstages
        || table.substeps() as usize != RATIO
        || table.fine_stages() as usize != nstages
        || table.depth() as usize != depth
    {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!(
                "the session's phase table holds {} root stages, {} substeps of {} stages over {} levels; \
                 this worker runs {nstages} stages with {RATIO} substeps over {depth} levels",
                table.stages(),
                table.substeps(),
                table.fine_stages(),
                table.depth()
            )),
        ));
    }
    for h in tiles.iter() {
        if h.levels.len() > depth {
            return Err(fail(
                fabric,
                WorkerError::Refused(format!(
                    "a hierarchy of {} levels in a session of {depth} levels is outside the launched refinement",
                    h.levels.len()
                )),
            ));
        }
    }
    // the finest-level physics belongs to the session's finest level, whichever levels a tile holds
    for h in tiles.iter_mut() {
        h.set_run_levels(depth);
    }
    let refined: Vec<usize> = (0..n).filter(|&k| tiles[k].levels.len() > 1).collect();
    for (k, h) in tiles.iter().enumerate() {
        assert_eq!(
            h.levels.len() > 1,
            held.fine_ids[k].is_some(),
            "a fine tile id per refined tile"
        );
    }
    // the regime and operator scope, on every level this worker holds
    {
        let root_stores: Vec<&FieldStore<D, DOF, Mem, Sc>> =
            tiles.iter().map(|h| &*h.levels[0].state).collect();
        let root_kernels: Vec<&K> = tiles.iter().map(|h| &h.levels[0].kernels).collect();
        // the relativistic gas and the relativistic magnetized gas carry a curved spacetime on the
        // refined workers
        let curved = matches!(<R as Regime<Sc, D>>::SPEC.name, "rhd" | "rmhd");
        refuse(&root_stores, &root_kernels, curved).map_err(|e| fail(fabric, e))?;
        let fine_stores: Vec<&FieldStore<D, DOF, Mem, Sc>> = refined
            .iter()
            .map(|&k| &*tiles[k].levels[1].state)
            .collect();
        let fine_kernels: Vec<&K> = refined
            .iter()
            .map(|&k| &tiles[k].levels[1].kernels)
            .collect();
        refuse(&fine_stores, &fine_kernels, curved).map_err(|e| fail(fabric, e))?;
        if plans.root.plan().seam.is_some() {
            return Err(fail(
                fabric,
                WorkerError::Refused(
                    "a polar seam with refinement is outside the launched refinement".into(),
                ),
            ));
        }
        refuse_transported_registers(tiles).map_err(|e| fail(fabric, e))?;
        let magnetized = tiles.iter().any(|h| h.levels[0].state.fields.mhd.is_some());
        if magnetized && plans.nested.iter().any(|n| n.stencil.is_none()) {
            return Err(fail(
                fabric,
                WorkerError::Refused(
                    "a magnetized nested level without its parent face stencil is outside the launched refinement: \
                     its face prolongation reads parent faces past a tile's face lattice"
                        .into(),
                ),
            ));
        }
        if magnetized
            && (plans.stencil.is_none()
                || refined.iter().any(|&k| tiles[k].face_stencil().is_none())
                || tiles.iter().any(|h| h.face_entry().is_none()))
        {
            return Err(fail(
                fabric,
                WorkerError::Refused(
                    "a magnetized refined run without the parent face stencil is outside the launched refinement: \
                     the fine face prolongation reads parent faces past a tile's face lattice"
                        .into(),
                ),
            ));
        }
        // a patch face on a cut prolonging past the root halo reads a prim stencil the session gathers
        if tiles.iter().any(|h| h.prim_stencil().is_some()) && plans.prim_stencil.is_none() {
            return Err(fail(
                fabric,
                WorkerError::Refused(
                    "a refined tile reads a parent prim stencil the session carries no plan for: its patch face on a \
                     cut prolongs past the root halo"
                        .into(),
                ),
            ));
        }
        for h in tiles.iter() {
            h.prim_stencil_admission()
                .map_err(|e| fail(fabric, WorkerError::Refused(e)))?;
        }
        let forced = !base.injection.reject_at.is_empty()
            || tiles.iter().any(|h| h.forced_fine_rejection_pending());
        if forced {
            for h in tiles.iter() {
                for level in &h.levels {
                    if !level.kernels.field_rollback_is_complete(&level.state) {
                        return Err(fail(
                            fabric,
                            WorkerError::Refused(
                                "a forced rejection on a kernel set whose snapshot leaves out a grid field is \
                                 outside the distributed first release"
                                    .into(),
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(refined)
}
