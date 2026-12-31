// =============================================================================
// output.rs
//
// publish the accepted fields and compensated sums at one root clock.
// the caller selects checkpoints and the final accepted interval.
//
// usage:
//   evolve_coupled(tree, end, restart, |sample| { ... })?;
// =============================================================================
use super::super::tiles::{primitives, stencil};
use super::super::{CoupledRk3, NoDepletion, Recording, Sim, Single, march, placement};
use super::{CoupledHierarchy, PredictionCounts, Tree, Workspace, refusal};
use std::ops::ControlFlow;
use std::sync::atomic::Ordering;
use symbi_refinement::refinement::transfer::{cf_ghost_slabs, clip_to_prolongable, prolong_field};
use symbi_sim::checkpoint::{self, Metadata};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{ExecutionSpace, MemorySpace, Result};

pub(super) fn dataset(origin: [isize; 2]) -> String {
    format!("coupled_rk3_carry_v1_{}_{}", origin[0], origin[1])
}

// match the checkpoint's x-fastest order and keep the six components
// adjacent. each tile includes its global origin in the dataset name.
fn cells<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> impl Iterator<Item = [isize; 2]> + '_ {
    let g = &tree.levels[ll].state.geom;
    let [x, y] = &g.interior.spaces;
    (y.lo..y.hi).flat_map(move |jj| {
        (x.lo..x.hi).map(move |ii| [ii + g.index_offset[0], jj + g.index_offset[1]])
    })
}

fn shape<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> [usize; 3] {
    let [nx, ny] = tree.levels[ll].state.geom.interior.shape();
    [ny, nx, 6]
}

pub(super) fn restore<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &mut Tree<Sc, impl ExecutionSpace, Mem>,
    path: &str,
) -> Result<Vec<Vec<Sc>>> {
    if tree.levels.is_empty() {
        return Err(refusal("coupled restart requires a root tile"));
    }
    for level in &tree.levels {
        let m = level
            .state
            .fields
            .mhd
            .as_ref()
            .ok_or_else(|| refusal("coupled restart requires face fields"))?;
        m.bface_initialized.store(false, Ordering::Relaxed);
    }
    let depth = tree
        .restore_from_checkpoint(path)
        .map_err(|e| refusal(&e))?;
    if depth != tree.levels.len() {
        return Err(refusal(
            "coupled restart requires the recorded refinement depth",
        ));
    }
    tree.levels
        .iter()
        .enumerate()
        .map(|(ll, l)| {
            if !l
                .state
                .fields
                .mhd
                .as_ref()
                .unwrap()
                .bface_initialized
                .load(Ordering::Relaxed)
            {
                return Err(refusal(&format!(
                    "{path}: incomplete magnetic faces on level {ll}"
                )));
            }
            let key = format!("level_{ll}/{}", dataset(l.state.geom.index_offset));
            let row = checkpoint::read_step_array::<Sc>(path, &key, &shape(tree, ll))
                .map_err(|e| refusal(&format!("{path}: invalid RK3 carry {key}: {e}")))?;
            if row.iter().any(|v| !v.to_f64().is_finite()) {
                return Err(refusal("nonfinite RK3 carry in checkpoint"));
            }
            Ok(row)
        })
        .collect()
}

pub(super) fn resume_levels<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    work: &mut [Workspace<Mem, Sc>],
    levels: Vec<Vec<Sc>>,
) {
    for (ll, values) in levels.into_iter().enumerate() {
        let w = &mut work[ll];
        for (c, row) in cells(tree, ll).zip(values.chunks_exact(6)) {
            w.carry.set(w.mesh.index(c), row.try_into().unwrap());
        }
    }
}

// the checkpoint spans the allocated grid. the predictor refreshes its
// two-cell stencil. fill the remaining fine padding from the accepted
// parent at the same clock, leaving every stencil value intact.
pub(super) fn fill_padding<Sc: BlockScalar, Mem: MemorySpace>(tree: &Tree<Sc, impl ExecutionSpace, Mem>) {
    let order = tree.prolong_order;
    for pair in tree.levels.windows(2) {
        let coarse = &pair[0].state;
        let fine = &pair[1].state;
        let active = stencil(&fine.geom.interior);
        for slab in cf_ghost_slabs(&fine.geom.allocated, &active, &fine.boundaries) {
            if let Some(region) = clip_to_prolongable(&slab, &coarse.geom.allocated, order) {
                for (src, dst) in primitives(coarse).into_iter().zip(primitives(fine)) {
                    prolong_field(src, src, dst, &region, order, 1.);
                }
            }
        }
        symbi_exec::engine::device_sync::<Mem>();
    }
}

enum Fields<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> {
    Grid(&'a Single<Mem, Sc>),
    Levels(&'a Tree<Sc, S, Mem>, &'a [Workspace<Mem, Sc>]),
}

/// a committed state at entry or after an accepted root interval.
/// the counters span the run since creation or restart.
pub struct CoupledSample<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> {
    pub root: &'a Sim<S, Mem, Sc>,
    pub counts: PredictionCounts,
    fields: Fields<'a, Sc, S, Mem>,
}

impl<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> CoupledSample<'a, Sc, S, Mem> {
    fn grid(root: &'a Sim<S, Mem, Sc>, work: &'a Single<Mem, Sc>) -> Self {
        let counts = match work {
            Single::Host(w) => w.counts,
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(w) => w.counts,
        };
        Self {
            root,
            counts,
            fields: Fields::Grid(work),
        }
    }

    pub(super) fn hierarchy(tree: &'a Tree<Sc, S, Mem>, work: &'a [Workspace<Mem, Sc>]) -> Self {
        Self {
            root: &tree.levels[0].state,
            counts: work[0].counts,
            fields: Fields::Levels(tree, work),
        }
    }

    /// append the six compensation words per cell before the atomic rename.
    pub fn write_checkpoint(&self, path: &str, metadata: &Metadata) -> Result<()> {
        placement(self.root)?;
        symbi_exec::engine::device_sync::<Mem>();
        if let Fields::Levels(tree, _) = self.fields {
            fill_padding(tree);
        }
        self.write_tile(path, metadata)
    }

    pub(super) fn write_tile(&self, path: &str, metadata: &Metadata) -> Result<()> {
        let levels: Vec<_> = match self.fields {
            Fields::Grid(_) => vec![self.root],
            Fields::Levels(tree, _) => tree.levels.iter().map(|l| &l.state).collect(),
        };
        checkpoint::write_hierarchy_checkpoint_with(&levels, path, metadata, |stream| {
            for (ll, state) in levels.iter().enumerate() {
                let name = dataset(state.geom.index_offset);
                let group = format!("level_{ll}");
                let [nx, ny] = state.geom.interior.shape();
                let dims = [ny, nx, 6];
                let data: Vec<Sc> = match self.fields {
                    Fields::Levels(tree, work) => {
                        let w = &work[ll];
                        cells(tree, ll)
                            .flat_map(|c| w.carry[w.mesh.index(c)])
                            .collect()
                    }
                    Fields::Grid(Single::Host(w)) => {
                        (0..nx * ny).flat_map(|ii| w.carry[ii]).collect()
                    }
                    #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
                    Fields::Grid(Single::Device(w)) => w.carry::<Sc>(),
                };
                stream.declare::<Sc>(&group, &name, &dims)?;
                stream.write_slab(&format!("{group}/{name}"), &[0; 3], &dims, &data)?;
            }
            Ok(())
        })
        .map_err(|e| refusal(&format!("{path}: {e}")))
    }
}

/// run one resident grid or a subcycled hierarchy. the observer receives
/// the initial state and one sample per committed interval. a break leaves
/// the hierarchy at that sample. resume from that sample's entire checkpoint.
pub fn evolve_coupled<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    tree: &mut Tree<Sc, S, Mem>,
    stop: f64,
    restart: Option<&str>,
    mut observe: impl FnMut(CoupledSample<'_, Sc, S, Mem>) -> ControlFlow<()>,
) -> Result<()> {
    for level in &tree.levels {
        placement(&level.state)?;
    }
    let carry = restart.map(|path| restore(tree, path)).transpose()?;
    let root = tree
        .levels
        .first()
        .ok_or_else(|| refusal("requires a root grid"))?;
    if !stop.is_finite() || !root.state.time.is_finite() || stop < root.state.time {
        return Err(refusal(
            "requires a finite target at or after the current time",
        ));
    }
    if tree.levels.len() > 1 {
        let mut plan = CoupledHierarchy::subcycled_with_fallback(tree)?;
        if let Some(levels) = carry {
            resume_levels(plan.tree, &mut plan.stages.work, levels);
        }
        let mut publish = |plan: &CoupledHierarchy<'_, Sc, S, Mem>| {
            symbi_exec::engine::device_sync::<Mem>();
            observe(CoupledSample::hierarchy(plan.tree, &plan.stages.work)).is_break()
        };
        if publish(&plan) {
            return Ok(());
        }
        let result = plan.advance(stop, &mut publish);
        symbi_exec::engine::device_sync::<Mem>();
        return result;
    }
    super::validate_method(tree, 0)?;
    if tree.crash.is_some()
        || root.kernels.cfl_number != root.state.cfl
        || root.prim_stencil.is_some()
        || root.face_stencil.is_some()
    {
        return Err(refusal(
            "requires a live periodic root with matching CFL settings",
        ));
    }
    let mut plan = CoupledRk3::new(&mut tree.levels[0].state)?;
    plan.advance_to(plan.state().time)?;
    if let Some(levels) = carry {
        let values = &levels[0];
        match &mut plan.work {
            Single::Host(work) => {
                for (ii, row) in values.chunks_exact(6).enumerate() {
                    work.carry.set(ii, row.try_into().unwrap());
                }
            }
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(work) => work.restore_carry(values),
        }
    }
    if observe(CoupledSample::grid(plan.sim, &plan.work)).is_break() {
        return Ok(());
    }
    let result = march(
        plan.sim,
        &plan.kernels,
        stop,
        1,
        |state, work, event| {
            if event == symbi_sim::driver::Publication::Interval {
                observe(CoupledSample::grid(state, work))
            } else {
                ControlFlow::Continue(())
            }
        },
        None::<Recording<'_, NoDepletion>>,
        &mut plan.work,
    );
    symbi_exec::engine::device_sync::<Mem>();
    result
}
