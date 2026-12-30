// =============================================================================
// construction.rs
//
// construct a root hierarchy and attach refinement regions in global index space.
//
// usage:
//   let hierarchy = Hierarchy::single(sim, kernels);
// =============================================================================

use super::super::transfer::ProlongOrder;
use super::{CutFaces, Hierarchy, LevelData, RefinementRegion};
use symbi_algebra::Domain;
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::decomp::{flatten, unflatten};
use symbi_sim::state::SimStateGeneric;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// a 1-level hierarchy: the degenerate case, which reproduces evolve()
    /// bit-for-bit.
    pub fn single(state: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>, kernels: K) -> Self {
        let tracer_root_global_cells =
            std::array::from_fn(|aa| state.geom.interior.spaces[aa].size());
        Hierarchy {
            levels: vec![LevelData {
                next_clock: (0.0, 0),
                state,
                kernels,
                prim_old: None,
                prim_lerp: None,
                prolong_sweep: std::sync::OnceLock::new(),
                band_departure: std::sync::OnceLock::new(),
                band_anchor: std::sync::OnceLock::new(),
                band_reference: std::sync::OnceLock::new(),
                band_entry_pressure: std::sync::OnceLock::new(),
                face_metric: std::sync::OnceLock::new(),
                bcell_old: None,
                bface_old: None,
                attempt_entry: None,
                cut_sides: [[false; 2]; NDIM],
                real_on_cut: [[false; 2]; NDIM],
                patch_interior: None,
                face_stencil: None,
                prim_stencil: None,
                coverage: None,
                flux_eq: None,
                residual_eq: None,
                cons_eq: None,
                prim_eq: None,
            }],
            injection_ledger: std::collections::BTreeMap::new(),
            continuous_injection: std::collections::BTreeMap::new(),
            continuous_accretion: std::collections::BTreeMap::new(),
            prolong_order: ProlongOrder::Plm,
            drain_suppressed: false,
            run_levels: None,
            flux_registers: Vec::new(),
            emf_registers: Vec::new(),
            tracer_interfaces: Vec::new(),
            tracer_interface_ledgers: Vec::new(),
            tracer_root_global_cells,
            tracer_root_offset: [0; NDIM],
            root_wraps: [false; NDIM],
            fine_wraps: [false; NDIM],
            nested_wraps: Vec::new(),
            crash: None,
            equilibrium_mask_radius: None,
            prev_dt_cfl: 0.0,
            forced_fine_rejection: None,
            forced_dt_cap: None,
            forced_level_rejection: None,
            face_entry: None,
            prim_entry: Vec::new(),
            level_face_entry: Vec::new(),
            priming: false,
            closure_prescribed: false,
            blend_across_tiles: false,
            pending_interface: None,
            continuous_domain: None,
            balance_aware_transfer: None,
        }
    }

    /// build a statically nested hierarchy: region k refines level k at ratio 2.
    /// fine levels live in absolute indices (interior at 2x the covered cells)
    /// sharing the global physical origin; coarse-fine faces get
    /// BoundaryType::CoarseFine, faces flush with the parent interior inherit
    /// the parent's boundary. `make_kernels` builds each fine level's kernel
    /// set from its constructed state.
    pub fn with_refinement(
        coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
    ) -> symbi_xpu::Result<Self> {
        Self::with_refinement_of(
            coarse,
            coarse_kernels,
            regions,
            regions,
            prolong_order,
            make_kernels,
        )
    }

    /// a tile of a decomposed hierarchy: `regions` are the patches clipped to this tile's
    /// extent and `whole[i]` the unclipped patch of `regions[i]`. the fine grid covers the
    /// clipped box; the level's ownership (the covered core a stage holds at its input) is
    /// the whole patch's core clipped to the tile, so every tile and the single hierarchy
    /// hold the same cells active around the patch's real faces, wherever a cut falls.
    pub fn with_refinement_of(
        coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        whole: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
    ) -> symbi_xpu::Result<Self> {
        Self::refine_levels(
            coarse,
            coarse_kernels,
            regions,
            whole,
            prolong_order,
            make_kernels,
            CutFaces::Refuse,
            None,
        )
    }

    /// `with_refinement_of` for a driver that carries register contributions across cuts: a
    /// patch face that is the patch's real face and lies on a decomposition cut becomes a
    /// contributing register face, whose fine unit the driver sends to the tile holding the
    /// corrected coarse cell. that face's fine ghosts are prolonged from the root halo, so
    /// the prolongation stencil has to fit inside it; a root halo too shallow for it is
    /// refused with the depth it needs
    pub fn with_refinement_of_contributing(
        coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        whole: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
    ) -> symbi_xpu::Result<Self> {
        Self::refine_levels(
            coarse,
            coarse_kernels,
            regions,
            whole,
            prolong_order,
            make_kernels,
            CutFaces::Contribute,
            None,
        )
    }

    /// `with_refinement_of_contributing` for the in-process tiled driver, which gathers the parent
    /// primitives a patch face on a cut prolongs from past the root halo into a prim stencil
    pub fn with_refinement_of_donating(
        coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        whole: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
    ) -> symbi_xpu::Result<Self> {
        Self::refine_levels(
            coarse,
            coarse_kernels,
            regions,
            whole,
            prolong_order,
            make_kernels,
            CutFaces::Donate,
            None,
        )
    }

    /// `with_refinement_of_contributing` for a tile placed on the whole root grid of
    /// `global_cells`, closed into a ring along the axes `wraps` names: a whole first patch
    /// spanning such an axis has no face on it, keeps its core across the seam, and its level
    /// wraps across the tiles. the tile's root layout is set as `set_root_layout` sets it.
    /// `cut_faces` is `Contribute` or `Donate`, as the driver carries the patch faces on cuts
    #[allow(clippy::too_many_arguments)]
    pub fn with_refinement_placed(
        coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        whole: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
        global_cells: [usize; NDIM],
        wraps: [bool; NDIM],
        cut_faces: CutFaces,
    ) -> symbi_xpu::Result<Self> {
        assert_ne!(
            cut_faces,
            CutFaces::Refuse,
            "a placed tile carries its patch faces on cuts"
        );
        let offset: [usize; NDIM] =
            std::array::from_fn(|ax| coarse.geom.index_offset[ax].max(0) as usize);
        let mut h = Self::refine_levels(
            coarse,
            coarse_kernels,
            regions,
            whole,
            prolong_order,
            make_kernels,
            cut_faces,
            Some((global_cells, wraps)),
        )?;
        h.set_root_layout(global_cells, offset, wraps);
        Ok(h)
    }

    /// leave out of the run-wide decisions the covered cells no evolved cell reads, on every level
    /// with a covered core: the inactive core shrunk by the level's ghost width. the core is
    /// restored to the stage input every stage, so a core cell influences the evolved cells only
    /// through the stage kernels of the donor shell and the ghost fill, and every stage kernel reads
    /// within the ghost width (the halo law over the baked kernels' IR); the prolongation reads the
    /// donor shell alone, and the restriction overwrites the coverage. the scope is a hierarchy
    /// whose registers cross no cut, with no rigid body (a wall acts on covered coarse cells and
    /// sums their force onto the body) and no balanced coarse-fine transfer (its band and ghost
    /// kernels are outside the halo law); elsewhere every cell stays in the decisions. called at
    /// every root step, so a body attached or a run restarted after construction is judged too
    pub fn establish_decision_exclusion(&mut self) {
        let rigid = self.levels.iter().any(|level| {
            level
                .state
                .immersed
                .as_ref()
                .is_some_and(|immersed| immersed.bodies.rigid_count() > 0)
        });
        let balanced = (1..self.levels.len())
            .any(|level| self.cf_transfer_balanced(level) || self.rewrites_bands(level - 1));
        let in_scope = !rigid && !balanced && !self.transports_registers();
        for level in &mut self.levels {
            let geom = &level.state.geom;
            let ghost_width = (0..NDIM)
                .map(|axis| {
                    (geom.interior.spaces[axis].lo - geom.allocated.spaces[axis].lo) as usize
                })
                .max()
                .unwrap_or(0);
            let ownership = &mut level.state.composite_ownership;
            ownership.decision_excluded = if in_scope {
                ownership.unread_core(ghost_width)
            } else {
                None
            };
        }
    }

    /// whether the root lies on a uniform cartesian grid, where the register kernels carry
    /// a constant face area and cell volume
    pub fn root_is_uniform_cartesian(&self) -> bool {
        uniform_cartesian(&self.levels[0].state)
    }

    /// one root step: cfl-limited dt (clamped to t_final), the recursive level
    /// advance, then the root clock + body state. every level limits the root
    /// step — covered coarse cells are conservative averages of fine data, so
    /// a fast feature resolved only on the fine level is diluted out of the
    /// root's own cfl; level l subcycles ratio^l times, so its limit enters
    /// scaled by ratio^l.
    /// the coarse-fine order pairing: the prolongation's smooth-data polynomial degree must
    /// be at least the evolution reconstruction's stencil reach (= its degree plus one: pcm
    /// evolution -> plm prolong, plm -> ppm, ppm -> quartic). the prolonged ghost averages then
    /// carry error one order above the interior truncation, so the interface layer's
    /// flux-divergence order loss leaves the interior order intact. a shallower prolongation
    /// degrades it at every refinement boundary with nothing in the output to show for it, so
    /// the pairing is checked before each root step. a single-level hierarchy is one grid with
    /// no coarse-fine boundary and carries any pairing.
    pub fn assert_cf_order_pairing(&self) {
        if self.levels.len() < 2 {
            return;
        }
        for lvl in &self.levels {
            assert!(
                lvl.kernels.reconstruction_reach() <= self.prolong_order.degree(),
                "evolution reconstruction reach {} exceeds the {:?} prolongation's \
                 degree {}: the coarse-fine ghost averages would carry a lower-order \
                 error than the interior truncation and the refinement boundary would \
                 degrade the interior order; pair this reconstruction with a \
                 higher-degree prolongation (ppm evolution -> quartic)",
                lvl.kernels.reconstruction_reach(),
                self.prolong_order,
                self.prolong_order.degree(),
            );
        }
    }
}

/// is this level on a uniform cartesian grid — the flux register's kernel
/// path (cpu + gpu, constant area/volume scales)? curvilinear levels keep
/// the per-coordinate host loops.
pub(super) fn uniform_cartesian<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    Sc: Scalar + OrderedNumeric,
>(
    state: &SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
) -> bool
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    state.geom.coords == symbi_geometry::Geometry::Cartesian && state.geom.maps.is_none()
}

/// the offset of a level's first cell on the whole grid of its level, per axis: the balanced
/// kernels place a cell at `x_lo + ((i + offset) + 1/2) dx` with `x_lo` the whole grid's origin,
/// so a tile's positions are the whole grid's bit for bit
pub(super) fn index_offsets<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> [f64; D] {
    std::array::from_fn(|ax| geom.index_offset[ax] as f64)
}

// =============================================================================
// decomposed hierarchy driver (refinement x decomposition)
// =============================================================================

/// the uniform cs^2 a clipped closure seed continues: a fine ghost band the parent's allocation
/// cannot supply is continued from the fine interior, which equals the prolongation only when the
/// parent's cs^2 is one finite value everywhere it is allocated. a spatially varying closure needs
/// the parent's or the neighbor's own data there; it stops here by name.
pub(super) fn assert_uniform_closure<
    const NDIM: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    cs2: &Field<Sc, NDIM, Mem>,
    allocated: &Domain<NDIM>,
    level: usize,
) {
    assert!(
        Mem::IS_HOST_ACCESSIBLE,
        "level {level}: the clipped closure seed reads the parent's cs^2 on the host"
    );
    symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
    let view = cs2.view();
    let first = *view.at(std::array::from_fn(|ax| allocated.spaces[ax].lo));
    let varying = allocated.iter().find(|c| {
        let v = *view.at(*c);
        !v.to_f64().is_finite() || v.to_f64().to_bits() != first.to_f64().to_bits()
    });
    if let Some(cell) = varying {
        panic!(
            "level {level}: a refined patch runs to the edge of its parent's allocation, where the \
             closure seed continues cs^2 from the fine interior, but the parent's cs^2 is not one \
             finite value ({} at {cell:?} against {first}); a spatially varying closure needs the \
             parent's or the neighbor's data at that edge",
            *view.at(cell)
        );
    }
}

/// the sub-grid of tiles that carry one refined level. with one refined box per level the
/// refined tiles form a contiguous rectangle; `order[k]` is the tile index at fine-flatten position
/// `k`, and `devices[k]`/`counts` give that sub-grid's device map + shape for `exchange_grid`. when
/// the patch is tile-local the sub-grid is 1x1, so the fine exchange is a no-op; when
/// the patch spans cuts the sub-grid has internal cuts and the fine halos are exchanged.
pub struct FineSubgrid<const NDIM: usize> {
    pub counts: [usize; NDIM],
    pub order: Vec<usize>,
    pub devices: Vec<i32>,
}

/// the sub-grid of the tiles carrying the first refined level; None if no tile is refined.
/// asserts the refined tiles fill a rectangle (the single-box invariant). pub so the python
/// decomposed-refinement loop can gather a level with the same tile order + counts.
pub fn fine_subgrid<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric,
>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
) -> Option<FineSubgrid<NDIM>>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    fine_subgrid_of_level(tiles, counts, devices, 1)
}

/// the sub-grid of the tiles carrying refined level `level`; None if no tile carries it
pub fn fine_subgrid_of_level<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric,
>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
    level: usize,
) -> Option<FineSubgrid<NDIM>>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let refined: Vec<usize> = (0..tiles.len())
        .filter(|&i| tiles[i].levels.len() > level)
        .collect();
    if refined.is_empty() {
        return None;
    }
    // the tile-coord bounding box of the refined tiles -> the fine sub-grid shape.
    let mut lo = [usize::MAX; NDIM];
    let mut hi = [0usize; NDIM];
    for &i in &refined {
        let tc = unflatten(i, counts);
        for ax in 0..NDIM {
            lo[ax] = lo[ax].min(tc[ax]);
            hi[ax] = hi[ax].max(tc[ax]);
        }
    }
    let sub_counts: [usize; NDIM] = std::array::from_fn(|ax| hi[ax] - lo[ax] + 1);
    let nsub: usize = sub_counts.iter().product();
    // place each refined tile at its position in the sub-grid's flatten order.
    let mut order = vec![usize::MAX; nsub];
    for &i in &refined {
        let tc = unflatten(i, counts);
        let rc: [usize; NDIM] = std::array::from_fn(|ax| tc[ax] - lo[ax]);
        order[flatten(rc, sub_counts)] = i;
    }
    assert!(
        order.iter().all(|&i| i != usize::MAX),
        "refinement x decomposition: refined tiles do not form a rectangle (a single refined box per level)"
    );
    let sub_devices: Vec<i32> = order.iter().map(|&i| devices[i]).collect();
    Some(FineSubgrid {
        counts: sub_counts,
        order,
        devices: sub_devices,
    })
}
