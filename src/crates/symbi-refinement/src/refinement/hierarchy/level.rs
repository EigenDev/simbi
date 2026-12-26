// =============================================================================
// level.rs
//
// advance a refinement level, sample its fluxes and synchronize coarse and fine fields.
//
// usage:
//  let retry = hierarchy.advance_level(level, dt, alpha0);
// =============================================================================

mod band;

mod geometry;

mod prolong;

mod stages;

mod sync;

mod tail;

mod tracers;

use super::super::coverage::shell_around;

use super::super::equilibrium::accumulate as equilibrium_accumulate;

use super::super::phase_probe;

use super::super::tracer_interface::interface_mass_transfers;

use super::super::transfer::{
    BandSeam, BandSide, FaceMetric, ProlongSweepScratch, band_seam, bcell_from_bface_region,
    bface_cf_halo_slabs, cf_ghost_slabs, clip_to_prolongable, copy_field_region,
    prolong_face_field, prolong_face_field_densitized, prolong_field, prolong_prims_balanced,
    prolong_prims_swept, prolong_prims_targeted, restrict_bface, restrict_bface_densitized,
    restrict_cell_field, restrict_cons, rewrite_band_seam,
};

use super::{
    Hierarchy, LevelData, PrimStencil, RATIO, SLIP_FINE_SUBSTEPS, SlipFailPoint, StageMark, index_offsets,
    restore_cons_region, save_prim_old, slip_failure_fires, slip_schedule_record,
    uniform_cartesian, wb_band_enabled, wb_ghost_enabled,
};

use symbi_algebra::{Domain, Space};

use symbi_geometry::Metric;

use symbi_grid::Field;

use symbi_hydro::regime::Regime;

use symbi_sim::collective_stage::StageCollective;

use symbi_sim::driver::{
    PlannedStage, StageStorage, StepPlan, advance_clock, bind_stage_motion, book_horizon_receipt,
    horizon_partial_of, horizon_request, prof,
};

use symbi_sim::stage::{HookPoint, StageArgs};

use symbi_sim::state::{Boundaries, BoundaryType, SimStateGeneric};

use symbi_sim::substrate_seam::KernelSet;

use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    /// advance one level by dt, then subcycle the finer level, restrict, and
    /// reflux. `alpha0` is this level's substep start as a fraction of the
    /// parent's step; 0.0 on the root. the coarse-fine ghosts are
    /// stage-correct in time: the prolong feeding stage k reconstructs at the
    /// shu-osher stage time `alpha0 + c_k / RATIO` (see
    /// stage_time_fractions), which restores second-order temporal coupling
    /// at the interface — substep-start-frozen ghosts measurably collapse the
    /// boundary to first order. the stage loop mirrors sim/evolve.rs::step, and a
    /// 1-level hierarchy reproduces it bit-for-bit.
    pub(super) fn advance_level(&mut self, level: usize, dt: f64, alpha0: f64) -> bool {
        self.level_step_begin(level, dt);
        phase_probe::sample("begin", level, &self.levels[level].state);
        let n = self.levels[level].state.timestepping.stages().len();
        for ii in 0..n {
            if self.level_stage(level, ii, dt, alpha0) {
                return true;
            }
            phase_probe::sample(phase_probe::STAGE[ii], level, &self.levels[level].state);
        }
        self.end_stage_motion(level);
        self.level_step_tail(level, dt, alpha0)
    }

    /// the palindromic coupled step for a slip-enabled draining body:
    ///   D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2),
    /// where D is the material drain, M the implicit magnetic-slip midpoint, and H the ideal-MHD RK
    /// evolution (its stages and tail EMF, without the drain). the drain and slip each advance for a
    /// total duration dt; the magnetic solve never runs inside an RK stage. each M freezes its
    /// predictor from the state entering that half, and the rebuild points restore the primitives and
    /// magnetic/cell state each operator's successor reads. returns true on a step failure (a
    /// nonconverged magnetic solve or a stage retry request); increment 3 treats that as a hard
    /// failure, and the whole composite sits inside the caller's attempt boundary for later restore.
    /// narrow slice: one stationary slip draining body, single level, periodic 3D cartesian host,
    /// adiabatic MHD; unsupported combinations fail loudly before the first half-step.
    pub fn advance_slip_coupled_step(&mut self, level: usize, dt: f64, alpha0: f64) -> bool {
        assert_eq!(level, 0, "the coupled step is a root-step composition");
        assert!(
            self.levels.iter().all(|l| !l.state.has_tracers()),
            "magnetic-slip coupling does not support tracers yet"
        );
        let fi = self.levels.len() - 1;
        let refined = fi > 0;
        let half = 0.5 * dt;
        SLIP_FINE_SUBSTEPS.with(|c| c.set(0));

        // D(dt/2): the material drain on the finest level, then rebuild primitives/ghosts.
        slip_schedule_record("D", half);
        {
            let l = &self.levels[fi];
            l.kernels.penalize(&l.state, half);
        }
        self.slip_rebuild(fi);

        // M(dt/2): the implicit slip midpoint from the post-drain state on the finest level, then
        // rebuild magnetic/cell.
        slip_schedule_record("M", half);
        if !self.levels[fi].kernels.magnetic_slip_step(&self.levels[fi].state, half) {
            return true; // nonconverged solve -> hard failure this increment
        }
        self.slip_rebuild(fi);
        // the covered parent regions become the finest state: the split operators acted on the
        // finest level alone, with their whole support inside it, so no interface flux or edge
        // EMF is owed and the update is a pure transfer.
        if refined {
            self.sync_all_fine_to_coarse();
        }
        if slip_failure_fires(SlipFailPoint::AfterOpening) {
            return true;
        }

        // H(dt): the ideal-MHD step without the drain. on a single grid the RK stages and the tail
        // EMF, bit for bit the single-level schedule; on a refined hierarchy the complete level
        // recursion (stages, fine subcycling, stage-time prolongation, CT EMF accumulation,
        // restriction, flux and EMF reflux, level clocks) with every level tail's drain withheld.
        slip_schedule_record("H", dt);
        if refined {
            self.drain_suppressed = true;
            let failed = self.advance_level(0, dt, alpha0);
            self.drain_suppressed = false;
            if failed {
                return true;
            }
        } else {
            self.level_step_begin(level, dt);
            let n = self.levels[level].state.timestepping.stages().len();
            for ii in 0..n {
                if self.level_stage(level, ii, dt, alpha0) {
                    return true;
                }
            }
            self.level_tail_emf(level, dt);
            self.slip_rebuild(level);
        }

        // M(dt/2): a fresh predictor frozen from the accepted output of H, on the finest level.
        slip_schedule_record("M", half);
        if !self.levels[fi].kernels.magnetic_slip_step(&self.levels[fi].state, half) {
            return true;
        }
        self.slip_rebuild(fi);
        if slip_failure_fires(SlipFailPoint::ClosingSolve) {
            return true;
        }

        // D(dt/2): the closing drain on the finest level.
        slip_schedule_record("D", half);
        {
            let l = &self.levels[fi];
            l.kernels.penalize(&l.state, half);
        }
        self.slip_rebuild(fi);
        if refined {
            self.sync_all_fine_to_coarse();
        }
        false
    }

    /// the ideal-MHD step H(dt) the coupled step applies: the RK stages and the tail EMF (no drain, no
    /// magnetic slip), then the primitive/ghost rebuild its successor reads. exposed for the operator-
    /// split isolation study. returns true on a stage retry request.
    pub fn hydro_map(&mut self, level: usize, dt: f64) -> bool {
        self.level_step_begin(level, dt);
        let n = self.levels[level].state.timestepping.stages().len();
        for ii in 0..n {
            if self.level_stage(level, ii, dt, 0.0) {
                return true;
            }
        }
        self.level_tail_emf(level, dt);
        self.slip_rebuild(level);
        false
    }

    /// the complete production magnetic-slip map M(dt) as the coupled step applies it: the implicit
    /// midpoint solve and commit, then the primitive/ghost rebuild its successor reads. exposed for the
    /// M-map isolation study (per-field convergence and time reversibility). returns true on a
    /// nonconverged solve.
    pub fn magnetic_slip_map(&self, level: usize, dt: f64) -> bool {
        if !self.levels[level].kernels.magnetic_slip_step(&self.levels[level].state, dt) {
            return true;
        }
        self.slip_rebuild(level);
        false
    }

    /// restore the primitives and physical ghost bands an operator's successor reads: c2p recovers the
    /// primitive state from the conserved fields, ghost_fill refills the boundary bands.
    fn slip_rebuild(&self, level: usize) {
        let l = &self.levels[level];
        l.kernels.c2p(&l.state);
        self.fill_physical_ghosts(level);
    }

    /// one material-drain operation D(dt) at `level`: penalize followed by the primitive/ghost
    /// rebuild. exposed for the drain-semigroup pin.
    pub fn drain_and_rebuild(&self, level: usize, dt: f64) {
        self.levels[level].kernels.penalize(&self.levels[level].state, dt);
        self.slip_rebuild(level);
    }

    /// the interior conserved-density field at `level`, as a flat snapshot for state comparisons.
    pub fn density_snapshot(&self, level: usize) -> Vec<f64> {
        let l = &self.levels[level];
        l.state
            .geom
            .interior
            .iter()
            .map(|c| *l.state.fields.cons.den.at(c))
            .collect()
    }

    /// interior flat snapshots of the magnetic and thermodynamic state for the M-map isolation study:
    /// the staggered face field, the cell-centered field, the conserved total energy, and the recovered
    /// pressure. each walks the same interior order, so a per-field convergence ratio is well-defined.
    pub fn slip_state_snapshots(&self, level: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let l = &self.levels[level];
        let mhd = l.state.fields.mhd.as_ref().expect("mhd fields");
        let cells: Vec<_> = l.state.geom.interior.iter().collect();
        // the staggered field has one component per gridded axis; the cell field one per vector slot.
        let bface = (0..NDIM)
            .flat_map(|d| cells.iter().map(move |c| *mhd.bface[d].at(*c)))
            .collect();
        let bcell = (0..DOF)
            .flat_map(|d| cells.iter().map(move |c| *mhd.bcell[d].at(*c)))
            .collect();
        let nrg_field = l.state.fields.cons.nrg_field().expect("adiabatic energy");
        let nrg = cells.iter().map(|c| *nrg_field.at(*c)).collect();
        let pre_field = l.state.fields.prim.pre.as_ref().expect("pressure field");
        let pre = cells.iter().map(|c| *pre_field.at(*c)).collect();
        (bface, bcell, nrg, pre)
    }
}
