// =============================================================================
// retry.rs
//
// capture and restore the state of each level and its auxiliary data for a root step
// retry.
//
// usage:
//   let saved = hierarchy.snapshot_retry_sidecars();
// =============================================================================

use super::super::transfer::copy_field_region;
use super::registers::restore_cons_region;
use super::{Hierarchy, HierarchyRetrySidecars};
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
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
    /// reject the fine stage `stage` of substep `substep` of root step `step` once: the
    /// attempt that reaches it requests a retry as a failed recovery would, and the retry
    /// runs clean. a test facility for the rollback of every driver
    pub fn reject_fine_once_at(&mut self, step: u64, substep: u8, stage: usize) {
        self.forced_fine_rejection = Some((step, substep, stage));
    }

    /// reject the stage `stage` of the substep `substep` of refined level `level` within root step
    /// `step` once, the substeps of the level numbered from zero across the whole root step (a
    /// level `l` takes `2^l` of them): the attempt that reaches it requests a retry as a failed
    /// recovery would, and the retry runs clean. a test facility for the rollback of every driver
    pub fn reject_level_once_at(&mut self, step: u64, level: usize, substep: u64, stage: usize) {
        self.forced_level_rejection = Some((step, level, substep, stage));
    }

    /// whether a forced fine rejection is still pending
    pub fn forced_fine_rejection_pending(&self) -> bool {
        self.forced_fine_rejection.is_some() || self.forced_level_rejection.is_some()
    }

    /// keep every finer level's conserved state at the root attempt's entry in a buffer of
    /// its own: the level's step snapshot is rewritten by each substep of the subcycle
    pub fn snapshot_attempt_entry(&self) {
        for level in self.levels.iter().skip(1) {
            if let Some(entry) = level.attempt_entry.as_ref() {
                restore_cons_region(&level.state.fields.cons, entry, &level.state.geom.allocated);
            }
        }
        for ll in 0..self.levels.len() {
            if self.rewrites_bands(ll) {
                let level = &self.levels[ll];
                let pre = level
                    .state
                    .fields
                    .prim
                    .pre_field()
                    .expect("a balanced band level carries pressure");
                let saved = level.band_entry_pressure.get_or_init(|| {
                    Field::zeros(&level.state.geom.allocated).expect("band entry pressure scratch")
                });
                copy_field_region(pre, saved, &level.state.geom.allocated);
            }
        }
    }

    pub fn restore_attempt_entry(&self) {
        // every level stands at its step entry again, the clock its ghost refills read
        for level in &self.levels {
            level.state.reset_state_clock();
        }
        for level in self.levels.iter().skip(1) {
            if let Some(stencil) = level.face_stencil.as_ref() {
                stencil.filled.set(false);
            }
            if let Some(stencil) = level.prim_stencil.as_ref() {
                stencil.invalidate();
            }
        }
        for (ll, level) in self.levels.iter().enumerate().skip(1) {
            if let Some(entry) = level.attempt_entry.as_ref() {
                restore_cons_region(entry, &level.state.fields.cons, &level.state.geom.allocated);
                level.kernels.c2p(&level.state);
                self.fill_physical_ghosts(ll);
            }
        }
        // a level whose seam bands are rewritten entered the step with the band's decoded
        // pressure, which the recovery above reproduces to within its rounding alone
        for ll in 0..self.levels.len() {
            if let Some(saved) = self.levels[ll]
                .band_entry_pressure
                .get()
                .filter(|_| self.rewrites_bands(ll))
            {
                let level = &self.levels[ll];
                let pre = level
                    .state
                    .fields
                    .prim
                    .pre_field()
                    .expect("a balanced band level carries pressure");
                copy_field_region(saved, pre, &level.state.geom.allocated);
            }
        }
    }

    pub fn snapshot_retry_sidecars(&self) -> HierarchyRetrySidecars<NDIM> {
        HierarchyRetrySidecars {
            discrete: self
                .levels
                .iter()
                .map(|level| level.state.tracers.clone())
                .collect(),
            continuous: self
                .levels
                .iter()
                .map(|level| {
                    level
                        .state
                        .continuous_tracers
                        .as_ref()
                        .map(|tracers| tracers.snapshot_retry())
                        .transpose()
                        .unwrap_or_else(|detail| {
                            panic!("continuous tracer retry snapshot: {detail}")
                        })
                })
                .collect(),
            bodies: self
                .levels
                .iter()
                .map(|level| {
                    level
                        .state
                        .immersed
                        .as_ref()
                        .map(|immersed| immersed.bodies.clone())
                })
                .collect(),
            motion: self.levels.iter().map(|level| level.state.motion).collect(),
            clocks: self
                .levels
                .iter()
                .map(|level| (level.state.time, level.state.iteration, level.state.dt))
                .collect(),
            censuses: self
                .levels
                .iter()
                .map(|level| {
                    level
                        .state
                        .censuses
                        .iter()
                        .map(|registered| {
                            (registered.history.clone(), registered.last_sample.clone())
                        })
                        .collect()
                })
                .collect(),
        }
    }

    pub fn restore_retry_sidecars(&mut self, snapshot: &HierarchyRetrySidecars<NDIM>) {
        for (ii, level) in self.levels.iter_mut().enumerate() {
            level.state.tracers.clone_from(&snapshot.discrete[ii]);
            if let (Some(tracers), Some(saved)) = (
                level.state.continuous_tracers.as_mut(),
                snapshot.continuous[ii].as_ref(),
            ) {
                tracers
                    .restore_retry(saved)
                    .unwrap_or_else(|detail| panic!("continuous tracer retry restore: {detail}"));
            }
            if let (Some(immersed), Some(bodies)) =
                (level.state.immersed.as_mut(), snapshot.bodies[ii].as_ref())
            {
                immersed.bodies.clone_from(bodies);
                // the per-step deltas the rejected attempt booked (a drain's accreted mass and
                // force, a feedback force) are discarded with it: the accumulator is empty at
                // every step entry, the accepted-root feedback having consolidated and reset it.
                immersed.diagnostics.reset();
            }
            level.state.motion = snapshot.motion[ii];
            level.state.time = snapshot.clocks[ii].0;
            level.state.iteration = snapshot.clocks[ii].1;
            level.state.dt = snapshot.clocks[ii].2;
            assert_eq!(
                level.state.censuses.len(),
                snapshot.censuses[ii].len(),
                "census registrations changed during a retryable step"
            );
            for (registered, (history, last_sample)) in
                level.state.censuses.iter_mut().zip(&snapshot.censuses[ii])
            {
                registered.history.clone_from(history);
                registered.last_sample.clone_from(last_sample);
            }
        }
        self.injection_ledger.clear();
        self.continuous_injection.clear();
        self.continuous_accretion.clear();
        for ledger in &self.tracer_interface_ledgers {
            ledger.borrow_mut().clear();
        }
    }
}
