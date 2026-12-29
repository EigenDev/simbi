// =============================================================================
// forced_reflux.rs
//
// drive the two-level stage handoffs on a static periodic grid with one
// forced first-order correction at the low x interface of a refined box.
//
// usage:
//  corrected_step(&mut hierarchy, dt, level, coarse_face);
// =============================================================================

use super::corrected_balance;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::EosFor;
use symbi_hydro::regime::Regime;
use symbi_refinement::refinement::Hierarchy;
use symbi_sim::state::Timestepping;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{CpuSpace, HostMemory};

/// correct each stage of the selected level's last substep. the low face
/// of the marked cell borders the uncovered region on its left.
pub fn corrected_step<R, const D: usize, const DOF: usize, E, K>(
    hier: &mut Hierarchy<R, D, DOF, Cartesian, E, CpuSpace, HostMemory, K>,
    dt: f64,
    corrected_level: usize,
    coarse_face: [isize; D],
) where
    R: Regime<f64, D> + Copy,
    Cartesian: symbi_geometry::Metric<f64, D>,
    E: EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, DOF, HostMemory, f64>,
{
    assert_eq!(hier.levels.len(), 2);
    let (_, interface) = hier.flux_registers[0].face(0, 0).unwrap();
    assert!(interface.contains(coarse_face));
    let scheme = hier.levels[0].state.timestepping;
    let stages = scheme.stages().len();
    let mut corrections = 0;
    for (level, alpha, h) in [(0, 0.0, dt), (1, 0.0, dt / 2.0), (1, 0.5, dt / 2.0)] {
        assert_eq!(hier.levels[level].state.timestepping, scheme);
        if level == 1 {
            hier.prolong_cf(level, alpha);
            hier.fill_physical_ghosts(level);
        }
        hier.level_step_begin(level, h);
        for ii in 0..stages {
            if level != corrected_level || (level == 1 && alpha == 0.0) {
                assert!(!hier.level_stage(level, ii, h, alpha));
                continue;
            }
            let mark = hier.level_stage_through_mark(level, ii, h, alpha);
            assert_eq!(mark.troubled, 0);
            let cell = coarse_face.map(|index| index << level);
            let state = &hier.levels[level].state;
            assert!(state.geom.interior.contains(cell));
            let before = *state.fields.flux[0].den.at(cell);
            state.workspace.fofc_flag.view_mut().set(cell, 1.0);
            assert!(!hier.level_stage_from_correction(
                level,
                ii,
                h,
                alpha,
                false,
                mark.receipt_start
            ));
            let after = *hier.levels[level].state.fields.flux[0].den.at(cell);
            assert!(
                (after - before).abs() > 1e-9,
                "{scheme:?} level {level} stage {ii}: unresolved mass flux change {before} -> {after}"
            );
            let state = &hier.levels[level].state;
            for cell in state.geom.interior.iter() {
                assert_eq!(
                    *state.workspace.freeze_applied.at(cell),
                    0.0,
                    "unexpected freeze at {cell:?}"
                );
            }
            corrections += 1;
        }
        hier.level_tail_pre(level, h);
        if level == 1 {
            hier.level_tail_post(level, h);
        }
    }
    assert_eq!(corrections, stages);
    hier.level_restrict_reflux(0, 0.0);
    hier.level_tail_post(0, dt);
    symbi_sim::driver::advance_state_clock(&mut hier.levels[0].state, dt);
    for (ll, level) in hier.levels.iter().enumerate() {
        assert_eq!(level.state.time, dt);
        assert_eq!(level.state.iteration, 1 << ll);
    }
}

#[test]
fn euler_corrected_coarse_balance() {
    corrected_balance(Timestepping::Euler, 0);
}
#[test]
fn euler_corrected_fine_balance() {
    corrected_balance(Timestepping::Euler, 1);
}
#[test]
fn rk2_corrected_coarse_balance() {
    corrected_balance(Timestepping::Rk2, 0);
}
#[test]
fn rk2_corrected_fine_balance() {
    corrected_balance(Timestepping::Rk2, 1);
}
#[test]
fn rk3_corrected_coarse_balance() {
    corrected_balance(Timestepping::Rk3, 0);
}
#[test]
fn rk3_corrected_fine_balance() {
    corrected_balance(Timestepping::Rk3, 1);
}
