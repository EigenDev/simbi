// =============================================================================
// synchronized.rs
//
// common-step reference for two periodic Cartesian RMHD levels. both levels
// consume shared interface fluxes and corner fields at every explicit stage.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d synchronized
// =============================================================================

use super::*;
use symbi_algebra::Domain;
use symbi_discretize::constrained_transport::{Axis, Face, Induction};
use symbi_sim::driver::{StageStorage, StepPlan, advance_state_clock};
use symbi_sim::stage::{
    FluxAhead, HookPoint, MadeApart, StageArgs, StageOutcome, fold_stage_before_update,
    fold_stage_from_correction, fold_stage_through_mark_from,
};
use symbi_sim::substrate_seam::KernelSet;

#[path = "blend.rs"]
mod blend;
#[path = "quadrature.rs"]
mod quadrature;

type Store = FieldStore<2, 3, HostMemory, f64>;

#[path = "contact.rs"]
mod contact;
#[path = "multirate.rs"]
mod multirate;

#[path = "fan.rs"]
mod fan;
use fan::Fan;

#[path = "correction.rs"]
mod correction;

type Exchange = fn(&Store, &Store, &Domain<2>);

pub(super) fn pair(hier: &mut Rel, dt: f64) -> f64 {
    let (largest, fans) = paired_stages(hier, dt, checked_exchange);
    fans.check();
    largest
}

fn paired_stages(hier: &mut Rel, dt: f64, exchange: Exchange) -> (f64, multirate::Coarse) {
    let mut fans = multirate::Coarse::default();
    let mut largest = 0.0_f64;
    assert_eq!(hier.levels[0].state.timestepping, Timestepping::Rk3);
    for _ in 0..2 {
        let change = advance(
            hier,
            0.5 * dt,
            Schedule::IntegratedRk3(PpmIntegral::Events),
            Some(&mut fans),
            exchange,
        );
        largest = largest.max(change);
    }
    hier.levels[0].state.dt = dt;
    advance_state_clock(&mut hier.levels[0].state, dt);
    (largest, fans)
}

pub(super) fn step(hier: &mut Rel, dt: f64, schedule: Schedule) -> f64 {
    advance(hier, dt, schedule, None, checked_exchange)
}

/// both grids use the same stage increments. restriction supplies the covered
/// parent values before prolongation supplies the next fine stencil.
fn advance(
    hier: &mut Rel,
    dt: f64,
    schedule: Schedule,
    mut pair: Option<&mut multirate::Coarse>,
    exchange: Exchange,
) -> f64 {
    let change = try_stages(hier, dt, schedule, exchange, |hier, stage| {
        pair.as_mut().and_then(|fans| fans.supply(hier, stage))
    })
    .expect("the synchronized reference requires clean stages");
    for grid in hier.levels.iter_mut().skip(usize::from(pair.is_some())) {
        advance_state_clock(&mut grid.state, dt);
    }
    change
}

#[derive(Debug, PartialEq)]
struct Marked {
    level: usize,
    stage: usize,
    cells: u64,
}

/// stop at the first mark with the candidate fields available for inspection.
fn try_stages(
    hier: &mut Rel,
    dt: f64,
    schedule: Schedule,
    exchange: Exchange,
    mut supply: impl FnMut(&Rel, usize) -> Option<FluxAhead>,
) -> Result<f64, Marked> {
    let affine = matches!(schedule, Schedule::AffineRk3 | Schedule::IntegratedRk3(_));
    march_stages(hier, dt, schedule, |hier, args| {
        let marks = candidate(
            hier,
            args,
            affine.then_some(Fan::Right),
            exchange,
            supply(hier, args.stage),
            None,
            |_, _, _| {},
        );
        require_clean(marks, args.stage)
    })
}

/// both grids pass the two half steps before publishing the root endpoint.
fn march_pair(
    hier: &mut Rel,
    h: f64,
    mut update: impl FnMut(&Rel, StageArgs) -> Result<(), Marked>,
) -> Result<f64, Marked> {
    assert_eq!(hier.levels.len(), 2);
    for grid in &hier.levels {
        assert_eq!(grid.state.timestepping, Timestepping::Rk3);
        assert_eq!(grid.kernels.solver, Solver::Hlle);
        assert_eq!(grid.kernels.ct_method, CtMethod::Contact);
        assert_eq!(grid.state.time, hier.levels[0].state.time);
    }
    let start = hier.levels[0].state.time;
    let half = start + 0.5 * h;
    assert!(half > start && start + h > half);
    assert!(start.is_finite() && (start + h).is_finite());
    let mut largest = 0.0_f64;
    for _ in 0..2 {
        largest = largest.max(march_stages(
            hier,
            0.5 * h,
            Schedule::IntegratedRk3(PpmIntegral::Events),
            &mut update,
        )?);
        advance_state_clock(&mut hier.levels[1].state, 0.5 * h);
    }
    hier.levels[0].state.dt = h;
    advance_state_clock(&mut hier.levels[0].state, h);
    // the closing fine step publishes its parent's once-rounded endpoint.
    hier.levels[1].state.time = hier.levels[0].state.time;
    Ok(largest)
}

/// publish only after the shared update has passed both recovery scans.
fn march_stages(
    hier: &mut Rel,
    dt: f64,
    schedule: Schedule,
    mut update: impl FnMut(&Rel, StageArgs) -> Result<(), Marked>,
) -> Result<f64, Marked> {
    let scheme = hier.levels[0].state.timestepping;
    let plan = StepPlan::new(scheme.stages(), StageStorage::ReuseStepEntry);
    let before = totals(hier);
    assert_eq!(hier.levels.len(), 2);
    for ll in 0..2 {
        assert_eq!(hier.levels[ll].state.timestepping, scheme);
        hier.level_step_begin(ll, dt);
    }
    let mut correction = None;
    let mut largest = 0.0_f64;
    for stage in plan.stages(dt) {
        let args = stage.args;
        if let Schedule::IntegratedRk3(method) = schedule {
            match args.stage {
                0 => {}
                1 => correction = Some(quadrature::measure(hier, method)),
                2 => largest = correction.take().unwrap().apply(hier),
                _ => unreachable!(),
            }
        }
        update(hier, args)?;
        let grids = &hier.levels;
        for grid in grids {
            assert_eq!(
                fold_stage_from_correction(&grid.state, &grid.kernels, args, false, &mut |_| {}),
                StageOutcome::Accepted
            );
        }
        let stores = [&grids[0].state.store, &grids[1].state.store];
        let coverage = grids[0].coverage.as_ref().unwrap();
        check_curl(stores[0], stores[1], coverage);
        hier.sync_fine_to_coarse(0);
        hier.prolong_cf(1, 1.0);
        hier.fill_physical_ghosts(1);
        for grid in grids {
            assert_eq!(grid.kernels.recovery_status(&grid.state), 0);
            assert!(max_div_b(&grid.state) < 1e-12);
        }
        for (slot, (start, end)) in before.into_iter().zip(totals(hier)).enumerate() {
            assert!(
                (end - start).abs() < 1e-12,
                "{scheme:?} stage {:?} slot {slot}: {start} -> {end}",
                args.stage
            );
        }
    }
    Ok(largest)
}

fn require_clean(marks: [u64; 2], stage: usize) -> Result<(), Marked> {
    for (level, cells) in marks.into_iter().enumerate() {
        if cells != 0 {
            return Err(Marked {
                level,
                stage,
                cells,
            });
        }
    }
    Ok(())
}

/// both candidates consume shared transport before either level closes the stage.
fn candidate(
    hier: &Rel,
    args: StageArgs,
    affine: Option<Fan>,
    exchange: Exchange,
    mut parent_flux: Option<FluxAhead>,
    low: Option<&[Kernels; 2]>,
    mut hook: impl FnMut(HookPoint, usize, &Store),
) -> [u64; 2] {
    let grids = &hier.levels;
    let stores = grids
        .iter()
        .map(|grid| &grid.state.store)
        .collect::<Vec<_>>();
    let due: Vec<_> = grids
        .iter()
        .enumerate()
        .map(|(level, grid)| {
            let kernels = low.map_or(&grid.kernels, |first| &first[level]);
            fold_stage_before_update(
                &grid.state,
                kernels,
                args,
                parent_flux.take(),
                &mut |point| hook(point, level, &grid.state),
            )
        })
        .collect();
    let coverage = grids[0].coverage.as_ref().unwrap();
    if let Some(fan) = affine {
        for store in &stores {
            fan.check(store);
        }
    }
    exchange(stores[0], stores[1], coverage);
    let mut marks = [0; 2];
    for (level, (grid, update)) in grids.iter().zip(due).enumerate() {
        let after = if affine.is_some() && args.stage == 2 {
            // separate the forward Euler update from the final blend.
            // the CT curl consumes the original stage weights.
            assert_eq!((args.a0, args.ac), (1.0 / 3.0, 2.0 / 3.0));
            let mut euler = args;
            euler.a0 = 0.0;
            euler.ac = 1.0;
            let after = update.apply(&grid.state, &grid.kernels, euler);
            blend::finish(&grid.state);
            after
        } else {
            update.apply(&grid.state, &grid.kernels, args)
        };
        marks[level] = fold_stage_through_mark_from(
            &grid.state,
            &grid.kernels,
            args,
            MadeApart::Update(after),
            &mut |point| hook(point, level, &grid.state),
        );
    }
    marks
}

fn verify_shared_fluxes(coarse: &Store, fine: &Store, cov: &Domain<2>) {
    // each coincident face and edge must carry the prescribed fine transport.
    share_interface(coarse, fine, cov);
    let coarse_e = &coarse.fields.mhd.as_ref().unwrap().efield[0];
    let fine_e = &fine.fields.mhd.as_ref().unwrap().efield[0];
    let far = cov.spaces.each_ref().map(|axis| axis.hi);
    assert_eq!(*coarse_e.at(far), *fine_e.at(far.map(|v| 2 * v)));
    for dd in 0..2 {
        let parent = fluxes(coarse, dd);
        let child = fluxes(fine, dd);
        interface(cov, dd, |face, lo, hi| {
            assert_eq!(*coarse_e.at(face), *fine_e.at(lo));
            for (c, f) in parent.iter().zip(&child) {
                assert_eq!(*c.at(face), 0.5 * (f.at(lo) + f.at(hi)));
            }
        });
    }
}

fn snapshot(hier: &Rel) -> Vec<u64> {
    let mut data = Vec::new();
    let bits = |value: f64| {
        assert!(value.is_finite());
        value.to_bits()
    };
    for grid in &hier.levels {
        let store = &grid.state;
        let m = store.fields.mhd.as_ref().unwrap();
        let mut cell = store.fields.cons.exchange_fields();
        cell.extend(store.fields.prim.exchange_fields());
        cell.extend(m.bcell.b.iter());
        for field in cell {
            data.extend(store.geom.interior.iter().map(|p| bits(*field.at(p))));
        }
        for dd in 0..2 {
            data.extend(
                store
                    .geom
                    .interior
                    .extend(dd, 0, 1)
                    .iter()
                    .map(|p| bits(*m.bface[dd].at(p))),
            );
        }
    }
    data
}

fn require_one_sided(store: &Store) {
    let magnetic = store.fields.mhd.as_ref().unwrap();
    for dd in 0..2 {
        for face in store.geom.interior.extend(dd, 0, 1).iter() {
            assert!(
                *magnetic.wave_speed_l[dd].at(face) > 0.0,
                "two-sided fan at {face:?}"
            );
        }
    }
}

/// a Cartesian interface face covers two fine faces along its tangent.
fn interface(
    cov: &Domain<2>,
    dd: usize,
    mut visit: impl FnMut([isize; 2], [isize; 2], [isize; 2]),
) {
    let tangent = 1 - dd;
    let normal = &cov.spaces[dd];
    for side in [normal.lo, normal.hi] {
        for ii in cov.spaces[tangent].lo..cov.spaces[tangent].hi {
            let mut face = [side; 2];
            face[tangent] = ii;
            let lo = face.map(|v| 2 * v);
            let mut hi = lo;
            hi[tangent] += 1;
            visit(face, lo, hi);
        }
    }
}

/// the composite curl must already have advanced the shared normal faces
/// consistently when the restriction replaces the parent's covered data.
fn check_curl(coarse: &Store, fine: &Store, cov: &Domain<2>) {
    let cm = coarse.fields.mhd.as_ref().unwrap();
    let fm = fine.fields.mhd.as_ref().unwrap();
    for dd in 0..2 {
        interface(cov, dd, |face, lo, hi| {
            let mean = 0.5 * (fm.bface[dd].at(lo) + fm.bface[dd].at(hi));
            assert!((cm.bface[dd].at(face) - mean).abs() < 1e-12);
        });
    }
}

fn fluxes(grid: &Store, dd: usize) -> Vec<&Field<f64, 2, HostMemory>> {
    let mut flux = grid.fields.flux[dd].exchange_fields();
    flux.push(&grid.fields.mhd.as_ref().unwrap().bflux[dd][2]);
    flux
}

/// share each coincident corner before either grid accumulates its EMF
/// history. faces along the interface take the fine energy transport too.
fn share_interface(coarse: &Store, fine: &Store, cov: &Domain<2>) -> (bool, [[bool; 6]; 2]) {
    let cm = coarse.fields.mhd.as_ref().unwrap();
    let fm = fine.fields.mhd.as_ref().unwrap();
    let mut changed_edge = false;
    for corner in cov.extend(0, 0, 1).extend(1, 0, 1).iter() {
        if (0..2).any(|dd| [cov.spaces[dd].lo, cov.spaces[dd].hi].contains(&corner[dd])) {
            let emf = *fm.efield[0].at(corner.map(|v| 2 * v));
            changed_edge |= emf != *cm.efield[0].at(corner);
            cm.efield[0].set(corner, emf);
            if let Some(p) = &cm.poynting {
                p.efield_own[0].set(corner, emf);
            }
        }
    }
    let mut by_axis = [[false; 6]; 2];
    if cm.poynting.is_some() {
        rebuild_energy(coarse);
    }
    for dd in 0..2 {
        let parent = fluxes(coarse, dd);
        let child = fluxes(fine, dd);
        assert_eq!((parent.len(), child.len()), (6, 6));
        let mut changed = [false; 6];
        interface(cov, dd, |face, lo, hi| {
            for (ii, (c, f)) in parent.iter().zip(&child).enumerate() {
                let mean = 0.5 * (f.at(lo) + f.at(hi));
                changed[ii] |= mean != *c.at(face);
                c.set(face, mean);
            }
        });
        by_axis[dd] = changed;
    }
    (changed_edge, by_axis)
}

/// a shared corner also affects energy on coarse faces pointing away
/// from the patch. recompute from the saved fan using the traced face law.
fn rebuild_energy(coarse: &Store) {
    let m = coarse.fields.mhd.as_ref().unwrap();
    let p = m.poynting.as_ref().unwrap();
    for normal in [Axis::X, Axis::Y] {
        let dd = normal.index();
        let face = Face { normal, at: [0; 3] };
        let energy = coarse.fields.flux[dd].nrg_field().unwrap();
        for cell in coarse.geom.interior.extend(dd, 0, 1).iter() {
            let value = face.compatible_energy_flux(
                2,
                *p.face_nrg[dd].at(cell),
                |edge| {
                    *m.efield[0].at([cell[0] + edge.at[0] as isize, cell[1] + edge.at[1] as isize])
                },
                |axis| Induction {
                    flux: *m.bflux[dd][axis.index()].at(cell),
                    resolved: *p.face_mag[dd][axis.index()].at(cell),
                },
            );
            energy.set(cell, value);
        }
    }
}

/// the two exterior faces ending at the low corner each see one new
/// endpoint. their energy changes by opposite orientations of B* dE / 2.
fn checked_exchange(coarse: &Store, fine: &Store, cov: &Domain<2>) {
    let m = coarse.fields.mhd.as_ref().unwrap();
    let corner = cov.spaces.each_ref().map(|s| s.lo);
    let new = *fine.fields.mhd.as_ref().unwrap().efield[0].at(corner.map(|v| 2 * v));
    let delta = new - *m.efield[0].at(corner);
    let faces = [0, 1].map(|dd| {
        let mut face = corner;
        face[1 - dd] -= 1;
        face
    });
    let energy = |dd: usize| *coarse.fields.flux[dd].nrg_field().unwrap().at(faces[dd]);
    let before = [0, 1].map(energy);
    let (changed_edge, by_axis) = share_interface(coarse, fine, cov);
    assert!(
        changed_edge,
        "identical edge fields would hide the EMF exchange"
    );
    for (dd, changed) in by_axis.into_iter().enumerate() {
        assert!(
            changed.into_iter().all(|v| v),
            "unexercised flux on axis {dd}: {changed:?}"
        );
    }

    if let Some(p) = &m.poynting {
        assert_eq!(*p.efield_own[0].at(corner), new);
        for (dd, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let change = sign * 0.5 * delta * p.face_mag[dd][1 - dd].at(faces[dd]);
            assert!(change.abs() > 1e-12);
            assert!((energy(dd) - before[dd] - change).abs() < 1e-12);
        }
    }
}

#[test]
fn synchronized_rk3_preserves_the_composite_balance_for_both_edge_methods() {
    for (solver, method) in [
        (Solver::Hlle, CtMethod::Contact),
        (Solver::Hlld, CtMethod::Uct),
    ] {
        let mut hier = relativistic(solver, method);
        for _ in 0..2 {
            step(&mut hier, DT, Schedule::Synchronized(ProlongOrder::Ppm));
        }
        let [parent, child] = &hier.levels[..] else {
            unreachable!()
        };
        assert_eq!((parent.state.time, child.state.time), (2.0 * DT, 2.0 * DT));
        assert_transfer_invariants(
            &parent.state,
            &child.state,
            parent.coverage.as_ref().unwrap(),
            "synchronized RK3",
        );
    }
}
