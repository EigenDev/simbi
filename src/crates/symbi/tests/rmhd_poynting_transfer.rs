// =============================================================================
// rmhd_poynting_transfer.rs
//
// the poynting energy-flux transfer of the 2.5D relativistic magnetized gas
// moves each face's energy flux onto the corner electric field the
// constrained-transport curl integrates:
//   x face: F_tau = F_R - (Ebar - E_R) B_y*,  y face: F_tau = F_R + (Ebar - E_R) B_x*
// with F_R the face's riemann energy flux, Ebar the mean of the face's two
// corner fields of the stage's own edge field (ahead of the RK2 average), E_R
// the face's own field from its induction flux (-F_x(B_y) on x faces, +F_y(B_x)
// on y faces) and B* the tangential field its HLLE fan resolves.
// - after the edge phase, the energy flux the update reads equals the face
//   rule evaluated on the host from the stored own edge field, induction flux,
//   resolved field and riemann flux, on every interior face of both families,
//   in forward Euler and in both RK2 stages; the transfer is nonzero on both
//   families. the stored own edge field is the stage's edge field ahead of
//   the RK2 average, bit for bit.
// - a first-order correction raised on one cell rebuilds the transfer from
//   the final edge field: the face rule holds again on every face, every
//   face outside the flag's reach keeps its high-order energy flux bit for
//   bit, and replaced and standing faces of both families move. in the first
//   stage the stored edge field, the face field and the conserved density and
//   momentum equal the run without the transfer bit for bit, and the energy
//   differs.
// - a uniform moving state stays bit-for-bit unchanged, as without the
//   transfer.
// - the kernel set refuses HLLC, and the stage's flux
//   sweep refuses a store without the transfer's fields, each by name.
// the smooth periodic fixture carries v of size 0.2 and B of size 0.5 with
// each face component a function of its transverse coordinate alone, so the
// face field is divergence free.
//
// run: cargo test -p symbi --test rmhd_poynting_transfer
// =============================================================================

use std::f64::consts::PI;
use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::driver::{StageStorage, StepPlan};
use symbi_sim::stage::{StageArgs, fold_stage, fold_stage_from_correction, fold_stage_through_mark};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = RmhdSubstrateKernelSet<HostMemory, f64, 2>;
type Scalar2 = symbi_grid::Field<f64, 2, HostMemory>;

const N: usize = 16;
const GAMMA: f64 = 4.0 / 3.0;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const DT: f64 = 2.0e-3;
const TROUBLED: [isize; 2] = [7, 9];
/// the host and the kernel each evaluate the face rule in three rounded operations (the corner
/// sum, the gap, the product; the halving and the negation are exact), so each lies within
/// 2 eps of the exact rule on the operand scale (|E_0| + |E_1| + |F_B|) |B*|; the stored flux
/// adds one rounding of |F_tau| and the host difference one of |F_tau - F_R|. the carried and
/// the host transfers differ by at most 5 eps of the scale `FaceTransfer::scale`.
const ROUNDING: f64 = 8.0 * f64::EPSILON;

/// the smooth fixture, with the transfer's fields allocated when `with_fields` holds
fn fixture(ts: Timestepping, with_fields: bool) -> Sim {
    periodic_flow(ts, with_fields, 0.0, 0.2)
}

fn periodic_flow(ts: Timestepping, with_fields: bool, drift: f64, amplitude: f64) -> Sim {
    let h = 1.0 / N as f64;
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([N, N])
        .spacing([h, h])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(ts)
        .allocate()
        .expect("sim")
        .set_initial(|[x, y]| {
            let v = Tensor::new([
                drift - amplitude * (2.0 * PI * y).sin(),
                drift + amplitude * (2.0 * PI * x).sin(),
                0.0,
            ]);
            MhdPrim::new(
                Prim::adiabatic(Density(1.0), v, Pressure(1.0)),
                Tensor::new([-0.5 * (2.0 * PI * y).sin(), 0.5 * (4.0 * PI * x).sin(), 0.0]),
            )
        })
        // each face component depends on its transverse coordinate alone: divergence free
        .seed_faces(|axis, [x, y]| match axis {
            0 => -0.5 * (2.0 * PI * y).sin(),
            _ => 0.5 * (4.0 * PI * x).sin(),
        })
        .build();
    if with_fields {
        let allocated = sim.geom.allocated.clone();
        sim.fields.mhd.as_mut().expect("mhd fields").alloc_poynting(&allocated).expect("poynting fields");
    }
    sim
}

fn build(ts: Timestepping) -> Sim {
    fixture(ts, true)
}

fn kernels(sim: &Sim, transfer: bool) -> Kernels {
    let k = Kernels::new(GAMMA, CFL, THETA, &sim.geom.allocated)
        .with_solver(Solver::Hlle)
        .expect("the HLLE solver")
        .ct_method(CtMethod::Contact);
    if transfer { k.with_poynting_energy_flux().expect("the fixture lies in the transfer's scope") } else { k }
}

fn bits(field: &Scalar2) -> Vec<u64> {
    let view = field.view();
    field.domain().iter().map(|c| view.at(c).to_bits()).collect()
}

/// the energy flux of sweep `dir` on its interior faces, in the order of `interior.extend`
fn face_bits(sim: &Sim, dir: usize) -> Vec<u64> {
    let view = sim.fields.flux[dir].nrg_field().expect("energy flux").view();
    sim.geom.interior.extend(dir, 0, 1).iter().map(|c| view.at(c).to_bits()).collect()
}

fn args(ts: Timestepping, index: usize) -> StageArgs {
    let stages = ts.stages();
    StageArgs {
        injection_weight: 1.0,
        ..StepPlan::new(stages, StageStorage::Separate).stage(index, DT).args
    }
}

/// `sim` advanced through every stage ahead of `stage`, ready to fold it
fn open_stage<'s>(sim: &'s mut Sim, k: &Kernels, ts: Timestepping, stage: usize) -> &'s Sim {
    sim.dt = DT;
    let sim = &*sim;
    k.c2p(sim);
    k.ghost_fill(sim);
    if ts.stages().len() > 1 {
        k.snapshot(sim);
    }
    for earlier in 0..stage {
        let _ = fold_stage(sim, k, args(ts, earlier), &mut |_| {});
    }
    sim
}

/// one interior face of sweep `dir` at `at`: the transfer the face rule gives on the host, the
/// transfer the flux arrays carry (`flux.nrg - face_nrg`) and the operand scale of the rule
struct FaceTransfer {
    dir: usize,
    at: [isize; 2],
    rule: f64,
    carried: f64,
    scale: f64,
}

/// the face rule on the host over the interior faces of both sweeps, with the own edge field
/// and its scale at a corner given by `own`
fn transfers(sim: &Sim, own: &dyn Fn([isize; 2]) -> (f64, f64)) -> Vec<FaceTransfer> {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let p = mhd.poynting.as_ref().expect("poynting fields");
    let mut out = Vec::new();
    for dir in 0..2 {
        let tangential = 1 - dir;
        let flux = sim.fields.flux[dir].nrg_field().expect("energy flux").view();
        let riemann = p.face_nrg[dir].view();
        let induction = mhd.bflux[dir][tangential].view();
        let resolved = p.face_mag[dir][tangential].view();
        for c in sim.geom.interior.extend(dir, 0, 1).iter() {
            let next = if dir == 0 { [c[0], c[1] + 1] } else { [c[0] + 1, c[1]] };
            let ((e0, s0), (e1, s1)) = (own(c), own(next));
            let (fb, bs, f, r) = (*induction.at(c), *resolved.at(c), *flux.at(c), *riemann.at(c));
            assert!([e0, e1, fb, bs, f, r].iter().all(|x| x.is_finite()), "nonfinite operand at face {dir} {c:?}");
            let rule = if dir == 0 { -((0.5 * (e0 + e1) + fb) * bs) } else { (0.5 * (e0 + e1) - fb) * bs };
            let scale = (s0 + s1 + fb.abs()) * bs.abs() + f.abs() + r.abs();
            out.push(FaceTransfer { dir, at: c, rule, carried: f - r, scale });
        }
    }
    out
}

fn assert_rule_holds(faces: &[FaceTransfer], label: &str) {
    for f in faces {
        assert!(
            (f.rule - f.carried).abs() <= ROUNDING * f.scale,
            "{label}: face {} {:?} carries {:e}, the rule gives {:e} (bound {:e})",
            f.dir,
            f.at,
            f.carried,
            f.rule,
            ROUNDING * f.scale
        );
    }
    for dir in 0..2 {
        let family: Vec<&FaceTransfer> = faces.iter().filter(|f| f.dir == dir).collect();
        let largest = family.iter().map(|f| f.rule.abs()).fold(0.0, f64::max);
        let gap = family.iter().map(|f| (f.rule - f.carried).abs() / (f64::EPSILON * f.scale)).fold(0.0, f64::max);
        println!("{label}: sweep {dir}, {} faces: largest transfer {largest:e}, largest gap {gap:.3} eps of the operand scale", family.len());
        assert!(largest > 1.0e-6, "{label}: the largest transfer of sweep {dir} is {largest:e}; the rule is tested on nothing");
    }
}

/// the stored own edge field at a corner with its magnitude
fn stored_own(sim: &Sim) -> impl Fn([isize; 2]) -> (f64, f64) + '_ {
    let own = sim.fields.mhd.as_ref().expect("mhd fields").poynting.as_ref().expect("poynting fields").efield_own[0].view();
    move |c| {
        let e = *own.at(c);
        (e, e.abs())
    }
}

/// whether the edge at corner `c` touches the flagged cell: the four cells `c`, `c - e_x`,
/// `c - e_y`, `c - e_x - e_y`
fn edge_flagged(c: [isize; 2]) -> bool {
    [[-1, -1], [0, -1], [-1, 0], [0, 0]].iter().any(|o| [c[0] + o[0], c[1] + o[1]] == TROUBLED)
}

/// the own edge field the redo rebuilds the transfer from: on a flagged edge the first-order
/// field, which the stored edge field holds in the first stage and the corrector holds averaged
/// with the predictor's (recovered as `2 E - E_1`, exact up to one rounding of `2|E| + |E_1|`);
/// on every other edge the saved high-order own field
fn rebuilt_own(sim: &Sim, stage: usize) -> impl Fn([isize; 2]) -> (f64, f64) + '_ {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let (stored, predictor) = (mhd.efield[0].view(), mhd.efield_n[0].view());
    let saved = stored_own(sim);
    move |c| {
        if !edge_flagged(c) {
            saved(c)
        } else if stage == 0 {
            (*stored.at(c), stored.at(c).abs())
        } else {
            let (e, e1) = (*stored.at(c), *predictor.at(c));
            (2.0 * e - e1, 2.0 * e.abs() + e1.abs())
        }
    }
}

/// the stored own edge field is the stage's edge field ahead of the RK2 average: equal to the
/// stored edge field in the first stage, and in the corrector the field whose average with the
/// predictor's is the stored one, bit for bit
fn assert_own_field_precedes_the_average(sim: &Sim, stage: usize, label: &str) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let own = &mhd.poynting.as_ref().expect("poynting fields").efield_own[0];
    let (o, e, e1) = (own.view(), mhd.efield[0].view(), mhd.efield_n[0].view());
    let mut distinct = 0usize;
    for c in mhd.efield[0].domain().iter() {
        let expected = if stage == 0 { *o.at(c) } else { 0.5 * (*o.at(c) + *e1.at(c)) };
        assert_eq!(e.at(c).to_bits(), expected.to_bits(), "{label}: corner {c:?} stores {:e}, the own field gives {expected:e}", e.at(c));
        distinct += usize::from(o.at(c).to_bits() != e.at(c).to_bits());
    }
    if stage > 0 {
        assert!(distinct > 0, "{label}: the own field equals the averaged one on every edge; the stage cannot tell them apart");
    }
}

fn assert_stage_carries_the_rule(ts: Timestepping, stage: usize, label: &str) {
    let mut store = build(ts);
    let k = kernels(&store, true);
    let sim = open_stage(&mut store, &k, ts, stage);
    let troubled = fold_stage_through_mark(sim, &k, args(ts, stage), &mut |_| {});
    assert_eq!(troubled, 0, "{label}: the smooth state tripped the correction by itself");
    assert_own_field_precedes_the_average(sim, stage, label);
    assert_cell_energy(sim, ts, stage);
    assert_rule_holds(&transfers(sim, &stored_own(sim)), label);
}

#[test]
fn energy_flux_carries_the_face_rule_forward_euler() {
    assert_stage_carries_the_rule(Timestepping::Euler, 0, "forward euler");
}

#[test]
fn energy_flux_carries_the_face_rule_rk2_predictor() {
    assert_stage_carries_the_rule(Timestepping::Rk2, 0, "rk2 predictor");
}

#[test]
fn energy_flux_carries_the_face_rule_rk2_corrector() {
    assert_stage_carries_the_rule(Timestepping::Rk2, 1, "rk2 corrector");
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Reach {
    /// a cell of the face is flagged: the gas splice replaces its riemann flux
    Replaced,
    /// the face keeps its riemann flux and a corner of it is a flagged edge
    Standing,
    Outside,
}

/// the reach of the flag at `TROUBLED` on face `c` of sweep `dir`, between cells `c - e_dir` and
/// `c`, with corners `c` and `c + e_t` along the tangential axis `t`
fn reach(dir: usize, c: [isize; 2]) -> Reach {
    let below = if dir == 0 { [c[0] - 1, c[1]] } else { [c[0], c[1] - 1] };
    let next = if dir == 0 { [c[0], c[1] + 1] } else { [c[0] + 1, c[1]] };
    if c == TROUBLED || below == TROUBLED {
        Reach::Replaced
    } else if edge_flagged(c) || edge_flagged(next) {
        Reach::Standing
    } else {
        Reach::Outside
    }
}

/// the stage folded to the mark, the flag raised on `TROUBLED`, the stage completed; returns the
/// high-order energy flux of each sweep at the mark
fn complete_with_flag<'s>(sim: &'s mut Sim, k: &Kernels, ts: Timestepping, stage: usize) -> (&'s Sim, [Vec<u64>; 2]) {
    let sim = open_stage(sim, k, ts, stage);
    let troubled = fold_stage_through_mark(sim, k, args(ts, stage), &mut |_| {});
    assert_eq!(troubled, 0, "the smooth state tripped the correction by itself");
    let high_order = [face_bits(sim, 0), face_bits(sim, 1)];
    *sim.workspace.fofc_flag.view_mut().at_mut(TROUBLED) = 1.0;
    let _ = fold_stage_from_correction(sim, k, args(ts, stage), false, &mut |_| {});
    (sim, high_order)
}

/// the stored edge field, the face field, and the conserved density and momentum of a store
fn induction_and_mass_bits(sim: &Sim) -> Vec<u64> {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let mut out = bits(&mhd.efield[0]);
    for dd in 0..2 {
        out.extend(bits(&mhd.bface.b[dd]));
    }
    out.extend(bits(&sim.fields.cons.den));
    for kk in 0..3 {
        out.extend(bits(&sim.fields.cons.mom[kk]));
    }
    out
}

fn assert_redo_rebuilds_the_transfer(ts: Timestepping, stage: usize, label: &str) {
    let mut store = build(ts);
    let k = kernels(&store, true);
    let (sim, high_order) = complete_with_flag(&mut store, &k, ts, stage);
    assert_rule_holds(&transfers(sim, &rebuilt_own(sim, stage)), label);
    let stale = transfers(sim, &stored_own(sim));
    assert!(
        stale.iter().any(|face| (face.rule - face.carried).abs() > ROUNDING * face.scale),
        "{label}: the saved high-order corners also explain the corrected energy"
    );
    assert_cell_energy(sim, ts, stage);
    for dir in 0..2 {
        let after = face_bits(sim, dir);
        let mut moved = [0usize; 2];
        for (index, c) in sim.geom.interior.extend(dir, 0, 1).iter().enumerate() {
            let differs = after[index] != high_order[dir][index];
            match reach(dir, c) {
                Reach::Replaced => moved[0] += usize::from(differs),
                Reach::Standing => moved[1] += usize::from(differs),
                Reach::Outside => assert!(!differs, "{label}: face {dir} {c:?} lies outside the flag's reach and its energy flux moved"),
            }
        }
        println!("{label}: sweep {dir}: (replaced, standing) faces whose energy flux moved {moved:?}");
        assert!(moved[0] > 0 && moved[1] > 0, "{label}: sweep {dir} moved (replaced, standing) = {moved:?}; the redo rebuilt nothing there");
    }
    if stage == 0 {
        // the first stage starts from one state with and without the transfer, and the transfer
        // writes the energy flux alone
        let on = induction_and_mass_bits(sim);
        let energy_on = bits(sim.fields.cons.nrg_field().expect("energy"));
        let mut twin = fixture(ts, false);
        let k_off = kernels(&twin, false);
        let (off, _) = complete_with_flag(&mut twin, &k_off, ts, stage);
        assert!(on == induction_and_mass_bits(off), "{label}: the edge field, face field, density or momentum differs from the run without the transfer");
        assert!(energy_on != bits(off.fields.cons.nrg_field().expect("energy")), "{label}: the transfer left the energy as without it");
    }
}

#[test]
fn redo_rebuilds_the_transfer_forward_euler() {
    assert_redo_rebuilds_the_transfer(Timestepping::Euler, 0, "forward euler");
}

#[test]
fn redo_rebuilds_the_transfer_rk2_predictor() {
    assert_redo_rebuilds_the_transfer(Timestepping::Rk2, 0, "rk2 predictor");
}

#[test]
fn redo_rebuilds_the_transfer_rk2_corrector() {
    assert_redo_rebuilds_the_transfer(Timestepping::Rk2, 1, "rk2 corrector");
}

/// a uniform state moving at v = (0.3, -0.2) through B = (1, 1.2): every face of a family
/// carries the same operands, so the flux differences vanish and the state stays bit-for-bit
/// unchanged under both automatic and preallocated storage
#[test]
fn uniform_moving_state_is_unchanged_bit_for_bit() {
    let state = |sim: &Sim| {
        let mut out = bits(&sim.fields.cons.den);
        out.extend(bits(sim.fields.cons.nrg_field().expect("energy")));
        for kk in 0..3 {
            out.extend(bits(&sim.fields.cons.mom[kk]));
        }
        out
    };
    let run = |transfer: bool| -> Vec<u64> {
        let h = 1.0 / N as f64;
        let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
            .cells([N, N])
            .spacing([h, h])
            .boundaries(Boundaries::uniform(BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim")
            .set_initial(|_| {
                MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new([0.3, -0.2, 0.0]), Pressure(0.5)), Tensor::new([1.0, 1.2, 0.0]))
            })
            .seed_faces(|axis, _| if axis == 0 { 1.0 } else { 1.2 })
            .build();
        if transfer {
            let allocated = sim.geom.allocated.clone();
            sim.fields.mhd.as_mut().expect("mhd fields").alloc_poynting(&allocated).expect("poynting fields");
        }
        let before = state(&sim);
        let k = kernels(&sim, transfer);
        evolve(&mut sim, &k, 0.5).expect("evolve");
        assert!((sim.time - 0.5).abs() < 1.0e-12 && sim.iteration >= 10, "the run stopped at t = {} after {} steps", sim.time, sim.iteration);
        let after = state(&sim);
        assert!(before == after, "transfer {transfer}: the uniform state moved");
        after
    };
    assert!(run(true) == run(false), "storage selection changed a uniform moving state");
}

#[test]
fn kernel_set_refuses_hllc_energy_transfer() {
    let sim = build(Timestepping::Rk2);
    let refused = Kernels::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(Solver::Hllc).expect("the HLLC solver").with_poynting_energy_flux();
    let reason = refused.err().expect("the transfer admitted the HLLC solver");
    assert!(reason.contains("refuses the Hllc solver"), "the refusal names {reason}");
}

#[test]
#[should_panic(expected = "refuses a store without its fields")]
fn stage_refuses_a_store_without_its_fields() {
    let mut store = fixture(Timestepping::Euler, false);
    let k = kernels(&store, true);
    let sim = open_stage(&mut store, &k, Timestepping::Euler, 0);
    let _ = fold_stage(sim, &k, args(Timestepping::Euler, 0), &mut |_| {});
}

#[test]
fn edge_and_update_require_their_own_versions_of_the_face_flux() {
    use symbi_sim::stage::{FieldSet, PhaseKind};
    use symbi_sim::stage_readiness::{Part, Version, gates_of, held_before, ready_at_its_place};

    let sim = build(Timestepping::Rk2);
    let k = kernels(&sim, true);
    let plan = k.stage_pipeline(&sim);
    let gates = gates_of(&sim, &k);
    let edge = k.efield_inputs(&sim).unwrap();
    let update = k.godunov_inputs(&sim).unwrap();
    assert!(edge.iter().any(|i| i.field == FieldSet::RIEMANN_FACE));
    assert!(edge.iter().any(|i| i.field == FieldSet::FLUX));
    let mut stale = *update.iter().find(|i| i.field == FieldSet::FLUX).unwrap();
    assert_eq!(stale.version, Version::After(PhaseKind::Efield));
    stale.version = Version::After(PhaseKind::Flux);
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(plan, gates, PhaseKind::Efield, &edge, stage), Ok(()));
        assert_eq!(ready_at_its_place(plan, gates, PhaseKind::Godunov, &update, stage), Ok(()));
        assert!(ready_at_its_place(plan, gates, PhaseKind::Godunov, &[stale], stage).is_err());
        let grid = fixture(Timestepping::Rk2, false);
        let plain = kernels(&grid, false);
        assert_eq!(ready_at_its_place(plain.stage_pipeline(&grid), gates, PhaseKind::Godunov, &[stale], stage), Ok(()));
    }
    assert!(gates.fofc);
    for field in [FieldSet::FLUX, FieldSet::EMF] {
        assert_eq!(held_before(plan, gates, PhaseKind::ChiUpdate, field, Part::Interior), Version::After(PhaseKind::Fofc));
    }
}

fn gas_and_induction(sim: &Sim) -> Vec<u64> {
    let mut state = induction_and_mass_bits(sim);
    state.extend(bits(sim.fields.cons.nrg_field().unwrap()));
    for dd in 0..2 {
        state.extend(face_bits(sim, dd));
    }
    state
}

#[test]
fn rejected_corrector_replays_the_same_transfer_as_a_clean_half_step() {
    use symbi::sim::evolve::step_once;

    let run = |reject: bool| {
        let mut sim = build(Timestepping::Rk2);
        let k = kernels(&sim, true);
        k.c2p(&sim);
        k.ghost_fill(&sim);
        if reject {
            sim.workspace.unrecoverable_once.lock().unwrap().push((0, 1, TROUBLED, false));
        }
        step_once(&mut sim, &k, if reject { DT * 2.0 } else { DT });
        assert_eq!(sim.dt, DT, "the injected failure must reduce the accepted step exactly once");
        let fired = sim.workspace.unrecoverable_once.lock().unwrap();
        if reject {
            assert_eq!(&*fired, &[(0, 1, TROUBLED, true)]);
        } else {
            assert!(fired.is_empty());
        }
        drop(fired);
        assert_rule_holds(&transfers(&sim, &stored_own(&sim)), "accepted step");
        gas_and_induction(&sim)
    };
    assert!(run(true) == run(false), "the retry retained a rejected value");
}

/// overwrite the discarded attempt's four scratch groups, including the saved
/// high-order transverse field that a correction reads outside its mask.
fn poison_transfer(sim: &Sim) {
    let p = sim.fields.mhd.as_ref().unwrap().poynting.as_ref().unwrap();
    let poison = |field: &Scalar2| {
        for cell in field.domain().iter() {
            field.view_mut().set(cell, f64::NAN);
        }
    };
    for dd in 0..2 {
        for kk in 0..3 {
            poison(&p.face_mag[dd][kk]);
            poison(&p.face_mag_ho[dd][kk]);
        }
        poison(&p.face_nrg[dd]);
        poison(&p.efield_own[dd]);
    }
}

#[test]
fn a_corrected_replay_rebuilds_every_transfer_operand_after_restore() {
    use symbi_sim::stage::StageOutcome;

    let ts = Timestepping::Rk2;
    let mut retried = build(ts);
    let k = kernels(&retried, true);
    k.c2p(&retried);
    k.ghost_fill(&retried);
    k.snapshot_retry(&retried);
    retried.workspace.unrecoverable_once.lock().unwrap().push((0, 0, TROUBLED, false));
    retried.dt = DT * 2.0;
    k.snapshot(&retried);
    let stage = StageArgs { dt: 2.0 * DT, ..args(ts, 0) };
    let outcome = fold_stage(&retried, &k, stage, &mut |_| {});
    assert_eq!(outcome, StageOutcome::RetryStep);
    let p = retried.fields.mhd.as_ref().unwrap().poynting.as_ref().unwrap();
    for field in [&p.face_mag[0][1], &p.face_mag_ho[0][1], &p.face_nrg[0], &p.efield_own[0]] {
        assert!(field.domain().iter().any(|cell| {
            let value = *field.view().at(cell);
            value.is_finite() && value != 0.0
        }), "the rejected attempt left an operand unwritten");
    }
    k.restore_step(&retried);
    poison_transfer(&retried);
    let mut clean = build(ts);
    let reference = kernels(&clean, true);
    let (replay, _) = complete_with_flag(&mut retried, &k, ts, 0);
    let (expected, _) = complete_with_flag(&mut clean, &reference, ts, 0);
    assert_rule_holds(&transfers(replay, &rebuilt_own(replay, 0)), "corrected replay");
    assert!(gas_and_induction(replay) == gas_and_induction(expected), "a discarded transfer leaked into the corrected replay");
}

#[test]
fn an_explicit_transfer_has_storage_on_the_root_and_each_child() {
    use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};

    for scheme in [Timestepping::Rk2, Timestepping::Euler, Timestepping::Rk3] {
        let sim = fixture(scheme, false);
        let k = kernels(&sim, true);
        let patch = RefinementRegion { x_lo: [0.25; 2], x_hi: [0.75; 2] };
        let hierarchy = Hierarchy::with_refinement(sim, k, &[patch], ProlongOrder::Plm, |s| kernels(s, true)).unwrap();
        assert_eq!(hierarchy.levels.len(), 2);
        for level in &hierarchy.levels {
            assert!(level.state.fields.mhd.as_ref().unwrap().poynting.is_some());
            assert_eq!(level.state.timestepping, scheme);
        }
    }
}

#[test]
fn a_parent_and_child_must_share_one_energy_flux() {
    use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};

    for coarse_transfer in [true, false] {
        let sim = fixture(Timestepping::Rk2, false);
        let root = kernels(&sim, coarse_transfer);
        let patch = RefinementRegion { x_lo: [0.25; 2], x_hi: [0.75; 2] };
        let result = Hierarchy::with_refinement(sim, root, &[patch], ProlongOrder::Plm, |s| {
            kernels(s, !coarse_transfer)
        });
        let error = result.err().expect("mixed energy fluxes on a refinement boundary");
        assert!(error.detail.contains("parent and child"), "{error}");
    }
}

#[test]
fn the_march_transports_out_of_plane_state_on_the_plane() {
    for magnetic in [false, true] {
        let mut sim = build(Timestepping::Rk2);
        let k = kernels(&sim, true);
        let store = &*sim;
        let component = if magnetic {
            &store.fields.mhd.as_ref().unwrap().bcell.b[2]
        } else {
            &store.fields.cons.mom[2]
        };
        component.view_mut().set(TROUBLED, 1e-4);
        evolve(&mut sim, &k, DT).expect("2D magnetic march with a transverse component");
        assert_eq!(sim.time, DT);
        let mhd = sim.fields.mhd.as_ref().unwrap();
        let field = if magnetic { &mhd.bcell.b[2] } else { &sim.fields.cons.mom[2] };
        let view = field.view();
        let mut moved = false;
        for cell in sim.geom.interior.iter() {
            assert!(view.at(cell).is_finite());
            moved |= cell != TROUBLED && view.at(cell).abs() > 1e-12;
        }
        assert!(moved, "the transverse perturbation must reach a neighbor");
    }
}

/// each interior cell takes the divergence of the shared flux, including the
/// cells across a corrected face. the forward-error allowance covers four
/// flux products, their sums and the RK blend against the stored total energy.
fn assert_cell_energy(sim: &Sim, ts: Timestepping, stage: usize) {
    let a = args(ts, stage);
    let entry = sim.stage_input().nrg_field().unwrap().view();
    let initial = sim.workspace.u_n.nrg_field().unwrap().view();
    let energy = sim.fields.cons.nrg_field().unwrap().view();
    let fx = sim.fields.flux[0].nrg_field().unwrap().view();
    let fy = sim.fields.flux[1].nrg_field().unwrap().view();
    let mut changed = 0;
    let mut net = 0.0;
    let mut magnitude = 0.0;
    let [x, y] = TROUBLED;
    for cell in sim.geom.interior.iter() {
        let [ii, jj] = cell;
        let faces = [*fx.at(cell), -*fx.at([ii + 1, jj]), *fy.at(cell), -*fy.at([ii, jj + 1])];
        let before = *entry.at(cell);
        let base = if a.a0 == 0.0 { 0.0 } else { a.a0 * initial.at(cell) };
        let expected = base + a.ac * (before + a.dt * N as f64 * faces.iter().sum::<f64>());
        let scale = base.abs() + a.ac * (before.abs() + a.dt * N as f64 * faces.iter().map(|f| f.abs()).sum::<f64>());
        let actual = *energy.at(cell);
        assert!((actual - expected).abs() <= 32.0 * f64::EPSILON * scale, "{cell:?}: energy {actual:e}, expected {expected:e}");
        changed += usize::from(actual != before);
        if (ii - x).abs() <= 2 && (jj - y).abs() <= 2 {
            net += actual - (base + a.ac * before);
            magnitude += actual.abs() + scale;
        }
    }
    assert!(changed > 0, "the step transported no energy");
    // the 5 by 5 patch encloses the correction. only its four sides
    // contribute to the sum, with low faces carrying energy inward.
    let mut perimeter = 0.0;
    for offset in -2..=2 {
        perimeter += fx.at([x - 2, y + offset]) - fx.at([x + 3, y + offset]);
        perimeter += fy.at([x + offset, y - 2]) - fy.at([x + offset, y + 3]);
    }
    let transport = a.ac * a.dt * N as f64 * perimeter;
    let rounding = 64.0 * f64::EPSILON * magnitude;
    assert!(transport.abs() > rounding, "unresolved perimeter transport");
    assert!((net - transport).abs() <= rounding, "patch gained {net:e}, perimeter supplied {transport:e}");
}

#[path = "rmhd_poynting_transfer/rk3.rs"]
mod rk3;

#[test]
fn magnetic_twist_responds_continuously_to_a_uniform_drift() {
    fn step(drift: f64) -> Vec<[f64; 3]> {
        let h = 1.0 / N as f64;
        let dt = 1.0 / 512.0;
        let field = |[x, y]: [f64; 2]| {
            [
                0.4 - 0.15 * (2.0 * PI * y).sin(),
                -0.2 + 0.12 * (4.0 * PI * x).cos(),
                0.0,
            ]
        };
        let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
            .cells([N, N])
            .origin([-0.5; 2])
            .spacing([h, h])
            .boundaries(Boundaries::uniform(BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk3)
            .allocate()
            .unwrap()
            .set_initial(|x| {
                MhdPrim::new(
                    Prim::adiabatic(
                        Density(1.0),
                        Tensor::new([drift, 0.5 * drift, 0.0]),
                        Pressure(1.0),
                    ),
                    Tensor::new(field(x)),
                )
            })
            .seed_faces(|dd, x| field(x)[dd])
            .build();
        let domain = sim.geom.allocated.clone();
        sim.fields
            .mhd
            .as_mut()
            .unwrap()
            .alloc_poynting(&domain)
            .unwrap();
        let k = kernels(&sim, true);
        assert!(
            sim.geom
                .interior
                .iter()
                .all(|c| drift * sim.fields.cons.mom[0].at(c) > 0.0)
        );
        evolve(&mut sim, &k, dt).unwrap();
        assert_eq!((sim.iteration, sim.time), (1, dt));
        assert_eq!(k.recovery_status(&sim), 0);
        let m = sim.fields.mhd.as_ref().unwrap();
        sim.geom
            .interior
            .iter()
            .map(|c| {
                [
                    *sim.fields.cons.nrg_field().unwrap().at(c),
                    *m.bface[0].at(c),
                    *m.bface[1].at(c),
                ]
            })
            .collect()
    }
    let response = |exponent| {
        let v = 2.0f64.powi(exponent);
        let a = step(v);
        let b = step(-v);
        assert_eq!((a.len(), b.len()), (N * N, N * N));
        let mut peak = [0.0f64; 3];
        for (l, r) in a.iter().zip(b) {
            for jj in 0..3 {
                let diff = (l[jj] - r[jj]).abs();
                assert!(diff.is_finite());
                peak[jj] = peak[jj].max(diff);
            }
        }
        peak
    };
    // a drift reduction of 2^40 separates a finite limiting jump from a
    // continuous response even with a large safety margin for roundoff.
    let coarse = response(-20);
    let fine = response(-60);
    assert!(coarse.iter().all(|x| *x > 1e-10), "inert twist {coarse:?}");
    assert!(
        fine.iter().zip(coarse).all(|(x, y)| *x * 1024.0 < y),
        "drift gap {coarse:?} -> {fine:?}"
    );
}

#[path = "support/continuous_contact.rs"]
mod continuous_contact;

// evaluate the four directional blends directly from face data. the
// transition width uses the geometric mean of lab densities and each
// direction's outer signal speeds. vary the third velocity independently.
#[test]
fn continuous_edge_matches_the_four_local_fans() {
    let ts = Timestepping::Rk3;
    let mut s = build(ts);
    let k = kernels(&s, true);
    let sim = open_stage(&mut s, &k, ts, 0);

    continuous_contact::check(sim, &k, f64::EPSILON);
}
