// =============================================================================
// carrier_oracle.rs
//
// the carrier oracle: a kernel test whose reference is one carrier-generic physics
// source run natively at S = f64, so the expected values come from the physics itself.
// the adiabatic c2p builder traces symbi-hydro's `Cons::to_primitive` at S = Gv; that
// same physics source runs at S = f64 and the Gv kernel (traced -> lowered -> CPU
// interpreted) must reproduce it. it catches any trace/lower/interp divergence, and it
// deletes the duplicated expected-value math the hand-written tests carry.
//
// two flavors:
//   - round-trip:  prim --to_conserved (f64)--> cons --c2p (Gv kernel)--> prim'   ;  prim' == prim
//   - equivalence: cons --to_primitive (f64)--> prim_ref   ==   cons --c2p (Gv kernel)--> prim
// =============================================================================

mod harness;
use harness::{KernelRun, Out};

use symbi_algebra::FaceNormal;
use symbi_algebra::Tensor;
use symbi_discretize::{
    Coords, EosArm, Recon, Spacetime, Spacing, adiabatic_c2p_gv, adiabatic_flux_gv,
    adiabatic_hllc_flux_gv, imhd_c2p_gv, imhd_flux_gv, imhd_hlld_flux_gv, imhd_wave_speed_map_gv,
    iso_c2p_gv, iso_flux_gv, iso_wave_speed_map_gv, nmhd_c2p_gv, nmhd_flux_gv, nmhd_hllc_flux_gv,
    nmhd_hlld_flux_gv, nmhd_wave_speed_map_gv, rhd_c2p_gv, rhd_flux_gr_gv, rhd_flux_gv,
    rhd_hllc_flux_gv, rhd_wave_speed_map_gv, rmhd_c2p_gv, rmhd_flux_gv, rmhd_hllc_flux_gv,
    rmhd_hlld_flux_gv, rmhd_wave_speed_map_gv,
};
use symbi_hydro::dissipation::ShockwaveLimiter;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{IsoMhdCons, IsoMhdPrim, MhdCons, MhdPrim};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, EnergyDensity, Pressure, SoundSpeedSquared};
use symbi_hydro::regime::Regime;
use symbi_hydro::rhd::Rhd;
use symbi_hydro::riemann::{hllc, hllc_rhd, hllc_rmhd, hlld_rmhd, hlle};
use symbi_hydro::rmhd::{Rmhd, rmhd_magnetosonic_cfl_speeds};
use symbi_hydro::state::PrimG;
use symbi_hydro::state::{Cons, Prim};
use symbi_ir::{KernelProgram, MeshScalar};

const N: usize = 6;
const GAMMA: f64 = 1.4;
const NCOMP: usize = 2; // carry a transverse velocity component (c2p is pointwise; grid is 1D)

const EOS: IdealGas<f64> = IdealGas { gamma: GAMMA };

// a smooth family of admissible primitive states across the grid (rho, pre > 0).
fn prim_at(i: usize) -> Prim<f64, NCOMP> {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.1 + 0.05 * x;
    vel[1] = -0.2 + 0.03 * x;
    Prim::adiabatic(Density(1.0 + 0.1 * x), vel, Pressure(0.5 + 0.15 * x))
}

// the conserved state that prim_at(i) maps to, via the native f64 physics (the single source).
fn cons_at(i: usize) -> Cons<f64, NCOMP> {
    prim_at(i).to_conserved(&EOS)
}

#[test]
fn adiabatic_c2p_round_trips_against_native_physics() {
    // reference = the input prim; impl = native p2c then the Gv c2p kernel. zero expected algebra.
    let out = KernelRun::new(adiabatic_c2p_gv::<NCOMP>())
        .grid([N])
        .field_with("cons_den", |c| cons_at(c[0]).den())
        .field_with("cons_mom_0", |c| cons_at(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| cons_at(c[0]).mom()[1])
        .field_with("cons_nrg", |c| cons_at(c[0]).nrg())
        .scalars(&[("gamma", GAMMA)])
        .run();

    for i in 0..N {
        let p = prim_at(i);
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_pre", p.pre()),
            ],
            1e-12,
        );
    }
}

#[test]
fn adiabatic_c2p_matches_native_carrier() {
    // reference = native f64 c2p of an arbitrary admissible cons; impl = the Gv kernel. the
    // expected prim is the physics fn itself at S = f64.
    fn cons_raw(i: usize) -> Cons<f64, NCOMP> {
        let x = i as f64;
        let mut mom = Tensor::zeros();
        mom[0] = 0.3 + 0.1 * x;
        mom[1] = -0.15 + 0.05 * x;
        Cons::adiabatic(Density(1.2 + 0.2 * x), mom, EnergyDensity(2.0 + 0.3 * x))
    }

    let out = KernelRun::new(adiabatic_c2p_gv::<NCOMP>())
        .grid([N])
        .field_with("cons_den", |c| cons_raw(c[0]).den())
        .field_with("cons_mom_0", |c| cons_raw(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| cons_raw(c[0]).mom()[1])
        .field_with("cons_nrg", |c| cons_raw(c[0]).nrg())
        .scalars(&[("gamma", GAMMA)])
        .run();

    for i in 0..N {
        let want = cons_raw(i).to_primitive(&EOS); // native f64 — the single-source reference
        out.expect(
            [i],
            &[
                ("prim_rho", want.rho()),
                ("prim_vel_0", want.vel()[0]),
                ("prim_vel_1", want.vel()[1]),
                ("prim_pre", want.pre()),
            ],
            1e-12,
        );
    }
}

// =============================================================================
// iso c2p — the locally-isothermal recovery: rho = den, vel = mom/den, and the
// pressure through the isothermal closure's recovery door on the externally
// prescribed per-cell `cs2` field (the temperature; the isothermal state
// carries no energy slot). the kernel reads `cons_den` / `cons_mom_{k}` /
// `cs2`; the closure enters entirely through the per-cell cs2 field.
// round-trip: a known prim -> (den, mom, cs2=pre/rho) -> the gv kernel -> the input prim.
// =============================================================================

const ISO_NCOMP: usize = 2;
// the iso eos's `cs` is irrelevant — recovery consumes the prescribed per-cell cs^2.
const ISO_EOS: Isothermal<f64> = Isothermal { cs: 0.0 };

// the iso c2p kernel's input lane: density, momentum, and the prescribed
// per-cell temperature as the typed quantity it is. the isothermal state has
// no energy slot, so no conserved struct carries the cs^2.
struct IsoC2pInput<S, const D: usize> {
    den: S,
    mom: Tensor<S, D>,
    cs2: SoundSpeedSquared<S>,
}

// a smooth family of admissible iso primitives + their prescribed per-cell sound speed.
fn iso_prim_at(i: usize) -> (Prim<f64, ISO_NCOMP>, f64) {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.15 + 0.04 * x;
    vel[1] = -0.1 + 0.02 * x;
    let rho = 1.0 + 0.1 * x;
    let cs2 = 0.6 + 0.05 * x; // the local temperature (sound-speed-squared)
    (Prim::adiabatic(Density(rho), vel, Pressure(cs2 * rho)), cs2)
}

// the kernel input at cell i: density and momentum from the primitives, the
// prescribed per-cell cs^2 alongside as its own typed lane.
fn iso_input_at(i: usize) -> IsoC2pInput<f64, ISO_NCOMP> {
    let (p, cs2) = iso_prim_at(i);
    IsoC2pInput {
        den: p.rho(),
        mom: p.vel().map(|v| v * p.rho()),
        cs2: SoundSpeedSquared(cs2),
    }
}

// the native locally-isothermal recovery: rho = den, vel = mom/rho, pressure
// through the closure's recovery-quantity door on the prescribed cs^2 — the
// same single physics source the gv builder traces.
fn iso_recover(input: &IsoC2pInput<f64, ISO_NCOMP>) -> Prim<f64, ISO_NCOMP> {
    use symbi_hydro::eos::Eos as _;
    use symbi_hydro::quantity::{Density, VelocitySquared};
    let rho = input.den;
    let vel = input.mom.map(|m| m / rho);
    let v2 = vel.dot(&vel);
    let pre = ISO_EOS.recover_pressure(Density(rho), VelocitySquared(v2), input.cs2);
    Prim::adiabatic(Density(rho), vel, Pressure(pre))
}

#[test]
fn iso_c2p_round_trips_against_native_physics() {
    // reference = the input prim; impl = the Gv iso c2p kernel on (den, mom, cs2). the builder
    // traces the native `Cons::to_primitive(&Isothermal)` itself, so this closes with zero algebra.
    let out = KernelRun::new(iso_c2p_gv::<ISO_NCOMP>())
        .grid([N])
        .field_with("cons_den", |c| iso_input_at(c[0]).den)
        .field_with("cons_mom_0", |c| iso_input_at(c[0]).mom[0])
        .field_with("cons_mom_1", |c| iso_input_at(c[0]).mom[1])
        // the typed quantity strips to its bare value only at the kernel
        // field boundary.
        .field_with("cs2", |c| iso_input_at(c[0]).cs2.0)
        .run();

    for i in 0..N {
        let p = iso_prim_at(i).0;
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_pre", p.pre()),
            ],
            1e-12,
        );
    }
}

#[test]
fn iso_c2p_matches_native_carrier() {
    // reference = the native f64 locally-isothermal recovery of an arbitrary
    // admissible input (den, mom, prescribed cs2); impl = the Gv kernel.
    // direct equivalence — the physics fn itself.
    fn input_raw(i: usize) -> IsoC2pInput<f64, ISO_NCOMP> {
        let x = i as f64;
        let mut mom = Tensor::zeros();
        mom[0] = 0.3 + 0.1 * x;
        mom[1] = -0.12 + 0.04 * x;
        IsoC2pInput {
            den: 1.2 + 0.2 * x,
            mom,
            cs2: SoundSpeedSquared(0.5 + 0.05 * x),
        }
    }

    let out = KernelRun::new(iso_c2p_gv::<ISO_NCOMP>())
        .grid([N])
        .field_with("cons_den", |c| input_raw(c[0]).den)
        .field_with("cons_mom_0", |c| input_raw(c[0]).mom[0])
        .field_with("cons_mom_1", |c| input_raw(c[0]).mom[1])
        .field_with("cs2", |c| input_raw(c[0]).cs2.0)
        .run();

    for i in 0..N {
        let want = iso_recover(&input_raw(i)); // recovery consumes the prescribed cs^2
        out.expect(
            [i],
            &[
                ("prim_rho", want.rho()),
                ("prim_vel_0", want.vel()[0]),
                ("prim_vel_1", want.vel()[1]),
                ("prim_pre", want.pre()),
            ],
            1e-12,
        );
    }
}

// =============================================================================
// rhd c2p — the iterative relativistic recovery (`rhd_recover` = a carrier-generic newton
// on the pressure root). the gate is a round-trip, which guarantees admissibility: a known
// admissible prim (subluminal velocity, positive pressure) -> cons via `Rhd::to_conserved::<f64>`
// -> the Gv kernel (IterateInline, count=20 == build.rs) -> the input prim. tolerance ~1e-9
// (iterative). the native reference is the input prim, and the round-trip closes through the
// `rhd_recover` the builder traces at S=Gv.
// =============================================================================

const RHD_GAMMA: f64 = 5.0 / 3.0;
const RHD_EOS: IdealGas<f64> = IdealGas { gamma: RHD_GAMMA };
const RHD_ITERS: usize = 20; // matches build.rs's baked Newton count

// a smooth family of admissible (subluminal, positive-pressure) relativistic primitives.
fn rhd_prim_at(i: usize) -> Prim<f64, 3> {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.2 + 0.05 * x; // |v| stays well below 1 across the grid
    vel[1] = -0.15 + 0.02 * x;
    vel[2] = 0.1;
    Prim::adiabatic(Density(1.0 + 0.1 * x), vel, Pressure(0.5 + 0.15 * x))
}

fn rhd_cons_at(i: usize) -> Cons<f64, 3> {
    Rhd.to_conserved(&RHD_EOS, &rhd_prim_at(i)) // native f64 p2c — the single source
}

#[test]
fn rhd_c2p_round_trips_against_native_physics() {
    let out = KernelRun::new(rhd_c2p_gv::<3>(RHD_ITERS, EosArm::IdealGamma))
        .grid([N])
        .field_with("cons_den", |c| rhd_cons_at(c[0]).den())
        .field_with("cons_mom_0", |c| rhd_cons_at(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| rhd_cons_at(c[0]).mom()[1])
        .field_with("cons_mom_2", |c| rhd_cons_at(c[0]).mom()[2])
        .field_with("cons_nrg", |c| rhd_cons_at(c[0]).nrg())
        .scalars(&[("gamma", RHD_GAMMA)])
        .run();

    for i in 0..N {
        let p = rhd_prim_at(i);
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_vel_2", p.vel()[2]),
                ("prim_pre", p.pre()),
            ],
            1e-9,
        );
    }
}

// =============================================================================
// rmhd c2p — the iterative KKC false-position recovery (`rmhd_recover`, a 6-state bracketed
// iterate over the magnetosonic master function). the gate is a round-trip: a known admissible prim
// (incl. a B field) -> cons via `Rmhd::to_conserved::<f64>` -> the Gv kernel (multi-acc
// IterateInline, count=100 == build.rs) -> the input prim. B passes through unchanged (it is
// CT-evolved). tolerance ~1e-9 (iterative). RMHD vectors are always 3-comp.
// =============================================================================

const RMHD_GAMMA: f64 = 5.0 / 3.0;
const RMHD_EOS: IdealGas<f64> = IdealGas { gamma: RMHD_GAMMA };
const RMHD_ITERS: usize = 100; // matches build.rs's baked false-position count

// a smooth family of admissible RMHD primitives (subluminal, positive pressure, modest B).
fn rmhd_prim_at(i: usize) -> MhdPrim<f64, 3> {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.15 + 0.03 * x;
    vel[1] = -0.1 + 0.02 * x;
    vel[2] = 0.05;
    let mut mag = Tensor::zeros();
    mag[0] = 0.2;
    mag[1] = 0.3 + 0.02 * x;
    mag[2] = -0.1;
    MhdPrim::new(
        Prim::adiabatic(Density(1.0 + 0.1 * x), vel, Pressure(0.5 + 0.1 * x)),
        mag,
    )
}

fn rmhd_cons_at(i: usize) -> MhdCons<f64, 3> {
    Rmhd.to_conserved(&RMHD_EOS, &rmhd_prim_at(i)) // native f64 p2c — the single source
}

#[test]
fn rmhd_c2p_round_trips_against_native_physics() {
    let out = KernelRun::new(rmhd_c2p_gv(RMHD_ITERS))
        .grid([N])
        .field_with("cons_den", |c| rmhd_cons_at(c[0]).den())
        .field_with("cons_mom_0", |c| rmhd_cons_at(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| rmhd_cons_at(c[0]).mom()[1])
        .field_with("cons_mom_2", |c| rmhd_cons_at(c[0]).mom()[2])
        .field_with("cons_nrg", |c| rmhd_cons_at(c[0]).nrg())
        .field_with("cons_mag_0", |c| rmhd_cons_at(c[0]).mag()[0])
        .field_with("cons_mag_1", |c| rmhd_cons_at(c[0]).mag()[1])
        .field_with("cons_mag_2", |c| rmhd_cons_at(c[0]).mag()[2])
        .scalars(&[("gamma", RMHD_GAMMA)])
        .run();

    for i in 0..N {
        let p = rmhd_prim_at(i);
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_vel_2", p.vel()[2]),
                ("prim_pre", p.pre()),
            ],
            1e-9,
        );
    }
}

// =============================================================================
// rmhd c2p status — the verdict the traced recovery writes beside the primitive. every state with
// rho > 0, p >= 0, |v| < 1 and an ideal-gas index of at most 2 meets, at each trial velocity w
// with |w| < 1,
//   tau + D >= S.w + D sqrt(1 - w^2) + [B^2 (1 - w^2) + (B.w)^2] / 2,
// so a conserved state under that energy at one w has no primitive, and its cell carries a
// nonzero `c2p_status` and a nonpositive pressure.
// =============================================================================

const BLAST_GAMMA: f64 = 4.0 / 3.0;

/// conserved states (D, S_x, S_y, tau, B_x, B_y) of one cell of a strongly magnetized blast
/// (b^2 / rho near 90, plasma beta near 1e-4). the first five pair a gas with a field that
/// constrained transport advanced through a corner shared with a troubled cell; the last two are
/// the same cell with the gas and the field of one update.
const BLAST_STATES: [[f64; 6]; 7] = [
    [0.00014474299537881556, -0.0002040256329589172, -0.0019192213778856536, 0.00654721784610589, 0.11272057341619593, -0.01116836837535459],
    [0.00014118093036802418, -0.00018121693319279677, -0.0018011050551755173, 0.0064513229260640455, 0.11272057341619593, -0.01116836837535459],
    [0.00014280748086289942, -0.00020295428835347416, -0.0019590620494361584, 0.006493813532929956, 0.11264623563807136, -0.011212560557731208],
    [0.00014662983618592555, -0.00025774724316449365, -0.002304401177331685, 0.0066038058956136856, 0.11341602231697512, -0.011725534309356939],
    [0.00014668489828036568, -0.0002592111563417392, -0.0023150055518548146, 0.006602808161494179, 0.1134298305170901, -0.011734419521550438],
    [0.00014118093036802418, -0.00018121693319279677, -0.0018011050551755173, 0.0064513229260640455, 0.11186155572111803, -0.010661457528966752],
    [0.00014474299537881556, -0.0002040256329589172, -0.0019192213778856536, 0.00654721784610589, 0.11258174603671953, -0.01130719575483098],
];
/// the number of leading `BLAST_STATES` under the energy bound
const BLAST_STATES_UNDER_THE_BOUND: usize = 5;

/// tau + D minus the energy bound at the trial velocity w = S / (D + B^2)
fn energy_above_bound_at_trial(state: &[f64; 6]) -> f64 {
    let [den, sx, sy, tau, bx, by] = *state;
    let b_sq = bx * bx + by * by;
    let (wx, wy) = (sx / (den + b_sq), sy / (den + b_sq));
    let w_sq = wx * wx + wy * wy;
    assert!(w_sq < 1.0, "the trial velocity is subluminal: w^2 = {w_sq}");
    let b_dot_w = bx * wx + by * wy;
    tau + den - (sx * wx + sy * wy + den * (1.0 - w_sq).sqrt() + 0.5 * (b_sq * (1.0 - w_sq) + b_dot_w * b_dot_w))
}

#[test]
fn rmhd_c2p_status_refuses_a_state_below_the_magnetized_energy_bound() {
    let column = |slot: usize| move |c: &[usize]| BLAST_STATES[c[0]][slot];
    let out = KernelRun::new(rmhd_c2p_gv(RMHD_ITERS))
        .grid([BLAST_STATES.len()])
        .field_with("cons_den", column(0))
        .field_with("cons_mom_0", column(1))
        .field_with("cons_mom_1", column(2))
        .field_with("cons_mom_2", |_| 0.0)
        .field_with("cons_nrg", column(3))
        .field_with("cons_mag_0", column(4))
        .field_with("cons_mag_1", column(5))
        .field_with("cons_mag_2", |_| 0.0)
        .scalars(&[("gamma", BLAST_GAMMA)])
        .run();

    for (ii, state) in BLAST_STATES.iter().enumerate() {
        let above = energy_above_bound_at_trial(state);
        let (status, pre) = (out.get([ii], "c2p_status"), out.get([ii], "prim_pre"));
        if ii < BLAST_STATES_UNDER_THE_BOUND {
            // premise: the state lies under the bound by more than 1e-5, which is 1.5e-3 of its
            // total energy E = tau + D near 6.7e-3 and more than eleven orders above the roundoff
            // of the bound's evaluation
            assert!(above < -1.0e-5, "state {ii} sits {above:e} above the energy bound");
            assert!(status != 0.0, "state {ii}, {above:e} above the energy bound, carries status {status} and pressure {pre:e}");
            assert!(pre <= 0.0, "state {ii}, {above:e} above the energy bound, carries pressure {pre:e}");
            continue;
        }
        assert_eq!(status, 0.0, "state {ii}, {above:e} above the energy bound, is refused with pressure {pre:e}");
        // the accepted primitive maps back onto the conserved state it was recovered from
        let mut vel = Tensor::zeros();
        vel[0] = out.get([ii], "prim_vel_0");
        vel[1] = out.get([ii], "prim_vel_1");
        let mut mag = Tensor::zeros();
        mag[0] = state[4];
        mag[1] = state[5];
        let prim = MhdPrim::new(Prim::adiabatic(Density(out.get([ii], "prim_rho")), vel, Pressure(pre)), mag);
        let image: MhdCons<f64, 3> = Rmhd.to_conserved(&IdealGas { gamma: BLAST_GAMMA }, &prim);
        let energy = state[3] + state[0];
        for (name, got, want) in [
            ("D", image.den(), state[0]),
            ("S_x", image.mom()[0], state[1]),
            ("S_y", image.mom()[1], state[2]),
            ("tau", image.nrg(), state[3]),
        ] {
            assert!((got - want).abs() < 1.0e-10 * energy, "state {ii}: {name} of the recovered primitive {got:e}, of the state {want:e}");
        }
    }
}

// =============================================================================
// face flux — PLM reconstruction (a stencil) composed with `riemann::hlle`. for a uniform
// state the reconstruction returns the cell value (zero slope) and HLLE returns the physical
// flux = the regime's native `to_flux::<f64>(prim, nhat, eos)` along the sweep axis. so: fill
// a uniform admissible state, compute only an interior cell (recon reads i-2..i+1, so start at
// i>=2), reference = the native flux. theta=1 == plain minmod (the hydro default).
// =============================================================================

// the cartesian euler flux `adiabatic_flux_gv::<D>` / `rhd_flux_gv::<D>` is an `ndim == D`
// stencil kernel swept along axis `dir`. recon reads i-2..i+1 along `dir`, so the buffer needs
// >= 4 cells on `dir` and the single interior cell at `dir == 2` is computed (indices 0..3
// uniform -> HLLE returns the physical flux). the non-swept axes are length 1.
const NSWEEP: usize = 4; // recon stencil width: i-2..i+1 around i=2 reads 0..3
const FCELL: usize = 2; // the interior cell along the sweep axis
fn flux_grid<const D: usize>(dir: usize) -> [usize; D] {
    let mut g = [1usize; D];
    g[dir] = NSWEEP;
    g
}
fn flux_window<const D: usize>(dir: usize) -> ([i32; D], [usize; D]) {
    let mut lo = [0i32; D];
    let mut size = [1usize; D];
    lo[dir] = FCELL as i32;
    size[dir] = 1; // compute exactly the interior cell
    (lo, size)
}
fn flux_cell<const D: usize>(dir: usize) -> [usize; D] {
    let mut c = [0usize; D];
    c[dir] = FCELL;
    c
}

// run a cartesian euler-family flux kernel on a uniform state, computing only the interior
// cell along sweep `dir`. binds rho/vel_{0..D-1}/pre + gamma/theta; returns the run output.
fn run_uniform_euler_flux<const D: usize>(
    kernel: KernelProgram,
    prim: &Prim<f64, D>,
    gamma: f64,
    dir: usize,
) -> Out {
    let mut fields: Vec<(&str, f64)> = vec![("prim_rho", prim.rho()), ("prim_pre", prim.pre())];
    let vkeys: Vec<String> = (0..D).map(|k| format!("prim_v{k}")).collect();
    for k in 0..D {
        fields.push((vkeys[k].as_str(), prim.vel()[k]));
    }
    let (lo, size) = flux_window::<D>(dir);
    // static-mesh binding: the flux's grid velocity is
    // `vface = mesh_adot_{dir} * (x_lo_dir + coord*dx_dir) + mesh_vtrans_{dir}`
    // (mesh_face_velocity_gv). both rates zero => vface = 0 => the kernel is
    // bit-identical to the static-mesh flux, so the native (static) reference
    // holds; x_lo/dx are then immaterial. the mesh names come from `MeshScalar`,
    // the source the trace declares them with, so this binding stays locked to
    // the kernel.
    let adot = MeshScalar::Adot(dir as u8).name();
    let vtrans = MeshScalar::Vtrans(dir as u8).name();
    let x_lo = format!("x_lo_{dir}");
    let dx = format!("dx_{dir}");
    KernelRun::new(kernel)
        .grid(flux_grid::<D>(dir))
        .compute_window(lo, size)
        .fields(&fields)
        .scalars(&[
            ("gamma", gamma),
            ("theta", 1.0),
            (adot.as_str(), 0.0),
            (vtrans.as_str(), 0.0),
            (x_lo.as_str(), 0.0),
            (dx.as_str(), 1.0),
        ])
        .run()
}

#[test]
fn adiabatic_flux_matches_native_physics() {
    // reference = `Newtonian::to_flux::<f64>(prim, unit(0), IdealGas)`; impl = the Gv flux kernel
    // on a uniform state. at L==R the HLLE reduces to the physical flux — the single source.
    let prim = Prim::<f64, 2>::adiabatic(Density(1.3), Tensor::new([0.4, -0.2]), Pressure(0.7));
    let eos = IdealGas { gamma: GAMMA };
    let f =
        symbi_hydro::newtonian::Newtonian.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let out = run_uniform_euler_flux::<2>(adiabatic_flux_gv::<2>(0, Recon::Plm, symbi_discretize::coords::FaceMotion::Moving), &prim, GAMMA, 0);
    out.expect(
        flux_cell::<2>(0),
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_nrg", f.nrg()),
        ],
        1e-12,
    );
}

#[test]
fn iso_flux_matches_native_physics() {
    // the iso flux is the newtonian flux at gamma=1 with `pre = cs2*rho` (the locally-iso
    // closure), taken over the mass and momentum components; the iso closure fixes pressure
    // algebraically, so those components are the whole flux. reference = the native iso
    // physics: `IsoNewtonian` is the newtonian regime, so `Newtonian::to_flux` at gamma=1 over
    // a prim whose pre = cs2*rho gives the iso mass+momentum flux (the builder's single source).
    let iso_gamma = 1.0;
    let cs2 = 0.6;
    let rho = 1.3;
    let prim =
        Prim::<f64, 2>::adiabatic(Density(rho), Tensor::new([0.4, -0.2]), Pressure(cs2 * rho));
    let eos = IdealGas { gamma: iso_gamma };
    let f =
        symbi_hydro::newtonian::Newtonian.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let out = run_uniform_euler_flux::<2>(iso_flux_gv::<2>(0), &prim, iso_gamma, 0);
    // no flux_nrg write for iso.
    out.expect(
        flux_cell::<2>(0),
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
        ],
        1e-12,
    );
}

#[test]
fn rhd_flux_matches_native_physics() {
    // reference = `Rhd::to_flux::<f64>(prim, unit(0), IdealGas)`. the RHD to_flux is algebraic
    // (closed-form) given a prim, so the uniform-state HLLE reproduces it to ~1e-12.
    let prim = Prim::<f64, 2>::adiabatic(Density(1.0), Tensor::new([0.3, -0.1]), Pressure(1.0));
    let eos = IdealGas { gamma: RHD_GAMMA };
    let f = Rhd.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let out =
        run_uniform_euler_flux::<2>(rhd_flux_gv::<2>(0, EosArm::IdealGamma), &prim, RHD_GAMMA, 0);
    out.expect(
        flux_cell::<2>(0),
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_nrg", f.nrg()),
        ],
        1e-12,
    );
}

#[test]
fn rmhd_flux_matches_native_physics() {
    // reference = `Rmhd::to_flux::<f64>(prim, unit(0), IdealGas)` — algebraic given a prim (the
    // HLLE's wave speeds come from the quartic; to_flux itself is closed-form). impl = the
    // Gv rmhd flux on a uniform 3-component state. writes 8 fluxes (D, S_{0,1,2}, tau, B_{0,1,2}).
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.2, -0.1, 0.05]), Pressure(1.0)),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = IdealGas { gamma: RMHD_GAMMA };
    let f = Rmhd.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    // rmhd_flux_gv reads the materialized per-cell davis speeds (ws_l/ws_r), produced in the
    // live solver by rmhd_wave_speeds_cell_gv = `Rmhd::wave_speeds`. for a uniform state HLLE
    // returns the physical flux for any s_l < 0 < s_r (the diffusive U_R - U_L term vanishes),
    // so binding the exact quartic speeds uniformly reproduces `to_flux`.
    let (sl, sr) = Rmhd.wave_speeds(&eos, &prim, &symbi_algebra::Normalized::axis(0));
    let fields: Vec<(&str, f64)> = vec![
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
        ("bface_n", prim.mag()[0]),
        ("ws_l", sl),
        ("ws_r", sr),
    ];
    let out = KernelRun::new(rmhd_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .compute_window([FCELL as i32], [1])
        .fields(&fields)
        .scalars(&[("gamma", RMHD_GAMMA), ("theta", 1.0)])
        .run();
    out.expect(
        [FCELL],
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_mom_2", f.mom()[2]),
            ("flux_nrg", f.nrg()),
            ("flux_mag_0", f.mag()[0]),
            ("flux_mag_1", f.mag()[1]),
            ("flux_mag_2", f.mag()[2]),
        ],
        1e-12,
    );
}

// =============================================================================
// wave-speed maps — the map folds the per-cell carrier-generic `wave_speeds_axis` together
// with the geometry inverse-width into `lambda = max_d (max(|sl|,|sr|) * inv_w_d)`. in general
// the output is physics*geometry, and the geometry factor is chart-specific. for a
// cartesian-uniform 1D grid the inverse width is the trivial known constant `inv_dx_0`; binding
// `inv_dx_0 = 1` (dx = 1) collapses the geometry to the identity, leaving `lambda = max(|sl|,
// |sr|)` — the carrier-generic physics alone. that is a clean f64 reference, so the
// cartesian-uniform case is oracled. (curvilinear / non-uniform maps couple an in-kernel metric
// width whose f64 reference lies outside the carrier-generic physics; those charts are covered
// by the flux oracles + the rmhd_wave_speeds test.)
// =============================================================================

const CART_1D: [Spacing; 1] = [Spacing::Uniform];
const AXES_1D: [usize; 1] = [0];

#[test]
fn iso_wave_speed_map_matches_native_physics() {
    // gamma=1.4 here drives the adiabatic newtonian speed |v_0| + cs; with dx=1 the map reduces to
    // `max(|sl|,|sr|)` from `Newtonian::wave_speeds_axis`. (the same builder drives the iso CFL
    // at gamma=1; it is exercised carrier-generically against the newtonian f64 reference.)
    let (rho, v0, pre) = (1.3_f64, 0.4_f64, 0.7_f64);
    let eos = IdealGas { gamma: GAMMA };
    let prim = Prim::<f64, 3>::adiabatic(Density(rho), Tensor::new([v0, 0.0, 0.0]), Pressure(pre));
    let (sl, sr) = symbi_hydro::newtonian::Newtonian.wave_speeds_axis(&eos, &prim, 0);
    let want = sl.abs().max(sr.abs()); // inv_dx_0 = 1
    // static mesh: per-axis grid velocity v_g = mesh_adot_0*xc + mesh_vtrans_0
    // (euler_wave_speed_map_gv). zero rates => v_g = 0 => |s - 0| = |s|,
    // bit-identical to the static reference; x_lo_0/dx_0 are then immaterial. mesh
    // names from `MeshScalar` (the same source the trace uses).
    let (adot0, vtrans0) = (MeshScalar::Adot(0).name(), MeshScalar::Vtrans(0).name());
    let out = KernelRun::new(iso_wave_speed_map_gv(
        Coords::Cartesian,
        &CART_1D,
        &AXES_1D,
        1,
        1,
    ))
    .grid([N])
    .fields(&[("prim_rho", rho), ("prim_v0", v0), ("prim_pre", pre)])
    .scalars(&[
        ("gamma", GAMMA),
        ("inv_dx_0", 1.0),
        (adot0.as_str(), 0.0),
        (vtrans0.as_str(), 0.0),
        ("x_lo_0", 0.0),
        ("dx_0", 1.0),
    ])
    .run();
    out.expect([2], &[("lambda", want)], 1e-12);
}

#[test]
fn rhd_wave_speed_map_matches_native_physics() {
    // the relativistic mignone-bodo per-axis speed (`Rhd::wave_speeds_axis`); dx=1 reduces the
    // map to `max(|sl|,|sr|)`, over the same core the RHD flux's HLLE consumes.
    let (rho, v0, pre) = (1.0_f64, 0.3_f64, 1.0_f64);
    let eos = IdealGas { gamma: RHD_GAMMA };
    let prim = Prim::<f64, 3>::adiabatic(Density(rho), Tensor::new([v0, 0.0, 0.0]), Pressure(pre));
    let (sl, sr) = Rhd.wave_speeds_axis(&eos, &prim, 0);
    let want = sl.abs().max(sr.abs());
    // static mesh: zero grid velocity (see iso_wave_speed_map test above).
    let (adot0, vtrans0) = (MeshScalar::Adot(0).name(), MeshScalar::Vtrans(0).name());
    let out = KernelRun::new(rhd_wave_speed_map_gv(
        Coords::Cartesian,
        Spacetime::Minkowski,
        &CART_1D,
        &AXES_1D,
        1,
        1,
        EosArm::IdealGamma,
    ))
    .grid([N])
    .fields(&[("prim_rho", rho), ("prim_v0", v0), ("prim_pre", pre)])
    .scalars(&[
        ("gamma", RHD_GAMMA),
        ("inv_dx_0", 1.0),
        (adot0.as_str(), 0.0),
        (vtrans0.as_str(), 0.0),
        ("x_lo_0", 0.0),
        ("dx_0", 1.0),
    ])
    .run();
    out.expect([2], &[("lambda", want)], 1e-12);
}

#[test]
fn rmhd_wave_speed_map_matches_native_physics() {
    // the CFL map traces `rmhd_magnetosonic_cfl_speeds` (the cheap c_f^2 = c_s^2 + c_A^2 upper
    // bound); the full mignone & del zanna quartic stays on the riemann/flux
    // path only. so the reference is that same magnetosonic bound at native f64; the
    // `wave_speeds_axis` characteristic over-tightens to the exact value and disagrees by ~2%.
    // dx=1 reduces the map to `max(|sl|,|sr|)`; the bound reads the full 3-velocity + 3-B-field.
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.2, -0.1, 0.05]), Pressure(1.0)),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = IdealGas { gamma: RMHD_GAMMA };
    let nhat = Tensor::<f64, 3>::unit(0);
    let (sl, sr) = rmhd_magnetosonic_cfl_speeds(&eos, &prim, &nhat);
    let want = sl.abs().max(sr.abs());
    let out = KernelRun::new(rmhd_wave_speed_map_gv(
        Coords::Cartesian,
        &CART_1D,
        &AXES_1D,
        1,
    ))
    .grid([N])
    .fields(&[
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
    ])
    .scalars(&[("gamma", RMHD_GAMMA), ("inv_dx_0", 1.0), ("dx_0", 1.0)])
    .run();
    out.expect([2], &[("lambda", want)], 1e-12);
}

// =============================================================================
// newtonian MHD — the non-relativistic ideal-MHD regime. algebraic c2p (a single
// closed-form pass), closed-form fast-magnetosonic speeds. these oracle the
// `NewtonianMhd` carrier-generic physics validated at f64 in symbi-hydro:
//   - c2p round-trip: prim --p2c (f64)--> cons --nmhd_c2p_gv kernel--> prim'  (1e-12,
//     algebraic and ULP-tight; RMHD's 1e-9 tolerance is the iterative case).
//   - flux: uniform state -> HLLE returns the physical `NewtonianMhd::to_flux`.
//   - wave-speed map: dx=1 -> lambda == max(|sl|,|sr|) from the exact magnetosonic.
// proves the regime traces, lowers, CPU-interprets, and bit-matches f64.
// =============================================================================

const NMHD_GAMMA: f64 = 5.0 / 3.0;
const NMHD_EOS: IdealGas<f64> = IdealGas { gamma: NMHD_GAMMA };

// a smooth family of admissible newtonian-MHD primitives (positive rho/pre, modest B).
fn nmhd_prim_at(i: usize) -> MhdPrim<f64, 3> {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.15 + 0.03 * x;
    vel[1] = -0.1 + 0.02 * x;
    vel[2] = 0.05;
    let mut mag = Tensor::zeros();
    mag[0] = 0.2;
    mag[1] = 0.3 + 0.02 * x;
    mag[2] = -0.1;
    MhdPrim::new(
        Prim::adiabatic(Density(1.0 + 0.1 * x), vel, Pressure(0.5 + 0.1 * x)),
        mag,
    )
}

fn nmhd_cons_at(i: usize) -> MhdCons<f64, 3> {
    NewtonianMhd.to_conserved(&NMHD_EOS, &nmhd_prim_at(i)) // native f64 p2c — the single source
}

#[test]
fn nmhd_c2p_round_trips_against_native_physics() {
    // algebraic recovery (nmhd_recover) -> ULP-tight round-trip. B passes through.
    let out = KernelRun::new(nmhd_c2p_gv())
        .grid([N])
        .field_with("cons_den", |c| nmhd_cons_at(c[0]).den())
        .field_with("cons_mom_0", |c| nmhd_cons_at(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| nmhd_cons_at(c[0]).mom()[1])
        .field_with("cons_mom_2", |c| nmhd_cons_at(c[0]).mom()[2])
        .field_with("cons_nrg", |c| nmhd_cons_at(c[0]).nrg())
        .field_with("cons_mag_0", |c| nmhd_cons_at(c[0]).mag()[0])
        .field_with("cons_mag_1", |c| nmhd_cons_at(c[0]).mag()[1])
        .field_with("cons_mag_2", |c| nmhd_cons_at(c[0]).mag()[2])
        .scalars(&[("gamma", NMHD_GAMMA)])
        .run();

    for i in 0..N {
        let p = nmhd_prim_at(i);
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_vel_2", p.vel()[2]),
                ("prim_pre", p.pre()),
            ],
            1e-12,
        );
    }
}

#[test]
fn nmhd_flux_matches_native_physics() {
    // reference = `NewtonianMhd::to_flux::<f64>(prim, unit(0), IdealGas)` — algebraic given a
    // prim. impl = the Gv nmhd flux on a uniform 3-component state (at L==R the HLLE returns the
    // physical flux). writes 8 fluxes (D, S_{0,1,2}, nrg, B_{0,1,2}).
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.2, -0.1, 0.05]), Pressure(1.0)),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = IdealGas { gamma: NMHD_GAMMA };
    let f = NewtonianMhd.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let fields: Vec<(&str, f64)> = vec![
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
        ("bface_n", prim.mag()[0]),
    ];
    let out = KernelRun::new(nmhd_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .compute_window([FCELL as i32], [1])
        .fields(&fields)
        .scalars(&[("gamma", NMHD_GAMMA), ("theta", 1.0)])
        .run();
    out.expect(
        [FCELL],
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_mom_2", f.mom()[2]),
            ("flux_nrg", f.nrg()),
            ("flux_mag_0", f.mag()[0]),
            ("flux_mag_1", f.mag()[1]),
            ("flux_mag_2", f.mag()[2]),
        ],
        1e-12,
    );
}

#[test]
fn nmhd_wave_speed_map_matches_native_physics() {
    // the CFL map traces the exact closed-form magnetosonic `NewtonianMhd::wave_speeds`, cheap
    // enough to enter the CFL directly where RMHD takes an upper bound. dx=1 reduces the map to
    // `max(|sl|,|sr|)`.
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.2, -0.1, 0.05]), Pressure(1.0)),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = IdealGas { gamma: NMHD_GAMMA };
    let nhat = symbi_algebra::Normalized::axis(0);
    let (sl, sr) = NewtonianMhd.wave_speeds(&eos, &prim, &nhat);
    let want = sl.abs().max(sr.abs());
    let out = KernelRun::new(nmhd_wave_speed_map_gv(
        Coords::Cartesian,
        &CART_1D,
        &AXES_1D,
        1,
    ))
    .grid([N])
    .fields(&[
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
    ])
    .scalars(&[("gamma", NMHD_GAMMA), ("inv_dx_0", 1.0), ("dx_0", 1.0)])
    .run();
    out.expect([2], &[("lambda", want)], 1e-12);
}

#[test]
fn nmhd_builders_render_to_cpu_and_cuda() {
    // the lowerability half of the carrier gate: all three NMHD
    // builders emit non-empty CPU (rust) and CUDA source — write-once-run-
    // everywhere at the source level. the GPU emit is the whole point of NMHD.
    KernelRun::new(nmhd_c2p_gv()).grid([N]).assert_lowers();
    KernelRun::new(nmhd_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(nmhd_hllc_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(nmhd_hlld_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(nmhd_wave_speed_map_gv(
        Coords::Cartesian,
        &CART_1D,
        &AXES_1D,
        1,
    ))
    .grid([N])
    .assert_lowers();
}

#[test]
fn nmhd_hllc_hlld_flux_match_native_physics_on_uniform_state() {
    // consistency: for a uniform state the HLLC / HLLD flux collapses to F(U) = to_flux,
    // exactly like HLLE. validates that the select-heavy solvers trace + lower + interp
    // and bit-match the native f64 physics through the Gv carrier.
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.2, -0.1, 0.05]), Pressure(1.0)),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = IdealGas { gamma: NMHD_GAMMA };
    let f = NewtonianMhd.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let fields: Vec<(&str, f64)> = vec![
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
        ("bface_n", prim.mag()[0]),
    ];
    let want = &[
        ("flux_den", f.den()),
        ("flux_mom_0", f.mom()[0]),
        ("flux_mom_1", f.mom()[1]),
        ("flux_mom_2", f.mom()[2]),
        ("flux_nrg", f.nrg()),
        ("flux_mag_0", f.mag()[0]),
        ("flux_mag_1", f.mag()[1]),
        ("flux_mag_2", f.mag()[2]),
    ];
    for (label, kernel) in [
        ("hllc", nmhd_hllc_flux_gv(1, 0, 0)),
        ("hlld", nmhd_hlld_flux_gv(1, 0, 0)),
    ] {
        let out = KernelRun::new(kernel)
            .grid([NSWEEP])
            .compute_window([FCELL as i32], [1])
            .fields(&fields)
            .scalars(&[("gamma", NMHD_GAMMA), ("theta", 1.0)])
            .run();
        eprintln!("[nmhd {label}] uniform-state flux oracle");
        out.expect([FCELL], want, 1e-12);
    }
}

// =============================================================================
// isothermal MHD carrier oracle (mignone 2007) — the same gate as NMHD over the
// isothermal state, where the closure stands in for the energy law: c2p writes
// (rho, v) alone, flux writes (D, S, B) alone, closure scalar is `cs`. the flux
// reads `bface_n` (the staggered normal-B coupling).
// =============================================================================
const IMHD_CS: f64 = 1.0;

fn imhd_prim_at(i: usize) -> IsoMhdPrim<f64, 3> {
    let x = i as f64;
    let mut vel = Tensor::zeros();
    vel[0] = 0.15 + 0.03 * x;
    vel[1] = -0.1 + 0.02 * x;
    vel[2] = 0.05;
    let mut mag = Tensor::zeros();
    mag[0] = 0.2;
    mag[1] = 0.3 + 0.02 * x;
    mag[2] = -0.1;
    IsoMhdPrim::new(PrimG::isothermal(Density(1.0 + 0.1 * x), vel), mag)
}

fn imhd_cons_at(i: usize) -> IsoMhdCons<f64, 3> {
    IsothermalMhd.to_conserved(&Isothermal { cs: IMHD_CS }, &imhd_prim_at(i))
}

#[test]
fn imhd_c2p_round_trips_against_native_physics() {
    // trivial recovery (rho=den, v=mom/den) -> ULP-tight round-trip. B passes through. the iso
    // closure leaves (rho, v) as the whole output.
    let out = KernelRun::new(imhd_c2p_gv())
        .grid([N])
        .field_with("cons_den", |c| imhd_cons_at(c[0]).den())
        .field_with("cons_mom_0", |c| imhd_cons_at(c[0]).mom()[0])
        .field_with("cons_mom_1", |c| imhd_cons_at(c[0]).mom()[1])
        .field_with("cons_mom_2", |c| imhd_cons_at(c[0]).mom()[2])
        .field_with("cons_mag_0", |c| imhd_cons_at(c[0]).mag()[0])
        .field_with("cons_mag_1", |c| imhd_cons_at(c[0]).mag()[1])
        .field_with("cons_mag_2", |c| imhd_cons_at(c[0]).mag()[2])
        .run();
    for i in 0..N {
        let p = imhd_prim_at(i);
        out.expect(
            [i],
            &[
                ("prim_rho", p.rho()),
                ("prim_vel_0", p.vel()[0]),
                ("prim_vel_1", p.vel()[1]),
                ("prim_vel_2", p.vel()[2]),
            ],
            1e-12,
        );
    }
}

#[test]
fn imhd_flux_and_hlld_match_native_physics_on_uniform_state() {
    // uniform state: HLLE / the 3-state HLLD collapse to F(U) = to_flux, bit-matching native
    // f64 physics through the Gv carrier. bface_n = the normal mag (the staggered coupling).
    let prim = IsoMhdPrim::<f64, 3>::new(
        PrimG::isothermal(Density(1.0), Tensor::new([0.2, -0.1, 0.05])),
        Tensor::new([0.3, 0.2, -0.1]),
    );
    let eos = Isothermal { cs: IMHD_CS };
    let f = IsothermalMhd.to_flux(&prim, &symbi_algebra::Normalized::axis(0), &eos);
    let fields: Vec<(&str, f64)> = vec![
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
        ("bface_n", prim.mag()[0]),
        // the isothermal closure is a per-cell field: cs^2 of the uniform state
        ("cs2", IMHD_CS * IMHD_CS),
    ];
    let want = &[
        ("flux_den", f.den()),
        ("flux_mom_0", f.mom()[0]),
        ("flux_mom_1", f.mom()[1]),
        ("flux_mom_2", f.mom()[2]),
        ("flux_mag_0", f.mag()[0]),
        ("flux_mag_1", f.mag()[1]),
        ("flux_mag_2", f.mag()[2]),
    ];
    for (label, kernel) in [
        ("hlle", imhd_flux_gv(1, 0, 0)),
        ("hlld", imhd_hlld_flux_gv(1, 0, 0)),
    ] {
        let out = KernelRun::new(kernel)
            .grid([NSWEEP])
            .compute_window([FCELL as i32], [1])
            .fields(&fields)
            .scalars(&[("theta", 1.0)])
            .run();
        eprintln!("[imhd {label}] uniform-state flux oracle");
        out.expect([FCELL], want, 1e-12);
    }
}

#[test]
fn imhd_builders_render_to_cpu_and_cuda() {
    KernelRun::new(imhd_c2p_gv()).grid([N]).assert_lowers();
    KernelRun::new(imhd_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(imhd_hlld_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(imhd_wave_speed_map_gv(
        Coords::Cartesian,
        &CART_1D,
        &AXES_1D,
        1,
    ))
    .grid([N])
    .assert_lowers();
}

// =============================================================================
// HLLC / HLLD carrier oracle — the highest-risk kernels (most select-heavy /
// NaN-prone): the contact-resolving HLLC family (adiabatic / rhd / rmhd) and the
// 5-wave rmhd HLLD, whose f64 == Gv equivalence rests on this gate alone. the
// reference is that riemann function itself, run natively at S = f64, over the
// reconstructed L/R the kernel sees. uniform state -> the
// PLM slope is zero so L == R == the cell value, which isolates the riemann
// branch; the non-uniform limiter oracle below then drives the reconstruction
// select-branches. theta = 1 (plain minmod), the Standard shock-smoother arm
// (the trace-time default), and a static mesh (vface = 0) match the trace.
// =============================================================================

#[test]
fn adiabatic_hllc_flux_matches_native_physics_on_uniform_state() {
    // uniform state: hllc(L == R) collapses to F(U), bit-matching the native hllc at f64.
    let prim = Prim::<f64, 2>::adiabatic(Density(1.3), Tensor::new([0.4, -0.2]), Pressure(0.7));
    let eos = IdealGas { gamma: GAMMA };
    let f = hllc(
        &eos,
        &prim,
        &prim,
        &symbi_algebra::Normalized::axis(0),
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );
    let out =
        run_uniform_euler_flux::<2>(adiabatic_hllc_flux_gv::<2>(0, Recon::Plm, symbi_discretize::coords::FaceMotion::Moving), &prim, GAMMA, 0);
    out.expect(
        flux_cell::<2>(0),
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_nrg", f.nrg()),
        ],
        1e-12,
    );
}

#[test]
fn rhd_hllc_flux_matches_native_physics_on_uniform_state() {
    // a grazing v^2 -> 1 state stresses the relativistic lorentz factor + mignone-bodo
    // contact quadratic (the select-heavy region) at both carriers.
    let prim = Prim::<f64, 2>::adiabatic(Density(1.0), Tensor::new([0.9, -0.2]), Pressure(1.0));
    let eos = IdealGas { gamma: RHD_GAMMA };
    let f = hllc_rhd(
        &eos,
        &prim,
        &prim,
        &symbi_algebra::Normalized::axis(0),
        0.0,
        None,
    );
    let out = run_uniform_euler_flux::<2>(
        rhd_hllc_flux_gv::<2>(0, EosArm::IdealGamma),
        &prim,
        RHD_GAMMA,
        0,
    );
    out.expect(
        flux_cell::<2>(0),
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_nrg", f.nrg()),
        ],
        1e-12,
    );
}

// the rmhd flux fields (8-component MHD primitive + the staggered normal-B coupling),
// bound uniformly. shared by the rmhd HLLC + HLLD uniform oracles.
fn rmhd_uniform_flux_fields(prim: &MhdPrim<f64, 3>) -> Vec<(&'static str, f64)> {
    vec![
        ("prim_rho", prim.rho()),
        ("prim_v0", prim.vel()[0]),
        ("prim_v1", prim.vel()[1]),
        ("prim_v2", prim.vel()[2]),
        ("prim_pre", prim.pre()),
        ("prim_b0", prim.mag()[0]),
        ("prim_b1", prim.mag()[1]),
        ("prim_b2", prim.mag()[2]),
        ("bface_n", prim.mag()[0]),
    ]
}

fn rmhd_flux_want(f: &MhdCons<f64, 3>) -> [(&'static str, f64); 8] {
    [
        ("flux_den", f.den()),
        ("flux_mom_0", f.mom()[0]),
        ("flux_mom_1", f.mom()[1]),
        ("flux_mom_2", f.mom()[2]),
        ("flux_nrg", f.nrg()),
        ("flux_mag_0", f.mag()[0]),
        ("flux_mag_1", f.mag()[1]),
        ("flux_mag_2", f.mag()[2]),
    ]
}

#[test]
fn rmhd_hllc_flux_matches_native_physics_on_uniform_state() {
    // strongly magnetized, relativistic uniform state: hllc_rmhd(L == R) -> F(U), bit-matching
    // the native hllc_rmhd at f64 (the null vs non-null normal-B branch is taken identically).
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.4, -0.2, 0.1]), Pressure(1.0)),
        Tensor::new([0.6, 0.3, -0.2]),
    );
    let eos = IdealGas { gamma: RMHD_GAMMA };
    let f = hllc_rmhd(
        &Rmhd,
        &eos,
        &prim,
        &prim,
        &symbi_algebra::Normalized::axis(0),
        0.0,
        ShockwaveLimiter::Standard,
    );
    let out = KernelRun::new(rmhd_hllc_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .compute_window([FCELL as i32], [1])
        .fields(&rmhd_uniform_flux_fields(&prim))
        .scalars(&[("gamma", RMHD_GAMMA), ("theta", 1.0)])
        .run();
    out.expect([FCELL], &rmhd_flux_want(&f), 1e-12);
}

#[test]
fn rmhd_hlld_flux_matches_native_physics_on_uniform_state() {
    // the 5-wave HLLD — the most select-heavy / NaN-prone kernel (15-step secant on p*,
    // eager HLLE fallback, success-mask select). uniform state: hlld_rmhd(L == R) collapses
    // to F(U), bit-matching the native hlld_rmhd at f64 through the Gv carrier.
    let prim = MhdPrim::<f64, 3>::new(
        Prim::adiabatic(Density(1.0), Tensor::new([0.3, -0.15, 0.05]), Pressure(1.0)),
        Tensor::new([0.5, 0.3, -0.2]),
    );
    let eos = IdealGas { gamma: RMHD_GAMMA };
    let f = hlld_rmhd(
        &Rmhd,
        &eos,
        &prim,
        &prim,
        &symbi_algebra::Normalized::axis(0),
        0.0,
        &symbi_hydro::spatial_metric::SpatialMetric::flat(),
    );
    let out = KernelRun::new(rmhd_hlld_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .compute_window([FCELL as i32], [1])
        .fields(&rmhd_uniform_flux_fields(&prim))
        .scalars(&[("gamma", RMHD_GAMMA), ("theta", 1.0)])
        .run();
    out.expect([FCELL], &rmhd_flux_want(&f), 1e-12);
}

#[test]
fn hllc_hlld_builders_render_to_cpu_and_cuda() {
    // the lowerability half of the carrier gate: every HLLC/HLLD builder
    // emits non-empty CPU (rust) and CUDA source. an unlowerable op panics here.
    KernelRun::new(adiabatic_hllc_flux_gv::<2>(0, Recon::Plm, symbi_discretize::coords::FaceMotion::Moving))
        .grid([1, NSWEEP])
        .assert_lowers();
    KernelRun::new(rhd_hllc_flux_gv::<2>(0, EosArm::IdealGamma))
        .grid([1, NSWEEP])
        .assert_lowers();
    KernelRun::new(rmhd_hllc_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
    KernelRun::new(rmhd_hlld_flux_gv(1, 0, 0))
        .grid([NSWEEP])
        .assert_lowers();
}

// =============================================================================
// non-uniform reconstruction oracle — this drives a 4-cell stencil with sign-changing,
// asymmetric slopes (a local extremum + a steep one-sided gradient) so minmod3's
// all_pos / all_neg / clamp-to-zero arms are all taken. the other flux oracles run a
// uniform state, where the PLM/theta-MC slope is zero and the limiter's select-branches
// stay numerically dormant, so this is the gate that exercises them. the reference is
// that theta-MC formula at f64 (the single source the substrate `plm_reconstruct_theta`
// and `plm_theta_gv` share) feeding the public native `hlle`, asserted bit-equal to
// the Gv kernel evaluated on the f64 interpreter — the true f64 == Gv carrier check
// across the limiter branches.
// =============================================================================

// the theta-MC slope (matches plm_theta_gv's `minmod3((vc-vl)*theta, 0.5*(vr-vl), (vr-vc)*theta)`):
// the common-signed minimum-magnitude argument iff the three share a strict sign, else 0.
fn minmod3_f64(x: f64, y: f64, z: f64) -> f64 {
    let mn = x.min(y).min(z);
    let mx = x.max(y).max(z);
    if mn > 0.0 {
        mn
    } else if mx < 0.0 {
        mx
    } else {
        0.0
    }
}

// reconstruct (left_at_face_i, right_at_face_i) for the cell-centered series `q` at face index i,
// the f64 mirror of plm_theta_gv: left uses cells i-2..i, right uses cells i-1..i+1.
fn plm_theta_f64(q: &[f64], i: usize, theta: f64) -> (f64, f64) {
    let slope = |vl: f64, vc: f64, vr: f64| {
        minmod3_f64((vc - vl) * theta, 0.5 * (vr - vl), (vr - vc) * theta)
    };
    let left = q[i - 1] + 0.5 * slope(q[i - 2], q[i - 1], q[i]);
    let right = q[i] - 0.5 * slope(q[i - 1], q[i], q[i + 1]);
    (left, right)
}

#[test]
fn euler_flux_nonuniform_reconstruction_drives_limiter() {
    // a 4-cell density/pressure/velocity series chosen so the theta-MC slope hits each
    // minmod3 arm at the face cell fcell: a local extremum (clamp to 0) on one field,
    // a monotone steep gradient (sign-consistent) on another. theta = 1.5 (compression
    // in [1,2]) makes the *theta vs *0.5 selection non-trivial.
    let theta = 1.5_f64;
    // the series are chosen so the theta-MC limiter takes all three minmod3 arms across the
    // two reconstruction stencils at fcell (left = cells {0,1,2}, right = cells {1,2,3}):
    //   rho: all-positive arm (both stencils, magnitude-limited).
    //   v0:  all-negative arm (left) and the sign-mixed clamp-to-zero arm (right, local extremum).
    //   v1:  all-negative arm (both, the transverse component is reconstructed too).
    //   pre: all-positive arm (left) and the clamp-to-zero arm (right, local extremum).
    let rho = [1.0, 1.4, 1.5, 3.0];
    let v0 = [0.3, -0.2, -0.25, 0.4];
    let v1 = [0.2, 0.1, -0.05, -0.3];
    let pre = [0.6, 1.2, 1.25, 0.5];

    let eos = IdealGas { gamma: GAMMA };
    // f64 reference: reconstruct L/R with the single-source theta-MC, then native HLLE.
    let (rho_l, rho_r) = plm_theta_f64(&rho, FCELL, theta);
    let (v0_l, v0_r) = plm_theta_f64(&v0, FCELL, theta);
    let (v1_l, v1_r) = plm_theta_f64(&v1, FCELL, theta);
    let (pre_l, pre_r) = plm_theta_f64(&pre, FCELL, theta);
    // guard that the designed clamp-to-zero arm is actually taken (a zero slope leaves the
    // right face value equal to the cell value) — the guard fires loudly the moment the setup
    // stops exercising the limiter branch this test exists to cover.
    assert_eq!(
        v0_r, v0[FCELL],
        "v0 right slope must clamp to 0 (sign-mixed local extremum)"
    );
    assert_eq!(
        pre_r, pre[FCELL],
        "pre right slope must clamp to 0 (sign-mixed local extremum)"
    );
    let left =
        Prim::<f64, 2>::adiabatic(Density(rho_l), Tensor::new([v0_l, v1_l]), Pressure(pre_l));
    let right =
        Prim::<f64, 2>::adiabatic(Density(rho_r), Tensor::new([v0_r, v1_r]), Pressure(pre_r));
    let f = hlle::<f64, 2, _>(
        &symbi_hydro::newtonian::Newtonian,
        &eos,
        &left,
        &right,
        &symbi_algebra::Normalized::axis(0),
        0.0,
    );

    // Gv kernel: that same adiabatic flux on the per-cell series, evaluated on the f64
    // interpreter. the kernel reconstructs internally (the non-uniform input drives its
    // select-branches), so its output at fcell must equal the f64 reference.
    let out = KernelRun::new(adiabatic_flux_gv::<2>(0, Recon::Plm, symbi_discretize::coords::FaceMotion::Moving))
        .grid([NSWEEP, 1])
        .compute_window([FCELL as i32, 0], [1, 1])
        .field_with("prim_rho", move |c| rho[c[0]])
        .field_with("prim_v0", move |c| v0[c[0]])
        .field_with("prim_v1", move |c| v1[c[0]])
        .field_with("prim_pre", move |c| pre[c[0]])
        .scalars(&[
            ("gamma", GAMMA),
            ("theta", theta),
            ("mesh_adot_0", 0.0),
            ("mesh_vtrans_0", 0.0),
            ("x_lo_0", 0.0),
            ("dx_0", 1.0),
        ])
        .run();
    out.expect(
        [FCELL, 0],
        &[
            ("flux_den", f.den()),
            ("flux_mom_0", f.mom()[0]),
            ("flux_mom_1", f.mom()[1]),
            ("flux_nrg", f.nrg()),
        ],
        1e-12,
    );
}

// =============================================================================
// cartesian kerr-schild flux x<->y symmetry: the metric is exactly
// symmetric under the x<->y coordinate + index swap, so on a transpose-symmetric
// state the x-face flux at (i,j) must map to the y-face flux at (j,i) with the
// momentum components swapped. isolates the flux kernel from the full sim (boundary,
// RK, accumulation) — localizing the ~1e-3 run-level asymmetry: either the flux carries it or
// the assembly does.
// =============================================================================
#[test]
fn cartesian_ks_flux_is_x_y_symmetric() {
    const N: usize = 6;
    let cart2 = [Spacing::Uniform, Spacing::Uniform];
    let axes = [0usize, 1];
    let (x_lo, dx) = (4.0_f64, 1.0_f64);
    // transpose-symmetric state: rho/pre symmetric in (i,j); v^x[i][j] = v^y[j][i].
    let rho = |c: &[usize]| 1.0 + 0.03 * (c[0] as f64 + c[1] as f64);
    let pre = |c: &[usize]| 0.10 + 0.01 * (c[0] as f64 + c[1] as f64);
    let vx = |c: &[usize]| 0.02 * (c[0] as f64) - 0.01 * (c[1] as f64);
    let vy = |c: &[usize]| 0.02 * (c[1] as f64) - 0.01 * (c[0] as f64);

    let run_flux = |dir: u8| {
        KernelRun::new(rhd_flux_gr_gv::<2>(
            dir,
            Spacetime::SchwarzschildKS,
            Coords::Cartesian,
            &cart2,
            &axes,
            false,
        ))
        .grid([N, N])
        // interior only: the 4-wide PLM stencil (i-2..i+1) is in-bounds for i,j in [2, N-2].
        .compute_window([2i32, 2], [N - 3, N - 3])
        .field_with("prim_rho", rho)
        .field_with("prim_v0", vx)
        .field_with("prim_v1", vy)
        .field_with("prim_pre", pre)
        .scalars(&[
            ("gamma", 4.0 / 3.0),
            ("theta", 1.0),
            ("schwarzschild_mass", 1.0),
            ("x_lo_0", x_lo),
            ("dx_0", dx),
            ("x_lo_1", x_lo),
            ("dx_1", dx),
            (MeshScalar::Adot(0).name().as_str(), 0.0),
            (MeshScalar::Vtrans(0).name().as_str(), 0.0),
            (MeshScalar::Adot(1).name().as_str(), 0.0),
            (MeshScalar::Vtrans(1).name().as_str(), 0.0),
        ])
        .run()
    };
    let fx = run_flux(0);
    let fy = run_flux(1);

    // the x-face flux at (i,j) vs the y-face flux at (j,i): den/nrg equal, momentum components swap.
    let (i, j) = (3usize, 2usize);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12 * (1.0 + a.abs().max(b.abs()));
    let (fxc, fyc) = ([i, j], [j, i]);
    assert!(
        close(fx.get(fxc, "flux_den"), fy.get(fyc, "flux_den")),
        "den: {} vs {}",
        fx.get(fxc, "flux_den"),
        fy.get(fyc, "flux_den")
    );
    assert!(
        close(fx.get(fxc, "flux_mom_0"), fy.get(fyc, "flux_mom_1")),
        "S_x-flux {} vs S_y-flux {}",
        fx.get(fxc, "flux_mom_0"),
        fy.get(fyc, "flux_mom_1")
    );
    assert!(
        close(fx.get(fxc, "flux_mom_1"), fy.get(fyc, "flux_mom_0")),
        "S_y-flux {} vs S_x-flux {}",
        fx.get(fxc, "flux_mom_1"),
        fy.get(fyc, "flux_mom_0")
    );
    assert!(
        close(fx.get(fxc, "flux_nrg"), fy.get(fyc, "flux_nrg")),
        "nrg: {} vs {}",
        fx.get(fxc, "flux_nrg"),
        fy.get(fyc, "flux_nrg")
    );
}

// the cartesian kerr-schild c2p x<->y symmetry: a transpose-symmetric conserved state
// (den/nrg symmetric, S_x[i][j] = S_y[j][i]) must recover transpose-symmetric primitives. per-cell,
// so it isolates the metric-aware valencia recovery from the flux/godunov.
#[test]
fn cartesian_ks_c2p_is_x_y_symmetric() {
    use symbi_discretize::rhd_c2p_gr_gv;
    const N: usize = 4;
    let cart2 = [Spacing::Uniform, Spacing::Uniform];
    let axes = [0usize, 1];
    // admissible + transpose-symmetric conserved: den/nrg symmetric, S_x[i][j] = S_y[j][i].
    let den = |c: &[usize]| 1.0 + 0.02 * (c[0] as f64 + c[1] as f64);
    let nrg = |c: &[usize]| 0.5 + 0.02 * (c[0] as f64 + c[1] as f64);
    let sx = |c: &[usize]| 0.010 * (c[0] as f64) + 0.005 * (c[1] as f64);
    let sy = |c: &[usize]| 0.010 * (c[1] as f64) + 0.005 * (c[0] as f64);
    let out = KernelRun::new(rhd_c2p_gr_gv::<2>(
        Coords::Cartesian,
        Spacetime::SchwarzschildKS,
        &cart2,
        &axes,
        20,
    ))
    .grid([N, N])
    .field_with("cons_den", den)
    .field_with("cons_mom_0", sx)
    .field_with("cons_mom_1", sy)
    .field_with("cons_nrg", nrg)
    .scalars(&[
        ("gamma", 4.0 / 3.0),
        ("schwarzschild_mass", 1.0),
        ("x_lo_0", 4.0),
        ("dx_0", 1.0),
        ("x_lo_1", 4.0),
        ("dx_1", 1.0),
    ])
    .run();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-11 * (1.0 + a.abs().max(b.abs()));
    for i in 0..N {
        for j in 0..N {
            let g = |name: &str, c: [usize; 2]| out.get(c, name);
            assert!(
                close(g("prim_rho", [i, j]), g("prim_rho", [j, i])),
                "rho ({i},{j})"
            );
            assert!(
                close(g("prim_pre", [i, j]), g("prim_pre", [j, i])),
                "pre ({i},{j})"
            );
            assert!(
                close(g("prim_vel_0", [i, j]), g("prim_vel_1", [j, i])),
                "v_x({i},{j})={} != v_y({j},{i})={}",
                g("prim_vel_0", [i, j]),
                g("prim_vel_1", [j, i])
            );
        }
    }
}

// the cartesian kerr-schild godunov-stage x<->y symmetry: the assembled integrator —
// flux-divergence + the covariant geodesic source + the lapse densitization — on a transpose-
// symmetric state (cons/u_n/prims symmetric, per-direction fluxes swap: F^i_{S_k}(c) <->
// F^{swap i}_{S_swap k}(swap c)) must produce a transpose-symmetric update. isolates the stage
// assembly from the driver (RK / ghosts / dt).
#[test]
fn cartesian_ks_godunov_stage_is_x_y_symmetric() {
    use symbi_discretize::{GeoSource, godunov_stage_gv};
    const N: usize = 4;
    let sp = [Spacing::Uniform, Spacing::Uniform];
    let axes = [0usize, 1];
    let kernel = godunov_stage_gv(
        Coords::Cartesian,
        Spacetime::SchwarzschildKS,
        &sp,
        &axes,
        2,
        2,
        true,
        GeoSource::Hydro { inertial: false },
    );
    // symmetric scalar fields s(i,j) and swap-paired vector/flux fields.
    let s = |a: f64, b: f64| move |c: &[usize]| a + b * (c[0] as f64 + c[1] as f64);
    // f(i,j) with its transpose partner g(i,j) = f(j,i).
    let f = |a: f64, b: f64| move |c: &[usize]| a * (c[0] as f64) + b * (c[1] as f64);
    let ft = |a: f64, b: f64| move |c: &[usize]| a * (c[1] as f64) + b * (c[0] as f64);

    let out = KernelRun::new(kernel)
        .grid([N, N])
        .compute_window([1i32, 1], [2usize, 2])
        // cons (current) — for the geodesic source's e = rho + nrg + pre.
        .field_with("rho", s(1.0, 0.02))
        .field_with("nrg", s(3.0, 0.02))
        .field_with("mom_0", f(0.02, 0.01))
        .field_with("mom_1", ft(0.02, 0.01))
        // u_n snapshot (RK) — symmetric.
        .field_with("u_n_rho", s(1.0, 0.02))
        .field_with("u_n_nrg", s(3.0, 0.02))
        .field_with("u_n_mom_0", f(0.02, 0.01))
        .field_with("u_n_mom_1", ft(0.02, 0.01))
        // prims — for the source (v swaps, rho/pre symmetric).
        .field_with("prim_rho", s(1.0, 0.02))
        .field_with("pre", s(0.1, 0.01))
        .field_with("prim_v0", f(0.01, -0.005))
        .field_with("prim_v1", ft(0.01, -0.005))
        // per-direction fluxes: F^i_{S_k}. diagonal (0_0 <-> 1_1), cross (0_1 <-> 1_0).
        .field_with("mass_flux_0", f(0.03, 0.01))
        .field_with("mass_flux_1", ft(0.03, 0.01))
        .field_with("nrg_flux_0", f(0.04, 0.02))
        .field_with("nrg_flux_1", ft(0.04, 0.02))
        .field_with("mom_flux_0_0", f(0.05, 0.02))
        .field_with("mom_flux_1_1", ft(0.05, 0.02))
        .field_with("mom_flux_0_1", f(0.03, 0.06))
        .field_with("mom_flux_1_0", ft(0.03, 0.06))
        .scalars(&[
            ("dt", 0.01),
            ("a0", 0.0),
            ("ac", 1.0),
            ("mesh_hdil", 0.0),
            ("dx_0", 0.125),
            ("dx_1", 0.125),
            ("x_lo_0", 4.0),
            ("x_lo_1", 4.0),
            // the covariant-energy godunov reconstructs the geodesic-source inertia rho h W^2 =
            // h D^2/rho, so the stage binds the EOS gamma.
            ("schwarzschild_mass", 1.0),
            ("gamma", 5.0 / 3.0),
        ])
        .run();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-11 * (1.0 + a.abs().max(b.abs()));
    for (i, j) in [(1usize, 2usize), (2, 1), (1, 1), (2, 2)] {
        let g = |n: &str, c: [usize; 2]| out.get(c, n);
        assert!(close(g("rho", [i, j]), g("rho", [j, i])), "rho ({i},{j})");
        assert!(close(g("nrg", [i, j]), g("nrg", [j, i])), "nrg ({i},{j})");
        assert!(
            close(g("mom_0", [i, j]), g("mom_1", [j, i])),
            "mom_x({i},{j})={} != mom_y({j},{i})={}",
            g("mom_0", [i, j]),
            g("mom_1", [j, i])
        );
    }
}
