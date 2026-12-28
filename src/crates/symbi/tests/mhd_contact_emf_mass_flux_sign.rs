// =============================================================================
// mhd_contact_emf_mass_flux_sign.rs
//
// the contact edge EMF of the newtonian magnetized gas on a cartesian plane
// upwinds each one-sided EMF derivative on the sign of a face's mass flux. the
// fixture is an alfven wave running along a field B_y with an amplitude that
// falls as 1 / x: the gas moves along x alone, so the mass flux through every
// y face is zero, while the two one-sided derivatives across those faces
// differ.
// - two runs, the wave going up and going down, are mirror images under
//   y -> 1 - y: cells and x faces map j <-> n - 1 - j, y faces and edges map
//   j <-> n - j; v_y, B_x and the y-face mass flux change sign, and v_x, B_y,
//   rho and the edge EMF hold. the seeded arrays obey the map to rounding.
// - a riemann solver returns a rounding residue for the zero mass flux. the
//   EMF takes the centered derivative there, and after one forward-euler step
//   of one timestep the two runs' edge EMFs and face fields obey the map to
//   rounding
// - with a uniform v_y giving a mass flux of 1 or 4 unit roundoffs of rho
//   times the signal speed, of either sign, the EMF is the centered one; at
//   16 and 64 units it is the soft-sign upwind one of that sign. the two
//   differ by a stated fraction of the wave's EMF
// - each holds with the density raised a thousandfold and with every speed
//   lowered a hundredfold, in f64 and in f32
// - hlle returns exactly zero for the resting mass flux and isothermal hlld a
//   residue of 0.42 units in both precisions. adiabatic hlld carries a mass
//   flux of second order in the wave through the y faces, 93 units in f64 and
//   17 in f32 at the amplitudes used, outside the band: its two runs keep the
//   mirror and its drift controls are left to the other three cases
//
// run: cargo test -p symbi --test mhd_contact_emf_mass_flux_sign
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{MhdPrim, MhdPrimG};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

const N: usize = 16;
const DT: f64 = 0.002;
const GAMMA: f64 = 5.0 / 3.0;
/// the field strength over c_s sqrt(rho): the alfven speed along y in units of the sound speed
const FIELD: f64 = 1.5;

/// the state of the fixture at a point: rho, (v_x, v_y), (B_x, B_y), for a wave of amplitude `eps`
/// going up (`sign` = +1) or down (-1) on gas of density `rho` and sound speed `cs` drifting at `vy`
fn state(sign: f64, eps: f64, rho: f64, cs: f64, vy: f64, [x, y]: [f64; 2]) -> [f64; 5] {
    let b = cs * rho.sqrt();
    let w = eps * (2.0 * PI * y).sin() / x;
    [rho, -sign * cs * w, vy, b * w, b * (FIELD - eps * (2.0 * PI * y).cos() / (2.0 * PI * x * x))]
}

macro_rules! suite {
    ($name:ident, $sc:ty, $eps:expr, $resolved:expr, $regime:ident, $eos:ty, $make_eos:expr, $prim:expr, $kernels:expr) => {
        mod $name {
            use super::*;

            type Sim = SimStateGeneric<$regime, 2, 3, Cartesian, $eos, CpuSpace, HostMemory, $sc>;
            const EPS: f64 = $eps;
            const UNIT: f64 = <$sc>::EPSILON as f64;
            /// the solvers whose mass flux through the y faces of the resting gas lies outside the band
            const RESOLVED_AT_REST: &[Solver] = &$resolved;

            fn built(sign: f64, rho: f64, cs: f64, vy: f64) -> Sim {
                let at = move |x: [f64; 2]| state(sign, EPS, rho, cs, vy, x);
                let make_eos: fn(f64) -> $eos = $make_eos;
                let prim: fn([f64; 5], f64) -> _ = $prim;
                Sim::build($regime, make_eos(cs), Cartesian)
                    .cells([N, N])
                    .bounds([1.0, 0.0], [3.0, 1.0])
                    .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
                    .cfl(0.4)
                    .timestepping(Timestepping::Euler)
                    .allocate()
                    .expect("sim construction failed")
                    .set_initial(move |x| prim(at(x), cs))
                    .seed_faces(move |axis, x| if axis == 0 { at(x)[3] as $sc } else { at(x)[4] as $sc })
                    .build()
            }

            /// one forward-euler stage of `DT` from the seeded state: recovery, ghosts, the two flux
            /// sweeps, the edge EMF, the gas update and the constrained-transport curl
            fn step<K: KernelSet<2, 3, HostMemory, $sc>>(sim: &Sim, k: &K) {
                k.c2p(sim);
                k.ghost_fill(sim);
                k.flux(sim, 0);
                k.flux(sim, 1);
                k.efield(sim);
                k.snapshot(sim);
                k.godunov_stage(sim, DT, 0.0, 1.0);
                k.post_godunov(sim, symbi_sim::state::Timestepping::Euler.stage_args(0, DT));
            }

            /// the arrays the mirror relates over columns 2..N-2, each with its parity: cell
            /// arrays over rows 0..N, y-face and edge arrays over rows 1..N
            fn arrays(sim: &Sim) -> Vec<(&'static str, f64, Vec<Vec<f64>>)> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let f = &sim.fields;
                let grab = |field: &dyn Fn([isize; 2]) -> f64, staggered: bool| -> Vec<Vec<f64>> {
                    (2..N as isize - 2).map(|ii| (isize::from(staggered)..N as isize).map(|jj| field([ii, jj])).collect()).collect()
                };
                vec![
                    ("rho", 1.0, grab(&|c| *f.prim.rho.view().at(c) as f64, false)),
                    ("v_x", 1.0, grab(&|c| *f.prim.vel[0].view().at(c) as f64, false)),
                    ("v_y", -1.0, grab(&|c| *f.prim.vel[1].view().at(c) as f64, false)),
                    ("cell B_x", -1.0, grab(&|c| *mhd.bcell[0].view().at(c) as f64, false)),
                    ("cell B_y", 1.0, grab(&|c| *mhd.bcell[1].view().at(c) as f64, false)),
                    ("face B_x", -1.0, grab(&|c| *mhd.bface[0].view().at(c) as f64, false)),
                    ("face B_y", 1.0, grab(&|c| *mhd.bface[1].view().at(c) as f64, true)),
                    ("edge EMF", 1.0, grab(&|c| *mhd.efield.e[0].view().at(c) as f64, true)),
                ]
            }

            /// the largest departure from the mirror of each array of the two runs, over `scale`
            fn mirrored(up: &Sim, down: &Sim, scale: f64) -> Vec<(&'static str, f64)> {
                arrays(up)
                    .into_iter()
                    .zip(arrays(down))
                    .map(|((name, parity, a), (_, _, b))| {
                        let mut worst = 0.0_f64;
                        for (row_a, row_b) in a.iter().zip(&b) {
                            let n = row_a.len();
                            for jj in 0..n {
                                worst = worst.max((row_a[jj] - parity * row_b[n - 1 - jj]).abs() / scale);
                            }
                        }
                        (name, worst)
                    })
                    .collect()
            }

            /// the stage-entry corner-cell EMF v_y B_x - v_x B_y over the plane, rows -1..=N
            fn cell_emf(sim: &Sim) -> Vec<Vec<f64>> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let at = |field: &symbi_grid::Field<$sc, 2, HostMemory>, c: [isize; 2]| *field.view().at(c) as f64;
                (0..N as isize)
                    .map(|ii| (-1..=N as isize).map(|jj| at(&sim.fields.prim.vel[1], [ii, jj]) * at(&mhd.bcell[0], [ii, jj]) - at(&sim.fields.prim.vel[0], [ii, jj]) * at(&mhd.bcell[1], [ii, jj])).collect())
                    .collect()
            }

            /// the gardiner & stone contact EMF at the lower-left corner of cell (i, j) from the
            /// step's stored fluxes, with the soft sign s = f / (|f| + 32 ulp max |f|) of each face's
            /// mass flux, or with the signs of the east and west y faces set to `transverse`: +1 or -1
            /// for a sense of flow, 0 for the centered derivative. returns the EMF and the two y faces'
            /// mass fluxes
            fn contact(sim: &Sim, cells: &[Vec<f64>], i: isize, j: isize, transverse: Option<[f64; 2]>) -> (f64, [f64; 2]) {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let c = |i: isize, j: isize| cells[i as usize][(j + 1) as usize];
                let (ene, enw, ese, esw) = (c(i, j), c(i - 1, j), c(i, j - 1), c(i - 1, j - 1));
                let (en, es) = (-(*mhd.bflux[0][1].view().at([i, j]) as f64), -(*mhd.bflux[0][1].view().at([i, j - 1]) as f64));
                let (ee, ew) = (*mhd.bflux[1][0].view().at([i, j]) as f64, *mhd.bflux[1][0].view().at([i - 1, j]) as f64);
                let (f_n, f_s) = (*sim.fields.flux[0].den.view().at([i, j]) as f64, *sim.fields.flux[0].den.view().at([i, j - 1]) as f64);
                let (f_e, f_w) = (*sim.fields.flux[1].den.view().at([i, j]) as f64, *sim.fields.flux[1].den.view().at([i - 1, j]) as f64);
                let floor = 32.0 * f64::EPSILON * f_n.abs().max(f_s.abs()).max(f_e.abs()).max(f_w.abs());
                let soft = |f: f64| if f.abs() + floor > 0.0 { f / (f.abs() + floor) } else { 0.0 };
                let blend = |s: f64, a: f64, b: f64| 0.5 * ((a + b) + s * (a - b));
                let parts = [
                    blend(transverse.map_or(soft(f_w), |t| t[1]), 2.0 * (es - esw), 2.0 * (en - enw)),
                    blend(transverse.map_or(soft(f_e), |t| t[0]), 2.0 * (ese - es), 2.0 * (ene - en)),
                    blend(soft(f_s), 2.0 * (ew - esw), 2.0 * (ee - ese)),
                    blend(soft(f_n), 2.0 * (enw - ew), 2.0 * (ene - ee)),
                ];
                (0.25 * (es + en + ew + ee) + 0.125 * (parts[0] - parts[1] + parts[2] - parts[3]), [f_e, f_w])
            }

            /// one step of the wave going up on gas drifting at `drift` units of roundoff of the
            /// mass flux scale, over the edges of columns 3..N-3: the kernel's EMF beside the contact
            /// EMF with the soft sign of every face, with the y faces centered, with both upwinded each
            /// way, and with the east one alone upwinded, all over the wave's EMF scale; and the
            /// largest y-face mass flux in roundoff units of rho times the signal speed
            fn stepped(solver: Solver, rho: f64, cs: f64, drift: f64) -> (Vec<[f64; 6]>, f64) {
                let signal = cs * (1.0 + FIELD * FIELD).sqrt();
                let sim = built(1.0, rho, cs, drift * UNIT * signal);
                let kernels: fn(&Sim, Solver, f64) -> _ = $kernels;
                let k = kernels(&sim, solver, cs);
                k.c2p(&sim);
                let cells = cell_emf(&sim);
                step(&sim, &k);
                let scale = EPS * cs * cs * rho.sqrt();
                let (mut out, mut largest) = (Vec::new(), 0.0_f64);
                for i in 3..N as isize - 3 {
                    for j in 1..N as isize {
                        let kernel = *sim.fields.mhd.as_ref().unwrap().efield.e[0].view().at([i, j]) as f64;
                        let (soft, fluxes) = contact(&sim, &cells, i, j, None);
                        let variants = [[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 0.0]].map(|t| contact(&sim, &cells, i, j, Some(t)).0 / scale);
                        out.push([kernel / scale, soft / scale, variants[0], variants[1], variants[2], variants[3]]);
                        largest = largest.max(fluxes[0].abs().max(fluxes[1].abs()) / (UNIT * rho * signal));
                    }
                }
                (out, largest)
            }

            const SCALES: [(f64, f64); 3] = [(1.0, 1.0), (1.0e3, 1.0), (1.0, 1.0e-2)];
            /// the rounding of an edge EMF or a face field of the wave's size, in roundoff units of
            /// the amplitude: sixteen operations on terms of that size
            const ROUNDING: f64 = 16.0 * UNIT;

            fn worst(rows: &[[f64; 6]], a: usize, b: usize) -> f64 {
                rows.iter().map(|r| (r[a] - r[b]).abs()).fold(0.0, f64::max)
            }

            /// the two mirrored runs keep the mirror through one step; where the resting mass flux
            /// lies within one unit, the EMF is the centered one
            #[test]
            fn the_wave_and_its_mirror_image_stay_mirror_images() {
                for solver in [Solver::Hlle, Solver::Hlld] {
                    for (rho, cs) in SCALES {
                        let (up, down) = (built(1.0, rho, cs, 0.0), built(-1.0, rho, cs, 0.0));
                        let kernels: fn(&Sim, Solver, f64) -> _ = $kernels;
                        let (ku, kd) = (kernels(&up, solver, cs), kernels(&down, solver, cs));
                        ku.c2p(&up);
                        kd.c2p(&down);
                        let field = cs * rho.sqrt();
                        let size = |name: &str| EPS * if name.contains('B') { field } else if name == "rho" { rho } else if name == "edge EMF" { cs * field } else { cs };
                        for (name, off) in mirrored(&up, &down, 1.0) {
                            assert!(off <= 4.0 * UNIT * size(name), "{solver:?} rho = {rho} cs = {cs}: the seeded {name} departs from the mirror by {:e} of the amplitude", off / size(name));
                        }
                        step(&up, &ku);
                        step(&down, &kd);
                        for (name, off) in mirrored(&up, &down, 1.0) {
                            if ["face B_x", "face B_y", "edge EMF"].contains(&name) {
                                println!("{} {solver:?} rho = {rho} cs = {cs}: {name} off the mirror by {:.2e} of the amplitude", stringify!($name), off / size(name));
                                assert!(off <= ROUNDING * size(name), "{solver:?} rho = {rho} cs = {cs}: {name} departs from the mirror by {:e} of the amplitude after one step", off / size(name));
                            }
                        }
                        // the two one-sided derivatives across a y face differ, so an upwind choice
                        // made at one face on a rounding residue moves the EMF by far more than
                        // the bound
                        let (rows, resting) = stepped(solver, rho, cs, 0.0);
                        assert!(worst(&rows, 2, 5) > 1.0e-3, "{solver:?}: upwinding one face moves the EMF by {:e}", worst(&rows, 2, 5));
                        println!("   resting y-face mass flux {resting:.3} units; kernel off the centered EMF by {:.2e}", worst(&rows, 0, 2));
                        if resting <= 1.0 {
                            assert!(worst(&rows, 0, 2) <= ROUNDING, "{solver:?} rho = {rho} cs = {cs}: the EMF departs from the centered one by {:e} with a resting flux of {resting} units", worst(&rows, 0, 2));
                        } else {
                            assert!(resting > 8.0 && RESOLVED_AT_REST.contains(&solver), "{solver:?} rho = {rho} cs = {cs}: a resting flux of {resting} units");
                        }
                    }
                }
            }

            /// a uniform drift along y of a known mass flux: inside the band the centered EMF, outside
            /// it the soft-sign upwind EMF of that sense, at every density and speed scale
            #[test]
            fn a_known_transverse_mass_flux_is_centered_inside_the_band_and_upwinded_outside_it() {
                for solver in [Solver::Hlle, Solver::Hlld] {
                    if RESOLVED_AT_REST.contains(&solver) {
                        continue;
                    }
                    for (rho, cs) in SCALES {
                        for drift in [1.0, -1.0, 4.0, -4.0] {
                            let (rows, flux) = stepped(solver, rho, cs, drift);
                            // the solver's residue of up to half a unit rides on the imposed flux
                            assert!((flux - drift.abs()).abs() < 1.0, "the imposed flux reads {flux} units against {drift}");
                            assert!(worst(&rows, 0, 2) <= ROUNDING, "{solver:?} rho = {rho} cs = {cs} drift = {drift}: the EMF departs from the centered one by {:e}", worst(&rows, 0, 2));
                        }
                        for drift in [16.0, -16.0, 64.0, -64.0] {
                            let (rows, flux) = stepped(solver, rho, cs, drift);
                            // the solver's residue of up to half a unit rides on the imposed flux
                            assert!((flux - drift.abs()).abs() < 1.0, "the imposed flux reads {flux} units against {drift}");
                            // the soft-sign EMF is the upwind one of the drift's sense, and stands
                            // apart from the centered one and from the other sense by more than the
                            // bound: a uniform drift upwinds the east and west faces alike, whose
                            // contributions enter with opposite signs, so the distance is the
                            // variation of the one-sided derivatives along x
                            let (sense, other) = if drift > 0.0 { (3, 4) } else { (4, 3) };
                            assert!(worst(&rows, 1, sense) < 1.0e-6 && worst(&rows, 1, 2) > 8.0 * ROUNDING && worst(&rows, 1, other) > 8.0 * ROUNDING, "{solver:?} drift = {drift}: the soft-sign EMF stands {:e} from its sense, {:e} from centered", worst(&rows, 1, sense), worst(&rows, 1, 2));
                            println!("{} {solver:?} rho = {rho} cs = {cs} drift = {drift}: kernel off the soft-sign EMF by {:.2e}, which stands {:.2e} from centered", stringify!($name), worst(&rows, 0, 1), worst(&rows, 1, 2));
                            assert!(worst(&rows, 0, 1) <= ROUNDING, "{solver:?} rho = {rho} cs = {cs} drift = {drift}: the EMF departs from the soft-sign upwind one by {:e}", worst(&rows, 0, 1));
                        }
                    }
                }
            }
        }
    };
}

suite!(
    isothermal_f64, f64, 1.0e-6, [], IsothermalMhd, Isothermal<f64>,
    |cs| Isothermal { cs },
    |w, _| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new([w[1], w[2], 0.0])), Tensor::new([w[3], w[4], 0.0])),
    |sim, solver, cs| IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(cs, 0.4, 0.0, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
);
suite!(
    adiabatic_f64, f64, 1.0e-6, [Solver::Hlld], NewtonianMhd, IdealGas<f64>,
    |_| IdealGas { gamma: GAMMA },
    |w, cs| MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], 0.0]), Pressure(w[0] * cs * cs / GAMMA)), Tensor::new([w[3], w[4], 0.0])),
    |sim, solver, _| NewtonianMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, 0.0, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
);
suite!(
    isothermal_f32, f32, 1.0e-2, [], IsothermalMhd, Isothermal<f32>,
    |cs| Isothermal { cs: cs as f32 },
    |w, _| MhdPrimG::<f32, 3, IsoModel>::new(PrimG::isothermal(Density(w[0] as f32), Tensor::new([w[1] as f32, w[2] as f32, 0.0])), Tensor::new([w[3] as f32, w[4] as f32, 0.0])),
    |sim, solver, cs| IsothermalMhdSubstrateKernelSet::<HostMemory, f32, 2>::new(cs, 0.4, 0.0, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
);
suite!(
    adiabatic_f32, f32, 1.0e-2, [Solver::Hlld], NewtonianMhd, IdealGas<f32>,
    |_| IdealGas { gamma: GAMMA as f32 },
    |w, cs| MhdPrim::new(Prim::adiabatic(Density(w[0] as f32), Tensor::new([w[1] as f32, w[2] as f32, 0.0]), Pressure((w[0] * cs * cs / GAMMA) as f32)), Tensor::new([w[3] as f32, w[4] as f32, 0.0])),
    |sim, solver, _| NewtonianMhdSubstrateKernelSet::<HostMemory, f32, 2>::new(GAMMA, 0.4, 0.0, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
);
