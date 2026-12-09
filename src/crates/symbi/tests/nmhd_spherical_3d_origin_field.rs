// =============================================================================
// nmhd_spherical_3d_origin_field.rs
//
// the Newtonian magnetized gas on a full spherical (r, theta, phi) ball whose
// first radial shell touches r = 0, carrying a field whose value at the origin
// changes in time.
// - uniform density, uniform velocity U e_v and the field
//   B = (B0 + K (x . e_v - U t)) e_b with e_b normal to e_v: the field has no
//   divergence, its tension vanishes, and with p + B^2 / 2 uniform the gas and
//   magnetic pressure gradients cancel, so the whole profile translates through
//   the origin. e_v and e_b are oblique to the polar axis
// - the staggered faces are seeded as the discrete curl of the vector potential
//   F(x . e_v) e_b x e_v, F' = B0 + K s, sampled on the edges, so the
//   constrained-transport divergence starts at roundoff
// - the radial face at r = 0 has zero area: the loop of the electromotive force
//   around it has zero length and its stored value belongs to no flux. the
//   stored value is set to two distinct finite numbers and the two runs are
//   compared bit for bit
// - the first shell is read at matched time against the translated profile:
//   the cartesian velocity, the gas pressure, the cell field, the theta and phi
//   faces and the outer radial face, three or more polar rings from the poles
//   and, separately, over every ring
//
// - a diagnostic record carries the profile on three jointly refined grids with
//   the faces of zero area on the polar axis held, set to the field's own value
//   after every step, or set from the azimuthal faces of the ring beside them
//
// run: cargo test -p symbi --test nmhd_spherical_3d_origin_field -- --nocapture
// record: ORIGIN_POLE_FACES=held|current|ring cargo test --release -p symbi --test nmhd_spherical_3d_origin_field -- --ignored --nocapture
// =============================================================================
use std::f64::consts::PI;

use symbi::prelude::KernelSet;
use symbi::regimes::mhd_substrate::{bcell_from_bface, ct_curl};
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet3D;
use symbi::sim::evolve::{evolve, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, EnergyDensity, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::{Cons, Prim};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<NewtonianMhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = NewtonianMhdSubstrateKernelSet3D<HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
const RADIUS: f64 = 1.0;
/// the direction of the flow
const E_V: [f64; 3] = [0.48, 0.36, 0.8];
/// the direction of the field: normal to the flow, half a radian from the horizontal
const E_B: [f64; 3] = [0.8333818818409136, -0.4719417909822808, -0.2876553231625218];
const B0: f64 = 0.5;
/// the uniform total pressure p + B^2 / 2
const TOTAL: f64 = 1.5;
const T_END: f64 = 0.125;

/// the flow speed U and the gradient K of the field along the flow
#[derive(Debug, Clone, Copy)]
struct Case {
    speed: f64,
    slope: f64,
}

/// the profile carried through the origin
const MOVING: Case = Case { speed: 2.0, slope: 0.6 };
/// gas at rest in a uniform field
const STATIC: Case = Case { speed: 0.0, slope: 0.0 };
/// the polar angle beside each pole left out of the first set of cells read: three rings of 16
const POLAR_MARGIN: f64 = 3.0 * PI / 16.0;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the distance of the point (r, theta, phi) along the flow, in the frame moving with it
fn phase(case: Case, [r, theta, phi]: [f64; 3], t: f64) -> f64 {
    r * dot(frame(theta, phi)[0], E_V) - case.speed * t
}

/// the field strength at a phase
fn strength(case: Case, s: f64) -> f64 {
    B0 + case.slope * s
}

/// the stored components of a cartesian vector at (theta, phi)
fn stored(v: [f64; 3], [_, theta, phi]: [f64; 3]) -> [f64; 3] {
    let basis = frame(theta, phi);
    std::array::from_fn(|kk| dot(basis[kk], v))
}

/// the stored field at a point and time
fn field(case: Case, x: [f64; 3], t: f64) -> [f64; 3] {
    let b = strength(case, phase(case, x, t));
    stored(E_B.map(|e| b * e), x)
}

/// the stored vector potential F(s) e_b x e_v at a point of the initial state
fn potential(case: Case, x: [f64; 3]) -> [f64; 3] {
    let s = phase(case, x, 0.0);
    let f = B0 * s + 0.5 * case.slope * s * s;
    stored(cross(E_B, E_V).map(|e| f * e), x)
}

fn gas_pressure(case: Case, x: [f64; 3], t: f64) -> f64 {
    let b = strength(case, phase(case, x, t));
    TOTAL - 0.5 * b * b
}

/// how the staggered faces are seeded
#[derive(Debug, Clone, Copy, PartialEq)]
enum Seed {
    /// the discrete curl of the edge-sampled vector potential, with `slot` stored on every
    /// radial face at r = 0
    Curl { slot: f64 },
    /// the field's own value at each face
    Sampled,
}

/// the ball on `cells` carrying `case`
fn build(case: Case, cells: [usize; 3], seed: Seed) -> (Sim, Kern) {
    let hi = [RADIUS, PI, 2.0 * PI];
    let dx: [f64; 3] = std::array::from_fn(|a| hi[a] / cells[a] as f64);
    let sim = Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin([0.0; 3])
        .spacing(dx)
        .boundaries(Boundaries::per_axis([[BoundaryType::Axis, BoundaryType::Outflow], [BoundaryType::Axis; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .allocate()
        .expect("spherical 3D construction")
        .set_initial(move |x| {
            let v = stored(E_V.map(|e| case.speed * e), x);
            MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new(v), Pressure(gas_pressure(case, x, 0.0))), Tensor::new(field(case, x, 0.0)))
        })
        .seed_faces(move |axis, x| field(case, x, 0.0)[axis])
        .build();
    let k = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated);
    if let Seed::Curl { slot } = seed {
        seed_curl(case, &sim, slot);
    }
    // the cell field the scheme derives from the seeded faces, and the conserved state that
    // carries it with the exact velocity and gas pressure
    bcell_from_bface::<3, 3, HostMemory, f64>(&sim, true);
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    for c in sim.geom.interior.iter() {
        let x = sim.geom.cell_coord(c);
        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
        let prim = MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new(stored(E_V.map(|e| case.speed * e), x)), Pressure(gas_pressure(case, x, 0.0))), Tensor::new(b));
        let cons = sim.physics.regime.to_conserved(&sim.physics.eos, &prim);
        sim.fields.cons.scatter(c, Cons::adiabatic(Density(cons.den()), *cons.mom(), EnergyDensity(cons.nrg())));
    }
    (sim, k)
}

/// the staggered faces as the discrete curl of the edge-sampled vector potential, the faces of
/// zero area on the polar axis at the field's own value there, and the faces at r = 0 at `slot`
fn seed_curl(case: Case, sim: &Sim, slot: f64) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    for d in 0..3 {
        for f in mhd.bface[d].domain().clone().iter() {
            mhd.bface[d].view_mut().set(f, 0.0);
        }
        // the edge along axis d sits at the center of its own axis and on the low faces of the others
        let loc: [Loc; 3] = std::array::from_fn(|a| if a == d { Loc::Center } else { Loc::Face });
        for e in mhd.efield[d].domain().clone().iter() {
            mhd.efield[d].view_mut().set(e, -potential(case, sim.geom.stagger_coord(e, loc))[d]);
        }
    }
    ct_curl::<3, 3, HostMemory, f64>(sim, 1.0);
    for d in 0..3 {
        for e in mhd.efield[d].domain().clone().iter() {
            mhd.efield[d].view_mut().set(e, 0.0);
        }
    }
    for f in int.extend(1, 0, 1).iter() {
        if f[1] == int.spaces[1].lo || f[1] == int.spaces[1].hi {
            let x = sim.geom.face_coord(f, 1);
            mhd.bface[1].view_mut().set(f, field(case, x, 0.0)[1]);
        }
    }
    for f in int.extend(0, 0, 1).iter() {
        if f[0] == int.spaces[0].lo {
            mhd.bface[0].view_mut().set(f, slot);
        }
    }
}

/// the largest errors of one radial shell against the translated profile at the run's time
#[derive(Debug, Clone, Copy, Default)]
struct Shell {
    /// the cartesian velocity error
    velocity: f64,
    /// the gas pressure error over the total pressure
    pressure: f64,
    /// the cell field error over B0, each stored component against the profile at the cell center
    cell_field: [f64; 3],
    /// the radial cell field against the profile at the volume centroid 3 dr / 4, over B0
    radial_at_centroid: f64,
    /// the outer radial face and the theta and phi faces of positive area, over B0
    faces: [f64; 3],
}

/// the radial shell `shell` at the run's time, over the cells `POLAR_MARGIN` or more from the
/// poles and over every cell
fn read(case: Case, sim: &Sim, k: &Kern, shell: isize) -> [Shell; 2] {
    k.c2p(sim);
    let (int, t) = (&sim.geom.interior, sim.time);
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let (ilo, jlo, jhi) = (int.spaces[0].lo, int.spaces[1].lo, int.spaces[1].hi);
    let mut out = [Shell::default(); 2];
    for c in int.iter().filter(|c| c[0] == ilo + shell) {
        let x = sim.geom.cell_coord(c);
        let basis = frame(x[1], x[2]);
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let cartesian: [f64; 3] = std::array::from_fn(|ll| (0..3).map(|kk| basis[kk][ll] * v[kk]).sum::<f64>() - case.speed * E_V[ll]);
        let pre = *sim.fields.prim.pre.as_ref().expect("pressure").view().at(c);
        let want = field(case, x, t);
        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
        let (lo, hi) = (shell as f64 * sim.geom.dx[0], (shell + 1) as f64 * sim.geom.dx[0]);
        let centroid = field(case, [0.75 * (hi.powi(4) - lo.powi(4)) / (hi.powi(3) - lo.powi(3)), x[1], x[2]], t)[0];
        let mut faces = [0.0f64; 3];
        for d in 0..3 {
            // the outer radial face, and both theta and phi faces of the cell
            for side in if d == 0 { 1..2 } else { 0..2 } {
                let mut f = c;
                f[d] += side;
                if d == 1 && (f[1] == jlo || f[1] == jhi) {
                    continue;
                }
                let got = *mhd.bface[d].view().at(f);
                faces[d] = faces[d].max((got - field(case, sim.geom.face_coord(f, d), t)[d]).abs() / B0);
            }
        }
        let interior_rings = x[1] > POLAR_MARGIN && x[1] < PI - POLAR_MARGIN;
        for (which, s) in out.iter_mut().enumerate() {
            if which == 0 && !interior_rings {
                continue;
            }
            s.velocity = s.velocity.max(dot(cartesian, cartesian).sqrt());
            s.pressure = s.pressure.max((pre - gas_pressure(case, x, t)).abs() / TOTAL);
            for kk in 0..3 {
                s.cell_field[kk] = s.cell_field[kk].max((b[kk] - want[kk]).abs() / B0);
                s.faces[kk] = s.faces[kk].max(faces[kk]);
            }
            s.radial_at_centroid = s.radial_at_centroid.max((b[0] - centroid).abs() / B0);
        }
    }
    out
}

fn divergence(sim: &Sim) -> f64 {
    sim.conservation_diag().expect("diag").div_b.expect("div b")
}

fn report(label: &str, cells: [usize; 3], sim: &Sim, shells: &[Shell; 2]) {
    for (which, s) in shells.iter().enumerate() {
        println!(
            "{label} {cells:?} {}: velocity {:.3e} pressure {:.3e} cell B {:.3e} {:.3e} {:.3e} B_r at centroid {:.3e} faces {:.3e} {:.3e} {:.3e} div B {:.3e} t {:.4} steps {}",
            ["off the poles", "every ring"][which],
            s.velocity,
            s.pressure,
            s.cell_field[0],
            s.cell_field[1],
            s.cell_field[2],
            s.radial_at_centroid,
            s.faces[0],
            s.faces[1],
            s.faces[2],
            divergence(sim),
            sim.time,
            sim.iteration
        );
    }
}

/// every stored value the run evolves or recovers, apart from the radial faces at r = 0
fn fingerprint(sim: &Sim, k: &Kern) -> Vec<u64> {
    k.c2p(sim);
    let int = &sim.geom.interior;
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let mut bits = Vec::new();
    for c in int.iter() {
        bits.push(sim.fields.prim.rho.view().at(c).to_bits());
        bits.push(sim.fields.prim.pre.as_ref().expect("pressure").view().at(c).to_bits());
        for kk in 0..3 {
            bits.push(sim.fields.prim.vel[kk].view().at(c).to_bits());
            bits.push(mhd.bcell[kk].view().at(c).to_bits());
        }
    }
    for d in 0..3 {
        for f in int.extend(d, 0, 1).iter() {
            if d == 0 && f[0] == int.spaces[0].lo {
                continue;
            }
            bits.push(mhd.bface[d].view().at(f).to_bits());
        }
    }
    bits
}

#[test]
fn the_seeded_faces_are_the_profile_and_carry_no_divergence() {
    let cells = [8, 16, 32];
    let (sim, k) = build(MOVING, cells, Seed::Curl { slot: 0.0 });
    let shells = read(MOVING, &sim, &k, 0);
    report("seeded", cells, &sim, &shells);
    let div = divergence(&sim);
    assert!(div < 1.0e-11, "the seeded divergence is {div:e}");
    assert!((dot(E_V, E_B).abs() < 1.0e-15) && (dot(E_B, E_B) - 1.0).abs() < 1.0e-15, "e_b is a unit vector normal to e_v");
    // the discrete curl of the sampled potential is the face average to second order: 2.9e-2 and
    // 4.1e-2 of B0 on these cells, where the opposite sign of the potential gives 2
    assert!(shells[1].faces.iter().all(|e| *e < 0.1), "the seeded faces against the profile: {:?}", shells[1].faces);
}

/// along a ray the radial component of a field linear in the cartesian point is a + b r. with
/// each face at the field's own value the radial cell field of every shell, the first included,
/// is the field at the middle of the shell; the outer face of the first shell alone lies
/// b dr / 2 away
#[test]
fn the_first_shell_reads_a_linear_radial_field_at_its_middle() {
    let cells = [8, 16, 32];
    let (sim, _) = build(MOVING, cells, Seed::Sampled);
    let int = &sim.geom.interior;
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    // the faces at r = 0 hold a value far from the profile, so a cell field that reads them
    // misses the profile by order one
    for f in int.extend(0, 0, 1).iter().filter(|f| f[0] == int.spaces[0].lo) {
        mhd.bface[0].view_mut().set(f, -3.0);
    }
    bcell_from_bface::<3, 3, HostMemory, f64>(&sim, true);
    let (mut worst, mut outer, mut read) = (0.0f64, 0.0f64, 0);
    for c in int.iter() {
        let want = field(MOVING, sim.geom.cell_coord(c), 0.0)[0];
        let error = (*mhd.bcell[0].view().at(c) - want).abs();
        assert!(error < 1.0e-13, "the radial cell field at {c:?} is {error:e} from the field at the middle of the shell");
        worst = worst.max(error);
        if c[0] == int.spaces[0].lo {
            read += 1;
            let mut f = c;
            f[0] += 1;
            outer = outer.max((*mhd.bface[0].view().at(f) - want).abs());
        }
    }
    println!("sampled {cells:?}: radial cell field within {worst:.3e} of the profile; the outer face of the first shell within {outer:.3e}");
    assert_eq!(read, cells[1] * cells[2], "the first shell was read");
    assert!(outer > 1.0e-2, "the outer face lies {outer:e} from the middle of the first shell; the comparison is blind to the rule");
}

#[test]
fn the_radial_face_at_the_origin_stays_finite_through_a_step() {
    let (mut sim, k) = build(MOVING, [8, 16, 32], Seed::Curl { slot: 0.25 });
    evolve(&mut sim, &k, 1.0e-4).expect("evolve");
    let int = &sim.geom.interior;
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let (mut read, mut bad, mut moved) = (0, 0, 0);
    for f in int.extend(0, 0, 1).iter().filter(|f| f[0] == int.spaces[0].lo) {
        read += 1;
        let value = *mhd.bface[0].view().at(f);
        if !value.is_finite() {
            bad += 1;
        }
        if value != 0.25 {
            moved += 1;
        }
    }
    assert!(sim.iteration >= 1, "the run took {} steps", sim.iteration);
    assert_eq!(read, 16 * 32, "the faces at the origin were read");
    assert_eq!(bad, 0, "{bad} of {read} radial faces at r = 0 are not finite after {} steps", sim.iteration);
    assert_eq!(moved, 0, "{moved} of {read} radial faces at r = 0 left their stored value");
}

/// the same state with two stored values on the faces at r = 0: every recovered primitive, every
/// cell field, every face of positive area and the divergence agree bit for bit
#[test]
fn the_stored_value_at_the_origin_face_leaves_the_run_unchanged() {
    let cells = [8, 16, 32];
    let runs: Vec<Vec<u64>> = [0.25, -3.0]
        .iter()
        .map(|slot| {
            let (mut sim, k) = build(MOVING, cells, Seed::Curl { slot: *slot });
            let mut bits = fingerprint(&sim, &k);
            evolve(&mut sim, &k, 0.02).expect("evolve");
            assert!(sim.iteration > 20, "the run took {} steps", sim.iteration);
            bits.extend(fingerprint(&sim, &k));
            bits.push(divergence(&sim).to_bits());
            bits
        })
        .collect();
    let differing = runs[0].iter().zip(&runs[1]).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "{differing} of {} stored values differ between the two values of the face at r = 0", runs[0].len());
}

/// the profile carried U T_END = R / 4 on jointly refined cells: the first shell off the poles
/// against the translated profile, and its largest errors over every ring
#[test]
fn the_profile_translates_through_the_origin() {
    // the premise: the field at the origin changes by a fair fraction of itself
    let change = MOVING.slope * MOVING.speed * T_END / B0;
    assert!(change > 0.25, "the field at the origin changes by {change} of B0");
    let mut first = Vec::new();
    for cells in [[8, 16, 32], [16, 32, 64]] {
        let (mut sim, k) = build(MOVING, cells, Seed::Curl { slot: 0.25 });
        evolve(&mut sim, &k, T_END).expect("evolve");
        assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {}", sim.time);
        let div = divergence(&sim);
        assert!(div < 1.0e-9, "{cells:?}: max |div B| is {div:e} at t = {T_END}");
        for shell in [0, cells[0] as isize / 4] {
            let shells = read(MOVING, &sim, &k, shell);
            report(&format!("carried shell {shell}"), cells, &sim, &shells);
            if shell == 0 {
                first.push(shells);
            }
        }
    }
    let (coarse, fine) = (first[0], first[1]);
    // off the poles the velocity and the pressure fall with the cells: the velocity error, measured
    // 9.51e-2 and 4.14e-2 at U = 2, and 2.55e-2 on (32, 64, 128); the pressure 4.04e-2 and 1.19e-2
    // of the total, and 3.3e-3 on (32, 64, 128). the field of the first shell stays level: B_r
    // lies 4.6e-2, 2.9e-2 and 3.9e-2 of B0 from the profile on the three grids and B_theta
    // 4.2e-2, 3.5e-2 and 4.3e-2, while the shell a quarter of the radius out falls from 2.1e-2
    // to 1.2e-2 to 4.1e-3. the field is held under its measured level on (16, 32, 64)
    assert!(fine[0].velocity < 5.0e-2 && fine[0].velocity < 0.55 * coarse[0].velocity, "velocity error {:.3e} then {:.3e}", coarse[0].velocity, fine[0].velocity);
    assert!(fine[0].pressure < 1.5e-2 && fine[0].pressure < 0.4 * coarse[0].pressure, "pressure error {:.3e} then {:.3e}", coarse[0].pressure, fine[0].pressure);
    for kk in 0..3 {
        assert!(fine[0].cell_field[kk] < 4.0e-2, "cell field {kk}: {:.3e} then {:.3e}", coarse[0].cell_field[kk], fine[0].cell_field[kk]);
        assert!(fine[0].faces[kk] < 4.2e-2, "faces {kk}: {:.3e} then {:.3e}", coarse[0].faces[kk], fine[0].faces[kk]);
    }
    // over every ring the velocity and the pressure fall with the cells: measured 0.117 and
    // 5.85e-2, 0.111 and 3.0e-2
    assert!(fine[1].velocity < 7.0e-2 && fine[1].velocity < 0.6 * coarse[1].velocity, "velocity error over every ring {:.3e} then {:.3e}", coarse[1].velocity, fine[1].velocity);
    assert!(fine[1].pressure < 3.6e-2 && fine[1].pressure < 0.4 * coarse[1].pressure, "pressure error over every ring {:.3e} then {:.3e}", coarse[1].pressure, fine[1].pressure);
}

/// gas at rest in a uniform field oblique to the polar axis: the first shell holds the field and
/// stays at rest as the field is carried through 40 or more steps
#[test]
fn the_uniform_field_holds_the_first_shell_at_rest() {
    let mut carried = Vec::new();
    for cells in [[8, 16, 32], [8, 32, 64]] {
        let (mut sim, k) = build(STATIC, cells, Seed::Curl { slot: 0.25 });
        let before = read(STATIC, &sim, &k, 0);
        report("uniform seeded", cells, &sim, &before);
        evolve(&mut sim, &k, 0.01).expect("evolve");
        assert!(sim.iteration >= 40, "the run took {} steps", sim.iteration);
        let after = read(STATIC, &sim, &k, 0);
        report("uniform carried", cells, &sim, &after);
        let div = divergence(&sim);
        assert!(div < 1.0e-9, "{cells:?}: max |div B| is {div:e}");
        carried.push(after);
    }
    let (coarse, fine) = (carried[0], carried[1]);
    // the discrete curl of the sampled potential leaves the seeded faces 4.9e-3 and 1.2e-3 of B0
    // from uniform off the poles; the velocity it drives is 1.21e-3 and 4.6e-4 of the unit speed,
    // against an Alfven speed of 0.5, and falls with the angular cells
    assert!(fine[0].velocity < 6.0e-4 && fine[0].velocity < 0.5 * coarse[0].velocity, "velocity {:.3e} then {:.3e}", coarse[0].velocity, fine[0].velocity);
    assert!(fine[0].pressure < 6.0e-4, "pressure error {:.3e}", fine[0].pressure);
    assert!(fine[0].cell_field.iter().all(|e| *e < 5.0e-3), "cell field {:?}", fine[0].cell_field);
    assert!(fine[1].velocity < 4.0e-3 && fine[1].cell_field.iter().all(|e| *e < 1.2e-2), "over every ring: velocity {:.3e}, cell field {:?}", fine[1].velocity, fine[1].cell_field);
}

/// the faces of zero area on the polar axis from the azimuthal faces of the ring beside them:
/// the field across the axis is one cartesian vector (B_x, B_y) on each radial cell, the first
/// azimuthal harmonic of B_phi = -B_x sin(phi) + B_y cos(phi) around the ring, and the polar
/// component on the pole's face at phi is its projection on theta_hat there
fn set_pole_faces_from_ring(sim: &Sim) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    let (jlo, jhi, klo, khi) = (int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi);
    let count = (khi - klo) as f64;
    for ii in int.spaces[0].lo..int.spaces[0].hi {
        for (pole, ring, sign) in [(jlo, jlo, 1.0), (jhi, jhi - 1, -1.0)] {
            let (mut bx, mut by) = (0.0, 0.0);
            for kk in klo..khi {
                let f = [ii, ring, kk];
                let (sp, cp) = sim.geom.face_coord(f, 2)[2].sin_cos();
                let b = *mhd.bface[2].view().at(f);
                bx -= 2.0 * b * sp / count;
                by += 2.0 * b * cp / count;
            }
            for kk in klo..khi {
                let f = [ii, pole, kk];
                let (sp, cp) = sim.geom.face_coord(f, 1)[2].sin_cos();
                mhd.bface[1].view_mut().set(f, sign * (bx * cp + by * sp));
            }
        }
    }
}

/// the profile carried through the origin on three jointly refined grids, the first shell and
/// the shell a quarter of the radius out. `ORIGIN_POLE_FACES` selects how the faces of zero area
/// on the polar axis are treated: `held` at their seeded value, `current` at the field's own
/// value after every step, or `ring` from the azimuthal faces of the ring beside them
#[test]
#[ignore = "diagnostic record; prints the first shell on three grids; run in release"]
fn the_first_shell_on_three_grids() {
    let arm = std::env::var("ORIGIN_POLE_FACES").unwrap_or_else(|_| "held".to_string());
    assert!(["held", "current", "ring"].contains(&arm.as_str()), "ORIGIN_POLE_FACES is held, current or ring");
    for cells in [[8, 16, 32], [16, 32, 64], [32, 64, 128]] {
        let (mut sim, k) = build(MOVING, cells, Seed::Curl { slot: 0.25 });
        evolve_with_callback(&mut sim, &k, T_END, 1, |s| {
            let mhd = s.fields.mhd.as_ref().expect("mhd fields");
            let int = &s.geom.interior;
            match arm.as_str() {
                "current" => {
                    for f in int.extend(1, 0, 1).iter().filter(|f| f[1] == int.spaces[1].lo || f[1] == int.spaces[1].hi) {
                        mhd.bface[1].view_mut().set(f, field(MOVING, s.geom.face_coord(f, 1), s.time)[1]);
                    }
                }
                "ring" => set_pole_faces_from_ring(s),
                _ => return,
            }
            bcell_from_bface::<3, 3, HostMemory, f64>(s, true);
            k.ghost_fill(s);
        })
        .expect("evolve");
        assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {}", sim.time);
        for shell in [0, cells[0] as isize / 4] {
            report(&format!("pole faces {arm}, shell {shell}"), cells, &sim, &read(MOVING, &sim, &k, shell));
        }
    }
}
