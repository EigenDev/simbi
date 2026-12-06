// =============================================================================
// isothermal_spherical_rtheta_plane_sound.rs
//
// the isothermal gas on a static axisymmetric spherical (r, theta) grid with
// the two meridional velocity components, against a plane sound wave running
// along the symmetry axis.
// - with z = r cos(theta), the wave drho = rho_0 a sin(k (z - s c t)),
//   v = s c a sin(k (z - s c t)) z_hat solves the linearized equations of gas at
//   rest under one sound speed c; it is axisymmetric, and its stored components
//   are v_r = v cos(theta), v_theta = -v sin(theta)
// - the wave vector lies along r_hat near the poles and along theta_hat at the
//   equator, so the wave crosses the grid at every angle, through the radial and
//   polar flux differences and the pressure terms 2 p / r and p cot(theta) / r of
//   the momentum equations
// - the grid is 1 < r < 3, 0.5 < theta < pi - 0.5 with open faces; the fields are
//   read in 1.6 < r < 2.4, 1 < theta < pi - 1, 0.6 or more inside the faces,
//   where sound from them covers 0.3 by the end of the comparison at t = 0.3
// - each run is half the difference of the runs at +a and -a, which leaves the
//   wave and cancels what the uniform gas does by itself; half their sum is that
//   remainder, read apart
// - the signed phase speed is read from the density and from v_z in four parts
//   of the read region, toward the pole and at the equator, inner and outer, in
//   both directions, on three grids
//
// run: cargo test -p symbi --test isothermal_spherical_rtheta_plane_sound
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::Spherical;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const RHO: f64 = 1.0;
const CS: f64 = 1.0;
const WAVELENGTH: f64 = 0.5;
const EPS: f64 = 1.0e-6;
const LO: [f64; 2] = [1.0, 0.5];
const HI: [f64; 2] = [3.0, PI - 0.5];
const READ_R: [f64; 2] = [1.6, 2.4];
const READ_THETA: [f64; 2] = [1.0, PI - 1.0];
const T_END: f64 = 0.3;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;

type Sim = SimCpu<IsoNewtonian, 2, Spherical, Isothermal<f64>>;

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

/// r, theta, and the density over rho_0 less one, v_r and v_theta over c, of each cell read
type Cells = Vec<[f64; 5]>;

/// the cells read at t = `T_END` of the wave of signed amplitude `amplitude` running along
/// `sign` z, laid down for the sound speed `CS` and evolved under `evolved`; and the first step
fn evolve_wave(cells: [usize; 2], sign: f64, amplitude: f64, evolved: f64) -> (Cells, f64) {
    let dx: [f64; 2] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: evolved }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(dx)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r, theta]: [f64; 2]| {
            let a = amplitude * (wavenumber() * r * theta.cos()).sin();
            PrimG::isothermal(Density(RHO * (1.0 + a)), Tensor::new([sign * CS * a * theta.cos(), -sign * CS * a * theta.sin()]))
        })
        .build();
    let sub = sim.substrate().theta(THETA);
    let mut dt = 0.0;
    evolve_with_callback(&mut sim, &sub, T_END, 1, |s| {
        if dt == 0.0 {
            dt = s.dt;
        }
    })
    .expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let read = sim
        .geom
        .interior
        .iter()
        .filter_map(|c| {
            let [r, theta]: [f64; 2] = std::array::from_fn(|a| sim.geom.x_lo[a] + (c[a] as f64 + 0.5) * sim.geom.dx[a]);
            let inside = r > READ_R[0] && r < READ_R[1] && theta > READ_THETA[0] && theta < READ_THETA[1];
            inside.then(|| [r, theta, *sim.fields.prim.rho.view().at(c) / RHO - 1.0, *sim.fields.prim.vel[0].view().at(c) / CS, *sim.fields.prim.vel[1].view().at(c) / CS])
        })
        .collect();
    (read, dt)
}

/// the wave alone, over its amplitude, and the largest remainder of the uniform gas, from the
/// runs at +a and -a
fn wave(cells: [usize; 2], sign: f64, evolved: f64) -> (Cells, f64, f64) {
    let (plus, dt) = evolve_wave(cells, sign, EPS, evolved);
    let (minus, _) = evolve_wave(cells, sign, -EPS, evolved);
    let mut remainder = 0.0f64;
    let half = plus
        .iter()
        .zip(&minus)
        .map(|(p, m)| {
            for ff in 2..5 {
                remainder = remainder.max((0.5 * (p[ff] + m[ff])).abs());
            }
            [p[0], p[1], 0.5 * (p[2] - m[2]) / EPS, 0.5 * (p[3] - m[3]) / EPS, 0.5 * (p[4] - m[4]) / EPS]
        })
        .collect();
    (half, dt, remainder / EPS)
}

#[derive(Debug)]
struct Part {
    cells: usize,
    /// the signed distance the wave has run over c t, from the density and from v_z
    speed: [f64; 2],
    /// the amplitudes of the density and of v_z over the seeded one
    amplitude: [f64; 2],
    /// the rms of the velocity across z over the rms of v_z
    across: f64,
}

/// the least-squares fit a sin(k z) + b cos(k z) of a field over the cells
fn fit(cells: &[&[f64; 5]], field: impl Fn(&[f64; 5]) -> f64) -> (f64, f64) {
    let (mut ss, mut sc, mut cc, mut fs, mut fc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for w in cells {
        let (s, c) = (wavenumber() * w[0] * w[1].cos()).sin_cos();
        ss += s * s;
        sc += s * c;
        cc += c * c;
        fs += field(w) * s;
        fc += field(w) * c;
    }
    let det = ss * cc - sc * sc;
    ((fs * cc - fc * sc) / det, (fc * ss - fs * sc) / det)
}

/// the four parts: toward the poles (|cos(theta)| above 0.42) and about the equator (below
/// 0.25), each inside and outside r = 2
fn parts(cells: &Cells, sign: f64) -> Vec<Part> {
    let mut out = Vec::new();
    for polar in [true, false] {
        for inner in [true, false] {
            let part: Vec<&[f64; 5]> = cells.iter().filter(|w| (if polar { w[1].cos().abs() > 0.42 } else { w[1].cos().abs() < 0.25 }) && ((w[0] < 2.0) == inner)).collect();
            let vz = |w: &[f64; 5]| w[3] * w[1].cos() - w[4] * w[1].sin();
            // a sin(k z - advance) has coefficients a cos and -a sin of the advance
            let read = |(s, c): (f64, f64), a: f64| {
                let advance = (-a * c).atan2(a * s);
                // the wave has run 0.6 of a wavelength: the advance lies beyond pi on the branch
                let advance = if sign * advance < 0.0 { advance + sign * 2.0 * PI } else { advance };
                (advance / (wavenumber() * CS * T_END), s.hypot(c))
            };
            let (density, velocity) = (read(fit(&part, |w| w[2]), 1.0), read(fit(&part, vz), sign));
            let rms = |f: &dyn Fn(&[f64; 5]) -> f64| (part.iter().map(|w| f(w).powi(2)).sum::<f64>() / part.len() as f64).sqrt();
            out.push(Part { cells: part.len(), speed: [density.0, velocity.0], amplitude: [density.1, velocity.1], across: rms(&|w| w[3] * w[1].sin() + w[4] * w[1].cos()) / rms(&vz) });
        }
    }
    out
}

const NAMES: [&str; 4] = ["toward the poles, inner", "toward the poles, outer", "about the equator, inner", "about the equator, outer"];

/// the wave both ways on (64, 128) k cells, k = 1, 2, 4: 16, 32 and 64 radial cells to the
/// wavelength
///
/// the bounds sit above the largest departures measured over the four parts: the phase speed
/// 0.62%, 0.30% and 0.088% off the prescribed sound speed, from the density and from v_z; the
/// amplitude 0.913, 0.989 and 0.9987 of the seeded one; the velocity across z 1.05e-2, 2.6e-3
/// and 6.1e-4 of v_z. the outer part about the equator, where the wave runs along the widest
/// cells r dtheta, carries the largest of each. the uniform gas by itself moves by 7e-12 of
/// its density and sound speed
#[test]
fn the_plane_wave_runs_along_the_axis_at_the_prescribed_sound_speed_in_every_part() {
    let mut worst = [0.0f64; 3];
    for (level, k) in [1usize, 2, 4].into_iter().enumerate() {
        let cells = [64 * k, 128 * k];
        let (speed_bound, kept, across_bound) = [(7.5e-3, 0.90, 1.3e-2), (3.6e-3, 0.985, 3.2e-3), (1.1e-3, 0.998, 7.5e-4)][level];
        let mut forward = Vec::new();
        for sign in [1.0, -1.0] {
            let (half, dt, remainder) = wave(cells, sign, CS);
            // the step against the shortest crossing, the polar one r dtheta at the inner radius
            let (dr, dtheta) = ((HI[0] - LO[0]) / cells[0] as f64, (HI[1] - LO[1]) / cells[1] as f64);
            let (polar, radial) = (CS / ((LO[0] + 0.5 * dr) * dtheta), CS / dr);
            println!("{cells:?} sign {sign:+}: dt {dt:e}, remainder of the uniform gas {remainder:.3e} of the wave");
            assert!(polar > radial && (dt * polar / CFL - 1.0).abs() < 1.0e-4 && dt * (polar + radial) < 0.5, "{cells:?}: the step {dt} is {} of the polar crossing", dt * polar);
            assert!(remainder < 2.0e-5, "{cells:?} sign {sign}: the uniform gas moves by {remainder} of the wave's amplitude");
            let got = parts(&half, sign);
            for (name, part) in NAMES.iter().zip(&got) {
                println!("  {name}: {part:?}");
                let off = part.speed.iter().map(|s| (s * sign - 1.0).abs()).fold(0.0, f64::max);
                assert!(part.cells > 100, "{name}: {} cells", part.cells);
                assert!(off < speed_bound, "{cells:?} sign {sign} {name}: speeds {:?} of the sound speed", part.speed);
                assert!(part.amplitude.iter().all(|a| *a > kept && *a < 1.0 + 1.0e-6), "{cells:?} sign {sign} {name}: amplitudes {:?}", part.amplitude);
                assert!(part.across < across_bound, "{cells:?} sign {sign} {name}: {} of the velocity lies across the axis", part.across);
                worst[level] = worst[level].max(off);
            }
            if sign > 0.0 {
                forward = got;
            } else {
                // the wave running the other way is the mirror image through the equator
                for (a, b) in forward.iter().zip(&got) {
                    assert!((a.speed[0] + b.speed[0]).abs() < 1.0e-9 && (a.speed[1] + b.speed[1]).abs() < 1.0e-9, "{cells:?}: speeds {:?} one way and {:?} the other", a.speed, b.speed);
                }
            }
        }
    }
    assert!(worst[0] / worst[1] > 1.9 && worst[1] / worst[2] > 3.0, "speed errors {worst:?}");
}

/// the closure in force: the same wave evolved under 1.02 c runs 1.9% to 2.6% fast in every
/// part on (128, 256) cells, five or more of that grid's bounds
#[test]
fn the_wave_evolved_under_another_sound_speed_leaves_the_bound() {
    let (half, _, _) = wave([128, 256], 1.0, 1.02 * CS);
    for (name, part) in NAMES.iter().zip(parts(&half, 1.0)) {
        println!("{name}: {part:?}");
        assert!(part.speed.iter().all(|s| s - 1.0 > 5.0 * 3.6e-3), "{name}: speeds {:?} under 1.02 c", part.speed);
    }
}

#[test]
fn the_rows_read_lie_inside_the_reach_of_the_open_faces() {
    let gap = (READ_R[0] - LO[0]).min(HI[0] - READ_R[1]).min(READ_R[0] * (READ_THETA[0] - LO[1]));
    assert!(CS * T_END < 0.6 * gap, "sound reaches {} of the {gap} to the cells read", CS * T_END);
    // the wave runs 0.6 of its wavelength, and its vector turns from r_hat to theta_hat over the parts
    assert!((CS * T_END / WAVELENGTH - 0.6).abs() < 1.0e-12 && READ_THETA[0].cos() > 0.5);
}
