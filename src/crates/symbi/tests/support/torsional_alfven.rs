// =============================================================================
// torsional_alfven.rs
//
// torsional alfven pulses on a radial monopole through a hydrostatic atmosphere
// around a nonrotating hole, in closed form and as the solution of the
// linearized equations, for fixtures that send the pulse across a grid of the
// ingoing kerr-schild chart. units G = c = 1, magnetic pressure b^2 / 2.
//
// with H = 2M / r the chart has alpha = 1 / sqrt(1 + H), beta^r = H / (1 + H),
// gamma_rr = 1 + H, and the areal radius r on the spheres.
// - the gas rests in the static frame, u^r = 0: its valencia velocity is
//   v^r = beta^r / alpha, of orthonormal size H
// - isentropic and hydrostatic: p = K rho^Gamma with h sqrt(1 - H) constant;
//   rho = 1 at r = 8, K = 0.1, Gamma = 5/3
// - the monopole B^r = C / (r^2 sqrt(1 + H)) per sin(theta), comoving
//   b^2 = C^2 / r^4, current-free
// - the twist of a radial ray obeys, with a^2 = 1 - H, E = rho h + C^2 / r^4,
//     X_t - C H Y_t = C a^2 Y_r,    E r^4 Y_t - C H X_t = C a^2 X_r,
//     X = a r Bhat / sin(theta),    Y = a vhat / (r sin(theta)),
//   vhat and Bhat the transverse components in the orthonormal static frame;
//   the characteristics are dr/dt = s (1 - H) / (1 + H s), s = +v_A, -v_A
// - the transverse components a kerr-schild grid stores, per sin(theta), are
//     v = sqrt(1 - H^2) vhat / r,   B = (Bhat - H C vhat / r^2) / (sqrt(1 - H^2) r)
// each function:
// - is written from the metric, the hydrostatic balance and the linearized
//   equations alone, with no call into the flux, wave-speed or recovery code
//   of the solver
// - takes the mass and the monopole strength in a `Setup`; mass zero gives the
//   uniform gas of flat space
// the scoring of a measured twist against a reference holds the l1 distance,
// the projection and the arrival: the displacement of the reference along r
// that correlates best with the samples, reported when the largest sampled
// correlation has a smaller one on each side.
//
// usage:
//  #[path = "support/torsional_alfven.rs"]
//  mod torsional_alfven;
//  use torsional_alfven::{Law, Sense, Setup, linear, travel_time};
//  let t = travel_time(hole, 6.0, 8.0, 1.0, Law::Relativistic);
//  let solution = linear(hole, sense, 0.3, Law::Relativistic, &[t], 4800, [3.5, 15.5]);
// =============================================================================

// each including test reads its own subset
#![allow(dead_code)]

pub const GAMMA: f64 = 5.0 / 3.0;
/// K of p = K rho^Gamma
pub const ENTROPY: f64 = 0.1;
/// the radius where rho = 1
pub const R_REF: f64 = 8.0;

/// the mass of the hole and the strength C of the monopole
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setup {
    pub mass: f64,
    pub charge: f64,
}

/// one sense of travel: the sign of the comoving speed, the center of the seeded pulse and
/// the three places the characteristic reaches at the three readings
#[derive(Clone, Copy, Debug)]
pub struct Sense {
    pub sign: f64,
    pub from: f64,
    pub to: [f64; 3],
}

pub fn big_h(of: Setup, r: f64) -> f64 {
    2.0 * of.mass / r
}

/// (rho, p, rho h) of the hydrostatic isentropic atmosphere: h sqrt(1 - H) constant
pub fn atmosphere(of: Setup, r: f64) -> [f64; 3] {
    let h_ref = 1.0 + GAMMA / (GAMMA - 1.0) * ENTROPY;
    let h = h_ref * ((1.0 - 2.0 * of.mass / R_REF) / (1.0 - big_h(of, r))).sqrt();
    let rho = ((h - 1.0) * (GAMMA - 1.0) / (GAMMA * ENTROPY)).powf(1.0 / (GAMMA - 1.0));
    [rho, ENTROPY * rho.powf(GAMMA), rho * h]
}

/// the stored v^r of gas at rest in the static frame, beta^r / alpha
pub fn static_velocity(of: Setup, r: f64) -> f64 {
    big_h(of, r) / (1.0 + big_h(of, r)).sqrt()
}

/// the stored B^r of the monopole, C / sqrt(gamma) per sin(theta)
pub fn monopole(of: Setup, r: f64) -> f64 {
    of.charge / (r * r * (1.0 + big_h(of, r)).sqrt())
}

/// which inertia and which propagation law a wave follows
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Law {
    /// rho h + b^2 on the kerr-schild chart
    Relativistic,
    /// the enthalpy alone for inertia
    EnthalpyOnly,
    /// the density alone for inertia
    Newtonian,
    /// an intentionally wrong shortcut: alpha v_A -+ beta^r. it takes the gas to be at rest
    /// for the normal observer, where the static gas moves at H, and it leaves out the
    /// division by sqrt(gamma_rr) that turns an orthonormal speed into dr/dt
    Shortcut,
    /// the wave operator of flat space on the same atmosphere
    FlatOperator,
}

/// the inertia per volume of the law: rho h + b^2, rho h or rho
pub fn inertia(of: Setup, r: f64, law: Law) -> f64 {
    let [rho, _, rho_h] = atmosphere(of, r);
    let b2 = of.charge * of.charge / r.powi(4);
    match law {
        Law::EnthalpyOnly => rho_h,
        Law::Newtonian => rho,
        _ => rho_h + b2,
    }
}

/// the comoving alfven speed, positive
pub fn alfven(of: Setup, r: f64, law: Law) -> f64 {
    of.charge / (r * r * inertia(of, r, law).sqrt())
}

/// dr/dt of the torsional characteristic of sense `sign` under a law
pub fn characteristic(of: Setup, r: f64, sign: f64, law: Law) -> f64 {
    let (h, s) = (big_h(of, r), sign * alfven(of, r, law));
    match law {
        Law::Shortcut => s / (1.0 + h).sqrt() - h / (1.0 + h),
        Law::FlatOperator => s,
        _ => s * (1.0 - h) / (1.0 + h * s),
    }
}

/// the same speed from the valencia velocity of the wave in the frame of the normal
/// observer, alpha / sqrt(gamma_rr) (H + s) / (1 + H s) - beta^r
pub fn characteristic_by_composition(of: Setup, r: f64, sign: f64) -> f64 {
    let (h, s) = (big_h(of, r), sign * alfven(of, r, Law::Relativistic));
    (h + s) / (1.0 + h * s) / (1.0 + h) - h / (1.0 + h)
}

/// the same speed from the four-vectors of the gas and of the comoving field,
/// (u^r + s b^r / |b|) / (u^t + s b^t / |b|): u = (1 / sqrt(1 - H), 0), b along the radial
/// direction orthogonal to u with the metric g_tt = -(1 - H), g_tr = H, g_rr = 1 + H
pub fn characteristic_by_four_vectors(of: Setup, r: f64, sign: f64) -> f64 {
    let h = big_h(of, r);
    let g = [[-(1.0 - h), h], [h, 1.0 + h]];
    let dot = |x: [f64; 2], y: [f64; 2]| (0..2).map(|ii| (0..2).map(|jj| g[ii][jj] * x[ii] * y[jj]).sum::<f64>()).sum::<f64>();
    let u = [1.0 / (1.0 - h).sqrt(), 0.0];
    assert!((dot(u, u) + 1.0).abs() < 1.0e-13, "u . u = {}", dot(u, u));
    // b^t from u . b = 0 at b^r = 1, then the unit vector
    let lowered = [g[0][0] * u[0] + g[0][1] * u[1], g[1][0] * u[0] + g[1][1] * u[1]];
    let b = [-lowered[1] / lowered[0], 1.0];
    let size = dot(b, b).sqrt();
    let unit = [b[0] / size, b[1] / size];
    let s = sign * alfven(of, r, Law::Relativistic);
    (u[1] + s * unit[1]) / (u[0] + s * unit[0])
}

/// the time a signal of the speed dr/dt = `speed(r)` takes from one radius to another
pub fn travel(speed: &dyn Fn(f64) -> f64, from: f64, to: f64) -> f64 {
    let n = 20000;
    let dr = (to - from) / n as f64;
    (0..n).map(|ii| dr / speed(from + (ii as f64 + 0.5) * dr)).sum()
}

/// the radius a signal of the speed dr/dt = `speed(r)` reaches from `from` in the time t, by rk4
pub fn arrive(speed: &dyn Fn(f64) -> f64, from: f64, t: f64) -> f64 {
    let n = 4000;
    let dt = t / n as f64;
    let f = speed;
    (0..n).fold(from, |r, _| {
        let k1 = f(r);
        let k2 = f(r + 0.5 * dt * k1);
        let k3 = f(r + 0.5 * dt * k2);
        let k4 = f(r + dt * k3);
        r + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    })
}

/// the time a characteristic takes from one radius to another
pub fn travel_time(of: Setup, from: f64, to: f64, sign: f64, law: Law) -> f64 {
    travel(&|r| characteristic(of, r, sign, law), from, to)
}

/// the radius a characteristic reaches from `from` in the time t
pub fn reached(of: Setup, from: f64, t: f64, sign: f64, law: Law) -> f64 {
    arrive(&|r| characteristic(of, r, sign, law), from, t)
}

// ---------------------------------------------------------------------------------------------
// the linearized torsional equations and their solution on a fine radial grid
// ---------------------------------------------------------------------------------------------

/// A of U_t = A U_r for U = (X, Y): the inverse of [[1, -C H], [-C H, E r^4]] times
/// C a^2 [[0, 1], [1, 0]]
pub fn operator(of: Setup, r: f64, law: Law) -> [[f64; 2]; 2] {
    let h = if law == Law::FlatOperator { 0.0 } else { big_h(of, r) };
    let e = inertia(of, r, law) * r.powi(4);
    let det = e - (of.charge * h).powi(2);
    let ca = of.charge * (1.0 - h);
    [[of.charge * h * ca / det, e * ca / det], [ca / det, of.charge * h * ca / det]]
}

/// X / Y on the characteristic of sense `sign`: U = e f(r - c t) solves the equations with
/// constant coefficients when A e = -c e
pub fn polarization(of: Setup, r: f64, sign: f64) -> f64 {
    let a = operator(of, r, Law::Relativistic);
    (-characteristic(of, r, sign, Law::Relativistic) - a[1][1]) / a[1][0]
}

/// the seeded (X, Y) over the amplitude: a gaussian on the local polarization
pub fn pulse(of: Setup, r: f64, sense: Sense, width: f64) -> [f64; 2] {
    let g = (-0.5 * ((r - sense.from) / width).powi(2)).exp();
    [polarization(of, r, sense.sign) * g, g]
}

/// the stored (v^phi, B^phi) of (X, Y)
pub fn stored_twist(of: Setup, r: f64, [x, y]: [f64; 2]) -> [f64; 2] {
    let h = big_h(of, r);
    let a = (1.0 - h).sqrt();
    // the orthonormal static-frame components over sin(theta)
    let (v_hat, b_hat) = (y * r / a, x / (a * r));
    let lorentz = 1.0 / (1.0 - h * h).sqrt();
    [v_hat / (lorentz * r), lorentz * (b_hat - h * of.charge * v_hat / (r * r)) / r]
}

/// (X, Y) on a uniform radial grid at each of the times asked
pub struct Linear {
    pub lo: f64,
    pub dr: f64,
    pub at: Vec<Vec<[f64; 2]>>,
}

pub fn linear(of: Setup, sense: Sense, width: f64, law: Law, times: &[f64], points: usize, span: [f64; 2]) -> Linear {
    integrate(&|r| operator(of, r, law), &|r| pulse(of, r, sense, width), times, points, span)
}

/// the solution of U_t = A(r) U_r from the seed U(r) at each of the times asked, on a uniform
/// grid of `points` cells over `span`: fourth-order centered differences and rk4
pub fn integrate(operator: &dyn Fn(f64) -> [[f64; 2]; 2], seed: &dyn Fn(f64) -> [f64; 2], times: &[f64], points: usize, span: [f64; 2]) -> Linear {
    let (lo, n) = (span[0], points);
    let dr = (span[1] - lo) / n as f64;
    let r: Vec<f64> = (0..n).map(|ii| lo + (ii as f64 + 0.5) * dr).collect();
    let a: Vec<[[f64; 2]; 2]> = r.iter().map(|x| operator(*x)).collect();
    let mut u: Vec<[f64; 2]> = r.iter().map(|x| seed(*x)).collect();
    // the fields beyond the ends of the grid count as zero. the characteristics of these
    // equations are slower than light, and light from the ends stays outside every window read
    let rhs = |u: &[[f64; 2]]| -> Vec<[f64; 2]> {
        (0..n as isize)
            .map(|ii| {
                let get = |jj: isize| if jj < 0 || jj >= n as isize { [0.0, 0.0] } else { u[jj as usize] };
                let d: [f64; 2] = std::array::from_fn(|ff| (-get(ii + 2)[ff] + 8.0 * get(ii + 1)[ff] - 8.0 * get(ii - 1)[ff] + get(ii - 2)[ff]) / (12.0 * dr));
                let a = a[ii as usize];
                [a[0][0] * d[0] + a[0][1] * d[1], a[1][0] * d[0] + a[1][1] * d[1]]
            })
            .collect()
    };
    let shifted = |u: &[[f64; 2]], k: &[[f64; 2]], w: f64| -> Vec<[f64; 2]> { u.iter().zip(k).map(|(x, y)| [x[0] + w * y[0], x[1] + w * y[1]]).collect() };
    let mut out = Vec::new();
    let mut t = 0.0;
    for target in times {
        let steps = ((target - t) / (0.4 * dr)).ceil().max(1.0) as usize;
        let dt = (target - t) / steps as f64;
        for _ in 0..steps {
            let k1 = rhs(&u);
            let k2 = rhs(&shifted(&u, &k1, 0.5 * dt));
            let k3 = rhs(&shifted(&u, &k2, 0.5 * dt));
            let k4 = rhs(&shifted(&u, &k3, dt));
            for ii in 0..n {
                for ff in 0..2 {
                    u[ii][ff] += dt / 6.0 * (k1[ii][ff] + 2.0 * k2[ii][ff] + 2.0 * k3[ii][ff] + k4[ii][ff]);
                }
            }
        }
        t = *target;
        out.push(u.clone());
    }
    Linear { lo, dr, at: out }
}

impl Linear {
    /// (X, Y) of reading `which` at r, by cubic interpolation
    pub fn at(&self, which: usize, r: f64) -> [f64; 2] {
        let u = &self.at[which];
        let x = (r - self.lo) / self.dr - 0.5;
        let ii = (x.floor() as isize).clamp(1, u.len() as isize - 3) as usize;
        let s = x - ii as f64;
        std::array::from_fn(|ff| {
            let (p0, p1, p2, p3) = (u[ii - 1][ff], u[ii][ff], u[ii + 1][ff], u[ii + 2][ff]);
            p1 + 0.5 * s * (p2 - p0 + s * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + s * (3.0 * (p1 - p2) + p3 - p0)))
        })
    }

    /// the radius of the largest |Y| of reading `which`, by a parabola through three points
    pub fn peak(&self, which: usize) -> f64 {
        let u = &self.at[which];
        let ii = (2..u.len() - 2).max_by(|x, y| u[*x][1].abs().total_cmp(&u[*y][1].abs())).expect("points");
        let (l, c, r) = (u[ii - 1][1].abs(), u[ii][1].abs(), u[ii + 1][1].abs());
        self.lo + (ii as f64 + 0.5 + 0.5 * (l - r) / (l - 2.0 * c + r)) * self.dr
    }
}

/// the radius of the volume centroid of a radial cell, where the chart is evaluated for the
/// cell state
pub fn centroid(r_mid: f64, dr: f64) -> f64 {
    let (lo, hi) = (r_mid - 0.5 * dr, r_mid + 0.5 * dr);
    0.75 * (hi.powi(4) - lo.powi(4)) / (hi.powi(3) - lo.powi(3))
}


/// the radius light reaches from `from` after the time t, outward at (1 - H) / (1 + H) or
/// inward at -1
pub fn light(of: Setup, from: f64, t: f64, outward: bool) -> f64 {
    if !outward {
        return from - t;
    }
    let n = 4000;
    let dt = t / n as f64;
    (0..n).fold(from, |r, _| {
        let mid = r + 0.5 * dt * (1.0 - big_h(of, r)) / (1.0 + big_h(of, r));
        r + dt * (1.0 - big_h(of, mid)) / (1.0 + big_h(of, mid))
    })
}


/// the displacements searched for the arrival: steps of 0.004 out to 0.24 either way, twice
/// the largest displacement a bound admits at the longest distance traveled
pub const SEARCH_STEP: f64 = 0.004;
pub const SEARCH_REACH: isize = 60;
pub const SEARCH: f64 = SEARCH_STEP * SEARCH_REACH as f64;

/// the displacement at which a correlation is largest
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arrival {
    /// the largest correlation sampled has a smaller one on each side: the vertex of the
    /// parabola through the three, within half a step of the largest sample
    At(f64),
    /// the largest correlation sampled lies at this end of the search, or the three samples
    /// about it bend upward; NaN where a sample is not finite
    Unbracketed(f64),
}

impl Arrival {
    pub fn over(self, distance: f64) -> Arrival {
        match self {
            Arrival::At(d) => Arrival::At(d / distance),
            Arrival::Unbracketed(d) => Arrival::Unbracketed(d / distance),
        }
    }

    /// true for a bracketed arrival of size below the bound
    pub fn within(self, bound: f64) -> bool {
        matches!(self, Arrival::At(d) if d.abs() < bound)
    }

    /// the bracketed displacement
    pub fn at(self) -> f64 {
        match self {
            Arrival::At(d) => d,
            Arrival::Unbracketed(d) => panic!("the search holds no bracketed arrival; its largest correlation lies at {d}"),
        }
    }
}

/// the correlation of the samples (r, value) with want(r - d), over the size of the displaced
/// reference
pub fn correlation(samples: &[(f64, f64)], want: &dyn Fn(f64) -> f64, d: f64) -> f64 {
    let (mut dot, mut square) = (0.0, 0.0);
    for (r, got) in samples {
        let moved = want(r - d);
        dot += got * moved;
        square += moved * moved;
    }
    dot / square.sqrt()
}

/// the displacement d of the reference that correlates best with the samples, searched on the
/// sampled displacements with both ends included
pub fn displacement(samples: &[(f64, f64)], want: &dyn Fn(f64) -> f64) -> Arrival {
    let values: Vec<f64> = (-SEARCH_REACH..=SEARCH_REACH).map(|ii| correlation(samples, want, ii as f64 * SEARCH_STEP)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Arrival::Unbracketed(f64::NAN);
    }
    let best = (0..values.len()).max_by(|x, y| values[*x].total_cmp(&values[*y])).expect("displacements");
    let at = (best as f64 - SEARCH_REACH as f64) * SEARCH_STEP;
    if best == 0 || best == values.len() - 1 {
        return Arrival::Unbracketed(at);
    }
    let (l, c, r) = (values[best - 1], values[best], values[best + 1]);
    let bend = l - 2.0 * c + r;
    if !(bend < 0.0) {
        return Arrival::Unbracketed(at);
    }
    let offset = 0.5 * (l - r) / bend;
    assert!(offset.abs() <= 0.5, "the vertex lies {offset} steps from the largest sample");
    Arrival::At(at + offset * SEARCH_STEP)
}

/// whether a reading searches for the arrival or is taken for its distance alone
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    Arrival,
    DistanceOnly,
}

/// the measured twist (r, [velocity, field]) against the reference `want(r)`: the projection
/// on the reference over its square, the l1 distance over the l1 size of the reference, and
/// with `Mark::Arrival` the displacement of best correlation over the distance traveled,
/// positive further along the sense of travel
pub fn score(measured: &[(f64, [f64; 2])], want: &dyn Fn(f64) -> [f64; 2], traveled: f64, mark: Mark) -> ([f64; 2], [f64; 2], Option<[Arrival; 2]>) {
    let (mut dot, mut square, mut off, mut size) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
    for (r, got) in measured {
        let expected = want(*r);
        for kk in 0..2 {
            dot[kk] += got[kk] * expected[kk];
            square[kk] += expected[kk] * expected[kk];
            off[kk] += (got[kk] - expected[kk]).abs();
            size[kk] += expected[kk].abs();
        }
    }
    let arrival = (mark == Mark::Arrival).then(|| {
        std::array::from_fn(|kk| {
            let samples: Vec<(f64, f64)> = measured.iter().map(|(r, got)| (*r, got[kk])).collect();
            displacement(&samples, &|r| want(r)[kk]).over(traveled)
        })
    });
    ([dot[0] / square[0], dot[1] / square[1]], [off[0] / size[0], off[1] / size[1]], arrival)
}
