// =============================================================================
// kerr_schild_rates.rs
//
// the time derivatives of the conserved momentum and of the densitized magnetic
// field of an ideal relativistic magnetized gas at a point of the cartesian
// (ingoing) kerr-schild chart of a hole of mass M and spin a about +z, from a
// state declared as smooth functions of position. units G = c = 1, magnetic
// pressure b^2 / 2. greek indices run over (t, x, y, z), latin over (x, y, z).
//
// chart, with rho^2 = x^2 + y^2 + z^2:
//   r^2 = (rho^2 - a^2) / 2 + sqrt(((rho^2 - a^2) / 2)^2 + a^2 z^2)
//   H = M r^3 / (r^4 + a^2 z^2)
//   l_mu = (1, (r x + a y) / (r^2 + a^2), (r y - a x) / (r^2 + a^2), z / r)
//   g_{mu nu} = eta_{mu nu} + 2 H l_mu l_nu,  g^{mu nu} = eta^{mu nu} - 2 H l^mu l^nu
//   alpha = 1 / sqrt(1 + 2H), beta^i = 2 H l_i / (1 + 2H),
//   gamma_ij = delta_ij + 2 H l_i l_j, sqrt(gamma) = sqrt(1 + 2H), sqrt(-g) = 1
// a > 0 drags frames in the sense of increasing azimuth: g_{t phi} tends to
// -2 M a sin^2(theta) / r far from the hole. a = 0 is the schwarzschild hole
// with H = M / r and l_i = x_i / r; M = 0 is flat space.
//
// state: the rest density rho, the pressure p, the velocity v^i of the gas for
// the normal observer and the densitized field Q^i = sqrt(gamma) B^i, B^i the
// field of the normal observer, all in coordinate components. then
//   W = 1 / sqrt(1 - gamma_ij v^i v^j), u^t = W / alpha, u^i = W (v^i - beta^i / alpha)
//   b^t = W B^i v_i / alpha, b^i = (B^i + alpha b^t u^i) / W
//   T^{mu nu} = (rho h + b^2) u^mu u^nu + (p + b^2 / 2) g^{mu nu} - b^mu b^nu
// and on the stationary chart, with sqrt(-g) = 1,
//   d_t T^t_i = -d_j T^j_i + (1/2) T^{mu nu} d_i g_{mu nu}
//   d_t Q^i = -d_j (w^j Q^i - w^i Q^j),  w^i = alpha v^i - beta^i
// the position derivatives are sixth-order central differences of these closed
// forms at a step the caller chooses.
// each function is written from the metric and the equations above alone, with
// no call into the metric, flux, source, recovery or induction code of the
// solver.
//
// usage:
//  #[path = "support/kerr_schild_rates.rs"]
//  mod kerr_schild_rates;
//  use kerr_schild_rates::{Hole, State, momentum_rate, induction_rate};
//  let rate = momentum_rate(Hole { mass: 1.0, spin: 0.9 }, 5.0 / 3.0, &declared, x, 0.02);
// =============================================================================

// each including test reads its own subset
#![allow(dead_code)]

/// the mass and the spin a = J / M about +z
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    pub mass: f64,
    pub spin: f64,
}

/// the declared state at a point: rho, p, v^i and Q^i = sqrt(gamma) B^i
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub rho: f64,
    pub p: f64,
    pub v: [f64; 3],
    pub q: [f64; 3],
}

/// (H, l_i) at x
pub fn kerr_schild(of: Hole, x: [f64; 3]) -> (f64, [f64; 3]) {
    if of.mass == 0.0 && of.spin == 0.0 {
        return (0.0, [0.0; 3]);
    }
    let a = of.spin;
    let half = 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - a * a);
    let r2 = half + (half * half + a * a * x[2] * x[2]).sqrt();
    let r = r2.sqrt();
    let h = of.mass * r * r2 / (r2 * r2 + a * a * x[2] * x[2]);
    (h, [(r * x[0] + a * x[1]) / (r2 + a * a), (r * x[1] - a * x[0]) / (r2 + a * a), x[2] / r])
}

/// g_{mu nu} at x
pub fn metric(of: Hole, x: [f64; 3]) -> [[f64; 4]; 4] {
    let (h, l) = kerr_schild(of, x);
    let l4 = [1.0, l[0], l[1], l[2]];
    let mut g = [[0.0; 4]; 4];
    for mu in 0..4 {
        for nu in 0..4 {
            let eta = if mu != nu {
                0.0
            } else if mu == 0 {
                -1.0
            } else {
                1.0
            };
            g[mu][nu] = eta + 2.0 * h * l4[mu] * l4[nu];
        }
    }
    g
}

/// g^{mu nu} at x
pub fn inverse_metric(of: Hole, x: [f64; 3]) -> [[f64; 4]; 4] {
    let (h, l) = kerr_schild(of, x);
    let up = [-1.0, l[0], l[1], l[2]];
    let mut g = [[0.0; 4]; 4];
    for mu in 0..4 {
        for nu in 0..4 {
            let eta = if mu != nu {
                0.0
            } else if mu == 0 {
                -1.0
            } else {
                1.0
            };
            g[mu][nu] = eta - 2.0 * h * up[mu] * up[nu];
        }
    }
    g
}

/// (alpha, beta^i, sqrt(gamma)) at x
pub fn lapse_shift(of: Hole, x: [f64; 3]) -> (f64, [f64; 3], f64) {
    let (h, l) = kerr_schild(of, x);
    let root = (1.0 + 2.0 * h).sqrt();
    (1.0 / root, l.map(|li| 2.0 * h * li / (1.0 + 2.0 * h)), root)
}

/// the field B^i of the normal observer of a state at x
pub fn field(of: Hole, x: [f64; 3], w: State) -> [f64; 3] {
    let (_, _, root) = lapse_shift(of, x);
    w.q.map(|qi| qi / root)
}

/// T^{mu nu} of a state at x for the adiabatic index `gamma`
pub fn stress(of: Hole, gamma: f64, x: [f64; 3], w: State) -> [[f64; 4]; 4] {
    let g = metric(of, x);
    let ginv = inverse_metric(of, x);
    let (alpha, beta, _) = lapse_shift(of, x);
    let b3 = field(of, x, w);
    let lower = |vec: [f64; 3]| -> [f64; 3] { std::array::from_fn(|ii| (0..3).map(|jj| g[ii + 1][jj + 1] * vec[jj]).sum()) };
    let v_low = lower(w.v);
    let v2: f64 = (0..3).map(|ii| w.v[ii] * v_low[ii]).sum();
    assert!(v2 < 1.0, "the declared velocity is superluminal at {x:?}: v^2 = {v2}");
    let lorentz = 1.0 / (1.0 - v2).sqrt();
    let u = [lorentz / alpha, lorentz * (w.v[0] - beta[0] / alpha), lorentz * (w.v[1] - beta[1] / alpha), lorentz * (w.v[2] - beta[2] / alpha)];
    let b_dot_v: f64 = (0..3).map(|ii| b3[ii] * v_low[ii]).sum();
    let bt = lorentz * b_dot_v / alpha;
    let b = [bt, (b3[0] + alpha * bt * u[1]) / lorentz, (b3[1] + alpha * bt * u[2]) / lorentz, (b3[2] + alpha * bt * u[3]) / lorentz];
    let mut b2 = 0.0;
    for mu in 0..4 {
        for nu in 0..4 {
            b2 += g[mu][nu] * b[mu] * b[nu];
        }
    }
    let enthalpy = w.rho + gamma / (gamma - 1.0) * w.p;
    let mut t = [[0.0; 4]; 4];
    for mu in 0..4 {
        for nu in 0..4 {
            t[mu][nu] = (enthalpy + b2) * u[mu] * u[nu] + (w.p + 0.5 * b2) * ginv[mu][nu] - b[mu] * b[nu];
        }
    }
    t
}

/// T^mu_i of a state at x: row mu, column i
fn mixed(of: Hole, gamma: f64, x: [f64; 3], w: State) -> [[f64; 3]; 4] {
    let t = stress(of, gamma, x, w);
    let g = metric(of, x);
    std::array::from_fn(|mu| std::array::from_fn(|ii| (0..4).map(|nu| t[mu][nu] * g[nu][ii + 1]).sum()))
}

/// the conserved momentum sqrt(-g) T^t_i of a state at x
pub fn momentum(of: Hole, gamma: f64, x: [f64; 3], w: State) -> [f64; 3] {
    mixed(of, gamma, x, w)[0]
}

/// the weights of the sixth-order central difference at the offsets -3 to 3 steps
const STENCIL: [(f64, f64); 6] = [(-3.0, -1.0 / 60.0), (-2.0, 9.0 / 60.0), (-1.0, -45.0 / 60.0), (1.0, 45.0 / 60.0), (2.0, -9.0 / 60.0), (3.0, 1.0 / 60.0)];

/// the sixth-order central difference of `f` along axis `jj` at x with the step `step`
pub fn derivative(f: &dyn Fn([f64; 3]) -> f64, x: [f64; 3], jj: usize, step: f64) -> f64 {
    gradient(&|y| [f(y)], x, step)[jj][0]
}

/// the sixth-order central differences of the `N` values of `f` along each axis at x
pub fn gradient<const N: usize>(f: &dyn Fn([f64; 3]) -> [f64; N], x: [f64; 3], step: f64) -> [[f64; N]; 3] {
    std::array::from_fn(|jj| {
        let mut sum = [0.0; N];
        for (offset, weight) in STENCIL {
            let mut y = x;
            y[jj] += offset * step;
            let value = f(y);
            for nn in 0..N {
                sum[nn] += weight * value[nn] / step;
            }
        }
        sum
    })
}

/// d_t T^t_i at x of the state `declared(x)`: the flux divergence and the metric source
pub fn momentum_rate(of: Hole, gamma: f64, declared: &dyn Fn([f64; 3]) -> State, x: [f64; 3], step: f64) -> [f64; 3] {
    let t = stress(of, gamma, x, declared(x));
    // per axis: the 12 values of T^mu_i, then the 16 values of g_{mu nu}
    let slopes = gradient(
        &|y| {
            let (m, g) = (mixed(of, gamma, y, declared(y)), metric(of, y));
            let mut all = [0.0; 28];
            for mu in 0..4 {
                for ii in 0..3 {
                    all[3 * mu + ii] = m[mu][ii];
                }
                for nu in 0..4 {
                    all[12 + 4 * mu + nu] = g[mu][nu];
                }
            }
            all
        },
        x,
        step,
    );
    std::array::from_fn(|ii| {
        let mut rate = 0.0;
        for jj in 0..3 {
            rate -= slopes[jj][3 * (jj + 1) + ii];
        }
        for mu in 0..4 {
            for nu in 0..4 {
                rate += 0.5 * t[mu][nu] * slopes[ii][12 + 4 * mu + nu];
            }
        }
        rate
    })
}

/// d_t Q^i at x of the state `declared(x)`
pub fn induction_rate(of: Hole, declared: &dyn Fn([f64; 3]) -> State, x: [f64; 3], step: f64) -> [f64; 3] {
    // per axis jj: w^jj Q^i - w^i Q^jj for each i, the 9 values indexed 3 jj + i
    let slopes = gradient(
        &|y| {
            let w = declared(y);
            let (alpha, beta, _) = lapse_shift(of, y);
            let drift: [f64; 3] = std::array::from_fn(|kk| alpha * w.v[kk] - beta[kk]);
            let mut all = [0.0; 9];
            for jj in 0..3 {
                for ii in 0..3 {
                    all[3 * jj + ii] = drift[jj] * w.q[ii] - drift[ii] * w.q[jj];
                }
            }
            all
        },
        x,
        step,
    );
    std::array::from_fn(|ii| -(0..3).map(|jj| slopes[jj][3 * jj + ii]).sum::<f64>())
}

/// the state with its field scaled by `factor`
pub fn scaled_field(w: State, factor: f64) -> State {
    State { q: w.q.map(|qi| factor * qi), ..w }
}
