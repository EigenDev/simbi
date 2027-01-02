// =============================================================================
// gpu_rhd_c2p.rs
//
// recover static and moving RHD states on both backends and check the
// analytic forward map independently on every component.
//
// usage:
//   cargo test -p symbi-xpu --features cuda --test gpu_rhd_c2p
// =============================================================================
#![cfg(feature = "cuda")]

#[path = "support/parity.rs"]
mod parity;
const GAMMA: f64 = 5.0 / 3.0;

const CASES: &[(f64, f64, f64)] = &[
    (1.0, 0.0, 1.0),
    (1.0, 0.3, 0.5),
    (2.0, 0.5, 1.0),
    (0.5, -0.4, 0.2),
    (1.0, 0.6, 2.0),
    (3.0, 0.8, 5.0),
    (1.0, -0.7, 1.0),
];

// analytic forward map (1D ideal gas): primitives -> conserved (D, S, tau).
fn prim_to_cons(rho: f64, v: f64, p: f64, gamma: f64) -> (f64, f64, f64) {
    let w = 1.0 / (1.0 - v * v).sqrt();
    let eps = p / ((gamma - 1.0) * rho);
    let h = 1.0 + eps + p / rho;
    let rhw2 = rho * h * w * w;
    let d = rho * w;
    (d, rhw2 * v, rhw2 - p - d)
}

#[test]
fn rhd_c2p_gpu_matches_cpu_and_analytic() {
    let n = CASES.len();
    let den: Vec<f64> = CASES
        .iter()
        .map(|&(r, v, p)| prim_to_cons(r, v, p, GAMMA).0)
        .collect();
    let mom: Vec<f64> = CASES
        .iter()
        .map(|&(r, v, p)| prim_to_cons(r, v, p, GAMMA).1)
        .collect();
    let nrg: Vec<f64> = CASES
        .iter()
        .map(|&(r, v, p)| prim_to_cons(r, v, p, GAMMA).2)
        .collect();

    let mut outputs = [
        ("prim.rho", vec![f64::NAN; n]),
        ("prim.vel[0]", vec![f64::NAN; n]),
        ("prim.pre", vec![f64::NAN; n]),
        ("scratch", vec![f64::NAN; n]),
    ];
    let gpu = parity::compare(
        "rhd_c2p_1d",
        &[("cons.den", &den), ("cons.mom_0", &mom), ("cons.nrg", &nrg)],
        &mut outputs,
        &[("gamma", GAMMA)],
        &[],
        0..n,
    );
    for (ii, &(rho, velocity, pressure)) in CASES.iter().enumerate() {
        assert_eq!(outputs[3].1[ii], 0.);
        assert_eq!(gpu[3][ii], 0.);
        for (kk, expected) in [rho, velocity, pressure].into_iter().enumerate() {
            let actual = gpu[kk][ii];
            assert!(
                (actual - expected).abs() / expected.abs().max(1.) < 1e-7,
                "case {ii} {} GPU {actual} analytic {expected}",
                outputs[kk].0
            );
        }
    }
}
