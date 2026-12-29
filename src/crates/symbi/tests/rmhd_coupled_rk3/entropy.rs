// =============================================================================
// entropy.rs
//
// exact cell averages for a periodic RMHD entropy wave crossing a refined patch.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 entropy_wave
// =============================================================================
use super::*;
use std::f64::consts::PI;

const SPEED: f64 = 0.85;
const STOP: f64 = 1. / 32.;

// the constant velocity transports the entropy wave rigidly. averaging a
// sine over the cell width gives the sinc factor on each leaf level.
fn density(x: f64, h: f64, t: f64) -> f64 {
    1. + 0.2 * (2. * PI * (x - SPEED * t)).sin() * (PI * h).sin() / (PI * h)
}

fn entropy_wave_error(n: usize, dd: usize) -> f64 {
    let h = 1. / n as f64;
    let b = [0.25, -0.125, 0.0625];
    let vel: [f64; 3] = std::array::from_fn(|ii| if ii == dd { SPEED } else { 0. });
    let grid = Sim::build(Rmhd, IdealGas { gamma: 4. / 3. }, Cartesian)
        .cells([n; 2])
        .origin([-0.5; 2])
        .spacing([h; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate()
        .unwrap()
        .set_initial(|coord| {
            MhdPrim::new(
                Prim::adiabatic(
                    Density(density(coord[dd], h, 0.)),
                    Tensor::new(vel),
                    Pressure(1.),
                ),
                Tensor::new(b),
            )
        })
        .seed_faces(|axis, _| b[axis])
        .build();
    let kernels = |s: &Sim| K::new(4. / 3., 0.3, 1.5, &s.geom.allocated);
    let base = kernels(&grid);
    let patch = [RefinementRegion {
        x_lo: [-0.25; 2],
        x_hi: [0.25; 2],
    }];
    let mut tree =
        Hierarchy::with_refinement(grid, base, &patch, ProlongOrder::Ppm, kernels).unwrap();
    tree.seed_fine_from_coarse().unwrap();
    tree.levels[0].state.max_dt = h / 4.;
    let mut p = CoupledHierarchy::subcycled_with_fallback(&mut tree).unwrap();
    p.advance_to(STOP).unwrap();
    assert_eq!(
        p.counts(),
        PredictionCounts {
            ordinary: n as u64 / 8,
            ..Default::default()
        }
    );
    let (mut error, mut difference, mut volume, mut departure) = (0., 0., 0., 0f64);
    for l in &p.state().levels {
        let s = &l.state;
        assert_eq!(s.time, STOP);
        assert_eq!(s.iteration, n as u64 / 4);
        let width = s.geom.dx[0];
        let vol = width * width;
        for c in s.geom.interior.iter() {
            if l.coverage.as_ref().is_some_and(|a| a.contains(c)) {
                continue;
            }
            let prim = &s.fields.prim;
            let x = s.geom.centroid(c)[dd];
            let exact = density(x, width, STOP);
            let numerical = *prim.rho.at(c);
            error += vol * (numerical - exact).abs();
            difference += vol * (exact - density(x, width, 0.)).abs();
            volume += vol;
            let mut check = |delta: f64| {
                assert!(delta.is_finite());
                departure = departure.max(delta.abs());
            };
            check(*prim.pre_field().unwrap().at(c) - 1.);
            for ii in 0..3 {
                check(*prim.vel[ii].at(c) - vel[ii]);
                check(*s.fields.mhd.as_ref().unwrap().bcell[ii].at(c) - b[ii]);
            }
        }
    }
    println!(
        "axis {dd} n {n} error {error:e} displacement {difference:e} maximum uniform-field departure {departure:e}"
    );
    // the translated wave moves by more than one percent in the leaf
    // integral. pressure, velocity and magnetic field stay uniform within
    // the conservative-to-primitive recovery tolerance.
    assert_eq!(volume, 1.);
    assert!(difference > 0.01 && error < difference && error > 0.);
    assert!(departure < 1e-9);
    error
}

#[test]
fn a_one_sided_entropy_wave_converges_under_repeated_synchronized_replay() {
    // refinement halves both dx and dt. PLM predicts second order
    // away from extrema, with localized slope limiting at extrema.
    for dd in 0..2 {
        let e = [16, 32, 64].map(|n| entropy_wave_error(n, dd));
        for pair in e.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            println!("axis {dd} L1 order {order}");
            assert!(order > 1.6);
        }
    }
}
