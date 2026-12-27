// =============================================================================
// disk.rs
//
// compare the azimuthal mass rate of an equatorial cell with the derivative
// of a prescribed current. rescale every length and the duration together.
//
// usage:
//   cargo run -p symbi --example disk
//   cargo run -p symbi --example disk -- --cuda
// =============================================================================

use std::f64::consts::TAU;
use symbi::disk::{CoordinatePhi, DensitizedPhi, Equator, Ring};
use symbi_algebra::Physical;
use symbi_carrier::{Dual, Scalar};
use symbi_hydro::Density;
use symbi_ir::SourceProgram;

// the velocity has constant magnitude. only its azimuthal component
// contributes to the angular mass rate at phi = 0.
fn sample<S: Scalar>(phi: S) -> Physical<S, 3> {
    Physical::from_array([-S::from_f64(0.25), S::HALF * phi.sin(), S::HALF * phi.cos()])
}

fn step<S: Scalar>(
    ring: Ring<S>,
    dt: S,
    weight: impl Fn(CoordinatePhi<S>) -> DensitizedPhi<S>,
) -> S {
    let radial = [ring.inner, ring.outer].map(|radius| {
        Equator {
            mass: ring.mass,
            radius,
        }
        .current(Density(S::ONE), sample(S::ZERO))
    });
    let angular = [-S::HALF, S::HALF].map(|side| {
        let current = ring
            .midpoint()
            .current(Density(S::ONE), sample(side * ring.angle));
        weight(current.azimuthal)
    });
    ring.increment(radial, angular, dt)
}

fn program() -> SourceProgram {
    SourceProgram::trace(|cx| {
        let ring = Ring {
            mass: cx.scalar("mass"),
            inner: cx.scalar("inner"),
            outer: cx.scalar("outer"),
            angle: cx.scalar("angle"),
        };
        let dt = cx.scalar("dt");
        vec![step(ring, dt, |flux| ring.weight(flux))]
    })
}

fn cell(scale: f64, rows: usize) -> Ring<f64> {
    Ring {
        mass: scale,
        inner: 7.25 * scale,
        outer: 8.75 * scale,
        angle: TAU / rows as f64,
    }
}

// independent reference from the four-current. remove radial transport
// before dividing by the exact angular derivative at the cell center.
fn gain(ring: Ring<f64>, dt: f64, change: f64) -> f64 {
    let (lo, hi) = (ring.inner, ring.outer);
    let moment = (hi * hi - lo * lo) / 2.;
    let centroid = (hi.powi(3) - lo.powi(3)) / (3. * moment);
    let lapse = |r: f64| (1. + 2. * ring.mass / r).sqrt().recip();
    let density = (1_f64 - 0.25 * 0.25 - 0.5 * 0.5).sqrt().recip();
    let radial = |r: f64| density * lapse(r) * (-0.25 * r - 2. * ring.mass);
    let measured = -change / (dt * lapse(centroid)) - (radial(hi) - radial(lo)) / moment;
    measured / (density * 0.5 / ((hi + lo) / 2.))
}

fn readings(ring: Ring<f64>, dt: f64) -> [f64; 3] {
    let change = step(ring, dt, |flux| ring.weight(flux));
    // deliberately mislabel the raw flux to reproduce the short weight.
    let short = step(ring, dt, |flux| DensitizedPhi(flux.0));
    [change, gain(ring, dt, change), gain(ring, dt, short)]
}

// d/d log(scale) at the radius where both weights give identical values.
fn sensitivity() -> [Dual<f64>; 2] {
    let base = cell(0.125, 64);
    let length = |value| Dual {
        value,
        tangent: value,
    };
    let ring = Ring {
        mass: length(base.mass),
        inner: length(base.inner),
        outer: length(base.outer),
        angle: Dual::constant(base.angle),
    };
    let dt = length(0.125 * 0.125);
    [
        step(ring, dt, |flux| ring.weight(flux)),
        step(ring, dt, |flux| DensitizedPhi(flux.0)),
    ]
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--cuda") {
        print!("{}", program().cuda_source_kernel("disk_mass"));
        return;
    }
    println!("rows    angular rate / exact derivative");
    for rows in [16, 32, 64, 128] {
        let [_, ratio, _] = readings(cell(1., rows), 0.125);
        println!("{rows:4}    {ratio:.9}");
    }
    println!("R_mid    density change    angular gain    short weight gain");
    for scale in [0.125, 0.5, 1., 2., 8.] {
        let ring = cell(scale, 64);
        let [change, ratio, short] = readings(ring, 0.125 * scale);
        println!(
            "{:5.1}    {change:14.9}    {ratio:12.9}    {short:17.9}",
            ring.midpoint().radius
        );
    }
    let [correct, short] = sensitivity();
    println!("at R = 1       density change     d(change)/d log(scale)");
    for (name, result) in [("correct", correct), ("short", short)] {
        println!(
            "{name:9}      {:.9}       {:.6e}",
            result.value, result.tangent
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::{FaceNormal, Normalized, Numeric};
    use symbi_hydro::{
        IdealGas, MhdPrim, Pressure, Prim, Regime, RhdGr, RmhdGr, Tensor,
        spatial_metric::{Gamma, GammaInv, SpatialMetric},
        state::Valencia,
        symbi_geometry::{Metric, SchwarzschildKSCylindrical, grhd_source::grhd_covariant_source},
    };
    use symbi_ir::{Backend, Cpu, scalarize};

    fn hydro<S: Scalar>(point: Equator<S>) -> RhdGr<S, 3> {
        let metric = SchwarzschildKSCylindrical { mass: point.mass };
        let x = Tensor::new([point.radius, S::ZERO, S::ZERO]);
        RhdGr {
            metric: SpatialMetric::new(
                Gamma::new(metric.spatial_metric(x)),
                GammaInv::new(metric.spatial_metric_inv(x)),
            ),
            alpha: metric.lapse(x),
            shift: metric.shift(x),
            sqrt_gamma: metric.sqrt_det_gamma(x),
        }
    }

    #[test]
    fn the_static_pressure_flux_balances_the_metric_source() {
        // gamma = 2, p = rho^2/2 and h = 1 + rho. hydrostatic equilibrium
        // fixes h sqrt(1 - 2M/R) = 1 along the isentrope.
        let metric = SchwarzschildKSCylindrical {
            mass: Dual::constant(1_f64),
        };
        let eos = IdealGas {
            gamma: Dual::constant(2.),
        };
        for radius in [4., 8., 16.] {
            let point = Equator {
                mass: metric.mass,
                radius: Dual::variable(radius),
            };
            let h_ratio = Dual::constant(2.) / point.radius;
            let enthalpy = Dual::constant(1.) / (Dual::constant(1.) - h_ratio).sqrt();
            let rho = enthalpy - Dual::constant(1.);
            let pressure = Dual::constant(0.5) * rho * rho;
            let zero = Dual::constant(0.);
            let velocity = point
                .coordinates(Physical::from_array([h_ratio, zero, zero]))
                .into_raw();
            let gas = Valencia(Prim::adiabatic(Density(rho), velocity, Pressure(pressure)));
            let flux = hydro(point).to_flux(&gas, &Normalized::axis(0), &eos).0;
            let divergence = flux.mom()[0].tangent / radius;

            let w = rho.value * enthalpy.value;
            let energy = w / (1. - h_ratio.value.powi(2));
            let (source, _) = grhd_covariant_source(
                &metric,
                Tensor::new([radius, 0., 0.]),
                energy,
                Tensor::new([velocity[0].value, 0., 0.]),
                pressure.value,
            );
            let gravity = -w / (radius * (radius - 2.));
            let expected = gravity + pressure.value / radius;
            assert!(gravity.abs() > 1e-4 && expected.abs() > 1e-4);
            assert!((divergence / expected - 1.).abs() < 1e-13);
            assert!((source[0] / expected - 1.).abs() < 1e-13);
        }
    }

    #[test]
    fn fixed_coordinates_and_rest_relative_to_the_slice_are_distinct() {
        let ring = cell(1., 32);
        let stationary = |radius: f64| {
            let point = Equator { mass: 1., radius };
            let velocity = Physical::from_array([2. / radius, 0., 0.]);
            point.current(Density(radius), velocity)
        };
        let radial = [ring.inner, ring.outer].map(stationary);
        assert!(radial.iter().all(|current| current.radial.abs() < 1e-15));
        let phi = ring.weight(stationary(8.).azimuthal);
        assert!(ring.increment(radial, [phi; 2], 0.125).abs() < 1e-15);
        let falling = ring.midpoint().current(Density(1.), Physical::zeros());
        assert!((falling.radial + 0.2 * 1.25_f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn the_azimuthal_rate_converges_to_the_continuum_derivative() {
        let mut previous = None;
        for rows in [16, 32, 64, 128] {
            let [_, ratio, _] = readings(cell(1., rows), 0.125);
            let half = TAU / (2 * rows) as f64;
            assert!((ratio - half.sin() / half).abs() < 3e-14);
            let error = 1. - ratio;
            if let Some(last) = previous {
                assert!((3.99..4.01).contains(&(last / error)));
            }
            previous = Some(error);
        }
    }

    #[test]
    fn rescaling_the_annulus_preserves_the_step_and_exposes_the_missing_radius() {
        for (lo, hi) in [(7.25, 8.75), (4., 4.5), (4.5, 6.), (6., 10.)] {
            for mass in [0., 1.] {
                let mut first: Option<f64> = None;
                for scale in [0.125, 0.5, 1., 2., 8.] {
                    let ring = Ring {
                        mass: mass * scale,
                        inner: lo * scale,
                        outer: hi * scale,
                        angle: TAU / 64.,
                    };
                    let [change, ratio, short] = readings(ring, 0.125 * scale);
                    let radius = scale * (lo + hi) / 2.;
                    assert!(change.abs() > 1e-4 && ratio > 0.99);
                    assert!((change - *first.get_or_insert(change)).abs() < 1e-15);
                    assert!((short * radius - ratio).abs() < 1e-13);
                    if radius == 1. {
                        assert_eq!(short, ratio);
                    } else {
                        assert!((short - ratio).abs() > 0.1);
                    }
                }
            }
        }
    }

    #[test]
    fn the_unit_radius_hides_the_error_in_the_value_but_exposes_it_in_the_tangent() {
        let [correct, short] = sensitivity();
        assert_eq!(correct.value, short.value);
        assert!(correct.tangent.abs() < 1e-15);
        // the short angular term scales as 1/scale, so its log derivative
        // equals its negative. the radial contribution has zero derivative.
        let ring = cell(0.125, 64);
        assert_eq!(ring.midpoint().radius, 1.);
        let alpha = ring.centroid().lapse();
        let density = 4. / 11_f64.sqrt();
        let expected = alpha * density * (0.5 * ring.angle).sin() / (64. * ring.angle);
        assert!(expected > 0.008);
        assert!((short.tangent - expected).abs() < 1e-15);
    }

    #[test]
    fn a_periodic_sum_alone_admits_both_weights() {
        let ring = cell(1., 16);
        let rest = |radius| {
            Equator {
                mass: ring.mass,
                radius,
            }
            .current(Density(1.), Physical::from_array([2. / radius, 0., 0.]))
        };
        let radial = [ring.inner, ring.outer].map(rest);
        let faces: [_; 16] = std::array::from_fn(|jj| {
            ring.midpoint()
                .current(Density(1.), sample(jj as f64 * ring.angle))
                .azimuthal
        });
        let increments = |fluxes: [DensitizedPhi<f64>; 16]| -> [f64; 16] {
            std::array::from_fn(|jj| {
                ring.increment(radial, [fluxes[jj], fluxes[(jj + 1) % 16]], 0.125)
            })
        };
        let correct = increments(faces.map(|flux| ring.weight(flux)));
        let short = increments(faces.map(|flux| DensitizedPhi(flux.0)));
        assert!(correct[0].abs() > 0.005);
        assert!(correct.iter().sum::<f64>().abs() < 1e-15);
        assert!(short.iter().sum::<f64>().abs() < 1e-15);
        for (actual, wrong) in correct.into_iter().zip(short) {
            assert!((actual - 8. * wrong).abs() < 1e-15);
        }
    }

    #[test]
    fn the_two_production_flux_representations_give_one_mass_transfer() {
        let eos = IdealGas { gamma: 5. / 3. };
        for mass in [0., 1.] {
            for scale in [0.5, 1., 2.] {
                let ring = Ring {
                    mass: mass * scale,
                    ..cell(scale, 32)
                };
                let point = ring.midpoint();
                let hydro = hydro(point);
                let mhd = RmhdGr {
                    metric: hydro.metric,
                    alpha: hydro.alpha,
                };
                let normal = Normalized::axis(1);
                for sign in [-1., 1.] {
                    let v = Physical::from_array([-0.3, sign * 0.4, 0.2]);
                    let gas = Prim::adiabatic(
                        Density(1.5),
                        point.coordinates(v).into_raw(),
                        Pressure(0.15),
                    );
                    let field = Tensor::new([0.1, 0.3 / point.radius, -0.2]);
                    let magnetized = Valencia(MhdPrim::new(gas, field));
                    let coordinate = CoordinatePhi(mhd.to_flux(&magnetized, &normal, &eos).0.den());
                    let dense = DensitizedPhi(hydro.to_flux(&Valencia(gas), &normal, &eos).0.den());
                    let current = point.current(Density(1.5), v);
                    let reference = sign * 0.6 / 0.71_f64.sqrt();
                    assert!((ring.weight(coordinate).0 - reference).abs() < 2e-15);
                    assert!((dense.0 - reference).abs() < 2e-15);
                    assert!((ring.weight(current.azimuthal).0 - reference).abs() < 2e-15);
                }
            }
        }
    }

    #[test]
    fn the_traced_moving_step_matches_the_host_at_each_scale() {
        let trace = program();
        assert_eq!(trace.params(), ["mass", "inner", "outer", "angle", "dt"]);
        let law = scalarize(trace.graph(), trace.outputs()[0], "disk_mass");
        let native = symbi_jit::compile(&law).unwrap();
        for scale in [0.125, 1., 8.] {
            let ring = cell(scale, 64);
            let dt = 0.125 * scale;
            let inputs = [ring.mass, ring.inner, ring.outer, ring.angle, dt];
            let traced = Cpu.eval_elemental(&law, &inputs)[0];
            let direct = step(ring, dt, |flux| ring.weight(flux));
            assert!((traced - direct).abs() < 1e-15);
            let mut compiled = [f64::NAN];
            native.call(&inputs, &mut compiled);
            assert!((compiled[0] - direct).abs() < 1e-15);
        }
    }
}

#[cfg(test)]
#[path = "disk/production.rs"]
mod production;
