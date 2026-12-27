// =============================================================================
// reconstructed_face.rs
//
// compare the public face operators and compiled Euler flux on a stationary
// density transition with independently known HLLE transport.
//
// usage:
//   cargo test -p symbi --test reconstructed_face
// =============================================================================

use symbi::symbi_hydro::{Density, IdealGas, Newtonian, Pressure, Prim};
use symbi::{FaceNormal, Normalized, Recon, Tensor, reconstruction, riemann};
use symbi_discretize::coords::FaceMotion;

fn mass_momentum_energy((left, right): (f64, f64)) -> [f64; 3] {
    let state = |rho| Prim::adiabatic(Density(rho), Tensor::new([0.]), Pressure(PRESSURE));
    let flux = riemann::hlle(
        &Newtonian,
        &IdealGas { gamma: GAMMA },
        &state(left),
        &state(right),
        &Normalized::axis(0),
        0.,
    );
    [flux.den(), flux.mom()[0], flux.nrg()]
}

const PRESSURE: f64 = 6.;
const GAMMA: f64 = 2.;

#[test]
fn serial_and_parallel_faces_transport_the_reconstructed_jump() {
    // the contact and its reflection exercise both signs. the quadratic
    // minimum distinguishes the smooth PPM reconstruction from flattening.
    let density = [
        49., 13., 1., 13., 49., 109., 3., 3., 3., 4., 4., 4., 3., 3., 3., 1., 2., 5., 6., 5., 2.,
        1.,
    ]
    .repeat(16);
    let n = density.len();
    let velocity = vec![0.; n];
    let pressure = vec![PRESSURE; n];
    let inputs = [density.as_slice(), velocity.as_slice(), pressure.as_slice()];
    let active = 3..n - 2;

    for (method, theta) in [(Recon::Plm, 2.), (Recon::Plm, -1.), (Recon::Ppm, 2.)] {
        let face = |ii: usize| match method {
            Recon::Plm => reconstruction::plm(density[ii - 2..ii + 2].try_into().unwrap(), theta),
            Recon::Ppm => reconstruction::ppm(density[ii - 3..ii + 3].try_into().unwrap()),
        };
        // at rest with densities three and four the maximum sound speed
        // is two. the two-wave mass flux is minus the density jump.
        assert_eq!(face(9), (3., 4.));
        assert_eq!(mass_momentum_energy(face(9)), [-1., 6., 0.]);
        assert_eq!(mass_momentum_energy(face(12)), [1., 6., 0.]);
        match method {
            Recon::Plm if theta > 0. => assert_eq!(face(17), (3., 4.)),
            Recon::Plm => assert_eq!(face(17), (2.75, 4.25)),
            Recon::Ppm => assert_eq!(face(3), (3., 3.)),
        }
        let program = symbi_discretize::adiabatic_flux_gv::<1>(0, method, FaceMotion::Stationary);
        let kernel = symbi_jit::compile_gv_kernel(&program, 1).unwrap();
        // both flattening dials are zero for the uncompressed PPM stencil.
        let scalars: &[f64] = match method {
            Recon::Plm => &[GAMMA, theta],
            Recon::Ppm => &[GAMMA, theta, 0., 0.],
        };
        for parallel in [false, true] {
            let mut output = [(); 3].map(|_| vec![f64::NAN; n]);
            let run = if parallel {
                symbi_jit::CompiledKernel::run_parallel
            } else {
                symbi_jit::CompiledKernel::run
            };
            run(
                &kernel,
                &[active.len() as u32],
                &[active.start as i32],
                &[0],
                &[n as u32],
                &inputs,
                scalars,
                &mut output.each_mut().map(Vec::as_mut_slice),
            );
            for ii in 0..n {
                let values = output.each_ref().map(|field| field[ii]);
                if active.contains(&ii) {
                    assert_eq!(
                        values,
                        mass_momentum_energy(face(ii)),
                        "{method:?} {theta} {parallel} at {ii}"
                    );
                } else {
                    assert!(values.iter().all(|v| v.is_nan()));
                }
            }
        }
    }
}
