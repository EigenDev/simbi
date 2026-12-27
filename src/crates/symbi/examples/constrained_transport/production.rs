// =============================================================================
// production.rs
//
// compare oriented integrals with the Cartesian curl and Poynting kernels
// using identical edge samples on all six faces of an unequal box.
//
// usage:
//   cargo test -p symbi --example constrained_transport production::
// =============================================================================

use super::*;
use symbi::constrained_transport::Axis;
use symbi_discretize::{
    Coords, Spacing,
    gv::{rmhd_ct_curl_3d_dir_gv, rmhd_poynting_transfer_gv},
};
use symbi_ir::SweepAxis;

// one origin and its positive halo on each axis, with axis zero fastest.
fn samples(face: Face, along: Axis, across: Axis) -> [f64; 8] {
    let mut buffer = [f64::NAN; 8];
    for offset in 0..2 {
        let mut at = face.at;
        at[across.index()] += offset;
        buffer[offset << across.index()] =
            line_average(Edge { along, at }, END * 0.5) * sinc(OMEGA * END * 0.5);
    }
    buffer
}

#[test]
fn the_same_edge_values_drive_production_curl_and_energy() {
    let axes = [X, Y, Z];
    let resolved = [0.25, -0.75, 0.5];
    let induction = [-0.5, 0.25, 0.75];
    let fan = 2.5;
    for (dd, (hi, lo)) in boundary([0; 3]).into_iter().enumerate() {
        let uu = (dd + 1) % 3;
        let vv = (dd + 2) % 3;
        let curl = rmhd_ct_curl_3d_dir_gv(Coords::Cartesian, &[Spacing::Uniform; 3], dd);
        let energy = rmhd_poynting_transfer_gv(3, SweepAxis::new(dd, 3));
        let curl = symbi_jit::compile_gv_kernel(&curl, 3).unwrap();
        let energy = symbi_jit::compile_gv_kernel(&energy, 3).unwrap();
        for face in [lo, hi] {
            let eu = samples(face, axes[uu], axes[vv]);
            let ev = samples(face, axes[vv], axes[uu]);
            let initial = exact_flux(face, 0.0);
            let typed = advance(face, initial, |edge| {
                let along = edge.along.index();
                let sample = if along == uu {
                    eu[edge.at[vv] << vv]
                } else {
                    assert_eq!(along, vv);
                    ev[edge.at[uu] << uu]
                };
                EdgeIntegral::midpoint(sample, WIDTH[along], END)
            });
            let mut updated = [f64::NAN; 8];
            let entry = initial.0 / area(face);
            curl.run(
                &[1; 3],
                &[0; 3],
                &[0; 3],
                &[2; 3],
                &[&[entry; 8], &eu, &ev],
                &[END, WIDTH[uu].recip(), WIDTH[vv].recip()],
                &mut [&mut updated],
            );
            let exact = exact_flux(face, END).0 / area(face);
            assert!((exact - entry).abs() > 0.01);
            assert!((updated[0] - exact).abs() < 2e-15);
            assert!((updated[0] - typed.0 / area(face)).abs() < 2e-15);
            assert!(updated[1..].iter().all(|x| x.is_nan()));

            // the fan carries two induction contributions. subtract them,
            // then insert the normal component of E cross B at the face.
            let gas = fan - induction[uu] * resolved[uu] - induction[vv] * resolved[vv];
            let mean_u = (eu[0] + eu[1 << vv]) * 0.5;
            let mean_v = (ev[0] + ev[1 << uu]) * 0.5;
            let expected = gas + mean_u * resolved[vv] - mean_v * resolved[uu];
            assert!((expected - fan).abs() > 1e-4);
            let mut inputs = vec![[fan; 8]];
            for tt in (0..3).filter(|&tt| tt != dd) {
                inputs.extend([
                    if tt == uu { ev } else { eu },
                    [induction[tt]; 8],
                    [resolved[tt]; 8],
                ]);
            }
            let buffers: Vec<_> = inputs.iter().map(|b| b.as_slice()).collect();
            let mut saved = [f64::NAN; 8];
            let mut flux = [f64::NAN; 8];
            energy.run(
                &[1; 3],
                &[0; 3],
                &[0; 3],
                &[2; 3],
                &buffers,
                &[],
                &mut [&mut saved, &mut flux],
            );
            assert_eq!(saved[0], fan);
            assert!(
                (flux[0] - expected).abs() < 2e-15,
                "{face:?} {flux:?} {expected}"
            );
            assert!(saved[1..].iter().chain(&flux[1..]).all(|x| x.is_nan()));
        }
    }
}
