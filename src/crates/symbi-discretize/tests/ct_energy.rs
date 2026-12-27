// =============================================================================
// ct_energy.rs
//
// isolate the contribution of each incident edge to the Cartesian energy
// flux. the saved Riemann flux supplies the baseline for each correction.
//
// usage:
//   cargo test -p symbi-discretize --test ct_energy
// =============================================================================

mod harness;

use harness::KernelRun;
use symbi_discretize::gv::rmhd_poynting_transfer_gv;
use symbi_ir::SweepAxis;

#[test]
fn each_edge_replaces_its_own_induction_term() {
    // (face normal, transverse component, electric buffer, cross-product sign).
    // all values, including each half weight, are exactly representable.
    let terms = [
        (0, 1, "e_p2", -1.),
        (0, 2, "e_p1", 1.),
        (1, 0, "e_p1", 1.),
        (1, 2, "e_p2", -1.),
        (2, 0, "e_p2", -1.),
        (2, 1, "e_p1", 1.),
    ];
    for dim in [2, 3] {
        for (dd, tt, wire, sign) in terms {
            if dd >= dim || tt >= dim {
                continue;
            }
            for endpoint in 0..2 {
                let program = rmhd_poynting_transfer_gv(dim, SweepAxis::new(dd, dim));
                let mut run = KernelRun::new(program)
                    .grid(vec![2; dim])
                    .compute_window(vec![0; dim], vec![1; dim])
                    .fields(&[("flux_nrg", 16.)]);
                for aa in (0..dim).filter(|&aa| aa != dd) {
                    run = run.fields(&[
                        (&format!("flux_mag_{aa}"), if aa == tt { 3. } else { 0. }),
                        (&format!("face_mag_{aa}"), if aa == tt { 2. } else { 5. }),
                    ]);
                }
                let mut high = vec![0; dim];
                high[tt] = 1;
                let electric = move |at: &[usize]| {
                    if at.iter().all(|&ii| ii == 0) || at == high {
                        8. * f64::from(at[tt] == endpoint)
                    } else {
                        f64::NAN
                    }
                };
                if dim == 3 {
                    run = run.fields(&[(if wire == "e_p1" { "e_p2" } else { "e_p1" }, 0.)]);
                }
                let out = run
                    .field_with(if dim == 2 { "ez" } else { wire }, electric)
                    .run();
                assert_eq!(out.values("face_nrg")[0], 16.);
                assert_eq!(
                    out.values("flux_nrg_new")[0],
                    10. + sign * 8.,
                    "dim {dim} face {dd} component {tt} endpoint {endpoint}"
                );
            }
        }
    }
}
