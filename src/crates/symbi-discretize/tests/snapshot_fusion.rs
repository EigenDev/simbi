// =============================================================================
// snapshot_fusion.rs
//
// verify the conserved inputs, step-start destinations and common cell range.
// usage:
//   cargo test -p symbi-discretize --test snapshot_fusion
// =============================================================================

use symbi_algebra::{Space, domain};
use symbi_discretize::gv::{dye_snapshot, gas_snapshot};
use symbi_ir::gv::FusionError;
use symbi_ir::{FieldBind, FieldRef, trace_kernel_for_domain};

fn cells(ghosts: isize) -> symbi_algebra::Domain<2> {
    domain([
        Space {
            name: "x",
            lo: -ghosts,
            hi: 17 + ghosts,
        },
        Space {
            name: "y",
            lo: -ghosts,
            hi: 9 + ghosts,
        },
    ])
}

#[test]
fn every_conserved_component_gets_its_own_step_start_output() {
    let plane = cells(2);
    for energy in [false, true] {
        let gas = trace_kernel_for_domain(&plane, gas_snapshot(2, energy));
        let dye = trace_kernel_for_domain(&plane, dye_snapshot);
        let pair = gas.parallel(dye).unwrap();
        let windows = pair.fusion_windows();
        let [window] = windows.as_slice() else {
            panic!("expected a single gas and dye pair")
        };
        let fused = window.fuse().unwrap();
        assert_eq!(fused.kernel().grade(), window.first.kernel().grade());
        let mut ports = vec![
            (FieldRef::cons_den(), FieldRef::un_den()),
            (FieldRef::cons_mom(0), FieldRef::un_mom(0)),
            (FieldRef::cons_mom(1), FieldRef::un_mom(1)),
        ];
        if energy {
            ports.push((FieldRef::cons_nrg(), FieldRef::un_nrg()));
        }
        ports.push((FieldRef::cons_chi(), FieldRef::un_chi()));
        assert_eq!(fused.kernel().field_inputs().len(), ports.len());
        assert_eq!(fused.writes().len(), ports.len());
        for (ii, (src, dst)) in ports.into_iter().enumerate() {
            assert_eq!(fused.kernel().field_inputs()[ii].1, FieldBind::from(src));
            assert_eq!(fused.writes()[ii].destination, FieldBind::from(dst));
        }
    }
}

#[test]
fn an_interior_copy_and_a_ghosted_copy_require_separate_launches() {
    let gas = trace_kernel_for_domain(&cells(2), gas_snapshot(2, true));
    let dye = trace_kernel_for_domain(&cells(0), dye_snapshot);
    let pair = gas.parallel(dye).unwrap();
    let windows = pair.fusion_windows();
    assert_eq!(windows.len(), 1);
    assert!(matches!(
        windows[0].fuse(),
        Err(FusionError::GradeMismatch { .. })
    ));
}
