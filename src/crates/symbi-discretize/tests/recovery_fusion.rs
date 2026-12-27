// =============================================================================
// recovery_fusion.rs
//
// check the launch domain and field bindings of gas and dye recovery.
// usage:
//   cargo test -p symbi-discretize --test recovery_fusion
// =============================================================================

use symbi_algebra::{Space, domain};
use symbi_discretize::gv::{adiabatic_recovery, dye_recovery};
use symbi_ir::gv::FusionError;
use symbi_ir::{FieldBind, FieldRef, KernelProgram, trace_kernel_for_domain};

fn cells(width: isize) -> symbi_algebra::Domain<2> {
    domain([
        Space {
            name: "x",
            lo: 0,
            hi: width,
        },
        Space {
            name: "y",
            lo: 0,
            hi: 7,
        },
    ])
}

fn inputs(program: &KernelProgram) -> Vec<FieldBind> {
    program
        .kernel()
        .field_inputs()
        .iter()
        .map(|(_, field)| field.clone())
        .collect()
}

#[test]
fn density_is_shared_and_status_precedes_dye_on_a_plane_with_swirl() {
    let plane = cells(13);
    let gas = trace_kernel_for_domain(&plane, adiabatic_recovery::<3>);
    let dye = trace_kernel_for_domain(&plane, dye_recovery);
    let pair = gas.parallel(dye).unwrap();
    let windows = pair.fusion_windows();
    let [window] = windows.as_slice() else {
        panic!("expected one recovery pair")
    };
    assert_eq!(window.sweep, None);
    assert_eq!(inputs(window.first).len(), 5);
    assert_eq!(inputs(window.second).len(), 2);
    let fused = window.fuse().unwrap();
    assert_eq!(fused.kernel().grade(), window.first.kernel().grade());
    assert_eq!(
        fused.kernel().scalar_params(),
        window.first.kernel().scalar_params()
    );
    assert_eq!(fused.kernel().scalar_params().len(), 1);
    assert_eq!(
        inputs(&fused),
        [
            FieldRef::cons_den(),
            FieldRef::cons_mom(0),
            FieldRef::cons_mom(1),
            FieldRef::cons_mom(2),
            FieldRef::cons_nrg(),
            FieldRef::cons_chi(),
        ]
        .map(FieldBind::from)
    );
    assert_eq!(
        fused
            .writes()
            .iter()
            .map(|write| write.destination.clone())
            .collect::<Vec<_>>(),
        [
            FieldRef::PrimRho,
            FieldRef::PrimVel(0),
            FieldRef::PrimVel(1),
            FieldRef::PrimVel(2),
            FieldRef::PrimPre,
            FieldRef::Scratch,
            FieldRef::PrimChi
        ]
        .map(FieldBind::from)
    );
}

#[test]
fn separate_interiors_keep_their_own_traversals() {
    let gas = trace_kernel_for_domain(&cells(13), adiabatic_recovery::<2>);
    let dye = trace_kernel_for_domain(&cells(12), dye_recovery);
    let pair = gas.parallel(dye).unwrap();
    let windows = pair.fusion_windows();
    assert_eq!(windows.len(), 1);
    assert!(matches!(
        windows[0].fuse(),
        Err(FusionError::GradeMismatch { .. })
    ));
}
