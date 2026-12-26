// =============================================================================
// registry/mod.rs
//
// check generated host functions, binding metadata and device IR by kernel name.
//
// usage:
//  cargo test -p symbi-aot --test aot_godunov_fused_source -- registry::
// =============================================================================

use std::collections::HashSet;
use symbi_aot::{
    IR_BLOBS, cpu_kernel_by_name, ir_by_name, kernel_by_name, kernel_exists, manifest_by_name,
};

#[test]
fn every_dispatch_manifest_matches_its_prepared_kernel() {
    let mut names = HashSet::new();
    let mut supported = 0;
    let mut integer_lanes = 0;
    for &(name, ir) in IR_BLOBS {
        assert!(names.insert(name), "duplicate registration {name}");
        assert!(kernel_exists(name), "{name}");
        assert_eq!(ir_by_name(name), Some(ir), "{name}");
        let manifest = manifest_by_name(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            manifest.fields,
            symbi_ir::kernel_bindings_from_ir(ir),
            "{name}"
        );
        assert_eq!(
            manifest.scalars,
            symbi_ir::kernel_scalar_params_typed_from_ir(ir),
            "{name}"
        );
        assert_eq!(
            manifest.output_support,
            symbi_ir::kernel_output_support_from_ir(ir),
            "{name}"
        );
        supported += usize::from(manifest.output_support.is_some());
        integer_lanes += manifest.scalars.iter().filter(|(_, int)| *int).count();
        if let Some(base) = name.strip_suffix("_serial") {
            assert_eq!(ir_by_name(base), Some(ir), "{name}");
        }
    }
    assert!(names.contains("rmhd_c2p_3d"));
    assert!(supported > 0 && integer_lanes > 0);
}

#[test]
fn both_precisions_resolve_the_registered_cpu_functions() {
    for &(name, ir) in IR_BLOBS {
        let single = cpu_kernel_by_name::<f32>(name).unwrap_or_else(|| panic!("missing {name}"));
        let double = cpu_kernel_by_name::<f64>(name).unwrap_or_else(|| panic!("missing {name}"));
        let (legacy_single, source) = kernel_by_name::<f32>(name).unwrap();
        assert_eq!(source, ir, "{name}");
        assert!(std::ptr::fn_addr_eq(single, legacy_single), "{name}");
        let (legacy_double, source) = kernel_by_name::<f64>(name).unwrap();
        assert_eq!(source, ir, "{name}");
        assert!(std::ptr::fn_addr_eq(double, legacy_double), "{name}");
    }
}

#[test]
fn all_lookups_refuse_partial_and_unknown_names() {
    for name in [
        "",
        "rmhd_c2p_3",
        "rmhd_c2p_3d_extra",
        "missing_serial",
        "zzzz",
    ] {
        assert!(!kernel_exists(name));
        assert!(cpu_kernel_by_name::<f64>(name).is_none());
        assert!(ir_by_name(name).is_none());
        assert!(manifest_by_name(name).is_none());
        assert!(kernel_by_name::<f32>(name).is_none());
    }
}

#[test]
fn named_mass_update_uses_the_face_difference_in_both_precisions() {
    fn check<S: symbi_aot::Scalar + symbi_aot::OrderedNumeric>(name: &str) {
        let density = [1.0, 2.0].map(S::from_f64);
        let flux = [0.0, 0.25, -0.25].map(S::from_f64);
        let mut updated = [S::ZERO; 2];
        symbi_aot::NamedKernel::new(name)
            .input("cons.den", &density)
            .input("mass_flux[0]", &flux)
            .output("cons.den_new", &mut updated)
            .grid(&[2])
            .dom_lo(&[0])
            .scalar("dt", S::from_f64(0.5))
            .scalar("dx_0", S::ONE)
            .run();
        assert_eq!(updated, [0.875, 2.25].map(S::from_f64), "{name}");
    }
    for name in ["godunov_mass_1d", "godunov_mass_1d_serial"] {
        check::<f32>(name);
        check::<f64>(name);
    }
}

#[test]
fn device_renderers_agree_with_the_launch_manifest_in_both_precisions() {
    use symbi_ir::emit::{Precision, Target};
    for name in ["rmhd_c2p_3d", "iso_ghost_fill_1d"] {
        let graph = ir_by_name(name).unwrap();
        let manifest = manifest_by_name(name).unwrap();
        assert!(!manifest.fields.is_empty());
        let (params, integers): (Vec<_>, Vec<_>) = manifest
            .scalars
            .iter()
            .map(|(bind, int)| (bind.name(), *int))
            .unzip();
        if name == "iso_ghost_fill_1d" {
            assert!(integers.contains(&true) && integers.contains(&false));
        }
        for target in [Target::Cuda, Target::Hip] {
            for precision in [Precision::F32, Precision::F64] {
                let descriptor = symbi_ir::render_from_ir(graph, target, precision);
                assert_eq!(descriptor.kernel_name, name);
                assert!(descriptor.source.contains("__global__"));
                assert!(descriptor.source.contains(name));
                assert_eq!(descriptor.param_names, params);
                assert_eq!(descriptor.scalar_is_int, integers);
                assert_eq!(descriptor.field_bindings.len(), manifest.fields.len());
                for binding in descriptor.field_bindings {
                    assert_eq!(
                        manifest.fields[binding.buffer_index as usize],
                        (binding.field, binding.is_output)
                    );
                }
            }
        }
    }
}
