// =============================================================================
// ir_blobs_render.rs
//
// the CPU-side regression for the serialized backend-neutral IR: every
// kernel build.rs emits is stored as a `<KERNEL>_IR` blob — the
// serialized `Prepared`. this test deserializes the real generated blobs and
// renders them to CUDA source on the CPU (no GPU, no cuda feature, no nvcc).
//
// it covers two things beyond the synthetic round-trip proof (symbi-ir):
//   - serde deserialization of the deepest real graphs — the 100-iter RMHD c2p
//     bracketed iterate — stays within serde_json's recursion limit.
//   - the emitted blobs are well-formed: each renders to a named __global__.
//
// launching the rendered source and comparing against the CPU kernel needs a device, so
// it is out of this test's reach.
// =============================================================================

use symbi_aot::{
    ISO_C2P_1D_IR, RHD_C2P_1D_IR, RHD_C2P_2D_IR, RHD_FACE_FLUX_2D_0_IR, RHD_GODUNOV_STAGE_2D_IR,
    RMHD_C2P_3D_IR, RMHD_FACE_FLUX_3D_0_IR, RMHD_GHOST_FILL_3D_IR,
};
use symbi_ir::emit::{Precision, Target};
use symbi_ir::render_from_ir;

// render one blob to CUDA source and assert it is a well-formed named kernel.
fn renders(ir: &str, name: &str) {
    for target in [Target::Cuda, Target::Hip] {
        let single = render_from_ir(ir, target, Precision::F32);
        assert_eq!(single.kernel_name, name);
        assert!(single.source.contains("float* __restrict__ data"), "{name}");
        assert!(!single.source.contains("double"), "{name} emitted a double in {target:?} f32");
    }
    let desc = render_from_ir(ir, Target::Cuda, Precision::F64);
    assert_eq!(desc.kernel_name, name, "kernel name mismatch");
    assert!(
        desc.source.contains(name),
        "{name}: source missing the kernel name:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains("__global__"),
        "{name}: not a CUDA __global__:\n{}",
        desc.source
    );
    assert!(
        !desc.field_bindings.is_empty(),
        "{name}: no buffer bindings"
    );
}

#[test]
fn aot_ir_blobs_deserialize_and_render_to_cuda() {
    // a shallow pointwise kernel, an iterative one, and the three deepest RMHD
    // kernels (the 100-iter c2p, the quartic-wave-speed flux, the ghost fill).
    renders(ISO_C2P_1D_IR, "iso_c2p_1d");
    renders(RHD_C2P_1D_IR, "rhd_c2p_1d");
    renders(RMHD_C2P_3D_IR, "rmhd_c2p_3d");
    renders(RMHD_FACE_FLUX_3D_0_IR, "rmhd_face_flux_3d_0");
    renders(RMHD_GHOST_FILL_3D_IR, "rmhd_ghost_fill_3d");
}

// the dimension-invariance proof: the same dim-generic builders, instantiated at 2D,
// emit well-formed kernels — c2p (iterative), the HLLE flux (2-component momentum),
// and the godunov update (divergence over 2 sweep axes). once build.rs derives the
// generated filename from kernel_name, going from 1D to 2D is just another instance.
#[test]
fn aot_dim_generic_rhd_2d_blobs_render() {
    renders(RHD_C2P_2D_IR, "rhd_c2p_2d");
    renders(RHD_FACE_FLUX_2D_0_IR, "rhd_face_flux_2d_0");
    renders(RHD_GODUNOV_STAGE_2D_IR, "rhd_godunov_stage_2d");
}
#[test]
fn predictor_lanes_keep_the_same_device_interface_in_both_precisions() {
    use symbi_ir::emit::{Precision, Target};
    for name in [
        "rmhd_c2p_2d",
        "rmhd_wave_speeds_cell_2d",
        "rmhd_sample_fan_x",
        "rmhd_sample_fan_y",
        "rmhd_sample_corner",
        "rmhd_sample_plm",
        "rmhd_sample_tangent",
    ] {
        let ir = symbi_aot::ir_by_name(name).expect("missing RMHD forecast operator");
        let layout = |target, precision| {
            let descriptor = symbi_ir::render_from_ir(ir, target, precision);
            assert_eq!(descriptor.kernel_name, name);
            assert!(descriptor.source.contains("__global__"));
            assert!(descriptor.source.contains(name));
            let fields: Vec<_> = descriptor
                .field_bindings
                .into_iter()
                .map(|port| (port.field, port.buffer_index, port.is_output))
                .collect();
            assert!(fields.iter().any(|p| p.2));
            assert!(fields.iter().any(|p| !p.2));
            (fields, descriptor.param_names, descriptor.scalar_is_int)
        };
        let reference = layout(Target::Cuda, Precision::F64);
        for (target, precision) in [
            (Target::Cuda, Precision::F32),
            (Target::Hip, Precision::F64),
            (Target::Hip, Precision::F32),
        ] {
            assert_eq!(
                reference,
                layout(target, precision),
                "{name} {target:?} {precision:?}"
            );
        }
    }
}
