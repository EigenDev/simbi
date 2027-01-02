// =============================================================================
// device_view_abi.rs
//
// pass a field view by value through the production argument packer and a
// generated CUDA preamble. one thread echoes all twelve integer slots to
// the managed buffer pointed to by the view.
//
// usage:
//   cargo test --release -p symbi-xpu --features cuda --test device_view_abi
// =============================================================================

#![cfg(feature = "cuda")]

use symbi_ir::backends::kernel::CRenderer;
use symbi_ir::backends::render::KernelRenderer;
use symbi_ir::emit::{Precision, Target, TargetConfig};
use symbi_xpu::cuda::{UnifiedMemory, ctx_sync};
use symbi_xpu::runtime::{GpuRuntime, cuda_runtime::current_dispatcher};
use symbi_xpu::{KernelArgs, LaunchConfig, MemoryBlock};

const PROBE: &str = r#"
extern "C" __global__ void abi_probe(__symbi_View v) {
    v.data[0] = (double)v.lo[0];
    v.data[1] = (double)v.lo[1];
    v.data[2] = (double)v.lo[2];
    v.data[3] = (double)v.lo[3];
    v.data[4] = (double)v.strides[0];
    v.data[5] = (double)v.strides[1];
    v.data[6] = (double)v.strides[2];
    v.data[7] = (double)v.strides[3];
    v.data[8] = (double)v.extent[0];
    v.data[9] = (double)v.extent[1];
    v.data[10] = (double)v.extent[2];
    v.data[11] = (double)v.extent[3];
}
"#;

#[test]
fn device_view_abi_roundtrip() {
    // unified buffer of 12 doubles. the kernel writes into it through the
    // View's `data` pointer; the host reads it back after sync.
    let n = 12usize;
    let mut block =
        MemoryBlock::<UnifiedMemory>::for_elements::<f64>(n).expect("unified alloc for abi probe");
    let data_ptr = block.as_mut_ptr::<f64>();
    // initialize to a sentinel so an unmodified slot is detectable.
    // safety: the host owns the full aligned managed array while initializing the fixture, before
    // the first device launch.
    unsafe {
        for ii in 0..n {
            *data_ptr.add(ii) = -1.0;
        }
    }

    let renderer = CRenderer {
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
    };
    let mut source = renderer.preamble(&[]);
    source.push_str(PROBE);
    let kernel = current_dispatcher().jit_kernel(&source, "abi_probe");
    let mut args = KernelArgs::new();
    args.push_device_view(
        data_ptr.cast(),
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
    );
    let config = LaunchConfig::for_1d(1, 1);
    // safety: the packed arguments match the compiled entry point in order, width and alignment.
    // the owning buffers remain live until the stream completes.
    unsafe {
        current_dispatcher()
            .runtime()
            .launch(&kernel, config, args.as_mut_slice())
            .expect("abi_probe launch failed");
    }
    ctx_sync();

    // safety: the synchronized launch initialized the sampled range in managed memory and its
    // owner remains live during readback.
    let got = unsafe { std::slice::from_raw_parts(data_ptr, n) };
    for (ii, &value) in got.iter().enumerate() {
        assert_eq!(value, 10.0 * (ii + 1) as f64, "field view slot {ii}");
    }
}
