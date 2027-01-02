// =============================================================================
// gpu_launcher.rs
//
// dispatch a per-cell source on the active CUDA or HIP device. unified
// buffers live through synchronization and the host reads the completed
// component vectors in the field precision.
//
// usage:
//   let force = launch_source_kernel(&kernels, "mom", &inputs, cells);
// =============================================================================

use symbi_xpu::runtime::GpuRuntime;
use symbi_xpu::runtime::current_dispatcher;
use symbi_xpu::{DeviceMemory, ctx_sync};
use symbi_xpu::{KernelArgs, LaunchConfig, MemoryBlock};

use crate::gpu_source_kernel::TypedGpuSourceKernel;

/// thread-block size for the source-kernel launches. matches the existing
/// substrate kernels' conventions (`substrate_hydro_gpu`-style 64-thread
/// blocks); the source kernels are simple enough that 64 is plenty.
const BLOCK_SIZE: u32 = 64;

/// each input in `params_for` order and each output component has
/// `n_cells` entries. the ABI passes pointers to these buffers, then the
/// cell count as a u32. the kernel type fixes the pointer element width.
/// a shape mismatch or an unrepresentable cell count panics before launch.
pub fn launch_source_kernel<Sc: symbi_ir::emit::FieldFloat>(
    kernel: &TypedGpuSourceKernel<Sc>,
    field: &str,
    input_buffers: &[Vec<Sc>],
    n_cells: usize,
) -> Vec<Vec<Sc>> {
    let source = kernel
        .cuda_source(field)
        .unwrap_or_else(|| panic!("launch_source_kernel: no kernel for field '{field}'"));
    let entry_name = kernel.entry_name(field).expect("entry_name available");
    let params = kernel.params_for(field).expect("params declared");
    let n_outputs = kernel.output_count(field).expect("output_count declared");

    assert_eq!(
        params.len(),
        input_buffers.len(),
        "launch_source_kernel: param count mismatch for field '{field}' \
         (kernel expects {} buffers, caller provided {})",
        params.len(),
        input_buffers.len(),
    );
    for (i, buf) in input_buffers.iter().enumerate() {
        assert_eq!(
            buf.len(),
            n_cells,
            "launch_source_kernel: input buffer {i} ('{}') has length {} \
             (expected {n_cells})",
            params[i],
            buf.len(),
        );
    }

    // allocate unified memory for inputs + outputs. unified is host- and
    // device-addressable (no explicit copies; the GPU dereferences the
    // same pointer the host writes to). matches the existing substrate
    // conventions (`substrate_hydro_gpu`-style).
    let n_cells_u32 = u32::try_from(n_cells).expect("source kernel cell count exceeds its ABI");
    if n_cells == 0 {
        return vec![Vec::new(); n_outputs];
    }
    let input_blocks: Vec<MemoryBlock<DeviceMemory>> = input_buffers
        .iter()
        .map(|data| {
            let mut block = MemoryBlock::<DeviceMemory>::for_elements::<Sc>(n_cells)
                .expect("unified alloc for source-kernel input");
            let ptr = block.as_mut_ptr::<Sc>();
            for (j, &v) in data.iter().enumerate() {
                // safety: the host initializes each live staging slot at the selected field
                // precision before launching the source.
                unsafe {
                    *ptr.add(j) = v;
                }
            }
            block
        })
        .collect();

    let mut output_blocks: Vec<MemoryBlock<DeviceMemory>> = (0..n_outputs)
        .map(|_| {
            MemoryBlock::<DeviceMemory>::for_elements::<Sc>(n_cells)
                .expect("unified alloc for source-kernel output")
        })
        .collect();

    // JIT-compile the kernel via NVRTC. the dispatcher dedups by
    // `(cache_key, hash(source))` internally — distinct sources with the
    // same `cache_key` never collide. a plain diagnostic name suffices
    // here; the dispatcher enforces content-addressed correctness.
    let cache_key = format!("hydro/source/{:?}/{entry_name}", Sc::PRECISION);
    let jit_kernel = current_dispatcher().jit_kernel_keyed(source, &cache_key, entry_name);

    // pack arguments in the order declared by the wrapped __global__:
    //   const Sc* param_0, ..., Sc* out_0, ..., unsigned int n_cells.
    // `KernelArgs::push(&val)` copies the value; pointers are the addressable
    // device-side ptrs of the unified blocks.
    let input_ptrs: Vec<u64> = input_blocks
        .iter()
        .map(|b| b.as_ptr::<Sc>() as u64)
        .collect();
    let output_ptrs: Vec<u64> = output_blocks
        .iter_mut()
        .map(|b| b.as_mut_ptr::<Sc>() as u64)
        .collect();

    let mut args = KernelArgs::new();
    for p in &input_ptrs {
        args.push(p);
    }
    for p in &output_ptrs {
        args.push(p);
    }
    args.push(&n_cells_u32);

    let config = LaunchConfig::for_1d(n_cells_u32, BLOCK_SIZE);
    // safety: the source ABI matches the packed views and scalar arguments. the launch retains all
    // buffers through synchronization.
    unsafe {
        current_dispatcher()
            .runtime()
            .launch(&jit_kernel, config, args.as_mut_slice())
            .unwrap_or_else(|e| panic!("GPU launch '{entry_name}' failed: {e:?}"));
    }
    ctx_sync();

    // read back outputs into host vecs.
    output_blocks
        .iter()
        .map(|block| {
            let ptr = block.as_ptr::<Sc>();
            (0..n_cells)
                // safety: the completed launch initialized the output range in host-visible memory
                // and the allocation remains live through the copy.
                .map(|i| unsafe { *ptr.add(i) })
                .collect::<Vec<Sc>>()
        })
        .collect()
}
