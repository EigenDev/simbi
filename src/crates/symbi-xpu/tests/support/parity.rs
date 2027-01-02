// =============================================================================
// parity.rs
//
// run a named 1D fixture on the host and with nvcc. the registry supplies
// the field and scalar ABI for both launches. compare every written lane.
//
// usage:
//   compare("iso_snapshot_1d", inputs, outputs, &[], &[], 0..cells);
// =============================================================================
use std::ops::Range;
use symbi_aot::{
    Buf, BufHandle, KernelInvocation, cpu_kernel_by_name, ir_by_name, manifest_by_name,
};
use symbi_ir::emit::{Precision, Target};
use symbi_xpu::cuda::{CudaSpace, UnifiedMemory};
use symbi_xpu::*;

fn compile(name: &str) -> Vec<u8> {
    let source =
        symbi_ir::render_from_ir(ir_by_name(name).unwrap(), Target::Cuda, Precision::F64).source;
    let dir = std::env::temp_dir().join(format!("symbi-{}-{name}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("kernel.cu");
    let output = dir.join("kernel.ptx");
    std::fs::write(&input, source).unwrap();
    let result = std::process::Command::new("nvcc")
        .args(["-ptx", "-O3", "--gpu-architecture=native", "-o"])
        .arg(&output)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "nvcc {name} at {dir:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let ptx = std::fs::read(&output).unwrap();
    std::fs::remove_file(output).unwrap();
    std::fs::remove_file(input).unwrap();
    std::fs::remove_dir(dir).unwrap();
    ptx
}

pub(super) fn compare(
    name: &str,
    inputs: &[(&str, &[f64])],
    outputs: &mut [(&str, Vec<f64>)],
    floats: &[(&str, f64)],
    ints: &[(&str, i32)],
    cells: Range<usize>,
) -> Vec<Vec<f64>> {
    let manifest = manifest_by_name(name).unwrap();
    let size = outputs[0].1.len();
    assert!(!cells.is_empty() && cells.end <= size);
    let columns = inputs.iter().map(|(key, data)| (*key, *data, false)).chain(
        outputs
            .iter()
            .map(|(key, data)| (*key, data.as_slice(), true)),
    );
    assert_eq!(manifest.fields.len(), inputs.len() + outputs.len());
    let exec = Executor::<CudaSpace>::new(0).unwrap();
    let mut blocks = Vec::new();
    let mut args = KernelArgs::new();
    for ((role, write), (key, values, out)) in manifest.fields.iter().zip(columns) {
        assert_eq!((role.name(), *write), (key.to_string(), out), "{name}");
        assert_eq!(values.len(), size);
        let mut block = MemoryBlock::<UnifiedMemory>::for_elements::<f64>(size).unwrap();
        // safety: each new managed block has room for the full initialized column.
        // the host is the exclusive writer before dispatch.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), block.as_mut_ptr::<f64>(), size);
        }
        args.push_device_view(
            block.raw(),
            [0; 4],
            [1, 0, 0, 0],
            [size.try_into().unwrap(), 0, 0, 0],
        );
        blocks.push(block);
    }
    let grid = [u32::try_from(cells.len()).unwrap()];
    let lo = [i32::try_from(cells.start).unwrap()];
    args.push(&grid[0]);
    args.push(&lo[0]);
    let mut integers = Vec::new();
    let mut scalars = Vec::new();
    // the fixtures use a static, uniform cartesian map at zero offset.
    let stationary = [
        "x_lo_0",
        "map_kind_0",
        "idx_off_0",
        "map_param_0",
        "mesh_adot_0",
        "mesh_vtrans_0",
    ];
    for &(label, _) in floats {
        assert!(
            manifest
                .scalars
                .iter()
                .any(|(bind, int)| !*int && bind.name() == label),
            "{name} unknown {label}"
        );
    }
    assert_eq!(
        manifest.scalars.iter().filter(|(_, int)| *int).count(),
        ints.len()
    );
    for (bind, is_int) in &manifest.scalars {
        let key = bind.name();
        if *is_int {
            let value = ints
                .iter()
                .find(|(label, _)| *label == key)
                .unwrap_or_else(|| panic!("{name} missing {key}"))
                .1;
            integers.push(value);
            args.push(&value);
        } else {
            let value = floats
                .iter()
                .find(|(label, _)| *label == key)
                .map(|pair| pair.1)
                .unwrap_or_else(|| {
                    assert!(stationary.contains(&key.as_str()), "{name} missing {key}");
                    0.
                });
            scalars.push(value);
            args.push(&value);
        }
    }
    let extent = [u32::try_from(size).unwrap()];
    let buffers = inputs
        .iter()
        .map(|(_, v)| BufHandle::Host(*v))
        .chain(
            outputs
                .iter_mut()
                .map(|(_, v)| BufHandle::HostMut(v.as_mut_slice())),
        )
        .map(|handle| Buf {
            handle,
            lo: &[0],
            extent: &extent,
        })
        .collect();
    KernelInvocation {
        buffers,
        grid: &grid,
        dom_lo: &lo,
        ints: &integers,
        scalars: &scalars,
    }
    .run_cpu(cpu_kernel_by_name(name).unwrap());

    let module = CudaSpace::load_module(&compile(name)).unwrap();
    let kernel = CudaSpace::get_function(&module, name).unwrap();
    // safety: arguments follow the rendered graph's field and parameter manifests.
    // the complete 1D launch fits each allocation and the stencil halos in the fixture.
    // all owners remain live through stream synchronization.
    unsafe {
        exec.launch(&kernel, LaunchConfig::for_1d(grid[0], 64), &mut args)
            .unwrap();
    }
    exec.sync().unwrap();
    blocks[inputs.len()..]
        .iter()
        .zip(outputs.iter())
        .map(|(block, (key, host))| {
            // safety: all lanes were initialized on the host. the synchronized kernel
            // has released each managed allocation for the duration of this read.
            let device = unsafe { std::slice::from_raw_parts(block.as_ptr::<f64>(), size) };
            for ii in cells.clone() {
                let (gpu, cpu) = (device[ii], host[ii]);
                assert!(
                    (gpu - cpu).abs() / cpu.abs().max(1.) < 1e-9,
                    "{name} {key}[{ii}] GPU {gpu} CPU {cpu}"
                );
            }
            device.to_vec()
        })
        .collect()
}
