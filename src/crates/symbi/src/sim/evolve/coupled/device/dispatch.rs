// =============================================================================
// dispatch.rs
//
// one compiled module per device and precision and one typed launch per dependency boundary.
// usage: submit a pass with its grid frame and number of active lanes.
// =============================================================================
use super::{Frame, emit::operators};
use std::fmt::Write;
use symbi_ir::emit::TargetConfig;

#[derive(Clone, Copy, PartialEq)]
#[repr(usize)]
pub(super) enum Pass {
    Capture,
    Reset,
    Chord,
    TrialFaces,
    TrialCorners,
    Mid,
    RecoverMid,
    End,
    RecoverEnd,
    Faces,
    Corners,
    Edges,
    Transfers,
    Publish,
    CopyHalo,
    PublishTile,
    AccumulateTile,
    SampleWindow,
    GatherSeam,
    ScatterSeam,
    Accumulate,
}

const CALLS: [&str; 21] = [
    "capture",
    "reset_pool",
    "chord",
    "integrate_faces<true>",
    "integrate_corners<true>",
    "forecast<Mid>",
    "recover_node<1>",
    "forecast<Full>",
    "recover_node<2>",
    "integrate_faces<false>",
    "integrate_corners<false>",
    "prepare_edges",
    "prepare_faces",
    "publish",
    "copy_halo",
    "publish_tile",
    "accumulate_tile",
    "sample_window",
    "gather_seam",
    "scatter_seam",
    "accumulate_cell",
];

pub(super) fn source(target: TargetConfig) -> String {
    let mut code = operators(target);
    code.push_str(include_str!("layout.cuh"));
    code.push_str(include_str!("history.cuh"));
    code.push_str(include_str!("seam.cuh"));
    code.push_str(include_str!("faces.cuh"));
    code.push_str(include_str!("stages.cuh"));
    for (index, call) in CALLS.iter().enumerate() {
        writeln!(
            code,
            r#"
extern "C" __global__ void coupled_{index}(Frame grid, unsigned count) {{
    unsigned ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii < count) {call}(grid, int(ii));
}}"#
        )
        .unwrap();
    }
    code
}

pub(super) enum Program {
    #[cfg(all(feature = "gpu", feature = "coupled-device"))]
    Device(std::sync::Arc<gpu::Module>),
    #[cfg(test)]
    Local(&'static super::model::Module, Option<Pass>),
}

impl Program {
    pub(super) fn run(&self, frame: Frame, lanes: u32, pass: Pass) -> symbi_xpu::Result<()> {
        match self {
            #[cfg(all(feature = "gpu", feature = "coupled-device"))]
            Self::Device(module) => module.run(frame, lanes, pass),
            #[cfg(test)]
            Self::Local(module, failure) => {
                if *failure == Some(pass) {
                    return Err(super::refusal("injected launch failure"));
                }
                module.run(frame, lanes, pass);
                Ok(())
            }
        }
    }
}

#[cfg(all(feature = "gpu", feature = "coupled-device"))]
pub(super) mod gpu {
    use super::*;
    use std::sync::{Arc, Mutex, atomic::Ordering};
    use symbi_exec::engine::{DefaultGpuBackend as Backend, GPU_LAUNCH_COUNT, GpuBackend};
    use symbi_ir::emit::Precision;
    use symbi_xpu::{LaunchConfig, Result, runtime::GpuRuntime};

    type Runtime = <Backend as GpuBackend>::Runtime;

    pub(in super::super) struct Module {
        _owner: <Runtime as GpuRuntime>::Module,
        functions: Vec<<Runtime as GpuRuntime>::Kernel>,
    }

    pub(in super::super) fn compile(precision: Precision) -> Result<Program> {
        // the driver module belongs to the device context. its handles
        // remain live when a plan drops and another grid takes its place.
        type Cache = Mutex<Option<Arc<Module>>>;
        static CACHE: [[Cache; 2]; symbi_xpu::MAX_GPUS] =
            [const { [const { Mutex::new(None) }; 2] }; symbi_xpu::MAX_GPUS];
        let owner = symbi_xpu::current_device() as usize;
        let mut slot = CACHE[owner][usize::from(matches!(precision, Precision::F64))]
            .lock()
            .expect("coupled module cache");
        if let Some(module) = slot.as_ref() {
            return Ok(Program::Device(module.clone()));
        }
        let runtime = Backend::dispatcher().runtime();
        let text = source(TargetConfig {
            target: Backend::TARGET,
            precision,
        });
        let binary = runtime.compile(&text, "coupled_rk3")?;
        let owner = runtime.load_binary(&binary)?;
        let functions = (0..CALLS.len())
            .map(|ii| runtime.get_kernel(&owner, &format!("coupled_{ii}")))
            .collect::<Result<Vec<_>>>()?;
        let module = Arc::new(Module {
            _owner: owner,
            functions,
        });
        *slot = Some(module.clone());
        Ok(Program::Device(module))
    }

    impl Module {
        pub(super) fn run(&self, mut frame: Frame, mut lanes: u32, pass: Pass) -> Result<()> {
            let runtime = Backend::dispatcher().runtime();
            let kernel = &self.functions[pass as usize];
            let mut args = [(&raw mut frame).cast(), (&raw mut lanes).cast()];
            // the driver copies the two by-value arguments during launch.
            // the plan and borrowed stage store own all referenced blocks.
            // safety: the packed arguments match the compiled entry point in order, width and
            // alignment. the owning buffers remain live until the stream completes.
            unsafe {
                runtime.launch(kernel, LaunchConfig::for_1d(lanes, 64), &mut args)?;
            }
            GPU_LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }
}
