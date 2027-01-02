// =============================================================================
// runtime.rs
//
// generic GPU kernel dispatch: compile/load, cache, launch.
//
// the GpuRuntime trait is the single abstraction that backends implement.
// KernelDispatcher<R> wraps a runtime with a thread-safe kernel cache.
// CUDA and HIP share the launch and cache policy through DeviceSpace.
//
// usage (internal — hidden from users):
//   let kernel = dispatcher.jit_kernel_keyed(source, cache_key, entry_name);
//   dispatcher.runtime().launch(&kernel, config, args);
// =============================================================================

use crate::config::LaunchConfig;
use std::collections::HashMap;
use std::sync::Mutex;

// =============================================================================
// the trait
// =============================================================================

/// backend-specific GPU runtime. one impl per target (CUDA, HIP, Metal).
/// all methods are stateless — the runtime itself carries no mutable state.
/// caching lives in KernelDispatcher; the runtime holds none.
pub trait GpuRuntime: 'static + Send + Sync {
    type Module: Send + Sync;
    type Kernel: Send + Sync + Copy;

    /// compile kernel source to a loadable binary (PTX, hsaco) with the backend's
    /// own in-process runtime compiler — NVRTC for CUDA, hiprtc for HIP — compiling
    /// entirely in-process. default: the backend has no in-process compiler, so
    /// source dispatch is unsupported (override to enable JIT).
    fn compile(&self, source: &str, name: &str) -> crate::Result<Vec<u8>> {
        let _ = (source, name);
        Err(crate::XpuError {
            operation: "GpuRuntime::compile",
            code: -1,
            detail: "this backend has no runtime compiler (override GpuRuntime::compile)".into(),
        })
    }

    /// load a pre-compiled binary (PTX, hsaco, metallib) into a module.
    fn load_binary(&self, binary: &[u8]) -> crate::Result<Self::Module>;

    /// extract a named kernel entry point from a loaded module.
    fn get_kernel(&self, module: &Self::Module, name: &str) -> crate::Result<Self::Kernel>;

    /// launch a kernel with a raw arg array.
    /// safety: arg pointers must match the kernel signature exactly.
    unsafe fn launch(
        &self,
        kernel: &Self::Kernel,
        config: LaunchConfig,
        args: &mut [*mut std::ffi::c_void],
    ) -> crate::Result<()>;
}

// =============================================================================
// the cache + dispatcher
// =============================================================================

/// thread-safe kernel cache + dispatch for a single GPU backend.
/// one static instance per backend (e.g., CUDA_DISPATCHER, HIP_DISPATCHER).
pub struct KernelDispatcher<R: GpuRuntime> {
    runtime: R,
    cache: Mutex<HashMap<String, (R::Module, R::Kernel)>>,
}

impl<R: GpuRuntime> KernelDispatcher<R> {
    pub fn new(runtime: R) -> Self {
        KernelDispatcher {
            runtime,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// get the kernel handle for `source`, compiling via the runtime's own JIT
    /// (NVRTC) and caching the module per kernel_name — for callers that build a
    /// non-standard arg array (e.g., interleaved int/float scalar params) and launch
    /// via `runtime()` themselves. no caller-supplied compile closure.
    pub fn jit_kernel(&self, source: &str, kernel_name: &str) -> R::Kernel {
        self.jit_kernel_keyed(source, kernel_name, kernel_name)
    }

    /// like `jit_kernel`, but the module cache is keyed by `cache_key` (which may
    /// encode e.g., the precision) while the entry point is resolved by `entry_name`
    /// (the real symbol in the PTX). lets the same kernel name compile at two
    /// precisions in one process, each precision keeping its own cache slot so the
    /// f32 and f64 modules coexist.
    ///
    /// **content-addressed dedup.** the cache is internally keyed by
    /// `(cache_key, hash(source))` — so two distinct sources with the same
    /// `cache_key` get distinct cache slots. user-supplied `cache_key`s are
    /// diagnostic labels; correctness is enforced by hashing the source. this
    /// discipline is what stops two callers passing the same `cache_key` with
    /// different source strings from silently launching the first caller's
    /// cached PTX — a content-vs-name footgun. the source hash closes it.
    pub fn jit_kernel_keyed(&self, source: &str, cache_key: &str, entry_name: &str) -> R::Kernel {
        let internal_key = compute_internal_cache_key(cache_key, source.as_bytes());

        let mut cache = self.cache.lock().unwrap();
        let entry = cache.entry(internal_key).or_insert_with(|| {
            let binary = self
                .runtime
                .compile(source, entry_name)
                .unwrap_or_else(|e| panic!("JIT compile of '{}' failed: {:?}", entry_name, e));
            let module = self
                .runtime
                .load_binary(&binary)
                .unwrap_or_else(|e| panic!("failed to load JIT module '{}': {:?}", entry_name, e));
            let func = self
                .runtime
                .get_kernel(&module, entry_name)
                .unwrap_or_else(|e| panic!("failed to get kernel '{}': {:?}", entry_name, e));
            (module, func)
        });
        entry.1
    }

    /// expose the runtime for direct launch calls (callers that pack a
    /// non-standard arg array launch via `runtime().launch` themselves).
    pub fn runtime(&self) -> &R {
        &self.runtime
    }
}

/// the content-addressed cache key the dispatcher uses internally for
/// every JIT/binary cache lookup. callers pass a `name` (the entry symbol,
/// or a precision-augmented variant); this fn appends a content hash so
/// two distinct sources / binaries with the same `name` get distinct cache
/// slots.
///
/// **the discipline**: `name` is a diagnostic label; the content hash
/// enforces correctness. callers can pass any `name` they like — the
/// dispatcher's actual cache index includes the source's hash, so name
/// reuse resolves safely to the correct kernel.
///
/// public for testability — `tests/dispatcher_cache.rs` asserts the
/// content-hashing discipline entirely on the host, no GPU needed.
#[doc(hidden)]
pub fn compute_internal_cache_key(name: &str, content: &[u8]) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    content.hash(&mut hasher);
    let h = hasher.finish();
    format!("{name}#{h:016x}")
}

#[cfg(feature = "gpu")]
mod device {
    use super::{GpuRuntime, KernelDispatcher, LaunchConfig};
    use crate::{DeviceSpace, ExecutionSpace, MAX_GPUS};
    use std::sync::LazyLock;

    #[cfg(feature = "cuda")]
    use crate::{cuda::CudaStream as DeviceStream, nvrtc::compile_ptx as compile_source};
    #[cfg(feature = "hip")]
    use crate::{hip::HipStream as DeviceStream, hiprtc::compile_code as compile_source};

    pub struct DeviceRuntime;

    impl GpuRuntime for DeviceRuntime {
        type Module = <DeviceSpace as ExecutionSpace>::Module;
        type Kernel = <DeviceSpace as ExecutionSpace>::Kernel;

        fn compile(&self, source: &str, name: &str) -> crate::Result<Vec<u8>> {
            compile_source(source, name)
        }

        fn load_binary(&self, binary: &[u8]) -> crate::Result<Self::Module> {
            DeviceSpace::load_module(binary)
        }

        fn get_kernel(&self, module: &Self::Module, name: &str) -> crate::Result<Self::Kernel> {
            DeviceSpace::get_function(module, name)
        }

        // safety: the caller must match the device kernel ABI and keep pointed-to storage live on
        // the selected device through completion.
        unsafe fn launch(
            &self,
            kernel: &Self::Kernel,
            config: LaunchConfig,
            args: &mut [*mut std::ffi::c_void],
        ) -> crate::Result<()> {
            // the runtime owns the default stream for the selected device.
            // safety: the runtime forwards the caller's validated arguments unchanged on the
            // selected device's default stream.
            unsafe { DeviceSpace::launch(&DeviceStream::null(), kernel, config, args) }
        }
    }

    /// each logical device caches modules in the context that loaded them.
    pub fn current_dispatcher() -> &'static KernelDispatcher<DeviceRuntime> {
        static DISPATCHERS: [LazyLock<KernelDispatcher<DeviceRuntime>>; MAX_GPUS] =
            [const { LazyLock::new(|| KernelDispatcher::new(DeviceRuntime)) }; MAX_GPUS];
        LazyLock::force(crate::device_scope::current_slot(&DISPATCHERS))
    }
}

#[cfg(feature = "gpu")]
pub use device::{DeviceRuntime, current_dispatcher};

#[cfg(feature = "cuda")]
pub mod cuda_runtime {
    pub use super::{DeviceRuntime as CudaRuntime, current_dispatcher};
}

#[cfg(feature = "hip")]
pub mod hip_runtime {
    pub use super::{DeviceRuntime as HipRuntime, current_dispatcher};
}
