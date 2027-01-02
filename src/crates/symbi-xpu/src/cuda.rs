// =============================================================================
// cuda.rs
//
// CUDA execution space and unified memory space. raw driver API bindings.
// no external crate dependencies — just extern "C" to libcuda.so.
//
// binds only the required subset:
//   cuInit, cuDeviceGet, cuCtxCreate, cuCtxGetCurrent,
//   cuStreamCreate, cuStreamDestroy, cuStreamSynchronize, cuStreamQuery,
//   cuEventCreate, cuEventDestroy, cuEventRecord, cuEventQuery,
//   cuEventSynchronize, cuStreamWaitEvent,
//   cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel,
//   cuMemAllocManaged, cuMemFree, cuMemsetD8
//
// link: -lcuda (set in Cargo.toml build script or link attribute)
// =============================================================================

#![allow(non_camel_case_types)]

use crate::config::LaunchConfig;
use crate::error::{self, XpuError};
use crate::memory::{MemorySpace, MemoryStorage};
use crate::space::ExecutionSpace;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

// =============================================================================
// raw CUDA driver API types
// =============================================================================

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUstream = *mut c_void;
type CUevent = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_MEM_ATTACH_GLOBAL: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
// re-enabling already-enabled peer access counts as success.
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;

// =============================================================================
// raw CUDA driver API bindings
// =============================================================================

// safety: the declarations use the CUDA driver C ABI, including versioned symbols and opaque
// handle widths.
unsafe extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    fn cuStreamCreate(stream: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamDestroy_v2(stream: CUstream) -> CUresult;
    fn cuStreamSynchronize(stream: CUstream) -> CUresult;
    fn cuStreamQuery(stream: CUstream) -> CUresult;
    fn cuEventCreate(event: *mut CUevent, flags: c_uint) -> CUresult;
    fn cuEventDestroy_v2(event: CUevent) -> CUresult;
    fn cuEventRecord(event: CUevent, stream: CUstream) -> CUresult;
    fn cuEventQuery(event: CUevent) -> CUresult;
    fn cuEventSynchronize(event: CUevent) -> CUresult;
    fn cuStreamWaitEvent(stream: CUstream, event: CUevent, flags: c_uint) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(
        func: *mut CUfunction,
        module: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem: c_uint,
        stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuMemAllocManaged(dptr: *mut CUdeviceptr, size: usize, flags: c_uint) -> CUresult;
    fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    fn cuMemsetD8_v2(dst: CUdeviceptr, value: u8, n: usize) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    // peer access + cross-device copy. cuMemcpyPeer takes the source and
    // destination contexts, so the logical->physical context mapping composes automatically.
    fn cuMemcpyPeer(
        dst: CUdeviceptr,
        dst_ctx: CUcontext,
        src: CUdeviceptr,
        src_ctx: CUcontext,
        byte_count: usize,
    ) -> CUresult;
    fn cuDeviceCanAccessPeer(can: *mut c_int, dev: CUdevice, peer: CUdevice) -> CUresult;
    fn cuCtxEnablePeerAccess(peer_ctx: CUcontext, flags: c_uint) -> CUresult;
}

// CUdevice_attribute enum values (cuda.h): the sm compute capability of a device.
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// the (major, minor) compute capability of device 0, e.g., (7, 5) for an rtx 2070.
/// NVRTC needs it to pick `--gpu-architecture=compute_<major><minor>` so the PTX it
/// emits matches the GPU the driver will JIT it onto, queried live from the driver
/// for device-agnostic behavior.
pub fn device_compute_capability() -> error::Result<(i32, i32)> {
    ensure_init()?;
    let mut dev: CUdevice = 0;
    // safety: the initialized driver writes a device handle into a local slot for ordinal zero.
    unsafe {
        check(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
    }
    let (mut major, mut minor): (c_int, c_int) = (0, 0);
    // safety: the device lookup succeeded and both attribute outputs are live c_int slots.
    unsafe {
        check(
            cuDeviceGetAttribute(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            ),
            "cuDeviceGetAttribute(major)",
        )?;
        check(
            cuDeviceGetAttribute(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            ),
            "cuDeviceGetAttribute(minor)",
        )?;
    }
    Ok((major, minor))
}

/// **B10 — device info** for the live progress table. queries device 0 (the
/// one symbi launches kernels on) for its name, total vram in bytes, and
/// compute capability. used by `symbi-display::system_info_rows` to populate
/// the System Info table at the top of every run.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub total_memory_bytes: u64,
    pub compute_capability: (i32, i32),
    pub device_count: i32,
}

pub fn device_info() -> error::Result<DeviceInfo> {
    ensure_init()?;
    let mut count: c_int = 0;
    // safety: the initialized driver writes the device count to a local c_int slot.
    unsafe {
        check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")?;
    }
    let mut dev: CUdevice = 0;
    // safety: the initialized driver receives a writable device slot for ordinal zero.
    unsafe {
        check(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
    }
    let mut name_buf = [0_i8; 256];
    // safety: the device name buffer stays writable for its exact byte capacity through the call.
    unsafe {
        check(
            cuDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev),
            "cuDeviceGetName",
        )?;
    }
    let name_bytes: Vec<u8> = name_buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    let name = String::from_utf8_lossy(&name_bytes).into_owned();
    let mut total_bytes: usize = 0;
    // safety: the runtime writes the selected device memory size to a local size_t slot.
    unsafe {
        check(
            cuDeviceTotalMem_v2(&mut total_bytes, dev),
            "cuDeviceTotalMem_v2",
        )?;
    }
    let (major, minor) = device_compute_capability()?;
    Ok(DeviceInfo {
        name,
        total_memory_bytes: total_bytes as u64,
        compute_capability: (major, minor),
        device_count: count,
    })
}

/// block until all outstanding work on the current CUDA context finishes.
/// panics on driver error, the only recovery available to dispatch code at this point.
pub fn ctx_sync() {
    // safety: the calling thread has selected the context whose outstanding work is being joined.
    let res = unsafe { cuCtxSynchronize() };
    if res != CUDA_SUCCESS {
        panic!("cuCtxSynchronize failed: error {}", res);
    }
}

fn check(res: CUresult, op: &'static str) -> error::Result<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(XpuError::new(op, res))
    }
}

// =============================================================================
// CUDA initialization: a per-device context registry
// =============================================================================

// safety: the context functions use the CUDA driver ABI and pointer-sized context handles.
unsafe extern "C" {
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
}

#[derive(Clone, Copy)]
struct SyncCtx(CUcontext);
// safety: the retained primary context remains valid across threads and each user binds it to its
// thread.
unsafe impl Send for SyncCtx {}
// safety: the shared primary handle is immutable and the driver maintains current-context state
// per thread.
unsafe impl Sync for SyncCtx {}

pub use crate::device_scope::{MAX_GPUS, current_device, with_device};
use crate::device_scope::physical_device;

// one lazily-created context per device ordinal. cuda modules and allocations are bound to
// the context they were made in, so each device gets its own (and its own dispatcher, see
// runtime.rs).
static CUDA_CTX: [OnceLock<SyncCtx>; MAX_GPUS] = [const { OnceLock::new() }; MAX_GPUS];

/// the pci address (domain:bus:device.function) of the gpu current on this thread: the physical
/// identity of a device, which a per-process visibility mask renumbers to logical 0
pub fn pci_bus_id() -> error::Result<String> {
    ensure_init()?;
    let count = device_count()?;
    let mut dev: CUdevice = 0;
    let mut buf = [0 as c_char; 64];
    // safety: the device query receives an initialized ordinal and the actual capacity of the
    // writable PCI text buffer.
    unsafe {
        check(cuDeviceGet(&mut dev, physical_device(current_device(), count)), "cuDeviceGet")?;
        check(cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as c_int, dev), "cuDeviceGetPCIBusId")?;
    }
    Ok(c_text(&buf))
}

/// the nul-terminated text a device query wrote into `buf`
fn c_text(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// number of cuda devices visible to the process.
pub fn device_count() -> error::Result<i32> {
    let mut count: c_int = 0;
    // safety: the driver initialization takes zero flags and the count query receives a writable
    // integer.
    unsafe {
        check(cuInit(0), "cuInit")?;
        check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")?;
    }
    Ok(count)
}

/// get-or-create device `ord`'s context, leaving this thread's current device unchanged.
/// peer ops need a handle to another device's context (for cuMemcpyPeer /
/// cuCtxEnablePeerAccess) while the current device stays put, so the context creation is
/// split from the rebind.
fn device_ctx(ord: i32) -> CUcontext {
    assert!(
        (ord as usize) < MAX_GPUS,
        "device ordinal {ord} exceeds MAX_GPUS"
    );
    CUDA_CTX[ord as usize]
        .get_or_init(|| {
            // safety: the checked ordinal indexes one context slot. OnceLock serializes
            // primary-context retention for that slot.
            unsafe {
                // these panics are acceptable — init happens once per device at startup.
                check(cuInit(0), "cuInit").expect("cuInit failed");
                let mut ctx: CUcontext = std::ptr::null_mut();
                if ord == 0 {
                    // preserve the embed-friendly reuse of an already-current context.
                    let _ = cuCtxGetCurrent(&mut ctx);
                }
                if ctx.is_null() {
                    // logical ordinals round-robin onto the physical devices: identity when
                    // there are at least as many gpus as logical ids (the production case),
                    // and wrapping otherwise -- so N logical devices run as N distinct contexts
                    // on a single card, validating the multi-device path on one gpu alone.
                    let mut count: c_int = 0;
                    check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")
                        .expect("cuDeviceGetCount failed");
                    let physical = physical_device(ord, count);
                    let mut dev: CUdevice = 0;
                    check(cuDeviceGet(&mut dev, physical), "cuDeviceGet")
                        .expect("cuDeviceGet failed");
                    check(cuCtxCreate_v2(&mut ctx, 0, dev), "cuCtxCreate")
                        .expect("cuCtxCreate failed");
                }
                SyncCtx(ctx)
            }
        })
        .0
}

/// ensure device `ord`'s context exists and is current on this thread; returns it.
fn ensure_init_device(ord: i32) -> error::Result<CUcontext> {
    let ctx = device_ctx(ord);
    // safety: the selected primary context is retained for the process lifetime.
    unsafe { check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")? };
    Ok(ctx)
}

/// ensure CUDA is initialized and the current device's context is current on this thread.
/// the single-device path (current device defaults to 0) is behaviorally unchanged.
fn ensure_init() -> error::Result<()> {
    ensure_init_device(current_device()).map(|_| ())
}

/// make logical device `ord`'s context current on this thread
pub(crate) fn select_device(ord: i32) -> Result<(), String> {
    ensure_init_device(ord).map(|_| ()).map_err(|e| format!("cuCtxSetCurrent: {e:?}"))
}

// =============================================================================
// peer access: direct device-to-device halo copy. the peer
// `HaloTransport` gathers a strip on the source device, moves the contiguous buffer to the
// destination device with `memcpy_peer`, then scatters there. these paths exercise only on a
// real multi-gpu node, where a device has another device to peer with; a single gpu has none.
// =============================================================================

/// can device `ord` directly read memory resident on device `peer`? false when the link is
/// absent (the caller then falls back to a staged copy through host/managed memory). logical
/// ordinals map onto physical devices the same way contexts do (modulo the device count).
pub fn can_access_peer(ord: i32, peer: i32) -> error::Result<bool> {
    let mut count: c_int = 0;
    // safety: initialization uses reserved flags set to zero and the device count output is a
    // local integer.
    unsafe {
        check(cuInit(0), "cuInit")?;
        check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")?;
    }
    if count <= 0 {
        return Ok(false);
    }
    let (mut a, mut b): (CUdevice, CUdevice) = (0, 0);
    let mut flag: c_int = 0;
    // safety: the device handles come from checked driver lookups and the access flag is a
    // writable integer.
    unsafe {
        check(cuDeviceGet(&mut a, physical_device(ord, count)), "cuDeviceGet")?;
        check(cuDeviceGet(&mut b, physical_device(peer, count)), "cuDeviceGet")?;
        check(
            cuDeviceCanAccessPeer(&mut flag, a, b),
            "cuDeviceCanAccessPeer",
        )?;
    }
    Ok(flag != 0)
}

/// enable direct peer access from device `ord` to memory on device `peer`. directional: call
/// both ways for a bidirectional halo exchange. idempotent -- "already enabled" is treated as
/// success, so it is safe to call once per neighbor pair at setup.
pub fn enable_peer_access(ord: i32, peer: i32) -> error::Result<()> {
    let peer_ctx = device_ctx(peer);
    with_device(ord, || {
        // safety: the peer primary context remains retained and the current context owns the
        // access grant.
        let res = unsafe { cuCtxEnablePeerAccess(peer_ctx, 0) };
        if res == CUDA_SUCCESS || res == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            Ok(())
        } else {
            Err(XpuError::new("cuCtxEnablePeerAccess", res))
        }
    })
}

/// copy `bytes` from `src` (resident on `src_ord`) to `dst` (resident on `dst_ord`),
/// synchronously, over the peer link. takes the two device contexts, so it honors the same
/// logical->physical mapping as every other binding. this is the one new primitive in the
/// multi-gpu transport -- the gather/scatter halves are already proven by `StagedCopy`.
///
/// # Safety
/// each address must span `bytes` on its named device until the call returns.
/// the caller completes source writes first and owns the disjoint destination.
pub unsafe fn memcpy_peer(
    dst: u64,
    dst_ord: i32,
    src: u64,
    src_ord: i32,
    bytes: usize,
) -> error::Result<()> {
    let dst_ctx = device_ctx(dst_ord);
    let src_ctx = device_ctx(src_ord);
    // safety: the caller must supply live destination and source spans of the stated length on the
    // specified devices, ordered after prior writes.
    unsafe {
        check(
            cuMemcpyPeer(
                dst as CUdeviceptr,
                dst_ctx,
                src as CUdeviceptr,
                src_ctx,
                bytes,
            ),
            "cuMemcpyPeer",
        )
    }
}

// =============================================================================
// handle wrappers (Send-safe)
// =============================================================================

/// CUDA stream handle.
pub struct CudaStream(CUstream);
// safety: the move transfers ownership of the opaque stream. operations run with its owning device
// selected.
unsafe impl Send for CudaStream {}

impl CudaStream {
    /// the default (null) CUDA stream. synchronous with the context.
    /// used by kernel macro dispatch when no explicit stream is available.
    pub fn null() -> Self {
        CudaStream(std::ptr::null_mut())
    }
}

/// CUDA event handle.
pub struct CudaEvent(CUevent);
// safety: the move transfers the opaque event handle and its single destruction obligation.
unsafe impl Send for CudaEvent {}

/// CUDA module handle.
pub struct CudaModule(CUmodule);
// safety: the compiled module handle is context-owned and its lifetime covers every function
// lookup.
unsafe impl Send for CudaModule {}
// safety: the runtime permits concurrent lookups on the immutable loaded module.
unsafe impl Sync for CudaModule {}

/// CUDA kernel handle. Copy because it's just a function pointer.
#[derive(Clone, Copy, Debug)]
pub struct CudaKernel(CUfunction);
// safety: the function handle refers to code retained by its owning module in the device context.
unsafe impl Send for CudaKernel {}
// safety: concurrent submissions use immutable code and supply independent launch arguments.
unsafe impl Sync for CudaKernel {}

// =============================================================================
// CudaSpace: ExecutionSpace implementation
// =============================================================================

pub struct CudaSpace;

impl ExecutionSpace for CudaSpace {
    type Stream = CudaStream;
    type Event = CudaEvent;
    type Module = CudaModule;
    type Kernel = CudaKernel;

    const IS_HOST: bool = false;
    const IS_DEVICE: bool = true;
    const SUPPORTS_ASYNC: bool = true;

    fn create_stream(_device_id: i64) -> error::Result<CudaStream> {
        ensure_init()?;
        let mut stream: CUstream = std::ptr::null_mut();
        // safety: the initialized runtime writes a stream handle into local storage for the
        // selected device.
        unsafe {
            check(
                cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;
        }
        Ok(CudaStream(stream))
    }

    fn destroy_stream(stream: &mut CudaStream) {
        if !stream.0.is_null() {
            // safety: the stream owner releases its live handle exactly once after the final
            // submission.
            unsafe {
                let _ = cuStreamDestroy_v2(stream.0);
            }
            stream.0 = std::ptr::null_mut();
        }
    }

    fn sync_stream(stream: &CudaStream) -> error::Result<()> {
        // safety: the stream borrow keeps the handle live through synchronization on its owning
        // device.
        unsafe { check(cuStreamSynchronize(stream.0), "cuStreamSynchronize") }
    }

    fn stream_ready(stream: &CudaStream) -> error::Result<bool> {
        // safety: the stream remains live in the selected context through the nonblocking status
        // query.
        let res = unsafe { cuStreamQuery(stream.0) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == 600 {
            Ok(false)
        }
        // CUDA_ERROR_NOT_READY
        else {
            Err(XpuError::new("cuStreamQuery", res))
        }
    }

    fn create_event() -> error::Result<CudaEvent> {
        let mut event: CUevent = std::ptr::null_mut();
        // safety: the runtime writes the newly created event handle into a local output slot.
        unsafe {
            check(
                cuEventCreate(&mut event, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate",
            )?;
        }
        Ok(CudaEvent(event))
    }

    fn destroy_event(event: CudaEvent) {
        if !event.0.is_null() {
            // safety: the event owner releases the handle once after the final use.
            unsafe {
                let _ = cuEventDestroy_v2(event.0);
            }
        }
    }

    fn record_event(event: &CudaEvent, stream: &CudaStream) -> error::Result<()> {
        // safety: the event and stream handles remain live during submission on their assigned
        // device.
        unsafe { check(cuEventRecord(event.0, stream.0), "cuEventRecord") }
    }

    fn event_ready(event: &CudaEvent) -> error::Result<bool> {
        // safety: the event borrow keeps the handle live through the status query.
        let res = unsafe { cuEventQuery(event.0) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == 600 {
            Ok(false)
        }
        // CUDA_ERROR_NOT_READY
        else {
            Err(XpuError::new("cuEventQuery", res))
        }
    }

    fn sync_event(event: &CudaEvent) -> error::Result<()> {
        // safety: the recorded event remains live through the blocking wait.
        unsafe { check(cuEventSynchronize(event.0), "cuEventSynchronize") }
    }

    fn stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> error::Result<()> {
        // safety: both the waiting stream and the recorded event are live for this submission.
        unsafe { check(cuStreamWaitEvent(stream.0, event.0, 0), "cuStreamWaitEvent") }
    }

    fn load_module(bytes: &[u8]) -> error::Result<CudaModule> {
        ensure_init()?;
        let mut handle: CUmodule = std::ptr::null_mut();
        let ptx = if bytes.last() == Some(&0) {
            bytes.to_vec()
        } else {
            let mut v = bytes.to_vec();
            v.push(0);
            v
        };
        // safety: the compiled image remains live through module loading and the runtime writes
        // the handle into local storage.
        unsafe {
            check(
                cuModuleLoadData(&mut handle, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
        }
        Ok(CudaModule(handle))
    }

    fn get_function(module: &CudaModule, name: &str) -> error::Result<CudaKernel> {
        let name_c = CString::new(name).map_err(|_| XpuError {
            operation: "get_function",
            code: -1,
            detail: "invalid kernel name".into(),
        })?;
        let mut handle: CUfunction = std::ptr::null_mut();
        // safety: the loaded module outlives the returned function handle and the entry name is a
        // live NUL-terminated string.
        unsafe {
            check(
                cuModuleGetFunction(&mut handle, module.0, name_c.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        Ok(CudaKernel(handle))
    }

    // safety: the caller must bind the kernel's complete ABI, select its device and retain every
    // referenced allocation through completion.
    unsafe fn launch(
        stream: &CudaStream,
        kernel: &CudaKernel,
        config: LaunchConfig,
        args: &mut [*mut c_void],
    ) -> error::Result<()> {
        // safety: the caller supplies the kernel's argument slots and launch dimensions. the
        // driver reads the argument array synchronously and retains the bound device addresses.
        let res = unsafe {
            cuLaunchKernel(
                kernel.0,
                config.grid[0],
                config.grid[1],
                config.grid[2],
                config.block[0],
                config.block[1],
                config.block[2],
                config.shared_mem_bytes,
                stream.0,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        check(res, "cuLaunchKernel")
    }
}

// =============================================================================
// UnifiedMemory: MemorySpace implementation
// =============================================================================

/// CUDA unified (managed) memory. accessible from both host and device.
pub struct UnifiedMemory;

// safety: CUDA managed allocations are zeroed on creation and support host reads after synchronization.
unsafe impl MemoryStorage for UnifiedMemory {
    type HostAccess = UnifiedMemory;
    const IS_HOST_ACCESSIBLE: bool = true;
    const IS_HOST_RESIDENT: bool = true;
    const IS_DEVICE_ACCESSIBLE: bool = true;
    const IS_UNIFIED: bool = true;
    const PREFERRED_ALIGNMENT: usize = 256;

    fn allocate(bytes: usize) -> error::Result<*mut u8> {
        ensure_init()?;
        let mut dptr: CUdeviceptr = 0;
        // safety: the allocator writes the requested managed allocation address into a local
        // output slot.
        unsafe {
            check(
                cuMemAllocManaged(&mut dptr, bytes, CU_MEM_ATTACH_GLOBAL),
                "cuMemAllocManaged",
            )?;
            check(cuMemsetD8_v2(dptr, 0, bytes), "cuMemsetD8")?;
        }
        Ok(dptr as *mut u8)
    }

    // safety: the owner returns the original pointer and layout once after the final use.
    unsafe fn deallocate(ptr: *mut u8, _bytes: usize) {
        // safety: the allocation owner returns this managed pointer once after the final device
        // and host use.
        unsafe {
            let _ = cuMemFree_v2(ptr as CUdeviceptr);
        }
    }

    // managed memory: drain the context, then the host reads or writes the pages directly
    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_to_host(dst: *mut u8, src: *const u8, bytes: usize) -> error::Result<()> {
        ctx_sync();
        // safety: the copy contract supplies disjoint live ranges of the requested length and
        // exclusive access to the destination.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        Ok(())
    }

    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_from_host(dst: *mut u8, src: *const u8, bytes: usize) -> error::Result<()> {
        ctx_sync();
        // safety: the copy contract supplies disjoint live ranges of the requested length and
        // exclusive access to the destination.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        Ok(())
    }
}

// safety: CUDA managed allocations are zeroed on creation and support host reads after synchronization.
unsafe impl MemorySpace for UnifiedMemory {}
