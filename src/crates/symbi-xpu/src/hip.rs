// =============================================================================
// hip.rs
//
// amd HIP/ROCm execution space and managed memory space. raw driver API bindings,
// no external crate dependencies -- just extern "C" to libamdhip64.so.
//
// the sibling of cuda.rs. the key difference: HIP has no context
// api -- a device is bound per-thread with `hipSetDevice(ord)` and the primary
// context is implicit, so a per-thread device slot stands in for cuda's context
// registry; `with_device` here is just save / set / restore, and the per-device
// dispatcher registry keys on the ordinal exactly as the cuda path does. peer copy
// takes device ordinals.
//
// link: -lamdhip64 (set in build.rs under the hip feature).
// =============================================================================

#![allow(non_camel_case_types)]

use crate::config::LaunchConfig;
use crate::error::{self, XpuError};
use crate::memory::{MemorySpace, MemoryStorage};
use crate::space::ExecutionSpace;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

// =============================================================================
// raw HIP driver API types
// =============================================================================

type hipError_t = c_int;
type hipDevice_t = c_int;
type hipStream_t = *mut c_void;
type hipEvent_t = *mut c_void;
type hipModule_t = *mut c_void;
type hipFunction_t = *mut c_void;
type hipDeviceptr_t = *mut c_void;

const HIP_SUCCESS: hipError_t = 0;
const HIP_ERROR_NOT_READY: hipError_t = 600;
// re-enabling already-enabled peer access counts as success. value mirrors
// the cuda numbering; verify against hip_runtime_api.h on the cluster if peer-enable misreports
// (it is best-effort -- hipMemcpyPeer works regardless, so a wrong code here still leaves
// correctness intact).
const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: hipError_t = 704;
const HIP_MEM_ATTACH_GLOBAL: c_uint = 1;
const HIP_EVENT_DISABLE_TIMING: c_uint = 2;
const HIP_STREAM_NON_BLOCKING: c_uint = 1;

// =============================================================================
// raw HIP driver API bindings
// =============================================================================

// safety: the declarations follow the HIP C ABI with opaque handles and C-compatible sizes.
unsafe extern "C" {
    fn hipInit(flags: c_uint) -> hipError_t;
    fn hipGetDeviceCount(count: *mut c_int) -> hipError_t;
    fn hipSetDevice(device: c_int) -> hipError_t;
    fn hipDeviceSynchronize() -> hipError_t;
    fn hipStreamCreateWithFlags(stream: *mut hipStream_t, flags: c_uint) -> hipError_t;
    fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;
    fn hipStreamQuery(stream: hipStream_t) -> hipError_t;
    fn hipEventCreateWithFlags(event: *mut hipEvent_t, flags: c_uint) -> hipError_t;
    fn hipEventDestroy(event: hipEvent_t) -> hipError_t;
    fn hipEventRecord(event: hipEvent_t, stream: hipStream_t) -> hipError_t;
    fn hipEventQuery(event: hipEvent_t) -> hipError_t;
    fn hipEventSynchronize(event: hipEvent_t) -> hipError_t;
    fn hipStreamWaitEvent(stream: hipStream_t, event: hipEvent_t, flags: c_uint) -> hipError_t;
    fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    fn hipModuleGetFunction(
        func: *mut hipFunction_t,
        module: hipModule_t,
        name: *const c_char,
    ) -> hipError_t;
    fn hipModuleLaunchKernel(
        f: hipFunction_t,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem: c_uint,
        stream: hipStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> hipError_t;
    fn hipMallocManaged(dptr: *mut *mut c_void, size: usize, flags: c_uint) -> hipError_t;
    fn hipMalloc(dptr: *mut *mut c_void, size: usize) -> hipError_t;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int) -> hipError_t;
    fn hipFree(ptr: *mut c_void) -> hipError_t;
    fn hipMemsetD8(dst: hipDeviceptr_t, value: u8, count: usize) -> hipError_t;
    fn hipDeviceGetName(name: *mut c_char, len: c_int, dev: hipDevice_t) -> hipError_t;
    fn hipDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: c_int, device: c_int) -> hipError_t;
    fn hipDeviceTotalMem(bytes: *mut usize, dev: hipDevice_t) -> hipError_t;
    // peer access + cross-device copy. hipMemcpyPeer takes device
    // ordinals, simpler than the cuda context-based form.
    fn hipMemcpyPeer(
        dst: *mut c_void,
        dst_device: c_int,
        src: *const c_void,
        src_device: c_int,
        byte_count: usize,
    ) -> hipError_t;
    fn hipDeviceCanAccessPeer(can: *mut c_int, dev: hipDevice_t, peer: hipDevice_t) -> hipError_t;
    fn hipDeviceEnablePeerAccess(peer_device: c_int, flags: c_uint) -> hipError_t;
}

fn check(res: hipError_t, op: &'static str) -> error::Result<()> {
    if res == HIP_SUCCESS {
        Ok(())
    } else {
        Err(XpuError::new(op, res))
    }
}

// =============================================================================
// device binding: hipSetDevice (no context api)
// =============================================================================

pub use crate::device_scope::{MAX_GPUS, current_device, with_device};
use crate::device_scope::physical_device;

static HIP_INIT: OnceLock<()> = OnceLock::new();
static DEVICE_COUNT: OnceLock<i32> = OnceLock::new();

fn ensure_hip_init() {
    // safety: OnceLock serializes the runtime initialization with its reserved flags set to zero.
    HIP_INIT.get_or_init(|| unsafe {
        check(hipInit(0), "hipInit").expect("hipInit failed");
    });
}

fn cached_device_count() -> i32 {
    *DEVICE_COUNT.get_or_init(|| {
        ensure_hip_init();
        let mut count: c_int = 0;
        // safety: the device-count output points to a live c_int initialized before the call.
        unsafe {
            let _ = hipGetDeviceCount(&mut count);
        }
        count
    })
}

/// logical ordinals round-robin onto the physical devices: identity when there are at least as
/// many gpus as logical ids (the production case), wrapping otherwise. unlike cuda, folding two
/// logical ids onto one card shares the primary context (no per-context module table), so the
/// local "n logical devices on one card" trick leaves hip's context binding untested locally --
/// but hip is cluster-validated anyway, where the mapping is identity.
fn physical(ord: i32) -> i32 {
    let count = cached_device_count();
    physical_device(ord, count)
}

/// the pci address (domain:bus:device.function) of the gpu current on this thread: the physical
/// identity of a device, which a per-process visibility mask renumbers to logical 0
pub fn pci_bus_id() -> error::Result<String> {
    ensure_init()?;
    let mut buf = [0 as c_char; 64];
    // safety: the device query receives an initialized ordinal and the actual capacity of the
    // writable PCI text buffer.
    unsafe {
        check(
            hipDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as c_int, physical(current_device())),
            "hipDeviceGetPCIBusId",
        )?;
    }
    Ok(c_text(&buf))
}

/// the nul-terminated text a device query wrote into `buf`
fn c_text(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// number of hip devices visible to the process.
pub fn device_count() -> error::Result<i32> {
    let mut count: c_int = 0;
    // safety: the HIP initialization flags are zero and output storage is local to the query.
    unsafe {
        check(hipInit(0), "hipInit")?;
        check(hipGetDeviceCount(&mut count), "hipGetDeviceCount")?;
    }
    Ok(count)
}

/// ensure hip is initialized and device `ord` (mapped to a physical device) is current.
fn ensure_init_device(ord: i32) -> error::Result<()> {
    assert!(
        (ord as usize) < MAX_GPUS,
        "device ordinal {ord} exceeds MAX_GPUS"
    );
    ensure_hip_init();
    // safety: the runtime resolves the selected ordinal on the calling thread.
    unsafe { check(hipSetDevice(physical(ord)), "hipSetDevice") }
}

/// ensure hip is initialized and the current thread's device is bound.
fn ensure_init() -> error::Result<()> {
    ensure_init_device(current_device())
}

/// make logical device `ord` current in the hip runtime
pub(crate) fn select_device(ord: i32) -> Result<(), String> {
    ensure_init_device(ord).map_err(|e| format!("hipSetDevice: {e:?}"))
}

/// block until all outstanding work on the current device finishes. panics on driver error,
/// the only recovery available to dispatch code at this point.
pub fn ctx_sync() {
    // safety: the selected device remains active through synchronization.
    let res = unsafe { hipDeviceSynchronize() };
    if res != HIP_SUCCESS {
        panic!("hipDeviceSynchronize failed: error {res}");
    }
}

// =============================================================================
// peer access: direct device-to-device halo copy. mirrors the cuda
// surface so `decomp::PeerCopy` is backend-agnostic; hip keys on device ordinals.
// =============================================================================

/// can device `ord` directly read memory resident on device `peer`?
pub fn can_access_peer(ord: i32, peer: i32) -> error::Result<bool> {
    ensure_hip_init();
    let mut flag: c_int = 0;
    // safety: the peer query writes a local c_int and receives mapped device ordinals.
    unsafe {
        check(
            hipDeviceCanAccessPeer(&mut flag, physical(ord), physical(peer)),
            "hipDeviceCanAccessPeer",
        )?;
    }
    Ok(flag != 0)
}

/// enable direct peer access from device `ord` to memory on device `peer`. directional;
/// idempotent ("already enabled" is success). hip enables from the current device, so bind
/// `ord` first.
pub fn enable_peer_access(ord: i32, peer: i32) -> error::Result<()> {
    with_device(ord, || {
        // safety: the selected device requests peer access with the reserved flags set to zero.
        let res = unsafe { hipDeviceEnablePeerAccess(physical(peer), 0) };
        if res == HIP_SUCCESS || res == HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            Ok(())
        } else {
            Err(XpuError::new("hipDeviceEnablePeerAccess", res))
        }
    })
}

/// copy `bytes` from `src` (resident on `src_ord`) to `dst` (resident on `dst_ord`),
/// synchronously, over the peer link. the one new primitive in the multi-gpu transport; the
/// gather/scatter halves are shared with `StagedCopy`.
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
    ensure_hip_init();
    // safety: the caller must supply live destination and source spans of the stated length on the
    // specified devices, ordered after prior writes.
    unsafe {
        check(
            hipMemcpyPeer(
                dst as *mut c_void,
                physical(dst_ord),
                src as *const c_void,
                physical(src_ord),
                bytes,
            ),
            "hipMemcpyPeer",
        )
    }
}

// =============================================================================
// device info (cosmetic: the live system-info table). amd has no meaningful (major, minor)
// compute capability; the arch is `gcnArchName`, surfaced via SYMBI_HIP_ARCH at jit time.
// =============================================================================

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub total_memory_bytes: u64,
    pub compute_capability: (i32, i32),
    pub device_count: i32,
}

pub fn device_info() -> error::Result<DeviceInfo> {
    ensure_init()?;
    let count = device_count()?;
    let mut name_buf = [0_i8; 256];
    // safety: the device name buffer stays writable for its exact byte capacity through the call.
    unsafe {
        check(
            hipDeviceGetName(
                name_buf.as_mut_ptr(),
                name_buf.len() as c_int,
                physical(current_device()),
            ),
            "hipDeviceGetName",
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
            hipDeviceTotalMem(&mut total_bytes, physical(current_device())),
            "hipDeviceTotalMem",
        )?;
    }
    Ok(DeviceInfo {
        name,
        total_memory_bytes: total_bytes as u64,
        // amd arch is `gcnArchName`, a string, so the numeric field reports (0, 0); rely on
        // SYMBI_HIP_ARCH.
        compute_capability: (0, 0),
        device_count: count,
    })
}

// =============================================================================
// handle wrappers (Send-safe)
// =============================================================================

/// HIP stream handle.
pub struct HipStream(hipStream_t);
// safety: the move transfers ownership of the opaque stream. operations run with its owning device
// selected.
unsafe impl Send for HipStream {}

impl HipStream {
    /// the default (null) HIP stream. synchronous with the device.
    pub fn null() -> Self {
        HipStream(std::ptr::null_mut())
    }
}

/// HIP event handle.
pub struct HipEvent(hipEvent_t);
// safety: the move transfers the opaque event handle and its single destruction obligation.
unsafe impl Send for HipEvent {}

/// HIP module handle.
pub struct HipModule(hipModule_t);
// safety: the compiled module handle is context-owned and its lifetime covers every function
// lookup.
unsafe impl Send for HipModule {}
// safety: the runtime permits concurrent lookups on the immutable loaded module.
unsafe impl Sync for HipModule {}

/// HIP kernel handle. Copy because it's just a function pointer.
#[derive(Clone, Copy, Debug)]
pub struct HipKernel(hipFunction_t);
// safety: the function handle refers to code retained by its owning module in the device context.
unsafe impl Send for HipKernel {}
// safety: concurrent submissions use immutable code and supply independent launch arguments.
unsafe impl Sync for HipKernel {}

// =============================================================================
// HipSpace: ExecutionSpace implementation
// =============================================================================

pub struct HipSpace;

impl ExecutionSpace for HipSpace {
    type Stream = HipStream;
    type Event = HipEvent;
    type Module = HipModule;
    type Kernel = HipKernel;

    const IS_HOST: bool = false;
    const IS_DEVICE: bool = true;
    const SUPPORTS_ASYNC: bool = true;

    fn create_stream(_device_id: i64) -> error::Result<HipStream> {
        ensure_init()?;
        let mut stream: hipStream_t = std::ptr::null_mut();
        // safety: the initialized runtime writes a stream handle into local storage for the
        // selected device.
        unsafe {
            check(
                hipStreamCreateWithFlags(&mut stream, HIP_STREAM_NON_BLOCKING),
                "hipStreamCreateWithFlags",
            )?;
        }
        Ok(HipStream(stream))
    }

    fn destroy_stream(stream: &mut HipStream) {
        if !stream.0.is_null() {
            // safety: the stream owner releases its live handle exactly once after the final
            // submission.
            unsafe {
                let _ = hipStreamDestroy(stream.0);
            }
            stream.0 = std::ptr::null_mut();
        }
    }

    fn sync_stream(stream: &HipStream) -> error::Result<()> {
        // safety: the stream borrow keeps the handle live through synchronization on its owning
        // device.
        unsafe { check(hipStreamSynchronize(stream.0), "hipStreamSynchronize") }
    }

    fn stream_ready(stream: &HipStream) -> error::Result<bool> {
        // safety: the stream remains live in the selected context through the nonblocking status
        // query.
        let res = unsafe { hipStreamQuery(stream.0) };
        if res == HIP_SUCCESS {
            Ok(true)
        } else if res == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(XpuError::new("hipStreamQuery", res))
        }
    }

    fn create_event() -> error::Result<HipEvent> {
        let mut event: hipEvent_t = std::ptr::null_mut();
        // safety: the runtime writes the newly created event handle into a local output slot.
        unsafe {
            check(
                hipEventCreateWithFlags(&mut event, HIP_EVENT_DISABLE_TIMING),
                "hipEventCreateWithFlags",
            )?;
        }
        Ok(HipEvent(event))
    }

    fn destroy_event(event: HipEvent) {
        if !event.0.is_null() {
            // safety: the event owner releases the handle once after the final use.
            unsafe {
                let _ = hipEventDestroy(event.0);
            }
        }
    }

    fn record_event(event: &HipEvent, stream: &HipStream) -> error::Result<()> {
        // safety: the event and stream handles remain live during submission on their assigned
        // device.
        unsafe { check(hipEventRecord(event.0, stream.0), "hipEventRecord") }
    }

    fn event_ready(event: &HipEvent) -> error::Result<bool> {
        // safety: the event borrow keeps the handle live through the status query.
        let res = unsafe { hipEventQuery(event.0) };
        if res == HIP_SUCCESS {
            Ok(true)
        } else if res == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(XpuError::new("hipEventQuery", res))
        }
    }

    fn sync_event(event: &HipEvent) -> error::Result<()> {
        // safety: the recorded event remains live through the blocking wait.
        unsafe { check(hipEventSynchronize(event.0), "hipEventSynchronize") }
    }

    fn stream_wait_event(stream: &HipStream, event: &HipEvent) -> error::Result<()> {
        // safety: both the waiting stream and the recorded event are live for this submission.
        unsafe {
            check(
                hipStreamWaitEvent(stream.0, event.0, 0),
                "hipStreamWaitEvent",
            )
        }
    }

    fn load_module(bytes: &[u8]) -> error::Result<HipModule> {
        ensure_init()?;
        let mut handle: hipModule_t = std::ptr::null_mut();
        // the hiprtc output is a raw binary code object; load the bytes as-is -- no nul
        // terminator required.
        // safety: the compiled image remains live through module loading and the runtime writes
        // the handle into local storage.
        unsafe {
            check(
                hipModuleLoadData(&mut handle, bytes.as_ptr() as *const c_void),
                "hipModuleLoadData",
            )?;
        }
        Ok(HipModule(handle))
    }

    fn get_function(module: &HipModule, name: &str) -> error::Result<HipKernel> {
        let name_c = CString::new(name).map_err(|_| XpuError {
            operation: "get_function",
            code: -1,
            detail: "invalid kernel name".into(),
        })?;
        let mut handle: hipFunction_t = std::ptr::null_mut();
        // safety: the loaded module outlives the returned function handle and the entry name is a
        // live NUL-terminated string.
        unsafe {
            check(
                hipModuleGetFunction(&mut handle, module.0, name_c.as_ptr()),
                "hipModuleGetFunction",
            )?;
        }
        Ok(HipKernel(handle))
    }

    // safety: the caller must bind the kernel's complete ABI, select its device and retain every
    // referenced allocation through completion.
    unsafe fn launch(
        stream: &HipStream,
        kernel: &HipKernel,
        config: LaunchConfig,
        args: &mut [*mut c_void],
    ) -> error::Result<()> {
        // safety: the caller supplies the kernel's argument slots and launch dimensions. the
        // driver reads the argument array synchronously and retains the bound device addresses.
        let res = unsafe {
            hipModuleLaunchKernel(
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
        check(res, "hipModuleLaunchKernel")
    }
}

// =============================================================================
// HipManaged: MemorySpace implementation
// =============================================================================

/// HIP managed (unified) memory. accessible from both host and device. the amd analog of
/// `UnifiedMemory`; the same managed-thrash caveat applies. `HipDeviceLocal` holds storage
/// on the device alone.
pub struct HipManaged;

// safety: HIP managed allocations are zeroed on creation and support host reads after synchronization.
unsafe impl MemoryStorage for HipManaged {
    type HostAccess = HipManaged;
    const IS_HOST_ACCESSIBLE: bool = true;
    const IS_HOST_RESIDENT: bool = true;
    const IS_DEVICE_ACCESSIBLE: bool = true;
    const IS_UNIFIED: bool = true;
    const PREFERRED_ALIGNMENT: usize = 256;

    fn allocate(bytes: usize) -> error::Result<*mut u8> {
        ensure_init()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // safety: the allocator writes the requested managed allocation address into a local
        // output slot.
        unsafe {
            check(
                hipMallocManaged(&mut ptr, bytes, HIP_MEM_ATTACH_GLOBAL),
                "hipMallocManaged",
            )?;
            check(hipMemsetD8(ptr, 0, bytes), "hipMemsetD8")?;
        }
        Ok(ptr as *mut u8)
    }

    // safety: the owner returns the original pointer and layout once after the final use.
    unsafe fn deallocate(ptr: *mut u8, _bytes: usize) {
        // safety: the allocation owner returns this managed pointer once after the final device
        // and host use.
        unsafe {
            let _ = hipFree(ptr as *mut c_void);
        }
    }

    // managed memory: drain the device, then the host reads or writes the pages directly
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

// safety: HIP managed allocations are zeroed on creation and support host reads after synchronization.
unsafe impl MemorySpace for HipManaged {}

// =============================================================================
// HipDeviceLocal: device-local storage
// =============================================================================

/// hip device-local memory (`hipMalloc`): resident on the current device, never migrated, and
/// not dereferenceable by host code (it implements `MemoryStorage` alone). kernels read it in
/// place; the host reaches it through the synchronized `hipMemcpy` transfers below.
pub struct HipDeviceLocal;

/// `hipMemcpyKind`: host to device, device to host
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

// safety: HIP allocates and clears device storage. synchronized copies are the only host access.
unsafe impl MemoryStorage for HipDeviceLocal {
    type HostAccess = crate::memory::NoHostAccess;
    const IS_HOST_ACCESSIBLE: bool = false;
    const IS_HOST_RESIDENT: bool = false;
    const IS_DEVICE_ACCESSIBLE: bool = true;
    const IS_UNIFIED: bool = false;
    const PREFERRED_ALIGNMENT: usize = 256;

    fn allocate(bytes: usize) -> error::Result<*mut u8> {
        ensure_init()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // safety: the backend receives a writable pointer slot for a device allocation of the
        // requested byte count.
        unsafe {
            check(hipMalloc(&mut ptr, bytes), "hipMalloc")?;
            check(hipMemsetD8(ptr, 0, bytes), "hipMemsetD8")?;
            check(hipDeviceSynchronize(), "hipDeviceSynchronize")?;
        }
        Ok(ptr as *mut u8)
    }

    // a kernel launched before the last handle dropped may still read or write the allocation;
    // the queue drains before the free, so the storage outlives every launch that bound it
    // safety: the owner returns the original pointer and layout once after the final use.
    unsafe fn deallocate(ptr: *mut u8, _bytes: usize) {
        // safety: the owner waits for device work before returning this live allocation to its
        // allocator exactly once.
        unsafe {
            let _ = hipDeviceSynchronize();
            let _ = hipFree(ptr as *mut c_void);
        }
    }

    // the queue drains first, so the copy reads what every launched kernel wrote; hipMemcpy to
    // pageable host memory returns once the bytes have landed
    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_to_host(dst: *mut u8, src: *const u8, bytes: usize) -> error::Result<()> {
        // safety: the caller supplies disjoint live spans. synchronization completes device writes
        // before copying to host storage.
        unsafe {
            check(hipDeviceSynchronize(), "hipDeviceSynchronize")?;
            check(
                hipMemcpy(dst as *mut c_void, src as *const c_void, bytes, HIP_MEMCPY_DEVICE_TO_HOST),
                "hipMemcpy device to host",
            )
        }
    }

    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_from_host(dst: *mut u8, src: *const u8, bytes: usize) -> error::Result<()> {
        // safety: the caller supplies disjoint live spans. synchronization finishes previous uses
        // before overwriting device storage.
        unsafe {
            check(hipDeviceSynchronize(), "hipDeviceSynchronize")?;
            check(
                hipMemcpy(dst as *mut c_void, src as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE),
                "hipMemcpy host to device",
            )?;
            check(hipDeviceSynchronize(), "hipDeviceSynchronize")
        }
    }
}
