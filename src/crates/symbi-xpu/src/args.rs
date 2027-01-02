// =============================================================================
// args.rs
//
// kernel argument builder. type-safe construction of the void** arg array
// that cuLaunchKernel / hipModuleLaunchKernel expect.
//
// implementation: a single flat byte arena holding every pushed
// arg. push appends the value's bytes (properly aligned for `T`) and
// records the byte offset; `as_mut_slice` rebuilds the void* pointer table by
// offsetting the arena's base pointer. on reuse (`clear`) the arena retains
// capacity — after the first launch hits steady-state size, subsequent launches
// pay zero allocations.
//
// safety: cuLaunchKernel reads the pointed-to bytes synchronously (the driver
// copies them out before returning), so the arena's contents only need to stay
// stable through the launch call. a push after `as_mut_slice` invalidates the
// pointers already handed out (it could realloc the arena), so any push
// following `as_mut_slice` requires a fresh call to it before the next launch.
//
// usage:
//   let mut args = KernelArgs::new();
//   args.push(&device_ptr);
//   args.push(&grid_size);
//   args.push(&gamma);
//   unsafe { E::launch(&ctx, &kernel, config, args.as_mut_slice()); }
//   args.clear();   // ready for the next launch — capacity retained
// =============================================================================

use std::mem::MaybeUninit;

// field argument passed by value to the generated CUDA and HIP kernels.
// the offsets match the renderer's __symbi_View declaration on both targets.
#[cfg(any(test, feature = "gpu"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceView {
    data: *const std::ffi::c_void,
    lo: [i32; 4],
    strides: [i32; 4],
    extent: [i32; 4],
}

#[cfg(any(test, feature = "gpu"))]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(
        size_of::<DeviceView>() == 56,
        "DeviceView size drifted from 56 bytes"
    );
    assert!(
        offset_of!(DeviceView, data) == 0,
        "DeviceView.data offset drifted"
    );
    assert!(
        offset_of!(DeviceView, lo) == 8,
        "DeviceView.lo offset drifted"
    );
    assert!(
        offset_of!(DeviceView, strides) == 24,
        "DeviceView.strides offset drifted"
    );
    assert!(
        offset_of!(DeviceView, extent) == 40,
        "DeviceView.extent offset drifted"
    );
};

/// type-safe kernel argument builder. one byte arena, one offset table.
pub struct KernelArgs {
    /// concatenated arg bytes, each properly aligned for its `T`.
    storage: Vec<MaybeUninit<u8>>,
    /// logical offset zero in the allocation after aligning the argument table.
    start: usize,
    alignment: usize,
    /// byte offset (into `storage`) for each pushed arg.
    offsets: Vec<usize>,
    /// pointer table built by `as_mut_slice`. cuLaunchKernel takes `void**`.
    ptrs: Vec<*mut std::ffi::c_void>,
}

impl KernelArgs {
    pub fn new() -> Self {
        KernelArgs {
            start: 0,
            alignment: 1,
            storage: Vec::new(),
            offsets: Vec::new(),
            ptrs: Vec::new(),
        }
    }

    /// reserve byte capacity for the arena and slot capacity for the offset /
    /// pointer tables. pre-sizing to the largest plausible arg footprint makes
    /// the entire `push` sequence allocation-free.
    pub fn with_capacity_bytes(bytes: usize, n_args: usize) -> Self {
        KernelArgs {
            start: 0,
            alignment: 1,
            storage: Vec::with_capacity(bytes),
            offsets: Vec::with_capacity(n_args),
            ptrs: Vec::with_capacity(n_args),
        }
    }

    /// reset for a fresh launch. drops no buffers; retains all capacity.
    pub fn clear(&mut self) {
        self.storage.clear();
        self.start = 0;
        self.alignment = 1;
        self.offsets.clear();
        self.ptrs.clear();
    }

    /// copy a value's representation, including any uninitialized padding.
    /// offsets are relative to the aligned start fixed at launch.
    pub fn push<T: Copy>(&mut self, val: &T) {
        let align = align_of::<T>();
        self.alignment = self.alignment.max(align);
        let offset = (self.storage.len() - self.start).next_multiple_of(align);
        self.storage
            .resize(self.start + offset, MaybeUninit::uninit());
        // safety: val spans size_of::<T>() bytes for this copy. MaybeUninit
        // preserves the initialization state of padding and pointer provenance.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::from_ref(val).cast::<MaybeUninit<u8>>(),
                size_of::<T>(),
            )
        };
        self.storage.extend_from_slice(bytes);
        self.offsets.push(offset);
    }

    /// pack one field argument. the caller owns the allocation through device completion.
    #[cfg(any(test, feature = "gpu"))]
    pub fn push_device_view(
        &mut self,
        data: *const u8,
        lo: [i32; 4],
        strides: [i32; 4],
        extent: [i32; 4],
    ) {
        self.push(&DeviceView {
            data: data.cast(),
            lo,
            strides,
            extent,
        });
    }

    // growth may relocate the arena. realign once before publishing pointers
    // so the fast path for a naturally aligned allocation only checks the base.
    fn align_start(&mut self) {
        let base = self.storage.as_ptr();
        if base.wrapping_add(self.start).align_offset(self.alignment) == 0 {
            return;
        }
        let len = self.storage.len() - self.start;
        self.storage.reserve(self.alignment - 1);
        let start = self.storage.as_ptr().align_offset(self.alignment);
        if start > self.start {
            self.storage.resize(start + len, MaybeUninit::uninit());
        }
        self.storage
            .copy_within(self.start..self.start + len, start);
        self.storage.truncate(start + len);
        self.start = start;
    }

    /// build the void** array for cuLaunchKernel. valid until the next `push`
    /// or `clear` — i.e., valid through the launch call. a push after this call
    /// invalidates the previously handed-out pointers (it could realloc the
    /// arena); re-call `as_mut_slice` before the next launch if more args follow.
    pub fn as_mut_slice(&mut self) -> &mut [*mut std::ffi::c_void] {
        self.ptrs.clear();
        self.align_start();
        let base = self.storage.as_mut_ptr().wrapping_add(self.start);
        for &offset in &self.offsets {
            self.ptrs.push(base.wrapping_add(offset).cast());
        }
        &mut self.ptrs
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }
}

impl Default for KernelArgs {
    fn default() -> Self {
        Self::new()
    }
}

// ---- thread-local pool ------------------------------------------------------
//
// every kernel launch on the same thread reuses the same KernelArgs instance —
// the arena retains its grown capacity across launches, so after warmup pushes
// hit existing arena bytes and allocate nothing. CPU sims are usually
// single-threaded; multi-threaded callers (e.g., rayon-parallel CPU kernels)
// pool one arena per worker, no shared state, no lock.
//
// initial sizing covers the widest substrate kernel comfortably: rmhd face_flux
// is ~30 buffers \times 56-byte DeviceView + ~15 i32/f64 scalars \approx 1.3 KB, rounded
// up to 4 KB so the first launch already sits at steady-state capacity.

thread_local! {
    static POOL: std::cell::RefCell<KernelArgs> =
        std::cell::RefCell::new(KernelArgs::with_capacity_bytes(4096, 64));
}

/// run a closure with the calling thread's pooled `KernelArgs`. the arena is
/// `clear()`-ed before the closure runs (so the closure starts with an empty
/// arg list) and the closure-return is forwarded out. after warmup, the
/// arena has hit steady-state capacity and the closure's `push` calls
/// allocate nothing.
///
/// the closure drives a single kernel launch only; triggering another dispatch
/// via the pool on the same thread panics on the re-entrant `borrow_mut`. CUDA
/// kernel launches return control to the host directly, so the substrate
/// dispatch path is safe.
pub fn with_pooled_args<R>(f: impl FnOnce(&mut KernelArgs) -> R) -> R {
    POOL.with_borrow_mut(|a| {
        a.clear();
        f(a)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_then_read_back_int_double() {
        let mut a = KernelArgs::new();
        let x: i32 = 42;
        let y: f64 = std::f64::consts::PI;
        a.push(&x);
        a.push(&y);
        let s = a.as_mut_slice();
        assert_eq!(s.len(), 2);
        // safety: pointers point into the arena's stable bytes.
        unsafe {
            assert_eq!(*(s[0] as *const i32), 42);
            assert!((*(s[1] as *const f64) - std::f64::consts::PI).abs() < 1e-15);
        }
    }

    #[test]
    fn alignment_is_respected_for_f64_after_i32() {
        let mut a = KernelArgs::new();
        a.push(&1i32);
        a.push(&2.0f64);
        let s = a.as_mut_slice();
        // the f64 pointer must be 8-byte aligned
        assert_eq!(s[1] as usize % std::mem::align_of::<f64>(), 0);
    }

    #[test]
    fn clear_retains_capacity() {
        let mut a = KernelArgs::with_capacity_bytes(256, 32);
        for _ in 0..16 {
            a.push(&0u64);
        }
        let cap_before = a.storage.capacity();
        a.clear();
        assert_eq!(a.len(), 0);
        assert_eq!(a.storage.capacity(), cap_before);
        // a second cycle stays within retained capacity
        for _ in 0..16 {
            a.push(&0u64);
        }
        assert_eq!(a.storage.capacity(), cap_before);
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[derive(Clone, Copy)]
    #[repr(C, align(4096))]
    struct Aligned {
        tag: u8,
        value: u64,
    }

    #[test]
    fn padded_arguments_stay_aligned_through_growth_and_reuse() {
        let mut args = KernelArgs::new();
        for ii in 1..=5 {
            args.push(&(ii as u32));
            let arg = Aligned {
                tag: ii,
                value: 0xabcdef,
            };
            args.push(&arg);
            for _ in 0..2 {
                let pointers = args.as_mut_slice();
                for (jj, pair) in pointers.chunks_exact(2).enumerate() {
                    assert_eq!(pair[0].align_offset(align_of::<u32>()), 0);
                    assert_eq!(pair[1].align_offset(align_of::<Aligned>()), 0);
                    // safety: each pair holds the pushed u32 and Aligned with the
                    // checked alignment, and the arena stays live through these reads.
                    unsafe {
                        assert_eq!(*pair[0].cast::<u32>(), jj as u32 + 1);
                        let entry = &*pair[1].cast::<Aligned>();
                        assert_eq!(entry.tag, jj as u8 + 1);
                        assert_eq!(entry.value, 0xabcdef);
                    }
                }
            }
        }
        args.clear();
        args.push(&3.25f64);
        let ptr = args.as_mut_slice()[0];
        assert_eq!(ptr.align_offset(align_of::<f64>()), 0);
        // safety: the rebuilt table points to one live, aligned f64.
        assert_eq!(unsafe { *ptr.cast::<f64>() }, 3.25);
    }

    #[test]
    fn field_arguments_use_the_generated_view_layout() {
        let mut args = KernelArgs::new();
        let cell = 42u8;
        args.push(&7u32);
        args.push_device_view(&cell, [-1, 2, 3, 4], [1, 5, 6, 7], [8, 9, 10, 11]);
        let pointer = args.as_mut_slice()[1];
        assert_eq!(pointer.align_offset(align_of::<DeviceView>()), 0);
        // safety: the second entry is an aligned copy of DeviceView and
        // the arena stays unchanged through the checks.
        let view = unsafe { &*pointer.cast::<DeviceView>() };
        assert_eq!(view.data, std::ptr::from_ref(&cell).cast());
        assert_eq!(view.lo, [-1, 2, 3, 4]);
        assert_eq!(view.strides, [1, 5, 6, 7]);
        assert_eq!(view.extent, [8, 9, 10, 11]);
    }
}
