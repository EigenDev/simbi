// =============================================================================
// field.rs
//
// the field: owns memory, bound to a domain. the simulation's data container.
//
// clone = shallow (shared handle).
// on a host-dereferenceable space (`MemorySpace`: host or managed memory) reads and
// writes go through views (view/view_mut) or coord-indexed at/set. on every space
// (`MemoryStorage`, device-local memory included) host code moves values only through
// the synchronized transfers download/upload/read_one/write_one; kernels bind the raw
// pointers.
//
// usage:
//   let f = Field::<f64, 2>::zeros(&domain)?;
//   let v = f.view();
//   let x = *v.at([i, j]);   // read
//   f.set([i, j], x);        // write (interior mutability)
//   let host: Vec<f64> = f.download()?;   // any space
// =============================================================================

use crate::centering::{Cell, Centering};
use crate::view::{View, ViewMut};
use symbi_algebra::Domain;
use symbi_xpu::{DefaultMemory, MemoryBlock, MemorySpace, MemoryStorage, SharedHandle};

// =============================================================================
// field
// =============================================================================

/// memory locality indicator for field dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locality {
    Cpu,
    Gpu,
}

impl Locality {
    pub fn is_gpu(self) -> bool {
        self == Locality::Gpu
    }
    pub fn is_cpu(self) -> bool {
        self == Locality::Cpu
    }
}

/// memory-backed field over a domain. clone = shallow.
///
/// the `C` parameter tags the field's centering on a staggered grid
/// (cell / face-d / edge-d). default is `Cell`, so 3-arg uses
/// `Field<T, D, M>` keep working unchanged. the centering is phantom —
/// zero runtime cost — and exists for compile-time type safety in
/// staggered-grid morphisms (Curl, FaceAvg, Diff<ax>).
pub struct Field<T, const D: usize, M: MemoryStorage = DefaultMemory, C: Centering = Cell> {
    storage: SharedHandle<MemoryBlock<M>>,
    domain: Domain<D>,
    pub locality: Locality,
    _element: std::marker::PhantomData<T>,
    _centering: std::marker::PhantomData<C>,
}

// clone = shallow (shared handle)
impl<T, const D: usize, M: MemoryStorage, C: Centering> Clone for Field<T, D, M, C> {
    fn clone(&self) -> Self {
        Field {
            storage: self.storage.clone(),
            domain: self.domain.clone(),
            locality: self.locality,
            _element: std::marker::PhantomData,
            _centering: std::marker::PhantomData,
        }
    }
}

impl<T: Copy + Default + 'static, const D: usize, M: MemoryStorage, C: Centering> Field<T, D, M, C> {
    /// allocate a field over the given domain, zero-initialized.
    ///
    /// ```compile_fail,E0277
    /// use symbi_grid::Field;
    /// use symbi_xpu::HostMemory;
    /// fn reject(domain: &symbi_algebra::Domain<1>) {
    ///     let _ = Field::<StringCell, 1, HostMemory>::zeros(domain);
    /// }
    /// #[derive(Clone, Copy, Default)]
    /// struct StringCell(&'static str);
    /// ```
    pub fn zeros(domain: &Domain<D>) -> symbi_xpu::Result<Self>
    where
        T: symbi_algebra::FieldElement,
    {
        let block = MemoryBlock::<M>::for_elements::<T>(domain.volume())?;
        let locality = if M::IS_DEVICE_ACCESSIBLE {
            Locality::Gpu
        } else {
            Locality::Cpu
        };
        Ok(Field {
            storage: SharedHandle::new(block),
            domain: domain.clone(),
            locality,
            _element: std::marker::PhantomData,
            _centering: std::marker::PhantomData,
        })
    }

    /// the allocation and its indexing domain stay paired across shallow clones.
    ///
    /// ```compile_fail,E0616
    /// use symbi_grid::Field;
    /// use symbi_xpu::HostMemory;
    /// fn replace(field: &mut Field<f64, 1, HostMemory>, other: symbi_algebra::Domain<1>) {
    ///     field.domain = other;
    /// }
    /// ```
    pub fn domain(&self) -> &Domain<D> {
        &self.domain
    }

    // ---- raw storage, for kernel binding ----

    /// raw mutable pointer to the underlying storage, for binding a kernel argument. host code
    /// dereferences it only on a `MemorySpace`.
    pub fn as_mut_ptr(&self) -> *mut T {
        self.storage.get().as_ptr::<T>() as *mut T
    }

    /// raw pointer to the underlying storage, for binding a kernel argument.
    pub fn as_ptr(&self) -> *const T {
        self.storage.get().as_ptr::<T>()
    }

    // ---- synchronized host transfers, every space ----

    /// the whole allocation (ghosts included, storage order) copied to the host, after every
    /// queued kernel writing it has finished
    pub fn download(&self) -> symbi_xpu::Result<Vec<T>> {
        let mut out = vec![T::default(); self.allocation_len()];
        if out.is_empty() {
            return Ok(out);
        }
        // safety: the output vector holds the full field volume. its allocation is independent of
        // the initialized field and the backend completes the copy.
        unsafe {
            M::copy_to_host(out.as_mut_ptr() as *mut u8, self.as_ptr() as *const u8, out.len() * std::mem::size_of::<T>())?;
        }
        Ok(out)
    }

    /// overwrite the whole allocation (ghosts included, storage order) from the host, ordered
    /// after every queued kernel and visible to every later one
    pub fn upload(&self, values: &[T]) -> symbi_xpu::Result<()> {
        assert_eq!(
            values.len(),
            self.allocation_len(),
            "Field::upload: {} values for a field of {} cells",
            values.len(),
            self.domain.volume()
        );
        if values.is_empty() {
            return Ok(());
        }
        // safety: the length check matches the field volume. the caller keeps the source separate
        // from the destination for the copy.
        unsafe { M::copy_from_host(self.as_mut_ptr() as *mut u8, values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
    }

    /// one value copied to the host, synchronized like `download`
    pub fn read_one(&self, coord: [isize; D]) -> symbi_xpu::Result<T> {
        let idx = self.checked_index(coord);
        let mut out = T::default();
        // safety: the checked index selects one initialized field element and the local
        // destination has exactly its size.
        unsafe {
            M::copy_to_host(&mut out as *mut T as *mut u8, self.as_ptr().add(idx) as *const u8, std::mem::size_of::<T>())?;
        }
        Ok(out)
    }

    /// one value written from the host, synchronized like `upload`
    pub fn write_one(&self, coord: [isize; D], value: T) -> symbi_xpu::Result<()> {
        let idx = self.checked_index(coord);
        // safety: the checked index selects a single writable element. the independent local value
        // stays alive through the copy.
        unsafe {
            M::copy_from_host(self.as_mut_ptr().add(idx) as *mut u8, &value as *const T as *const u8, std::mem::size_of::<T>())
        }
    }

    /// this field re-typed as host-dereferenceable storage: `Some` on host and managed memory,
    /// `None` on device-local storage
    pub fn host(&self) -> Option<&Field<T, D, M::HostAccess, C>> {
        if symbi_xpu::host_alias_is_identity::<M>() {
            // the host alias is this very type, so the cast is an identity
            // safety: the host access marker preserves the allocation representation and is
            // selected only for host-accessible storage.
            Some(unsafe { &*(self as *const Self as *const Field<T, D, M::HostAccess, C>) })
        } else {
            None
        }
    }

    #[inline]
    fn allocation_len(&self) -> usize {
        let count = self.storage.get().count::<T>();
        assert_eq!(self.domain.volume(), count, "field domain must match storage");
        count
    }

    #[inline]
    fn checked_index(&self, coord: [isize; D]) -> usize {
        let idx = self.domain.flat_index(coord);
        assert!(idx < self.storage.get().count::<T>(), "Field: coord {coord:?} lies outside the allocation");
        idx
    }
}

/// host access to a field whose storage host code may dereference. a field in storage outside
/// `MemorySpace` (device-local memory) has none of these methods, so host code that reads it
/// fails to compile:
///
/// ```compile_fail,E0599
/// use symbi_algebra::{Domain, Space};
/// use symbi_grid::Field;
/// use symbi_xpu::HostOpaque;
/// let dom = Domain::new([Space { name: "x", lo: 0, hi: 4 }]);
/// let f = Field::<f64, 1, HostOpaque>::zeros(&dom).unwrap();
/// let _ = f.view(); // HostOpaque is not a MemorySpace
/// ```
///
/// the same field passes through the synchronized transfers:
///
/// ```
/// use symbi_algebra::{Domain, Space};
/// use symbi_grid::Field;
/// use symbi_xpu::HostOpaque;
/// let dom = Domain::new([Space { name: "x", lo: 0, hi: 4 }]);
/// let f = Field::<f64, 1, HostOpaque>::zeros(&dom).unwrap();
/// f.upload(&[1.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!(f.read_one([2]).unwrap(), 3.0);
/// ```
impl<T: Copy + Default + 'static, const D: usize, M: MemorySpace, C: Centering> Field<T, D, M, C> {
    // ---- views ----

    /// immutable view over the entire domain.
    ///
    /// ```compile_fail,E0505
    /// use symbi_grid::Field;
    /// use symbi_xpu::HostMemory;
    /// fn escape(field: Field<f64, 1, HostMemory>) {
    ///     let borrowed = field.view();
    ///     drop(field);
    ///     let _ = borrowed.at([0]);
    /// }
    /// ```
    pub fn view(&self) -> View<'_, T, D> {
        self.allocation_len();
        // safety: a `MemorySpace` allocation is host-dereferenceable and spans the domain
        unsafe { View::from_domain(self.storage.get().as_ptr::<T>(), &self.domain) }
    }

    /// mutable view over the entire domain.
    ///
    /// ```compile_fail,E0505
    /// use symbi_grid::Field;
    /// use symbi_xpu::HostMemory;
    /// fn escape(field: Field<f64, 1, HostMemory>) {
    ///     let borrowed = field.view_mut();
    ///     drop(field);
    ///     let _ = borrowed.at([0]);
    /// }
    /// ```
    pub fn view_mut(&self) -> ViewMut<'_, T, D> {
        self.allocation_len();
        let ptr = self.storage.get().as_ptr::<T>() as *mut T;
        // safety: the storage covers the full domain in host-accessible memory. the owning field
        // bounds the view lifetime and writers must own disjoint cells.
        unsafe { ViewMut::from_domain(ptr, &self.domain) }
    }

    // ---- coord-indexed access ----
    // field.at(coord) reads one cell and field.set(coord, val) writes one.
    // uses interior mutability: &Field can both read and write.

    /// read a value at a coordinate.
    #[inline]
    pub fn at(&self, coord: [isize; D]) -> &T {
        let idx = self.checked_index(coord);
        // safety: the checked index is within initialized host storage. the field keeps it live
        // and the caller must exclude writes while the reference is held.
        unsafe { &*self.storage.get().as_ptr::<T>().add(idx) }
    }

    /// write a value at a coordinate (interior mutability).
    #[inline]
    pub fn set(&self, coord: [isize; D], val: T) {
        let idx = self.checked_index(coord);
        // safety: the index check confines the store to this field. the execution schedule must
        // give this writer exclusive access to that cell.
        unsafe {
            *(self.storage.get().as_ptr::<T>() as *mut T).add(idx) = val;
        }
    }

    /// accumulate `delta` into the value at `coord`, with a release-active bounds check.
    /// the execution partition gives each writer exclusive access to its cell.
    #[inline]
    pub fn add_assign_checked(&self, coord: [isize; D], delta: T)
    where
        T: Copy + core::ops::Add<Output = T>,
    {
        let idx = self.domain.flat_index(coord);
        let volume = self.storage.get().count::<T>();
        assert!(
            idx < volume,
            "Field::add_assign_checked: flat index {idx} out of bounds (volume {volume}) at coord {coord:?}",
        );
        // safety: the checked coordinate belongs to the allocation. this update requires exclusive
        // access to the cell through the read and write.
        unsafe {
            let p = (self.storage.get().as_ptr::<T>() as *mut T).add(idx);
            *p = *p + delta;
        }
    }

}

// =============================================================================
// tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::{Domain, Space};
    use symbi_xpu::HostMemory;

    fn dom_1d(n: isize) -> Domain<1> {
        Domain::new([Space {
            name: "x",
            lo: 0,
            hi: n,
        }])
    }

    #[test]
    fn device_status_word_starts_clear_and_round_trips_all_bits() {
        let flag = Field::<u32, 1, symbi_xpu::HostOpaque>::zeros(&dom_1d(1)).unwrap();
        assert_eq!(flag.read_one([0]).unwrap(), 0);
        flag.write_one([0], u32::MAX).unwrap();
        assert_eq!(flag.read_one([0]).unwrap(), u32::MAX);
    }

    #[test]
    fn empty_transfers_and_views_cover_zero_elements() {
        let field = Field::<f64, 1, HostMemory>::zeros(&dom_1d(0)).unwrap();
        field.upload(&[]).unwrap();
        assert!(field.download().unwrap().is_empty());
        assert_eq!(field.view().len(), 0);
    }

    #[test]
    #[should_panic(expected = "field domain must match storage")]
    fn expanding_the_domain_cannot_extend_the_borrow() {
        let mut field = Field::<f64, 1, HostMemory>::zeros(&dom_1d(1)).unwrap();
        field.domain = dom_1d(2);
        let _ = field.view_mut();
    }

    #[test]
    fn field_zeros() {
        let dom = dom_1d(10);
        let field = Field::<f64, 1, HostMemory>::zeros(&dom).unwrap();
        let view = field.view();
        for ii in 0..10 {
            assert_eq!(*view.at([ii]), 0.0);
        }
    }

    #[test]
    fn opaque_storage_round_trips_through_the_transfers() {
        use symbi_xpu::HostOpaque;
        let dom = dom_1d(6);
        let field = Field::<f64, 1, HostOpaque>::zeros(&dom).unwrap();
        assert_eq!(field.download().unwrap(), vec![0.0; 6]);
        field.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        field.write_one([4], -7.5).unwrap();
        assert_eq!(field.read_one([4]).unwrap(), -7.5);
        assert_eq!(field.download().unwrap(), vec![1.0, 2.0, 3.0, 4.0, -7.5, 6.0]);
        // a clone shares the storage, as on every space
        assert_eq!(field.clone().read_one([0]).unwrap(), 1.0);
    }

    #[test]
    fn the_host_alias_exists_on_host_storage_alone() {
        use symbi_xpu::{HostMemory, HostOpaque};
        let host = Field::<f64, 1, HostMemory>::zeros(&dom_1d(3)).unwrap();
        host.set([1], 2.5);
        let alias = host.host().expect("host memory is its own host alias");
        assert_eq!(*alias.view().at([1]), 2.5);
        assert!(Field::<f64, 1, HostOpaque>::zeros(&dom_1d(3)).unwrap().host().is_none());
    }

    #[test]
    #[should_panic(expected = "lies outside the allocation")]
    fn a_transfer_outside_the_allocation_is_refused() {
        use symbi_xpu::HostOpaque;
        let field = Field::<f64, 1, HostOpaque>::zeros(&dom_1d(3)).unwrap();
        let _ = field.read_one([3]);
    }

    #[test]
    fn field_clone_is_shallow() {
        let dom = dom_1d(5);
        let f1 = Field::<f64, 1, HostMemory>::zeros(&dom).unwrap();
        let f2 = f1.clone();
        // writing through f1 should be visible through f2
        f1.view_mut().set([2], 42.0);
        assert_eq!(*f2.view().at([2]), 42.0);
    }
}
