// =============================================================================
// output.rs
//
// CPU output storage for generated kernels and disjoint block covers.
// usage: let field = CpuFieldMut::from_layout(data, &lo, &extent);
// =============================================================================

use std::cell::Cell;

use super::{compute_strides, copy_lo};

/// an exclusive host allocation, addressed one cell at a time during a launch.
pub struct CpuFieldMut<'a, T = f64> {
    cells: &'a [Cell<T>],
    pub(super) lo: [i32; 4],
    pub(super) strides: [i32; 4],
    extent: [u32; 4],
    writes: Option<Window>,
}

#[derive(Clone, Copy)]
struct Window {
    start: [u32; 4],
    end: [u32; 4],
}

// safety: the original mutable borrow lasts through the fork-join. the only
// shared accesses are generated cell operations. each block owns its stores
// and center reads, and every donor read checks the whole launch's write set.
// Cell copies values by value, so transferring T between threads requires Send.
unsafe impl<T: Send> Sync for CpuFieldMut<'_, T> {}

impl<'a, T> CpuFieldMut<'a, T> {
    pub fn from_layout(data: &'a mut [T], lo: &[i32], extent: &[u32]) -> Self {
        assert_eq!(lo.len(), extent.len());
        assert!((1..=4).contains(&extent.len()));
        let mut shape = [1; 4];
        shape[..extent.len()].copy_from_slice(extent);
        let volume = shape
            .iter()
            .try_fold(1u32, |size, &axis| {
                size.checked_mul(axis).filter(|&n| n <= i32::MAX as u32)
            })
            .expect("CPU output exceeds the signed index range");
        let cells = Cell::from_mut(&mut data[..volume as usize]).as_slice_of_cells();
        Self {
            cells,
            lo: copy_lo(lo),
            strides: compute_strides(&shape),
            extent: shape,
            writes: None,
        }
    }

    fn window(&self, origin: &[i32], size: &[u32]) -> Window {
        assert_eq!(origin.len(), size.len());
        let mut start = [0; 4];
        let mut end = [1; 4];
        for aa in 0..size.len() {
            let offset = i64::from(origin[aa]) - i64::from(self.lo[aa]);
            let limit = offset + i64::from(size[aa]);
            assert!(
                offset >= 0 && limit <= i64::from(self.extent[aa]),
                "CPU output window outside field"
            );
            assert!(i64::from(origin[aa]) + i64::from(size[aa]) <= i64::from(i32::MAX) + 1);
            start[aa] = offset as u32;
            end[aa] = limit as u32;
        }
        Window { start, end }
    }

    /// share a cell view over a disjoint block of a larger kernel launch.
    ///
    /// # Safety
    /// every concurrent invocation must specify the same complete write window,
    /// with each kernel restricted to its own disjoint subset of that window.
    pub unsafe fn for_block(&self, origin: &[i32], size: &[u32]) -> CpuFieldMut<'_, T> {
        CpuFieldMut {
            cells: self.cells,
            lo: self.lo,
            strides: self.strides,
            extent: self.extent,
            writes: Some(self.window(origin, size)),
        }
    }

    pub(super) fn launch<const D: usize>(
        &mut self,
        origin: [i32; D],
        size: [i32; D],
    ) -> CpuFieldMut<'_, T> {
        let block = self.window(
            &origin,
            &size.map(|n| u32::try_from(n).expect("negative grid size")),
        );
        let whole = self.writes.unwrap_or(block);
        CpuFieldMut {
            cells: self.cells,
            lo: self.lo,
            strides: self.strides,
            extent: self.extent,
            writes: Some(whole),
        }
    }

    #[inline]
    pub(super) fn store(&self, center: usize, value: T) {
        self.cells[center].set(value);
    }
}

impl<T: Copy> CpuFieldMut<'_, T> {
    #[inline]
    pub(super) fn read(&self, center: usize) -> T {
        self.cells[center].get()
    }

    #[inline]
    pub(super) fn gather(&self, index: usize, center: usize) -> T {
        let cell = &self.cells[index];
        if index != center {
            let window = self.writes.expect("missing launch window");
            let outside = (0..4).any(|aa| {
                let coord = (index as u32 / self.strides[aa] as u32) % self.extent[aa];
                coord < window.start[aa] || coord >= window.end[aa]
            });
            assert!(
                outside,
                "in-place stencil reads another cell in the write window"
            );
        }
        cell.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn uneven_blocks_read_halo_donors_and_update_every_owned_cell_once() {
        let mut data = (0..63).collect::<Vec<u32>>();
        let field = CpuFieldMut::from_layout(&mut data, &[-1, -1], &[9, 7]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            (0..5).into_par_iter().for_each(|jj| {
                // safety: five distinct rows cover the interior. column zero is a donor.
                let mut row = unsafe { field.for_block(&[0, 0], &[7, 5]) };
                let view = row.launch([0, jj], [7, 1]);
                let first = (jj as usize + 1) * 9;
                for ii in 1..8 {
                    let slot = first + ii;
                    view.store(slot, view.gather(slot, slot) + view.gather(first, slot));
                }
            });
        });
        for (ii, value) in data.into_iter().enumerate() {
            let row = ii / 9;
            let interior = (1..=5).contains(&row) && (1..=7).contains(&(ii % 9));
            assert_eq!(value as usize, ii + if interior { row * 9 } else { 0 });
        }
    }

    #[test]
    #[should_panic(expected = "in-place stencil reads another cell in the write window")]
    fn checked_donor_excludes_other_blocks_in_the_same_launch() {
        let mut data = [0; 16];
        let field = CpuFieldMut::from_layout(&mut data, &[0, 0], &[4, 4]);
        // safety: the only active block owns row zero of the full window.
        let mut block = unsafe { field.for_block(&[0, 0], &[4, 4]) };
        let view = block.launch([0, 0], [4, 1]);
        view.gather(4, 0);
    }

    #[test]
    #[should_panic(expected = "CPU output window outside field")]
    fn a_row_cannot_wrap_into_the_next_tile() {
        let mut data = [0; 20];
        let mut field = CpuFieldMut::from_layout(&mut data, &[0, 0], &[4, 5]);
        field.launch([0, 0], [5, 2]);
    }
}
