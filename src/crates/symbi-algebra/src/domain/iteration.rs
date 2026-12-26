// =============================================================================
// iteration.rs
//
// iteration over the indices of a domain.
//
// usage:
//   cargo check -p symbi-algebra
// =============================================================================


// =============================================================================
// domain iteration
// =============================================================================

/// iterator over all coordinates in a domain, row-major order.
pub struct DomainIter<const R: usize> {
    pub(super) lo: [isize; R],
    pub(super) hi: [isize; R],
    pub(super) current: [isize; R],
    pub(super) done: bool,
}

impl<const R: usize> Iterator for DomainIter<R> {
    type Item = [isize; R];

    #[inline]
    fn next(&mut self) -> Option<[isize; R]> {
        if self.done {
            return None;
        }
        let result = self.current;
        // advance in row-major order (last axis fastest)
        let mut carry = true;
        for ax in (0..R).rev() {
            if carry {
                self.current[ax] += 1;
                if self.current[ax] < self.hi[ax] {
                    carry = false;
                } else {
                    self.current[ax] = self.lo[ax];
                }
            }
        }
        if carry {
            self.done = true;
        }
        Some(result)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.done {
            return (0, Some(0));
        }
        let mut remaining = 1usize;
        for ax in 0..R {
            remaining *= (self.hi[ax] - self.lo[ax]) as usize;
        }
        (remaining, Some(remaining))
    }
}
