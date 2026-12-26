// =============================================================================
// index.rs
//
// name and split domain indices.
//
// usage:
//   cargo check -p symbi-algebra
// =============================================================================

use super::Space;

/// a named index variable. use `.over(n)` or `.over((lo, hi))` to produce a Space.
#[derive(Debug, Clone, Copy)]
pub struct IndexName {
    pub name: &'static str,
}

impl IndexName {
    /// `index("i").over(n)` -> Space [0, n)
    /// `index("i").over((lo, hi))` -> Space [lo, hi)
    pub fn over(self, args: impl IntoRange) -> Space {
        let (lo, hi) = args.into_range();
        assert!(hi >= lo, "IndexName::over: hi ({}) < lo ({})", hi, lo);
        Space {
            name: self.name,
            lo,
            hi,
        }
    }
}

pub fn index(name: &'static str) -> IndexName {
    IndexName { name }
}

/// trait for `.over()` argument flexibility.
pub trait IntoRange {
    fn into_range(self) -> (isize, isize);
}

impl IntoRange for usize {
    fn into_range(self) -> (isize, isize) {
        (0, self as isize)
    }
}

impl IntoRange for isize {
    fn into_range(self) -> (isize, isize) {
        (0, self)
    }
}

impl IntoRange for (usize, usize) {
    fn into_range(self) -> (isize, isize) {
        (self.0 as isize, self.1 as isize)
    }
}

impl IntoRange for (isize, isize) {
    fn into_range(self) -> (isize, isize) {
        self
    }
}

impl IntoRange for i32 {
    fn into_range(self) -> (isize, isize) {
        (0, self as isize)
    }
}

impl IntoRange for u32 {
    fn into_range(self) -> (isize, isize) {
        (0, self as isize)
    }
}

impl IntoRange for (i32, i32) {
    fn into_range(self) -> (isize, isize) {
        (self.0 as isize, self.1 as isize)
    }
}

/// decompose index arrays into named components.
/// `let (ii, jj) = p.split();` for 2D, `let (ii, jj, kk) = p.split();` for 3D.
pub trait Split {
    type Output;
    fn split(self) -> Self::Output;
}

impl Split for [isize; 1] {
    type Output = isize;
    fn split(self) -> isize {
        self[0]
    }
}

impl Split for [isize; 2] {
    type Output = (isize, isize);
    fn split(self) -> (isize, isize) {
        (self[0], self[1])
    }
}

impl Split for [isize; 3] {
    type Output = (isize, isize, isize);
    fn split(self) -> (isize, isize, isize) {
        (self[0], self[1], self[2])
    }
}
