mod index;
pub use index::{IndexName, index, IntoRange, Split};

mod iteration;
pub use iteration::DomainIter;

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DOMAIN_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DomainId(u64);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Space {
    pub name: &'static str,
    pub lo: isize,
    pub hi: isize,
}

impl Space {
    pub fn size(&self) -> usize {
        (self.hi - self.lo) as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Lo,
    Hi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl Axis {
    pub fn index(self) -> usize {
        self as usize
    }
}

/// trait so methods accept both `Axis` and `usize`.
pub trait IntoAxis {
    fn into_axis(self) -> usize;
}

impl IntoAxis for Axis {
    fn into_axis(self) -> usize {
        self as usize
    }
}

impl IntoAxis for usize {
    fn into_axis(self) -> usize {
        self
    }
}

#[derive(Debug, Clone)]
pub struct Domain<const R: usize> {
    pub id: DomainId,
    pub spaces: [Space; R],
    strides: [usize; R],
}

impl<const R: usize> Domain<R> {
    pub fn new(spaces: [Space; R]) -> Self {
        for ii in 0..R {
            for jj in (ii + 1)..R {
                if spaces[ii].name == spaces[jj].name {
                    panic!("Domain: duplicate space name '{}'", spaces[ii].name);
                }
            }
        }
        // construction gate: every axis must satisfy hi >= lo. an inverted axis
        // (hi < lo) makes Space::size cast a negative isize to a ~1.8e19 usize,
        // poisoning size/volume/shape/Layout::len and every allocation path.
        // enforcing it here means every derived op (contract/slab/extend/...)
        // inherits the guard, since they all route through Domain::new.
        for ii in 0..R {
            assert!(
                spaces[ii].hi >= spaces[ii].lo,
                "Domain: empty space '{}' has hi ({}) < lo ({})",
                spaces[ii].name,
                spaces[ii].hi,
                spaces[ii].lo,
            );
        }
        let strides = Self::compute_strides(&spaces);
        Domain {
            id: DomainId(NEXT_DOMAIN_ID.fetch_add(1, Ordering::Relaxed)),
            spaces,
            strides,
        }
    }

    fn compute_strides(spaces: &[Space; R]) -> [usize; R] {
        // **physical-x-fastest convention**: axis 0 has stride 1, axis N has
        // stride = product of all lower-axis extents. matches standard cfd
        // row-major layout (`field[k][j][i]` with `i` fastest) when the caller pins
        // axis 0 to the physical fast axis (= simbi convention: x at axis 0).
        //
        // a kernel reading `field[coord[0]*stride[0] + ...]` with this layout
        // is GPU-coalesced: CUDA's standard `threadIdx.x -> axis 0` mapping
        // means consecutive warp threads access consecutive bytes. **prior**
        // convention (axis R-1 fastest) had x at the slowest axis, so warp
        // threads accessed addresses `Ny*Nz` apart — uncoalesced reads cost
        // every gmem-touching kernel its memory bandwidth ceiling.
        //
        // the formula lives once in `layout::strides_from_extent` — every view
        // (this, the runtime CpuField/DeviceView, symbi-grid's View) derives from
        // it, so they move together.
        let extent: [usize; R] = std::array::from_fn(|a| spaces[a].size());
        let mut strides = [0usize; R];
        crate::layout::strides_from_extent(&extent, &mut strides);
        strides
    }

    pub const fn rank(&self) -> usize {
        R
    }

    /// per-axis sizes (for allocation). always positive.
    pub fn shape(&self) -> [usize; R] {
        std::array::from_fn(|a| self.spaces[a].size())
    }

    /// total number of points in the domain.
    pub fn volume(&self) -> usize {
        self.spaces.iter().map(|s| s.size()).product()
    }

    /// return a new domain contracted by `width` on each side of every axis.
    /// e.g., [0, 100).contract(2) -> [2, 98)
    pub fn contract(&self, width: isize) -> Domain<R> {
        Domain::new(std::array::from_fn(|a| Space {
            name: self.spaces[a].name,
            lo: self.spaces[a].lo + width,
            hi: self.spaces[a].hi - width,
        }))
    }

    /// restrict one axis to [lo, hi), keep all others unchanged.
    /// `dom.slab(Axis::X, (2, 5))` -> axis 0 becomes [2, 5), others untouched.
    pub fn slab(&self, axis: impl IntoAxis, range: impl IntoRange) -> Domain<R> {
        let axis = axis.into_axis();
        assert!(axis < R, "slab: axis {} out of range for rank {}", axis, R);
        let (lo, hi) = range.into_range();
        Domain::new(std::array::from_fn(|a| {
            if a == axis {
                Space {
                    name: self.spaces[a].name,
                    lo,
                    hi,
                }
            } else {
                self.spaces[a].clone()
            }
        }))
    }

    /// per-axis intersection. panics if result is empty on any axis.
    pub fn intersect(&self, other: &Domain<R>) -> Domain<R> {
        Domain::new(std::array::from_fn(|a| {
            let lo = self.spaces[a].lo.max(other.spaces[a].lo);
            let hi = self.spaces[a].hi.min(other.spaces[a].hi);
            assert!(
                hi > lo,
                "intersect: empty result on axis {} ('{}'), [{}, {}) ^ [{}, {})",
                a,
                self.spaces[a].name,
                self.spaces[a].lo,
                self.spaces[a].hi,
                other.spaces[a].lo,
                other.spaces[a].hi,
            );
            Space {
                name: self.spaces[a].name,
                lo,
                hi,
            }
        }))
    }

    /// per-axis bounding box (conservative union).
    pub fn hull(&self, other: &Domain<R>) -> Domain<R> {
        Domain::new(std::array::from_fn(|a| {
            let lo = self.spaces[a].lo.min(other.spaces[a].lo);
            let hi = self.spaces[a].hi.max(other.spaces[a].hi);
            Space {
                name: self.spaces[a].name,
                lo,
                hi,
            }
        }))
    }

    /// true if self and other overlap on every axis.
    pub fn overlaps(&self, other: &Domain<R>) -> bool {
        (0..R).all(|a| {
            self.spaces[a].lo < other.spaces[a].hi && other.spaces[a].lo < self.spaces[a].hi
        })
    }

    /// set difference: self \ other.
    /// decomposes into up to 3^R - 1 non-overlapping axis-aligned boxes.
    /// each box is the cartesian product of per-axis intervals chosen from
    /// {before, overlap, after}, excluding the all-overlap (center) box.
    /// empty sub-boxes are skipped.
    pub fn difference(&self, other: &Domain<R>) -> Vec<Domain<R>> {
        // if no overlap, self is the only region
        if !self.overlaps(other) {
            return vec![self.clone()];
        }

        // compute the overlap region (clamped intersection)
        let overlap: [(isize, isize); R] = std::array::from_fn(|a| {
            (
                self.spaces[a].lo.max(other.spaces[a].lo),
                self.spaces[a].hi.min(other.spaces[a].hi),
            )
        });

        // if overlap covers all of self, nothing remains
        let full_cover =
            (0..R).all(|a| overlap[a].0 <= self.spaces[a].lo && overlap[a].1 >= self.spaces[a].hi);
        if full_cover {
            return vec![];
        }

        // per-axis intervals: [before, overlap, after]
        // each is (lo, hi, valid)
        let intervals: [[(isize, isize, bool); 3]; R] = std::array::from_fn(|a| {
            let s = &self.spaces[a];
            [
                (s.lo, overlap[a].0, s.lo < overlap[a].0), // before
                (overlap[a].0, overlap[a].1, true),        // overlap
                (overlap[a].1, s.hi, overlap[a].1 < s.hi), // after
            ]
        });

        // enumerate all 3^R combinations, skip center (all index=1)
        let mut result = Vec::new();
        let mut idx = [0usize; R];

        loop {
            // skip center
            let is_center = idx.iter().all(|&i| i == 1);
            if !is_center {
                // check all intervals valid and non-empty
                let valid = (0..R).all(|a| intervals[a][idx[a]].2);
                if valid {
                    let dom = Domain::new(std::array::from_fn(|a| {
                        let (lo, hi, _) = intervals[a][idx[a]];
                        Space {
                            name: self.spaces[a].name,
                            lo,
                            hi,
                        }
                    }));
                    if dom.volume() > 0 {
                        result.push(dom);
                    }
                }
            }

            // increment base-3 counter
            let mut carry = true;
            for aa in 0..R {
                if carry {
                    idx[aa] += 1;
                    if idx[aa] < 3 {
                        carry = false;
                    } else {
                        idx[aa] = 0;
                    }
                }
            }
            if carry {
                break;
            }
        }

        result
    }

    /// minimal disjoint cover of `self \ other` — the guillotine difference.
    ///
    /// like [`difference`](Self::difference) it returns disjoint boxes whose
    /// union is exactly the set difference, but it cuts the shell with `2*R`
    /// half-open guillotine slabs, fewer pieces than the `3^R - 1` product cells. axis
    /// `ax` owns the two slabs lying outside the overlap on axis `ax`, taken at
    /// full extent on the higher axes (`aa > ax`) and clipped to the overlap on
    /// the lower axes (`aa < ax`); a cell outside the overlap on several axes is
    /// therefore owned by its lowest such axis, which makes the slabs pairwise
    /// disjoint while still tiling `self \ other`.
    ///
    /// at most `2*R` boxes (vs up to `3^R - 1` for `difference`). use this when
    /// the cover is dispatched (one kernel per box): the per-box launch cost
    /// makes the fewest-boxes partition the right one. use `difference` when the
    /// per-cell classification of the shell matters (faces vs edges vs corners).
    pub fn guillotine_difference(&self, other: &Domain<R>) -> Vec<Domain<R>> {
        // no overlap -> self is untouched.
        if !self.overlaps(other) {
            return vec![self.clone()];
        }
        // the clamped overlap of self and other (per axis).
        let ov: [(isize, isize); R] = std::array::from_fn(|a| {
            (
                self.spaces[a].lo.max(other.spaces[a].lo),
                self.spaces[a].hi.min(other.spaces[a].hi),
            )
        });
        // overlap covers all of self -> nothing remains.
        if (0..R).all(|a| ov[a].0 <= self.spaces[a].lo && ov[a].1 >= self.spaces[a].hi) {
            return vec![];
        }
        let mut parts = Vec::with_capacity(2 * R);
        for ax in 0..R {
            // the two slabs outside the overlap on axis ax: [self.lo, ov.lo) and
            // [ov.hi, self.hi). either may be empty (overlap flush to that face).
            for (slo, shi) in [
                (self.spaces[ax].lo, ov[ax].0),
                (ov[ax].1, self.spaces[ax].hi),
            ] {
                if slo >= shi {
                    continue;
                }
                parts.push(Domain::new(std::array::from_fn(|aa| {
                    use std::cmp::Ordering;
                    let (lo, hi) = match aa.cmp(&ax) {
                        Ordering::Equal => (slo, shi),
                        // lower axes: owned by their own slabs -> clip to overlap.
                        Ordering::Less => (ov[aa].0, ov[aa].1),
                        // higher axes: full self extent.
                        Ordering::Greater => (self.spaces[aa].lo, self.spaces[aa].hi),
                    };
                    Space {
                        name: self.spaces[aa].name,
                        lo,
                        hi,
                    }
                })));
            }
        }
        parts
    }

    /// boundary slab: the `width`-thick layer at the lo or hi end of `axis`.
    pub fn boundary(&self, axis: impl IntoAxis, side: Side, width: isize) -> Domain<R> {
        let axis = axis.into_axis();
        assert!(
            axis < R,
            "boundary: axis {} out of range for rank {}",
            axis,
            R
        );
        let (lo, hi) = match side {
            Side::Lo => (self.spaces[axis].lo, self.spaces[axis].lo + width),
            Side::Hi => (self.spaces[axis].hi - width, self.spaces[axis].hi),
        };
        self.slab(axis, (lo, hi))
    }

    /// contract a single axis by `width` on each side.
    pub fn contract_axis(&self, axis: impl IntoAxis, width: isize) -> Domain<R> {
        let axis = axis.into_axis();
        assert!(
            axis < R,
            "contract_axis: axis {} out of range for rank {}",
            axis,
            R
        );
        Domain::new(std::array::from_fn(|a| {
            if a == axis {
                Space {
                    name: self.spaces[a].name,
                    lo: self.spaces[a].lo + width,
                    hi: self.spaces[a].hi - width,
                }
            } else {
                self.spaces[a].clone()
            }
        }))
    }

    /// extend one axis: grow lo by lo_delta (negative = expand left),
    /// grow hi by hi_delta (positive = expand right).
    /// `dom.extend(0, 0, 1)` adds one cell on the right of axis 0.
    /// `dom.extend(1, -1, 1)` adds one cell on each side of axis 1.
    pub fn extend(&self, axis: impl IntoAxis, lo_delta: isize, hi_delta: isize) -> Domain<R> {
        let axis = axis.into_axis();
        assert!(
            axis < R,
            "extend: axis {} out of range for rank {}",
            axis,
            R
        );
        Domain::new(std::array::from_fn(|a| {
            if a == axis {
                Space {
                    name: self.spaces[a].name,
                    lo: self.spaces[a].lo + lo_delta,
                    hi: self.spaces[a].hi + hi_delta,
                }
            } else {
                self.spaces[a].clone()
            }
        }))
    }

    /// expand one axis by n on both sides.
    /// `dom.expand(0, 1)` adds 1 cell on left and 1 on right of axis 0.
    pub fn expand(&self, axis: impl IntoAxis, n: isize) -> Domain<R> {
        self.extend(axis.into_axis(), -n, n)
    }

    /// true if `point` lies within [lo, hi) on every axis.
    pub fn contains(&self, point: [isize; R]) -> bool {
        (0..R).all(|a| point[a] >= self.spaces[a].lo && point[a] < self.spaces[a].hi)
    }

    /// precomputed row-major strides.
    pub fn strides(&self) -> &[usize; R] {
        &self.strides
    }

    /// convert domain-coordinate point to flat index, via the one [`crate::layout::flat_offset`]
    /// value-path formula.
    pub fn flat_index(&self, point: [isize; R]) -> usize {
        crate::layout::flat_offset(
            point,
            std::array::from_fn(|a| self.spaces[a].lo),
            self.strides,
        )
    }

    /// convert flat index back to domain coordinates via divmod on strides.
    ///
    /// processes axes in decreasing-stride order (highest axis first) so the
    /// divmod chain peels the slowest-varying axis off first. with the
    /// physical-x-fastest convention (`strides[0] == 1`, `strides[R-1]` =
    /// product of lower extents), that means iterating `R-1 -> 0`.
    pub fn unflatten(&self, flat_idx: usize) -> [isize; R] {
        let mut point = [0isize; R];
        let mut remaining = flat_idx;
        for aa in (0..R).rev() {
            point[aa] = (remaining / self.strides[aa]) as isize + self.spaces[aa].lo;
            remaining %= self.strides[aa];
        }
        point
    }
}

impl<const R: usize> Domain<R> {
    /// iterate all coordinates in the domain, row-major order.
    pub fn iter(&self) -> DomainIter<R> {
        let lo = std::array::from_fn(|ax| self.spaces[ax].lo);
        let hi = std::array::from_fn(|ax| self.spaces[ax].hi);
        let done = self.volume() == 0;
        DomainIter {
            lo,
            hi,
            current: lo,
            done,
        }
    }
}

impl<const R: usize> IntoIterator for &Domain<R> {
    type Item = [isize; R];
    type IntoIter = DomainIter<R>;
    fn into_iter(self) -> DomainIter<R> {
        self.iter()
    }
}

pub fn domain<const R: usize>(spaces: [Space; R]) -> Domain<R> {
    Domain::new(spaces)
}

#[cfg(test)]
mod tests;

// =============================================================================
// algebraic laws (axioms)
//
// the domain algebra is verified against its ground-truth semantics: a `Domain`
// is its set of integer lattice points, and every operation agrees with the
// corresponding set / lattice operation on those points. these are the axioms
// the rest of the codebase (fields, kernels, the amr ghost decomposition) is
// entitled to assume. each is checked over a stream of randomly generated boxes.
//
// the structure is the lattice of axis-aligned boxes under inclusion:
//   * meet   = `intersect`  (the largest box inside both)            [partial: may be empty]
//   * join   = `hull`       (the smallest box containing both — the bounding box)
//   * `difference` is a disjoint partition of the set difference A \ B
//   * `expand` / `contract_axis` are inverse on a single axis
//   * `flat_index` / `unflatten` are mutually inverse coordinate <-> offset maps
//
// on `hull`: it is the box-lattice join, and the union of two boxes leaves the box lattice, so
// the law is the bounding-box law `A,B subseteq hull(A,B)` with hull the least box carrying that
// property. hull(A,B) is generally strictly larger than the cell set `cells(A) union cells(B)`.
// =============================================================================
#[cfg(test)]
mod laws;
