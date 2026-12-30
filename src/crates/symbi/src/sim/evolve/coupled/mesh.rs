// =============================================================================
// mesh.rs
//
// x-fastest slots for cell stencils, low faces and corners. a periodic grid
// identifies its two ends. an embedded patch owns both ends and reads two
// additional cells on each side for the reconstruction.
//
// usage:
//   let mesh = Mesh::new(store, embedded);
// =============================================================================
use super::Store;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;

#[derive(Clone, Copy)]
pub(super) struct Mesh {
    lo: [isize; 2],
    hi: [isize; 2],
    pitch: usize,
    pad: isize,
    pub size: usize,
}

impl Mesh {
    pub fn new<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
        s: &Store<Mem, Sc>,
        embedded: bool,
    ) -> Self {
        Self::from_domain(&s.geom.interior, embedded)
    }
    pub(super) fn from_domain(domain: &symbi_algebra::Domain<2>, embedded: bool) -> Self {
        let [nx, ny] = domain.shape();
        let pad = if embedded { 2 } else { 0 };
        let pitch = nx + 2 * pad;
        Self {
            lo: domain.spaces.each_ref().map(|a| a.lo),
            hi: domain.spaces.each_ref().map(|a| a.hi),
            pitch,
            pad: pad as isize,
            size: pitch * (ny + 2 * pad),
        }
    }
    pub fn cell(self, ii: usize) -> [isize; 2] {
        let jj = ii % self.size;
        let offset = [jj % self.pitch, jj / self.pitch];
        std::array::from_fn(|dd| self.lo[dd] + offset[dd] as isize - self.pad)
    }
    pub fn index(self, c: [isize; 2]) -> usize {
        let [x, y] = std::array::from_fn(|dd| {
            let v = c[dd] - self.lo[dd] + self.pad;
            if self.pad == 0 {
                v.rem_euclid(self.hi[dd] - self.lo[dd]) as usize
            } else {
                debug_assert!(v >= 0 && c[dd] < self.hi[dd] + self.pad);
                v as usize
            }
        });
        y * self.pitch + x
    }
    pub fn neighbor(self, ii: usize, dd: usize, jump: isize) -> usize {
        let mut c = self.cell(ii);
        c[dd] += jump;
        self.index(c)
    }
    pub fn above(self, ii: usize, dd: usize) -> usize {
        self.neighbor(ii, dd, 1)
    }
    pub fn interior(self, ii: usize) -> bool {
        let c = self.cell(ii);
        (0..2).all(|dd| c[dd] >= self.lo[dd] && c[dd] < self.hi[dd])
    }
    pub fn corner(self, ii: usize) -> bool {
        let c = self.cell(ii);
        (0..2).all(|dd| c[dd] >= self.lo[dd] && c[dd] <= self.hi[dd])
    }
    pub fn face(self, ii: usize, halo: bool) -> bool {
        let dd = ii / self.size;
        let c = self.cell(ii);
        let tt = 1 - dd;
        let extra = isize::from(halo);
        c[dd] >= self.lo[dd]
            && c[dd] <= self.hi[dd]
            && c[tt] >= self.lo[tt] - extra
            && c[tt] < self.hi[tt] + extra
    }
    pub fn at_edge(self, ii: usize) -> [usize; 4] {
        [
            ii,
            self.neighbor(ii, 1, -1),
            ii + self.size,
            self.neighbor(ii, 0, -1) + self.size,
        ]
    }
    pub fn adj(self, ii: usize) -> [usize; 4] {
        let l = self.neighbor(ii, 0, -1);
        [ii, l, self.neighbor(ii, 1, -1), self.neighbor(l, 1, -1)]
    }
    // coordinates are absolute on each level. the child spans twice
    // the parent indices even on an offset, nested patch.
    pub fn coincident(self, parent: [isize; 2]) -> Option<usize> {
        let fine = parent.map(|x| 2 * x);
        ((0..2).all(|dd| fine[dd] >= self.lo[dd] && fine[dd] <= self.hi[dd])
            && (0..2).any(|dd| fine[dd] == self.lo[dd] || fine[dd] == self.hi[dd]))
        .then(|| self.index(fine))
    }
    pub fn children(self, parent: [isize; 2], dd: usize) -> Option<[usize; 2]> {
        let fine = parent.map(|x| 2 * x);
        let tt = 1 - dd;
        ((fine[dd] == self.lo[dd] || fine[dd] == self.hi[dd])
            && fine[tt] >= self.lo[tt]
            && fine[tt] < self.hi[tt])
            .then(|| {
                let lo = self.index(fine);
                [lo, self.above(lo, tt)].map(|ii| ii + dd * self.size)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::Mesh;
    use symbi_algebra::{Domain, Space};

    #[test]
    fn periodic_and_nested_faces_have_distinct_ownership() {
        let d = Domain::new([
            Space {
                name: "i",
                lo: 8,
                hi: 24,
            },
            Space {
                name: "j",
                lo: 10,
                hi: 22,
            },
        ]);
        let root = Mesh::from_domain(&d, false);
        assert_eq!(root.index([24, 22]), root.index([8, 10]));
        assert_eq!(root.index([7, 9]), root.index([23, 21]));
        let fine = Mesh::from_domain(&d, true);
        assert_eq!(fine.size, 20 * 16);
        assert_eq!(fine.cell(0), [6, 8]);
        assert_eq!(fine.cell(fine.size - 1), [25, 23]);
        assert_eq!(
            (0..fine.size).filter(|&ii| fine.corner(ii)).count(),
            17 * 13
        );
        let mut corners = 0;
        let mut faces = [0; 2];
        for ii in 3..14 {
            for jj in 4..13 {
                let c = [ii, jj];
                if let Some(id) = fine.coincident(c) {
                    assert_eq!(fine.cell(id), [2 * ii, 2 * jj]);
                    corners += 1;
                }
                for dd in 0..2 {
                    if let Some([a, b]) = fine.children(c, dd) {
                        assert!(fine.face(a, false) && fine.face(b, false));
                        let mut high = [2 * ii, 2 * jj];
                        high[1 - dd] += 1;
                        assert_eq!(fine.cell(b), high);
                        faces[dd] += 1;
                    }
                }
            }
        }
        assert_eq!((corners, faces), (28, [12, 16]));
    }
}
