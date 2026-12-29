// =============================================================================
// interface.rs
//
// native RK stages on a ratio-two Cartesian seam. fine corners set the
// parent curl and fine subfaces set the parent's conservative transfer.
//
// usage:
//   Interface::new(coverage).exchange(parent, child)
// =============================================================================
use super::Store;
use symbi_algebra::Domain;
use symbi_discretize::constrained_transport::{Axis, Face, Induction};

type Cell = [isize; 2];

pub(super) struct Interface {
    pub(super) footprint: Vec<Cell>,
    pub(super) corners: Vec<Cell>,
    pub(super) normal: [Vec<Cell>; 2],
    transverse: [Vec<Cell>; 2],
}

impl Interface {
    pub fn new(coverage: &Domain<2>) -> Self {
        let mut result = Self {
            // a fine ghost pair spans one coarse row. the PPM stencil
            // reaches two more rows on either side of that row.
            footprint: coverage
                .extend(0, -3, 3)
                .extend(1, -3, 3)
                .iter()
                .filter(|c| {
                    coverage
                        .spaces
                        .iter()
                        .zip(c)
                        .any(|(s, &x)| x < s.lo + 2 || x >= s.hi - 2)
                })
                .collect(),
            corners: vec![],
            normal: Default::default(),
            transverse: Default::default(),
        };
        for dd in 0..2 {
            let tt = 1 - dd;
            let normal = &coverage.spaces[dd];
            let tangent = &coverage.spaces[tt];
            for side in [normal.lo, normal.hi] {
                for jj in tangent.lo..=tangent.hi {
                    let mut c = [side; 2];
                    c[tt] = jj;
                    if dd == 0 || (jj != tangent.lo && jj != tangent.hi) {
                        result.corners.push(c);
                    }
                    if jj < tangent.hi {
                        result.normal[dd].push(c);
                    }
                    // one adjacent face extends away from the patch.
                    if side == normal.lo {
                        c[dd] -= 1;
                    }
                    result.transverse[tt].push(c);
                }
            }
        }
        result
    }

    pub fn exchange(&self, parent: &Store, child: &Store) {
        let coarse = parent.fields.mhd.as_ref().unwrap();
        let fine = child.fields.mhd.as_ref().unwrap();
        let p = coarse.poynting.as_ref().unwrap();
        for &c in &self.corners {
            let e = *fine.efield[0].at(c.map(|x| 2 * x));
            coarse.efield[0].set(c, e);
            p.efield_own[0].set(c, e);
        }
        for normal in [Axis::X, Axis::Y] {
            let dd = normal.index();
            let face = Face { normal, at: [0; 3] };
            let energy = parent.fields.flux[dd].nrg_field().unwrap();
            for &c in &self.transverse[dd] {
                let f = face.compatible_energy_flux(
                    2,
                    *p.face_nrg[dd].at(c),
                    |edge| {
                        *coarse.efield[0]
                            .at([c[0] + edge.at[0] as isize, c[1] + edge.at[1] as isize])
                    },
                    |axis| Induction {
                        flux: *coarse.bflux[dd][axis.index()].at(c),
                        resolved: *p.face_mag[dd][axis.index()].at(c),
                    },
                );
                energy.set(c, f);
            }
            let mut dst = parent.fields.flux[dd].exchange_fields();
            let mut src = child.fields.flux[dd].exchange_fields();
            dst.push(&coarse.bflux[dd][2]);
            src.push(&fine.bflux[dd][2]);
            for &c in &self.normal[dd] {
                let lo = c.map(|x| 2 * x);
                let mut hi = lo;
                hi[1 - dd] += 1;
                for (to, from) in dst.iter().zip(&src) {
                    to.set(c, 0.5 * (from.at(lo) + from.at(hi)));
                }
            }
        }
    }
}
