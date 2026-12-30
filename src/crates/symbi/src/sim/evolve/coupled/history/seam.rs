// =============================================================================
// seam.rs
//
// space-time restriction of complete face fluxes and corner electric fields.
// each finished child interval retains only its outer perimeter.
//
// usage:
//   Child::Halves([&first, &second]) supplies the parent corrector.
// =============================================================================
use super::super::interface::Interface;
use super::{Conserved, History, Time, Trace};
use std::collections::HashMap;

type Cell = [isize; 2];

pub(in super::super) struct Rim {
    mesh: super::Mesh,
    normal: [HashMap<Cell, Conserved>; 2],
    corners: HashMap<Cell, Trace<5>>,
}

impl Rim {
    pub(in super::super) fn take(
        mut h: History,
        seam: &Interface,
        map: &super::super::tiles::Layout,
    ) -> Self {
        // inner patches have three cells of clearance. a perimeter face
        // and both its endpoints therefore belong to this level.
        let normal = std::array::from_fn(|dd| {
            seam.normal[dd]
                .iter()
                .filter(|c| map.worker.is_none() || map.routes.rim[dd].contains(*c))
                .map(|&c| (c, Child::Single(&h).normal(c, dd, Time::Full).unwrap()))
                .collect()
        });
        let corners = seam
            .corners
            .iter()
            .filter_map(|&c| {
                let ii = h.mesh.coincident(c).unwrap();
                Some((c, h.edges.take(ii)?))
            })
            .collect();
        Self {
            mesh: h.mesh,
            normal,
            corners,
        }
    }
}

#[derive(Clone, Copy)]
pub(in super::super) enum Child<'a> {
    Single(&'a History),
    Halves([&'a Rim; 2]),
}
impl<'a> Child<'a> {
    pub(super) fn normal(self, c: Cell, dd: usize, time: Time) -> Option<Conserved> {
        let [a, b] = match self {
            Self::Single(h) => {
                let fine = h.view(None).at(time);
                h.mesh.children(c, dd)?.map(|ii| fine.flux(ii))
            }
            Self::Halves([l, r]) => {
                assert!(matches!(time, Time::Full));
                l.mesh.children(c, dd)?;
                [l.normal[dd][&c], r.normal[dd][&c]]
            }
        };
        Some(std::array::from_fn(|kk| 0.5 * (a[kk] + b[kk])))
    }

    pub(super) fn corner(self, c: Cell) -> Option<Corner<'a>> {
        Some(match self {
            Self::Single(h) => Corner::Single(h.edge(h.mesh.coincident(c)?)),
            Self::Halves([l, r]) => {
                l.mesh.coincident(c)?;
                Corner::Halves([&l.corners[&c], &r.corners[&c]])
            }
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Corner<'a> {
    Single(&'a Trace<5>),
    Halves([&'a Trace<5>; 2]),
}
impl Corner<'_> {
    pub(super) fn cuts(self, cuts: &mut Vec<f64>) {
        match self {
            Self::Single(e) => cuts.extend(e.breaks()),
            Self::Halves([a, b]) => {
                cuts.extend(a.breaks().map(|t| 0.5 * t).filter(|&t| t > 0.));
                cuts.push(0.5);
                cuts.extend(b.breaks().map(|t| 0.5 * (1. + t)).filter(|&t| t < 1.));
            }
        }
    }
    pub(super) fn sample(self, t: f64) -> f64 {
        match self {
            Self::Single(e) => e.at(t)[0],
            Self::Halves([a, b]) => {
                if t < 0.5 {
                    a.at(2. * t)[0]
                } else {
                    b.at(2. * t - 1.)[0]
                }
            }
        }
    }
    pub(super) fn mean(self, time: Time) -> f64 {
        match self {
            Self::Single(e) => e.get(time)[0],
            Self::Halves([a, b]) => {
                assert!(matches!(time, Time::Full));
                0.5 * (a.get(time)[0] + b.get(time)[0])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn work_uses_both_half_histories_in_physical_order() {
        let [a, b] = [(1., 1.), (4., 2.)].map(|(constant, slope)| {
            Trace::integrate(&[0.25, 0.75], |u| Some([constant + slope * u; 5]), true).unwrap()
        });
        let e = Corner::Halves([&a, &b]);
        let mut cuts = Vec::new();
        e.cuts(&mut cuts);
        assert_eq!(cuts, [0.125, 0.375, 0.5, 0.625, 0.875]);
        // E is 1+u then 4+2u in child time u. the resolved parent
        // field equals parent time t, so the integral of t E is 17/8.
        let work = Trace::integrate(&cuts, |t| Some([t * e.sample(t)]), true).unwrap();
        let mean = e.mean(Time::Full);
        assert!((mean - 13. / 4.).abs() < 16. * f64::EPSILON);
        assert!((work.get(Time::Full)[0] - 17. / 8.).abs() < 16. * f64::EPSILON);
        assert!((work.get(Time::Full)[0] - mean / 2.).abs() > 0.49);
    }
}
