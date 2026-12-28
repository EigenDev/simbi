// =============================================================================
// regions.rs
//
// partition a resident sweep into cells whose complete read window lies
// on the tile and disjoint slabs that consume the refreshed halo.
//
// usage:
//   let split = Regions::new(&cells, pass.radius);
// =============================================================================

use symbi_algebra::Domain;

pub(super) struct Regions<const D: usize> {
    pub interior: Option<Domain<D>>,
    pub boundary: Vec<Domain<D>>,
}

impl<const D: usize> Regions<D> {
    pub fn new(cells: &Domain<D>, radius: usize) -> Self {
        if cells.shape().iter().any(|&width| width <= 2 * radius) {
            return Self {
                interior: None,
                boundary: vec![cells.clone()],
            };
        }
        let interior = cells.contract(radius as isize);
        Self {
            boundary: cells.guillotine_difference(&interior),
            interior: Some(interior),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::Space;

    #[test]
    fn every_cell_runs_once_when_its_entire_window_is_available() {
        for nx in 1..=9 {
            for ny in 1..=8 {
                let cells = Domain::new([
                    Space {
                        name: "x",
                        lo: -3,
                        hi: nx - 3,
                    },
                    Space {
                        name: "y",
                        lo: 11,
                        hi: ny + 11,
                    },
                ]);
                for reach in 0..=3_isize {
                    let split = Regions::new(&cells, reach as usize);
                    let mut hits = vec![0; cells.volume()];
                    for (early, boxes) in [
                        (true, split.interior.as_slice()),
                        (false, split.boundary.as_slice()),
                    ] {
                        for region in boxes {
                            assert!(region.volume() > 0);
                            for [ii, jj] in region.iter() {
                                assert!(cells.contains([ii, jj]));
                                let ready = (-reach..=reach).all(|dx| {
                                    (-reach..=reach).all(|dy| cells.contains([ii + dx, jj + dy]))
                                });
                                assert_eq!(early, ready);
                                hits[cells.flat_index([ii, jj])] += 1;
                            }
                        }
                    }
                    assert!(hits.iter().all(|&count| count == 1));
                }
            }
        }
    }
}
