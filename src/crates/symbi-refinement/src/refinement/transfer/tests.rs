// =============================================================================
// tests.rs
//
// refinement transfer checks.
//
// usage:
//   cargo test -p symbi-refinement --lib tests::
// =============================================================================

use super::*;
use std::collections::HashSet;

// ─── reference construction ──────────────────────────────────────────────
// the overlapping per-face slab construction. the disjoint `cf_ghost_slabs`
// must cover the exact same cell set — the union-equivalence contract that
// makes the disjoint form numerically indistinguishable.
fn old_overlapping_slabs<const D: usize>(
    allocated: &Domain<D>,
    interior: &Domain<D>,
    boundaries: &Boundaries<D>,
) -> Vec<Domain<D>> {
    let mut slabs = Vec::new();
    for ax in 0..D {
        for side in 0..2usize {
            let bc_ax = if side == 0 {
                boundaries.lo(ax)
            } else {
                boundaries.hi(ax)
            };
            if bc_ax != BoundaryType::CoarseFine {
                continue;
            }
            slabs.push(Domain::new(std::array::from_fn(|aa| {
                let (lo, hi) = if aa == ax {
                    if side == 0 {
                        (allocated.spaces[aa].lo, interior.spaces[aa].lo)
                    } else {
                        (interior.spaces[aa].hi, allocated.spaces[aa].hi)
                    }
                } else {
                    let t_lo = if boundaries.lo(aa) == BoundaryType::CoarseFine {
                        allocated.spaces[aa].lo
                    } else {
                        interior.spaces[aa].lo
                    };
                    let t_hi = if boundaries.hi(aa) == BoundaryType::CoarseFine {
                        allocated.spaces[aa].hi
                    } else {
                        interior.spaces[aa].hi
                    };
                    (t_lo, t_hi)
                };
                Space {
                    name: allocated.spaces[aa].name,
                    lo,
                    hi,
                }
            })));
        }
    }
    slabs
}

fn cell_set<const D: usize>(slabs: &[Domain<D>]) -> HashSet<[isize; D]> {
    slabs.iter().flat_map(|d| d.iter()).collect()
}

// law: a partition is disjoint — no two boxes share a cell.
fn assert_disjoint<const D: usize>(slabs: &[Domain<D>]) {
    for ii in 0..slabs.len() {
        for jj in (ii + 1)..slabs.len() {
            assert!(
                !slabs[ii].overlaps(&slabs[jj]),
                "cf_ghost_slabs not disjoint: box {ii} overlaps box {jj}"
            );
        }
    }
}

// law: disjointness + union-equivalence to the reference construction, over a
// sweep of boundary configurations (every subset of the 6 faces being CF).
fn check_laws<const D: usize>(allocated: &Domain<D>, interior: &Domain<D>) {
    for mask in 0u32..(1 << (2 * D)) {
        let mut b = Boundaries::<D>::uniform(BoundaryType::Outflow);
        for s in 0..(2 * D) {
            if mask & (1 << s) != 0 {
                b.0[s / 2][s % 2] = BoundaryType::CoarseFine;
            }
        }
        let new = cf_ghost_slabs(allocated, interior, &b);
        let old = old_overlapping_slabs(allocated, interior, &b);

        assert_disjoint(&new);

        // disjoint => union volume is exactly the sum of box volumes.
        let new_vol: usize = new.iter().map(|d| d.volume()).sum();
        let new_cells = cell_set(&new);
        assert_eq!(
            new_vol,
            new_cells.len(),
            "mask {mask:#b}: boxes not disjoint by volume"
        );

        // union-equivalence: the disjoint partition covers the same cells
        // the overlapping construction did.
        assert_eq!(
            new_cells,
            cell_set(&old),
            "mask {mask:#b}: disjoint slabs cover a different cell set than the oracle"
        );
    }
}

#[test]
fn cf_slabs_1d_cf_lo_face() {
    // interior [6, 14), 3 ghosts each side; lo face CF, hi face physical.
    let allocated = Domain::new([Space {
        name: "i",
        lo: 3,
        hi: 17,
    }]);
    let interior = Domain::new([Space {
        name: "i",
        lo: 6,
        hi: 14,
    }]);
    let mut b = Boundaries::<1>::uniform(BoundaryType::Outflow);
    b.0[0][0] = BoundaryType::CoarseFine;
    let slabs = cf_ghost_slabs(&allocated, &interior, &b);
    assert_eq!(slabs.len(), 1);
    assert_eq!((slabs[0].spaces[0].lo, slabs[0].spaces[0].hi), (3, 6));
}

#[test]
fn cf_slabs_laws_2d() {
    let allocated = Domain::new([
        Space {
            name: "i",
            lo: -3,
            hi: 17,
        },
        Space {
            name: "j",
            lo: -3,
            hi: 17,
        },
    ]);
    let interior = Domain::new([
        Space {
            name: "i",
            lo: 0,
            hi: 14,
        },
        Space {
            name: "j",
            lo: 0,
            hi: 14,
        },
    ]);
    check_laws(&allocated, &interior);
}

#[test]
fn cf_slabs_laws_3d() {
    let allocated = Domain::new([
        Space {
            name: "i",
            lo: -2,
            hi: 10,
        },
        Space {
            name: "j",
            lo: -2,
            hi: 10,
        },
        Space {
            name: "k",
            lo: -2,
            hi: 10,
        },
    ]);
    let interior = Domain::new([
        Space {
            name: "i",
            lo: 0,
            hi: 8,
        },
        Space {
            name: "j",
            lo: 0,
            hi: 8,
        },
        Space {
            name: "k",
            lo: 0,
            hi: 8,
        },
    ]);
    check_laws(&allocated, &interior);
}

// the prolongable band: a fine cell reads its parent cell +/- the order's reach,
// so a parent spanning [-2, 34) with a ppm reach of 2 feeds fine cells [0, 64).
// a slab inside the band survives whole; one that runs past it loses the overhang;
// one entirely outside it drops.
#[test]
fn prolongable_band_is_the_parent_cells_the_stencil_can_reach() {
    let parent = Domain::new([Space {
        name: "i",
        lo: -2,
        hi: 34,
    }]);
    let slab = |lo, hi| Domain::new([Space { name: "i", lo, hi }]);

    let inside = clip_to_prolongable(&slab(10, 20), &parent, ProlongOrder::Ppm).unwrap();
    assert_eq!((inside.spaces[0].lo, inside.spaces[0].hi), (10, 20));

    let over = clip_to_prolongable(&slab(60, 70), &parent, ProlongOrder::Ppm).unwrap();
    assert_eq!((over.spaces[0].lo, over.spaces[0].hi), (60, 64));

    let under = clip_to_prolongable(&slab(-6, 4), &parent, ProlongOrder::Ppm).unwrap();
    assert_eq!((under.spaces[0].lo, under.spaces[0].hi), (0, 4));

    assert!(clip_to_prolongable(&slab(64, 72), &parent, ProlongOrder::Ppm).is_none());

    // a shorter stencil reaches further: plm gives back two more fine cells per side.
    let plm = clip_to_prolongable(&slab(60, 70), &parent, ProlongOrder::Plm).unwrap();
    assert_eq!((plm.spaces[0].lo, plm.spaces[0].hi), (60, 66));
}

#[test]
fn cf_slabs_fully_embedded_is_the_disjoint_shell_and_strictly_smaller() {
    // every face coarse-fine: the shell is exactly allocated\interior,
    // tiled by 3^D-1 disjoint boxes, and strictly fewer cells than an
    // overlapping construction (the measured ~19% win on binary_disk).
    let ng = 3isize;
    let n = 24isize;
    let allocated = Domain::new(std::array::from_fn::<_, 3, _>(|a| Space {
        name: ["i", "j", "k"][a],
        lo: -ng,
        hi: n + ng,
    }));
    let interior = Domain::new(std::array::from_fn::<_, 3, _>(|a| Space {
        name: ["i", "j", "k"][a],
        lo: 0,
        hi: n,
    }));
    let b = Boundaries::<3>::uniform(BoundaryType::CoarseFine);

    let new = cf_ghost_slabs(&allocated, &interior, &b);
    assert_disjoint(&new);
    // minimal partition: one box per coarse-fine face (2*D), fewer dispatches than
    // the 3^D-1 maximal split for the same disjoint shell.
    assert_eq!(new.len(), 2 * 3, "shell should tile into 2*D = 6 boxes");

    let new_vol: usize = new.iter().map(|d| d.volume()).sum();
    assert_eq!(new_vol, allocated.volume() - interior.volume());

    // the overlapping-slab decomposition sums to more cells than the disjoint shell —
    // that gap is the redundant edge/corner prolongation the disjoint shell avoids.
    let old_vol: usize = old_overlapping_slabs(&allocated, &interior, &b)
        .iter()
        .map(|d| d.volume())
        .sum();
    assert!(
        old_vol > new_vol,
        "expected overlap: old {old_vol} > new {new_vol}"
    );
    // 30^3 - 24^3 = 13176 disjoint, 6*3*30^2 = 16200 overlapping.
    assert_eq!(new_vol, 13176);
    assert_eq!(old_vol, 16200);
}
