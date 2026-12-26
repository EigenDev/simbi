// =============================================================================
// partition_tests.rs
//
// check tile layout and seam scheduling on uniform and ragged cuts.
//
// usage:
//   cargo test -p symbi-sim --lib decomp::partition_tests
// =============================================================================

use super::{Partition, PolarSeam, Schedule, Topology, decompose_grid, unflatten};
use symbi_algebra::Side;

#[test]
fn partition_uniform_round_trips_counts_and_ranges() {
    let p = Partition::uniform([64usize, 32, 16], [4, 2, 1]).unwrap();
    assert_eq!(p.counts(), [4, 2, 1]);
    assert_eq!(p.n_tiles(), 8);
    assert!(p.is_uniform());
    assert_eq!(p.tile_range(0, 0), (0, 16));
    assert_eq!(p.tile_range(0, 3), (48, 16));
    assert_eq!(p.tile_range(1, 1), (16, 16));
    assert_eq!(p.tile_range(2, 0), (0, 16));
    assert_eq!(p.tile_extents([2, 0, 0]), [(32, 16), (0, 16), (0, 16)]);
}

#[test]
fn partition_auto_matches_the_heuristic() {
    let p = Partition::auto([64usize, 64, 64], 8).unwrap();
    assert_eq!(p.counts(), decompose_grid([64, 64, 64], 8).unwrap());
    assert!(p.is_uniform());
}

#[test]
fn partition_explicit_carries_ragged_tiles() {
    let p = Partition::explicit([64usize], [vec![8, 24]]).unwrap();
    assert_eq!(p.counts(), [3]);
    assert!(!p.is_uniform());
    let sizes: Vec<usize> = (0..3).map(|i| p.tile_range(0, i).1).collect();
    assert_eq!(sizes, vec![8, 16, 40]);
    assert_eq!(sizes.iter().sum::<usize>(), 64);
}

#[test]
fn partition_explicit_refuses_disordered_or_exterior_cuts() {
    assert!(Partition::explicit([64usize], [vec![24, 8]]).is_err());
    assert!(Partition::explicit([64usize], [vec![8, 8]]).is_err());
    assert!(Partition::explicit([64usize], [vec![0]]).is_err());
    assert!(Partition::explicit([64usize], [vec![64]]).is_err());
}

// the gather path's constructor: tile sizes -> cuts. a 2x2 grid of tiles 13/19 by
// 7/25 recovers exactly the partition that produced those sizes.
// the pass structure: axis 0's legs run first and clip their transverse extent back to
// the interior on the still-unexchanged axis 1, then axis 1's legs keep their full
// extent, which is how a corner value reaches its diagonal neighbor without a diagonal
// transfer. on a 2x2 grid that is two legs per axis.
#[test]
fn schedule_orders_axes_and_clips_the_axes_still_to_come() {
    let sched = Schedule::open([2usize, 2], 2);
    let legs = sched.legs();
    assert_eq!(legs.len(), 4);
    assert_eq!(sched.reach(), 2);
    assert_eq!(sched.n_tiles(), 4);

    let axis0: Vec<_> = legs.iter().filter(|l| l.axis == 0).collect();
    let axis1: Vec<_> = legs.iter().filter(|l| l.axis == 1).collect();
    assert_eq!(axis0.len(), 2);
    assert_eq!(axis1.len(), 2);
    assert!(
        legs[..2].iter().all(|l| l.axis == 0),
        "axis 0 legs come first"
    );
    // on the open grid each axis-0 leg's tile pair has one cut side on axis 1 and one
    // outer side: the cut side clips, the outer side keeps its ghosts.
    for l in &axis0 {
        let tc = unflatten(l.lo, [2usize, 2]);
        assert_eq!(l.clip, [[false, false], [tc[1] > 0, tc[1] + 1 < 2]]);
    }
    assert!(axis1.iter().all(|l| l.clip == [[false; 2]; 2]));

    // tile pairs across the axis-0 cut: (0,0)-(1,0) and (0,1)-(1,1).
    let pairs: Vec<_> = axis0.iter().map(|l| (l.lo, l.hi)).collect();
    assert_eq!(pairs, vec![(0, 2), (1, 3)]);
}

// an uncut axis contributes nothing, and a single tile has no legs at all.
#[test]
fn schedule_of_an_uncut_grid_is_empty() {
    assert!(Schedule::open([1usize, 1], 2).legs().is_empty());
    let one_cut = Schedule::open([3usize, 1], 2);
    assert_eq!(one_cut.legs().len(), 2);
    assert!(one_cut.legs().iter().all(|l| l.axis == 0));
}

// the antipodal legs of a polar seam on equal azimuth slabs: with four slabs of two cells
// over an eight-cell period, every pole tile reads the slab two tiles on, whole, on both
// poles, and the legs run in the mirror axis's pass with the azimuth clipped.
#[test]
fn a_polar_seam_on_equal_slabs_pairs_each_tile_with_its_antipode() {
    let counts = [1usize, 2, 4];
    let seam = PolarSeam {
        mirror: 1,
        sides: [true, true],
        azimuth: 2,
        slabs: vec![2, 2, 2, 2],
    };
    let sched = Schedule::derive_with_seam(
        counts,
        2,
        &Topology::wrapping([false, false, true]),
        Some(seam),
    );
    let legs = sched.polar_legs();
    assert_eq!(legs.len(), 8, "one leg per pole tile per side");
    for leg in legs {
        let dst = unflatten(leg.dst, counts);
        let src = unflatten(leg.src, counts);
        assert_eq!(src[2], (dst[2] + 2) % 4, "the antipode is two slabs on");
        assert_eq!(
            src[1], dst[1],
            "the source shares the pole tile's mirror-axis index"
        );
        assert_eq!(
            (leg.dst_lo, leg.src_lo, leg.len),
            (0, 0, 2),
            "a whole slab moves"
        );
        assert_eq!(
            leg.clip,
            [[false; 2], [false; 2], [true; 2]],
            "the wrapping azimuth is still to come"
        );
        let expect_side = if dst[1] == 0 { Side::Lo } else { Side::Hi };
        assert_eq!(leg.side, expect_side);
    }
    assert_eq!(sched.polar_bands().len(), 8);
}

// uneven cuts: slabs of 3, 2, 3 over eight cells. the first slab [0, 3) reads [4, 7),
// which lies in the second slab's last cell and the third slab's first two, so its band
// comes from two sources; the last slab [5, 8) reads [1, 4), inside the first slab.
#[test]
fn a_polar_seam_on_uneven_slabs_splits_the_band_across_its_sources() {
    let counts = [1usize, 1, 3];
    let seam = PolarSeam {
        mirror: 1,
        sides: [true, false],
        azimuth: 2,
        slabs: vec![3, 2, 3],
    };
    let sched = Schedule::derive_with_seam(
        counts,
        2,
        &Topology::wrapping([false, false, true]),
        Some(seam),
    );
    let mut legs: Vec<(usize, usize, isize, isize, isize)> = sched
        .polar_legs()
        .iter()
        .map(|l| (l.dst, l.src, l.dst_lo, l.src_lo, l.len))
        .collect();
    legs.sort();
    assert_eq!(
        legs,
        vec![
            (0, 1, 0, 1, 1),
            (0, 2, 1, 0, 2),
            (1, 2, 0, 2, 1),
            (1, 0, 1, 0, 1),
            (2, 0, 0, 1, 2),
            (2, 1, 2, 0, 1),
        ]
        .into_iter()
        .map(|(d, s, dl, sl, n)| (d, s, dl, sl, n))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
    );
    assert!(sched.polar_legs().iter().all(|l| l.side == Side::Lo));
}

// an uncut azimuth leaves the half-turn to the tile's own fill.
#[test]
fn a_polar_seam_on_an_uncut_azimuth_adds_no_legs() {
    let seam = PolarSeam {
        mirror: 1,
        sides: [true, true],
        azimuth: 2,
        slabs: vec![8],
    };
    let sched = Schedule::derive_with_seam([2usize, 1, 1], 2, &Topology::open(), Some(seam));
    assert!(sched.polar_legs().is_empty());
    assert!(sched.polar_bands().is_empty());
}

// a periodic axis closes the ring: the last tile's hi ghosts come from the first tile,
// which an open axis leaves to the physical boundary fill.
#[test]
fn a_periodic_axis_carries_the_wrap_leg() {
    let open = Schedule::open([3usize], 2);
    assert_eq!(
        open.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
        vec![(0, 1), (1, 2)]
    );
    let ring = Schedule::derive([3usize], 2, &Topology::wrapping([true]));
    assert_eq!(
        ring.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
        vec![(0, 1), (1, 2), (2, 0)]
    );
    // two tiles on a ring still need both seams: the shared cut and the wrap.
    let pair = Schedule::derive([2usize], 2, &Topology::wrapping([true]));
    assert_eq!(
        pair.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
        vec![(0, 1), (1, 0)]
    );
    // one tile wraps onto itself through its own boundary fill, so it carries no leg.
    assert!(
        Schedule::derive([1usize], 2, &Topology::wrapping([true]))
            .legs()
            .is_empty()
    );
}

#[test]
fn partition_from_tile_sizes_recovers_ragged_cuts() {
    let want = Partition::explicit([32usize, 32], [vec![13], vec![7]]).unwrap();
    let counts = want.counts();
    let got = Partition::from_tile_sizes([32usize, 32], counts, |flat, ax| {
        want.tile_extents(unflatten(flat, counts))[ax].1
    })
    .unwrap();
    assert_eq!(got.counts(), counts);
    for flat in 0..got.n_tiles() {
        let tc = unflatten(flat, counts);
        assert_eq!(got.tile_extents(tc), want.tile_extents(tc));
    }
}

// reading a partition off a tile grid without being told the global extent: the widths
// sum to it. this is what the tracer subsystem uses, where only the tiles are in hand.
#[test]
fn partition_of_tiles_derives_the_global_extent() {
    let want = Partition::explicit([32usize, 32], [vec![13], vec![7]]).unwrap();
    let counts = want.counts();
    let got = Partition::of_tiles(counts, |flat, ax| {
        want.tile_extents(unflatten(flat, counts))[ax].1
    })
    .unwrap();
    assert_eq!(got.n_cells(), [32, 32]);
    assert_eq!(got.counts(), counts);
    for flat in 0..got.n_tiles() {
        let tc = unflatten(flat, counts);
        assert_eq!(got.tile_extents(tc), want.tile_extents(tc));
    }
}

// locating a cell's tile by the cuts, which dividing by one tile's width gets wrong the
// moment the tiles differ: cells 0..13 belong to tile 0 and 13..32 to tile 1, where
// `cell / 13` would send cell 26 to a tile 2 that does not exist.
#[test]
fn tile_of_locates_a_cell_in_unequal_tiles() {
    let ragged = Partition::explicit([32usize], [vec![13]]).unwrap();
    assert_eq!(ragged.tile_of([0]), [0]);
    assert_eq!(ragged.tile_of([12]), [0]);
    assert_eq!(
        ragged.tile_of([13]),
        [1],
        "the cut cell opens the next tile"
    );
    assert_eq!(ragged.tile_of([26]), [1]);
    assert_eq!(ragged.tile_of([31]), [1]);
    // every cell lands in the tile whose extent contains it, for any cut list.
    let three = Partition::explicit([64usize], [vec![19, 37]]).unwrap();
    for cell in 0..64usize {
        let tc = three.tile_of([cell]);
        let (start, size) = three.tile_range(0, tc[0]);
        assert!(
            (start..start + size).contains(&cell),
            "cell {cell} placed in tile {tc:?} spanning [{start}, {})",
            start + size
        );
    }
}

// a tiling that leaves cells uncovered, and one whose tiles disagree on a slab width,
// are both refused: either would gather cells to the wrong global offsets.
#[test]
fn partition_from_tile_sizes_refuses_a_tiling_that_does_not_cover() {
    assert!(Partition::from_tile_sizes([32usize], [2], |flat, _| [13, 13][flat]).is_err());
    // tile [1, 1] claims 13 cells along axis 0 where its slab spans 19
    let ragged_slab = |flat: usize, ax: usize| match ax {
        0 => [13, 13, 19, 13][flat],
        _ => 16,
    };
    assert!(Partition::from_tile_sizes([32usize, 32], [2, 2], ragged_slab).is_err());
}

#[test]
fn partition_uniform_refuses_indivisible_axes() {
    assert!(Partition::uniform([63usize], [2]).is_err());
    assert!(Partition::uniform([64usize], [0]).is_err());
}

#[test]
fn decompose_one_part_is_monolithic() {
    assert_eq!(decompose_grid([64usize], 1).unwrap(), [1]);
    assert_eq!(decompose_grid([64usize, 32], 1).unwrap(), [1, 1]);
}

#[test]
fn decompose_cuts_longest_axis_first() {
    assert_eq!(decompose_grid([64usize], 2).unwrap(), [2]);
    assert_eq!(decompose_grid([64usize, 64], 2).unwrap(), [2, 1]);
    assert_eq!(decompose_grid([64usize, 64], 4).unwrap(), [2, 2]);
    assert_eq!(decompose_grid([64usize, 64, 64], 8).unwrap(), [2, 2, 2]);
    // products always equal the part count.
    for parts in [2usize, 4, 8, 16] {
        let c = decompose_grid([64usize, 64, 64], parts).unwrap();
        assert_eq!(c.iter().product::<usize>(), parts);
    }
}

#[test]
fn decompose_respects_divisibility() {
    // 48 = 16*3, evenly splittable into 16 along one axis.
    assert_eq!(decompose_grid([48usize], 16).unwrap(), [16]);
    // every per-axis count must divide its axis: each tile gets whole cells.
    let c = decompose_grid([96usize, 48], 12).unwrap();
    assert_eq!(c.iter().product::<usize>(), 12);
    assert_eq!(96 % c[0], 0);
    assert_eq!(48 % c[1], 0);
}

#[test]
fn decompose_errors_when_indivisible() {
    // 3 divides neither 100-cell axis.
    assert!(decompose_grid([100usize, 100], 3).is_err());
    // 16 tiles cannot fit on an 8-cell axis.
    assert!(decompose_grid([8usize], 16).is_err());
}
