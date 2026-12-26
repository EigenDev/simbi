// =============================================================================
// tests.rs
//
// domain checks.
//
// usage:
//   cargo test -p symbi-algebra --lib tests::
// =============================================================================

use super::*;

#[test]
fn test_domain_basics() {
    let i = index("i");
    let j = index("j");
    let d = domain([i.over(10), j.over(20)]);
    assert_eq!(d.rank(), 2);
    assert_eq!(d.shape(), [10, 20]);
    assert_eq!(d.volume(), 200);
}

#[test]
fn test_unique_ids() {
    let d1 = domain([index("x").over(5)]);
    let d2 = domain([index("x").over(5)]);
    assert_ne!(d1.id, d2.id);
}

#[test]
#[should_panic(expected = "duplicate space name")]
fn test_duplicate_space_panics() {
    let i = index("i");
    domain([i.over(10), i.over(20)]);
}

#[test]
fn test_index_over_tuple() {
    let d = domain([index("i").over((2, 10))]);
    assert_eq!(d.shape(), [8]);
    assert_eq!(d.spaces[0].lo, 2);
    assert_eq!(d.spaces[0].hi, 10);
}

#[test]
fn test_index_over_shorthand() {
    let d = domain([index("i").over(10)]);
    assert_eq!(d.shape(), [10]);
    assert_eq!(d.spaces[0].lo, 0);
    assert_eq!(d.spaces[0].hi, 10);
}

#[test]
fn test_contract() {
    let d = domain([index("i").over(100), index("j").over(200)]);
    let c = d.contract(2);
    assert_eq!(c.spaces[0].lo, 2);
    assert_eq!(c.spaces[0].hi, 98);
    assert_eq!(c.spaces[1].lo, 2);
    assert_eq!(c.spaces[1].hi, 198);
    assert_eq!(c.shape(), [96, 196]);
}

#[test]
fn test_negative_domain() {
    let d = domain([index("i").over((-2_isize, 102_isize))]);
    assert_eq!(d.shape(), [104]);
    assert_eq!(d.spaces[0].lo, -2);
    assert_eq!(d.spaces[0].hi, 102);
    let c = d.contract(2);
    assert_eq!(c.spaces[0].lo, 0);
    assert_eq!(c.spaces[0].hi, 100);
    assert_eq!(c.shape(), [100]);
}

#[test]
#[should_panic(expected = "empty space")]
fn test_contract_past_half_panics() {
    // size-2 axis contracted by 2 yields lo=2, hi=-2 (hi < lo). without the
    // construction guard, Space::size casts the negative isize to ~1.8e19,
    // poisoning every allocation-sizing path. the guard in Domain::new must
    // reject it at construction.
    let d = domain([index("i").over(2)]);
    d.contract(2);
}

#[test]
fn test_strides_1d() {
    let d = domain([index("i").over(10)]);
    assert_eq!(d.strides(), &[1]);
}

#[test]
fn test_strides_2d() {
    // shape [3, 4]: axis 0 fastest (stride 1), axis 1 stride = N_axis_0 = 3.
    let d = domain([index("i").over(3), index("j").over(4)]);
    assert_eq!(d.strides(), &[1, 3]);
}

#[test]
fn test_strides_3d() {
    // shape [2, 3, 4]: axis 0 stride 1, axis 1 = 2, axis 2 = 2*3 = 6.
    let d = domain([index("i").over(2), index("j").over(3), index("k").over(4)]);
    assert_eq!(d.strides(), &[1, 2, 6]);
}

#[test]
fn test_flat_index_1d() {
    let d = domain([index("i").over(10)]);
    assert_eq!(d.flat_index([0]), 0);
    assert_eq!(d.flat_index([5]), 5);
    assert_eq!(d.flat_index([9]), 9);
}

#[test]
fn test_flat_index_2d() {
    // shape [3, 4], strides [1, 3]: flat = i*1 + j*3.
    let d = domain([index("i").over(3), index("j").over(4)]);
    assert_eq!(d.flat_index([0, 0]), 0);
    assert_eq!(d.flat_index([1, 0]), 1); // step in axis 0 -> +1 (fastest)
    assert_eq!(d.flat_index([0, 1]), 3); // step in axis 1 -> +3
    assert_eq!(d.flat_index([2, 3]), 11);
}

#[test]
fn test_flat_index_with_offset() {
    let d = domain([
        index("i").over((-2_isize, 3_isize)),
        index("j").over((5_isize, 9_isize)),
    ]);
    // shape [5, 4], strides [1, 5]
    assert_eq!(d.strides(), &[1, 5]);
    assert_eq!(d.flat_index([-2, 5]), 0);
    assert_eq!(d.flat_index([-1, 5]), 1); // step axis 0
    assert_eq!(d.flat_index([-2, 6]), 5); // step axis 1
    assert_eq!(d.flat_index([2, 8]), 19); // (2-(-2))*1 + (8-5)*5 = 4 + 15
}

#[test]
fn test_unflatten_1d() {
    let d = domain([index("i").over(10)]);
    assert_eq!(d.unflatten(0), [0]);
    assert_eq!(d.unflatten(5), [5]);
    assert_eq!(d.unflatten(9), [9]);
}

#[test]
fn test_unflatten_2d() {
    // shape [3, 4], strides [1, 3]: flat = i + j*3.
    let d = domain([index("i").over(3), index("j").over(4)]);
    assert_eq!(d.unflatten(0), [0, 0]);
    assert_eq!(d.unflatten(1), [1, 0]); // step axis 0
    assert_eq!(d.unflatten(3), [0, 1]); // step axis 1
    assert_eq!(d.unflatten(11), [2, 3]);
}

#[test]
fn test_unflatten_with_offset() {
    // shape [5, 4], strides [1, 5]: flat = (i+2) + (j-5)*5.
    let d = domain([
        index("i").over((-2_isize, 3_isize)),
        index("j").over((5_isize, 9_isize)),
    ]);
    assert_eq!(d.unflatten(0), [-2, 5]);
    assert_eq!(d.unflatten(1), [-1, 5]);
    assert_eq!(d.unflatten(5), [-2, 6]);
    assert_eq!(d.unflatten(19), [2, 8]);
}

#[test]
fn test_flat_index_unflatten_roundtrip() {
    let d = domain([index("i").over(3), index("j").over(4), index("k").over(5)]);
    for flat in 0..d.volume() {
        let point: [isize; 3] = d.unflatten(flat);
        assert_eq!(
            d.flat_index(point),
            flat,
            "roundtrip failed for flat={}",
            flat
        );
    }
}

#[test]
fn test_contract_preserves_strides() {
    let d = domain([index("i").over(100), index("j").over(200)]);
    let c = d.contract(2);
    // contracted shape [96, 196]: physical-x-fastest -> strides [1, 96].
    assert_eq!(c.strides(), &[1, 96]);
}

#[test]
fn test_slab_2d() {
    let d = domain([index("i").over(10), index("j").over(20)]);
    let s = d.slab(0, (2, 5));
    assert_eq!(s.spaces[0].lo, 2);
    assert_eq!(s.spaces[0].hi, 5);
    assert_eq!(s.spaces[1].lo, 0);
    assert_eq!(s.spaces[1].hi, 20);
    assert_eq!(s.shape(), [3, 20]);
}

#[test]
fn test_slab_3d_axis_2() {
    let d = domain([
        index("i").over(10),
        index("j").over(10),
        index("k").over(10),
    ]);
    let s = d.slab(2, (0, 2));
    assert_eq!(s.spaces[0].lo, 0);
    assert_eq!(s.spaces[0].hi, 10);
    assert_eq!(s.spaces[2].lo, 0);
    assert_eq!(s.spaces[2].hi, 2);
    assert_eq!(s.shape(), [10, 10, 2]);
}

#[test]
fn test_intersect_2d() {
    let a = domain([index("i").over((0, 10)), index("j").over((0, 20))]);
    let b = domain([index("i").over((3, 15)), index("j").over((5, 12))]);
    let c = a.intersect(&b);
    assert_eq!(c.spaces[0].lo, 3);
    assert_eq!(c.spaces[0].hi, 10);
    assert_eq!(c.spaces[1].lo, 5);
    assert_eq!(c.spaces[1].hi, 12);
}

#[test]
#[should_panic(expected = "empty result")]
fn test_intersect_empty_panics() {
    let a = domain([index("i").over((0, 5))]);
    let b = domain([index("i").over((10, 20))]);
    a.intersect(&b);
}

#[test]
fn test_hull_2d() {
    let a = domain([index("i").over((2, 5)), index("j").over((3, 7))]);
    let b = domain([index("i").over((0, 8)), index("j").over((5, 10))]);
    let c = a.hull(&b);
    assert_eq!(c.spaces[0].lo, 0);
    assert_eq!(c.spaces[0].hi, 8);
    assert_eq!(c.spaces[1].lo, 3);
    assert_eq!(c.spaces[1].hi, 10);
}

#[test]
fn test_boundary_lo() {
    let d = domain([index("i").over((-2, 102)), index("j").over(100)]);
    let b = d.boundary(0, Side::Lo, 2);
    assert_eq!(b.spaces[0].lo, -2);
    assert_eq!(b.spaces[0].hi, 0);
    assert_eq!(b.spaces[1].lo, 0);
    assert_eq!(b.spaces[1].hi, 100);
}

#[test]
fn test_boundary_hi() {
    let d = domain([index("i").over((-2, 102)), index("j").over(100)]);
    let b = d.boundary(0, Side::Hi, 2);
    assert_eq!(b.spaces[0].lo, 100);
    assert_eq!(b.spaces[0].hi, 102);
    assert_eq!(b.spaces[1].lo, 0);
    assert_eq!(b.spaces[1].hi, 100);
}

#[test]
fn test_contract_axis() {
    let d = domain([index("i").over(100), index("j").over(200)]);
    let c = d.contract_axis(0, 3);
    assert_eq!(c.spaces[0].lo, 3);
    assert_eq!(c.spaces[0].hi, 97);
    assert_eq!(c.spaces[1].lo, 0);
    assert_eq!(c.spaces[1].hi, 200);
}

#[test]
fn test_contains() {
    let d = domain([index("i").over((-2, 5)), index("j").over((3, 10))]);
    assert!(d.contains([-2, 3]));
    assert!(d.contains([4, 9]));
    assert!(!d.contains([5, 3]));
    assert!(!d.contains([-2, 10]));
    assert!(!d.contains([-3, 5]));
}

#[test]
fn test_extend() {
    let d = domain([index("i").over(10), index("j").over(20)]);
    // extend axis 0 by 1 on right
    let e = d.extend(0, 0, 1);
    assert_eq!(e.spaces[0].lo, 0);
    assert_eq!(e.spaces[0].hi, 11);
    assert_eq!(e.spaces[1].hi, 20); // unchanged
}

#[test]
fn test_extend_both_sides() {
    let d = domain([index("i").over(10)]);
    let e = d.extend(0, -2, 3);
    assert_eq!(e.spaces[0].lo, -2);
    assert_eq!(e.spaces[0].hi, 13);
    assert_eq!(e.shape(), [15]);
}

#[test]
fn test_expand() {
    let d = domain([index("i").over(10), index("j").over(20)]);
    let e = d.expand(1, 1);
    assert_eq!(e.spaces[0].lo, 0);
    assert_eq!(e.spaces[0].hi, 10); // unchanged
    assert_eq!(e.spaces[1].lo, -1);
    assert_eq!(e.spaces[1].hi, 21);
}

#[test]
fn test_ct_face_domain() {
    // face domain: one extra cell in normal direction
    let interior = domain([
        index("i").over(64),
        index("j").over(64),
        index("k").over(64),
    ]);
    let x_face = interior.extend(0, 0, 1);
    assert_eq!(x_face.shape(), [65, 64, 64]);
    let y_face = interior.extend(1, 0, 1);
    assert_eq!(y_face.shape(), [64, 65, 64]);
}

#[test]
fn test_ct_edge_domain() {
    // edge domain: extra in both transverse directions
    let interior = domain([
        index("i").over(64),
        index("j").over(64),
        index("k").over(64),
    ]);
    // E_x at x-edges: extra in y and z
    let x_edge = interior.extend(1, 0, 1).extend(2, 0, 1);
    assert_eq!(x_edge.shape(), [64, 65, 65]);
    // E_z at z-edges: extra in x and y
    let z_edge = interior.extend(0, 0, 1).extend(1, 0, 1);
    assert_eq!(z_edge.shape(), [65, 65, 64]);
}

#[test]
fn test_ct_mhd_flux_domain() {
    // MHD flux domain: face + transverse ghost expansion
    let interior = domain([
        index("i").over(64),
        index("j").over(64),
        index("k").over(64),
    ]);
    // flux[0] (x-face): +1 in x, +1 ghost on each side of y and z
    let x_flux = interior.extend(0, 0, 1).expand(1, 1).expand(2, 1);
    assert_eq!(x_flux.shape(), [65, 66, 66]);
    assert_eq!(x_flux.spaces[1].lo, -1);
    assert_eq!(x_flux.spaces[1].hi, 65);
}

#[test]
fn test_3d_ghost_zone_workflow() {
    // typical 3D ghost zone decomposition
    let ng = 2_isize;
    let n = 100_isize;
    let dom = domain([
        index("i").over((-ng, n + ng)),
        index("j").over((-ng, n + ng)),
        index("k").over((-ng, n + ng)),
    ]);

    let interior = dom.contract(ng);
    assert_eq!(interior.spaces[0].lo, 0);
    assert_eq!(interior.spaces[0].hi, n);

    // x-left ghost slab
    let x_lo = dom.boundary(0, Side::Lo, ng);
    assert_eq!(x_lo.shape(), [2, 104, 104]);

    // x-left face (full y-z extent, 1 cell thick at interior boundary)
    let x_lo_face = dom.slab(0, (0, 1));
    assert_eq!(x_lo_face.shape(), [1, 104, 104]);

    // corner: intersection of x-lo and y-lo ghost slabs
    let y_lo = dom.boundary(1, Side::Lo, ng);
    let corner = x_lo.intersect(&y_lo);
    assert_eq!(corner.shape(), [2, 2, 104]);
}

#[test]
fn test_overlaps() {
    let a = domain([index("i").over((0, 10))]);
    let b = domain([index("i").over((5, 15))]);
    let c = domain([index("i").over((10, 20))]);
    assert!(a.overlaps(&b));
    assert!(!a.overlaps(&c)); // touching but not overlapping
}

#[test]
fn test_difference_1d() {
    // [0, 10) \ [2, 8) = [0, 2) + [8, 10)
    let full = domain([index("i").over((0, 10))]);
    let inner = domain([index("i").over((2, 8))]);
    let diff = full.difference(&inner);
    assert_eq!(diff.len(), 2);
    let total: usize = diff.iter().map(|d| d.volume()).sum();
    assert_eq!(total, 4); // 2 + 2
}

#[test]
fn test_difference_no_overlap() {
    let a = domain([index("i").over((0, 5))]);
    let b = domain([index("i").over((10, 20))]);
    let diff = a.difference(&b);
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].volume(), 5);
}

#[test]
fn test_difference_full_cover() {
    let a = domain([index("i").over((2, 8))]);
    let b = domain([index("i").over((0, 10))]);
    let diff = a.difference(&b);
    assert_eq!(diff.len(), 0);
}

#[test]
fn test_difference_2d_ghost_zones() {
    // 2D domain with 2-cell ghost layer
    let ng = 2_isize;
    let n = 10_isize;
    let full = domain([
        index("i").over((-ng, n + ng)),
        index("j").over((-ng, n + ng)),
    ]);
    let interior = full.contract(ng);
    let ghosts = full.difference(&interior);

    // 3^2 - 1 = 8 regions (4 faces + 4 corners)
    assert_eq!(ghosts.len(), 8);

    // total ghost volume = full - interior
    let ghost_vol: usize = ghosts.iter().map(|d| d.volume()).sum();
    assert_eq!(ghost_vol, full.volume() - interior.volume());
}

#[test]
fn test_difference_3d_ghost_zones() {
    // 3D domain with 2-cell ghost layer
    let ng = 2_isize;
    let n = 10_isize;
    let full = domain([
        index("i").over((-ng, n + ng)),
        index("j").over((-ng, n + ng)),
        index("k").over((-ng, n + ng)),
    ]);
    let interior = full.contract(ng);
    let ghosts = full.difference(&interior);

    // 3^3 - 1 = 26 regions (6 faces + 12 edges + 8 corners)
    assert_eq!(ghosts.len(), 26);

    // volume conservation
    let ghost_vol: usize = ghosts.iter().map(|d| d.volume()).sum();
    assert_eq!(ghost_vol, full.volume() - interior.volume());
}
