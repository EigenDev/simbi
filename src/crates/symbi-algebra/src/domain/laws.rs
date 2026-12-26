// =============================================================================
// laws.rs
//
// domain checks.
//
// usage:
//   cargo test -p symbi-algebra --lib laws::
// =============================================================================

use super::*;
use std::collections::HashSet;

// ground truth: a domain denotes its set of integer cells.
fn cells<const R: usize>(d: &Domain<R>) -> HashSet<[isize; R]> {
    d.iter().collect()
}

// deterministic splitmix-style prng — no external dep, no Date/rand (which
// the workspace forbids in build-affecting code). boxes live in a small
// coordinate window so the cell-set checks stay cheap while still exercising
// disjoint / overlapping / nested / touching configurations.
struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn in_range(&mut self, lo: isize, hi: isize) -> isize {
        lo + (self.bits() % ((hi - lo) as u64)) as isize
    }
    // a box with each axis lo in [-4, 4) and size in [1, 5).
    fn box_r<const R: usize>(&mut self, names: [&'static str; R]) -> Domain<R> {
        Domain::new(std::array::from_fn(|a| {
            let lo = self.in_range(-4, 4);
            let size = self.in_range(1, 5);
            Space {
                name: names[a],
                lo,
                hi: lo + size,
            }
        }))
    }
    fn point_near<const R: usize>(&mut self) -> [isize; R] {
        std::array::from_fn(|_| self.in_range(-6, 10))
    }
}

const N3: [&str; 3] = ["i", "j", "k"];
const N2: [&str; 2] = ["i", "j"];
const ITERS: usize = 4000;

// axiom: intersect == set meet (when non-empty), commutative, idempotent.
#[test]
fn intersect_is_set_meet() {
    let mut rng = Rng(0x1234_5678);
    for _ in 0..ITERS {
        let a = rng.box_r(N3);
        let b = rng.box_r(N3);
        // idempotent on every box.
        assert_eq!(cells(&a.intersect(&a)), cells(&a));
        if a.overlaps(&b) {
            let m = a.intersect(&b);
            assert_eq!(cells(&m), &cells(&a) & &cells(&b), "intersect != set meet");
            // commutative.
            assert_eq!(cells(&m), cells(&b.intersect(&a)));
            // meet is a lower bound: m is contained in a and in b.
            assert!(cells(&m).is_subset(&cells(&a)));
            assert!(cells(&m).is_subset(&cells(&b)));
        } else {
            // disjoint boxes have empty intersection — and `overlaps` agrees
            // with the set predicate exactly.
            assert!(
                (&cells(&a) & &cells(&b)).is_empty(),
                "overlaps() lied: sets DO meet"
            );
        }
    }
}

// axiom: hull is the box-lattice join — least box containing both operands.
#[test]
fn hull_is_least_upper_bound() {
    let mut rng = Rng(0xA1B2_C3D4);
    for _ in 0..ITERS {
        let a = rng.box_r(N3);
        let b = rng.box_r(N3);
        let h = a.hull(&b);
        let (ca, cb, ch) = (cells(&a), cells(&b), cells(&h));
        // upper bound: contains both.
        assert!(ca.is_subset(&ch), "hull does not contain a");
        assert!(cb.is_subset(&ch), "hull does not contain b");
        // least such box: every face is tight, so pulling any face in by one
        // must drop a cell of a or b (otherwise a smaller upper bound exists).
        for ax in 0..3 {
            for face in [h.extend(ax, 1, 0), h.extend(ax, 0, -1)] {
                let cf = cells(&face);
                assert!(
                    !ca.is_subset(&cf) || !cb.is_subset(&cf),
                    "hull not tight on axis {ax}: a smaller box still contains both"
                );
            }
        }
        // idempotent.
        assert_eq!(cells(&a.hull(&a)), ca);
    }
}

// axiom: difference is a disjoint partition of the set difference A \ B.
#[test]
fn difference_is_a_disjoint_partition_of_set_difference() {
    let mut rng = Rng(0xDEAD_BEEF);
    for _ in 0..ITERS {
        let a = rng.box_r(N3);
        let b = rng.box_r(N3);
        let parts = a.difference(&b);

        // pairwise disjoint.
        for ii in 0..parts.len() {
            for jj in (ii + 1)..parts.len() {
                assert!(!parts[ii].overlaps(&parts[jj]), "difference parts overlap");
            }
        }
        // disjoint => union cardinality == sum of volumes.
        let union: HashSet<[isize; 3]> = parts.iter().flat_map(|d| d.iter()).collect();
        let vol_sum: usize = parts.iter().map(|d| d.volume()).sum();
        assert_eq!(union.len(), vol_sum, "parts not disjoint by volume");

        // correctness: union == set difference cells(a) \ cells(b).
        let expected: HashSet<[isize; 3]> = &cells(&a) - &cells(&b);
        assert_eq!(union, expected, "difference != set difference");

        // reconstruction: the guillotine difference A\B, disjointly unioned with the
        // overlap of A and B, is exactly A.
        let inter = &cells(&a) & &cells(&b);
        assert_eq!(
            &union | &inter,
            cells(&a),
            "A\\B and the A-B overlap do not reconstruct A"
        );
    }
}

// axiom: guillotine_difference is also a disjoint partition of A \ B (same
// set as `difference`), but with at most 2*R boxes.
#[test]
fn guillotine_difference_is_minimal_disjoint_set_difference() {
    let mut rng = Rng(0x0DDB_A11);
    for _ in 0..ITERS {
        let a = rng.box_r(N3);
        let b = rng.box_r(N3);
        let parts = a.guillotine_difference(&b);

        // at most 2*R boxes (the minimality claim).
        assert!(
            parts.len() <= 2 * 3,
            "guillotine produced {} > 2R boxes",
            parts.len()
        );

        // pairwise disjoint.
        for ii in 0..parts.len() {
            for jj in (ii + 1)..parts.len() {
                assert!(!parts[ii].overlaps(&parts[jj]), "guillotine parts overlap");
            }
        }
        let union: HashSet<[isize; 3]> = parts.iter().flat_map(|d| d.iter()).collect();
        let vol_sum: usize = parts.iter().map(|d| d.volume()).sum();
        assert_eq!(
            union.len(),
            vol_sum,
            "guillotine parts not disjoint by volume"
        );

        // same cell set as the maximal `difference` (both are A \ B).
        let expected: HashSet<[isize; 3]> = &cells(&a) - &cells(&b);
        assert_eq!(union, expected, "guillotine_difference != set difference");
        let maximal: HashSet<[isize; 3]> =
            a.difference(&b).iter().flat_map(|d| d.iter()).collect();
        assert_eq!(union, maximal, "guillotine and difference disagree");
    }
}

// axiom: expand and contract_axis are inverse on a single axis.
#[test]
fn expand_contract_are_inverse() {
    let mut rng = Rng(0x0F0F_0F0F);
    for _ in 0..ITERS {
        let d = rng.box_r(N2);
        for ax in 0..2 {
            for n in 1..=3isize {
                let round = d.expand(ax, n).contract_axis(ax, n);
                assert_eq!(
                    cells(&round),
                    cells(&d),
                    "expand(contract(d)) != d (axis {ax}, n {n})"
                );
            }
        }
    }
}

// axiom: `contains` is exactly set membership.
#[test]
fn contains_is_set_membership() {
    let mut rng = Rng(0xCAFE_F00D);
    for _ in 0..ITERS {
        let d = rng.box_r(N3);
        let set = cells(&d);
        let p = rng.point_near::<3>();
        assert_eq!(
            d.contains(p),
            set.contains(&p),
            "contains != membership at {p:?}"
        );
    }
}

// axiom: flat_index and unflatten are mutual inverses, and flat_index is a
// bijection onto [0, volume).
#[test]
fn flat_index_unflatten_bijection() {
    let mut rng = Rng(0x5151_2727);
    for _ in 0..ITERS {
        let d = rng.box_r(N3);
        let mut seen = HashSet::new();
        for p in d.iter() {
            let f = d.flat_index(p);
            assert!(f < d.volume(), "flat index out of range");
            assert!(seen.insert(f), "flat_index not injective at {p:?}");
            assert_eq!(d.unflatten(f), p, "unflatten(flat_index(p)) != p");
        }
        assert_eq!(seen.len(), d.volume(), "flat_index not onto [0, volume)");
    }
}

// trap pin: `DomainIter` advances last-axis-fastest, while storage is
// axis-0-fastest (`flat_index`). these orders differ for D>=2. that is
// intentional (the iterator visits every cell exactly once — the bijection
// law above proves that), and it means `dom.iter()` yields cells in an order
// of its own, distinct from ascending `flat_index`. code that collects
// `iter()` into a sequential buffer and reads it back by position ends up
// transposed (the checkpoint-restart bug was exactly this). this test makes
// the divergence explicit and load-bearing: a future "fix" that aligns the
// iterator to storage order updates this pin and audits the collectors.
#[test]
fn iter_order_is_not_storage_order_for_d_ge_2() {
    // a non-square 2d box: iteration walks j (axis 1) fastest, storage walks
    // i (axis 0) fastest, so the produced flat-index sequence descends somewhere.
    let d = domain([index("i").over(3), index("j").over(4)]);
    let order: Vec<usize> = d.iter().map(|p| d.flat_index(p)).collect();
    assert!(
        order.windows(2).any(|w| w[0] > w[1]),
        "iter() yielded storage order for D>=2 — collectors that read by position would silently transpose"
    );
    // but it is still a bijection onto [0, volume): every offset visited once.
    let seen: HashSet<usize> = order.iter().copied().collect();
    assert_eq!(
        seen.len(),
        d.volume(),
        "iter() must still visit every cell exactly once"
    );
}
