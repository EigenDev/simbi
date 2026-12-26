// =============================================================================
// ownership.rs
//
// partition a level into leaf, covered, and inactive cells. a tile clips
// the whole patch to its interior while retaining donor and face coverage.
//
// usage:
//   let regions = ownership.leaf_regions(&interior);
// =============================================================================

use symbi_algebra::{Domain, Space};

/// One level's ownership in a composite static-refinement mesh.
#[derive(Clone, Debug)]
pub struct CompositeOwnership<const D: usize> {
    pub coverage: Option<Domain<D>>,
    pub inactive: Option<Domain<D>>,
    /// per axis, the staggered faces of the inactive core this tile holds: the faces bounding
    /// the patch's core cells along that axis, clipped to the tile's covered faces. a face on
    /// a cut bounding a core cell of the neighbor belongs to it, so both copies of that face
    /// are restored with the core
    pub inactive_faces: [Option<Domain<D>>; D],
    /// the covered cells no operator of the evolved cells reads: the inactive core shrunk on
    /// every side by the level's ghost width, the bound on every stage kernel's read reach. the
    /// core is restored to the stage input every stage and replaced by the restriction, so these
    /// cells take no part in the run-wide decisions (the freeze streak and halt, the step
    /// rejection and its evidence, the post-step recovery check, the finiteness backstop).
    /// `None` keeps every cell in the decisions
    pub decision_excluded: Option<Domain<D>>,
}

impl<const D: usize> Default for CompositeOwnership<D> {
    fn default() -> Self {
        Self {
            coverage: None,
            inactive: None,
            inactive_faces: std::array::from_fn(|_| None),
            decision_excluded: None,
        }
    }
}

impl<const D: usize> CompositeOwnership<D> {
    /// the ownership of a level whose coverage is the whole patch: the donor shell contracts
    /// every refinement seam, and a coverage face on the level's own boundary keeps its core
    pub fn new(coverage: Option<Domain<D>>, interior: &Domain<D>, donor_width: usize) -> Self {
        match coverage {
            Some(covered) => Self::clipped(
                covered.clone(),
                &covered,
                interior,
                donor_width,
                [[false; 2]; D],
            ),
            None => Self::default(),
        }
    }

    /// the ownership of a tile whose coverage is the whole patch `global` clipped to the tile,
    /// both in the tile's own cell indices. the inactive core is the patch's core: the donor
    /// shell contracts the patch's real faces (the refinement seams) wherever they lie, on this
    /// tile or beyond a cut, so a tile sees the same core the single hierarchy does. a patch
    /// face on a physical boundary of the tile that is also the patch's real face keeps its
    /// core, since the single hierarchy's face there is a physical boundary too; a coverage
    /// face on a cut (`cut[axis][side]`) either continues into the neighbor tile or is the
    /// patch's real face with its donor shell on this side of the cut, and contracts.
    pub fn clipped(
        coverage: Domain<D>,
        global: &Domain<D>,
        interior: &Domain<D>,
        donor_width: usize,
        cut: [[bool; 2]; D],
    ) -> Self {
        let width = donor_width as isize;
        // the patch's core in this tile's index space, wherever it lies
        let core: [Space; D] = std::array::from_fn(|axis| {
            let local = &coverage.spaces[axis];
            let whole = &global.spaces[axis];
            let tile = &interior.spaces[axis];
            let physical_lo = whole.lo == local.lo && local.lo == tile.lo && !cut[axis][0];
            let physical_hi = whole.hi == local.hi && local.hi == tile.hi && !cut[axis][1];
            let lo = if physical_lo {
                whole.lo
            } else {
                whole.lo + width
            };
            let hi = if physical_hi {
                whole.hi
            } else {
                whole.hi - width
            };
            Space {
                name: local.name,
                lo,
                hi,
            }
        });
        let core_holds = core.iter().all(|space| space.hi > space.lo);
        let spaces: [Space; D] = std::array::from_fn(|axis| {
            let local = &coverage.spaces[axis];
            Space {
                name: local.name,
                lo: local.lo.max(core[axis].lo),
                hi: local.hi.min(core[axis].hi),
            }
        });
        let inactive = (core_holds && spaces.iter().all(|space| space.hi > space.lo))
            .then(|| Domain::new(spaces));
        let inactive_faces: [Option<Domain<D>>; D] = std::array::from_fn(|dir| {
            let faces: [Space; D] = std::array::from_fn(|axis| {
                let local = &coverage.spaces[axis];
                let one = isize::from(axis == dir);
                Space {
                    name: local.name,
                    lo: local.lo.max(core[axis].lo),
                    hi: (local.hi + one).min(core[axis].hi + one),
                }
            });
            (core_holds && faces.iter().all(|space| space.hi > space.lo))
                .then(|| Domain::new(faces))
        });
        Self {
            coverage: Some(coverage),
            inactive,
            inactive_faces,
            decision_excluded: None,
        }
    }

    /// the inactive core shrunk by `reach` cells on every side, the covered cells beyond every
    /// stage kernel's read reach from the evolved cells and the ghost band; `None` when the
    /// shrunk core is empty
    pub fn unread_core(&self, reach: usize) -> Option<Domain<D>> {
        let core = self.inactive.as_ref()?;
        let reach = reach as isize;
        let spaces: [Space; D] = std::array::from_fn(|axis| Space {
            name: core.spaces[axis].name,
            lo: core.spaces[axis].lo + reach,
            hi: core.spaces[axis].hi - reach,
        });
        spaces
            .iter()
            .all(|space| space.hi > space.lo)
            .then(|| Domain::new(spaces))
    }

    /// the disjoint boxes of `whole` the run-wide decisions read: `whole` less the excluded core
    pub fn decision_regions(&self, whole: &Domain<D>) -> Vec<Domain<D>> {
        Self::complement_boxes(whole, self.decision_excluded.as_ref())
    }

    /// True precisely where this level contributes the physical composite solution.
    pub fn owns_leaf(&self, coord: [isize; D]) -> bool {
        !self
            .coverage
            .as_ref()
            .is_some_and(|box_| box_.contains(coord))
    }

    /// Disjoint boxes whose union is `whole \\ excluded`.
    fn complement_boxes(whole: &Domain<D>, excluded: Option<&Domain<D>>) -> Vec<Domain<D>> {
        let Some(excluded) = excluded else {
            return vec![whole.clone()];
        };
        let mut middle = whole.clone();
        let mut boxes = Vec::with_capacity(2 * D);
        for axis in 0..D {
            let lo = excluded.spaces[axis].lo;
            let hi = excluded.spaces[axis].hi;
            if middle.spaces[axis].lo < lo {
                boxes.push(middle.slab(axis, (middle.spaces[axis].lo, lo)));
            }
            if hi < middle.spaces[axis].hi {
                boxes.push(middle.slab(axis, (hi, middle.spaces[axis].hi)));
            }
            middle = middle.slab(axis, (lo, hi));
        }
        boxes
    }

    /// Computational stage/CFL domain: leaf cells plus the coarse donor shell.
    pub fn evolution_regions(&self, interior: &Domain<D>) -> Vec<Domain<D>> {
        Self::complement_boxes(interior, self.inactive.as_ref())
    }

    /// Physical diagnostic domain: every cell owned by this level exactly once.
    pub fn leaf_regions(&self, interior: &Domain<D>) -> Vec<Domain<D>> {
        Self::complement_boxes(interior, self.coverage.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use crate::state::CompositeOwnership;
    use symbi_algebra::{Domain, Space};

    #[test]
    fn composite_ownership_partitions_leaf_donor_and_inactive_cells_exactly() {
        let interior = Domain::new([
            Space {
                name: "x",
                lo: 0,
                hi: 20,
            },
            Space {
                name: "y",
                lo: 0,
                hi: 16,
            },
        ]);
        let coverage = Domain::new([
            Space {
                name: "x",
                lo: 4,
                hi: 16,
            },
            Space {
                name: "y",
                lo: 3,
                hi: 13,
            },
        ]);
        let ownership = CompositeOwnership::new(Some(coverage.clone()), &interior, 2);
        let evolution = ownership.evolution_regions(&interior);
        let leaves = ownership.leaf_regions(&interior);
        let inactive = ownership.inactive.as_ref().unwrap();
        for cell in interior.iter() {
            let evolution_count = evolution
                .iter()
                .filter(|region| region.contains(cell))
                .count();
            let leaf_count = leaves.iter().filter(|region| region.contains(cell)).count();
            assert_eq!(evolution_count, (!inactive.contains(cell)) as usize);
            assert_eq!(leaf_count, (!coverage.contains(cell)) as usize);
            assert_eq!(ownership.owns_leaf(cell), !coverage.contains(cell));
        }
        assert_eq!(
            evolution.iter().map(Domain::volume).sum::<usize>() + inactive.volume(),
            interior.volume()
        );
        assert_eq!(
            leaves.iter().map(Domain::volume).sum::<usize>() + coverage.volume(),
            interior.volume()
        );
    }

    #[test]
    fn composite_inactive_core_is_invariant_under_a_decomposition_cut() {
        let domain = |lo, hi| Domain::new([Space { name: "x", lo, hi }]);
        let global_interior = domain(0, 32);
        let global = CompositeOwnership::new(Some(domain(8, 24)), &global_interior, 2);
        let left = CompositeOwnership::new(Some(domain(8, 16)), &domain(0, 16), 2);
        let right = CompositeOwnership::new(Some(domain(16, 24)), &domain(16, 32), 2);
        for cell in global_interior.iter() {
            let global_inactive = global.inactive.as_ref().unwrap().contains(cell);
            let tiled_inactive = if cell[0] < 16 {
                left.inactive.as_ref().unwrap().contains(cell)
            } else {
                right.inactive.as_ref().unwrap().contains(cell)
            };
            assert_eq!(global_inactive, tiled_inactive, "mismatch at {cell:?}");
        }
    }

    // a cut within the donor width of a patch face: the tile beyond the cut holds cells that
    // lie in the patch's shell, and only the ownership derived from the whole patch keeps them
    // active; the per-tile rule would sink them into the core
    #[test]
    fn composite_inactive_core_follows_the_patch_across_a_cut_near_its_face() {
        let domain = |lo, hi| Domain::new([Space { name: "x", lo, hi }]);
        let whole = domain(8, 24);
        let global = CompositeOwnership::new(Some(whole.clone()), &domain(0, 32), 2);
        for cut in [9, 10, 22, 23] {
            let left = CompositeOwnership::clipped(
                domain(8, cut),
                &whole,
                &domain(0, cut),
                2,
                [[false, true]],
            );
            let right = CompositeOwnership::clipped(
                domain(cut, 24),
                &whole,
                &domain(cut, 32),
                2,
                [[true, false]],
            );
            for cell in domain(0, 32).iter() {
                let global_inactive = global.inactive.as_ref().unwrap().contains(cell);
                let side = if cell[0] < cut { &left } else { &right };
                let tiled_inactive = side
                    .inactive
                    .as_ref()
                    .is_some_and(|core| core.contains(cell));
                assert_eq!(
                    global_inactive, tiled_inactive,
                    "cut {cut}: mismatch at {cell:?}"
                );
            }
        }
        // the premise: a cut strictly inside the shell is where the per-tile rule sinks shell
        // cells into the core (a cut exactly one shell width in agrees by coincidence)
        let bounds = |o: &CompositeOwnership<1>| {
            o.inactive
                .as_ref()
                .map(|d| (d.spaces[0].lo, d.spaces[0].hi))
        };
        let right_of_9 = (domain(9, 24), domain(9, 32));
        let left_of_23 = (domain(8, 23), domain(0, 23));
        for (coverage, tile, cut) in [
            (right_of_9.0, right_of_9.1, [[true, false]]),
            (left_of_23.0, left_of_23.1, [[false, true]]),
        ] {
            let per_tile = CompositeOwnership::new(Some(coverage.clone()), &tile, 2);
            let of_patch = CompositeOwnership::clipped(coverage, &whole, &tile, 2, cut);
            assert_ne!(
                bounds(&per_tile),
                bounds(&of_patch),
                "the per-tile rule agrees with the patch's core; the premise is vacuous"
            );
        }
    }

    // the patch's real face lying on a cut: the tile holding the fine faces keeps the donor
    // shell inside its interior as the single hierarchy does; the same face on a physical
    // boundary keeps its core
    #[test]
    fn composite_core_contracts_at_a_real_face_on_a_cut_and_keeps_it_on_a_physical_boundary() {
        let domain = |lo, hi| Domain::new([Space { name: "x", lo, hi }]);
        let whole = domain(8, 20);
        let global = CompositeOwnership::new(Some(whole.clone()), &domain(0, 32), 2);
        let on_cut =
            CompositeOwnership::clipped(domain(8, 20), &whole, &domain(0, 20), 2, [[false, true]]);
        let bounds = |o: &CompositeOwnership<1>| {
            o.inactive
                .as_ref()
                .map(|d| (d.spaces[0].lo, d.spaces[0].hi))
        };
        assert_eq!(
            bounds(&global),
            bounds(&on_cut),
            "the real face on a cut contracts like the single hierarchy's"
        );
        let at_edge = CompositeOwnership::clipped(
            domain(8, 32),
            &domain(8, 32),
            &domain(0, 32),
            2,
            [[false, false]],
        );
        assert_eq!(
            at_edge.inactive.unwrap().spaces[0].hi,
            32,
            "a real face on a physical boundary keeps its core"
        );
    }

    // a fine cut where the patch's core ends: the tile beyond it holds no core cell, yet the
    // staggered face on the cut bounds the neighbor's last core cell, so both copies of that
    // face are restored with the core; the single hierarchy restores it once
    #[test]
    fn the_face_core_reaches_the_cut_bounding_the_neighbors_core() {
        let domain = |lo, hi| Domain::new([Space { name: "x", lo, hi }]);
        let whole = domain(12, 20);
        let global = CompositeOwnership::new(Some(whole.clone()), &domain(0, 32), 3);
        let left =
            CompositeOwnership::clipped(domain(12, 17), &whole, &domain(0, 17), 3, [[false, true]]);
        let right = CompositeOwnership::clipped(
            domain(17, 20),
            &whole,
            &domain(17, 32),
            3,
            [[true, false]],
        );
        let faces = |o: &CompositeOwnership<1>| {
            o.inactive_faces[0]
                .as_ref()
                .map(|d| (d.spaces[0].lo, d.spaces[0].hi))
        };
        assert_eq!(
            faces(&global),
            Some((15, 18)),
            "the single hierarchy's core faces"
        );
        assert_eq!(
            faces(&left),
            Some((15, 18)),
            "the left tile holds the core and its faces up to the cut"
        );
        assert!(
            right.inactive.is_none(),
            "the right tile holds no core cell"
        );
        assert_eq!(
            faces(&right),
            Some((17, 18)),
            "the right tile holds the core face on the cut"
        );
    }
}
