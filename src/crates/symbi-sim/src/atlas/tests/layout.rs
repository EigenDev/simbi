// =============================================================================
// layout.rs
//
// layout checks for atlas.
//
// usage:
//   cargo test -p symbi-sim --lib tests::layout
// =============================================================================

use super::*;

/// a stencil box of y faces past both periodic ends of the y axis: each face past an end is
/// read at its periodic image, the closing face y = 24 from its own copy alone, every face
/// once; under the open topology the same box has faces no tile owns
#[test]
fn a_face_stencil_past_a_periodic_face_reads_the_periodic_image() {
    let p = ragged();
    let mut boxes: Vec<Option<Vec<[Span; 2]>>> = vec![None; p.n_tiles()];
    let gbox = [Span { lo: 2, hi: 6 }, Span { lo: -2, hi: 27 }];
    boxes[0] = Some(vec![[Span { lo: 2, hi: 6 }, Span { lo: 0, hi: 24 }], gbox]);
    let periodic = Topology::wrapping([false, true]);
    let plan = ExchangePlan::face_stencil(&p, &periodic, &boxes, 2).expect("the periodic image owns every face past the ends");
    // the source face of each destination y face, read off the component-1 transfers
    let mut source_of = std::collections::BTreeMap::new();
    for t in plan.axes[1].transfers.iter().filter(|t| t.field == 1) {
        // the source in whole-grid face indices: the source tile's first cell offsets its region
        let src_lo = p.tile_extents(unflatten(t.src.0 as usize, p.counts()))[1].0 as isize;
        for (dy, sy) in (t.dst_region[1].lo..t.dst_region[1].hi).zip(t.src_region[1].lo..t.src_region[1].hi) {
            assert!(source_of.insert(dy, sy + src_lo).is_none(), "face y = {dy} has two owners");
        }
    }
    let expected: std::collections::BTreeMap<isize, isize> =
        (-2..27).map(|y| (y, if y < 0 { y + 24 } else if y > 24 { y - 24 } else { y })).collect();
    assert_eq!(source_of, expected, "the faces past the ends read their periodic images, the closing face its own copy");
    let err = ExchangePlan::face_stencil(&p, &Topology::open(), &boxes, 2).err().expect("the open topology owns no face past the ends");
    assert!(format!("{err:?}").contains("no tile owns"), "{err:?}");
}

/// the overlap check compares a transfer with the later transfers of its own destination
/// tile and field. it names the pair the search over every pair names, on a plan with one
/// destination written twice and with several, wherever in the plan they sit; a compiled
/// plan holds none; and the transfers sharing a destination and a field number the same on
/// 16 tiles and on 256, so the check's work per transfer is independent of the tile count
#[test]
fn the_overlap_check_names_the_first_pair_of_the_whole_plan_from_each_destinations_own_transfers() {
    let largest_share = |tiles: usize| {
        let p = Partition::uniform([16 * tiles, 16 * tiles], [tiles, tiles]).unwrap();
        let plan = ExchangePlan::compile(&p, &Topology::wrapping([true, true]), &mhd_schema(), 2).unwrap();
        let mut share: std::collections::HashMap<(TileId, u16), usize> = std::collections::HashMap::new();
        for transfer in plan.transfers() {
            *share.entry((transfer.dst, transfer.field)).or_default() += 1;
        }
        (plan.transfers().count(), share.values().copied().max().unwrap())
    };
    let ((few, share_few), (many, share_many)) = (largest_share(4), largest_share(16));
    assert!(many >= 16 * few, "{few} transfers on 16 tiles and {many} on 256");
    assert_eq!(share_few, share_many, "a destination's transfers grew with the tile count");

    let plan = ExchangePlan::compile(&ragged(), &Topology::open(), &mhd_schema(), 2).unwrap();
    let clean: Vec<Transfer<2>> = plan.transfers().cloned().collect();
    fn refs(list: &[Transfer<2>]) -> Vec<&Transfer<2>> {
        list.iter().collect()
    }
    assert_eq!(first_overlap(&refs(&clean)), None);
    assert_eq!(first_overlap_among_all_pairs(&refs(&clean)), None);
    // a later transfer takes the destination of an earlier one: every pair of positions a
    // stride apart, then two such pairs at once
    let mut found = 0;
    for stride in [1usize, 3, 7, 19] {
        for from in (0..clean.len() - stride).step_by(5) {
            let mut plan = clean.clone();
            let (dst, field, region) = (plan[from].dst, plan[from].field, plan[from].dst_region);
            (plan[from + stride].dst, plan[from + stride].field, plan[from + stride].dst_region) = (dst, field, region);
            if from + 2 * stride + 1 < plan.len() {
                let (dst, field, region) = (plan[from + stride + 1].dst, plan[from + stride + 1].field, plan[from + stride + 1].dst_region);
                let last = from + 2 * stride + 1;
                (plan[last].dst, plan[last].field, plan[last].dst_region) = (dst, field, region);
            }
            let want = first_overlap_among_all_pairs(&refs(&plan));
            assert!(want.is_some(), "premise: the edited plan writes a destination twice");
            assert_eq!(first_overlap(&refs(&plan)), want, "stride {stride} from transfer {from}");
            found += 1;
        }
    }
    assert!(found > 40, "{found} edited plans");
}

#[test]
fn layout_matches_built_tiles() {
    for p in [ragged(), even()] {
        for ng in [2usize, 3] {
            for flat in 0..p.n_tiles() {
                let tile = TileId(flat as u32);
                let derived = TileLayout::of_partition(&p, tile, ng);
                let sim = hydro_tile(&p, flat, ng);
                let built = TileLayout::of_geometry(tile, &sim.geom, derived.offset);
                assert_eq!(derived, built, "tile {flat} ng {ng}");
            }
        }
    }
}

#[test]
fn face_layout_matches_bface_domain() {
    for ng in [2usize, 3] {
        let p = ragged();
        for flat in 0..p.n_tiles() {
            let sim = mhd_tile(&p, flat, ng);
            let mhd = sim.fields.mhd.as_ref().unwrap();
            let tile = TileLayout::of_partition(&p, TileId(flat as u32), ng);
            for d in 0..2 {
                let layout = FieldLayout::of(&tile, FieldKind::Face(d as u8));
                assert_eq!(
                    layout.allocated,
                    spans_of(mhd.bface[d].domain()),
                    "tile {flat} ng {ng} bface{d}"
                );
                assert_eq!(layout, FieldLayout::face_of_geometry(&sim.geom, d));
            }
            assert_eq!(
                FieldLayout::of(&tile, FieldKind::Cell),
                FieldLayout::cell_of_geometry(&sim.geom)
            );
        }
    }
}
