// =============================================================================
// transfers.rs
//
// transfers checks for atlas.
//
// usage:
//   cargo test -p symbi-sim --lib tests::transfers
// =============================================================================

use super::*;

/// the plan's regions are the leg arithmetic's regions, leg by leg and field by field,
/// on the built tiles' own geometry.
#[test]
fn plan_regions_equal_leg_regions() {
    for ng in [2usize, 3] {
        let p = ragged();
        let schema = mhd_schema().cell_band("fofc_flag", 1);
        let plan = ExchangePlan::compile(&p, &Topology::open(), &schema, ng).unwrap();
        let tiles: Vec<Mhd> = (0..p.n_tiles()).map(|f| mhd_tile(&p, f, ng)).collect();
        let schedule = Schedule::derive(p.counts(), ng, &Topology::open());
        let mut seen = 0;
        for leg in schedule.legs() {
            for (f, entry) in plan.schema.entries.iter().enumerate() {
                let (lo, hi) = match entry.kind {
                    FieldKind::Cell => (
                        FieldLayout::cell_of_geometry(&tiles[leg.lo].geom),
                        FieldLayout::cell_of_geometry(&tiles[leg.hi].geom),
                    ),
                    FieldKind::Face(d) if d as usize == leg.axis => continue,
                    FieldKind::Face(d) => (
                        FieldLayout::face_of_geometry(&tiles[leg.lo].geom, d as usize),
                        FieldLayout::face_of_geometry(&tiles[leg.hi].geom, d as usize),
                    ),
                    FieldKind::CellBand(band) => (
                        FieldLayout::cell_band_of_geometry(&tiles[leg.lo].geom, band as usize),
                        FieldLayout::cell_band_of_geometry(&tiles[leg.hi].geom, band as usize),
                    ),
                };
                let h = lo.halo[leg.axis].min(ng);
                let LegRegions {
                    lo_ghost,
                    hi_src,
                    hi_ghost,
                    lo_src,
                } = leg_regions(&lo, &hi, leg, h);
                let find = |src: usize, dst: usize| {
                    plan.transfers()
                        .find(|t| {
                            t.axis as usize == leg.axis
                                && t.src.0 as usize == src
                                && t.dst.0 as usize == dst
                                && t.field as usize == f
                        })
                        .unwrap_or_else(|| panic!("no transfer {src}->{dst} field {f}"))
                };
                let a = find(leg.hi, leg.lo);
                assert_eq!(a.src_region, spans_of(&hi_src));
                assert_eq!(a.dst_region, spans_of(&lo_ghost));
                let b = find(leg.lo, leg.hi);
                assert_eq!(b.src_region, spans_of(&lo_src));
                assert_eq!(b.dst_region, spans_of(&hi_ghost));
                seen += 2;
            }
        }
        let halos = plan.transfers().filter(|t| !t.audit).count();
        assert_eq!(seen, halos, "every halo transfer was matched");
        assert!(seen > 0);
    }
}

/// an interface audit joins the closing face of the lower tile to the opening face of the
/// upper one. on a wrapping axis with distinct ends (a periodic radius) the wrap leg joins
/// two different faces and carries no audit; interior cuts and wraps whose ends coincide
/// carry one audit per leg, and the halo transfers stay the same.
#[test]
fn a_wrap_with_distinct_ends_carries_no_audit() {
    let p = even();
    let wrapping = Topology::wrapping([true, true]);
    let audits = |topology: &Topology<2>, axis: u8| {
        let plan = ExchangePlan::compile(&p, topology, &mhd_schema(), 2).unwrap();
        let n = plan.transfers().filter(|t| t.audit && t.axis == axis).count();
        (n, plan.transfers().filter(|t| !t.audit).count())
    };
    let (coincide_x, halos) = audits(&wrapping, 0);
    let (distinct_x, distinct_halos) = audits(&wrapping.with_distinct_ends([true, false]), 0);
    let (distinct_y, _) = audits(&wrapping.with_distinct_ends([true, false]), 1);
    // two tile rows, each with an interior cut and a wrap along x
    assert_eq!(coincide_x, 4, "every x leg of a coinciding wrap carries an audit");
    assert_eq!(distinct_x, 2, "only the interior x cuts carry an audit when the x ends are distinct");
    assert_eq!(distinct_y, 4, "the y wrap keeps its audit");
    assert_eq!(distinct_halos, halos, "the halo transfers are the same");
}

/// a destination lies in the ghost band of its field on the leg's axis and a source lies in
/// the interior, on cells and on faces alike.
#[test]
fn destinations_are_ghosts_and_sources_are_interior() {
    let p = ragged();
    let plan = ExchangePlan::compile(&p, &Topology::open(), &mhd_schema(), 3).unwrap();
    for t in plan.transfers().filter(|t| !t.audit) {
        let ax = t.axis as usize;
        let dst = &plan.fields[t.dst.0 as usize][t.field as usize];
        let src = &plan.fields[t.src.0 as usize][t.field as usize];
        let outside = t.dst_region[ax].hi <= dst.interior[ax].lo
            || t.dst_region[ax].lo >= dst.interior[ax].hi;
        assert!(outside, "transfer {:?} writes interior cells", t.id);
        assert!(
            src.interior[ax].contains(&t.src_region[ax]),
            "transfer {:?} reads ghosts",
            t.id
        );
    }
}

/// every cut along a face field's own axis carries exactly one audit of that field: the
/// lower tile's closing face against the upper tile's opening face, the same global
/// faces, over the transverse interior both tiles own. an audit moves at the audit points
/// and no other, and no halo transfer moves there.
#[test]
fn each_interface_is_audited_once_over_the_faces_both_tiles_own() {
    let p = ragged();
    let plan = ExchangePlan::compile(&p, &Topology::open(), &mhd_schema(), 3).unwrap();
    let schedule = Schedule::derive(p.counts(), 3, &Topology::open());
    let mut audits = 0;
    for t in plan.transfers() {
        for point in [ExchangePoint::Prime, ExchangePoint::Stage(0), ExchangePoint::Troubled(0)] {
            assert_eq!(plan.moves_at(t, point), !t.audit && point != ExchangePoint::Troubled(0));
        }
        assert_eq!(plan.moves_at(t, ExchangePoint::Audit(AuditAt::Checkpoint)), t.audit);
        if !t.audit {
            continue;
        }
        audits += 1;
        let ax = t.axis as usize;
        assert_eq!(plan.schema.entries[t.field as usize].kind, FieldKind::Face(t.axis));
        let (below, above) = (&plan.tiles[t.src.0 as usize], &plan.tiles[t.dst.0 as usize]);
        assert_eq!(t.src_region[ax], Span { lo: below.interior[ax].hi, hi: below.interior[ax].hi + 1 });
        assert_eq!(t.dst_region[ax], Span { lo: above.interior[ax].lo, hi: above.interior[ax].lo + 1 });
        for other in (0..2).filter(|o| *o != ax) {
            assert_eq!(t.src_region[other], below.interior[other]);
            assert_eq!(t.dst_region[other], above.interior[other]);
            assert_eq!(
                below.offset[other] + t.src_region[other].lo,
                above.offset[other] + t.dst_region[other].lo,
                "the two regions name different global faces"
            );
        }
        assert_eq!(
            below.offset[ax] + t.src_region[ax].lo,
            above.offset[ax] + t.dst_region[ax].lo,
            "the two regions name different global faces"
        );
    }
    let cuts_along = |d: usize| schedule.legs().iter().filter(|l| l.axis == d).count();
    assert_eq!(audits, cuts_along(0) + cuts_along(1), "one audit per cut per normal field");
    assert!(audits > 0);
}

#[test]
fn plan_digest_ignores_placement() {
    let p = even();
    let plan = ExchangePlan::compile(&p, &Topology::open(), &hydro_schema(), 2).unwrap();
    let again = ExchangePlan::compile(&p, &Topology::open(), &hydro_schema(), 2).unwrap();
    assert_eq!(plan, again);
    let a =
        Placement::new(2, vec![WorkerId(0), WorkerId(0), WorkerId(1), WorkerId(1)]).unwrap();
    let b =
        Placement::new(4, vec![WorkerId(0), WorkerId(1), WorkerId(2), WorkerId(3)]).unwrap();
    assert_ne!(a.digest(), b.digest());
}

#[test]
fn plan_digest_changes_with_field_precision_alone() {
    let wide = ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema(), 2).unwrap();
    let narrow = ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema().held_in(Element::F32), 2).unwrap();
    // the two plans move the same regions of the same fields: their transfers are equal
    assert!(wide.transfers().count() > 0);
    assert!(wide.transfers().zip(narrow.transfers()).all(|(a, b)| a == b) && wide.transfers().count() == narrow.transfers().count());
    assert!(narrow.schema.entries.iter().all(|e| e.element == Element::F32) && wide.schema.entries.iter().all(|e| e.element == Element::F64));
    assert_ne!(wide.digest, narrow.digest, "two plans apart in field precision alone share a digest");
    // one field of another precision is enough
    let mut mixed = hydro_schema();
    mixed.entries[0].element = Element::F32;
    let mixed = ExchangePlan::compile(&ragged(), &Topology::open(), &mixed, 2).unwrap();
    assert!(mixed.digest != wide.digest && mixed.digest != narrow.digest);
    // a double-precision field enters the digest under the tag every plan held before a second
    // element existed, so a double-precision plan's digest stands
    assert_eq!(Element::F64.tag(), 0);
    assert_eq!(wide.digest, ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema().held_in(Element::F64), 2).unwrap().digest);
}

#[test]
fn plan_digest_changes_with_cuts_reach_schema_and_topology() {
    let base = ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema(), 2).unwrap();
    let moved = Partition::explicit(CELLS, [vec![14, 29], vec![9]]).unwrap();
    let cut = ExchangePlan::compile(&moved, &Topology::open(), &hydro_schema(), 2).unwrap();
    let reach =
        ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema(), 3).unwrap();
    let schema =
        ExchangePlan::compile(&ragged(), &Topology::open(), &hydro_schema().cell("chi"), 2)
            .unwrap();
    let wrap = ExchangePlan::compile(
        &ragged(),
        &Topology::wrapping([true, false]),
        &hydro_schema(),
        2,
    )
    .unwrap();
    let digests = [
        base.digest,
        cut.digest,
        reach.digest,
        schema.digest,
        wrap.digest,
    ];
    for (i, a) in digests.iter().enumerate() {
        for b in &digests[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert!(
        wrap.transfers().count() > base.transfers().count(),
        "the wrap legs add transfers"
    );
}

#[test]
fn destinations_disjoint_across_plan() {
    for ng in [2usize, 3] {
        let plan = ExchangePlan::compile(
            &ragged(),
            &Topology::wrapping([true, true]),
            &mhd_schema(),
            ng,
        )
        .unwrap();
        let all: Vec<&Transfer<2>> = plan.transfers().collect();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                if a.dst == b.dst && a.field == b.field {
                    assert!(
                        !boxes_overlap(&a.dst_region, &b.dst_region),
                        "{:?} and {:?}",
                        a.id,
                        b.id
                    );
                }
            }
        }
    }
}

#[test]
fn an_uncut_grid_compiles_to_no_transfers() {
    let p = Partition::uniform(CELLS, [1, 1]).unwrap();
    let plan = ExchangePlan::compile(&p, &Topology::wrapping([true, true]), &hydro_schema(), 2)
        .unwrap();
    assert_eq!(plan.transfers().count(), 0);
}

#[test]
fn placement_requires_every_worker_to_hold_a_tile() {
    assert!(Placement::new(3, vec![WorkerId(0), WorkerId(1)]).is_err());
    assert!(Placement::new(2, vec![WorkerId(0), WorkerId(2)]).is_err());
    assert!(Placement::new(2, vec![WorkerId(1), WorkerId(0)]).is_ok());
}

/// a banded cell field moves the one ghost layer next to the interior under a three-cell
/// allocation, at the `Troubled` points and no other; every other field moves at every
/// other point.
#[test]
fn a_banded_field_fills_the_layer_next_to_the_interior_at_troubled_points_only() {
    let p = ragged();
    let schema = FieldSchema::new().cell("rho").cell_band("fofc_flag", 1);
    let plan = ExchangePlan::compile(&p, &Topology::open(), &schema, 3).unwrap();
    let mut banded = 0;
    for t in plan.transfers() {
        let is_band = t.field == 1;
        assert_eq!(plan.moves_at(t, ExchangePoint::Troubled(0)), is_band);
        assert_eq!(plan.moves_at(t, ExchangePoint::Stage(0)), !is_band);
        assert_eq!(plan.moves_at(t, ExchangePoint::Prime), !is_band);
        assert_eq!(plan.moves_at(t, ExchangePoint::Rollback), !is_band);
        if !is_band {
            continue;
        }
        banded += 1;
        let ax = t.axis as usize;
        let interior = plan.tiles[t.dst.0 as usize].interior[ax];
        let ghost = t.dst_region[ax];
        assert_eq!(ghost.size(), 1);
        assert!(
            ghost.lo == interior.hi || ghost.hi == interior.lo,
            "ghost {ghost:?} is not the layer next to the interior {interior:?}"
        );
    }
    assert!(banded > 0, "the plan carries no banded transfer");
}

/// a patch corner on two cuts: each tile beside a face on a cut corrects the face at the
/// corner on its own transverse cut, and the tile beyond both cuts receives both copies;
/// a patch face on one cut with its corner inside the neighbor's interior sends nothing
#[test]
fn the_corrected_faces_reach_the_tile_beyond_a_corner_on_two_cuts() {
    let partition = Partition::explicit([32, 32], [vec![17], vec![13]]).unwrap();
    let open = Topology::open();
    let corner = ExchangePlan::corrected_faces(&partition, &open, [(12, 17), (8, 13)], 5).unwrap();
    let moves: Vec<(u32, u32, u16)> = corner.transfers().map(|t| (t.src.0, t.dst.0, t.field)).collect();
    // tiles: 0 = (x lo, y lo), 1 = (x lo, y hi), 2 = (x hi, y lo), 3 = (x hi, y hi)
    assert_eq!(moves.len(), 2, "{moves:?}");
    assert!(moves.contains(&(2, 3, 1)), "the x-face owner sends its corrected y-face to the diagonal: {moves:?}");
    assert!(moves.contains(&(1, 3, 0)), "the y-face owner sends its corrected x-face to the diagonal: {moves:?}");
    for t in corner.transfers() {
        assert_eq!(t.len, 1, "one face per corner node in 2D");
    }
    let face_only = ExchangePlan::corrected_faces(&partition, &open, [(12, 17), (4, 10)], 5).unwrap();
    assert_eq!(face_only.transfers().count(), 0, "the corner lies inside the neighbor's interior");
}

/// a root plan moves nothing at a fine point and everything but bands and audits at the
/// restriction
#[test]
fn a_root_plan_is_idle_at_fine_points_and_moves_state_at_the_restriction() {
    let p = ragged();
    let schema = FieldSchema::new().cell("rho").cell_band("fofc_flag", 1);
    let plan = ExchangePlan::compile(&p, &Topology::open(), &schema, 3).unwrap();
    for t in plan.transfers() {
        let is_band = t.field == 1;
        assert!(!plan.moves_at(t, ExchangePoint::Fine { substep: 0, point: FinePoint::Stage(0) }));
        assert!(!plan.moves_at(t, ExchangePoint::Fine { substep: 1, point: FinePoint::Prolong }));
        assert_eq!(plan.moves_at(t, ExchangePoint::Restrict), !is_band && !t.audit);
    }
}

/// over every tile and field kind, the owned boxes are pairwise disjoint and cover the global
/// dataset exactly: cells with the global halo, faces with the closing face per axis.
/// the flux plan's slot count enters its digest, so a worker whose register units carry
/// another slot layout presents another plan digest and is refused at the rendezvous
#[test]
fn the_flux_plan_digest_carries_its_slot_count() {
    let partition = Partition::explicit([32, 32], [vec![20], vec![]]).unwrap();
    let open = crate::decomp::Topology::open();
    let plan = |n_slot| ExchangePlan::flux_contributions(&partition, &open, [(12, 20), (12, 20)], 2, n_slot).unwrap();
    let (four, five) = (plan(4), plan(5));
    assert!(four.transfers().count() > 0, "the patch face is on no cut; the gate is vacuous");
    assert_ne!(four.digest, five.digest, "the flux plan digest ignores the slot count");
}

#[test]
fn owned_boxes_tile_the_grid() {
    for p in [ragged(), even()] {
        for ng in [2usize, 3] {
            let grid = GlobalGrid {
                cells: CELLS,
                interior_lo: [0, 0],
                ng,
                x_lo: [0.0, 0.0],
                dx: [1.0, 1.0],
                maps: None,
            };
            let ng_i = ng as isize;
            let cell_box = [
                Span {
                    lo: 0,
                    hi: CELLS[0] as isize + 2 * ng_i,
                },
                Span {
                    lo: 0,
                    hi: CELLS[1] as isize + 2 * ng_i,
                },
            ];
            let mut cell_boxes: Vec<[Span; 2]> = Vec::new();
            let mut face_boxes: [Vec<[Span; 2]>; 2] = [Vec::new(), Vec::new()];
            for flat in 0..p.n_tiles() {
                let t = TileLayout::of_partition(&p, TileId(flat as u32), ng);
                let size = [t.interior[0].size(), t.interior[1].size()];
                let (first, last) = touches_domain_edges(&t.offset, &size, &grid);
                let interior = domain_of(&t.interior);
                let alloc = domain_of(&t.allocated);
                let cells = owned_cell_region(&interior, &alloc, &first, &last);
                // file index of a local cell: global interior index plus the halo width.
                cell_boxes.push(std::array::from_fn(|ax| Span {
                    lo: cells.spaces[ax].lo + t.offset[ax] + ng_i,
                    hi: cells.spaces[ax].hi + t.offset[ax] + ng_i,
                }));
                for d in 0..2 {
                    let faces = owned_face_region(&interior, d, &last);
                    face_boxes[d].push(std::array::from_fn(|ax| Span {
                        lo: faces.spaces[ax].lo + t.offset[ax],
                        hi: faces.spaces[ax].hi + t.offset[ax],
                    }));
                }
            }
            assert_tiling(&cell_boxes, &cell_box, "cells");
            for d in 0..2 {
                let face_box: [Span; 2] = std::array::from_fn(|ax| Span {
                    lo: 0,
                    hi: CELLS[ax] as isize + if ax == d { 1 } else { 0 },
                });
                assert_tiling(&face_boxes[d], &face_box, &format!("faces {d}"));
            }
        }
    }
}

#[test]
fn transfer_ids_follow_schedule_order_and_tiles_index_flat() {
    let p = even();
    let plan = ExchangePlan::compile(&p, &Topology::open(), &hydro_schema(), 2).unwrap();
    let ids: Vec<u32> = plan.transfers().map(|t| t.id.0).collect();
    assert_eq!(ids, (0..ids.len() as u32).collect::<Vec<_>>());
    let first = plan.transfers().next().unwrap();
    let leg = Leg {
        axis: 0,
        lo: flatten([0, 0], p.counts()),
        hi: flatten([1, 0], p.counts()),
        clip: [[false, false], [false, true]],
    };
    assert_eq!(first.src.0 as usize, leg.hi);
    assert_eq!(first.dst.0 as usize, leg.lo);
}

#[test]
fn a_band_must_fit_the_available_cell_halo() {
    let partition = Partition::uniform([16, 12], [2, 1]).unwrap();
    let compile = |width| {
        let schema = FieldSchema::new().cell_band("mark", width);
        ExchangePlan::compile(&partition, &Topology::open(), &schema, 2)
    };
    let full = compile(2).unwrap();
    assert_eq!(full.transfers().count(), 2);
    for width in [3, 0] {
        let error = compile(width).expect_err("the complete band must fit");
        assert!(error.to_string().contains("mark"), "{error}");
    }
}

#[test]
fn identical_bands_move_at_their_own_producers_barriers() {
    let partition = ragged();
    let compile = |schema| ExchangePlan::compile(&partition, &Topology::open(), &schema, 3).unwrap();
    let state = compile(FieldSchema::new().state_band("cell", 1));
    let marked = compile(FieldSchema::new().cell_band("cell", 1));
    assert_eq!(state.axes, marked.axes);
    assert_ne!(state.digest, marked.digest);
    let both = compile(FieldSchema::new().state_band("state", 1).cell_band("marked", 1));
    let mut seen = [0; 2];
    for transfer in both.transfers() {
        let is_state = transfer.field == 0;
        seen[transfer.field as usize] += 1;
        for point in [ExchangePoint::Prime, ExchangePoint::Stage(1), ExchangePoint::Rollback] {
            assert_eq!(both.moves_at(transfer, point), is_state);
        }
        for point in [ExchangePoint::Troubled(0), ExchangePoint::EquilibriumTroubled] {
            assert_eq!(both.moves_at(transfer, point), !is_state);
        }
        assert!(!both.moves_at(transfer, ExchangePoint::Audit(AuditAt::Prime)));
    }
    assert!(seen[0] > 0 && seen[0] == seen[1]);
}

#[test]
fn the_wire_slots_bind_dye_and_each_staggered_component_to_its_own_field() {
    let sim = mhd_tile(&ragged(), 0, 2).with_passive_scalar().unwrap();
    let store = &*sim;
    let gas = &store.fields.prim;
    let mag = store.fields.mhd.as_ref().unwrap();
    let expected = [
        ("rho", &gas.rho),
        ("v0", &gas.vel[0]),
        ("v1", &gas.vel[1]),
        ("v2", &gas.vel[2]),
        ("pre", gas.pre.as_ref().unwrap()),
        ("chi", gas.chi.as_ref().unwrap()),
        ("b0", &mag.bcell.b[0]),
        ("b1", &mag.bcell.b[1]),
        ("b2", &mag.bcell.b[2]),
        ("bface0", &mag.bface.b[0]),
        ("bface1", &mag.bface.b[1]),
        ("fofc_flag", &store.workspace.fofc_flag),
    ];
    let schema = crate::decomp::plan_schema(store);
    let fields = crate::decomp::plan_fields(store);
    assert_eq!(schema.len(), expected.len());
    assert_eq!(fields.len(), expected.len());
    for (ii, (name, field)) in expected.into_iter().enumerate() {
        assert_eq!(schema.entries[ii].name, name);
        assert!(std::ptr::eq(fields[ii], field), "incorrect binding for {name}");
    }
}
