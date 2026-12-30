// =============================================================================
// placement.rs
//
// place child grids from physical coverage, stencil reach and tile cuts. each child
// inherits its parent grid origin.
//
// usage:
//   let hierarchy = Hierarchy::with_refinement(sim, kernels, regions, order, make)?;
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::super::coverage::{region_to_domain, validate_coverage};
use super::super::emf_register::EmfRegister;
use super::super::flux_register::FluxRegister;
use super::super::tracer_interface::interface_faces;
use super::super::transfer::ProlongOrder;
use super::construction::uniform_cartesian;
use super::{CutFaces, Hierarchy, LevelData, PrimStencil, RATIO, RefinementRegion};
use symbi_algebra::{Domain, Space};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::state::{
    Boundaries, BoundaryType, ConsFieldsGeneric, PrimFieldsGeneric, SimStateGeneric,
    array_field_zeros, axis_name,
};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    pub(super) fn refine_levels(
        mut coarse: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
        coarse_kernels: K,
        regions: &[RefinementRegion<NDIM>],
        whole: &[RefinementRegion<NDIM>],
        prolong_order: ProlongOrder,
        make_kernels: impl Fn(&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>) -> K,
        cut_faces: CutFaces,
        layout: Option<([usize; NDIM], [bool; NDIM])>,
    ) -> symbi_xpu::Result<Self> {
        coarse_kernels.bind_grid(&mut coarse)?;
        coarse_kernels.validate_grid(&coarse, !whole.is_empty())?;
        assert_eq!(
            regions.len(),
            whole.len(),
            "one whole patch per clipped region"
        );
        // the axes along which the whole first patch spans a root that wraps: the patch has no
        // face there, on any tile
        let mut spans_wrap = [false; NDIM];
        // per level, the axes its whole region spans along a root axis that wraps across the tiles;
        // the root's entry is empty
        let mut level_spans: Vec<[bool; NDIM]> = vec![[false; NDIM]];
        let mut whole_coverages: Vec<Domain<NDIM>> = Vec::with_capacity(regions.len());
        let root_ng = coarse.geom.ng;
        let mut levels = vec![LevelData {
            next_clock: (0.0, 0),
            state: coarse,
            kernels: coarse_kernels,
            prim_old: None,
            prim_lerp: None,
            prolong_sweep: std::sync::OnceLock::new(),
            band_departure: std::sync::OnceLock::new(),
            band_anchor: std::sync::OnceLock::new(),
            band_reference: std::sync::OnceLock::new(),
            band_entry_pressure: std::sync::OnceLock::new(),
            face_metric: std::sync::OnceLock::new(),
            bcell_old: None,
            bface_old: None,
            attempt_entry: None,
            cut_sides: [[false; 2]; NDIM],
            real_on_cut: [[false; 2]; NDIM],
            patch_interior: None,
            face_stencil: None,
            prim_stencil: None,
            coverage: None,
            flux_eq: None,
            residual_eq: None,
            cons_eq: None,
            prim_eq: None,
        }];

        for (region, whole_region) in regions.iter().zip(whole) {
            let parent = &levels.last().unwrap().state;
            whole_coverages.push(region_to_domain(
                whole_region,
                &parent.geom.x_lo,
                &parent.geom.dx,
                &parent.geom.index_offset,
            ));
            if parent.fields.mhd.is_some() {
                assert!(
                    NDIM == 2 || NDIM == 3,
                    "mhd refinement: the staggered CT substrate runs on a 2.5D or 3D grid"
                );
                assert!(
                    parent.geom.coords == symbi_geometry::Geometry::Cartesian,
                    "mhd refinement: cartesian only (the emf-reflux curl coefficients are 1/dx)"
                );
            }
            let coverage = region_to_domain(
                region,
                &parent.geom.x_lo,
                &parent.geom.dx,
                &parent.geom.index_offset,
            );
            // the axes this level's whole region spans along a wrapping root axis, read against the
            // root's whole-grid origin and spacing: the level has no face there on any tile
            let this_spans: [bool; NDIM] = match layout {
                Some((global_cells, wraps)) => {
                    let root = &levels[0].state.geom;
                    let cell =
                        |x: f64, ax: usize| ((x - root.x_lo[ax]) / root.dx[ax]).round() as isize;
                    std::array::from_fn(|ax| {
                        wraps[ax]
                            && cell(whole_region.x_lo[ax], ax) <= 0
                            && cell(whole_region.x_hi[ax], ax) >= global_cells[ax] as isize
                    })
                }
                None => [false; NDIM],
            };
            // a region covering its whole parent level leaves the level no leaf cell; such a run
            // wants a finer root grid, so it is refused here with the reason. a tile of the level
            // (a side on a cut) lying wholly under the region leaves leaf cells on other tiles,
            // and evolves none of its own
            let covers_parent = (0..NDIM).all(|ax| {
                coverage.spaces[ax].lo <= parent.geom.interior.spaces[ax].lo
                    && coverage.spaces[ax].hi >= parent.geom.interior.spaces[ax].hi
            });
            let whole_level = if levels.len() == 1 {
                (0..NDIM).all(|ax| {
                    parent.boundaries.lo(ax) != BoundaryType::CoarseFine
                        && parent.boundaries.hi(ax) != BoundaryType::CoarseFine
                })
            } else {
                levels
                    .last()
                    .unwrap()
                    .cut_sides
                    .iter()
                    .flatten()
                    .all(|&cut| !cut)
            };
            if covers_parent && whole_level {
                return Err(symbi_xpu::XpuError {
                    operation: "refinement region",
                    code: 0,
                    detail: format!(
                        "region [{:?}, {:?}] covers its parent level entirely, leaving no leaf \
                         cell on it; a run resolved at that spacing everywhere wants a finer root \
                         grid, or a region strictly inside the parent",
                        region.x_lo, region.x_hi
                    ),
                });
            }
            // a fine side flush with a periodic parent face inherits the periodic boundary and
            // wraps onto the fine level's own opposite side, which is the domain's opposite side
            // only when the patch spans the whole axis
            for ax in 0..NDIM {
                let (c, p) = (&coverage.spaces[ax], &parent.geom.interior.spaces[ax]);
                let lo = c.lo == p.lo && parent.boundaries.lo(ax) == BoundaryType::Periodic;
                let hi = c.hi == p.hi && parent.boundaries.hi(ax) == BoundaryType::Periodic;
                if lo != hi {
                    return Err(symbi_xpu::XpuError {
                        operation: "refinement region",
                        code: 0,
                        detail: format!(
                            "a level-{} refinement patch reaches the periodic face of axis {ax} on one side \
                             only: its fine level would wrap onto its own opposite side; span the whole \
                             periodic axis or keep the patch clear of both faces",
                            levels.len()
                        ),
                    });
                }
            }
            // a patch face lying on a root cut: the fine faces on it live on this tile and
            // the coarse cell their reflux corrects lives on the neighbor. a driver carrying
            // register contributions across cuts takes it as a contributing face; the others
            // refuse it. the root's coarse-fine boundary is a cut by construction (a single
            // hierarchy's root has physical boundaries alone).
            let mut real_on_cut = [[false; 2]; NDIM];
            if levels.len() == 1 {
                if let Some((global_cells, wraps)) = layout {
                    let whole_face = &whole_coverages.last().unwrap().spaces;
                    spans_wrap = std::array::from_fn(|ax| {
                        let off = parent.geom.index_offset[ax];
                        wraps[ax]
                            && whole_face[ax].lo + off == 0
                            && whole_face[ax].hi + off == global_cells[ax] as isize
                    });
                }
                for ax in 0..NDIM {
                    if spans_wrap[ax] {
                        continue;
                    }
                    let whole_face = &whole_coverages.last().unwrap().spaces[ax];
                    real_on_cut[ax][0] = coverage.spaces[ax].lo
                        == parent.geom.interior.spaces[ax].lo
                        && whole_face.lo == coverage.spaces[ax].lo
                        && parent.boundaries.lo(ax) == BoundaryType::CoarseFine;
                    real_on_cut[ax][1] = coverage.spaces[ax].hi
                        == parent.geom.interior.spaces[ax].hi
                        && whole_face.hi == coverage.spaces[ax].hi
                        && parent.boundaries.hi(ax) == BoundaryType::CoarseFine;
                    if (real_on_cut[ax][0] || real_on_cut[ax][1]) && cut_faces == CutFaces::Refuse {
                        return Err(symbi_xpu::XpuError {
                            operation: "refinement region",
                            code: 0,
                            detail: format!(
                                "a refinement patch face on axis {ax} lies on a decomposition cut: the \
                                 coarse cell its reflux corrects is on the neighbor tile, which is \
                                 outside the refined multi-device path; move the cut or the patch \
                                 face by at least one root cell"
                            ),
                        });
                    }
                }
            } else {
                // a deeper patch face on a cut of its parent level: the parent cell its reflux
                // corrects is on the neighbor tile, which receives this face's units across the
                // parent level's cut on a gas level; a magnetized face carries no EMF transport there
                let parent_cuts = levels.last().unwrap().cut_sides;
                let level = levels.len();
                for ax in (0..NDIM).filter(|&ax| !this_spans[ax]) {
                    let whole_face = &whole_coverages.last().unwrap().spaces[ax];
                    real_on_cut[ax][0] = coverage.spaces[ax].lo
                        == parent.geom.interior.spaces[ax].lo
                        && whole_face.lo == coverage.spaces[ax].lo
                        && parent_cuts[ax][0];
                    real_on_cut[ax][1] = coverage.spaces[ax].hi
                        == parent.geom.interior.spaces[ax].hi
                        && whole_face.hi == coverage.spaces[ax].hi
                        && parent_cuts[ax][1];
                    let on_cut = real_on_cut[ax][0] || real_on_cut[ax][1];
                    if on_cut && (cut_faces == CutFaces::Refuse || parent.fields.mhd.is_some()) {
                        return Err(symbi_xpu::XpuError {
                            operation: "refinement region",
                            code: 0,
                            detail: format!(
                                "a level-{level} refinement patch face on axis {ax} lies on a decomposition \
                                 cut: the level-{} cell its reflux corrects is on the neighbor tile, and this \
                                 driver carries no register unit across a cut of level {} for a magnetized \
                                 or a non-contributing build; move the cut or the patch face by at least one \
                                 cell of level {}",
                                level - 1,
                                level - 1,
                                level - 1
                            ),
                        });
                    }
                }
            }
            // fine ghost depth: one above the root's (the prolongation stencil
            // is one order above the evolution reconstruction).
            let ng = root_ng + 1;
            // a real face on a cut whose prolongation stencil reaches past the root halo, on a
            // driver gathering that reach from the owning tiles: its fine ghosts prolong from a prim
            // stencil over the coverage grown by the reach. the stencil carries the newtonian gas
            // primitives and the dye; a relativistic or magnetized level, a
            // curvilinear or mapped root and a curved spacetime keep the halo requirement
            let reach = (ng.div_ceil(RATIO) + prolong_order.ghost_width()) as isize;
            let donated: [[bool; 2]; NDIM] = std::array::from_fn(|ax| {
                let halo = parent.geom.interior.spaces[ax].lo - parent.geom.allocated.spaces[ax].lo;
                let short = cut_faces == CutFaces::Donate && reach > halo;
                [real_on_cut[ax][0] && short, real_on_cut[ax][1] && short]
            });
            let donates = donated.iter().flatten().any(|&d| d);
            // a deeper level's stencil gathers its parent level's cells, coarse-fine ghosts
            // included, from the tiles holding them across the cuts inside the domain
            if donates
                && levels.len() > 1
                && level_spans
                    .last()
                    .unwrap()
                    .iter()
                    .chain(&this_spans)
                    .any(|&s| s)
            {
                let parent_level = levels.len() - 1;
                return Err(symbi_xpu::XpuError {
                    operation: "refinement region",
                    code: 0,
                    detail: format!(
                        "a level-{} refinement patch face lies on a cut of level {parent_level} and its \
                         prolongation stencil reaches past that level's halo; the gathered parent stencil of \
                         a deeper level reads a parent level lying inside the domain, and this one spans a \
                         wrapping axis; deepen the root halo until level {parent_level} holds {reach} ghost \
                         cells or move the face off the cut",
                        parent_level + 1
                    ),
                });
            }
            if donates
                && (parent.fields.mhd.is_some()
                    || parent.physics.regime.is_relativistic()
                    || !uniform_cartesian(parent)
                    || !matches!(parent.geom.spacetime, symbi_geometry::Spacetime::Minkowski))
            {
                return Err(symbi_xpu::XpuError {
                    operation: "refinement region",
                    code: 0,
                    detail: format!(
                        "the refinement patch's real face lies on a decomposition cut and its prolongation \
                         stencil reaches past the root halo; the gathered parent stencil carries the newtonian \
                         gas primitives of a flat uniform cartesian grid alone, and this level is relativistic, \
                         magnetized, curvilinear, mapped or curved; give the root {reach} ghost cells or move \
                         the face off the cut"
                    ),
                });
            }
            let unmet: [[bool; 2]; NDIM] = std::array::from_fn(|ax| {
                [
                    real_on_cut[ax][0] && !donated[ax][0],
                    real_on_cut[ax][1] && !donated[ax][1],
                ]
            });
            validate_coverage(
                &coverage,
                &parent.geom.interior,
                &parent.geom.allocated,
                ng,
                prolong_order,
                unmet,
                levels.len() - 1,
            )
            .map_err(|detail| symbi_xpu::XpuError {
                operation: "refinement region",
                code: 0,
                detail,
            })?;
            let stencil_domain = donates.then(|| {
                Domain::new(std::array::from_fn(|ax| {
                    let (c, a) = (&coverage.spaces[ax], &parent.geom.allocated.spaces[ax]);
                    let lo = if donated[ax][0] {
                        c.lo - reach
                    } else {
                        (c.lo - reach).max(a.lo)
                    };
                    let hi = if donated[ax][1] {
                        c.hi + reach
                    } else {
                        (c.hi + reach).min(a.hi)
                    };
                    Space {
                        name: a.name,
                        lo,
                        hi,
                    }
                }))
            });
            let stencil_fields = (
                parent.fields.prim.pre_field().is_some(),
                parent.fields.prim.chi_field().is_some(),
            );
            // a side of the fine level lying on a cut the patch continues across: past the whole
            // patch's own extent, or across the seam of a wrapping axis the first patch spans
            let cut_sides: [[bool; 2]; NDIM] = std::array::from_fn(|ax| {
                let whole = &whole_coverages.last().unwrap().spaces[ax];
                let (c, p) = (&coverage.spaces[ax], &parent.geom.interior.spaces[ax]);
                let wraps = if levels.len() == 1 {
                    spans_wrap[ax]
                } else {
                    this_spans[ax]
                };
                [
                    c.lo == p.lo
                        && parent.boundaries.lo(ax) == BoundaryType::CoarseFine
                        && (whole.lo != c.lo || wraps),
                    c.hi == p.hi
                        && parent.boundaries.hi(ax) == BoundaryType::CoarseFine
                        && (whole.hi != c.hi || wraps),
                ]
            });

            let n_cells: [usize; NDIM] =
                std::array::from_fn(|ax| coverage.spaces[ax].size() * RATIO);
            let interior_lo: [isize; NDIM] =
                std::array::from_fn(|ax| coverage.spaces[ax].lo * RATIO as isize);
            let dx: [f64; NDIM] = std::array::from_fn(|ax| parent.geom.dx[ax] / RATIO as f64);

            let mut boundaries = Boundaries::<NDIM>::uniform(BoundaryType::CoarseFine);
            for ax in 0..NDIM {
                if coverage.spaces[ax].lo == parent.geom.interior.spaces[ax].lo {
                    boundaries.0[ax][0] = parent.boundaries.lo(ax);
                }
                if coverage.spaces[ax].hi == parent.geom.interior.spaces[ax].hi {
                    boundaries.0[ax][1] = parent.boundaries.hi(ax);
                }
            }

            let mut fine = SimStateGeneric::new_at(
                parent.physics.regime,
                parent.physics.eos,
                parent.physics.metric,
                interior_lo,
                n_cells,
                parent.geom.x_lo,
                dx,
                ng,
                boundaries,
                parent.cfl,
                parent.timestepping,
                parent.ctx.exec.device_id(),
            )?;
            // the fine level shares the parent's origin and places its cells by whole-grid fine
            // index, so a tile's fine cells sit where the single hierarchy's sit, bit for bit
            fine.geom.index_offset =
                std::array::from_fn(|ax| parent.geom.index_offset[ax] * RATIO as isize);
            assert!(
                parent.geom.maps.is_none(),
                "refinement: non-uniform axis maps need a per-level map split (not built)"
            );
            // the passive scalar is a run-level opt-in taken on the root, and a fine level is
            // built fresh, so the dye slots have to be carried down explicitly. the slots are what
            // hold the concentration a fine level's own cells advect.
            let fine = if parent.fields.cons.chi_field().is_some() {
                fine.with_passive_scalar()?
            } else {
                fine
            };
            // a magnetized parent carrying the rollback snapshot hands the same to its fine
            // level, so a rejection restores every level's faces
            let fine = if parent
                .fields
                .mhd
                .as_ref()
                .is_some_and(|m| m.step_snapshot.is_some())
            {
                fine.with_rollback_snapshot()?
            } else {
                fine
            };
            // the retry exclusion is the run's, so every level decides a step's rejection alike
            let mut fine = fine;
            fine.retry_exclusion = parent.retry_exclusion;

            let kernels = make_kernels(&fine);
            kernels.bind_grid(&mut fine)?;
            kernels.validate_grid(&fine, true)?;
            let carries_work = |state: &SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>| {
                state.fields.mhd.as_ref().is_some_and(|mhd| mhd.poynting.is_some())
            };
            if carries_work(parent) != carries_work(&fine) {
                return Err(symbi_xpu::XpuError {
                    operation: "refinement",
                    code: -1,
                    detail: "parent and child require the same CT energy transport".into(),
                });
            }
            let last = levels.last_mut().unwrap();
            last.prim_old = Some(PrimFieldsGeneric::zeros_with_pressure(
                &last.state.geom.allocated,
                last.state.fields.prim.pre_field().is_some(),
            )?);
            last.prim_lerp = Some(PrimFieldsGeneric::zeros_with_pressure(
                &last.state.geom.allocated,
                last.state.fields.prim.pre_field().is_some(),
            )?);
            // the dye concentration is time-interpolated onto the fine coarse-fine ghosts like the
            // rest of the primitive state, so the parent's step-start copy has to carry it.
            if last.state.fields.prim.chi_field().is_some() {
                let alloc = last.state.geom.allocated.clone();
                last.prim_old.as_mut().unwrap().alloc_chi(&alloc)?;
                last.prim_lerp.as_mut().unwrap().alloc_chi(&alloc)?;
            }
            if let Some(pmhd) = last.state.fields.mhd.as_ref() {
                last.bcell_old = Some(array_field_zeros(&last.state.geom.allocated)?);
                // per-component staggered domains (face axis + transverse halo).
                let mut bf: Vec<Field<Sc, NDIM, Mem>> = Vec::with_capacity(NDIM);
                for dd in 0..NDIM {
                    bf.push(Field::zeros(pmhd.bface[dd].domain())?);
                }
                last.bface_old = Some(bf.try_into().unwrap_or_else(|_| unreachable!()));
            }
            let patch_interior = Domain::new(std::array::from_fn(|ax| {
                let whole = &whole_coverages.last().unwrap().spaces[ax];
                Space {
                    name: axis_name(ax),
                    lo: whole.lo * RATIO as isize,
                    hi: whole.hi * RATIO as isize,
                }
            }));
            last.coverage = Some(coverage);
            let mut attempt_entry = ConsFieldsGeneric::zeros_with_energy(
                &fine.geom.allocated,
                fine.fields.cons.has_energy(),
            )?;
            if fine.fields.cons.chi_field().is_some() {
                attempt_entry.alloc_chi(&fine.geom.allocated)?;
            }
            level_spans.push(if levels.len() == 1 {
                spans_wrap
            } else {
                this_spans
            });
            levels.push(LevelData {
                next_clock: (0.0, 0),
                state: fine,
                kernels,
                prim_old: None,
                prim_lerp: None,
                prolong_sweep: std::sync::OnceLock::new(),
                band_departure: std::sync::OnceLock::new(),
                band_anchor: std::sync::OnceLock::new(),
                band_reference: std::sync::OnceLock::new(),
                band_entry_pressure: std::sync::OnceLock::new(),
                face_metric: std::sync::OnceLock::new(),
                bcell_old: None,
                bface_old: None,
                attempt_entry: Some(attempt_entry),
                cut_sides,
                real_on_cut,
                patch_interior: Some(patch_interior),
                face_stencil: None,
                prim_stencil: stencil_domain
                    .map(|domain| PrimStencil::zeros(domain, stencil_fields.0, stencil_fields.1))
                    .transpose()?,
                coverage: None,
                flux_eq: None,
                residual_eq: None,
                cons_eq: None,
                prim_eq: None,
            });
        }

        let mut flux_registers = Vec::with_capacity(levels.len().saturating_sub(1));
        let mut emf_registers = Vec::with_capacity(levels.len().saturating_sub(1));
        let root_cells: [usize; NDIM] =
            std::array::from_fn(|aa| levels[0].state.geom.interior.spaces[aa].size());
        let mut tracer_interfaces = Vec::with_capacity(levels.len().saturating_sub(1));
        for (ll, level) in levels.iter_mut().enumerate() {
            let donor_width = (level.kernels.reconstruction_reach() as usize)
                .max(prolong_order.ghost_width())
                + 1;
            // a side along which the level's child patch spans the wrapping domain continues across
            // the seam, as an interior side does
            let cut: [[bool; 2]; NDIM] = std::array::from_fn(|ax| {
                if level_spans.get(ll + 1).is_some_and(|spans| spans[ax]) {
                    return [false; 2];
                }
                [
                    level.state.boundaries.lo(ax) == BoundaryType::CoarseFine,
                    level.state.boundaries.hi(ax) == BoundaryType::CoarseFine,
                ]
            });
            level.state.composite_ownership = match level.coverage.clone() {
                Some(coverage) => symbi_sim::state::CompositeOwnership::clipped(
                    coverage,
                    &whole_coverages[ll],
                    &level.state.geom.interior,
                    donor_width,
                    cut,
                ),
                None => symbi_sim::state::CompositeOwnership::new(
                    None,
                    &level.state.geom.interior,
                    donor_width,
                ),
            };
        }
        for ll in 0..levels.len().saturating_sub(1) {
            // the out-of-plane magnetic components of a partially gridded chart reflux with the
            // gas; a fully gridded chart and a hydrodynamic run carry none.
            let oop_components = if levels[ll].state.fields.mhd.is_some() {
                DOF - NDIM
            } else {
                0
            };
            let has_energy = levels[ll].state.fields.cons.has_energy();
            let has_dye = levels[ll].state.fields.cons.chi_field().is_some();
            let coverage = levels[ll].coverage.as_ref().unwrap();
            let mut register = FluxRegister::new(
                coverage,
                &levels[ll].state.geom.interior,
                has_energy,
                has_dye,
                oop_components,
            )?;
            let faces = levels[ll + 1].real_on_cut;
            if faces.iter().flatten().any(|&c| c) {
                register = register.with_contributing_faces(
                    coverage,
                    faces,
                    has_energy,
                    has_dye,
                    oop_components,
                )?;
            }
            flux_registers.push(register);
            emf_registers.push(if levels[ll].state.fields.mhd.is_some() {
                let mut register = EmfRegister::new(coverage, &levels[ll].state.geom.interior)?;
                if ll == 0 && faces.iter().flatten().any(|&c| c) {
                    register = register.with_contributing_planes(coverage, faces)?;
                }
                Some(register)
            } else {
                None
            });
            tracer_interfaces.push(interface_faces(
                levels[ll].coverage.as_ref().unwrap(),
                root_cells,
                ll as u8,
            ));
        }
        let tracer_interface_ledgers = (0..tracer_interfaces.len())
            .map(|_| std::cell::RefCell::new(Vec::new()))
            .collect();

        Ok(Hierarchy {
            levels,
            injection_ledger: std::collections::BTreeMap::new(),
            continuous_injection: std::collections::BTreeMap::new(),
            continuous_accretion: std::collections::BTreeMap::new(),
            prolong_order,
            drain_suppressed: false,
            run_levels: None,
            flux_registers,
            emf_registers,
            tracer_interfaces,
            tracer_interface_ledgers,
            tracer_root_global_cells: root_cells,
            tracer_root_offset: [0; NDIM],
            root_wraps: [false; NDIM],
            fine_wraps: spans_wrap,
            nested_wraps: level_spans.iter().skip(2).copied().collect(),
            crash: None,
            equilibrium_mask_radius: None,
            prev_dt_cfl: 0.0,
            forced_fine_rejection: None,
            forced_dt_cap: None,
            forced_level_rejection: None,
            face_entry: None,
            prim_entry: Vec::new(),
            level_face_entry: Vec::new(),
            priming: false,
            closure_prescribed: false,
            blend_across_tiles: false,
            pending_interface: None,
            continuous_domain: None,
            balance_aware_transfer: None,
        })
    }
}
