// =============================================================================
// refined.rs
//
// build a hierarchy per in-process tile and seed each level on the whole grid.
//
// usage:
//  build_and_run_hydro_decomposed_refined!
// =============================================================================

/// the multi-gpu (gpus>1) refined hydro path: per-tile static-refinement hierarchies driven by the
/// `evolve_hierarchy_decomposed` (a halo exchange on every level).
/// each tile builds its root slab + the global refinement regions clipped to that slab (down to the
/// first region it misses); a patch that spans a cut is split into the abutting tiles and the
/// halos of every refined level are exchanged at the cut. output writes each level from the tiles
/// carrying it through the multi-level checkpoint writer. hydro with nested refined regions,
/// carrying user sources and driven boundaries, and immersed bodies (with shapes) under one
/// refined region -- each attached per tile and evolved in lockstep, matching the single
/// hierarchy bit for bit. mass-transport tracers use global owners and migrate complete records
/// across cuts. mesh motion and bonded fragments are carried by the single hierarchy alone.
macro_rules! build_and_run_hydro_decomposed_refined {
    (
        $cfg:expr, $prims:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty,
        $eos:expr, $eos_ty:ty, prim = |$row:ident| $prim:expr, kernels = |$s:ident, $role:ident| $kernels:expr
    ) => {
        refined::build_and_run_hydro_decomposed_refined!(
            $cfg, $prims, $regime, $regime_ty, $d, $geom, $geom_ty, $eos, $eos_ty,
            prim = |$row| $prim, kernels = |$s, $role| $kernels, closure = |_tiles| {}
        )
    };
    (
        $cfg:expr, $prims:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty,
        $eos:expr, $eos_ty:ty, prim = |$row:ident| $prim:expr, kernels = |$s:ident, $role:ident| $kernels:expr,
        closure = |$closure_tiles:ident| $closure:expr
    ) => {{
        use symbi::sim::decomp::unflatten;
        use symbi::sim::refinement::launched::receiving_faces_of_tile;
        use symbi_sim::atlas::TileId;
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        type Sim = SimDefault<$regime_ty, $d, $geom_ty, $eos_ty>;
        // the per-tile / global hierarchy type. DOF = D for hydro; the kernel set is the substrate's
        // associated type (matches what `sim.substrate()` yields).
        type Hier = Hierarchy<
            $regime_ty,
            $d,
            $d,
            $geom_ty,
            $eos_ty,
            DefaultSpace,
            DefaultMemory,
            <Sim as symbi::prelude::SimSubstrate<DefaultMemory, f64, $d>>::KernelSet,
        >;

        // the refined decomposition carries plain hydro. the combinations below each need their own
        // cross-level multi-tile handling, so they are refused.

        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        // the dye spans the root grid in the order of the rows; each tile reads its own cells
        check_whole_grid_dye(&cfg.chi_ic, total)?;
        let partition = layout::tile_partition(n, cfg)?;
        let counts = partition.counts();
        let dx: [f64; $d] = std::array::from_fn(|ax| cfg.dx[ax]);
        let ntiles: usize = counts.iter().product();
        let prolong = layout::prolong_order_for(&cfg.reconstruction_name);
        let regions = layout::refinement_regions_nd::<$d>(&cfg.refinement_regions)?;
        // the level-1 patch in root cells, whose faces on cuts carry register units across them,
        // and every level's patch in its parent's cells with the tile grid of each refined level
        let root_patch = layout::launch_patch::<$d>(cfg)?;
        let patches = layout::nested_patches::<$d>(cfg)?;
        let level_partitions = symbi::sim::refinement::launched::nested_partitions(&partition, &patches)?;
        // immersed bodies give each tile's own deepest level the full bodies; the body couples to
        // the run's finest level alone, so a tile holding fewer levels adds no reaction

        let whole = layout::whole_grid::<$d>(cfg);
        // build N per-tile hierarchies (root slab + the clipped region, or single-level).
        let mut tiles: Vec<Hier> = Vec::with_capacity(ntiles);
        for flat in 0..ntiles {
            let tc = unflatten(flat, counts);
            // the tile's place on the whole grid, and the refinement regions its extent holds
            let tile = whole.place(&partition, tc);
            let tile_lo = tile.offset;
            let tile_regions = layout::clip_regions_to_tile::<$d>(&regions, &whole, &tile);
            let dev = flat as i32;
            let built = symbi::symbi_xpu::with_device(dev, || -> Result<Hier, String> {
                let sim = Sim::build($regime, $eos, $geom)
                    .placed(&whole, &tile)
                    .ghosts(kernels::ghost_width(cfg))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let $row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                        $prim
                    })
                    .build();
                // the physical clock starts at start_time on the root, and the hierarchy built
                // from it starts every fine level there, as on the single hierarchy; the root
                // carries the user timestep clamp the hierarchy applies
                let mut sim = sim;
                seed_run_state(&mut sim, cfg)?;
                // the dye rides on the root; the hierarchy carries it onto the fine levels
                let sim = if !cfg.dyed() {
                    sim
                } else {
                    let sim = sim
                        .with_passive_scalar()
                        .map_err(|e| format!("tile {flat} dye allocation: {e:?}"))?;
                    seed_tile_dye(&sim, &cfg.chi_ic, tile_lo, n);
                    sim
                };
                // every level of the tile carries the configured numerics, the user sources, the
                // driven boundaries and the gradient walls; the tile root carries the excision
                let kernels_of = |$s: &Sim, $role: kernels::LevelRole| $kernels;
                let sub = kernels_of(&sim, kernels::LevelRole::Root);
                let make = |s: &Sim| kernels_of(s, kernels::LevelRole::Fine);
                // a patch face on a root cut contributes its register units to the tile across the
                // cut, and a tile beside such a face holds the receiving register of the cells it
                // corrects
                let mut h = if tile_regions.is_empty() {
                    let h = Hierarchy::single(sim, sub);
                    match receiving_faces_of_tile(&partition, root_patch, TileId(flat as u32)) {
                        Some((patch_local, faces)) => h
                            .with_receiving_register(&patch_local, faces)
                            .map_err(|e| format!("tile {flat} receiving register: {e:?}"))?,
                        None => h,
                    }
                } else {
                    // a patch spanning a periodic axis cut into tiles has no face along it and its
                    // level wraps across the tiles, as the root does
                    let (clipped, whole_patch): (Vec<_>, Vec<_>) = tile_regions.iter().copied().unzip();
                    let ring = whole.topology(counts);
                    Hierarchy::with_refinement_placed(sim, sub, &clipped, &whole_patch, prolong, make, n, std::array::from_fn(|ax| ring.is_periodic(ax)), symbi::sim::refinement::CutFaces::Donate)
                        .map_err(|e| format!("tile {flat} refinement build: {e:?}"))?
                };
                // a tile whose finest level lies beside a finer patch face on a cut of that level
                // holds the receiving register of the cells the face's units correct
                let finest = h.levels.len() - 1;
                if finest >= 1 && finest < patches.len() {
                    if let Some((patch_local, faces)) = symbi::sim::refinement::launched::nested_receiving_faces_of_tile(
                        &partition,
                        &level_partitions,
                        &patches,
                        TileId(flat as u32),
                        finest,
                    ) {
                        h = h
                            .with_receiving_register_at(finest, &patch_local, faces)
                            .map_err(|e| format!("tile {flat} level-{finest} receiving register: {e:?}"))?;
                    }
                }
                // immersed bodies on every tile hierarchy at their global positions: the finest
                // level owns the full (accreting) bodies, coarser levels a gravity-only proxy —
                // finest-owns-bodies per tile. the decomposed driver sums the backward feedback
                // across tiles and advances every tile's bodies identically; the clipped sink
                // containment (sphere overlap with a tile must lie inside its fine level) is
                // asserted each step.
                if bodies::carries_bodies(cfg) {
                    h = h.with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg));
                    h.attach_body_shapes(bodies::build_body_shapes_and_horizon(cfg));
                }
                // the root exchange closes a periodic axis cut into tiles across its seam; a refined
                // patch keeps clear of the seam, whose faces are cuts to the refinement build
                let ring = whole.topology(counts);
                h.set_root_layout(n, tile_lo, std::array::from_fn(|ax| ring.is_periodic(ax)));
                Ok(h)
            })?;
            tiles.push(built);
        }
        // a locally isothermal closure installed whole on every tile and level before the seed
        {
            let $closure_tiles = &mut tiles;
            $closure;
        }
        // fine seeding + prime, decomposition-aware and after every tile exists: the seed
        // prolongs conserved components, whose cut ghosts only the dedicated cons exchange
        // fills -- seeded per tile inside the loop, a patch spanning a cut prolongs from the
        // tile's standalone boundary fill and the run differs from its monolithic twin before
        // the first step. prime runs a c2p audit per level, so it follows the seed.
        {
            // one tile per device, and the same transport selection as the evolve loop
            // (`run_refined_decomposed_loop`): peer copies on gpu, plain copies on host.
            let devices: Vec<i32> = (0..tiles.len() as i32).collect();
            #[cfg(feature = "gpu")]
            let seed_transport = symbi::sim::decomp::PeerCopy;
            #[cfg(not(feature = "gpu"))]
            let seed_transport = symbi::sim::decomp::LocalCopy;
            symbi::sim::refinement::seed_decomposed_fine_from_coarse(
                &tiles,
                counts,
                &devices,
                &seed_transport,
            )
            .map_err(|e| format!("decomposed fine seed: {e:?}"))?;
            // every unit a nested patch face on a cut contributes lands on a tile holding its
            // receiving face
            for (i, h) in tiles.iter().enumerate() {
                for (level, reg) in h.flux_registers.iter().enumerate().skip(1) {
                    for (idx, _, _) in reg.contributing() {
                        let (ax, side) = (idx / 2, idx % 2);
                        let mut tc = unflatten(i, counts);
                        tc[ax] = if side == 0 { tc[ax].wrapping_sub(1) } else { tc[ax] + 1 };
                        let received = (tc[ax] < counts[ax])
                            .then(|| &tiles[symbi::sim::decomp::flatten(tc, counts)])
                            .and_then(|j| j.flux_registers.get(level))
                            .is_some_and(|r| r.inboxes().into_iter().any(|(f, _, _)| f == idx));
                        if !received {
                            return Err(format!(
                                "tile {i}'s level-{} patch face {idx} lies on a cut of level {level} and no tile \
                                 across the cut holds its receiving face",
                                level + 1
                            ));
                        }
                    }
                }
            }
            // the declared stationary target on every level of every tile, its imbalance read off
            // the tiled probe per level; a fresh run seeded from it starts there, as the single
            // hierarchy does. the probe prolongs the target's coarse-fine ghosts from the root
            // halo, so a tile reading a gathered prim stencil is refused before it
            if cfg.equilibrium_json.is_some() && tiles.iter().any(|h| h.levels.iter().any(|l| l.prim_stencil.is_some())) {
                return Err("a refinement patch face on a decomposition cut prolongs its fine ghosts past the root halo \
                            from a gathered parent stencil of the gas primitives and the dye; a declared stationary \
                            target prolongs further parent data past that halo; give the root the full prolongation \
                            reach in ghost cells or move the face off the cut"
                    .into());
            }
            if let Some(target) = cfg.equilibrium_json.as_ref() {
                use symbi_hydro::state::PrimFromSlots;
                let declared = symbi_source_compile::EquilibriumConfig::from_json(target)
                    .map_err(|e| format!("stationary target parse: {e}"))?;
                let has_energy = tiles[0].levels[0].state.fields.cons.has_energy();
                let expected = 1 + $d + usize::from(has_energy);
                if declared.outputs.len() != expected || declared.dim != $d {
                    return Err(format!(
                        "the declared stationary target supplies {} components on a {}-dimensional grid; this run needs {expected} on a {}-dimensional grid",
                        declared.outputs.len(), declared.dim, $d
                    ));
                }
                let expression = declared
                    .to_expression()
                    .map_err(|e| format!("the declared stationary target does not load: {e:?}"))?;
                symbi::sim::refinement::with_equilibrium_decomposed(&mut tiles, counts, &devices, &seed_transport, |x| {
                    let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                    <<$regime_ty as Regime<f64, $d>>::Prim as PrimFromSlots<f64, $d>>::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                })
                .map_err(|e| format!("stationary target: {}", e.detail))?;
                if cfg.seed_from_equilibrium {
                    for (k, h) in tiles.iter_mut().enumerate() {
                        symbi::symbi_xpu::with_device(devices[k], || h.seed_equilibrium());
                    }
                }
            }
            for (k, h) in tiles.iter_mut().enumerate() {
                // the declared perturbation over the seeded levels at their own cell centers,
                // the covered coarse cells re-restricted, as the single hierarchy lays it
                let has_energy = h.levels[0].state.fields.cons.has_energy();
                if assembly::lay_perturbation!(h, cfg, $d, $d, has_energy) {
                    symbi::symbi_xpu::with_device(devices[k], || h.sync_perturbed());
                }
                symbi::symbi_xpu::with_device(devices[k], || h.prime());
            }
            // each refined level primes again from its parent's crossed cut halos, a patch face on a
            // cut prolonging past the parent's halo from the primed neighbors
            symbi::sim::refinement::prime_decomposed_levels(&mut tiles, counts, &devices, &seed_transport)?;
        }

        let offsets = layout::tile_offsets(&partition);
        let grid = layout::decomposed_grid::<$d>(cfg, tiles[0].levels[0].state.geom.ng);
        // the population seeds once from the whole seeded hierarchy, as the single hierarchy seeds
        // its own, and each tile keeps the records its cells own; the whole hierarchy lives for that
        // seeding alone
        if cfg.n_tracers > 0 {
            let global = symbi::symbi_xpu::with_device(0, || -> Result<Hier, String> {
                let kernels_of = |$s: &Sim, $role: kernels::LevelRole| $kernels;
                let groot = Sim::build($regime, $eos, $geom)
                    .cells(n)
                    .ghosts(kernels::ghost_width(cfg))
                    .origin(std::array::from_fn(|ax| cfg.x_lo[ax]))
                    .spacing(dx)
                    .coord_maps(layout::axis_maps::<$d>(cfg))
                    .boundaries(layout::boundaries_nd::<$d>(&cfg.boundaries))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("global seeding allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let $row = &prims[global_lin::<$d>(&[0; $d], &idx, &n)];
                        $prim
                    })
                    .build();
                let gsub = kernels_of(&groot, kernels::LevelRole::Fine);
                let gh = Hierarchy::with_refinement(groot, gsub, &regions, prolong, |s: &Sim| kernels_of(s, kernels::LevelRole::Fine))
                    .map_err(|e| format!("global refinement build: {e:?}"))?;
                gh.seed_fine_from_coarse().map_err(|e| format!("global fine seed: {e:?}"))?;
                Ok(gh)
            })?;
            symbi::sim::refinement::seed_decomposed_hierarchy_tracers(&global, &mut tiles, cfg.n_tracers);
            // an ito run carries the seeded population as continuous tracers on every level of every
            // tile, as the single hierarchy converts its own
            if let Some(order) = tracers::configured_ito_order(cfg)? {
                for tile in &mut tiles {
                    for level in &mut tile.levels {
                        tracers::convert_seeded_tracers(&mut level.state, order)?;
                    }
                }
            }
        }
        run_refined_decomposed_loop(cfg, tiles, offsets, grid, counts)
    }};
}

/// the refined magnetized tiles (newtonian, relativistic or isothermal MHD): each tile hierarchy is
/// its root slab seeded from its slice of the global staggered faces and the refinement regions
/// clipped to it, with the numerics the single hierarchy installs on every level; the fine levels
/// seed from their parents after the root cut halos are exchanged. `$prim` builds a cell's primitive
/// from its row and its cell field.
macro_rules! build_and_run_magnetized_decomposed_refined {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $eos:expr, $eos_ty:ty, $prim:expr) => {
        refined::build_and_run_magnetized_decomposed_refined!(
            $cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, $eos, $eos_ty, $prim, closure = |_tiles| {}
        )
    };
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $eos:expr, $eos_ty:ty, $prim:expr,
     closure = |$closure_tiles:ident| $closure:expr) => {{
        use symbi::sim::decomp::unflatten;
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let bufs: &[Vec<f64>] = $bufs;
        type Sim = SimDefaultGeneric<$regime_ty, $d, 3, $geom_ty, $eos_ty>;

        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        if bufs.len() < 3 {
            return Err(format!("mhd needs 3 staggered b-field generators, got {}", bufs.len()));
        }
        let partition = layout::tile_partition(n, cfg)?;
        let counts = partition.counts();
        let dx: [f64; $d] = std::array::from_fn(|ax| cfg.dx[ax]);
        let ntiles: usize = counts.iter().product();
        let prolong = layout::prolong_order_for(&cfg.reconstruction_name);
        let regions = layout::refinement_regions_nd::<$d>(&cfg.refinement_regions)?;
        if regions.len() > 1 && !cfg.bodies.is_empty() && !gated_nested_magnetized_bodies(cfg, $d, regions.len()) {
            return Err(format!(
                "immersed bodies with {} nested refinement levels on magnetized tiles (gpus > 1) are \
                 gated for one draining sink on a 2.5D cartesian newtonian MHD run alone (PLM, RK2, \
                 HLLE, contact EMF, linear spacing, outflow walls, three levels, no resistive, \
                 viscous, excised, driven or user-source term); run on one device or keep one \
                 refinement region",
                regions.len() + 1
            ));
        }
        // the kernels the single magnetized hierarchy installs on every level: the solver, the edge
        // EMF method, the viscosity, the resistivity and the driven boundaries in Driven-id order;
        // the tile root alone carries the excision
        let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
        let kernels_of = |s: &Sim| kernels::mhd_kernels(s.substrate(), &settings, kernels::LevelRole::Fine).expect("refined kernel set");

        let whole = layout::whole_grid::<$d>(cfg);
        let mut tiles = Vec::with_capacity(ntiles);
        for flat in 0..ntiles {
            let tc = unflatten(flat, counts);
            // the tile's place on the whole grid, and the refinement regions its extent holds
            let tile = whole.place(&partition, tc);
            let (tile_lo, m) = (tile.offset, tile.cells);
            let tile_regions = layout::clip_regions_to_tile::<$d>(&regions, &whole, &tile);
            let dev = flat as i32;
            let built = symbi::symbi_xpu::with_device(dev, || -> Result<_, String> {
                // the tile's slice of each global face buffer: a face shared by two tiles reads the
                // same global value in both
                let tile_faces: Vec<Vec<f64>> =
                    (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
                let mut sim = Sim::build($regime, $eos, $geom)
                    .placed(&whole, &tile)
                    .ghosts(kernels::ghost_width(cfg))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                        $prim(&prims[global_lin::<$d>(&tile_lo, &idx, &n)], mag)
                    })
                    .seed_faces_indexed(&tile_faces)
                    .build();
                // the physical clock and the user timestep clamp ride on the root, as on the single
                // hierarchy
                seed_run_state(&mut sim, cfg)?;
                let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                let ring = whole.topology(counts);
                let mut h = if tile_regions.is_empty() {
                    Hierarchy::single(sim, sub)
                } else {
                    // the build sees the whole grid and its wrapping axes: a patch spanning a
                    // periodic axis cut into tiles has no face along it and wraps across the seam
                    let (clipped, whole_patch): (Vec<_>, Vec<_>) = tile_regions.iter().copied().unzip();
                    Hierarchy::with_refinement_placed(sim, sub, &clipped, &whole_patch, prolong, kernels_of, n, std::array::from_fn(|ax| ring.is_periodic(ax)), symbi::sim::refinement::CutFaces::Contribute)
                        .map_err(|e| format!("tile {flat} refinement build: {e:?}"))?
                };
                // the sinks on each tile's finest level at their global positions, gravity-only
                // proxies below, as on the single hierarchy
                if bodies::carries_bodies(cfg) {
                    h = h.try_with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg)).map_err(|e| format!("tile {flat}: {e}"))?;
                }
                h.set_root_layout(n, tile_lo, std::array::from_fn(|ax| ring.is_periodic(ax)));
                Ok(h)
            })?;
            tiles.push(built);
        }
        // a locally isothermal closure installed whole on every tile and level before the seed
        {
            let $closure_tiles = &mut tiles;
            $closure;
        }
        // the fine levels seed from their parents once every tile exists and the root cut halos are
        // exchanged; prime audits each level's recovery after the seed
        {
            let devices: Vec<i32> = (0..tiles.len() as i32).collect();
            #[cfg(feature = "gpu")]
            let seed_transport = symbi::sim::decomp::PeerCopy;
            #[cfg(not(feature = "gpu"))]
            let seed_transport = symbi::sim::decomp::LocalCopy;
            symbi::sim::refinement::seed_decomposed_fine_from_coarse(&tiles, counts, &devices, &seed_transport)
                .map_err(|e| format!("decomposed fine seed: {e:?}"))?;
            for (k, h) in tiles.iter_mut().enumerate() {
                symbi::symbi_xpu::with_device(devices[k], || h.prime());
            }
        }
        let offsets = layout::tile_offsets(&partition);
        let grid = layout::decomposed_grid::<$d>(cfg, tiles[0].levels[0].state.geom.ng);
        // the population seeds once from the whole seeded hierarchy, as the single hierarchy seeds
        // its own, and each tile keeps the records its cells own; the whole hierarchy lives for that
        // seeding alone
        if cfg.n_tracers > 0 {
            let global = {
                let groot = Sim::build($regime, $eos, $geom)
                    .cells(n)
                    .ghosts(kernels::ghost_width(cfg))
                    .origin(std::array::from_fn(|ax| cfg.x_lo[ax]))
                    .spacing(dx)
                    .coord_maps(layout::axis_maps::<$d>(cfg))
                    .boundaries(layout::boundaries_nd::<$d>(&cfg.boundaries))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("global seeding allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &[0; $d], idx, n);
                        $prim(&prims[global_lin::<$d>(&[0; $d], &idx, &n)], mag)
                    })
                    .seed_faces_indexed(&bufs[0..$d])
                    .build();
                let gsub = kernels_of(&groot);
                let gh = Hierarchy::with_refinement(groot, gsub, &regions, prolong, kernels_of)
                    .map_err(|e| format!("global refinement build: {e:?}"))?;
                gh.seed_fine_from_coarse().map_err(|e| format!("global fine seed: {e:?}"))?;
                gh
            };
            symbi::sim::refinement::seed_decomposed_hierarchy_tracers(&global, &mut tiles, cfg.n_tracers);
            if let Some(order) = tracers::configured_ito_order(cfg)? {
                for tile in &mut tiles {
                    for level in &mut tile.levels {
                        tracers::convert_seeded_tracers(&mut level.state, order)?;
                    }
                }
            }
        }
        run_refined_decomposed_loop(cfg, tiles, offsets, grid, counts)
    }};
}

pub(super) use {
    build_and_run_hydro_decomposed_refined, build_and_run_magnetized_decomposed_refined,
};
