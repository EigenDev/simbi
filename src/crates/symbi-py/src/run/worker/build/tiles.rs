// =============================================================================
// tiles.rs
//
// construct the held double-precision tiles and supply their session callbacks.
//
// usage:
//  gas_tiles!(worker, 2, Cartesian, Cartesian, Newtonian)
// =============================================================================

macro_rules! gas_tiles {
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty, $regime:ident) => {
        gas_tiles!($worker, $d, $geom, $geom_ty, $regime, $d)
    };
    // `$dof` momentum components on the `$d`-dimensional grid: one more on a swirl run, whose
    // azimuthal momentum rides a two-dimensional kerr-schild grid
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty, $regime:ident, $dof:tt) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        let whole = &$worker.layout.whole;
        let n = whole.cells;
        let owned = $worker.owned;
        let agreed = $worker.agreed;
        type Sim = SimDefaultGeneric<$regime, $d, $dof, $geom_ty, EosSelect<f64>>;
        let mut tiles = Vec::with_capacity($worker.layout.mine.len());
        for &flat in &$worker.layout.mine {
            let tile = $worker.layout.place_with_seam(flat);
            let tile_lo = tile.offset;
            let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                .placed(whole, &tile)
                .ghosts(kernels::ghost_width(cfg))
                .cfl(cfg.cfl)
                .timestepping(cfg.timestepping)
                .cyl_plane(cfg.cyl_plane)
                .allocate()
                .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                .set_initial_indexed(|idx, _x| {
                    let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                    Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]))
                })
                .build();
            // the dye on this tile, indexed from the global dye by the tile's global cells;
            // the halo exchange moves prim.chi across the cuts
            let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
            // gravity / accretion sinks plus bonded fragments and shaped walls, every tile
            // holding the whole set at their global positions
            let sim = if !bodies::carries_bodies(cfg) && cfg.bonded_assembly.is_none() {
                sim
            } else {
                assembly::attach_bodies_and_fragments!(sim, cfg, $d)
            };
            // the clock and the mesh motion, every tile carrying the same a(t)
            let mut sim = sim;
            seed_run_state(&mut sim, cfg)?;
            // the declared perturbation at the tile's own cell centers, the single grid's; with a
            // declared stationary target the session lays it over the target, after the probe
            let has_energy = sim.fields.cons.has_energy();
            if cfg.equilibrium_json.is_none() {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
            }
            let settings = kernels::KernelSettings::of(cfg, <$regime as Regime<f64, $d>>::SPEC);
            let sub = kernels::gas_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
            tiles.push((sim, sub));
        }
        if cfg.seeds_tracers() {
            // the conserved density of each row through the conversion that seeds a cell's
            // conserved state: the stated density of a newtonian gas, and of a relativistic
            // gas the stated density times the lorentz factor of the row's velocity
            let eos = kernels::host_eos(cfg);
            $worker.seed_tracers(&mut tiles, |address: usize| {
                let row = &prims[address];
                let prim = Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]));
                <$regime as Regime<f64, $dof>>::to_conserved(&$regime, &eos, &prim).den()
            })?;
        }
        // the declared stationary target, seeded on each tile at its cell centres (t = 0) for the
        // probe the session runs before the restart restores the state
        let has_energy = tiles[0].0.fields.cons.has_energy();
        let expression = assembly::declared_equilibrium!(cfg, $d, has_energy);
        let seed = expression.as_ref().map(|expression| {
            move |sim: &Sim| {
                sim.seed_cells(|x| {
                    let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                    symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                })
            }
        });
        let perturb = |sim: &mut Sim| -> Result<(), String> {
            assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
            Ok(())
        };
        // the write of a tile from the rows evaluated once the session has agreed on the
        // scales of the excision floors: the statement of the build, over the same cells
        let write = |sim: &Sim, flat: usize, held: &OwnedRows| {
            for idx in sim.geom.interior.iter() {
                let row = held.row::<$d>(flat, &idx);
                sim.seed_cell(idx, &Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof])));
            }
        };
        let floors = agreed_floors(&tiles, cfg.excision_radius);
        worker_session(
            $worker,
            tiles,
            seed.as_ref().map(|f| f as &dyn Fn(&Sim)),
            expression.as_ref().map(|_| &perturb as &dyn Fn(&mut Sim) -> Result<(), String>),
            agreed.map(|seed| (seed, &write as &dyn Fn(&Sim, usize, &OwnedRows), &floors as &dyn Fn(_, f64, f64) -> _))
        )
    }};
}

// the tiles of a magnetized adiabatic gas this worker holds and the session over them. the
// regime is `$regime`; `$density` gives the conserved density of the whole grid's row at a
// container address, the weight that apportions the tracer population
macro_rules! magnetized_gas_tiles {
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty, $regime:ident, $density:expr) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        let whole = &$worker.layout.whole;
        let n = whole.cells;
        let owned = $worker.owned;
        let bufs = $worker.bufs;
        let agreed = $worker.agreed;
        type Sim = SimDefaultGeneric<$regime, $d, 3, $geom_ty, EosSelect<f64>>;
        if owned.is_none() && bufs.len() < 3 {
            return Err(format!("mhd needs 3 staggered b-field generators, got {}", bufs.len()));
        }
        let mut tiles = Vec::with_capacity($worker.layout.mine.len());
        for &flat in &$worker.layout.mine {
            let tile = $worker.layout.place_with_seam(flat);
            let (tile_lo, m) = (tile.offset, tile.cells);
            // the tile's own magnetic points: a face it shares with a neighbor carries one
            // global index, so both tiles hold one value
            let magnetic = tile_magnetic::<$d>(owned, bufs, flat, n, m, tile_lo);
            let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                .placed(whole, &tile)
                .cfl(cfg.cfl)
                .timestepping(cfg.timestepping)
                .cyl_plane(cfg.cyl_plane)
                .allocate()
                .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                .set_initial_indexed(|idx, _x| {
                    let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                    MhdPrim::new(
                        Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                        Tensor::new(cell_magnetic::<$d>(magnetic_components::<$d>(cfg), &magnetic, &[0; $d], idx, m)),
                    )
                })
                .seed_faces_indexed(&magnetic[0..$d])
                .build();
            // the immersed bodies and their shaped walls, every tile holding the whole set
            let sim = if !bodies::carries_bodies(cfg) { sim } else { assembly::attach_bodies_and_shapes!(sim, cfg, $d) };
            let settings = kernels::KernelSettings::of(cfg, <$regime as Regime<f64, $d>>::SPEC);
            let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
            tiles.push((sim, sub));
        }
        if cfg.seeds_tracers() {
            $worker.seed_tracers(&mut tiles, $density)?;
        }
        // the write of a tile from the rows and points evaluated under agreed values: the
        // statements of the build above, over the same cells and faces
        let write = |sim: &Sim, flat: usize, held: &OwnedRows| {
            let m: [usize; $d] = std::array::from_fn(|ax| (sim.geom.interior.spaces[ax].hi - sim.geom.interior.spaces[ax].lo) as usize);
            let magnetic = tile_magnetic::<$d>(Some(held), &[], flat, n, m, [0; $d]);
            for idx in sim.geom.interior.iter() {
                let row = held.row::<$d>(flat, &idx);
                sim.seed_cell(
                    idx,
                    &MhdPrim::new(
                        Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                        Tensor::new(cell_magnetic::<$d>(magnetic_components::<$d>(cfg), &magnetic, &[0; $d], idx, m)),
                    ),
                );
            }
            for axis in 0..$d {
                sim.seed_face_indexed(axis, &magnetic[axis]);
            }
        };
        let floors = agreed_floors(&tiles, cfg.excision_radius);
        worker_session($worker, tiles, None, None, agreed.map(|seed| (seed, &write as &dyn Fn(&Sim, usize, &OwnedRows), &floors as &dyn Fn(_, f64, f64) -> _)))
    }};
}

macro_rules! iso_tiles {
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty) => {
        iso_tiles!($worker, $d, $geom, $geom_ty, $d)
    };
    // `$dof` momentum components on the `$d`-dimensional grid
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty, $dof:tt) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        let whole = &$worker.layout.whole;
        let n = whole.cells;
        let owned = $worker.owned;
        type Sim = SimDefaultGeneric<IsoNewtonian, $d, $dof, $geom_ty, Isothermal<f64>>;
        let mut tiles = Vec::with_capacity($worker.layout.mine.len());
        for &flat in &$worker.layout.mine {
            let tile = $worker.layout.place_with_seam(flat);
            let tile_lo = tile.offset;
            let sim = Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, $geom)
                .placed(whole, &tile)
                .cfl(cfg.cfl)
                .timestepping(cfg.timestepping)
                .cyl_plane(cfg.cyl_plane)
                .allocate()
                .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                .set_initial_indexed(|idx, _x| {
                    let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                    PrimG::<f64, $dof, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
                })
                .build();
            // the dye on this tile, indexed from the global dye by the tile's global cells;
            // the halo exchange moves prim.chi across the cuts
            let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
            // gravity / accretion sinks plus bonded fragments and shaped walls, every tile
            // holding the whole set at their global positions
            let sim = if !bodies::carries_bodies(cfg) && cfg.bonded_assembly.is_none() {
                sim
            } else {
                assembly::attach_bodies_and_fragments!(sim, cfg, $d)
            };
            // the clock and the mesh motion, every tile carrying the same a(t)
            let mut sim = sim;
            seed_run_state(&mut sim, cfg)?;
            // the declared perturbation at the tile's own cell centers, the single grid's; with a
            // declared stationary target the session lays it over the target, after the probe
            if cfg.equilibrium_json.is_none() {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, false);
            }
            let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);
            let sub = kernels::iso_kernels(sim.substrate(), &settings).map_err(|e| format!("tile {flat}: {e}"))?;
            assembly::seed_local_cs2!(sim, sub, cfg, prims, owned, flat, tile_lo, n, whole, $d);
            tiles.push((sim, sub));
        }
        if cfg.seeds_tracers() {
            $worker.seed_tracers(&mut tiles, |address| prims[address][0])?;
        }
        // the declared stationary target, seeded on each tile at its cell centres (t = 0) for the
        // probe the session runs before the restart restores the state
        let has_energy = tiles[0].0.fields.cons.has_energy();
        let expression = assembly::declared_equilibrium!(cfg, $d, has_energy);
        let seed = expression.as_ref().map(|expression| {
            move |sim: &Sim| {
                sim.seed_cells(|x| {
                    let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                    symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                })
            }
        });
        let perturb = |sim: &mut Sim| -> Result<(), String> {
            assembly::lay_perturbation!(sim, cfg, $d, $dof, false);
            Ok(())
        };
        worker_session($worker, tiles, seed.as_ref().map(|f| f as &dyn Fn(&Sim)), expression.as_ref().map(|_| &perturb as &dyn Fn(&mut Sim) -> Result<(), String>), None)
    }};
}

macro_rules! imhd_tiles {
    ($worker:ident, $d:tt, $geom:expr, $geom_ty:ty) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        let whole = &$worker.layout.whole;
        let n = whole.cells;
        let bufs = $worker.bufs;
        type Sim = SimDefaultGeneric<IsothermalMhd, $d, 3, $geom_ty, Isothermal<f64>>;
        if bufs.len() < 3 {
            return Err(format!("imhd needs 3 staggered b-field generators, got {}", bufs.len()));
        }
        let mut tiles = Vec::with_capacity($worker.layout.mine.len());
        for &flat in &$worker.layout.mine {
            let tile = $worker.layout.place_with_seam(flat);
            let (tile_lo, m) = (tile.offset, tile.cells);
            let tile_faces: Vec<Vec<f64>> =
                (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
            let sim = Sim::build(IsothermalMhd, Isothermal { cs: cfg.cs }, $geom)
                .placed(whole, &tile)
                .cfl(cfg.cfl)
                .timestepping(cfg.timestepping)
                .cyl_plane(cfg.cyl_plane)
                .allocate()
                .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                .set_initial_indexed(|idx, _x| {
                    let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                    let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                    MhdPrimG::<f64, 3, IsoModel>::new(
                        PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])),
                        Tensor::new(mag),
                    )
                })
                .seed_faces_indexed(&tile_faces)
                .build();
            // the immersed bodies and their shaped walls, every tile holding the whole set
            let sim = if !bodies::carries_bodies(cfg) { sim } else { assembly::attach_bodies_and_shapes!(sim, cfg, $d) };
            let settings = kernels::KernelSettings::of(cfg, <IsothermalMhd as Regime<f64, $d>>::SPEC);
            let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
            assembly::seed_mhd_local_cs2!(sim, cfg, prims, tile_lo, n, whole, $d);
            tiles.push((sim, sub));
        }
        if cfg.seeds_tracers() {
            $worker.seed_tracers(&mut tiles, |address| prims[address][0])?;
        }
        worker_session($worker, tiles, None, None, None)
    }};
}

pub(super) use {gas_tiles, imhd_tiles, iso_tiles, magnetized_gas_tiles};
