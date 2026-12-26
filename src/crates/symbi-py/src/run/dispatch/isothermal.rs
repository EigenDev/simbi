// =============================================================================
// isothermal.rs
//
// build local or tiled isothermal gas states with the configured closure.
//
// usage:
//  isothermal::iso_dispatch!(cfg, prims)
// =============================================================================

/// the multi-gpu (gpus>1) isothermal path: the iso sibling of `build_and_run_hydro_decomposed!`.
/// a refined run builds tile hierarchies; a single-level run builds N iso tiles, each with its
/// bodies, dye, clock and locally isothermal cs^2, and hands them to the shared
/// `run_decomposed_loop` (universal transport)
macro_rules! build_and_run_iso_decomposed {
    ($cfg:expr, $prims:expr, $d:literal, $dof:literal, $geom:expr, $geom_ty:ty) => {{
        use symbi::sim::decomp::unflatten;
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        type Sim = SimDefaultGeneric<IsoNewtonian, $d, $dof, $geom_ty, Isothermal<f64>>;

        if cfg.refinement_enabled {
            let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);
            // a locally isothermal closure: every level's cs^2 rebuilt from the whole patch, in the
            // kernel set and the state alike, as the single hierarchy holds it
            return refined::build_and_run_hydro_decomposed_refined!(
                cfg, prims, IsoNewtonian, IsoNewtonian, $d, $geom, $geom_ty, Isothermal { cs: cfg.cs }, Isothermal<f64>,
                prim = |row| PrimG::<f64, $d, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k]))),
                kernels = |s, _role| kernels::iso_kernels(s.substrate(), &settings).expect("tile kernel set"),
                closure = |tiles| if cfg.locally_isothermal {
                    assembly::install_refined_closure!(
                        tiles, cfg, prims, $d, 1 + $d, symbi::sim::refinement::closure_patch::ClosureRule::Interior, 1,
                        set = |level, cell, value| {
                            level.kernels.cs2.set(cell, value);
                            if let Some(dst) = level.state.fields.cs2.as_ref() {
                                dst.set(cell, value);
                            }
                        }
                    );
                }
            );
        }
        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        check_whole_grid_dye(&cfg.chi_ic, total)?;
        let partition = layout::tile_partition(n, cfg)?;
        let counts = partition.counts();
        let ntiles: usize = counts.iter().product();
        let whole = layout::whole_grid::<$d>(cfg);
        let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);

        let mut tiles: Vec<(Sim, _)> = Vec::with_capacity(ntiles);
        for flat in 0..ntiles {
            let tc = unflatten(flat, counts);
            // the tile's place on the whole grid: its first cell, its cells and the boundaries its
            // faces carry; every position it evaluates is the whole grid's bit for bit
            let tile = whole.place(&partition, tc);
            let tile_lo = tile.offset;
            let dev = flat as i32;
            let built = symbi::symbi_xpu::with_device(dev, || -> Result<(Sim, _), String> {
                let sim = Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, $geom)
                    .placed(&whole, &tile)
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                        PrimG::<f64, $dof, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
                    })
                    .build();
                // attach the immersed bodies per tile (gravity + accretion sink). all tiles share the
                // bodies at their global positions; each applies the source to its own cells. the
                // decomposed loop sums the backward feedback across tiles + advances the prescribed
                // binary orbit identically.

                // gravity / accretion sinks plus bonded fragments and shaped walls, attached per
                // tile at their global positions, as the energy-regime tiles attach them
                let has_any_body = bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some();
                let sim = if !has_any_body {
                    sim
                } else {
                    assembly::attach_bodies_and_fragments!(sim, cfg, $d)
                };
                // the dye on this tile, indexed from the global dye by the tile's global cells;
                // the halo exchange moves prim.chi across the cuts
                let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
                // clock + mesh motion per tile: every tile carries the identical a(t) law and
                // the decomposed loop advances them in lockstep with the shared dt.
                let mut sim = sim;
                seed_run_state(&mut sim, cfg)?;
                // the declared perturbation at the tile's own cell centers, the single grid's; with a
                // declared stationary target it is laid over the target, after the probe
                if cfg.equilibrium_json.is_none() {
                    assembly::lay_perturbation!(sim, cfg, $d, $dof, false);
                }
                let sim = sim;
                // the limiter, viscosity, sources, driven boundaries and gradient walls the single
                // grid installs, each tile evaluating them at the whole grid's coordinates
                let sub = kernels::iso_kernels(sim.substrate(), &settings).map_err(|e| format!("tile {flat}: {e}"))?;
                assembly::seed_local_cs2!(sim, sub, cfg, prims, None, flat, tile_lo, n, &whole, $d);
                Ok((sim, sub))
            })?;
            tiles.push(built);
        }

        let offsets = layout::tile_offsets(&partition);
        // the tracer population is the single grid's: the densities the whole grid's rows
        // state, which an isothermal gas conserves, apportion it, and each tile constructs the
        // tracers of its own cells
        if cfg.seeds_tracers() {
            let per_tile = tracers::seed_held_tiles(
                &whole,
                cfg.n_tracers,
                &cfg.cohort_ic,
                ntiles,
                &mut tiles.iter().enumerate().map(|(flat, (sim, _))| (flat, &**sim, offsets[flat].map(|cell| cell as usize))),
                &|address: usize| prims[address][0],
            )?;
            let order = tracers::configured_ito_order(cfg)?;
            for ((tile, _), set) in tiles.iter_mut().zip(per_tile) {
                tracers::attach_tracer_set(tile, set, order)?;
            }
        }

        let grid = layout::decomposed_grid::<$d>(cfg, tiles[0].0.geom.ng);
        let residuals = assembly::tiled_equilibrium!(tiles, cfg, counts, $d);
        // the declared perturbation over the target, as the single grid lays it after the target
        if cfg.equilibrium_json.is_some() {
            let has_energy = false;
            for (sim, _) in tiles.iter_mut() {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
            }
        }
        run_decomposed_loop(cfg, tiles, offsets, grid, counts, residuals)
    }};
}

/// build one monomorphized isothermal hydro sim (IsoNewtonian + Isothermal eos,
/// DOF=D) and drive it. the iso primitive has no pressure slot (IsoModel zst), so
/// `prim_gen` yields (rho, v1..vD). iso is HLLE-only by physics (no contact wave),
/// so `sim.substrate()` is used directly (no solver knob).
///
/// globally isothermal: cs is the uniform scalar from `sound_speed`.
/// locally isothermal: `prim_gen` yields one extra component, the per-cell initial
/// pressure p(x); cs^2(x) = p(x)/rho(x) is derived once (compute_isothermal_cs2)
/// and held fixed — the position-dependent "temperature" the substrate flows
/// through c2p / flux / cfl.
macro_rules! build_and_run_iso {
    ($cfg:expr, $prims:expr, $d:literal, $dof:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        type Sim = SimDefaultGeneric<IsoNewtonian, $d, $dof, $geom_ty, Isothermal<f64>>;

        // gpus>1 -> the decomposed iso path; gpus<=1 -> the single-device path below.
        if cfg.n_gpus > 1 {
            return isothermal::build_and_run_iso_decomposed!($cfg, $prims, $d, $dof, $geom, $geom_ty);
        }

        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!(
                "prim_gen yielded {} cells, expected {total}",
                prims.len()
            ));
        }
        // locally isothermal carries an extra per-cell pressure component.
        let want = if cfg.locally_isothermal {
            $dof + 2
        } else {
            $dof + 1
        };
        if let Some(row) = prims.first() {
            if row.len() < want {
                return Err(format!(
                    "isothermal prim row has {} components, expected {want} (rho, v1..v{}{})",
                    row.len(),
                    $dof,
                    if cfg.locally_isothermal {
                        ", p_local"
                    } else {
                        ""
                    },
                ));
            }
        }
        let origin: [f64; $d] = std::array::from_fn(|ax| cfg.x_lo[ax]);
        let spacing: [f64; $d] = std::array::from_fn(|ax| cfg.dx[ax]);

        let sim = Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, $geom)
            .cells(n)
            .origin(origin)
            .spacing(spacing)
            .coord_maps(layout::axis_maps::<$d>(cfg))
            .boundaries(layout::boundaries_nd::<$d>(&cfg.boundaries))
            .cfl(cfg.cfl)
            .timestepping(cfg.timestepping)
            .cyl_plane(cfg.cyl_plane)
            .allocate()
            .map_err(|e| format!("allocate failed: {e:?}"))?
            .set_initial_indexed(|idx, _x| {
                let lin = assembly::lin_index!(idx, n, $d);
                let row = &prims[lin];
                PrimG::<f64, $dof, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
            })
            .build();

        // attach immersed bodies (gravity / accretion sinks + bonded fragments) when
        // declared. a refined run attaches them to the hierarchy instead (finest level
        // owns the sinks), exactly like the energy-regime hydro macro.
        let has_any_body = bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some();
        let sim = if !has_any_body || cfg.refinement_enabled {
            sim
        } else {
            assembly::attach_bodies_and_fragments!(sim, cfg, $d)
        };
        // seed the passive scalar (dye): cons.chi = rho*chi and the primitive concentration over
        // the interior, as on the energy-regime path; the isothermal kernel set transports it
        let sim = if !cfg.dyed() {
            sim
        } else {
            check_whole_grid_dye(&cfg.chi_ic, total)?;
            let sim = sim
                .with_passive_scalar()
                .map_err(|e| format!("passive-scalar allocation: {e:?}"))?;
            seed_tile_dye(&sim, &cfg.chi_ic, [0; $d], n);
            sim
        };
        let sim = {
            let mut sim = sim;
            if cfg.seeds_tracers() {
                tracers::attach_configured_tracers(&mut sim, cfg)?;
            }
            // unconditional: the census list is empty on a run that registered none, so this
            // costs nothing there, and a run that did register one must carry it. attaching
            // only under a flag is how the registration reached preflight and stopped.
            attach_configured_censuses(&mut sim, cfg)?;
            sim
        };
        // iso is HLLE-only; the substrate front door gives the kernel-set directly.
        // the limiter, viscosity, sources, driven boundaries and gradient walls every level carries
        let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);
        let sub = kernels::iso_kernels(sim.substrate(), &settings)?;

        if cfg.locally_isothermal {
            // derive cs^2(x) = p(x)/rho(x) from the per-cell initial pressure, then hold it.
            let pre_ic = Field::<f64, $d, _>::zeros(&sim.geom.allocated)
                .map_err(|e| format!("pre_ic alloc: {e:?}"))?;
            let interior = sim.geom.interior.clone();
            let mut coord: [isize; $d] = std::array::from_fn(|ax| interior.spaces[ax].lo);
            for lin in 0..total {
                pre_ic.view_mut().set(coord, prims[lin][1 + $dof]);
                for ax in 0..$d {
                    coord[ax] += 1;
                    if coord[ax] < interior.spaces[ax].hi {
                        break;
                    }
                    coord[ax] = interior.spaces[ax].lo;
                }
            }
            sub.compute_isothermal_cs2(&sim.fields.cons.den, &pre_ic, &interior);
            // the temperature field is held fixed, so its ghost values are set once here: the
            // periodic image on a periodic axis, the nearest interior cell on any other. the
            // ghost-pressure pass books p = cs^2 rho from these values into every boundary flux
            symbi_sim::state::extend_closure_into_ghosts(&sub.cs2, &sim.geom.allocated, &interior, &sim.boundaries);
            // the closure field the shared isothermal kernels (drains, viscosity, the godunov
            // parachute) read: the substrate's cs^2, copied once.
            if let Some(dst) = sim.fields.cs2.as_ref() {
                for c in sim.geom.allocated.iter() {
                    dst.set(c, *sub.cs2.at(c));
                }
            }
        }

        let mut hier = assembly::into_hierarchy!(sim, sub, cfg, $d, |s| {
            kernels::iso_kernels(s.substrate(), &settings).expect("fine-level kernel set")
        });
        // a refined run attaches its immersed bodies to the hierarchy: the finest
        // level owns the full (accreting) bodies, coarser levels a gravity-only
        // proxy (finest-owns-bodies, so the sink applies once).
        if bodies::carries_bodies(cfg) && cfg.refinement_enabled {
            hier = hier.with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg));
            hier.attach_body_shapes(bodies::build_body_shapes_and_horizon(cfg));
        }

        // locally isothermal + refinement: the per-cell cs^2(x) "temperature"
        // lives in the iso kernel-set (not the SimState), so prolong it coarse ->
        // fine separately (the cons fields were already seeded). without this the
        // fine levels would fall back to a uniform cs^2 from the eos.
        if cfg.refinement_enabled && cfg.locally_isothermal {
            let order = layout::prolong_order_for(&cfg.reconstruction_name);
            for ll in 1..hier.levels.len() {
                let (lo, hi) = hier.levels.split_at(ll);
                let region = hi[0].state.geom.interior.clone();
                let zero = Field::zeros(&lo[ll - 1].state.geom.allocated)
                    .map_err(|e| format!("cs2 prolong alloc: {e:?}"))?;
                prolong_field(
                    &lo[ll - 1].kernels.cs2,
                    &zero,
                    &hi[0].kernels.cs2,
                    &region,
                    order,
                    0.0,
                );
                // the prolongation covers the fine interior only; extend the fixed
                // temperature into the fine ghosts (incl. coarse-fine bands) the same
                // way the base level does, else they keep the uniform constructor cs^2.
                symbi_sim::state::extend_closure_into_ghosts(&hi[0].kernels.cs2, &hi[0].state.geom.allocated, &region, &hi[0].state.boundaries);
                if let Some(dst) = hi[0].state.fields.cs2.as_ref() {
                    for c in hi[0].state.geom.allocated.iter() {
                        dst.set(c, *hi[0].kernels.cs2.at(c));
                    }
                }
            }
        }

        // the run's stationary target, when one is declared: its discrete imbalance is measured
        // once per level and added back at every stage, so the target becomes an exact fixed point
        // rather than a state that drifts at truncation order.
        //
        // this must follow every input the target's flux is evaluated against, because the
        // imbalance is read off a real stage: the immersed bodies, whose gravity is half of the
        // balance being measured, and the per-cell cs^2(x) on the fine levels, which sets the
        // sound speed the interface flux carries.
        if let Some(ref target) = cfg.equilibrium_json {
            let declared = symbi_source_compile::EquilibriumConfig::from_json(target)
                .map_err(|e| format!("stationary target parse: {e}"))?;
            hier = hier
                .with_equilibrium_expression(&declared)
                .map_err(|e| format!("stationary target: {e:?}"))?;
            // a restart restores the checkpoint after this point, so a resumed run continues from
            // its own state and the seed applies only to a fresh start.
            if cfg.seed_from_equilibrium {
                hier.seed_equilibrium();
            }
        }

        // the declared perturbation at every level's own cell centers, the isothermal gas
        // carrying no pressure delta
        if assembly::lay_perturbation!(hier, cfg, $d, $dof, false) {
            hier.sync_perturbed();
        }

        run_loop(&mut hier, cfg).map_err(|e| e.to_string())
    }};
}

/// expand the (geometry x dims) arms for isothermal hydro. cartesian / spherical
/// / cylindrical across 1/2/3d.
macro_rules! iso_dispatch {
    ($cfg:expr, $prims:expr) => {
        match ($cfg.dims, $cfg.coord_system.as_str()) {
            // fail-loud guard: isothermal hydro has no baked GR kernels, so any non-minkowski
            // spacetime must fail loud; silently running it flat would drop the curvature.
            (d, c) if $cfg.spacetime != "minkowski" => Err(format!(
                "isothermal hydro has no GR kernels; (dims={d}, coords={c}, spacetime={}) is unsupported \
                 — refusing to run silently on a flat Minkowski metric. use spacetime=minkowski.",
                $cfg.spacetime
            )),
            (1, "cartesian") => isothermal::build_and_run_iso!($cfg, $prims, 1, 1, Cartesian, Cartesian),
            (2, "cartesian") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 3, Cartesian, Cartesian)
                } else {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 2, Cartesian, Cartesian)
                }
            }
            (3, "cartesian") => isothermal::build_and_run_iso!($cfg, $prims, 3, 3, Cartesian, Cartesian),
            (1, "spherical") => isothermal::build_and_run_iso!($cfg, $prims, 1, 1, Spherical, Spherical),
            (2, "spherical") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 3, Spherical, Spherical)
                } else {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 2, Spherical, Spherical)
                }
            }
            (3, "spherical") => isothermal::build_and_run_iso!($cfg, $prims, 3, 3, Spherical, Spherical),
            (1, "cylindrical") => isothermal::build_and_run_iso!($cfg, $prims, 1, 1, Cylindrical, Cylindrical),
            (2, "cylindrical") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 3, Cylindrical, Cylindrical)
                } else {
                    isothermal::build_and_run_iso!($cfg, $prims, 2, 2, Cylindrical, Cylindrical)
                }
            }
            (3, "cylindrical") => isothermal::build_and_run_iso!($cfg, $prims, 3, 3, Cylindrical, Cylindrical),
            (d, g) => Err(format!(
                "no isothermal dispatch arm for (dims={d}, coord={g}) yet"
            )),
        }
    };
}

pub(super) use {build_and_run_iso, build_and_run_iso_decomposed, iso_dispatch};
