// =============================================================================
// gas.rs
//
// select and build local or tiled adiabatic gas states for the requested chart.
//
// usage:
//  gas::hydro_dispatch!(cfg, prims, Newtonian, Newtonian)
// =============================================================================

/// build one monomorphized hydro sim (regime x D x geometry, ideal-gas eos),
/// seed it from the drained python buffer (axis-0-fastest linearization), and
/// drive the run loop. the build chain's typestate + per-regime `substrate()`
/// resolve concretely here, so no generic bound-threading is needed.
macro_rules! build_and_run_hydro {
    ($cfg:expr, $prims:expr, $regime:expr, $regime_ty:ty, $d:literal, $dof:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        // `$d` is the grid dimension, `$dof` the momentum-component count; they differ for the
        // spherical swirl (the azimuthal momentum lifted onto a 2D (r, theta) grid).
        type Sim = SimDefaultGeneric<$regime_ty, $d, $dof, $geom_ty, EosSelect<f64>>;


        // gpus>1 -> the decomposed multi-gpu path (validated separately above by
        // validate_gpu_request); gpus<=1 -> the single-device path below, bit-identical.
        // the DOF-lifted (swirl) tile decomposition is wired: the decomposed build is
        // DOF-generic and the transport carries the out-of-plane momentum across cuts.
        // refinement / bodies with swirl are
        // not, matching the single-device swirl guards below.
        if cfg.n_gpus > 1 {
            if $dof != $d && cfg.refinement_enabled {
                return Err(
                    "DOF-lifted (swirl) runs do not yet support mesh refinement".to_string(),
                );
            }
            if $dof != $d && !cfg.bodies.is_empty() && cfg.spacetime != "minkowski" {
                return Err(
                    "DOF-lifted (swirl) runs do not yet support immersed bodies".to_string(),
                );
            }
            return gas::build_and_run_hydro_decomposed!(
                $cfg, $prims, $regime, $regime_ty, $d, $dof, $geom, $geom_ty
            );
        }
        if $dof != $d && cfg.refinement_enabled {
            return Err("DOF-lifted (swirl) runs do not yet support mesh refinement".to_string());
        }
        if $dof != $d && !cfg.bodies.is_empty() && cfg.spacetime != "minkowski" {
            return Err("DOF-lifted (swirl) runs do not yet support immersed bodies".to_string());
        }

        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!(
                "prim_gen yielded {} cells, expected {total}",
                prims.len()
            ));
        }
        let origin: [f64; $d] = std::array::from_fn(|ax| cfg.x_lo[ax]);
        let spacing: [f64; $d] = std::array::from_fn(|ax| cfg.dx[ax]);

        let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
            .cells(n)
            .origin(origin)
            .spacing(spacing)
            .ghosts(kernels::ghost_width(cfg))
            .coord_maps(layout::axis_maps::<$d>(cfg))
            .boundaries(layout::boundaries_nd::<$d>(&cfg.boundaries))
            .cfl(cfg.cfl)
            .timestepping(cfg.timestepping)
            .cyl_plane(cfg.cyl_plane)
            .allocate()
            .map_err(|e| format!("allocate failed: {e:?}"))?
            .set_initial_indexed(|idx, _x| {
                // axis-0-fastest: lin = i0 + i1*n0 + i2*n0*n1 (matches the generators)
                let mut lin = 0usize;
                let mut stride = 1usize;
                for ax in 0..$d {
                    lin += idx[ax] as usize * stride;
                    stride *= n[ax];
                }
                let row = &prims[lin];
                // the generator row is (rho, v_0 .. v_{DOF-1}, pre) — DOF velocities, so the
                // pressure sits at index 1 + DOF (== 1 + $d except for the swirl lift).
                Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]))
            })
            .build();

        // attach immersed bodies (gravity / accretion sinks + bonded fragments) when the config
        // declares any. a refined run attaches them to the hierarchy instead (finest level owns
        // the sinks), so skip the sim-level attach here and defer to `hier.with_bodies` after
        // `into_hierarchy` (fragments reject refinement upstream).
        let has_any_body = bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some();
        let sim = if !has_any_body || cfg.refinement_enabled {
            sim
        } else {
            assembly::attach_bodies_and_fragments!(sim, cfg, $d)
        };
        // seed the passive scalar (dye): cons.chi = rho*chi and the primitive
        // concentration over the interior; the evolve-entry ghost fill covers
        // the halo before the first flux reads it.
        let sim = if !cfg.dyed() {
            sim
        } else {
            let sim = sim
                .with_passive_scalar()
                .map_err(|e| format!("passive-scalar allocation: {e:?}"))?;
            let interior = sim.geom.interior.clone();
            let lo: Vec<isize> = interior.spaces.iter().map(|s| s.lo).collect();
            let ns: Vec<usize> = interior.spaces.iter().map(|s| (s.hi - s.lo) as usize).collect();
            let n_total: usize = ns.iter().product();
            check_whole_grid_dye(&cfg.chi_ic, n_total)?;
            {
                let cons_chi = sim.fields.cons.chi_field().expect("cons chi");
                let prim_chi = sim.fields.prim.chi_field().expect("prim chi");
                for c in interior.iter() {
                    let mut lin = 0usize;
                    let mut stride = 1usize;
                    for ax in 0..$d {
                        lin += ((c[ax] - lo[ax]) as usize) * stride;
                        stride *= ns[ax];
                    }
                    let chi_v = cfg.chi_ic[lin];
                    let rho = *sim.fields.cons.den.view().at(c);
                    cons_chi.view_mut().set(c, rho * chi_v);
                    prim_chi.view_mut().set(c, chi_v);
                }
            }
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
        // the numerics every level carries: the base level with the excision, each fine level of
        // a refined run without it, so a fine set never runs a scheme other than the base's
        let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $dof>>::SPEC);
        let sub = kernels::gas_kernels(sim.substrate(), &settings, kernels::LevelRole::Root)?;
        let mut hier = assembly::into_hierarchy!(sim, sub, cfg, $d, |s| {
            kernels::gas_kernels(s.substrate(), &settings, kernels::LevelRole::Fine).expect("fine-level kernel set")
        });
        // a refined run attaches its immersed bodies to the hierarchy: the finest level owns the full
        // (accreting) bodies, coarser levels carry a gravity-only proxy (finest-owns-bodies, so the
        // sink applies once). the sink sphere must lie inside the finest level (asserted there).
        if bodies::carries_bodies(cfg) && cfg.refinement_enabled {
            hier = hier.with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg));
            hier.attach_body_shapes(bodies::build_body_shapes_and_horizon(cfg));
        }

        // the run's stationary target, when one is declared: its discrete imbalance is measured
        // once per level and added back at every stage, so the target becomes an exact fixed point
        // rather than a state that drifts at truncation order. this runs after the bodies attach
        // because the imbalance is read off a real stage, and a gravitational body's source is
        // half of the balance being measured.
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

        // the declared perturbation, laid over the base state at every level's own cell
        // centers: the cell generator fills only the root, so fine levels otherwise hold nothing
        // the root cannot represent
        let has_energy = hier.levels[0].state.fields.cons.has_energy();
        if assembly::lay_perturbation!(hier, cfg, $d, $dof, has_energy) {
            hier.sync_perturbed();
        }
        run_loop(&mut hier, cfg).map_err(|e| e.to_string())
    }};
}

/// the multi-gpu (gpus>1) hydro path. decompose the domain into
/// `cfg.n_gpus` tiles, bind each tile to a device, evolve them in lockstep with halo exchange
/// (`decomp::evolve_decomposed`), and for output stream each tile's owned block into the global
/// grid's datasets. the scope is single-level
/// hydro: refinement uses the decomposed-hierarchy path above; immersed bodies / user sources are
/// wired. checkpoint cadence is the linear `checkpoint_interval`; the log cadence + live display
/// are single-grid only. the correctness contract is decomposed == monolithic.
macro_rules! build_and_run_hydro_decomposed {
    ($cfg:expr, $prims:expr, $regime:expr, $regime_ty:ty, $d:literal, $dof:literal, $geom:expr, $geom_ty:ty) => {{
        use symbi::sim::decomp::unflatten;
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        // `$d` is the grid dimension, `$dof` the momentum-component count; they differ for the
        // swirl lift (the azimuthal momentum on a 2D (r, z)/(r, theta) grid, DOF = 3).
        type Sim = SimDefaultGeneric<$regime_ty, $d, $dof, $geom_ty, EosSelect<f64>>;

        // refinement + gpus>1 takes the decomposed-hierarchy path (per-tile hierarchies + the
        // root/fine halo exchange); plain single-level continues below.
        if cfg.refinement_enabled {
            let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
            return refined::build_and_run_hydro_decomposed_refined!(
                $cfg, $prims, $regime, $regime_ty, $d, $geom, $geom_ty, kernels::host_eos(cfg), EosSelect<f64>,
                prim = |row| Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $d])),
                kernels = |s, role| kernels::gas_kernels(s.substrate(), &settings, role).expect("tile kernel set")
            );
        }
        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        // the dye IC (when present) spans the whole global grid in the same axis-0-fastest order
        // as the prims; each tile reads its own sub-box out of it below.
        check_whole_grid_dye(&cfg.chi_ic, total)?;
        // choose the tile grid (product == n_gpus), validate even divisibility.
        let partition = layout::tile_partition(n, cfg)?;
        let counts = partition.counts();
        let ntiles: usize = counts.iter().product();
        // the whole grid the tiles partition; faces between tiles become CoarseFine cuts.
        let whole = layout::whole_grid::<$d>(cfg);
        let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $dof>>::SPEC);

        // build N tiles, each allocated + substrate-built in its own device context.
        let mut tiles: Vec<(Sim, _)> = Vec::with_capacity(ntiles);
        for flat in 0..ntiles {
            let tc = unflatten(flat, counts);
            // the tile's place on the whole grid: its first cell, its cells and the boundaries its
            // faces carry; every position it evaluates is the whole grid's bit for bit
            let tile = whole.place(&partition, tc);
            let tile_lo = tile.offset;
            let dev = flat as i32;
            let built = symbi::symbi_xpu::with_device(dev, || -> Result<(Sim, _), String> {
                let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                    .placed(&whole, &tile)
                    .ghosts(kernels::ghost_width(cfg))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        // the tile's cell on the whole grid names its row, in the order the
                        // python generators and the single-grid build share
                        let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                        Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]))
                    })
                    .build();
                // seed the passive scalar (dye) on this tile: cons.chi = rho*chi, prim.chi = chi
                // over the tile interior, indexed from the global dye IC by the same axis-0-fastest
                // global lin as the prim seed above. the transport carries prim.chi across cuts
                // (derived into the exchange set from the store), so the decomposed dye matches the
                // monolithic run to round-off.
                let sim = if !cfg.dyed() {
                    sim
                } else {
                    let sim = sim
                        .with_passive_scalar()
                        .map_err(|e| format!("tile {flat} dye allocation: {e:?}"))?;
                    seed_tile_dye(&sim, &cfg.chi_ic, tile_lo, n);
                    sim
                };
                // attach the immersed bodies per tile (gravity + accretion sink). all tiles share the
                // bodies at their global positions; each applies the source to its own cells. the
                // decomposed loop sums the backward feedback across tiles + advances the prescribed
                // binary orbit identically.

                // gravity / accretion sinks plus bonded fragments + shaped walls, attached per
                // tile at their global positions (refinement takes the refined decomposed path
                // earlier, so no hierarchy branch here). unshaped point bodies get an empty shape
                // list (a no-op), so only shaped / fragment runs differ from a bare with_bodies.
                let has_any_body = bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some();
                let mut sim = if !has_any_body {
                    sim
                } else {
                    assembly::attach_bodies_and_fragments!(sim, cfg, $d)
                };
                // clock + mesh motion per tile: every tile carries the identical a(t) law and
                // the decomposed loop advances them in lockstep with the shared dt.
                seed_run_state(&mut sim, cfg)?;
                // the declared perturbation at the tile's own cell centers, the single grid's; with a
                // declared stationary target it is laid over the target, after the probe
                let has_energy = sim.fields.cons.has_energy();
                if cfg.equilibrium_json.is_none() {
                    assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
                }
                // the numerics, sources, driven boundaries and gradient walls the single grid
                // installs; each tile evaluates its sources and prescriptions at the whole grid's
                // coordinates of its cells, so a tile carries the single grid's scheme bit for bit
                let sub = kernels::gas_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                Ok((sim, sub))
            })?;
            tiles.push(built);
        }

        let offsets = layout::tile_offsets(&partition);
        let grid = layout::decomposed_grid::<$d>(cfg, tiles[0].0.geom.ng);
        // the tracer population is the single grid's: the conserved densities of the whole
        // grid's rows apportion it, and each tile constructs the tracers of its own cells. the
        // conserved density of a row comes through the conversion that seeds a cell's conserved
        // state: the stated density of a newtonian gas, and of a relativistic gas the stated
        // density times the lorentz factor of the row's velocity
        if cfg.seeds_tracers() {
            let eos = kernels::host_eos(cfg);
            let per_tile = tracers::seed_held_tiles(
                &whole,
                cfg.n_tracers,
                &cfg.cohort_ic,
                ntiles,
                &mut tiles.iter().enumerate().map(|(flat, (sim, _))| (flat, &**sim, offsets[flat].map(|cell| cell as usize))),
                &|address: usize| {
                    let row = &prims[address];
                    let prim = Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]));
                    <$regime_ty as Regime<f64, $dof>>::to_conserved(&$regime, &eos, &prim).den()
                },
            )?;
            let order = tracers::configured_ito_order(cfg)?;
            for ((tile, _), set) in tiles.iter_mut().zip(per_tile) {
                tracers::attach_tracer_set(tile, set, order)?;
            }
        }
        let residuals = assembly::tiled_equilibrium!(tiles, cfg, counts, $d);
        // the declared perturbation over the target, as the single grid lays it after the target
        if cfg.equilibrium_json.is_some() {
            let has_energy = tiles[0].0.fields.cons.has_energy();
            for (sim, _) in tiles.iter_mut() {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
            }
        }
        run_decomposed_loop(cfg, tiles, offsets, grid, counts, residuals)
    }};
}

/// expand the (geometry x dims) arms for one hydro regime. cartesian / spherical
/// / cylindrical are all wired across 1/2/3d (each is a unit-struct `Metric`).
macro_rules! hydro_dispatch {
    ($cfg:expr, $prims:expr, $regime:expr, $regime_ty:ty) => {
        match ($cfg.dims, $cfg.coord_system.as_str()) {
            // fail-loud guard: a non-minkowski spacetime that is not one of the baked GR
            // combinations below would otherwise fall through to a flat `(dims, coords)` arm and run
            // silently on a Minkowski metric (wrong physics, zero warning). baked_gr_hydro is the
            // single source of truth for the baked GR-hydro arms; `test_dispatch_rejects_unbaked_gr`
            // asserts it stays in lockstep with the actual arms (guarded-arm-or-Err, never silent-flat).
            (d, c) if $cfg.spacetime != "minkowski" && !baked_gr_hydro(d, c, &$cfg.spacetime) =>
            {
                Err(format!(
                    "no baked GR-hydro kernel for (dims={d}, coords={c}, spacetime={}): refusing to \
                     run silently on a flat Minkowski metric. add the (dims, coords, spacetime) arm \
                     + kernel, or use spacetime=minkowski.",
                    $cfg.spacetime
                ))
            }
            (1, "cartesian") => {
                gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 1, 1, Cartesian, Cartesian)
            }
            // GR (kerr-schild) cartesian: the (x, y) equatorial slice of the horizon-penetrating
            // chart — SchwarzschildKSCartesian selects the `_cart` metric-aware c2p +
            // per-sweep flux + light-cone CFL (non-diagonal gamma, shift on every axis, no polar
            // axis). guarded before the flat cartesian arm; 2D equatorial slice, DOF = 2 (no swirl).
            (2, "cartesian") if $cfg.spacetime == "schwarzschild_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 2, 2,
                SchwarzschildKSCartesian { mass: $cfg.schwarzschild_mass },
                SchwarzschildKSCartesian<f64>
            ),
            // GR (kerr-schild) cartesian 3D: the full horizon-penetrating box — no polar axis
            // anywhere, so a torus resolves its poles like any other direction. DOF = NDIM = 3.
            (3, "cartesian") if $cfg.spacetime == "schwarzschild_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 3, 3,
                SchwarzschildKSCartesian { mass: $cfg.schwarzschild_mass },
                SchwarzschildKSCartesian<f64>
            ),
            // spinning kerr on the cartesian chart (spin about z): the rank-1 kerr-schild
            // metric with the oblate-spheroidal radius — non-diagonal gamma, shift on every
            // axis, frame dragging in the swirl of l. DOF == NDIM (no extra momentum slot; the
            // cartesian components already span the dragging). the 2D instance is the exact
            // equatorial slice (l_z = 0 at z = 0).
            (2, "cartesian") if $cfg.spacetime == "kerr_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 2, 2,
                KerrKSCartesian { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin },
                KerrKSCartesian<f64>
            ),
            (3, "cartesian") if $cfg.spacetime == "kerr_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 3, 3,
                KerrKSCartesian { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin },
                KerrKSCartesian<f64>
            ),
            (2, "cartesian") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 3, Cartesian, Cartesian)
                } else {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 2, Cartesian, Cartesian)
                }
            }
            (3, "cartesian") => {
                gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 3, 3, Cartesian, Cartesian)
            }
            // GR (ingoing Kerr-Schild) spherical: the horizon-penetrating chart, regular across
            // r = 2M — the `_ks` shift-advection-flux + KS-densitized/wavespeed kernels. baked for
            // 1D radial (the michel / bondi accretion targets) and the 2D (r, theta) plane; 3D
            // spherical has no baked kernel and is rejected by the fail-loud guard above, never
            // silently run on a flat metric. the spacetime is orthogonal to the regime.
            //
            // in 2D the generator row length picks the momentum DOF: (rho, v_r, v_theta, pre) is
            // the axisymmetric in-plane flow (DOF = 2), while (rho, v_r, v_theta, v_phi, pre) lifts
            // the azimuthal momentum onto the grid (DOF = 3, the `_sph_swirl` kernels — rotating
            // flows: tori, spinning-hole accretion).
            (1, "spherical") if $cfg.spacetime == "schwarzschild_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 1, 1,
                SchwarzschildKS { mass: $cfg.schwarzschild_mass }, SchwarzschildKS<f64>
            ),
            // spinning kerr (ingoing kerr-schild coords): the frame-dragging gamma_{r phi}
            // needs the azimuthal momentum DOF, which `primitive_row_dof` requires of the rows
            (2, "spherical") if $cfg.spacetime == "kerr_ks" => {
                gas::build_and_run_hydro!(
                    $cfg, $prims, $regime, $regime_ty, 2, 3,
                    KerrKS { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin }, KerrKS<f64>
                )
            }
            (2, "spherical") if $cfg.spacetime == "schwarzschild_ks" => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    gas::build_and_run_hydro!(
                        $cfg, $prims, $regime, $regime_ty, 2, 3,
                        SchwarzschildKS { mass: $cfg.schwarzschild_mass }, SchwarzschildKS<f64>
                    )
                } else {
                    gas::build_and_run_hydro!(
                        $cfg, $prims, $regime, $regime_ty, 2, 2,
                        SchwarzschildKS { mass: $cfg.schwarzschild_mass }, SchwarzschildKS<f64>
                    )
                }
            }
            (1, "spherical") => {
                gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 1, 1, Spherical, Spherical)
            }
            (2, "spherical") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 3, Spherical, Spherical)
                } else {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 2, Spherical, Spherical)
                }
            }
            (3, "spherical") => {
                gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 3, 3, Spherical, Spherical)
            }
            (1, "cylindrical") => gas::build_and_run_hydro!(
                $cfg,
                $prims,
                $regime,
                $regime_ty,
                1,
                1,
                Cylindrical,
                Cylindrical
            ),
            // GR (kerr-schild) cylindrical 2D: the plane selector splits the two charts. the (R, phi)
            // equatorial disk (planar_cylindrical) is diagonal (z = 0, r = R), DOF = 2 (v_R, v_phi);
            // the (R, z) 2.5D axisymmetric-swirl (the default) lifts v_phi, DOF = 3, requiring the
            // 5-tuple. the disk takes SchwarzschildKSCylindrical (evaluated at z = 0), the meridional
            // plane SchwarzschildKSCylindricalRz (evaluated at (R, 0, z)).
            (2, "cylindrical") if $cfg.spacetime == "schwarzschild_ks" => match $cfg.cyl_plane {
                symbi_sim::state::CylPlane::RPhi => gas::build_and_run_hydro!(
                    $cfg, $prims, $regime, $regime_ty, 2, 2,
                    SchwarzschildKSCylindrical { mass: $cfg.schwarzschild_mass },
                    SchwarzschildKSCylindrical<f64>
                ),
                symbi_sim::state::CylPlane::Rz => {
                    gas::build_and_run_hydro!(
                        $cfg, $prims, $regime, $regime_ty, 2, 3,
                        SchwarzschildKSCylindricalRz { mass: $cfg.schwarzschild_mass },
                        SchwarzschildKSCylindricalRz<f64>
                    )
                }
            },
            (2, "cylindrical") => {
                if primitive_row_dof($cfg, $prims.first().map_or(0, |row| row.len()))? == 3 {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 3, Cylindrical, Cylindrical)
                } else {
                    gas::build_and_run_hydro!($cfg, $prims, $regime, $regime_ty, 2, 2, Cylindrical, Cylindrical)
                }
            }
            // GR (kerr-schild) cylindrical full 3D (R, phi, z): DOF == NDIM = 3.
            (3, "cylindrical") if $cfg.spacetime == "schwarzschild_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 3, 3,
                SchwarzschildKSCylindrical { mass: $cfg.schwarzschild_mass },
                SchwarzschildKSCylindrical<f64>
            ),
            // spinning kerr on the full 3D cylindrical chart: the rank-1 metric with the
            // frame dragging in l_phi, shift on every axis. DOF == NDIM = 3; the 2.5D
            // (R, z) swirl at spin needs the dragging-consistent azimuthal reconstruction
            // and stays guard-rejected.
            (3, "cylindrical") if $cfg.spacetime == "kerr_ks" => gas::build_and_run_hydro!(
                $cfg, $prims, $regime, $regime_ty, 3, 3,
                KerrKSCylindrical { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin },
                KerrKSCylindrical<f64>
            ),
            (3, "cylindrical") => gas::build_and_run_hydro!(
                $cfg,
                $prims,
                $regime,
                $regime_ty,
                3,
                3,
                Cylindrical,
                Cylindrical
            ),
            (d, g) => Err(format!("no dispatch arm for (dims={d}, coord={g}) yet")),
        }
    };
}

pub(super) use {build_and_run_hydro, build_and_run_hydro_decomposed, hydro_dispatch};
