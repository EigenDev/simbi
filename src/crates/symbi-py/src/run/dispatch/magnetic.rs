// =============================================================================
// magnetic.rs
//
// select magnetic grids, seed their fields and start the local or tiled driver.
//
// usage:
//  magnetic::mhd_dispatch!(cfg, prims, bfields, Rmhd, Rmhd)
// =============================================================================

macro_rules! build_and_run_mhd {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;

        // gpus>1 -> the decomposed multi-gpu path (validated separately above by
        // validate_gpu_request); gpus<=1 -> the single-device path below, bit-identical.
        if cfg.n_gpus > 1 {
            return magnetic::build_and_run_mhd_decomposed!(
                $cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty
            );
        }

        let whole = layout::whole_grid::<$d>(cfg);
        let sim = assembly::magnetized_state!($cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, f64, &whole, &whole.single());

        // attach immersed bodies (gravity / accretion sinks) when the config declares any;
        // body-free runs keep the original sim untouched. a refined run attaches them to the
        // hierarchy instead: the finest level owns the sinks, the coarser levels carry
        // gravity-only proxies.
        let sim = if !bodies::carries_bodies(cfg) || cfg.refinement_enabled {
            sim
        } else {
            assembly::attach_bodies_and_shapes!(sim, cfg, $d)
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
        // a refined run without it, the CT method and the driven boundaries on every level
        let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
        let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root)?;
        let (sim, sub) = if cfg.poynting_energy_flux {
            let mut sim = sim;
            let sub = sub.with_poynting_energy_flux()?;
            let domain = sim.geom.allocated.clone();
            sim.fields.mhd.as_mut().expect("magnetic grid").alloc_poynting(&domain).map_err(|err| err.to_string())?;
            (sim, sub)
        } else {
            (sim, sub)
        };
        let mut hier = assembly::into_hierarchy!(sim, sub, cfg, $d, |s| {
            kernels::mhd_kernels(s.substrate(), &settings, kernels::LevelRole::Fine).expect("fine-level kernel set")
        });
        // the sinks on the finest level, gravity-only proxies below; a sink whose operator
        // support (accretion sphere, drain mask, slip shell, stencil reach) leaves the finest
        // level is a configuration fault reported here.
        if bodies::carries_bodies(cfg) && cfg.refinement_enabled {
            hier = hier.try_with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg))?;
        }
        run_loop(&mut hier, cfg).map_err(|e| e.to_string())
    }};
}

/// build one monomorphized isothermal MHD sim (IsothermalMhd + Isothermal eos,
/// DOF=3) and drive it. the iso primitive has no pressure slot (IsoModel zst), so
/// `prim_gen` yields (rho, vx, vy, vz); the eos closure is p = cs^2 rho.
macro_rules! build_and_run_imhd {
    ($cfg:expr, $prims:expr, $bufs:expr, $d:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let bufs: &[Vec<f64>] = $bufs;
        type Sim = SimDefaultGeneric<IsothermalMhd, $d, 3, $geom_ty, Isothermal<f64>>;

        // gpus>1 -> the decomposed multi-gpu path (validated separately above by
        // validate_gpu_request); gpus<=1 -> the single-device path below, bit-identical.
        if cfg.n_gpus > 1 {
            return magnetic::build_and_run_imhd_decomposed!($cfg, $prims, $bufs, $d, $geom, $geom_ty);
        }

        let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let total: usize = n.iter().product();
        if prims.len() != total {
            return Err(format!(
                "prim_gen yielded {} cells, expected {total}",
                prims.len()
            ));
        }
        if bufs.len() < 3 {
            return Err(format!(
                "imhd needs 3 staggered b-field generators, got {}",
                bufs.len()
            ));
        }
        let origin: [f64; $d] = std::array::from_fn(|ax| cfg.x_lo[ax]);
        let spacing: [f64; $d] = std::array::from_fn(|ax| cfg.dx[ax]);

        let sim = Sim::build(IsothermalMhd, Isothermal { cs: cfg.cs }, $geom)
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
                let mag_arr: [f64; 3] = cell_field(magnetic_components::<$d>(cfg), std::array::from_fn(|k| {
                    if k < $d {
                        face_avg_cell_b::<$d, f64>(&bufs[k], k, idx, n)
                    } else {
                        bufs[k][lin]
                    }
                }));
                MhdPrimG::<f64, 3, IsoModel>::new(
                    PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])),
                    Tensor::new(mag_arr),
                )
            })
            .seed_faces_indexed(&bufs[0..$d])
            .build();

        // a locally isothermal run carries a fifth per-cell component, the initial pressure
        // p(x): cs^2(x) = p(x) / rho(x) is derived once and held fixed, the closure field the
        // isothermal kernels read; its ghosts are continued from the interior. a globally
        // isothermal run keeps the constructor's uniform cs^2.
        if cfg.locally_isothermal {
            if prims.first().is_some_and(|row| row.len() < 5) {
                return Err(format!(
                    "locally isothermal MHD prim row has {} components, expected 5 (rho, v1..v3, \
                     p_local)",
                    prims[0].len()
                ));
            }
            let pre_ic = Field::<f64, $d, _>::zeros(&sim.geom.allocated)
                .map_err(|e| format!("pre_ic alloc: {e:?}"))?;
            let interior = sim.geom.interior.clone();
            let mut coord: [isize; $d] = std::array::from_fn(|ax| interior.spaces[ax].lo);
            for lin in 0..total {
                pre_ic.view_mut().set(coord, prims[lin][4]);
                for ax in 0..$d {
                    coord[ax] += 1;
                    if coord[ax] < interior.spaces[ax].hi {
                        break;
                    }
                    coord[ax] = interior.spaces[ax].lo;
                }
            }
            sim.set_isothermal_cs2_from_pressure(&pre_ic);
        }

        // attach immersed bodies (gravity / accretion sinks) when the config declares any;
        // body-free runs keep the original sim untouched. a refined run attaches them to the
        // hierarchy instead: the finest level owns the sinks, the coarser levels carry
        // gravity-only proxies.
        let sim = if !bodies::carries_bodies(cfg) || cfg.refinement_enabled {
            sim
        } else {
            assembly::attach_bodies_and_shapes!(sim, cfg, $d)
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
        // the numerics every level carries, the CT method and the driven boundaries included
        let settings = kernels::KernelSettings::of(cfg, <IsothermalMhd as Regime<f64, $d>>::SPEC);
        let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root)?;
        let mut hier = assembly::into_hierarchy!(sim, sub, cfg, $d, |s| {
            kernels::mhd_kernels(s.substrate(), &settings, kernels::LevelRole::Fine).expect("fine-level kernel set")
        });
        // the sinks on the finest level, gravity-only proxies below; a sink whose operator
        // support leaves the finest level is a configuration fault reported here.
        if bodies::carries_bodies(cfg) && cfg.refinement_enabled {
            hier = hier.try_with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg))?;
        }
        run_loop(&mut hier, cfg).map_err(|e| e.to_string())
    }};
}

/// the single-level tiles of a magnetized regime built in process, and the run over them: the
/// domain splits into `cfg.n_gpus` tiles, each bound to a device, which evolve in lockstep under
/// the staggered-CT halo exchange. a tile seeds its cells from the whole grid's rows and its
/// staggered faces from its slice of the whole grid's generators, so a face two tiles share
/// holds one value in both. `$eos` is the regime's closure, `$name` names the regime in the
/// generator-count refusal, `$prim` builds a cell's primitive from its row and its magnetic
/// vector, the density clause gives the conserved density of the row at a container address,
/// which apportions a tracer population, and the closure clause installs a tile's eos closure
/// after its kernels
macro_rules! build_and_run_magnetized_decomposed_flat {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $eos:expr, $eos_ty:ty, $name:literal, $prim:expr,
     density = $density:expr) => {
        magnetic::build_and_run_magnetized_decomposed_flat!(
            $cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, $eos, $eos_ty, $name, $prim, density = $density, closure = |_sim, _tile_lo, _n, _whole| {}
        )
    };
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $eos:expr, $eos_ty:ty, $name:literal, $prim:expr,
     density = $density:expr,
     closure = |$closure_sim:ident, $closure_lo:ident, $closure_n:ident, $closure_whole:ident| $closure:expr) => {{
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
            return Err(format!("{} needs 3 staggered b-field generators, got {}", $name, bufs.len()));
        }
        let partition = layout::tile_partition(n, cfg)?;
        let counts = partition.counts();
        let ntiles: usize = counts.iter().product();
        let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
        let whole = layout::whole_grid::<$d>(cfg);

        let mut tiles: Vec<(Sim, _)> = Vec::with_capacity(ntiles);
        for flat in 0..ntiles {
            let tc = unflatten(flat, counts);
            // the tile's place on the whole grid: its first cell, its cells and the boundaries its
            // faces carry; every position it evaluates is the whole grid's bit for bit
            let tile = whole.place(&partition, tc);
            let (tile_lo, m) = (tile.offset, tile.cells);
            let dev = flat as i32;
            let built = symbi::symbi_xpu::with_device(dev, || -> Result<(Sim, _), String> {
                // per-tile slice of each global face buffer (axis-0-fastest over the tile face
                // domain); the shared internal face reads the same global value in both neighbors.
                let tile_faces: Vec<Vec<f64>> =
                    (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
                let sim = Sim::build($regime, $eos, $geom)
                    .placed(&whole, &tile)
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        // the tile's cell on the whole grid names its row, in the order the python
                        // generators and the single-grid build share, and its magnetic vector
                        let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                        let mag_arr = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                        $prim(row, mag_arr)
                    })
                    .seed_faces_indexed(&tile_faces)
                    .build();
                // attach the immersed bodies per tile (gravity + accretion sink). all tiles share the
                // bodies at their global positions; each applies the source to its own cells. the
                // decomposed loop sums the backward feedback across tiles + advances the prescribed
                // binary orbit identically.

                let sim = if !bodies::carries_bodies(cfg) {
                    sim
                } else {
                    assembly::attach_bodies_and_shapes!(sim, cfg, $d)
                };
                // the numerics, sources and driven boundaries the single grid installs, each tile
                // evaluating its sources and prescriptions at the whole grid's coordinates
                let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                // the regime's eos closure on the tile, installed after its kernels
                {
                    let ($closure_sim, $closure_lo, $closure_n, $closure_whole) = (&sim, tile_lo, n, &whole);
                    $closure;
                }
                Ok((sim, sub))
            })?;
            tiles.push(built);
        }

        let offsets = layout::tile_offsets(&partition);
        let grid = layout::decomposed_grid::<$d>(cfg, tiles[0].0.geom.ng);
        // the tracer population is the single grid's: the conserved densities of the whole
        // grid's rows apportion it, and each tile constructs the tracers of its own cells
        if cfg.seeds_tracers() {
            let density = $density;
            let per_tile = tracers::seed_held_tiles(
                &whole,
                cfg.n_tracers,
                &cfg.cohort_ic,
                ntiles,
                &mut tiles.iter().enumerate().map(|(flat, (sim, _))| (flat, &**sim, offsets[flat].map(|cell| cell as usize))),
                &density,
            )?;
            let order = tracers::configured_ito_order(cfg)?;
            for ((tile, _), set) in tiles.iter_mut().zip(per_tile) {
                tracers::attach_tracer_set(tile, set, order)?;
            }
        }
        run_decomposed_loop(cfg, tiles, offsets, grid, counts, None)
    }};
}

/// the multi-gpu (gpus>1) adiabatic MHD path: the MHD analog of `build_and_run_hydro_decomposed`.
/// a refined run builds tile hierarchies and a single-level run the tiles of
/// `build_and_run_magnetized_decomposed_flat`. this builder states the adiabatic decisions: the
/// configured eos and the primitive with its pressure slot
macro_rules! build_and_run_mhd_decomposed {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let bufs: &[Vec<f64>] = $bufs;

        if cfg.refinement_enabled {
            return refined::build_and_run_magnetized_decomposed_refined!(
                cfg, prims, bufs, $regime, $regime_ty, $d, $geom, $geom_ty, kernels::host_eos(cfg), EosSelect<f64>,
                |row: &Vec<f64>, mag: [f64; 3]| MhdPrim::new(
                    Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                    Tensor::new(mag),
                )
            );
        }

        magnetic::build_and_run_magnetized_decomposed_flat!(
            cfg, prims, bufs, $regime, $regime_ty, $d, $geom, $geom_ty, kernels::host_eos(cfg), EosSelect<f64>, "mhd",
            |row: &Vec<f64>, mag: [f64; 3]| MhdPrim::new(
                Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                Tensor::new(mag),
            ),
            density = {
                let eos = kernels::host_eos(cfg);
                move |address: usize| tracers::zero_field_density!($regime, $regime_ty, &eos, &prims[address])
            }
        )
    }};
}

/// the multi-gpu (gpus>1) isothermal MHD path: the adiabatic builder's two branches under the
/// isothermal decisions. the primitive has no pressure slot (`IsoModel` zst), the eos closure is
/// `p = cs^2 rho`, and a locally isothermal run installs cs^2 on each tile, on each level under
/// refinement
macro_rules! build_and_run_imhd_decomposed {
    ($cfg:expr, $prims:expr, $bufs:expr, $d:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let bufs: &[Vec<f64>] = $bufs;

        if cfg.refinement_enabled {
            // a locally isothermal closure: every level's cs^2 rebuilt from the whole patch, as the
            // single hierarchy's seed builds it
            return refined::build_and_run_magnetized_decomposed_refined!(
                cfg, prims, bufs, IsothermalMhd, IsothermalMhd, $d, $geom, $geom_ty, Isothermal { cs: cfg.cs }, Isothermal<f64>,
                |row: &Vec<f64>, mag: [f64; 3]| MhdPrimG::<f64, 3, IsoModel>::new(
                    PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])),
                    Tensor::new(mag),
                ),
                closure = |tiles| if cfg.locally_isothermal {
                    assembly::install_refined_closure!(
                        tiles, cfg, prims, $d, 4, symbi::sim::refinement::closure_patch::ClosureRule::Extend, 1,
                        set = |level, cell, value| {
                            if let Some(dst) = level.state.fields.cs2.as_ref() {
                                dst.set(cell, value);
                            }
                        }
                    );
                }
            );
        }

        // the constant closure rides in the eos; a locally isothermal one is each tile's cs^2 read
        // from the whole grid's rows
        magnetic::build_and_run_magnetized_decomposed_flat!(
            cfg, prims, bufs, IsothermalMhd, IsothermalMhd, $d, $geom, $geom_ty, Isothermal { cs: cfg.cs }, Isothermal<f64>, "imhd",
            |row: &Vec<f64>, mag: [f64; 3]| MhdPrimG::<f64, 3, IsoModel>::new(
                PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])),
                Tensor::new(mag),
            ),
            density = |address: usize| prims[address][0],
            closure = |sim, tile_lo, n, whole| assembly::seed_mhd_local_cs2!(sim, cfg, prims, tile_lo, n, whole, $d)
        )
    }};
}

/// expand the (geometry x dims) arms for an adiabatic mhd regime. cartesian /
/// spherical / cylindrical across 1/2/3d (the cylindrical 2D plane is selected by
/// `cfg.cyl_plane`, threaded into every build).
macro_rules! mhd_dispatch {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty) => {
        match ($cfg.dims, $cfg.coord_system.as_str()) {
            // fail-loud guard (mirroring hydro_dispatch): reject a non-minkowski spacetime with
            // no baked gr-mhd arm; silently running it on Minkowski applies the wrong metric. the matches! set
            // mirrors the baked gr-mhd arms; test_dispatch_rejects_unbaked_gr keeps them in lockstep.
            (d, c)
                if $cfg.spacetime != "minkowski" && !baked_gr_mhd(d, c, &$cfg.spacetime) =>
            {
                Err(format!(
                    "no baked GR-MHD kernel for (dims={d}, coords={c}, spacetime={}): refusing to \
                     run silently on a flat Minkowski metric. add the (dims, coords, spacetime) arm \
                     + kernel, or use spacetime=minkowski.",
                    $cfg.spacetime
                ))
            }
            // GR spherical MHD on the horizon-penetrating chart: the `_ks` GRMHD kernel row
            // (RmhdGr valencia flux with the shifted riemann fan + induction transpose,
            // metric-aware KKC c2p, and the ideal-MHD stress in the covariant source). baked 1D
            // radial (the magnetized-michel target); the inner boundary can sit below r = 2M.
            (1, "spherical") if $cfg.spacetime == "schwarzschild_ks" => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 1,
                SchwarzschildKS { mass: $cfg.schwarzschild_mass }, SchwarzschildKS<f64>
            ),
            // the 2D (r, theta) spinning-kerr GRMHD row: the non-diagonal
            // gamma_{r phi} rides the tetrad HLLD, the radial shift the moving-interface fan, and
            // the azimuthal (swirl) momentum the frame dragging. requires the 5-tuple swirl gas rows.
            (2, "spherical") if $cfg.spacetime == "kerr_ks" => {
                magnetic::build_and_run_mhd!(
                    $cfg, $prims, $bufs, $regime, $regime_ty, 2,
                    KerrKS { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin }, KerrKS<f64>
                )
            }
            // the 2D cartesian (x, y) GRMHD row: the non-diagonal kerr-schild spatial
            // metric selects the fast-magnetosonic HLLE gas flux + the contact / UCT-HLL densitized
            // CT. the tetrad HLLD wrapper — which the kerr (r, theta) row above already rides on its
            // non-diagonal gamma_{r phi} — is unbaked for this chart, so the flux is HLLE. the
            // metric's non-diagonality is not the obstruction (the Gram-Schmidt tetrad handles
            // non-diagonal spatial metrics). the covariant geodesic + EM-stress source carries the gravity.
            (2, "cartesian") if $cfg.spacetime == "schwarzschild_ks" => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 2,
                SchwarzschildKSCartesian { mass: $cfg.schwarzschild_mass },
                SchwarzschildKSCartesian<f64>
            ),
            // GRMHD on the full 3D cartesian kerr-schild box: no polar axis, the densitized
            // contact CT (the UCT families are unbaked at 3D GR and fail loud by name).
            (3, "cartesian") if $cfg.spacetime == "schwarzschild_ks" => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 3,
                SchwarzschildKSCartesian { mass: $cfg.schwarzschild_mass },
                SchwarzschildKSCartesian<f64>
            ),
            // GRMHD on the spinning kerr cartesian chart (2d equatorial slice + full 3d box):
            // the rank-1 non-diagonal metric with the frame dragging in the swirl of l; the
            // densitized contact CT telescopes for any face weight, so the CT chain is the
            // same family as the a = 0 chart with the kerr metric arms.
            (2, "cartesian") if $cfg.spacetime == "kerr_ks" => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 2,
                KerrKSCartesian { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin },
                KerrKSCartesian<f64>
            ),
            (3, "cartesian") if $cfg.spacetime == "kerr_ks" => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 3,
                KerrKSCartesian { mass: $cfg.schwarzschild_mass, spin: $cfg.kerr_spin },
                KerrKSCartesian<f64>
            ),
            (1, "cartesian") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 1, Cartesian, Cartesian
            ),
            (2, "cartesian") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 2, Cartesian, Cartesian
            ),
            (3, "cartesian") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 3, Cartesian, Cartesian
            ),
            (1, "spherical") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 1, Spherical, Spherical
            ),
            (2, "spherical") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 2, Spherical, Spherical
            ),
            (3, "spherical") => magnetic::build_and_run_mhd!(
                $cfg, $prims, $bufs, $regime, $regime_ty, 3, Spherical, Spherical
            ),
            (1, "cylindrical") => magnetic::build_and_run_mhd!(
                $cfg,
                $prims,
                $bufs,
                $regime,
                $regime_ty,
                1,
                Cylindrical,
                Cylindrical
            ),
            // GR (kerr-schild) cylindrical 2D GRMHD: the cyl_plane selector (threaded
            // into the geom axes by the builder) splits the two charts — the (R, z) 2.5D poloidal
            // plane (axes [0, 2], non-diagonal gamma_Rz, toroidal E_phi CT) and the (R, phi)
            // equatorial disk (axes [0, 1], diagonal on the equator, vertical E_z CT). MHD momentum
            // is a full 3-vector in both, so one metric arm serves; HLLE gas flux + contact/UCT-HLL CT.
            // the host metric follows the plane: the equatorial disk evaluates at z = 0, the
            // meridional plane at (R, 0, z)
            (2, "cylindrical") if $cfg.spacetime == "schwarzschild_ks" => match $cfg.cyl_plane {
                symbi_sim::state::CylPlane::RPhi => magnetic::build_and_run_mhd!(
                    $cfg, $prims, $bufs, $regime, $regime_ty, 2,
                    SchwarzschildKSCylindrical { mass: $cfg.schwarzschild_mass },
                    SchwarzschildKSCylindrical<f64>
                ),
                symbi_sim::state::CylPlane::Rz => magnetic::build_and_run_mhd!(
                    $cfg, $prims, $bufs, $regime, $regime_ty, 2,
                    SchwarzschildKSCylindricalRz { mass: $cfg.schwarzschild_mass },
                    SchwarzschildKSCylindricalRz<f64>
                ),
            },
            (2, "cylindrical") => magnetic::build_and_run_mhd!(
                $cfg,
                $prims,
                $bufs,
                $regime,
                $regime_ty,
                2,
                Cylindrical,
                Cylindrical
            ),
            (3, "cylindrical") => magnetic::build_and_run_mhd!(
                $cfg,
                $prims,
                $bufs,
                $regime,
                $regime_ty,
                3,
                Cylindrical,
                Cylindrical
            ),
            (d, g) => Err(format!("no mhd dispatch arm for (dims={d}, coord={g}) yet")),
        }
    };
}

/// expand the (geometry x dims) arms for isothermal mhd. cartesian / spherical /
/// cylindrical across 1/2/3d.
macro_rules! imhd_dispatch {
    ($cfg:expr, $prims:expr, $bufs:expr) => {
        match ($cfg.dims, $cfg.coord_system.as_str()) {
            // fail-loud guard: isothermal MHD has no baked GR kernels, so any non-minkowski
            // spacetime must fail loud; silently running it flat would drop the curvature.
            (d, c) if $cfg.spacetime != "minkowski" => Err(format!(
                "isothermal MHD has no GR kernels; (dims={d}, coords={c}, spacetime={}) is unsupported \
                 — refusing to run silently on a flat Minkowski metric. use spacetime=minkowski.",
                $cfg.spacetime
            )),
            (1, "cartesian") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 1, Cartesian, Cartesian),
            (2, "cartesian") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 2, Cartesian, Cartesian),
            (3, "cartesian") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 3, Cartesian, Cartesian),
            (1, "spherical") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 1, Spherical, Spherical),
            (2, "spherical") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 2, Spherical, Spherical),
            (3, "spherical") => magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 3, Spherical, Spherical),
            (1, "cylindrical") => {
                magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 1, Cylindrical, Cylindrical)
            }
            (2, "cylindrical") => {
                magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 2, Cylindrical, Cylindrical)
            }
            (3, "cylindrical") => {
                magnetic::build_and_run_imhd!($cfg, $prims, $bufs, 3, Cylindrical, Cylindrical)
            }
            (d, g) => Err(format!(
                "no imhd dispatch arm for (dims={d}, coord={g}) yet"
            )),
        }
    };
}

pub(super) use {
    build_and_run_imhd, build_and_run_imhd_decomposed, build_and_run_magnetized_decomposed_flat,
    build_and_run_mhd, build_and_run_mhd_decomposed, imhd_dispatch, mhd_dispatch,
};
