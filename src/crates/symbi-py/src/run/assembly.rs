// =============================================================================
// assembly.rs
//
// shared building blocks for tile data, closures and hierarchy initialization.
//
// usage:
//  attach_bodies_and_shapes!
// =============================================================================

use symbi::prelude::DefaultMemory;
use symbi::symbi_grid::Field;
use symbi_seed::global_lin;
use symbi_sim::placement::WholeGrid;

use super::layout;

use crate::config::Config;

/// lay the declared perturbation over `$target` (a sim or a hierarchy) at its own cell centers: a
/// delta on density, on each stored velocity the payload writes and, on an energy regime, on the
/// pressure. `$d` is the grid dimension, which the expression's coordinates span, and `$dof` the
/// stored velocity count; the payload's width selects the velocities written, counted from the
/// first in primitive order (`symbi_admission::perturbed_velocity_count`). a fresh start only; a
/// restart restores the state wholesale. yields whether a perturbation was laid.
macro_rules! lay_perturbation {
    ($target:expr, $cfg:expr, $d:literal, $dof:literal, $has_energy:expr) => {{
        let cfg: &Config = $cfg;
        match cfg.perturbation_json.as_ref().filter(|_| cfg.restart_path.is_none()) {
            None => false,
            Some(declared) => {
                let cfg_p = symbi_source_compile::EquilibriumConfig::from_json(declared)
                    .map_err(|e| format!("perturbation parse: {e}"))?;
                let expression = cfg_p
                    .to_expression()
                    .map_err(|e| format!("perturbation lower: {e:?}"))?;
                let has_energy: bool = $has_energy;
                let written = symbi_admission::perturbed_velocity_count(cfg_p.outputs.len(), $d, $dof, has_energy)?;
                $target.perturb_cells(|x, p| {
                    let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                    let d = expression.eval(at(0), at(1), at(2), 0.0);
                    let mut p = p;
                    p = p.with_rho(Density(p.rho() + d[0]));
                    for ax in 0..written {
                        p.vel_mut()[ax] += d[1 + ax];
                    }
                    // an energy-free regime's slot discards whatever it is handed, so the
                    // pressure delta needs no branch: it is a no-op there by construction.
                    {
                        use symbi_hydro::energy::EnergySlot;
                        let dp = d.get(1 + written).copied().unwrap_or(0.0);
                        p = p.with_pre(p.pre().add(EnergySlot::from_scalar(dp)));
                    }
                    p
                });
                true
            }
        }
    }};
}

/// the whole-grid cell whose row closes the tile cell `c`: the cell itself inside the grid, and
/// beyond a face of the grid the cell the single grid continues the closure from, the periodic
/// image on an axis the domain closes into a ring and the nearest cell of the grid on any other.
/// a halo cell across a cut lies inside the grid and takes its own row
pub(super) fn closure_row_cell<const D: usize>(c: [isize; D], interior_lo: [isize; D], tile_lo: [usize; D], whole: &WholeGrid<D>) -> [isize; D] {
    std::array::from_fn(|ax| {
        symbi_sim::state::closure_image(c[ax] - interior_lo[ax] + tile_lo[ax] as isize, 0, whole.cells[ax] as isize, whole.periodic(ax))
    })
}

/// a locally isothermal tile's closure cs^2 = p / rho, the quotient of the last and first entries
/// of a cell's row, handed to the kernels and to the stored closure. from the whole grid's rows
/// every allocated cell takes the row of the cell `closure_row_cell` names, the values the single
/// grid holds at the same cells; from the rows of the tile's own cells (`$owned`) each interior
/// cell takes its own row and the closure refresh fills the halo before the first kernel
macro_rules! seed_local_cs2 {
    ($sim:expr, $sub:expr, $cfg:expr, $prims:expr, $owned:expr, $flat:expr, $tile_lo:expr, $n:expr, $grid:expr, $d:literal) => {{
        let cfg: &Config = $cfg;
        if cfg.locally_isothermal {
            let owned: Option<&OwnedRows> = $owned;
            let ilo: [isize; $d] = std::array::from_fn(|ax| $sim.geom.interior.spaces[ax].lo);
            let cells = match owned {
                Some(_) => $sim.geom.interior.clone(),
                None => $sim.geom.allocated.clone(),
            };
            for c in cells.iter() {
                let row: &[f64] = match owned {
                    Some(held) => held.row::<$d>($flat, &std::array::from_fn(|ax| c[ax] - ilo[ax])),
                    None => &$prims[global_lin::<$d>(&[0; $d], &assembly::closure_row_cell::<$d>(c, ilo, $tile_lo, $grid), &$n)],
                };
                let cs2 = row[row.len() - 1] / row[0];
                $sub.cs2.set(c, cs2);
                if let Some(dst) = $sim.fields.cs2.as_ref() {
                    dst.set(c, cs2);
                }
            }
        }
    }};
}

/// an isothermal MHD tile's closure cs^2 = p / rho on every allocated cell, read from the whole
/// grid's initial rows (pressure in the fifth column) at the cell `closure_row_cell` names. the
/// closure is fixed in time, so no exchange carries it.
macro_rules! seed_mhd_local_cs2 {
    ($sim:expr, $cfg:expr, $prims:expr, $tile_lo:expr, $n:expr, $grid:expr, $d:literal) => {{
        let cfg: &Config = $cfg;
        if cfg.locally_isothermal {
            if $prims.first().is_some_and(|row: &Vec<f64>| row.len() < 5) {
                return Err(format!(
                    "locally isothermal MHD prim row has {} components, expected 5 (rho, v1..v3, p_local)",
                    $prims[0].len()
                ));
            }
            let ilo: [isize; $d] = std::array::from_fn(|ax| $sim.geom.interior.spaces[ax].lo);
            let cs2 = $sim.fields.cs2.as_ref().expect("the isothermal closure field exists on an energy-free regime");
            for c in $sim.geom.allocated.iter() {
                let g = assembly::closure_row_cell::<$d>(c, ilo, $tile_lo, $grid);
                let row = &$prims[global_lin::<$d>(&[0; $d], &g, &$n)];
                cs2.set(c, row[4] / row[0]);
            }
        }
    }};
}

/// a tile's sim with the passive scalar allocated and seeded, from the concentrations a worker
/// holds for the tile under its whole-grid number `$flat` or from the global dye (an undyed run
/// passes the sim through)
macro_rules! with_tile_dye {
    ($sim:expr, $cfg:expr, $tile_lo:expr, $n:expr, $flat:expr) => {{
        let sim = $sim;
        if !$cfg.dyed() {
            sim
        } else {
            let sim = sim
                .with_passive_scalar()
                .map_err(|e| format!("tile {} dye allocation: {e:?}", $flat))?;
            if $cfg.chi_owned.is_empty() {
                seed_tile_dye(&sim, &$cfg.chi_ic, $tile_lo, $n);
            } else {
                let own = $cfg.chi_owned.get(&$flat).ok_or_else(|| format!("tile {} holds no concentrations of the dye its worker evaluated", $flat))?;
                // the tile's own cells, indexed from its first
                let cells = std::array::from_fn(|ax| (sim.geom.interior.spaces[ax].hi - sim.geom.interior.spaces[ax].lo) as usize);
                seed_tile_dye(&sim, own, [0; _], cells);
            }
            sim
        }
    }};
}

/// the single hierarchy's root ghost depth for the isothermal closure's whole patch: the builder's
/// default, which the single isothermal paths keep
const CLOSURE_ROOT_NG: usize = 2;

/// a locally isothermal run's whole levels and its root's whole closure field, built as the single
/// hierarchy builds them: cs^2 = p / rho over the root interior from the initial rows (pressure in
/// column `pressure`), continued into the root's ghosts by `extend_closure_into_ghosts`. refused by
/// name when the levels down to `deepest` need more temporary storage than `workers` sharing this
/// host leave the run's budget
pub(super) fn whole_closure_root<const D: usize>(
    cfg: &Config,
    prims: &[Vec<f64>],
    pressure: usize,
    deepest: usize,
    workers: usize,
) -> Result<(Vec<symbi::sim::refinement::closure_patch::WholeLevel<D>>, Field<f64, D, DefaultMemory>), String> {
    use symbi::sim::refinement::closure_patch::{closure_peak_bytes, whole_levels};
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let regions = layout::refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let levels = whole_levels(
        n,
        CLOSURE_ROOT_NG,
        layout::boundaries_nd::<D>(&cfg.boundaries),
        std::array::from_fn(|ax| cfg.x_lo[ax]),
        std::array::from_fn(|ax| cfg.dx[ax]),
        &regions,
    );
    let mib = |bytes: usize| bytes.div_ceil(1 << 20);
    let peak = closure_peak_bytes::<D, f64>(&levels, deepest);
    let needed = mib(peak) * workers;
    if needed > cfg.closure_staging_mb {
        return Err(format!(
            "a locally isothermal closure on refined tiles rebuilds each level's whole patch: {needed} MiB \
             of temporary storage on this host ({workers} process(es) x {} MiB) exceeds the {} MiB budget; \
             set closure_staging_mb >= {needed} to admit it",
            mib(peak),
            cfg.closure_staging_mb
        ));
    }
    let root: Field<f64, D, DefaultMemory> = Field::zeros(&levels[0].allocated).map_err(|e| format!("root closure: {e:?}"))?;
    for g in levels[0].interior.iter() {
        let row = &prims[global_lin::<D>(&[0; D], &g, &n)];
        root.set(g, row[pressure] / row[0]);
    }
    symbi_sim::state::extend_closure_into_ghosts(&root, &levels[0].allocated, &levels[0].interior, &levels[0].boundaries);
    Ok((levels, root))
}

/// install a locally isothermal run's whole-patch closure on its refined tiles, every level built
/// as the single hierarchy builds it and sliced at each tile cell's whole-grid index: `$set(level,
/// cell, value)` stores a value where the regime keeps its closure. the seed then leaves each
/// level's closure as it stands
macro_rules! install_refined_closure {
    ($tiles:expr, $cfg:expr, $prims:expr, $d:literal, $pressure:expr, $rule:expr, $workers:expr, set = |$level:ident, $cell:ident, $value:ident| $set:expr) => {{
        use symbi::sim::refinement::closure_patch::build_whole_patch_closure;
        let deepest = $tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1) - 1;
        let (levels, root) = assembly::whole_closure_root::<$d>($cfg, $prims, $pressure, deepest, $workers)?;
        let slice = |l: usize, whole: &Field<f64, $d, DefaultMemory>| -> Result<(), String> {
            for tile in $tiles.iter().filter(|t| t.levels.len() > l) {
                let $level = &tile.levels[l];
                let offset = $level.state.geom.index_offset;
                for $cell in $level.state.geom.allocated.iter() {
                    let g: [isize; $d] = std::array::from_fn(|ax| $cell[ax] + offset[ax]);
                    if !levels[l].allocated.contains(g) {
                        return Err(format!(
                            "level {l}: tile cell {:?} lies past the whole patch's allocated cells; the \
                             tiles' ghost depth exceeds the single hierarchy's",
                            g
                        ));
                    }
                    let $value = *whole.at(g);
                    $set;
                }
            }
            Ok(())
        };
        slice(0, &root)?;
        let order = layout::prolong_order_for(&$cfg.reconstruction_name);
        let peak = build_whole_patch_closure(&levels, root, order, $rule, deepest, |l, whole| slice(l, whole))?;
        for tile in $tiles.iter_mut() {
            tile.closure_prescribed = true;
        }
        eprintln!("SIMBI closure: the whole-patch closure peaked at {} MiB of temporary storage", peak.div_ceil(1 << 20));
    }};
}

/// wrap a built sim + its kernel-set into a `Hierarchy`: a single grid (1 level),
/// or — when refinement is requested — a refined hierarchy whose fine interiors
/// are seeded from the coarse level (conservative prolongation at reconstruction
/// order + 1). `$make` rebuilds a fine level's kernel-set. the unified `run_loop`
/// drives either uniformly.
macro_rules! seeded_grid {
    ($sim:expr, $kernels:expr, $cfg:expr, $d:literal, $make:expr) => {{
        let mut sim = $sim;
        // the clock, the user dt clamp and the mesh motion, seeded on the coarse state before it
        // is wrapped; the motion is sampled at the physical start time
        seed_run_state(&mut sim, $cfg)?;
        if $cfg.refinement_enabled {
            let regions = layout::refinement_regions_nd::<$d>(&$cfg.refinement_regions)?;
            let prolong = layout::prolong_order_for(&$cfg.reconstruction_name);
            let h = Hierarchy::with_refinement(sim, $kernels, &regions, prolong, $make)
                .map_err(|e| format!("refinement build: {e:?}"))?;
            h.seed_fine_from_coarse().map_err(|e| format!("fine-level seed: {e:?}"))?;
            h
        } else {
            Hierarchy::single(sim, $kernels)
        }
    }};
}

/// attach each mass tracer to its leaf on a refined hierarchy.
macro_rules! into_hierarchy {
    ($sim:expr, $kernels:expr, $cfg:expr, $d:literal, $make:expr) => {{
        let mut h = assembly::seeded_grid!($sim, $kernels, $cfg, $d, $make);
        if $cfg.refinement_enabled {
            if $cfg.n_tracers > 0 {
                h.attach_mass_tracers($cfg.n_tracers);
                if let Some(order) = tracers::configured_ito_order($cfg)? {
                    for level in &mut h.levels {
                        tracers::convert_seeded_tracers(&mut level.state, order)?;
                    }
                }
            }
        }
        h
    }};
}

/// attach the config's immersed bodies (gravity / accretion sinks + shaped walls) plus any bonded
/// fragment assembly to a built sim, at their global positions. the single site both the
/// single-device and the decomposed (per-tile) hydro builds call, so a body / shape / fragment
/// feature is wired once -- a decomposed copy silently dropping the shapes (as it once did) is
/// exactly what a shared attach prevents. the caller owns the empty / refined guard (a refined run
/// attaches to the hierarchy's finest level instead).
/// the immersed bodies and their shaped walls, at their global positions: a magnetized regime
/// carries no bonded fragments (refused at admission), so its bodies are the sinks and walls alone
macro_rules! attach_bodies_and_shapes {
    ($sim:expr, $cfg:expr, $d:literal) => {{
        let cfg: &Config = $cfg;
        let mut sim = $sim.with_bodies(bodies::build_bodies_and_horizon::<$d>(cfg));
        sim.attach_body_shapes(bodies::build_body_shapes_and_horizon(cfg));
        sim
    }};
}

macro_rules! attach_bodies_and_fragments {
    ($sim:expr, $cfg:expr, $d:literal) => {{
        let cfg: &Config = $cfg;
        let mut coll = bodies::build_bodies_and_horizon::<$d>(cfg);
        let mut shapes = bodies::build_body_shapes_and_horizon(cfg);
        let physics = cfg.bonded_assembly.as_ref().map(|asm| {
            let (with_frags, physics) = bodies::append_fragments::<$d>(coll.clone(), &mut shapes, asm);
            coll = with_frags;
            physics
        });
        let mut sim = $sim.with_bodies(coll);
        sim.attach_body_shapes(shapes);
        if let Some(physics) = physics {
            sim.attach_fragment_physics(physics);
        }
        sim
    }};
}

/// the tiles' stationary-target residuals when the run declares a target: each tile's interior is
/// seeded from the declared expression at its cell centres (t = 0; the whole-grid origin and
/// index offset place a whole-grid cell bit for bit), the tiled probe reads the imbalance off,
/// the declared stationary target's expression for a `$d`-dimensional run (`None` when the run
/// declares none): parsed, its component count and dimension checked against the run, and a
/// passive scalar refused, as the single hierarchy refuses them
macro_rules! declared_equilibrium {
    ($cfg:expr, $d:literal, $has_energy:expr) => {{
        let cfg: &Config = $cfg;
        match cfg.equilibrium_json.as_ref() {
            None => None,
            Some(target) => {
                let declared = symbi_source_compile::EquilibriumConfig::from_json(target)
                    .map_err(|e| format!("stationary target parse: {e}"))?;
                let expected = 1 + $d + usize::from($has_energy);
                if declared.outputs.len() != expected || declared.dim != $d {
                    return Err(format!(
                        "the declared stationary target supplies {} primitive components on a {}-dimensional grid; this run needs {expected} on a {}-dimensional grid",
                        declared.outputs.len(),
                        declared.dim,
                        $d
                    ));
                }
                Some(declared.to_expression().map_err(|e| format!("the declared stationary target does not load: {e:?}"))?)
            }
        }
    }};
}

/// and the tiles' own state comes back; a fresh start seeded from the target takes the anchor.
macro_rules! tiled_equilibrium {
    ($tiles:expr, $cfg:expr, $counts:expr, $d:literal) => {{
        let cfg: &Config = $cfg;
        match cfg.equilibrium_json.as_ref() {
            None => None,
            Some(target) => {
                use symbi::sim::refinement::equilibrium::{overwrite, restore_gas_state, save_gas_state};
                let declared = symbi_source_compile::EquilibriumConfig::from_json(target)
                    .map_err(|e| format!("stationary target parse: {e}"))?;
                let has_energy = $tiles[0].0.fields.cons.has_energy();
                let expected = 1 + $d + usize::from(has_energy);
                if declared.outputs.len() != expected || declared.dim != $d {
                    return Err(format!(
                        "the declared stationary target supplies {} primitive components on a {}-dimensional grid; this run needs {expected} on a {}-dimensional grid",
                        declared.outputs.len(),
                        declared.dim,
                        $d
                    ));
                }
                let expression = declared.to_expression().map_err(|e| format!("the declared stationary target does not load: {e:?}"))?;
                let saved = $tiles
                    .iter()
                    .map(|(s, _)| save_gas_state(&**s))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("stationary target save: {e:?}"))?;
                for (s, _) in $tiles.iter() {
                    s.seed_cells(|x| {
                        let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                        symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                    });
                }
                let (anchors, residuals) = {
                    let mut stores = Vec::with_capacity($tiles.len());
                    let mut kernels = Vec::with_capacity($tiles.len());
                    for (s, k) in $tiles.iter_mut() {
                        stores.push(&mut **s);
                        kernels.push(&*k);
                    }
                    tiled_equilibrium_probe(cfg, &mut stores, &kernels, $counts)?
                };
                for ((s, _), state) in $tiles.iter().zip(&saved) {
                    restore_gas_state(&**s, state);
                }
                // a restart restores the checkpoint after this point, so a resumed run continues from
                // its own state and the seed applies only to a fresh start
                if cfg.seed_from_equilibrium {
                    for ((s, _), anchor) in $tiles.iter().zip(&anchors) {
                        overwrite(anchor.cons(), &s.fields.cons, &s.geom.allocated);
                    }
                }
                Some(residuals)
            }
        }
    }};
}

/// linear (axis-0-fastest) cell index from a `[isize; D]` interior index and the
/// per-axis cell counts — the order the python generators yield.
macro_rules! lin_index {
    ($idx:expr, $n:expr, $d:literal) => {{
        let mut lin = 0usize;
        let mut stride = 1usize;
        for ax in 0..$d {
            lin += $idx[ax] as usize * stride;
            stride *= $n[ax];
        }
        lin
    }};
}

/// build one monomorphized adiabatic MHD sim (Rmhd or NewtonianMhd; both are
/// MhdPrim + an energy-bearing closure, DOF=3) and drive it. cell state comes from `prim_gen`
/// (rho, vx, vy, vz, p — no cell B); the staggered face B from `staggered_bfields`:
/// in-grid axes `0..D` seed the CT faces (the divergence-free truth; cell B is the
/// bcell-from-bface kernel's job), transverse axes `D..3` seed cell-centered B.
/// the state of an unrefined magnetized adiabatic run on one grid, its fields in the scalar
/// `$sc`: the grid, the boundaries and the time integrator of the configuration, the gas seeded
/// from the generator's rows, and the staggered field from its face buffers. the generators'
/// values are double precision; each enters the fields in the run's precision here, and the
/// cell field is the average of the two faces bounding the cell as the fields hold them. one
/// builder serves both precisions.
macro_rules! magnetized_state {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $sc:ty, $whole:expr, $tile:expr) => {
        assembly::magnetized_state!($cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, $sc, $whole, $tile, None, 0)
    };
    // `$owned` holds the rows and the magnetic points a worker evaluated for its own tiles, the
    // tile's under the whole-grid tile number `$flat`; without it the tile reads its part of
    // the whole grid's rows and buffers
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $sc:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr) => {
        assembly::magnetized_state!(
            $cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, $sc, $whole, $tile, $owned, $flat,
            EosSelect<$sc>, kernels::host_eos_in::<$sc>($cfg)
        )
    };
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty, $sc:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr, $eos_ty:ty, $eos:expr) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let bufs: &[Vec<f64>] = $bufs;
        let owned: Option<&OwnedRows> = $owned;
        let flat: usize = $flat;
        let whole: &symbi_sim::placement::WholeGrid<$d> = $whole;
        let tile: &symbi_sim::placement::PlacedTile<$d> = $tile;
        type State = symbi::sim::state::SimStateGeneric<$regime_ty, $d, 3, $geom_ty, $eos_ty, symbi::symbi_xpu::DefaultSpace, DefaultMemory, $sc>;
        let n: [usize; $d] = whole.cells;
        let total: usize = n.iter().product();
        if owned.is_none() && prims.len() != total {
            return Err(format!(
                "prim_gen yielded {} cells, expected {total}",
                prims.len()
            ));
        }
        if owned.is_none() && bufs.len() < 3 {
            return Err(format!(
                "mhd needs 3 staggered b-field generators, got {}",
                bufs.len()
            ));
        }
        let (tile_lo, m) = (tile.offset, tile.cells);
        // the tile's own magnetic points, double precision as the config states them, and its
        // faces in the run's precision: each value narrows once, here, and a face two tiles
        // share carries one global index, so both hold one value
        let magnetic = tile_magnetic::<$d>(owned, bufs, flat, n, m, tile_lo);
        let tile_faces: Vec<Vec<$sc>> = magnetic[0..$d].iter().map(|face| face.iter().map(|&value| value as $sc).collect()).collect();
        State::build($regime, $eos, $geom)
            .placed(whole, tile)
            .ghosts(kernels::ghost_width(cfg))
            .cfl(cfg.cfl)
            .timestepping(cfg.timestepping)
            .cyl_plane(cfg.cyl_plane)
            .allocate()
            .map_err(|e| format!("allocate failed: {e:?}"))?
            .set_initial_indexed(|idx, _x| {
                // the cell's row: from the rows of this tile's own cells, or from the whole
                // grid's rows at the cell's global index
                let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                // gridded components seed the true cell B (the face average) so the conserved
                // state carries every magnetic term from step zero. seeding a zero cell B instead
                // drops the relativistic momentum's B^2 v - (v.B) B block, and the stage-1
                // bcell_from_bface energy heal recovers it only at v = 0 (and euclidean-only).
                let mag_arr: [$sc; 3] = cell_field(magnetic_components::<$d>(cfg), std::array::from_fn(|k| {
                    if k < $d {
                        face_avg_cell_b::<$d, $sc>(&tile_faces[k], k, idx, m)
                    } else {
                        magnetic[k][global_lin::<$d>(&[0; $d], &idx, &m)] as $sc
                    }
                }));
                MhdPrim::new(
                    Prim::adiabatic(
                        Density(row[0] as $sc),
                        Tensor::new([row[1] as $sc, row[2] as $sc, row[3] as $sc]),
                        Pressure(row[4] as $sc),
                    ),
                    Tensor::new(mag_arr),
                )
            })
            .seed_faces_indexed(&tile_faces)
            .build()
    }};
}

/// one tile of the flat grid of `$d` dimensions of the gas regime `$regime` on the chart `$geom`
/// with its fields in `$sc`: an ideal gas of one momentum component an axis, each cell's row
/// (rho, v1..v`$d`, pre) narrowed once from the double precision the config states it in, and
/// the kernel set of a gas run under the configured limiter, reconstruction and solver. `$owned`
/// holds the rows a worker evaluated for its own tiles, the tile's under the whole-grid tile
/// number `$flat`; without it the tile reads its part of the whole grid's rows. a configured
/// passive scalar is allocated and seeded from the whole grid's concentrations at the tile's cells
macro_rules! gas_tile {
    ($cfg:expr, $prims:expr, $regime:ident, $d:literal, $sc:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr) => {
        assembly::gas_tile!($cfg, $prims, $regime, $d, $sc, Cartesian, Cartesian, $whole, $tile, $owned, $flat)
    };
    ($cfg:expr, $prims:expr, $regime:ident, $d:literal, $sc:ty, $geom:expr, $geom_ty:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let owned: Option<&OwnedRows> = $owned;
        let flat: usize = $flat;
        let whole: &symbi_sim::placement::WholeGrid<$d> = $whole;
        let tile: &symbi_sim::placement::PlacedTile<$d> = $tile;
        type State = symbi::sim::state::SimStateGeneric<$regime, $d, $d, $geom_ty, EosSelect<$sc>, symbi::symbi_xpu::DefaultSpace, DefaultMemory, $sc>;
        let n: [usize; $d] = whole.cells;
        let total: usize = n.iter().product();
        if owned.is_none() && prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        let width = match owned {
            Some(held) => held.row::<$d>(flat, &[0; $d]).len(),
            None => prims.first().map_or(0, |row| row.len()),
        };
        if let Some(refusal) = single_precision_row_refusal(cfg, width) {
            return Err(refusal);
        }
        let tile_lo = tile.offset;
        let sim = State::build($regime, kernels::host_eos_in::<$sc>(cfg), $geom)
            .placed(whole, tile)
            .ghosts(kernels::ghost_width(cfg))
            .cfl(cfg.cfl)
            .timestepping(cfg.timestepping)
            .cyl_plane(cfg.cyl_plane)
            .allocate()
            .map_err(|e| format!("allocate failed: {e:?}"))?
            .set_initial_indexed(|idx, _x| {
                let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                Prim::adiabatic(Density(row[0] as $sc), Tensor::new(std::array::from_fn(|comp| row[1 + comp] as $sc)), Pressure(row[1 + $d] as $sc))
            })
            .build();
        // the dye of a dyed run, each cell's concentration read at its global index
        $crate::check_whole_grid_dye(&cfg.chi_ic, total)?;
        let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
        let settings = kernels::KernelSettings::of(cfg, <$regime as Regime<$sc, $d>>::SPEC);
        let kernels = kernels::gas_kernels(sim.substrate(), &settings, kernels::LevelRole::Root)?;
        (sim, kernels)
    }};
}

/// one tile of a plane of an isothermal gas with its fields in `$sc`, the flat cartesian plane
/// or the chart `$geom` names: two
/// momentum components, each cell's row (rho, v1, v2) narrowed once from the double precision
/// the config states it in, and the isothermal kernel set under the configured limiter, its
/// pressure cs^2 rho derived by the recovery. the sound speed is the configured one, or under a
/// locally isothermal closure the one each row's fourth column, the cell's pressure, states. `$owned` and `$flat` are
/// those of `gas_tile`
macro_rules! isothermal_plane_tile {
    ($cfg:expr, $prims:expr, $sc:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr) => {
        assembly::isothermal_plane_tile!($cfg, $prims, $sc, Cartesian, Cartesian, $whole, $tile, $owned, $flat)
    };
    ($cfg:expr, $prims:expr, $sc:ty, $geom:expr, $geom_ty:ty, $whole:expr, $tile:expr, $owned:expr, $flat:expr) => {{
        let cfg: &Config = $cfg;
        let prims: &[Vec<f64>] = $prims;
        let owned: Option<&OwnedRows> = $owned;
        let flat: usize = $flat;
        let whole: &symbi_sim::placement::WholeGrid<2> = $whole;
        let tile: &symbi_sim::placement::PlacedTile<2> = $tile;
        type State = symbi::sim::state::SimStateGeneric<IsoNewtonian, 2, 2, $geom_ty, Isothermal<$sc>, symbi::symbi_xpu::DefaultSpace, DefaultMemory, $sc>;
        let n: [usize; 2] = whole.cells;
        let total: usize = n.iter().product();
        if owned.is_none() && prims.len() != total {
            return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
        }
        let width = match owned {
            Some(held) => held.row::<2>(flat, &[0; 2]).len(),
            None => prims.first().map_or(0, |row| row.len()),
        };
        if let Some(refusal) = single_precision_row_refusal(cfg, width) {
            return Err(refusal);
        }
        let tile_lo = tile.offset;
        let sim = State::build(IsoNewtonian, Isothermal { cs: cfg.cs as $sc }, $geom)
            .placed(whole, tile)
            .ghosts(kernels::ghost_width(cfg))
            .cfl(cfg.cfl)
            .timestepping(cfg.timestepping)
            .cyl_plane(cfg.cyl_plane)
            .allocate()
            .map_err(|e| format!("allocate failed: {e:?}"))?
            .set_initial_indexed(|idx, _x| {
                let row = symbi_seed::rows::tile_row(owned, prims, flat, &tile_lo, &idx, &n);
                PrimG::<$sc, 2, IsoModel>::isothermal(Density(row[0] as $sc), Tensor::new([row[1] as $sc, row[2] as $sc]))
            })
            .build();
        let kernels = sim.substrate().theta(kernels::build_theta(cfg));
        if cfg.locally_isothermal {
            // the closure cs^2 = p / rho of a cell's row, the quotient formed in the rows' double
            // precision and narrowed once, handed to the kernels and to the stored closure. from
            // the whole grid's rows every allocated cell takes the row of the cell
            // `closure_row_cell` names; from the rows of the tile's own cells each interior cell
            // takes its own row and the closure refresh fills the halo before the first kernel
            let ilo: [isize; 2] = std::array::from_fn(|ax| sim.geom.interior.spaces[ax].lo);
            let cells = match owned {
                Some(_) => sim.geom.interior.clone(),
                None => sim.geom.allocated.clone(),
            };
            for c in cells.iter() {
                let row: &[f64] = match owned {
                    Some(held) => held.row::<2>(flat, &[c[0] - ilo[0], c[1] - ilo[1]]),
                    None => &prims[global_lin::<2>(&[0; 2], &assembly::closure_row_cell::<2>(c, ilo, tile_lo, whole), &n)],
                };
                let cs2 = (row[3] / row[0]) as $sc;
                kernels.cs2.set(c, cs2);
                if let Some(held) = sim.fields.cs2.as_ref() {
                    held.set(c, cs2);
                }
            }
        }
        (sim, kernels)
    }};
}

pub(super) use {
    attach_bodies_and_fragments, attach_bodies_and_shapes, declared_equilibrium, gas_tile,
    install_refined_closure, into_hierarchy, isothermal_plane_tile, lay_perturbation, lin_index,
    magnetized_state, seeded_grid, seed_local_cs2, seed_mhd_local_cs2, tiled_equilibrium, with_tile_dye,
};
