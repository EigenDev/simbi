// =============================================================================
// tracers.rs
//
// seed tracer populations from the grid or held rows and attach them to tiles.
//
// usage:
//  attach_configured_tracers(sim, cfg)?;
// =============================================================================

use symbi_sim::placement::WholeGrid;

use crate::WorkerLaunch;
use crate::config::Config;

/// the tracer population of one grid: `n_tracers` tracers apportioned over the grid's own
/// conserved density, each labeled by `cohorts` at the cell that owns it (an empty list labels
/// every tracer cohort 0). a list of another length than the grid's interior cells is refused
/// with both counts
fn seed_configured_tracers<const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace>(
    sim: &symbi_sim::state::FieldStore<D, DOF, Mem, f64>,
    n_tracers: usize,
    cohorts: &[u16],
) -> Result<symbi_sim::tracers::TracerSet<D>, String> {
    if cohorts.is_empty() {
        Ok(symbi_sim::tracers::seed_mass_weighted(sim, n_tracers))
    } else {
        symbi_sim::tracers::seed_mass_weighted_with_cohorts(sim, n_tracers, cohorts).map_err(|detail| format!("tracer cohort seeding: {detail}"))
    }
}

pub(super) fn configured_ito_order(
    cfg: &Config,
) -> Result<Option<symbi_sim::mass_transport::ItoOrder>, String> {
    match cfg.tracer_scheme.as_str() {
        "discrete" => Ok(None),
        "ito2" => Ok(Some(symbi_sim::mass_transport::ItoOrder::Two)),
        "ito3" => Ok(Some(symbi_sim::mass_transport::ItoOrder::Three)),
        scheme => Err(format!(
            "tracer_scheme must be one of discrete, ito2, or ito3; got '{scheme}'"
        )),
    }
}

pub(super) fn attach_configured_tracers<
    const D: usize,
    const DOF: usize,
    Mem: symbi::symbi_xpu::MemorySpace,
>(
    sim: &mut symbi_sim::state::FieldStore<D, DOF, Mem, f64>,
    cfg: &Config,
) -> Result<(), String> {
    let seed = seed_configured_tracers(sim, cfg.n_tracers, &cfg.cohort_ic)?;
    if let Some(order) = configured_ito_order(cfg)? {
        sim.continuous_tracers = Some(
            symbi_sim::tracers::ContinuousTracerSet::from_discrete(&seed, order)
                .map_err(|detail| format!("continuous tracer seeding: {detail}"))?,
        );
    } else {
        sim.tracers = Some(seed);
    }
    Ok(())
}

pub(super) fn convert_seeded_tracers<const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace>(
    sim: &mut symbi_sim::state::FieldStore<D, DOF, Mem, f64>,
    order: symbi_sim::mass_transport::ItoOrder,
) -> Result<(), String> {
    let seed = sim
        .tracers
        .take()
        .ok_or_else(|| "continuous tracer conversion requires a discrete seed".to_string())?;
    sim.continuous_tracers = Some(
        symbi_sim::tracers::ContinuousTracerSet::from_discrete(&seed, order)
            .map_err(|detail| format!("continuous tracer conversion: {detail}"))?,
    );
    Ok(())
}

/// attach a tile's prepared tracer set to its state under the run's scheme: the discrete set
/// itself, or its continuous form at the resolved ito `order`. every flat decomposed builder
/// calls this once per tile: a launched worker hands the set of the tile's whole-grid number,
/// the in-process tiles take the sets in partition order
pub(super) fn attach_tracer_set<const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace>(
    sim: &mut symbi_sim::state::FieldStore<D, DOF, Mem, f64>,
    set: symbi_sim::tracers::TracerSet<D>,
    order: Option<symbi_sim::mass_transport::ItoOrder>,
) -> Result<(), String> {
    match order {
        Some(order) => {
            sim.continuous_tracers = Some(
                symbi_sim::tracers::ContinuousTracerSet::from_discrete(&set, order)
                    .map_err(|detail| format!("continuous tracer partition: {detail}"))?,
            );
        }
        None => sim.tracers = Some(set),
    }
    Ok(())
}

#[cfg(test)]
mod tracer_attachment_tests {
    use super::{attach_tracer_set, seed_configured_tracers};
    use symbi::prelude::{
        Boundaries, BoundaryType, Cartesian, Density, EosSelect, IdealGas, Newtonian, Pressure,
        Prim, SimDefault, Tensor,
    };
    use symbi_sim::mass_transport::ItoOrder;

    const SEEDED: usize = 40;

    type GasSim = SimDefault<Newtonian, 2, Cartesian, EosSelect<f64>>;

    // a periodic 8 x 8 box whose density rises along x, so the seeded tracers spread over its cells
    fn gas_sim() -> GasSim {
        GasSim::build(Newtonian, EosSelect::Ideal(IdealGas { gamma: 1.4 }), Cartesian)
            .cells([8, 8])
            .ghosts(2)
            .bounds([0.0, 0.0], [1.0, 1.0])
            .boundaries(Boundaries([
                [BoundaryType::Periodic, BoundaryType::Periodic],
                [BoundaryType::Periodic, BoundaryType::Periodic],
            ]))
            .allocate()
            .expect("gas sim")
            .set_initial(|x| Prim::adiabatic(Density(1.0 + x[0]), Tensor::new([0.0, 0.0]), Pressure(1.0)))
            .build()
    }

    #[test]
    fn the_discrete_scheme_holds_the_prepared_set() {
        let mut sim = gas_sim();
        let set = symbi_sim::tracers::seed_mass_weighted(&sim, SEEDED);
        assert_eq!(set.len(), SEEDED, "the fixture seeds the population it names");
        attach_tracer_set(&mut sim, set, None).expect("a discrete set attaches");
        assert_eq!(sim.tracers.as_ref().map(|held| held.len()), Some(SEEDED));
        assert!(sim.continuous_tracers.is_none(), "a discrete run holds the discrete set alone");
    }

    #[test]
    fn an_ito_scheme_holds_the_continuous_form_at_its_order() {
        for order in [ItoOrder::Two, ItoOrder::Three] {
            let mut sim = gas_sim();
            let set = symbi_sim::tracers::seed_mass_weighted(&sim, SEEDED);
            attach_tracer_set(&mut sim, set, Some(order)).expect("a continuous set attaches");
            assert!(sim.tracers.is_none(), "an ito run holds the continuous set alone");
            let held = sim.continuous_tracers.as_ref().expect("the continuous set");
            assert_eq!((held.len, held.order), (SEEDED, order));
        }
    }

    #[test]
    fn a_label_list_of_another_length_than_the_grids_cells_is_refused_with_both_counts() {
        let sim = gas_sim();
        for count in [63usize, 65] {
            assert_eq!(
                seed_configured_tracers(&sim, SEEDED, &vec![3u16; count]).err(),
                Some(format!("tracer cohort seeding: tracer_cohort yielded {count} values for 64 interior cells")),
            );
        }
    }

    #[test]
    fn the_labels_land_on_the_mass_weighted_population_by_owning_cell() {
        let sim = gas_sim();
        let plain = symbi_sim::tracers::seed_mass_weighted(&sim, SEEDED);
        let unlabeled = seed_configured_tracers(&sim, SEEDED, &[]).expect("an unlabeled population seeds");
        assert_eq!((unlabeled.len(), &unlabeled.id, &unlabeled.x, &unlabeled.owner), (SEEDED, &plain.id, &plain.x, &plain.owner));
        assert!(unlabeled.cohort.iter().all(|&cohort| cohort == 0), "an empty list labels every tracer cohort 0");
        // one distinct label a cell
        let cohorts: Vec<u16> = (0..64).map(|address| 7 + address as u16).collect();
        let labeled = seed_configured_tracers(&sim, SEEDED, &cohorts).expect("a list of the grid's cells seeds");
        assert_eq!((&labeled.id, &labeled.x, &labeled.owner), (&plain.id, &plain.x, &plain.owner), "the labels leave the population unchanged");
        assert!(labeled.cohort.iter().zip(&labeled.owner).all(|(&cohort, owner)| cohort == cohorts[owner.0 as usize]), "each tracer carries the label of the cell that owns it");
        let mut carried = labeled.cohort.clone();
        carried.sort_unstable();
        carried.dedup();
        assert!(carried.len() > SEEDED / 4, "the tracers carry {} labels; the placement is unchecked", carried.len());
    }
}

/// the tracers of the tiles a builder holds, by whole-grid tile number. the whole grid's rows
/// apportion a population of `n_tracers`: `density` gives the conserved density of the row at a
/// cell's container address, and each held tile constructs the tracers of its own cells, labeled
/// by `cohorts` at each cell's container address (an empty list labels every tracer cohort 0).
/// `held` names a tile by its whole-grid number, its state and its first cell on the whole grid.
/// the in-process tiles hold every tile of the partition and a launched worker its own; a tile
/// outside `held` keeps an empty set. the one whole-grid allocation is the apportionment's count
/// for each cell
pub(super) fn seed_held_tiles<'a, const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace + 'a>(
    whole: &WholeGrid<D>,
    n_tracers: usize,
    cohorts: &[u16],
    n_tiles: usize,
    held: &mut dyn Iterator<Item = (usize, &'a symbi_sim::state::FieldStore<D, DOF, Mem, f64>, [usize; D])>,
    density: &dyn Fn(usize) -> f64,
) -> Result<Vec<symbi_sim::tracers::TracerSet<D>>, String> {
    let seed = symbi_sim::tracers::WholeGridSeed::of_densities(whole, n_tracers, density);
    let labels = (!cohorts.is_empty()).then_some(cohorts);
    let mut per_tile: Vec<_> = (0..n_tiles).map(|_| symbi_sim::tracers::TracerSet::default()).collect();
    for (flat, sim, tile_lo) in held {
        per_tile[flat] = seed.tile(sim, tile_lo, labels).map_err(|detail| format!("tracer seeding on tile {flat}: {detail}"))?;
    }
    Ok(per_tile)
}

/// the conserved density of an adiabatic magnetized row: the density of the regime's own
/// conversion of the row, taken at zero field. newtonian mhd conserves the density the row
/// states, and relativistic mhd that density times the lorentz factor of the row's velocity,
/// whatever the field
macro_rules! zero_field_density {
    ($regime:expr, $regime_ty:ty, $eos:expr, $row:expr) => {{
        let row = $row;
        let prim = MhdPrim::new(Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])), Tensor::new([0.0; 3]));
        symbi_hydro::state::SeedableCons::hydro_part(&<$regime_ty as Regime<f64, 3>>::to_conserved(&$regime, $eos, &prim)).den()
    }};
}

pub(super) use zero_field_density;

/// one line, under SIMBI_EXPLAIN_PLAN=1, for the seeding of a worker's tracers: the cells of
/// the whole-grid state built for the seeding, the densities and cohort labels read, the
/// tracers constructed, and the tracers its own tiles keep
pub(super) fn report_tracer_seed(launch: &WorkerLaunch, source: &str, state_cells: usize, densities: usize, cohorts: usize, built: usize, kept: usize) {
    use std::io::Write;
    if std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        let line = format!(
            "SIMBI initial tracers: worker={}/{} source={source} state_cells_built={state_cells} densities_read={densities} cohort_values_read={cohorts} tracers_built={built} tracers_kept={kept}\n",
            launch.worker, launch.workers
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

/// one line, under SIMBI_EXPLAIN_PLAN=1, for the seeding of a traced run on one grid (one tile)
/// or on in-process tiles: the source of the densities, the root cells of the whole-grid state
/// they were read from, the densities and cohort labels read, and the tracers the tiles hold as
/// built, ahead of any checkpoint
pub(super) fn report_tile_tracer_seed(cfg: &Config, tiles: usize, built: usize) {
    use std::io::Write;
    if cfg.n_tracers > 0 && std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        let cells: usize = if cfg.seeds_tracers() { cfg.n_cells[..cfg.dims.min(3)].iter().product() } else { 0 };
        let (source, state_cells) = tile_seed_source(cfg.population_restored, tiles, cells);
        let line = format!(
            "SIMBI initial tracers: tiles={tiles} source={source} state_cells_built={state_cells} densities_read={cells} cohort_values_read={} tracers_built={built}\n",
            cfg.cohort_ic.len()
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

/// the source of a traced run's seeding densities and the root cells of the whole-grid state
/// they were read from: a restored population comes from the checkpoint, one grid reads its own
/// state of `cells` root cells, and in-process tiles read the rows of the whole grid's cells
/// directly, which counts zero state cells
fn tile_seed_source(restored: bool, tiles: usize, cells: usize) -> (&'static str, usize) {
    match (restored, tiles) {
        (true, _) => ("checkpoint", 0),
        (false, 1) => ("whole-grid-state", cells),
        (false, _) => ("held-rows", 0),
    }
}

#[cfg(test)]
mod held_tile_seeding_tests {
    use super::{WholeGrid, seed_held_tiles, tile_seed_source};
    use symbi::prelude::{
        Boundaries, BoundaryType, Cartesian, Density, EosSelect, IdealGas, MhdPrim, Newtonian,
        NewtonianMhd, Pressure, Prim, Rmhd, SimDefault, Tensor,
    };
    use symbi::sim::decomp::{Partition, unflatten};
    use symbi_hydro::regime::Regime;
    use symbi_seed::global_lin;

    const CELLS: [usize; 2] = [8, 6];
    const TOTAL: usize = 48;
    const SEEDED: usize = 90;

    type GasSim = SimDefault<Newtonian, 2, Cartesian, EosSelect<f64>>;

    // the density a row states at a container address: one distinct value a cell
    fn stated(address: usize) -> f64 {
        1.0 + 0.125 * address as f64
    }

    // one distinct label a cell
    fn labels() -> Vec<u16> {
        (0..TOTAL).map(|address| 7 + address as u16).collect()
    }

    fn whole() -> WholeGrid<2> {
        WholeGrid { cells: CELLS, origin: [0.0; 2], spacing: [0.125; 2], maps: None, boundaries: Boundaries::uniform(BoundaryType::Outflow) }
    }

    // three tiles of 3, 2 and 3 cells along x, each holding the rows of its own cells
    fn tiles(whole: &WholeGrid<2>) -> Vec<(GasSim, [usize; 2])> {
        let partition = Partition::explicit(CELLS, [vec![3, 5], vec![]]).expect("the cuts lie inside the grid");
        (0..partition.n_tiles())
            .map(|flat| {
                let tile = whole.place(&partition, unflatten(flat, partition.counts()));
                let lo = tile.offset;
                let sim = GasSim::build(Newtonian, EosSelect::Ideal(IdealGas { gamma: 1.4 }), Cartesian)
                    .placed(whole, &tile)
                    .allocate()
                    .expect("the tile allocates")
                    .set_initial_indexed(|idx, _x| Prim::adiabatic(Density(stated(global_lin::<2>(&lo, &idx, &CELLS))), Tensor::new([0.0, 0.0]), Pressure(1.0)))
                    .build();
                (sim, lo)
            })
            .collect()
    }

    fn seed(whole: &WholeGrid<2>, tiles: &[(GasSim, [usize; 2])], held: &[usize], cohorts: &[u16]) -> Result<Vec<symbi_sim::tracers::TracerSet<2>>, String> {
        seed_held_tiles(whole, SEEDED, cohorts, tiles.len(), &mut held.iter().map(|&flat| (flat, &*tiles[flat].0, tiles[flat].1)), &stated)
    }

    #[test]
    fn every_held_tile_takes_the_tracers_of_its_own_cells() {
        let whole = whole();
        let tiles = tiles(&whole);
        let cohorts = labels();
        let all = seed(&whole, &tiles, &[0, 1, 2], &cohorts).expect("the whole partition seeds");
        let lens: Vec<usize> = all.iter().map(|set| set.len()).collect();
        assert!(lens.iter().all(|&len| len > 0), "every tile takes tracers: {lens:?}");
        let mut ids: Vec<u64> = all.iter().flat_map(|set| set.id.iter().copied()).collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..SEEDED as u64).collect::<Vec<_>>(), "the tiles' ids are the whole population's, each once");
        for (flat, set) in all.iter().enumerate() {
            let (sim, lo) = &tiles[flat];
            let width = sim.geom.interior.spaces[0].size();
            let (left, right) = (0.125 * lo[0] as f64, 0.125 * (lo[0] + width) as f64);
            assert!(set.x.iter().all(|x| left <= x[0] && x[0] < right), "tile {flat} holds positions inside its own cells");
            assert!(
                set.cohort.iter().zip(&set.owner).all(|(&cohort, owner)| cohort == cohorts[owner.0 as usize]),
                "tile {flat}: each tracer carries the label of the cell that owns it"
            );
        }
        // a builder holding one tile of the three takes that tile's share and leaves the others empty
        let one = seed(&whole, &tiles, &[1], &cohorts).expect("one held tile seeds");
        assert_eq!(one[1].id, all[1].id, "the held tile's ids");
        assert_eq!(one[1].x, all[1].x, "the held tile's positions");
        assert_eq!((one[0].len(), one[2].len()), (0, 0), "a tile outside the held ones keeps an empty set");
        // an empty label list labels every tracer cohort 0
        let unlabeled = seed(&whole, &tiles, &[0, 1, 2], &[]).expect("an unlabeled population seeds");
        assert!(unlabeled.iter().all(|set| set.cohort.iter().all(|&cohort| cohort == 0)));
        assert_eq!(unlabeled.iter().map(|set| set.len()).collect::<Vec<_>>(), lens, "the labels leave the apportionment unchanged");
    }

    #[test]
    fn a_label_list_of_another_length_than_the_whole_grid_is_refused_by_tile() {
        let whole = whole();
        let tiles = tiles(&whole);
        for count in [TOTAL - 1, TOTAL + 1] {
            let cohorts = vec![3u16; count];
            assert_eq!(
                seed(&whole, &tiles, &[0, 1, 2], &cohorts).err(),
                Some(format!("tracer seeding on tile 0: tracer_cohort yielded {count} values for {TOTAL} interior cells")),
            );
            assert_eq!(
                seed(&whole, &tiles, &[2], &cohorts).err(),
                Some(format!("tracer seeding on tile 2: tracer_cohort yielded {count} values for {TOTAL} interior cells")),
            );
        }
    }

    #[test]
    fn the_zero_field_conversion_states_the_density_each_magnetized_regime_conserves() {
        let eos = EosSelect::Ideal(IdealGas { gamma: 5.0 / 3.0 });
        let row = [1.7, 0.6, -0.3, 0.2, 0.9];
        // newtonian mhd conserves the density its row states, bit for bit
        assert_eq!(zero_field_density!(NewtonianMhd, NewtonianMhd, &eos, &row).to_bits(), row[0].to_bits());
        // relativistic mhd conserves a larger density on a moving row, the one its conversion
        // stores under any field
        let relativistic = zero_field_density!(Rmhd, Rmhd, &eos, &row);
        assert!(relativistic > 1.2 * row[0], "the moving row's lorentz factor raises the conserved density: {relativistic}");
        let magnetized = MhdPrim::new(Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])), Tensor::new([0.6, -0.4, 0.3]));
        let under_field = symbi_hydro::state::SeedableCons::hydro_part(&<Rmhd as Regime<f64, 3>>::to_conserved(&Rmhd, &eos, &magnetized)).den();
        assert_eq!(relativistic.to_bits(), under_field.to_bits(), "the field leaves the conserved density unchanged");
    }

    #[test]
    fn the_seed_report_names_where_the_densities_came_from() {
        assert_eq!(tile_seed_source(true, 1, 0), ("checkpoint", 0));
        assert_eq!(tile_seed_source(true, 4, 0), ("checkpoint", 0));
        assert_eq!(tile_seed_source(false, 1, 256), ("whole-grid-state", 256));
        assert_eq!(tile_seed_source(false, 2, 256), ("held-rows", 0));
    }
}
