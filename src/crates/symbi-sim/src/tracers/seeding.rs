// =============================================================================
// seeding.rs
//
// apportion tracer counts by mass and place the resulting population on the grid or its
// tiles.
//
// usage:
//   use crate::tracers::seed_mass_weighted;
// =============================================================================

use super::containers::cell_container;
use super::{TracerFlags, TracerSet, TransportLayout, cell_address};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// stratified apportionment of `n` tracers over cells proportional to their
/// masses: sample points from the sorted golden-ratio low-discrepancy sequence
/// `fract((k+1) phi) * M` along the cumulative mass and count how many land in
/// each cell's interval. deterministic, no rng, exact total (sum == n),
/// per-interval deviation O(log n) — and immune to two failure modes of the
/// simpler schemes: largest-remainder degenerates to winner-take-all in the
/// sparse regime (every quota below 1), and uniform strata alias against
/// periodic mass structure in the cell-walk order (a striped density walked
/// column-wise at a rational strata-per-column ratio biases systematically).
pub fn systematic_counts(masses: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = masses.iter().sum();
    let mut counts = vec![0usize; masses.len()];
    if total <= 0.0 || n == 0 {
        return counts;
    }
    const PHI: f64 = 0.618_033_988_749_894_9;
    let mut pts: Vec<f64> = (0..n)
        .map(|k| ((k as f64 + 1.0) * PHI).fract() * total)
        .collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut cum = 0.0;
    let mut k = 0usize;
    for (i, m) in masses.iter().enumerate() {
        cum += m;
        while k < n && pts[k] < cum {
            counts[i] += 1;
            k += 1;
        }
    }
    // float shortfall lands the trailing points in the last massive cell.
    if let Some(last) = masses.iter().rposition(|&m| m > 0.0) {
        counts[last] += n - k;
    }
    counts
}

/// the position of tracer `k` of the `m` seeded in the cell of low corner `lo` and widths
/// `dx`: at fraction (k + 1/2)/m along axis 0, centered on the other axes
pub(super) fn stratified_point<const D: usize>(
    lo: [f64; D],
    dx: [f64; D],
    k: usize,
    m: usize,
) -> [f64; D] {
    std::array::from_fn(|a| {
        let frac = if a == 0 {
            (k as f64 + 0.5) / m as f64
        } else {
            0.5
        };
        lo[a] + frac * dx[a]
    })
}

impl<const D: usize> TracerSet<D> {
    /// seed `counts[c]` tracers in each cell, stratified on the cell's own
    /// sub-lattice (deterministic: k of m tracers sits at fraction
    /// (k + 1/2)/m along axis 0, centered on the other axes). `cells` gives
    /// each cell's low corner and widths, and `owners` the container address of
    /// each, which the caller holds because only it knows the grid the cells
    /// were drawn from.
    pub fn seed_stratified(
        cells: &[([f64; D], [f64; D])],
        owners: &[crate::mass_transport::ContainerId],
        counts: &[usize],
        weight: f64,
    ) -> Self {
        assert_eq!(cells.len(), counts.len(), "cells/counts length mismatch");
        assert_eq!(cells.len(), owners.len(), "cells/owners length mismatch");
        let mut set = Self {
            weight,
            ..Default::default()
        };
        let mut next_id = 0u64;
        for (ci, &(lo, dx)) in cells.iter().enumerate() {
            let m = counts[ci];
            for k in 0..m {
                set.x.push(stratified_point(lo, dx, k, m));
                set.id.push(next_id);
                set.cohort.push(0);
                set.flags.push(TracerFlags::default());
                set.owner.push(owners[ci]);
                next_id += 1;
            }
        }
        set.next_id = next_id;
        set
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// assign initial-material labels from the owning cell's linear index.
    pub fn assign_cell_cohorts(&mut self, cell_cohorts: &[u16]) -> Result<(), String> {
        if self.owner.len() != self.cohort.len() {
            return Err("tracer owner/cohort length mismatch".to_string());
        }
        for (cohort, owner) in self.cohort.iter_mut().zip(&self.owner) {
            let linear = usize::try_from(owner.0)
                .map_err(|_| format!("initial tracer owner {} is not a cell", owner.0))?;
            *cohort = *cell_cohorts
                .get(linear)
                .ok_or_else(|| format!("missing cohort for initial cell {linear}"))?;
        }
        Ok(())
    }

    /// the accreted tracer mass: crossing count times the per-tracer weight —
    /// the quantity the G-flux gate compares against the sink's Mdot ledger.
    pub fn crossed_mass(&self) -> f64 {
        self.flags.iter().filter(|f| f.crossed_sink).count() as f64 * self.weight
    }
}

/// seed `n` tracers mass-weighted over the interior density, stratified per
/// cell, deterministic. the per-tracer weight is the total sampled mass over n.
pub fn seed_mass_weighted<const D: usize, const DOF: usize, Mem: MemorySpace>(
    sim: &FieldStore<D, DOF, Mem, f64>,
    n: usize,
) -> TracerSet<D> {
    let interior = sim.geom.interior.clone();
    // the address a tracer's owner carries is the one the transport reads back, so it comes
    // from the same function transport uses. the domain iterator walks the last axis fastest
    // while a container address runs the first axis fastest, so the two orders are transposes
    // and the position of a cell in this loop does not address it.
    let layout = TransportLayout::single(&interior);
    let mut masses = Vec::new();
    let mut owners: Vec<crate::mass_transport::ContainerId> = Vec::new();
    let mut cells: Vec<([f64; D], [f64; D])> = Vec::new();
    // on a uniform grid every cell has one volume and the density alone orders the seeds; on a
    // mapped grid each cell's mass is its density times its own volume
    let mapped = sim.geom.maps.is_some();
    for c in interior.iter() {
        let width: [f64; D] = std::array::from_fn(|a| sim.geom.cell_width(c, a));
        let volume: f64 = width.iter().product();
        let den = *sim.fields.cons.den.view().at(c);
        masses.push(if mapped { den * volume } else { den });
        owners.push(cell_container(c, &interior, layout));
        let lo: [f64; D] = if mapped {
            sim.geom.stagger_coord(c, [crate::state::Loc::Face; D])
        } else {
            let center = sim.geom.centroid(c);
            std::array::from_fn(|a| center[a] - 0.5 * sim.geom.dx[a])
        };
        cells.push((lo, width));
    }
    let counts = systematic_counts(&masses, n);
    let vol: f64 = if mapped {
        1.0
    } else {
        sim.geom.dx[..D].iter().product()
    };
    let weight = if n == 0 {
        0.0
    } else {
        masses.iter().sum::<f64>() * vol / n as f64
    };
    let mut tracers = TracerSet::seed_stratified(&cells, &owners, &counts, weight);
    tracers.step_owner = tracers.owner.clone();
    tracers.step_flags = tracers.flags.clone();
    tracers
}

pub fn seed_mass_weighted_with_cohorts<const D: usize, const DOF: usize, Mem: MemorySpace>(
    sim: &FieldStore<D, DOF, Mem, f64>,
    n: usize,
    cell_cohorts: &[u16],
) -> Result<TracerSet<D>, String> {
    if cell_cohorts.len() != sim.geom.interior.volume() {
        return Err(format!(
            "tracer_cohort yielded {} values for {} interior cells",
            cell_cohorts.len(),
            sim.geom.interior.volume()
        ));
    }
    let mut tracers = seed_mass_weighted(sim, n);
    tracers.assign_cell_cohorts(cell_cohorts)?;
    Ok(tracers)
}

/// seed a fixed-size tracer population over explicitly addressed cells whose
/// masses may come from different refinement levels.
pub fn seed_weighted_cells<const D: usize>(
    owners: &[crate::mass_transport::ContainerId],
    cells: &[([f64; D], [f64; D])],
    masses: &[f64],
    n: usize,
) -> TracerSet<D> {
    assert_eq!(owners.len(), cells.len(), "owners/cells length mismatch");
    assert_eq!(masses.len(), cells.len(), "masses/cells length mismatch");
    let counts = systematic_counts(masses, n);
    let weight = if n == 0 {
        0.0
    } else {
        masses.iter().sum::<f64>() / n as f64
    };
    let mut tracers = TracerSet::seed_stratified(cells, owners, &counts, weight);
    tracers.step_owner = tracers.owner.clone();
    tracers.step_flags = tracers.flags.clone();
    tracers
}

/// seed `n` tracers from `global`'s density (the monolithic seeding) and split them across the
/// partition's tiles by initial position, returning one set per tile in flat order. the
/// monolithic and decomposed runs thus start from the identical population (same ids, same
/// positions), so a decomposed run can be gated against the single-grid trajectories.
pub fn seed_and_partition<const D: usize, const DOF: usize, Mem: MemorySpace>(
    global: &FieldStore<D, DOF, Mem, f64>,
    n: usize,
    partition: &crate::decomp::Partition<D>,
) -> Vec<TracerSet<D>> {
    let set = seed_mass_weighted(global, n);
    partition_seeded(set, partition)
}

pub fn seed_and_partition_with_cohorts<const D: usize, const DOF: usize, Mem: MemorySpace>(
    global: &FieldStore<D, DOF, Mem, f64>,
    n: usize,
    partition: &crate::decomp::Partition<D>,
    cell_cohorts: &[u16],
) -> Result<Vec<TracerSet<D>>, String> {
    let set = seed_mass_weighted_with_cohorts(global, n, cell_cohorts)?;
    Ok(partition_seeded(set, partition))
}

fn partition_seeded<const D: usize>(
    set: TracerSet<D>,
    partition: &crate::decomp::Partition<D>,
) -> Vec<TracerSet<D>> {
    let ntiles: usize = partition.n_tiles();
    // every tile carries the population's sampling seed and id counter, a tile that receives no
    // seed included: the ancestry blend and the injection key on them
    let mut per_tile: Vec<TracerSet<D>> = (0..ntiles)
        .map(|_| TracerSet {
            weight: set.weight,
            run_seed: set.run_seed,
            next_id: set.next_id,
            ..Default::default()
        })
        .collect();
    for i in 0..set.x.len() {
        // the owner a seed carries is its global container address, which names its tile on any
        // spacing
        let dest = crate::decomp::owner_tile(partition, set.owner[i].0 as usize);
        per_tile[dest].x.push(set.x[i]);
        per_tile[dest].id.push(set.id[i]);
        per_tile[dest].cohort.push(set.cohort[i]);
        per_tile[dest].flags.push(set.flags[i]);
        per_tile[dest].owner.push(set.owner[i]);
        per_tile[dest].step_owner.push(set.step_owner[i]);
        per_tile[dest].step_flags.push(set.step_flags[i]);
    }
    per_tile
}

/// the whole grid's mass-weighted apportionment of a tracer population, held as one count a
/// cell, from which a tile constructs the tracers of its own cells: the ids,
/// positions, owners, cohorts and weight `seed_mass_weighted` gives them on the whole grid, in
/// the order a partition of that population hands them to the tile
pub struct WholeGridSeed<const D: usize> {
    cells: [usize; D],
    /// the tracers of each cell, in the domain order (the last axis fastest)
    counts: Vec<usize>,
    /// the id of each cell's first tracer: the number of tracers in the cells before it
    first_id: Vec<u64>,
    /// the sum of the cells' seed masses, in the domain order
    mass: f64,
    n: usize,
    /// the grid's spacing is mapped: a cell's seed mass carries its coordinate volume
    mapped: bool,
}

impl<const D: usize> WholeGridSeed<D> {
    /// apportion `n` tracers over `grid`, whose cell at container address `address` (the
    /// first axis fastest) has the conserved density `density(address)`. a cell's seed mass is
    /// that density on a uniform grid, where every cell has one coordinate volume, and the
    /// density times the cell's coordinate volume on a mapped grid
    pub fn of_densities(
        grid: &crate::placement::WholeGrid<D>,
        n: usize,
        density: impl Fn(usize) -> f64,
    ) -> Self {
        let cells = grid.cells;
        let mapped = grid.maps.is_some();
        let total: usize = cells.iter().product();
        let mut masses = Vec::with_capacity(total);
        let mut cell = [0usize; D];
        for _ in 0..total {
            let den = density(cell_address(cell, cells));
            masses.push(if mapped {
                let width: [f64; D] = std::array::from_fn(|a| {
                    grid.face(a, cell[a] as isize + 1) - grid.face(a, cell[a] as isize)
                });
                let volume: f64 = width.iter().product();
                den * volume
            } else {
                den
            });
            // the next cell in the domain order
            for dd in (0..D).rev() {
                cell[dd] += 1;
                if cell[dd] < cells[dd] {
                    break;
                }
                cell[dd] = 0;
            }
        }
        let counts = systematic_counts(&masses, n);
        let mut first_id = Vec::with_capacity(total);
        let mut next = 0u64;
        for &count in &counts {
            first_id.push(next);
            next += count as u64;
        }
        Self {
            cells,
            counts,
            first_id,
            mass: masses.iter().sum(),
            n,
            mapped,
        }
    }

    /// the tracers the apportionment seeds over the whole grid
    pub fn seeded(&self) -> u64 {
        self.counts.iter().map(|&count| count as u64).sum()
    }

    /// the tracers of the tile `sim` holds, whose first cell is cell `tile_lo` of the whole
    /// grid, labeled by `cell_cohorts` at each owning cell's container address
    pub fn tile<const DOF: usize, Mem: MemorySpace>(
        &self,
        sim: &FieldStore<D, DOF, Mem, f64>,
        tile_lo: [usize; D],
        cell_cohorts: Option<&[u16]>,
    ) -> Result<TracerSet<D>, String> {
        if sim.geom.maps.is_some() != self.mapped {
            return Err("the tile's spacing and the apportioned grid's differ: one is mapped, the other uniform".to_string());
        }
        let total: usize = self.cells.iter().product();
        if let Some(labels) = cell_cohorts
            && labels.len() != total
        {
            return Err(format!(
                "tracer_cohort yielded {} values for {total} interior cells",
                labels.len()
            ));
        }
        let interior = sim.geom.interior.clone();
        let layout = TransportLayout {
            global_cells: self.cells,
            tile_offset: tile_lo,
            wraps: [false; D],
            level: 0,
        };
        // the coordinate volume every cell of a uniform grid shares; a mapped grid's masses
        // carry each cell's own
        let volume: f64 = if self.mapped {
            1.0
        } else {
            sim.geom.dx[..D].iter().product()
        };
        let mut set = TracerSet {
            weight: if self.n == 0 {
                0.0
            } else {
                self.mass * volume / self.n as f64
            },
            next_id: self.seeded(),
            ..Default::default()
        };
        for c in interior.iter() {
            // the cell's place in the whole grid's domain order
            let at = (0..D).fold(0usize, |ordinal, dd| {
                ordinal * self.cells[dd] + tile_lo[dd] + (c[dd] - interior.spaces[dd].lo) as usize
            });
            let m = self.counts[at];
            if m == 0 {
                continue;
            }
            let width: [f64; D] = std::array::from_fn(|a| sim.geom.cell_width(c, a));
            let lo: [f64; D] = if self.mapped {
                sim.geom.stagger_coord(c, [crate::state::Loc::Face; D])
            } else {
                let center = sim.geom.centroid(c);
                std::array::from_fn(|a| center[a] - 0.5 * sim.geom.dx[a])
            };
            let owner = cell_container(c, &interior, layout);
            let cohort = match cell_cohorts {
                Some(labels) => {
                    let linear = usize::try_from(owner.0)
                        .map_err(|_| format!("initial tracer owner {} is not a cell", owner.0))?;
                    *labels
                        .get(linear)
                        .ok_or_else(|| format!("missing cohort for initial cell {linear}"))?
                }
                None => 0,
            };
            for k in 0..m {
                set.x.push(stratified_point(lo, width, k, m));
                set.id.push(self.first_id[at] + k as u64);
                set.cohort.push(cohort);
                set.flags.push(TracerFlags::default());
                set.owner.push(owner);
            }
        }
        set.step_owner = set.owner.clone();
        set.step_flags = set.flags.clone();
        Ok(set)
    }
}
