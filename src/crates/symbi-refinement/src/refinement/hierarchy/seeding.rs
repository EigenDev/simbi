// =============================================================================
// seeding.rs
//
// seed a fine level from a filled parent. save and restore parent ghosts around the
// interpolation.
//
// usage:
//   let count = hierarchy.seed_fine_from_coarse()?;
// =============================================================================

use super::super::transfer::{
    ProlongOrder, bcell_from_bface_region, clip_to_prolongable, prolong_face_field,
    prolong_face_field_densitized, prolong_field,
};
use super::construction::assert_uniform_closure;
use super::{Hierarchy, fine_subgrid_of_level, level_topology};
use symbi_algebra::OrderedNumeric;
use symbi_algebra::{Domain, Space};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::decomp::{HaloTransport, drain_devices, schedule_of_tiles};
use symbi_sim::hydro_ops::scan_c2p_errors;
use symbi_sim::state::FieldStore;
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
    /// seed every fine level's interior from its parent by conservative
    /// prolongation at the hierarchy's `prolong_order` (= interior reconstruction
    /// order + 1, the same order the coarse-fine ghost prolongation uses). the IC
    /// fill for a hierarchy whose coarse level was seeded but whose fine levels are
    /// still empty — a coarse-only IC, e.g., a python-driven `prim_gen`. each
    /// conserved component is prolonged coarse -> fine interior; the fine levels
    /// then refine the solution as they evolve.
    ///
    /// the conserved components are prolonged independently, and a component-wise
    /// high-order prolongation is free to break the admissibility inequality
    /// E >= |m|^2 / (2 rho): near an extremum of the momentum the
    /// non-monotone stencil overshoots `m` while `E` interpolates low, and the
    /// fine cell's internal energy E - |m|^2/(2 rho) goes negative wherever the
    /// kinetic energy density is comparable to the internal — e.g. a velocity
    /// field whose local mach approaches unity on a cold background. each level
    /// is therefore c2p-audited after its fill, and every inadmissible cell is
    /// re-seeded by piecewise-constant injection of its covering parent cell,
    /// which is unconditionally admissible (the children are copies of an
    /// admissible parent) and preserves the coarse-cell integral exactly. the
    /// audit repairs hydro components only; returns the count of re-seeded
    /// cells so callers can assert how often the fallback engaged.
    ///
    /// the seeded state is hydro-complete plus the mhd cell-centered B. the staggered
    /// fine `bface` comes from the mhd refinement path, which supplies the face
    /// prolongation a face field requires.
    pub fn seed_fine_from_coarse(&self) -> symbi_xpu::Result<usize>
    where
        R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
        M: Metric<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
    {
        let mut reseeded = 0usize;
        for ll in 1..self.levels.len() {
            reseeded += self.seed_level_from_parent(ll)?;
        }
        Ok(reseeded)
    }

    /// seed level `ll` from level `ll - 1` and audit it, as [`Self::seed_fine_from_coarse`] does
    /// for every level in turn, the parent's ghosts filled for the seed and restored after it;
    /// returns the count of cells re-seeded by parent injection.
    pub fn seed_level_from_parent(&self, ll: usize) -> symbi_xpu::Result<usize>
    where
        R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
        M: Metric<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
    {
        let saved = self.fill_seed_ghosts(ll - 1);
        let reseeded = self.seed_level_from_filled_parent(ll)?;
        self.restore_seed_ghosts(ll - 1, saved);
        Ok(reseeded)
    }

    /// fill level `level`'s ghost cells with the state its boundary prescribes, for the seed of
    /// the level above it: the primitives recovered, the ghost fill run, the conserved ghosts
    /// converted from the filled primitives beside a physical face and carried across the seam of
    /// a periodic axis. a decomposed driver fills before it exchanges the level's cut halos, so
    /// the exchange carries the cells where a face's ghosts meet a cut. returns the conserved
    /// ghosts the level held, which `restore_seed_ghosts` writes back after the seed
    pub fn fill_seed_ghosts(&self, level: usize) -> SeedGhosts<Sc>
    where
        R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
        M: Metric<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
    {
        let parent = &self.levels[level];
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        let saved = conserved_ghosts(&parent.state);
        parent.kernels.c2p(&parent.state);
        parent.kernels.ghost_fill(&parent.state);
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        parent.state.fill_conserved_ghosts();
        symbi_substrate::regimes::mhd_substrate::wrap_periodic_conserved_ghosts(&parent.state);
        SeedGhosts(saved)
    }

    /// write back the conserved ghosts `fill_seed_ghosts` saved, so a seed changes no stored state
    /// of the parent level
    pub fn restore_seed_ghosts(&self, level: usize, saved: SeedGhosts<Sc>) {
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        restore_conserved_ghosts(&self.levels[level].state, &saved.0);
    }

    /// seed level `ll` by prolongation from level `ll - 1`, whose ghosts `fill_seed_ghosts` filled
    /// and whose cut halos the driver exchanged, and audit it
    pub fn seed_level_from_filled_parent(&self, ll: usize) -> symbi_xpu::Result<usize> {
        let mut reseeded = 0usize;
        {
            let (lo, hi) = self.levels.split_at(ll);
            let coarse = &lo[ll - 1].state;
            let fine = &hi[0].state;
            let region = fine.geom.interior.clone();
            let order = self.prolong_order;
            // the prolong takes a time pair (old, new) and forms (1-alpha)*old +
            // alpha*new. the IC has no second time level, so bind a disjoint zero
            // as `new` (the kernel forbids old/new aliasing) and alpha = 0, which
            // reads `old` only.
            let zero = Field::<Sc, NDIM, Mem>::zeros(&coarse.geom.allocated)?;
            let (cc, fc) = (&coarse.fields.cons, &fine.fields.cons);
            prolong_field(&cc.den, &zero, &fc.den, &region, order, 0.0);
            for k in 0..DOF {
                prolong_field(&cc.mom[k], &zero, &fc.mom[k], &region, order, 0.0);
            }
            if let (Some(cn), Some(fn_nrg)) = (cc.nrg_field(), fc.nrg_field()) {
                prolong_field(cn, &zero, fn_nrg, &region, order, 0.0);
            }
            // the conserved dye rho*chi, prolonged like the mass it rides on, so the fine level
            // starts with the dye its parent holds and restricts it back unchanged
            if let (Some(cchi), Some(fchi)) = (cc.chi_field(), fc.chi_field()) {
                prolong_field(cchi, &zero, fchi, &region, order, 0.0);
            }
            // the isothermal closure's cs^2(x): prolonged over the fine interior and a band of two
            // ghost cells, the band the fine flux, drain, and viscous stencils read across the
            // coarse-fine boundary, clipped to the cells the parent's allocation can supply, then
            // continued into the remaining ghosts. the clip bites where a refined patch runs out to
            // the edge of a decomposed tile; there the continuation equals the prolongation of a
            // uniform cs^2, the globally isothermal closure the tiled drivers admit.
            if let (false, Some(ccs), Some(fcs)) = (
                self.closure_prescribed,
                coarse.fields.cs2.as_ref(),
                fine.fields.cs2.as_ref(),
            ) {
                let mut band = region.clone();
                for ax in 0..NDIM {
                    band = band.extend(ax, -2, 2);
                }
                let clipped = clip_to_prolongable(&band, &coarse.geom.allocated, order)
                    .unwrap_or(region.clone());
                let bit = (0..NDIM).any(|ax| {
                    (clipped.spaces[ax].lo, clipped.spaces[ax].hi)
                        != (band.spaces[ax].lo, band.spaces[ax].hi)
                });
                if bit {
                    assert_uniform_closure(ccs, &coarse.geom.allocated, ll);
                }
                let band = clipped;
                prolong_field(ccs, &zero, fcs, &band, order, 0.0);
                fine.extend_isothermal_cs2_into_ghosts(&band);
            }
            // mhd: the staggered faces by the divergence-free prolongation per normal axis
            // (Balsara), so the fine CT starts at div(B) = 0 and coarse-fine consistent. the
            // cell-centered B is then the interpolation of the seeded faces, the relation the CT
            // corrector maintains on every step, with the total energy shifted by the change in
            // the cell magnetic energy so the prolonged thermal state is kept; the prolonged cell
            // field supplies the magnetic energy that shift starts from. the out-of-plane cell
            // component of a 2.5D grid has no face and keeps its prolonged value.
            if let (Some(cm), Some(fm)) = (coarse.fields.mhd.as_ref(), fine.fields.mhd.as_ref()) {
                for k in 0..DOF {
                    prolong_field(&cm.bcell[k], &zero, &fm.bcell[k], &region, order, 0.0);
                }
                let mut zero_faces: Vec<Field<Sc, NDIM, Mem>> = Vec::with_capacity(NDIM);
                for dd in 0..NDIM {
                    zero_faces.push(Field::<Sc, NDIM, Mem>::zeros(cm.bface[dd].domain())?);
                }
                let metrics = self.face_metric(ll - 1).zip(self.face_metric(ll));
                for dd in 0..NDIM {
                    let face_region = fine.geom.interior.extend(dd, 0, 1);
                    match metrics {
                        Some((parent, child)) => prolong_face_field_densitized(
                            dd,
                            &cm.bface.b[..],
                            &zero_faces[..],
                            parent,
                            child,
                            &fm.bface[dd],
                            &face_region,
                            0.0,
                        ),
                        None => prolong_face_field(
                            dd,
                            &cm.bface.b[..],
                            &zero_faces[..],
                            &fm.bface[dd],
                            &face_region,
                            0.0,
                        ),
                    }
                }
                bcell_from_bface_region(fm, fc.nrg_field(), &region);
                fm.bface_initialized
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }

            // admissibility audit of the freshly filled level. the audit runs
            // inside the level loop so a repaired cell is what the next level
            // prolongs from — every level prolongs from an admissible parent.
            let lvl = &self.levels[ll];
            lvl.kernels.c2p(&lvl.state);
            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
            if scan_c2p_errors(&lvl.state).is_err() {
                let flagged: Vec<[isize; NDIM]> = lvl
                    .state
                    .geom
                    .interior
                    .iter()
                    .filter(|coord| *lvl.state.fields.c2p_error.view().at(*coord) != Sc::ZERO)
                    .collect();
                for coord in &flagged {
                    let cell = Domain::new(std::array::from_fn(|aa| Space {
                        name: lvl.state.geom.interior.spaces[aa].name,
                        lo: coord[aa],
                        hi: coord[aa] + 1,
                    }));
                    prolong_field(&cc.den, &zero, &fc.den, &cell, ProlongOrder::Pcm, 0.0);
                    for kk in 0..DOF {
                        prolong_field(
                            &cc.mom[kk],
                            &zero,
                            &fc.mom[kk],
                            &cell,
                            ProlongOrder::Pcm,
                            0.0,
                        );
                    }
                    if let (Some(cn), Some(fn_nrg)) = (cc.nrg_field(), fc.nrg_field()) {
                        prolong_field(cn, &zero, fn_nrg, &cell, ProlongOrder::Pcm, 0.0);
                    }
                    if let (Some(cchi), Some(fchi)) = (cc.chi_field(), fc.chi_field()) {
                        prolong_field(cchi, &zero, fchi, &cell, ProlongOrder::Pcm, 0.0);
                    }
                }
                reseeded += flagged.len();
                // refresh the primitives and the error field; a cell still
                // inadmissible after parent injection is a defect of the coarse
                // state itself and is left for the caller's c2p gate to report.
                lvl.kernels.c2p(&lvl.state);
                symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
                eprintln!(
                    "seed_fine_from_coarse: level {} re-seeded {} cell(s) by parent \
                     injection (high-order prolongation of independent conserved \
                     components broke E >= |m|^2/2rho)",
                    ll,
                    flagged.len()
                );
            }
        }
        Ok(reseeded)
    }
}

/// the conserved ghost cells of a level saved for the seed of the level above it
pub struct SeedGhosts<Sc = f64>(Vec<Vec<Sc>>);

/// the conserved fields of a store, the dye included
fn conserved_fields<
    const NDIM: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &FieldStore<NDIM, DOF, Mem, Sc>,
) -> Vec<&Field<Sc, NDIM, Mem>> {
    let cons = &store.fields.cons;
    let mut fields: Vec<&Field<Sc, NDIM, Mem>> = vec![&cons.den];
    fields.extend(cons.mom.iter());
    fields.extend(cons.nrg_field());
    fields.extend(cons.chi_field());
    fields
}

/// the values of every conserved ghost cell of a store, field by field in allocation order
fn conserved_ghosts<
    const NDIM: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &FieldStore<NDIM, DOF, Mem, Sc>,
) -> Vec<Vec<Sc>> {
    let interior = &store.geom.interior;
    conserved_fields(store)
        .into_iter()
        .map(|f| {
            let view = f.view();
            store
                .geom
                .allocated
                .iter()
                .filter(|c| !interior.contains(*c))
                .map(|c| *view.at(c))
                .collect()
        })
        .collect()
}

/// write back the conserved ghost cells `conserved_ghosts` read
fn restore_conserved_ghosts<
    const NDIM: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &FieldStore<NDIM, DOF, Mem, Sc>,
    saved: &[Vec<Sc>],
) {
    let interior = &store.geom.interior;
    for (f, values) in conserved_fields(store).into_iter().zip(saved) {
        let mut view = f.view_mut();
        for (c, v) in store
            .geom
            .allocated
            .iter()
            .filter(|c| !interior.contains(*c))
            .zip(values)
        {
            view.set(c, *v);
        }
    }
}

/// seed every tile's refined levels from their parents, decomposition-aware: level by level, the
/// parent level's conserved cut halos are exchanged first, then each tile prolongs.
///
/// a refined patch spanning a cut needs this exchange on top of the per-tile
/// [`Hierarchy::seed_fine_from_coarse`]: the seed prolongs conserved components, its stencil at
/// the coverage edge reads the root's cut ghosts, and this exchange is the sole filler of
/// conserved ghosts -- the evolve loop's exchange moves primitives, on the (correct there)
/// invariant that the flux stages read primitive ghosts alone. seeded per tile, the cut-side fine
/// interior would be prolonged from each tile's standalone boundary fill in place of its
/// neighbor's data, and the decomposed hierarchy would differ from the monolithic one at step
/// zero -- measured 7.2e-3 on a smooth bump centered on the cut, decaying as the flow smooths it,
/// and growing with the prolongation order (a higher-degree interpolant weights the ghost cells
/// more heavily). tile-local patches stay clear of every cut and behave identically either way.
pub fn seed_decomposed_fine_from_coarse<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    T,
    Sc: Scalar + OrderedNumeric,
>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) -> symbi_xpu::Result<usize>
where
    R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, NDIM> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    let depth = tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1);
    let mut reseeded = 0usize;
    for level in 1..depth {
        // the parent level's cut halos, over the tiles carrying it: the conserved fields the seed
        // prolongs, and the primitives, the cell field and the transverse faces the magnetized
        // seed prolongs across the cut
        let parents: Vec<usize> = (0..tiles.len())
            .filter(|&i| tiles[i].levels.len() >= level)
            .collect();
        let Some(grid) = fine_subgrid_of_level(tiles, counts, devices, level - 1) else {
            break;
        };
        debug_assert_eq!(grid.order.len(), parents.len());
        // the parent's ghosts filled before its cut halos cross, so the exchange carries the cells
        // where a face's ghosts meet a cut
        let saved: Vec<(usize, SeedGhosts<Sc>)> = grid
            .order
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                (
                    i,
                    symbi_xpu::with_device(grid.devices[k], || {
                        tiles[i].fill_seed_ghosts(level - 1)
                    }),
                )
            })
            .collect();
        drain_devices::<Mem>(&grid.devices);
        {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, Sc>> = grid
                .order
                .iter()
                .map(|&i| &*tiles[i].levels[level - 1].state)
                .collect();
            let schedule = schedule_of_tiles(
                &states,
                grid.counts,
                &level_topology(tiles, level - 1, &grid.order),
            );
            symbi_sim::decomp::exchange_grid_cons(&states, &schedule, &grid.devices, transport);
            symbi_sim::decomp::exchange_grid(&states, &schedule, &grid.devices, transport);
        }
        for (k, &i) in grid.order.iter().enumerate() {
            if tiles[i].levels.len() > level {
                reseeded += symbi_xpu::with_device(grid.devices[k], || {
                    tiles[i].seed_level_from_filled_parent(level)
                })?;
            }
        }
        for (k, (i, ghosts)) in saved.into_iter().enumerate() {
            symbi_xpu::with_device(grid.devices[k], || {
                tiles[i].restore_seed_ghosts(level - 1, ghosts)
            });
        }
    }
    Ok(reseeded)
}
