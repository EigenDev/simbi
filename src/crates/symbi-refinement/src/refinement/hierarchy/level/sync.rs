// =============================================================================
// sync.rs
//
// synchronize fine substeps with their parent.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    BandSide, ExecutionSpace, Hierarchy, KernelSet, MemorySpace, Metric, RATIO, Regime,
    SLIP_FINE_SUBSTEPS, SlipFailPoint, bcell_from_bface_region, phase_probe, prof,
    restrict_cell_field, restrict_cons, shell_around, slip_failure_fires, uniform_cartesian,
    wb_band_enabled,
};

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

    /// the monolithic finer-level subcycle: ratio substeps of level `level+1`, each prolonged from
    /// this level's time-interpolated prims. the decomposed driver replicates this loop but drives
    /// each fine substep's stages with a fine-level halo exchange between them (the fine patch may
    /// span a tile cut), so this method is the single-tile reference. pure extraction.
    pub(super) fn level_subcycle(&mut self, level: usize, dt: f64) -> bool {
        let fine_dt = dt / RATIO as f64;
        let child_is_finest = level + 2 == self.levels.len();
        for sub in 0..RATIO {
            let alpha = sub as f64 / RATIO as f64;
            self.prolong_cf(level + 1, alpha);
            let f = &self.levels[level + 1];
            prof("ghost_fill", || self.fill_physical_ghosts(level + 1));
            phase_probe::sample("prolong", level + 1, &f.state);
            if self.advance_level(level + 1, fine_dt, alpha) {
                return true;
            }
            if child_is_finest {
                let ordinal = SLIP_FINE_SUBSTEPS.with(|c| {
                    c.set(c.get() + 1);
                    c.get()
                });
                if slip_failure_fires(SlipFailPoint::FineSubstep(ordinal)) {
                    return true;
                }
            }
        }
        false
    }

    /// withhold (or restore) the drain in every level tail: a slip palindrome's H runs without it
    pub(crate) fn set_drain_suppressed(&mut self, on: bool) {
        self.drain_suppressed = on;
    }

    /// whether the finest level carries a magnetic-slip body. the finest level is the sole owner
    /// of every sink coupling on a refined hierarchy (coarser levels hold gravity-only proxies), so
    /// the coupled-step decision reads the owner; on a single grid the finest is the root.
    pub fn finest_has_magnetic_slip(&self) -> bool {
        let fi = self.levels.len() - 1;
        self.levels[fi].kernels.has_magnetic_slip(&self.levels[fi].state)
    }

    /// the transfer-only synchronization of `level + 1` into `level`: the covered coarse cells
    /// become the conservative restriction of their fine children, the covered coarse faces the
    /// area-weighted average of the coincident fine faces (interface faces included), the cell
    /// field over the coverage and its one-cell shell the interpolation of those faces, then the
    /// coarse primitives and ghosts are rebuilt. no flux or EMF reflux is applied and no register is
    /// touched: this is the redundancy update after a split operator that acted on the finest level
    /// alone with its whole support inside the finest patch, where the coarse-fine interface saw
    /// no flux and no edge EMF. the restricted energy carries the fine magnetic energy already, and
    /// the face-to-cell interpolation leaves it alone.
    pub fn sync_fine_to_coarse(&self, level: usize) {
        let (lo, hi) = self.levels.split_at(level + 1);
        let coarse = &lo[level];
        let fine = &hi[0];
        let cov = coarse.coverage.as_ref().expect("a level with a finer child carries its coverage");
        restrict_cons(&fine.state.fields.cons, &coarse.state.fields.cons, cov);
        if let (Some(cmhd), Some(fmhd)) = (coarse.state.fields.mhd.as_ref(), fine.state.fields.mhd.as_ref()) {
            for aa in 0..DOF {
                restrict_cell_field(&fmhd.bcell[aa], &cmhd.bcell[aa], cov);
            }
            self.restrict_faces_into(level);
            let shell = shell_around(cov, &coarse.state.geom.interior);
            bcell_from_bface_region(cmhd, coarse.state.fields.cons.nrg_field(), &shell);
        }
        coarse.kernels.c2p(&coarse.state);
        self.fill_physical_ghosts(level);
    }

    /// synchronize every covered parent region from the finest level down to the root.
    pub fn sync_all_fine_to_coarse(&self) {
        for level in (0..self.levels.len().saturating_sub(1)).rev() {
            self.sync_fine_to_coarse(level);
        }
    }

    /// restrict the finer level into this level's coverage + apply the flux/emf reflux + re-derive
    /// prim (and, if this level has a coarser parent, re-prolong its coarse-fine ghosts). runs after
    /// the finer-level subcycle. the flux/emf registers are tile-local (a coarse cell + the fine
    /// cells at its face are co-located), so the decomposed driver calls this per tile unchanged.
    /// a pure extraction.
    /// the restriction of level `level + 1` into level `level`, its reflux and the recovery of
    /// level `level`'s primitives
    pub fn level_restrict_cells(&mut self, level: usize) {
        let has_finer = level + 1 < self.levels.len();
        let is_mhd = self.levels[level].state.fields.mhd.is_some();
        if has_finer {
        prof("refine_restrict", || {
            let (lo, hi) = self.levels.split_at(level + 1);
            let coarse = &lo[level];
            let fine = &hi[0];
            let cov = coarse.coverage.as_ref().unwrap();
            restrict_cons(&fine.state.fields.cons, &coarse.state.fields.cons, cov);
            // mhd: restrict the staggered B (interface faces included),
            // reflux the outside faces from the edge-EMF mismatch, then
            // re-derive cell B + the magnetic-energy correction over the
            // coverage plus the one-cell shell whose faces just changed.
            if is_mhd {
                let cmhd = coarse.state.fields.mhd.as_ref().unwrap();
                let fmhd = fine.state.fields.mhd.as_ref().unwrap();
                for aa in 0..DOF {
                    restrict_cell_field(&fmhd.bcell[aa], &cmhd.bcell[aa], cov);
                }
                self.restrict_faces_into(level);
                let inv_dx: [f64; NDIM] = std::array::from_fn(|ax| 1.0 / coarse.state.geom.dx[ax]);
                let register = self.emf_registers[level].as_ref().unwrap();
                match self.face_metric(level) {
                    Some(metric) => register.apply_densitized(&cmhd.bface, &inv_dx, metric),
                    None => register.apply(&cmhd.bface, &inv_dx),
                }
                let shell = shell_around(cov, &coarse.state.geom.interior);
                bcell_from_bface_region(cmhd, coarse.state.fields.cons.nrg_field(), &shell);
            }
        });
        }
        if self.has_flux_register(level) {
        prof("refine_reflux_apply", || {
            let l = &self.levels[level];
            if uniform_cartesian(&l.state) {
                self.flux_registers[level].apply_uniform(&l.state.fields.cons, &l.state.geom.dx);
                if let Some(m) = l.state.fields.mhd.as_ref() {
                    if DOF > NDIM {
                        self.flux_registers[level].apply_uniform_oop(&m.bcell, &l.state.geom.dx);
                    }
                }
            } else {
                let geo = l.state.geom.block_geometry_at::<Sc, _>(l.state.physics.metric);
                self.flux_registers[level].apply(&l.state.fields.cons, &geo);
            }
        });
        }
        let l = &self.levels[level];
        prof("c2p", || l.kernels.c2p(&l.state));
    }

    /// the restriction of level `level + 1` into level `level` with its reflux, the seam bands
    /// rewritten, and level `level`'s coarse-fine ghosts and physical fill. a tile holding a seam
    /// band without its uncovered cell leaves it to the driver, which carries the near side's
    /// chains across the cut
    pub fn level_restrict_reflux(&mut self, level: usize, alpha0: f64) {
        self.level_restrict_cells(level);
        if self.rewrites_bands(level) {
            for axis in 0..NDIM {
                for high in [false, true] {
                    if let Some(seam) = self.band_seam(level, axis, high).filter(|s| s.side == BandSide::Near) {
                        self.rewrite_band_seam(level, &seam);
                    }
                }
            }
        }
        self.level_restrict_finish(level, alpha0);
    }

    /// level `level`'s coarse-fine ghosts from its parent at the end of its substep and its
    /// physical fill, after the restriction into it
    pub fn level_restrict_finish(&mut self, level: usize, alpha0: f64) {
        if level > 0 {
            self.prolong_cf(level, alpha0 + 1.0 / RATIO as f64);
        }
        prof("ghost_fill", || self.fill_physical_ghosts(level));
    }

    /// whether level `level` rewrites the seam bands of its finer level after the restriction:
    /// a balanced transfer without a declared target. SYMBI_WB_BAND=0 withholds the band rewrite
    /// so the seam carries the conservative restriction alone; the identical binary then runs the
    /// counterfactual arm of the seam admissibility census, attributing decode abstentions
    /// between the band's anchor rewrite and the turbulent density contrast.
    pub fn rewrites_bands(&self, level: usize) -> bool {
        level + 1 < self.levels.len()
            && self.levels[level].cons_eq.is_none()
            && self.cf_transfer_balanced(level + 1)
            && wb_band_enabled()
    }
}
