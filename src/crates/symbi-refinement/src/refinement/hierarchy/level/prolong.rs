// =============================================================================
// prolong.rs
//
// fill fine boundaries from coarse data.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    ExecutionSpace, Field, Hierarchy, KernelSet, MemorySpace, Metric, ProlongSweepScratch,
    Regime, bface_cf_halo_slabs, cf_ghost_slabs, clip_to_prolongable, index_offsets, prof,
    prolong_face_field, prolong_face_field_densitized, prolong_field, prolong_prims_balanced,
    prolong_prims_swept, prolong_prims_targeted, wb_ghost_enabled,
};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{

    /// whether level `level`'s coarse-fine ghost transfer rides the hydrostatic
    /// equilibrium decomposition: the explicit override when set, otherwise the level's
    /// own kernel set. active only where the decomposition is defined —
    /// a gravitating body supplies the potential and the prim set carries pressure
    /// (gamma-law; asserted at the transfer). the encode/decode are baked kernels,
    /// so host and device hierarchies take the same path.
    pub(in super::super) fn cf_transfer_balanced(&self, level: usize) -> bool {
        // SYMBI_WB_GHOST=0 withholds the balanced ghost transfer alone: the seam
        // ghosts take the plain prolongation while the in-level balanced flux,
        // the balanced body source, and the restriction band keep their own
        // switches. the ghost decode anchors on the fine interior, so a run
        // with the switch off carries seam boundary data built from the coarse
        // level only, which is the single-variable arm for attributing a seam
        // failure to that anchoring.
        if !wb_ghost_enabled() {
            return false;
        }
        let want = self
            .balance_aware_transfer
            .unwrap_or_else(|| self.levels[level].kernels.hydrostatic_balance());
        if !want {
            return false;
        }
        let fine = &self.levels[level];
        let has_gravity = fine
            .state
            .immersed
            .as_ref()
            .is_some_and(|im| (0..im.bodies.len()).any(|b| im.bodies.get(b).has_gravity()));
        has_gravity && fine.state.fields.prim.pre_field().is_some()
    }

    /// the physical ghost fill of level `ll`. a refined level also takes the cells where a periodic
    /// axis meets a coarse-fine side, which the fill's periodic pass leaves to the side it skips:
    /// they copy from the prolonged coarse-fine ghost rows across the seam
    pub fn fill_physical_ghosts(&self, ll: usize) {
        let l = &self.levels[ll];
        l.kernels.ghost_fill(&l.state);
        if ll > 0 {
            symbi_substrate::regimes::mhd_substrate::wrap_periodic_corner_ghosts(&l.state);
        }
    }

    /// fill level `level`'s coarse-fine prim ghosts from its parent's
    /// time-interpolated prims: `(1 - alpha)*prim_old + alpha*prim_new`. pub so the decomposed
    /// driver can drive the fine subcycle (prolong -> fine ghost -> fine stages with exchange).
    pub fn prolong_cf(&self, level: usize, alpha: f64) {
        let parent = &self.levels[level - 1];
        let fine = &self.levels[level];
        let prim_old = parent
            .prim_old
            .as_ref()
            .expect("the parent of a fine level carries prim_old");
        let prim_lerp = parent
            .prim_lerp
            .as_ref()
            .expect("the parent of a fine level carries prim_lerp");
        // a level reading a gathered prim stencil prolongs from the stencil's two time levels over
        // the stencil's cells; the tile's prime runs before the driver gathers it, and the driver's
        // stencil prime prolongs the level afterwards
        let stencil = match fine.prim_stencil.as_ref() {
            Some(stencil) if stencil.is_filled() => Some(stencil),
            Some(_) if self.priming => return,
            Some(_) => panic!("level {level}'s parent prim stencil is read before the driver gathered both time levels"),
            None => None,
        };
        let (old, new, lerp, feeds) = match stencil {
            Some(st) => {
                assert!(
                    parent.prim_eq.is_none(),
                    "level {level}: the gathered prim stencil carries the plain and the balanced prolongation; \
                     a declared target reads its parent past the root halo"
                );
                (&st.old, &st.new, &st.lerp, &st.domain)
            }
            None => (prim_old, &parent.state.fields.prim, prim_lerp, &parent.state.geom.allocated),
        };
        // a slab is clipped to the fine cells the parent can actually feed: a patch that
        // runs out to the edge of a decomposed tile has ghost cells whose prolongation
        // stencil reaches past the parent's own cells, and the fine halo exchange carries
        // those from the neighbor tile's fine interior.
        let slabs: Vec<_> = cf_ghost_slabs(
            &fine.state.geom.allocated,
            &fine.state.geom.interior,
            &fine.state.boundaries,
        )
        .iter()
        .filter_map(|slab| clip_to_prolongable(slab, feeds, self.prolong_order))
        .collect();
        let sweep_scratch = fine.prolong_sweep.get_or_init(|| {
            let has_pre = fine.state.fields.prim.pre_field().is_some();
            slabs
                .iter()
                .map(|s| ProlongSweepScratch::for_slab(s, self.prolong_order, has_pre))
                .collect()
        });
        let target = parent.prim_eq.as_ref().zip(fine.prim_eq.as_ref());
        let balanced = self.cf_transfer_balanced(level);
        for (slab, scratch) in slabs.iter().zip(sweep_scratch) {
            if let Some((coarse_target, fine_target)) = target {
                prolong_prims_targeted(
                    scratch,
                    prim_lerp,
                    prim_old,
                    &parent.state.fields.prim,
                    coarse_target,
                    fine_target,
                    &fine.state.fields.prim,
                    slab,
                    self.prolong_order,
                    alpha,
                );
            } else if balanced {
                // the equilibrium decomposition: encode the lerped coarse slab's
                // pressure as its departure from the mechanical equilibrium chained
                // out of the interior, prolong the departures with the unchanged
                // kernels, rebuild each fine ghost's pressure on the fine chain from
                // its nearest interior cell. baked kernel pair in the parent's lerp
                // scratch, with the slab's sweep intermediates carrying the departures.
                prolong_prims_balanced(
                    scratch,
                    old,
                    new,
                    lerp,
                    &fine.state.fields.prim,
                    slab,
                    fine.patch_interior.as_ref().unwrap_or(&fine.state.geom.interior),
                    self.prolong_order,
                    alpha,
                    &parent.state.geom.x_lo,
                    &parent.state.geom.dx,
                    &index_offsets(&parent.state.geom),
                    &fine.state.geom.x_lo,
                    &fine.state.geom.dx,
                    &index_offsets(&fine.state.geom),
                    &parent.state.immersed.as_ref().unwrap().bodies,
                    &fine.state.immersed.as_ref().unwrap().bodies,
                );
            } else {
                prolong_prims_swept(scratch, lerp, old, new, &fine.state.fields.prim, slab, self.prolong_order, alpha);
            }
            // the dye rides the same time-interpolated prolongation as the rest of the primitive
            // state. it sits outside the swept pass because that pass carries a positional
            // component count (rho, DOF velocities, optional pressure) sized by its scratch.
            if let (Some(chi_old), Some(pchi), Some(fchi)) =
                (old.chi_field(), new.chi_field(), fine.state.fields.prim.chi_field())
            {
                prolong_field(chi_old, pchi, fchi, slab, self.prolong_order, alpha);
            }
            // mhd: the cell-centered B ghosts feed the fine reconstruction +
            // the boundary-edge UCT emf. the fine CT evolves its own owned
            // bface, and CT preserves divB for whatever emf values it is
            // handed, so those faces stand on their own.
            if let (Some(fmhd), Some(bcell_old)) =
                (fine.state.fields.mhd.as_ref(), parent.bcell_old.as_ref())
            {
                let pmhd = parent.state.fields.mhd.as_ref().unwrap();
                for aa in 0..DOF {
                    prof("refine_prolong_face", || {
                        prolong_field(
                            &bcell_old[aa],
                            &pmhd.bcell[aa],
                            &fmhd.bcell[aa],
                            slab,
                            self.prolong_order,
                            alpha,
                        )
                    });
                }
            }
        }
        // the bface transverse halo at coarse-fine sides: the scalar ghost
        // fill skips CF faces, so the transversely-extended flux sweep would
        // read stale normal-B there — prolong it from the coarse face lattice
        // (divB and conservation are indifferent to these values; this is the
        // fine boundary-edge EMF quality).
        if let (Some(fmhd), Some(bface_old)) =
            (fine.state.fields.mhd.as_ref(), parent.bface_old.as_ref())
        {
            let pmhd = parent.state.fields.mhd.as_ref().unwrap();
            // the sides on a cut the patch continues across take their face halo from the
            // fine level's own exchange: the prolongation's cross slopes would read parent
            // faces beyond the parent's own cut, which its face lattice never holds
            let prolonged = Self::prolonged_face_boundaries(fine);
            // the parent faces come from the gathered stencil when the fine level reads one:
            // it holds the faces past the tile's lattice at both time levels. during `prime` the
            // stencil is ungathered and the halo is left to the first substep's prolongation
            let (old, new): (&[Field<f64, NDIM, Mem>], &[Field<f64, NDIM, Mem>]) = match fine.face_stencil.as_ref() {
                Some(stencil) if stencil.filled.get() => (&stencil.old[..], &stencil.new[..]),
                Some(_) if self.priming => return,
                Some(_) => panic!("the parent face stencil is read before the root stages gathered it"),
                None => (&bface_old[..], &pmhd.bface.b[..]),
            };
            // the densitized prolongation stages the parent flux over the faces it reads: the parent's
            // own face lattice, or a gathered stencil's boxes past a tile's lattice with their own metric
            let parent_metric = if fine.face_stencil.is_some() { self.stencil_face_metric(level) } else { self.face_metric(level - 1) };
            let metrics = parent_metric.zip(self.face_metric(level));
            for dd in 0..NDIM {
                for slab in bface_cf_halo_slabs(&fine.state.geom.interior, &prolonged, dd) {
                    prof("refine_prolong_face", || match metrics {
                        Some((parent_metric, fine_metric)) => {
                            prolong_face_field_densitized(dd, old, new, parent_metric, fine_metric, &fmhd.bface[dd], &slab, alpha)
                        }
                        None => prolong_face_field(dd, old, new, &fmhd.bface[dd], &slab, alpha),
                    });
                }
            }
        }
    }
}
