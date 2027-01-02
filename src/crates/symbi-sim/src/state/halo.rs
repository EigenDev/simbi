// =============================================================================
// halo.rs
//
// prepare conserved ghost cells and temporarily withhold unrecovered
// covered cells for checkpoint output. restore saved values after the write.
//
// usage:
//   let saved = sim.prepare_checkpoint_halo();
//   sim.restore_checkpoint_halo(&saved);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

use super::{BoundaryType, FieldStore, Physics, SimStateGeneric};

impl<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<D, DOF, Mem, Sc>
{
    /// the conserved fields a halo carries, in a fixed order
    fn halo_conserved_fields(&self) -> Vec<&Field<Sc, D, Mem>> {
        let cons = &self.fields.cons;
        let mut fields: Vec<&Field<Sc, D, Mem>> = vec![&cons.den];
        fields.extend(cons.mom.iter());
        fields.extend(cons.nrg_field());
        fields.extend(cons.chi_field());
        fields
    }

    /// the conserved halo a checkpoint publishes: every ghost cell takes the conserved state of
    /// the primitives the boundary and exchange machinery filled there, the conserved dye following
    /// as density times concentration. no stage reads the conserved halo, so its contents
    /// otherwise depend on the driver (zero on a single grid's periodic seam, the prime's exchange
    /// on tiles). returns the halo it replaced, which `restore_checkpoint_halo` writes back after
    /// the checkpoint so the run continues independent of when it checkpoints. the interior and the
    /// stored primitives are untouched
    pub fn prepare_checkpoint_halo_with<R, M, E>(&self, physics: &Physics<R, M, E>) -> Vec<Vec<Sc>>
    where
        R: Regime<Sc, D> + Regime<Sc, DOF>,
        M: Metric<Sc, D> + Metric<Sc, DOF>,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
        <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
        Mem: MemorySpace,
    {
        let interior = &self.geom.interior;
        let ghost = |c: &[isize; D]| !interior.contains(*c);
        let saved: Vec<Vec<Sc>> = self
            .halo_conserved_fields()
            .iter()
            .map(|f| {
                let view = f.view();
                self.geom
                    .allocated
                    .iter()
                    .filter(ghost)
                    .map(|c| *view.at(c))
                    .collect()
            })
            .collect();
        let cons = &self.fields.cons;
        for c in self.geom.allocated.iter().filter(ghost) {
            self.seed_cell_with(physics, c, &self.prim_at_as::<R>(c));
            if let (Some(cons_chi), Some(prim_chi)) =
                (cons.chi_field(), self.fields.prim.chi.as_ref())
            {
                let den = *cons.den.view().at(c);
                cons_chi.view_mut().set(c, den * *prim_chi.view().at(c));
            }
        }
        saved
    }

    /// write back the conserved halo `prepare_checkpoint_halo_with` replaced
    pub fn restore_checkpoint_halo(&self, saved: &[Vec<Sc>])
    where
        Mem: MemorySpace,
    {
        let interior = &self.geom.interior;
        for (f, values) in self.halo_conserved_fields().into_iter().zip(saved) {
            let mut view = f.view_mut();
            for (c, v) in self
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

    /// the primitive fields of every excluded covered cell (`CompositeOwnership::decision_excluded`)
    /// whose conserved state has no admissible recovery, set to NaN for a checkpoint: such a cell
    /// holds the restriction of its children, no operator of the evolved cells reads it, and its
    /// recovered values carry no physical meaning. the conserved state is kept. returns the
    /// replaced values, which `restore_withheld_primitives` writes back
    pub fn withhold_unrecovered_primitives(&self) -> Vec<([isize; D], Vec<Sc>)>
    where
        Mem: MemorySpace,
    {
        let Some(core) = self.composite_ownership.decision_excluded.as_ref() else {
            return Vec::new();
        };
        let prim = &self.fields.prim;
        let fields: Vec<&Field<Sc, D, Mem>> = std::iter::once(&prim.rho)
            .chain(prim.vel.iter())
            .chain(prim.pre.as_ref())
            .collect();
        let status = self.fields.c2p_error.view();
        let mut saved = Vec::new();
        for c in core.iter() {
            if status.at(c).to_f64() == 0.0 {
                continue;
            }
            saved.push((c, fields.iter().map(|f| *f.view().at(c)).collect()));
            for f in &fields {
                f.view_mut().set(c, Sc::from_f64(f64::NAN));
            }
        }
        saved
    }

    /// whether an excluded covered cell (`CompositeOwnership::decision_excluded`) holds a conserved
    /// state without an admissible recovery, the cells a checkpoint publishes with NaN primitives
    pub fn has_unrecovered_excluded(&self) -> bool
    where
        Mem: MemorySpace,
    {
        let Some(core) = self.composite_ownership.decision_excluded.as_ref() else {
            return false;
        };
        let status = self.fields.c2p_error.view();
        core.iter().any(|c| status.at(c).to_f64() != 0.0)
    }

    /// write back the primitives `withhold_unrecovered_primitives` replaced
    pub fn restore_withheld_primitives(&self, saved: &[([isize; D], Vec<Sc>)])
    where
        Mem: MemorySpace,
    {
        let prim = &self.fields.prim;
        let fields: Vec<&Field<Sc, D, Mem>> = std::iter::once(&prim.rho)
            .chain(prim.vel.iter())
            .chain(prim.pre.as_ref())
            .collect();
        for (c, values) in saved {
            for (f, v) in fields.iter().zip(values) {
                f.view_mut().set(*c, *v);
            }
        }
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: Scalar + OrderedNumeric>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
{
    /// the conserved halo a checkpoint publishes (`FieldStore::prepare_checkpoint_halo_with`
    /// under this state's physics); returns the halo it replaced
    pub fn prepare_checkpoint_halo(&self) -> Vec<Vec<Sc>>
    where
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
        Mem: MemorySpace,
    {
        self.store.prepare_checkpoint_halo_with(&self.physics)
    }

    /// write back the conserved halo `prepare_checkpoint_halo` replaced
    pub fn restore_checkpoint_halo(&self, saved: &[Vec<Sc>])
    where
        Mem: MemorySpace,
    {
        self.store.restore_checkpoint_halo(saved);
    }
    /// the conserved state of the ghost cells beside every physical face but a periodic one
    /// (outflow, reflecting, polar, driven and gradient walls), before a finer level's seed
    /// prolongs across them: each ghost cell converts the primitive its ghost fill wrote there,
    /// the conserved dye following as density times concentration. coarse-fine faces keep what
    /// their exchange or prolongation supplies, and a periodic seam carries its conserved cells
    /// across separately. the caller recovers the interior primitives and runs the ghost fill
    /// first
    pub fn fill_conserved_ghosts(&self)
    where
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
        Mem: MemorySpace,
    {
        let interior = &self.geom.interior;
        let allocated = &self.geom.allocated;
        let face_of = |ax: usize, side: usize| {
            if side == 0 {
                self.boundaries.lo(ax)
            } else {
                self.boundaries.hi(ax)
            }
        };
        for ax in 0..D {
            for side in 0..2 {
                let bc = face_of(ax, side);
                if matches!(bc, BoundaryType::Periodic | BoundaryType::CoarseFine) {
                    continue;
                }
                let (lo, hi) = if side == 0 {
                    (allocated.spaces[ax].lo, interior.spaces[ax].lo)
                } else {
                    (interior.spaces[ax].hi, allocated.spaces[ax].hi)
                };
                for c in allocated.slab(ax, (lo, hi)).iter() {
                    self.seed_cell(c, &self.prim_at(c));
                    if let (Some(cons_chi), Some(prim_chi)) =
                        (self.fields.cons.chi_field(), self.fields.prim.chi.as_ref())
                    {
                        let den = *self.fields.cons.den.view().at(c);
                        cons_chi.view_mut().set(c, den * *prim_chi.view().at(c));
                    }
                }
            }
        }
    }
}
