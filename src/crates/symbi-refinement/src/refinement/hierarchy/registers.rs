// =============================================================================
// registers.rs
//
// accumulate and apply flux corrections across a coarse-fine interface. recover the
// corrected cells before the next stage.
//
// usage:
//   hierarchy.reflux_received();
// =============================================================================

use super::super::coverage::shell_around;
use super::super::emf_register::EmfRegister;
use super::super::flux_register::FluxRegister;
use super::super::transfer::{bcell_from_bface_region, copy_field_region};
use super::Hierarchy;
use super::construction::uniform_cartesian;
use symbi_algebra::Domain;
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::driver::prof;
use symbi_sim::state::ConsFieldsGeneric;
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
    /// a single level with receiving register faces: this tile holds the coarse cells a
    /// neighbor's fine faces correct. `slabs` names each face by `(ax, side)` of the patch it
    /// bounds and its slab in this tile's index space
    pub fn with_receiving_register(
        mut self,
        patch: &Domain<NDIM>,
        faces: [[bool; 2]; NDIM],
    ) -> symbi_xpu::Result<Self> {
        assert_eq!(
            self.levels.len(),
            1,
            "a receiving register lives on a tile without a fine level"
        );
        assert!(self.flux_registers.is_empty());
        let state = &self.levels[0].state;
        let cons = &state.fields.cons;
        let n_oop = if state.fields.mhd.is_some() {
            DOF - NDIM
        } else {
            0
        };
        self.flux_registers.push(FluxRegister::receiving_on(
            patch,
            faces,
            cons.has_energy(),
            cons.chi_field().is_some(),
            n_oop,
        )?);
        self.emf_registers.push(if state.fields.mhd.is_some() {
            Some(EmfRegister::receiving(patch, faces)?)
        } else {
            None
        });
        Ok(self)
    }

    /// a tile holding levels `0..=level` beside a neighbor's level-`level + 1` patch, whose face
    /// lies on a cut of level `level`: this tile holds the level-`level` cells that face's fine
    /// units correct. `patch` is the finer patch in this tile's level-`level` index space; a gas
    /// level alone (a magnetized face on a nested cut carries no EMF transport)
    pub fn with_receiving_register_at(
        mut self,
        level: usize,
        patch: &Domain<NDIM>,
        faces: [[bool; 2]; NDIM],
    ) -> symbi_xpu::Result<Self> {
        if level == 0 {
            return self.with_receiving_register(patch, faces);
        }
        assert_eq!(
            self.levels.len(),
            level + 1,
            "a receiving register at level {level} lives on a tile holding no finer level"
        );
        assert_eq!(
            self.flux_registers.len(),
            level,
            "the receiving register follows the registers of every coarser interface"
        );
        let state = &self.levels[level].state;
        assert!(
            state.fields.mhd.is_none(),
            "level {level}: a magnetized face on a nested cut carries no EMF transport"
        );
        let cons = &state.fields.cons;
        self.flux_registers.push(FluxRegister::receiving_on(
            patch,
            faces,
            cons.has_energy(),
            cons.chi_field().is_some(),
            0,
        )?);
        self.emf_registers.push(None);
        Ok(self)
    }

    /// apply the received register units of level `level >= 1` of a tile beside a neighbor's
    /// nested patch, then recover the level as the single hierarchy's restriction recovers it
    pub fn reflux_received_at(&self, level: usize) {
        assert!(
            level >= 1,
            "the root's received units apply through reflux_received"
        );
        assert_eq!(
            self.levels.len(),
            level + 1,
            "a tile beside a neighbor's nested patch holds no finer level"
        );
        let l = &self.levels[level];
        let reg = &self.flux_registers[level];
        if uniform_cartesian(&l.state) {
            reg.apply_uniform(&l.state.fields.cons, &l.state.geom.dx);
        } else {
            let geo = l
                .state
                .geom
                .block_geometry_at::<Sc, _>(l.state.physics.metric);
            reg.apply(&l.state.fields.cons, &geo);
        }
        self.recover_level(level);
    }

    /// apply the received register units of a tile beside a neighbor's patch in the single
    /// hierarchy's order: the EMF register to the outside faces this tile holds, cell B and
    /// the magnetic energy over the shell those faces bound, then the flux register to the
    /// gas and to the out-of-plane cell field
    pub fn reflux_received(&self) {
        assert_eq!(
            self.levels.len(),
            1,
            "a tile beside a neighbor's patch holds no fine level"
        );
        let l = &self.levels[0];
        if let Some(Some(reg)) = self.emf_registers.first() {
            let mhd = l
                .state
                .fields
                .mhd
                .as_ref()
                .expect("an emf register lives on a magnetized level");
            let inv_dx: [f64; NDIM] = std::array::from_fn(|ax| 1.0 / l.state.geom.dx[ax]);
            match self.face_metric(0) {
                Some(metric) => reg.apply_densitized(&mhd.bface, &inv_dx, metric),
                None => reg.apply(&mhd.bface, &inv_dx),
            }
            if reg.has_receiving() {
                self.reconcile_shell();
            }
        }
        if let Some(reg) = self.flux_registers.first() {
            if uniform_cartesian(&l.state) {
                reg.apply_uniform(&l.state.fields.cons, &l.state.geom.dx);
                if let Some(m) = l.state.fields.mhd.as_ref() {
                    if DOF > NDIM {
                        reg.apply_uniform_oop(&m.bcell, &l.state.geom.dx);
                    }
                }
            } else {
                let geo = l
                    .state
                    .geom
                    .block_geometry_at::<Sc, _>(l.state.physics.metric);
                reg.apply(&l.state.fields.cons, &geo);
            }
        }
    }

    /// cell B and the magnetic energy over this tile's part of the shell around the patch
    fn reconcile_shell(&self) {
        let l = &self.levels[0];
        let (Some(Some(reg)), Some(mhd)) =
            (self.emf_registers.first(), l.state.fields.mhd.as_ref())
        else {
            return;
        };
        let shell = shell_around(reg.coverage(), &l.state.geom.interior);
        if shell.spaces.iter().all(|s| s.hi > s.lo) {
            bcell_from_bface_region(mhd, l.state.fields.cons.nrg_field(), &shell);
        }
    }

    /// recover the cells of a tile beside a neighbor's patch once every face around them is
    /// final: a tile that received no EMF unit takes cell B and the magnetic energy over its
    /// part of the shell here, from the corrected faces the neighbors sent it, then the
    /// primitives and the physical ghosts
    pub fn recover_beside_patch(&self) {
        assert_eq!(
            self.levels.len(),
            1,
            "a tile beside a neighbor's patch holds no fine level"
        );
        if !self
            .emf_registers
            .first()
            .and_then(Option::as_ref)
            .is_some_and(|r| r.has_receiving())
        {
            self.reconcile_shell();
        }
        self.recover_level(0);
    }

    /// the recovery that closes a level's restriction on the single hierarchy, on a tile holding
    /// that level and none finer: the primitives from the conserved state over the whole level,
    /// then the physical ghosts. a post-step operator writing primitives directly (the excision
    /// floor) publishes their recovered values, as every tile holding part of the finer patch does
    pub fn recover_level(&self, level: usize) {
        assert_eq!(
            self.levels.len(),
            level + 1,
            "a tile holding a finer level recovers through its restriction"
        );
        let l = &self.levels[level];
        prof("c2p", || l.kernels.c2p(&l.state));
        prof("ghost_fill", || self.fill_physical_ghosts(level));
    }

    /// discard every pending register unit of a rejected attempt: the contributing faces and
    /// slabs accumulated after their last send, and the landed units in the inboxes
    pub fn clear_pending_contributions(&self) {
        for reg in &self.flux_registers {
            reg.zero_contributions();
            reg.clear_inboxes();
        }
        for reg in self.emf_registers.iter().flatten() {
            reg.zero_contributions();
            reg.clear_inboxes();
        }
    }

    /// whether level `level` carries a flux register on its interface with a finer level,
    /// held here or on a neighbor tile
    pub fn has_flux_register(&self, level: usize) -> bool {
        level < self.flux_registers.len()
    }

    /// whether a register of this hierarchy sends or receives a unit across a cut
    pub fn transports_registers(&self) -> bool {
        self.flux_registers
            .iter()
            .any(|r| r.has_contributing() || r.has_receiving())
            || self
                .emf_registers
                .iter()
                .flatten()
                .any(|r| r.has_contributing() || r.has_receiving())
    }
}

/// restore the hydrodynamic conserved state over an inactive composite-grid region.
pub(super) fn restore_cons_region<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    src: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
) {
    copy_field_region(&src.den, &dst.den, region);
    for dd in 0..DOF {
        copy_field_region(&src.mom[dd], &dst.mom[dd], region);
    }
    if let (Some(sn), Some(dn)) = (src.nrg_field(), dst.nrg_field()) {
        copy_field_region(sn, dn, region);
    }
    if let (Some(sc), Some(dc)) = (src.chi_field(), dst.chi_field()) {
        copy_field_region(sc, dc, region);
    }
}
