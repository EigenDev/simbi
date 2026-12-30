// =============================================================================
// allocation.rs
//
// allocate a partition from the grid bounds, physics, and device. build
// its fields, stage workspace, and optional rollback and scalar storage.
//
// usage:
//   let sim = builder.allocate()?;
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric, Space};
use symbi_carrier::Scalar;
use symbi_geometry::{Metric, MotionState};
use symbi_grid::Field;
use symbi_grid::centering::Cell;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, Executor, MemorySpace, MemoryStorage};

use super::{
    BcellFields, BfaceFields, Boundaries, CompositeOwnership, ConsFieldsGeneric, Context,
    FieldStore, MhdStaggeredFields, MhdStepSnapshot, PartitionFieldsGeneric, PartitionGeometry,
    Physics, PrimFieldsGeneric, RkWorkspaceGeneric, SimStateGeneric, Timestepping,
    array_field_zeros, axis_name, default_grid_axes,
};

/// allocate one conserved flux field group per grid axis.
fn array_cons_zeros_with_energy<
    const D: usize,
    const DOF: usize,
    M: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
>(
    domain: &Domain<D>,
    has_energy: bool,
) -> symbi_xpu::Result<[ConsFieldsGeneric<D, DOF, M, Sc>; D]> {
    let mut fields = Vec::with_capacity(D);
    for _ in 0..D {
        fields.push(ConsFieldsGeneric::zeros_with_energy(domain, has_energy)?);
    }
    Ok(fields.try_into().unwrap_or_else(|_| unreachable!()))
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// allocate a partition with a zero-based interior.
    pub(crate) fn new(
        regime: R,
        eos: E,
        metric: M,
        n_cells: [usize; D],
        x_lo: [f64; D],
        dx: [f64; D],
        ng: usize,
        boundaries: Boundaries<D>,
        cfl: f64,
        timestepping: Timestepping,
        device_id: i64,
    ) -> symbi_xpu::Result<Self>
    where
        Mem: MemorySpace,
    {
        Self::new_at(
            regime,
            eos,
            metric,
            [0; D],
            n_cells,
            x_lo,
            dx,
            ng,
            boundaries,
            cfl,
            timestepping,
            device_id,
        )
    }

    /// construct a simulation whose interior starts at an arbitrary absolute index
    /// `interior_lo` (amr levels share one global index space: a fine level covering
    /// coarse cells [cov_lo, cov_hi) lives at [r*cov_lo, r*cov_hi)). `x_lo` stays the
    /// global physical origin — the coordinate of index 0 — so `geom.centroid` is
    /// correct on every level with the same formula.
    /// the AMR hierarchy builds fine levels at absolute indices. [`super::SimBuilder`]
    /// uses `interior_lo = [0; D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_at(
        regime: R,
        eos: E,
        metric: M,
        interior_lo: [isize; D],
        n_cells: [usize; D],
        x_lo: [f64; D],
        dx: [f64; D],
        ng: usize,
        boundaries: Boundaries<D>,
        cfl: f64,
        timestepping: Timestepping,
        device_id: i64,
    ) -> symbi_xpu::Result<Self>
    where
        Mem: MemorySpace,
    {
        timestepping.validate_storage::<Mem>(R::SPEC, super::CtGrid::of::<D, Sc, Mem>(&metric, &eos)).map_err(|err| symbi_xpu::XpuError {
            operation: "configure time integration",
            code: -1,
            detail: err.to_string(),
        })?;
        let ng_i = ng as isize;
        let allocated = Domain::new(std::array::from_fn(|ax| Space {
            name: axis_name(ax),
            lo: interior_lo[ax] - ng_i,
            hi: interior_lo[ax] + n_cells[ax] as isize + ng_i,
        }));
        let interior = allocated.contract(ng_i);

        let geom = PartitionGeometry {
            dx,
            x_lo,
            index_offset: [0; D],
            allocated: allocated.clone(),
            interior,
            ng,
            coords: metric.geometry(),
            spacetime: metric.spacetime(),
            spacetime_scalars: metric
                .spacetime_scalars()
                .into_iter()
                .map(|(n, v)| (n.to_string(), v.to_f64()))
                .collect(),
            axes: default_grid_axes::<D>(metric.geometry()),
            plane_declared: false,
            maps: None,
            whole_span: None,
        };
        let has_energy = regime.has_energy();

        // the isothermal closure's per-cell sound speed squared, uniform at the EOS's value; the
        // kernels compute with the square root of this field where they need the speed itself, and
        // the square root of a squared value is that value exactly, so a globally isothermal run
        // computes with its constant to the bit.
        let cs2 = if has_energy {
            None
        } else {
            let cs = eos.sound_speed(
                symbi_hydro::quantity::Density(Sc::ONE),
                symbi_hydro::quantity::Pressure(Sc::ONE),
            );
            let field = Field::<Sc, D, Mem>::zeros(&allocated)?;
            let cs_sq = cs * cs;
            for coord in allocated.iter() {
                field.set(coord, cs_sq);
            }
            Some(field)
        };

        // allocate MHD fields if the regime has magnetic fields. every magnetized regime can
        // reject a step: its first-order correction replays an attempt that leaves a cell outside
        // the admissible set, so it carries the step-entry rollback snapshot. the source-replay
        // tier's mask exists on a curved background with an energy equation alone.
        let mhd = if regime.is_mhd() {
            let source_replay =
                has_energy && geom.spacetime != symbi_geometry::Spacetime::Minkowski;
            let mut fields = MhdStaggeredFields::zeros(&allocated, &geom.interior, true, source_replay)?;
            if timestepping.requires_poynting(R::SPEC) {
                fields.alloc_poynting(&allocated)?;
            }
            Some(fields)
        } else {
            None
        };

        // adiabatic runs store pressure. isothermal kernels use the pressure
        // computed from density and the prescribed sound speed on both CPU and GPU.
        let alloc_pre = has_energy;

        let fields = PartitionFieldsGeneric {
            cons: ConsFieldsGeneric::zeros_with_energy(&allocated, has_energy)?,
            prim: PrimFieldsGeneric::zeros_with_pressure(&allocated, alloc_pre)?,
            flux: array_cons_zeros_with_energy(&allocated, has_energy)?,
            c2p_error: Field::zeros(&allocated)?,
            mhd,
            source: None,
            cs2,
        };

        let workspace = RkWorkspaceGeneric {
            u_n: ConsFieldsGeneric::zeros_with_energy(&allocated, has_energy)?,
            prim_n: PrimFieldsGeneric::zeros_with_pressure(&allocated, alloc_pre)?,
            u_stage: ConsFieldsGeneric::zeros_with_energy(&allocated, has_energy)?,
            stage_input_is_un: std::sync::atomic::AtomicBool::new(false),
            elide_stage_snapshot: std::sync::atomic::AtomicBool::new(true),
            fofc_cut_trouble: std::sync::atomic::AtomicBool::new(false),
            flux_reads_stage_faces: std::sync::atomic::AtomicBool::new(false),
            fofc_marked: std::sync::atomic::AtomicBool::new(false),
            edge_fields_produced: std::sync::atomic::AtomicU64::new(0),
            flux_ho: array_cons_zeros_with_energy(&allocated, has_energy)?,
            fofc_flag: Field::zeros(&allocated)?,
            freeze_applied: Field::zeros(&allocated)?,
            fofc_evidence: Field::zeros(&allocated)?,
            fofc_inadmissible: Field::zeros(&allocated)?,
            rejection_evidence: std::sync::Mutex::new(Vec::new()),
            unrecoverable_once: std::sync::Mutex::new(Vec::new()),
            troubled_once: std::sync::Mutex::new(None),
            inadmissible_once: std::sync::Mutex::new(None),
            body_scratch: std::sync::OnceLock::new(),
            ledger_scratch: std::sync::OnceLock::new(),
            #[cfg(debug_assertions)]
            stage_writes: std::sync::Mutex::new(None),
            census_scratch: std::sync::OnceLock::new(),
        };

        let exec = Executor::<S>::new(device_id)?;

        Ok(Self {
            store: FieldStore {
                fields,
                workspace,
                geom,
                boundaries,
                composite_ownership: CompositeOwnership::default(),
                retry_exclusion: crate::substrate_seam::RetryExclusion::None,
                retry_guard: crate::retry_guard::RetryGuard::default(),
                severe_streak: 0,
                retry_guard_recorded: None,
                primitives_loaded: false,
                // seeding writes the conserved state; the primitives stay meaningless
                // until the recovery has run.
                primitives_recovered: std::sync::atomic::AtomicBool::new(false),
                primitive_halo_current: std::sync::atomic::AtomicBool::new(false),
                stage_input_captured: std::sync::atomic::AtomicBool::new(false),
                censuses: Vec::new(),
                time: 0.0,
                dt: 0.0,
                state_clock: std::sync::atomic::AtomicU64::new(f64::NAN.to_bits()),
                max_dt: 0.0,
                iteration: 0,
                cfl,
                timestepping,
                motion: MotionState::static_mesh(),
                motion_at_step_entry: MotionState::static_mesh(),
                motion_law: None,
                immersed: None,
                tracers: None,
                continuous_tracers: None,
                ito_coefficients: None,
                ito_transport: None,
            },
            physics: Physics {
                regime,
                metric,
                eos,
            },
            ctx: Context { exec },
        })
    }

    /// allocate the step-entry rollback snapshot of a magnetized state: the conserved gas,
    /// cell B and face B a rejected step restores. every magnetized store allocates it with its
    /// fields, since its first-order correction can reject an attempt; this keeps the call an
    /// idempotent request for the drivers that state it
    pub fn with_rollback_snapshot(mut self) -> symbi_xpu::Result<Self> {
        let allocated = self.geom.allocated.clone();
        let has_energy = self.fields.cons.has_energy();
        if let Some(mhd) = self.fields.mhd.as_mut() {
            if mhd.step_snapshot.is_none() {
                let mut faces: Vec<Field<Sc, D, Mem>> = Vec::with_capacity(D);
                for dd in 0..D {
                    faces.push(Field::zeros(mhd.bface.b[dd].domain())?);
                }
                mhd.step_snapshot = Some(MhdStepSnapshot {
                    cons: ConsFieldsGeneric::zeros_with_energy(&allocated, has_energy)?,
                    bcell: BcellFields {
                        b: array_field_zeros::<D, DOF, Mem, Cell, Sc>(&allocated)?,
                    },
                    bface: BfaceFields {
                        b: faces.try_into().unwrap_or_else(|_| unreachable!()),
                    },
                });
            }
        }
        Ok(self)
    }

    /// allocate the passive-scalar (dye) slots: conserved `D_chi = rho chi`, the
    /// primitive concentration, and the rk step snapshot. a run-level opt-in
    /// (unlike the regime-static energy slot); every chi consumer gates on
    /// `has_passive_scalar()`, so an unallocated dye costs nothing anywhere.
    pub fn with_passive_scalar(mut self) -> symbi_xpu::Result<Self> {
        let allocated = self.geom.allocated.clone();
        self.fields.cons.alloc_chi(&allocated)?;
        self.fields.prim.alloc_chi(&allocated)?;
        self.workspace.u_n.alloc_chi(&allocated)?;
        // the stage input of the scalar, for an update that rebuilds a stage from its input (the
        // magnetized dual-energy entropy, rebuilt by the first-order redo)
        self.workspace.u_stage.alloc_chi(&allocated)?;
        // the per-direction interface dye flux `F_chi = mass_flux * chi_upwind`. materialized
        // rather than folded into the dye update because a coarse-fine reflux corrects the
        // conserved dye from the flux mismatch at the interface, which needs the fine and coarse
        // fluxes as stored quantities. same face convention as `flux[d].den`.
        for dd in 0..D {
            self.fields.flux[dd].alloc_chi(&allocated)?;
        }
        // the dye rides in the conserved vector, so the step-entry rollback snapshot must carry
        // it too — otherwise a rejected step would replay from an undyed conserved state.
        if let Some(snapshot) = self
            .fields
            .mhd
            .as_mut()
            .and_then(|mhd| mhd.step_snapshot.as_mut())
        {
            snapshot.cons.alloc_chi(&allocated)?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    #[test]
    fn sim_construction_1d() {
        let sim = SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [100],
            [0.0],
            [0.01],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap();

        assert_eq!(sim.geom.interior.volume(), 100);
        assert_eq!(sim.geom.allocated.volume(), 104); // 100 + 2*2
        assert_eq!(sim.time, 0.0);
        assert_eq!(sim.iteration, 0);
    }

    #[test]
    fn sim_construction_2d() {
        let sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [256, 256],
            [0.0, 0.0],
            [1.0 / 256.0, 1.0 / 256.0],
            2,
            Boundaries::uniform(BoundaryType::Periodic),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap();

        assert_eq!(sim.geom.interior.volume(), 256 * 256);
        assert_eq!(sim.geom.allocated.volume(), 260 * 260);
    }

    #[test]
    fn sim_construction_3d() {
        let sim = SimState::<Newtonian, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [32, 32, 32],
            [0.0, 0.0, 0.0],
            [1.0 / 32.0, 1.0 / 32.0, 1.0 / 32.0],
            2,
            Boundaries::uniform(BoundaryType::Periodic),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap();

        assert_eq!(sim.geom.interior.volume(), 32 * 32 * 32);
        assert_eq!(sim.geom.allocated.volume(), 36 * 36 * 36);
    }
}
