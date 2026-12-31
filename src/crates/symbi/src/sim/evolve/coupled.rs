// =============================================================================
// coupled.rs
//
// coupled RMHD predictor for gas, face induction and corner work over
// one RK3 interval. the ordinary step transaction owns CFL, retries and time.
//
// usage:
//   let mut plan = CoupledRk3::new(&mut sim)?;
//   plan.advance_to(stop)?;
// =============================================================================

mod buffer;
#[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
mod device;
mod exchange;
mod fan;
mod forecast;
mod geometry;
mod ghost;
mod hierarchy;
mod history;
mod interface;
mod mesh;
mod packets;
mod panels;
mod projection;
mod routes;
mod storage;
mod tiles;
mod transfer;

use super::{KernelSet, NoDepletion, Recording, march};
use crate::prelude::Solver;
use crate::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use crate::sim::state::*;
use geometry::{Pair, Primitive};
pub use hierarchy::{CoupledHierarchy, CoupledLaunch, CoupledTiles, CoupledWorker};
pub use hierarchy::output::{CoupledSample, evolve_coupled};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Cartesian;
use symbi_hydro::{eos::IdealGas, rmhd::Rmhd};
use symbi_sim::stage::{
    MadeApart, StageArgs, StageOutcome, fold_stage_before_update, fold_stage_from_correction,
    fold_stage_through_mark_from,
};
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory, MemorySpace, XpuError};
use transfer::Workspace;

type Tree<Sc = f64, S = CpuSpace, Mem = HostMemory> = symbi_refinement::refinement::Hierarchy<
    Rmhd,
    2,
    3,
    Cartesian,
    IdealGas<Sc>,
    S,
    Mem,
    Kernels<Mem, Sc>,
    Sc,
>;
type Sim<S = CpuSpace, Mem = HostMemory, Sc = f64> =
    SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<Sc>, S, Mem, Sc>;
type Store<Mem = HostMemory, Sc = f64> = FieldStore<2, 3, Mem, Sc>;
type Kernels<Mem = HostMemory, Sc = f64> = RmhdSubstrateKernelSet<Mem, Sc, 2>;
const EOS: IdealGas<f64> = IdealGas { gamma: 4. / 3. };
const THETA: f64 = 1.5;

fn valid(q: &Primitive) -> bool {
    q.iter().all(|x| x.is_finite())
        && q[0] > 0.
        && q[1] > 0.
        && q[2] * q[2] + q[3] * q[3] + q[4] * q[4] < 1.
}

fn refusal(detail: &str) -> XpuError {
    XpuError {
        operation: "coupled RK3",
        code: -1,
        detail: detail.into(),
    }
}

/// mutually exclusive accepted step counts and stage requests to retry.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredictionCounts {
    /// accepted with the time-integrated transfers and compensated cell sum.
    pub predicted: u64,
    /// accepted with the native RK3 transfers when the forecast was unavailable.
    pub ordinary: u64,
    /// accepted with first-order correction at one or more stages.
    pub corrected: u64,
    pub retries: u64,
}

/// the full march uses f32 or f64 fields on a periodic uniform
/// square with ideal gamma 4/3, PLM theta 1.5, HLLE and contact CT.
/// the coupled-device feature runs single-grid forecasts on managed device
/// buffers. hierarchy and worker plans share the stage field placement.
/// retain the plan across output times to preserve
/// the compensated gas increment. a new plan starts with zero carry.
///
/// a one-sided fan or invalid predictor sample retains the ordinary RK3
/// transfers for the whole grid. first-order correction takes priority.
pub struct CoupledRk3<
    'a,
    S: ExecutionSpace = CpuSpace,
    Mem: MemorySpace = HostMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    sim: &'a mut Sim<S, Mem, Sc>,
    kernels: Kernels<Mem, Sc>,
    work: Single<Mem, Sc>,
}

impl<'a, S: ExecutionSpace, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>
    CoupledRk3<'a, S, Mem, Sc>
{
    pub fn new(sim: &'a mut Sim<S, Mem, Sc>) -> symbi_xpu::Result<Self> {
        placement(sim)?;
        if sim.timestepping != Timestepping::Rk3 || sim.physics.eos.gamma != Sc::from_f64(EOS.gamma)
        {
            return Err(refusal("requires RK3 and ideal gamma 4/3"));
        }
        let [n, m] = sim.geom.interior.shape();
        let [dx, dy] = sim.geom.dx;
        if n != m
            || n < 4
            || sim.geom.interior.iter().next() != Some([0, 0])
            || dx != dy
            || !dx.is_finite()
            || dx <= 0.
            || sim.geom.maps.is_some()
            || sim.geom.whole_span.is_some()
            || sim.geom.coords != symbi_geometry::Geometry::Cartesian
            || sim
                .boundaries
                .0
                .iter()
                .flatten()
                .any(|b| !matches!(b, BoundaryType::Periodic))
        {
            return Err(refusal(
                "requires one periodic uniform Cartesian square of at least four cells per side",
            ));
        }
        validate_gas(sim)?;
        let kernels = Kernels::new(
            sim.physics.eos.gamma.to_f64(),
            sim.cfl,
            THETA,
            &sim.geom.allocated,
        )
        .with_solver(Solver::Hlle)
        .map_err(|e| refusal(&e.to_string()))?
        .ct_method(CtMethod::Contact)
        .with_poynting_energy_flux()
        .map_err(|e| refusal(&e))?;
        kernels.validate_grid(sim, false)?;
        let work = if S::IS_DEVICE {
            #[cfg(all(feature = "gpu", feature = "coupled-device"))]
            {
                Single::Device(device::Plan::managed(sim)?)
            }
            #[cfg(not(all(feature = "gpu", feature = "coupled-device")))]
            return Err(refusal("requires the coupled-device feature"));
        } else {
            Single::Host(Box::new(Workspace::new(mesh::Mesh::new(sim, false))?))
        };
        Ok(Self { sim, kernels, work })
    }
    pub fn state(&self) -> &Sim<S, Mem, Sc> {
        self.sim
    }
    pub fn counts(&self) -> PredictionCounts {
        match &self.work {
            Single::Host(work) => work.counts,
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(work) => work.counts,
        }
    }
    /// advance to a physical time, applying the grid CFL and maximum timestep.
    /// each accepted root step commits its own compensation and counters.
    pub fn advance_to(&mut self, stop: f64) -> symbi_xpu::Result<()> {
        if !stop.is_finite() || stop < self.sim.time {
            return Err(refusal(
                "requires a finite target at or after the current time",
            ));
        }
        #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
        if let Single::Device(work) = &self.work {
            work.check_device()?;
        }
        let k = &self.kernels;
        let result = march(
            self.sim,
            k,
            stop,
            u64::MAX,
            |_, _, _| std::ops::ControlFlow::Continue(()),
            None::<Recording<'_, NoDepletion>>,
            &mut self.work,
        );
        symbi_exec::engine::device_sync::<Mem>();
        result
    }
}

enum Single<Mem: MemorySpace, Sc: Scalar + OrderedNumeric> {
    Host(Box<Workspace<Mem, Sc>>),
    #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
    Device(device::Plan<Mem>),
}

impl<Mem: MemorySpace, Sc: Scalar + OrderedNumeric> super::Stages<2, 3, Mem, Kernels<Mem, Sc>, Sc>
    for Single<Mem, Sc>
{
    fn run(
        &mut self,
        s: &Store<Mem, Sc>,
        k: &Kernels<Mem, Sc>,
        args: StageArgs,
    ) -> symbi_xpu::Result<StageOutcome> {
        let due = fold_stage_before_update(s, k, args, None, &mut |_| {});
        let predicted = match self {
            Single::Host(work) => work.transfer(s, args),
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(work) => work.transfer(s, args)?,
        };
        let after = due.apply(s, k, args);
        if predicted {
            match self {
                Single::Host(work) => work.accumulate(s, args, [0; 2]),
                #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
                Single::Device(work) => work.accumulate(s, args)?,
            }
        }
        let (counts, corrected, used) = match self {
            Single::Host(work) => (&mut work.counts, &mut work.corrected, &mut work.predicted),
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(work) => (&mut work.counts, &mut work.corrected, &mut work.predicted),
        };
        let result = finish_update(s, k, args, after, corrected);
        if result == StageOutcome::RetryStep {
            counts.retries += 1;
        } else if args.stage == 2 {
            *used = predicted;
        }
        Ok(result)
    }

    fn accept(&mut self) {
        match self {
            Single::Host(work) => work.commit(),
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            Single::Device(work) => work.commit(),
        }
    }
}

impl<Mem: MemorySpace, Sc: symbi_sim::distributed_checkpoint::BlockScalar> Workspace<Mem, Sc> {
    fn finish(
        &mut self,
        s: &Store<Mem, Sc>,
        k: &Kernels<Mem, Sc>,
        args: StageArgs,
        due: symbi_sim::stage::UpdateDue,
        correction: Option<(&buffer::Buffer<Sc, Mem>, [isize; 2])>,
    ) -> symbi_xpu::Result<StageOutcome> {
        let after = due.apply(s, k, args);
        if let Some((_buffer, offset)) = correction {
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            if let Some(seam) = &_buffer.seam {
                seam.accumulate(self, s, args, offset)?;
            } else {
                self.accumulate(s, args, offset);
            }
            #[cfg(not(any(test, all(feature = "gpu", feature = "coupled-device"))))]
            self.accumulate(s, args, offset);
        }
        Ok(finish_update(s, k, args, after, &mut self.corrected))
    }
}

fn finish_update<Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    k: &Kernels<Mem, Sc>,
    args: StageArgs,
    after: symbi_sim::stage::AfterUpdate,
    corrected: &mut bool,
) -> StageOutcome {
    let marks = fold_stage_through_mark_from(s, k, args, MadeApart::Update(after), &mut |_| {});
    *corrected |= marks > 0;
    let result = fold_stage_from_correction(s, k, args, false, &mut |_| {});
    if symbi_sim::conservation_ledger::scope_is_open() {
        symbi_sim::conservation_ledger::close_stage();
    }
    result
}

fn placement<S: ExecutionSpace, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    sim: &Sim<S, Mem, Sc>,
) -> symbi_xpu::Result<()> {
    if !Mem::IS_HOST_ACCESSIBLE || S::IS_DEVICE != Mem::IS_DEVICE_ACCESSIBLE {
        return Err(refusal(
            "the predictor requires matching execution and host-accessible field storage",
        ));
    }
    if S::IS_DEVICE {
        #[cfg(all(feature = "gpu", feature = "coupled-device"))]
        {
            use std::any::TypeId;
            if sim.ctx.exec.device_id() != i64::from(symbi_xpu::current_device()) {
                return Err(refusal("the grid belongs to another device"));
            }
            if TypeId::of::<Sc>() != TypeId::of::<f32>()
                && TypeId::of::<Sc>() != TypeId::of::<f64>()
            {
                return Err(refusal(
                    "device prediction requires a native f32 or f64 field",
                ));
            }
        }
        #[cfg(not(all(feature = "gpu", feature = "coupled-device")))]
        return Err(refusal("requires the coupled-device feature"));
    }
    let _ = sim;
    Ok(())
}

fn validate_gas<S: ExecutionSpace, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    sim: &Sim<S, Mem, Sc>,
) -> symbi_xpu::Result<()> {
    if sim.has_passive_scalar()
        || sim.has_tracers()
        || sim.has_bodies()
        || sim.fields.source.is_some()
        || sim.motion_law.is_some()
        || sim.motion.a != 1.
        || sim.motion.a_dot != 0.
    {
        return Err(refusal(
            "requires stationary source-free RMHD without dye, tracers or bodies",
        ));
    }
    if !sim.fields.mhd.as_ref().is_some_and(|m| {
        m.bface_initialized
            .load(std::sync::atomic::Ordering::Relaxed)
    }) {
        return Err(refusal("requires seeded staggered magnetic fields"));
    }
    Ok(())
}
