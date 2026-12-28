// =============================================================================
// periodic.rs
//
// prepare the exchange layout once for periodic scalar fields on a uniform
// line or plane. every invocation borrows the caller's current tile buffers.
//
// usage:
//   let plan = Plan::line(&partition, placement, Schedule::Staged)?;
//   let mut session = plan.local()?;
//   session.diffuse(&mut tiles, k, dx, dt)?;
// =============================================================================

//! reusable CPU execution for periodic stencils and the line Poisson equation.
//! a plan owns the geometry and placement. each worker keeps its own two
//! scratch fields per tile and the fabric's phase cursor across calls.
//! supply tiles in [Session::tiles] order, with x contiguous inside each tile.
//! calls are collective. every worker invokes the same method in the same
//! order, even when its local input is invalid. a failed numerical trial leaves
//! all caller buffers intact. a transport failure ends the session.
//!
//! ```
//! use symbi::periodic::Plan;
//! use symbi::poisson::Method;
//!
//! let mut left = [1., 0.];
//! let mut right = [-1., 0.];
//! let plan = Plan::for_parts(&[&left, &right])?;
//! let mut run = plan.local()?;
//! let mut tiles = [&mut left[..], &mut right[..]];
//! let stats = run.solve(&mut tiles, 1., 1e-10, Method::TwoScans)?;
//! assert_eq!(stats.residual, 0.);
//! run.diffuse(&mut tiles, 1., 1., 0.25)?;
//! assert_eq!(left, [-0.3125, 0.]);
//! assert_eq!(right, [0.3125, 0.]);
//! # Ok::<(), symbi::periodic::Error>(())
//! ```

mod collectives;
mod dependencies;
mod equation;
mod exchange;
mod gravity;
mod operators;
#[cfg(test)]
mod overlap_tests;
mod parcels;
mod regions;
mod solve;
mod stencil;

use crate::poisson::Failure;
use crate::stencil::{Schedule, StencilError};
pub use collectives::Collectives;
pub use exchange::Session;
use operators::{Line, Operators, Staged};
pub use parcels::ParcelPlan;
use std::time::Duration;
pub use symbi_fabric::WorkerId;
use symbi_fabric::{Element, Loopback, SessionId, TcpLink};
pub use symbi_launch::WorkerLaunch;
pub use symbi_sim::atlas::Placement;
use symbi_sim::atlas::{ExchangePlan, FieldSchema};
use symbi_sim::decomp::{Partition, Topology};
use symbi_sim::worker::WorkerError;

#[derive(Debug)]
pub enum Error {
    Layout(String),
    Launch(String),
    InputShape,
    Disagreement,
    Parcel(crate::reaction::Stage),
    NonFinite,
    Stencil(StencilError),
    Reaction(&'static str),
    Poisson(Failure),
    Gravity(crate::self_gravity::Failure),
    Worker(WorkerError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Launch(why) => write!(f, "periodic launch: {why}"),
            Self::Layout(why) => write!(f, "periodic layout: {why}"),
            Self::InputShape => f.write_str("each owned tile requires one value per interior cell"),
            Self::Parcel(stage) => write!(f, "parcel rejected at {stage:?}"),
            Self::Disagreement => f.write_str("periodic workers disagree on the plan or operation"),
            Self::NonFinite => f.write_str("nonfinite periodic stencil input or stage"),
            Self::Stencil(err) => err.fmt(f),
            Self::Reaction(reason) => f.write_str(reason),
            Self::Gravity(err) => write!(f, "periodic gravity: {err:?}"),
            Self::Poisson(err) => write!(f, "periodic Poisson: {err:?}"),
            Self::Worker(err) => err.fmt(f),
        }
    }
}
impl std::error::Error for Error {}

/// a scalar halo schedule shared by the workers of one periodic mesh.
pub struct Plan<const D: usize> {
    exchange: ExchangePlan<D>,
    placement: Placement,
    cells: [usize; D],
    uncut: [bool; D],
    operators: &'static Operators,
}

impl Plan<1> {
    fn line_ops(&self) -> &Line {
        let Operators::Line(line) = self.operators else {
            unreachable!("line plan")
        };
        line
    }

    /// prepare the layout of a local line from the lengths of contiguous parts.
    pub fn for_parts(parts: &[&[f64]]) -> Result<Self, Error> {
        let n = parts
            .iter()
            .try_fold(0usize, |n, part| n.checked_add(part.len()))
            .ok_or_else(|| Error::Layout("line exceeds the host address range".into()))?;
        let mesh = Partition::from_tile_sizes([n], [parts.len()], |ii, _| parts[ii].len())
            .map_err(Error::Layout)?;
        let here = Placement::new(1, vec![WorkerId(0); parts.len()]).map_err(Error::Layout)?;
        Self::line(&mesh, here, Schedule::Staged)
    }

    /// staged execution exchanges a fresh predictor. fused execution
    /// recomputes it from a two-cell halo, requiring two cells per tile.
    pub fn line(
        partition: &Partition<1>,
        placement: Placement,
        schedule: Schedule,
    ) -> Result<Self, Error> {
        Self::prepare(partition, placement, Operators::line(schedule)?)
    }
}

impl Plan<2> {
    fn plane_ops(&self) -> Staged {
        let Operators::Plane(stages) = self.operators else {
            unreachable!("plane plan")
        };
        *stages
    }

    /// the mixed derivative reads the corners after both axis exchanges.
    pub fn plane(partition: &Partition<2>, placement: Placement) -> Result<Self, Error> {
        Self::prepare(partition, placement, Operators::plane()?)
    }
}

impl<const D: usize> Plan<D> {
    /// maximum neighbor reach of the plan's traced operators, in cells.
    pub fn halo_width(&self) -> usize {
        self.exchange.reach
    }

    fn prepare(
        partition: &Partition<D>,
        placement: Placement,
        operators: &'static Operators,
    ) -> Result<Self, Error> {
        let cells = partition.n_cells();
        let counts = partition.counts();
        let reach = operators.width();
        let count = counts.iter().try_fold(1usize, |n, &k| n.checked_mul(k));
        if count != Some(placement.owner.len())
            || placement.owner.len() > u32::MAX as usize / (2 * D)
        {
            return Err(Error::Layout(
                "the owner map must cover every tile once".into(),
            ));
        }
        let placement =
            Placement::new(placement.workers, placement.owner).map_err(Error::Layout)?;
        let mut volume = 1usize;
        for axis in 0..D {
            if cells[axis] < 2
                || (0..counts[axis]).any(|ii| {
                    let (_, width) = partition.tile_range(axis, ii);
                    width < reach
                })
            {
                return Err(Error::Layout(format!(
                    "axis {axis} needs at least two cells globally and {reach} per tile"
                )));
            }
            volume = cells[axis]
                .checked_add(2 * reach)
                .and_then(|n| volume.checked_mul(n))
                .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
                .ok_or_else(|| Error::Layout("grid exceeds the host address range".into()))?;
        }
        let exchange = ExchangePlan::compile(
            partition,
            &Topology::wrapping([true; D]),
            &FieldSchema::new().cell("u"),
            reach,
        )
        .map_err(|e| Error::Layout(e.to_string()))?;
        Ok(Self {
            exchange,
            placement,
            cells,
            uncut: counts.map(|n| n == 1),
            operators,
        })
    }

    /// run every tile of a one-worker placement on this host.
    pub fn local(&self) -> Result<Session<'_, D, Loopback>, Error> {
        if self.placement.workers != 1 {
            return Err(Error::Layout(
                "local execution requires a single worker".into(),
            ));
        }
        Session::bind(self, WorkerId(0), Duration::ZERO, |exchange| {
            Ok(exchange.fabric(Loopback::new(), SessionId(0)))
        })
    }

    /// open a dedicated TCP session with the production worker handshake.
    /// all workers must supply the same plan, build and configuration.
    pub fn launch(
        &self,
        launch: &WorkerLaunch,
        deadline: Duration,
    ) -> Result<Session<'_, D, TcpLink>, Error> {
        if launch.workers != self.placement.workers as usize
            || launch.worker >= launch.workers
            || !launch
                .owner
                .iter()
                .copied()
                .eq(self.placement.owner.iter().map(|w| w.0 as usize))
            || deadline.is_zero()
        {
            return Err(Error::Layout(
                "worker launch must match the placement and carry a positive deadline".into(),
            ));
        }
        Session::bind(self, WorkerId(launch.worker as u32), deadline, |exchange| {
            symbi_launch::connection::open(launch, &[exchange], self.exchange.digest, Element::F64)
                .map(|(fabric, _)| fabric)
                .map_err(Error::Launch)
        })
    }
}
