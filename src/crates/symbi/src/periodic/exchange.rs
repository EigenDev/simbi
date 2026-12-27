// =============================================================================
// exchange.rs
//
// bind a placement to a worker's resident fields. all sweeps reading
// the same resident version share its halo.
//
// usage:
//   session.begin(pass)?;
// =============================================================================

use super::dependencies::{Halo, Pass};
use super::{Collectives, Error, Plan};
use rayon::prelude::*;
use std::time::Duration;
use symbi_algebra::Domain;
use symbi_fabric::{Fabric, FabricError, Fnv, Link, OpKind, WorkerId};
use symbi_grid::Field;
use symbi_sim::atlas::{ExchangePoint, TileId, TileLayout, domain_of};
use symbi_sim::decomp::LocalCopy;
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::{HeldTiles, PlanExchange, TileFields};
use symbi_sim::worker::exchange_point_fields;
use symbi_xpu::HostMemory;

pub(super) type Grid<const D: usize> = Field<f64, D, HostMemory>;

pub(super) struct Tile<'a, const D: usize> {
    pub layout: &'a TileLayout<D>,
    pub cells: Domain<D>,
    pub current: Grid<D>,
    pub next: Grid<D>,
    wrap: Vec<([isize; D], [isize; D])>,
}

impl<'a, const D: usize> Tile<'a, D> {
    fn new(layout: &'a TileLayout<D>, uncut: [bool; D]) -> Result<Self, Error> {
        let cells = domain_of(&layout.interior);
        let allocated = domain_of(&layout.allocated);
        let allocate = || Field::zeros(&allocated).map_err(|err| Error::Layout(err.to_string()));
        // the atlas exchanges cut axes. a corner on an uncut axis
        // reads the strip received on its transverse axis.
        let mut wrap = Vec::new();
        if uncut.contains(&true) {
            for dst in allocated.iter() {
                let src = std::array::from_fn(|axis| {
                    if uncut[axis] {
                        dst[axis].rem_euclid(layout.interior[axis].hi)
                    } else {
                        dst[axis]
                    }
                });
                if dst != src {
                    wrap.push((dst, src));
                }
            }
        }
        Ok(Self {
            layout,
            cells,
            current: allocate()?,
            next: allocate()?,
            wrap,
        })
    }

    pub fn swap(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

// each tile contributes exactly one cell field. the borrowed list expires
// before any predictor replaces the field it describes.
struct Fields<'a, const D: usize> {
    index: &'a HeldTiles,
    fields: Vec<&'a Grid<D>>,
}
impl<const D: usize> TileFields<f64, D, HostMemory> for Fields<'_, D> {
    fn of(&self, tile: TileId) -> Option<&[&Grid<D>]> {
        let place = self.index.place_of(tile)?;
        Some(std::slice::from_ref(&self.fields[place]))
    }
}

/// one worker's reusable scratch storage and ordered communication stream.
pub struct Session<'a, const D: usize, L: Link> {
    pub(super) plan: &'a Plan<D>,
    held: Vec<Tile<'a, D>>,
    pub(super) fabric: Fabric<L>,
    pub(super) deadline: Duration,
    exchange: PlanExchange<'a, D>,
    devices: Vec<i32>,
    pub(super) calls: Collectives,
    halo: Halo,
    epoch: u64,
}

impl<'a, const D: usize, L: Link> Session<'a, D, L> {
    pub(super) fn bind(
        plan: &'a Plan<D>,
        me: WorkerId,
        deadline: Duration,
        open: impl FnOnce(&PlanExchange<'a, D>) -> Result<Fabric<L>, Error>,
    ) -> Result<Self, Error> {
        let table = PhaseTable::flat(1).expect("one scalar exchange per sweep");
        let exchange = PlanExchange::new(&plan.exchange, &plan.placement, me, table);
        let mut fabric = open(&exchange)?;
        let owned = plan
            .exchange
            .tiles
            .iter()
            .filter(|layout| plan.placement.owner_of(layout.tile) == me);
        let held = owned
            .map(|layout| Tile::new(layout, plan.uncut))
            .collect::<Result<Vec<_>, _>>()
            .inspect_err(|err| fabric.abort(&err.to_string()))?;
        Ok(Self {
            plan,
            held,
            fabric,
            deadline,
            exchange,
            devices: vec![0; plan.exchange.n_tiles()],
            calls: Collectives::default(),
            halo: Halo::default(),
            epoch: 0,
        })
    }

    /// local tile order for every input and result.
    pub fn tiles(&self) -> impl ExactSizeIterator<Item = &TileLayout<D>> {
        self.held.iter().map(|part| part.layout)
    }

    pub(super) fn single(&self) -> bool {
        self.plan.placement.workers == 1
    }

    pub(super) fn transport(&mut self, err: FabricError) -> Error {
        self.fabric.abort(&err.to_string());
        Error::Worker(err.into())
    }

    pub(super) fn any(&mut self, flag: bool) -> Result<bool, Error> {
        if self.single() {
            return Ok(flag);
        }
        self.fabric
            .collective(OpKind::Any, u64::from(flag), self.deadline)
            .map(|v| v != 0)
            .map_err(|err| self.transport(err))
    }

    pub(super) fn gather(&mut self, word: u64) -> Result<Vec<u64>, Error> {
        let mine = u64::from(self.fabric.me().0);
        self.fabric
            .assemble_windowed(
                u64::from(self.plan.placement.workers),
                &[(mine, word)],
                self.deadline,
            )
            .map_err(|err| self.transport(err))
    }

    fn agree(&mut self, name: &str, args: &[u64]) -> Result<(), Error> {
        if self.single() {
            return Ok(());
        }
        let mut hash = Fnv::new();
        hash.str(name);
        for &arg in args {
            hash.u64(arg);
        }
        let digest = hash.finish().0;
        if self.gather(digest)?.iter().all(|&value| value == digest) {
            Ok(())
        } else {
            Err(Error::Disagreement)
        }
    }

    pub(super) fn check<T>(
        &mut self,
        fields: &[impl AsRef<[T]>],
        name: &str,
        args: &[u64],
    ) -> Result<(), Error> {
        self.agree(name, args)?;
        let bad = fields.len() != self.held.len()
            || self
                .held
                .iter()
                .zip(fields)
                .any(|(tile, f)| tile.cells.volume() != f.as_ref().len());
        if self.any(bad)? {
            return Err(Error::InputShape);
        }
        Ok(())
    }

    /// logical global dependencies evaluated since this session opened.
    pub fn collectives(&self) -> Collectives {
        self.calls
    }

    /// completed inter-tile halo rounds, including local tile copies.
    pub fn halo_exchanges(&self) -> u64 {
        self.epoch
    }

    pub(super) fn resident(&self) -> &[Tile<'a, D>] {
        &self.held
    }

    /// replace resident values from a load, reduction, scan or buffer swap.
    pub(super) fn overwrite(&mut self) -> &mut [Tile<'a, D>] {
        self.halo.invalidate();
        &mut self.held
    }

    pub(super) fn begin(&mut self, pass: Pass) -> Result<&mut [Tile<'a, D>], Error> {
        debug_assert!(pass.radius <= self.plan.halo_width());
        if self.halo.begin(pass) {
            self.exchange()?;
        }
        Ok(&mut self.held)
    }

    fn exchange(&mut self) -> Result<(), Error> {
        if self.plan.exchange.n_tiles() > 1 {
            let fields = Fields {
                index: self.exchange.held_tiles(),
                fields: self.held.iter().map(|tile| &tile.current).collect(),
            };
            let mut elapsed = Duration::ZERO;
            exchange_point_fields(
                &self.exchange,
                &fields,
                &self.devices,
                &LocalCopy,
                &mut self.fabric,
                ExchangePoint::Stage(0),
                self.epoch,
                0,
                self.deadline,
                &mut elapsed,
            )
            .map_err(|err| self.transport(err))?;
            self.epoch += 1;
        }
        self.held.par_iter_mut().for_each(|tile| {
            for &(dst, src) in &tile.wrap {
                tile.current.set(dst, *tile.current.at(src));
            }
        });
        Ok(())
    }

    pub(super) fn publish(&self, fields: &mut [&mut [f64]]) {
        self.held
            .par_iter()
            .zip(fields.par_iter_mut())
            .for_each(|(tile, values)| {
                for (ii, value) in values.iter_mut().enumerate() {
                    *value = *tile.current.at(tile.cells.unflatten(ii));
                }
            });
    }

    /// close the dedicated worker session after its last collective call.
    pub fn finish(mut self) -> Result<(), Error> {
        if self.single() {
            return Ok(());
        }
        self.fabric
            .finish(self.deadline)
            .map_err(|err| self.transport(err))
    }
}
