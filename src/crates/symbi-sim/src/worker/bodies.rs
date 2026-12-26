// =============================================================================
// bodies.rs
//
// combine body changes over the workers holding the gas.
//
// usage:
//   use super::bodies::WorkerBodies;
// =============================================================================

use super::{WorkerError, exchange_point, fail, flip_polar_bands};
use crate::atlas::{ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::time::Duration;
use symbi_fabric::{Fabric, Link};
use symbi_xpu::{MemorySpace, with_device};

/// the words one body's delta travels in: the wire form of its exact force, normal force,
/// torque, accreted mass, accreted energy and exported slip heat
pub const fn body_delta_words(d: usize) -> usize {
    (2 * d + 6) * symbi_algebra::ExactSum::WORDS
}

pub fn encode_body_delta<const D: usize>(delta: &symbi_ib::ExactBodyDelta<D>, out: &mut Vec<u64>) {
    out.extend(delta.to_words());
}

pub fn decode_body_delta<const D: usize>(
    idx: usize,
    words: &[u64],
) -> Result<symbi_ib::ExactBodyDelta<D>, String> {
    symbi_ib::ExactBodyDelta::from_words(idx, words)
}

/// the body step of a worker's tiles: the Alfven stiffness and the deltas assembled from every
/// tile of every worker, the halos at the post-body exchange point
pub(super) struct WorkerBodies<'a, 's, 'p, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    pub(super) stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    pub(super) kernels: &'a [&'a K],
    pub(super) tiles: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) tile_devices: &'a [i32],
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) spent: &'a mut Duration,
    pub(super) layouts: &'a [crate::tracers::TransportLayout<D>],
    pub(super) deadline: Duration,
    pub(super) iter: u64,
    pub(super) attempt: u16,
}

impl<'s, const D: usize, const DOF: usize, M, K, T, L>
    crate::accepted_tail::FlatBodies<'s, D, DOF, M> for WorkerBodies<'_, 's, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;
    type Kernels = K;

    fn held(&mut self) -> crate::accepted_tail::HeldTiles<'_, 's, D, DOF, M, K> {
        crate::accepted_tail::HeldTiles {
            stores: &mut *self.stores,
            kernels: self.kernels,
            devices: self.tile_devices,
        }
    }

    fn drain(&mut self) {
        crate::decomp::drain_devices::<M>(self.devices);
    }

    // every tile's value at its tile id, so the maximum is over every tile of every worker
    fn max(&mut self, per_tile: &[f64]) -> Result<f64, WorkerError> {
        let n_tiles = self.devices.len();
        let local: Vec<(u64, u64)> = per_tile
            .iter()
            .enumerate()
            .map(|(k, v)| (self.tiles[k].0 as u64, v.to_bits()))
            .collect();
        let assembled = self
            .fabric
            .assemble_windowed(n_tiles as u64, &local, self.deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        let mut max = 0.0_f64;
        for (tile, bits) in assembled.iter().enumerate() {
            if *bits == symbi_fabric::ABSENT {
                return Err(fail(
                    self.fabric,
                    WorkerError::Numerics(format!(
                        "no worker supplied tile {tile}'s Alfven stiffness"
                    )),
                ));
            }
            max = max.max(f64::from_bits(*bits));
        }
        Ok(max)
    }

    fn refresh_halos(&mut self) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        exchange_point(
            self.exchange,
            self.tiles,
            &sh,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::PostBody,
            self.iter,
            self.attempt,
            self.deadline,
            self.spent,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        flip_polar_bands(self.exchange, self.tiles, &sh, self.kernels, self.devices);
        for k in 0..sh.len() {
            with_device(self.tile_devices[k], || self.kernels[k].ghost_fill(sh[k]));
        }
        Ok(())
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        self.layouts[k]
    }

    // every tile's partials at its tile id, in flat tile order
    fn gather_deltas(&mut self) -> Result<Vec<Vec<symbi_ib::ExactBodyDelta<D>>>, WorkerError> {
        let n_tiles = self.devices.len();
        let n_bodies = self
            .stores
            .iter()
            .find_map(|s| s.immersed.as_ref().map(|im| im.bodies.len()))
            .unwrap_or(0);
        let words = body_delta_words(D);
        let per_tile = n_bodies * words;
        let mut entries: Vec<(u64, u64)> = Vec::with_capacity(self.stores.len() * per_tile);
        for (k, s) in self.stores.iter().enumerate() {
            let Some(im) = s.immersed.as_ref() else {
                continue;
            };
            let mut encoded = Vec::with_capacity(per_tile);
            for delta in im.diagnostics.exact_totals() {
                encode_body_delta(&delta, &mut encoded);
            }
            let base = self.tiles[k].0 as u64 * per_tile as u64;
            entries.extend(
                encoded
                    .into_iter()
                    .enumerate()
                    .map(|(i, bits)| (base + i as u64, bits)),
            );
        }
        let assembled = self
            .fabric
            .assemble_windowed((n_tiles * per_tile) as u64, &entries, self.deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        let mut tile_deltas = Vec::with_capacity(n_tiles);
        for tile in 0..n_tiles {
            let block = &assembled[tile * per_tile..(tile + 1) * per_tile];
            if block.contains(&symbi_fabric::ABSENT) {
                return Err(fail(
                    self.fabric,
                    WorkerError::Numerics(format!(
                        "tile {tile}'s body feedback is missing from the assembled vector (or holds the absent bits)"
                    )),
                ));
            }
            let deltas = (0..n_bodies)
                .map(|b| decode_body_delta::<D>(b, &block[b * words..(b + 1) * words]))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| {
                    fail(
                        self.fabric,
                        WorkerError::Numerics(format!(
                            "tile {tile}'s body feedback is malformed: {e}"
                        )),
                    )
                })?;
            tile_deltas.push(deltas);
        }
        Ok(tile_deltas)
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}
