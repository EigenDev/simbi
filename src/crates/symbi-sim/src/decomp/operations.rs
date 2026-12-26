// =============================================================================
// operations.rs
//
// prime and advance decomposed stores on an agreed halo schedule.
//
// usage:
//   let step = clamp_user_dt(dt, max_dt);
// =============================================================================

use super::{
    HaloTransport, Schedule, drain_devices, evolve_scheduled_hooked, exchange_grid,
    exchange_trouble,
};
use crate::state::{FieldStore, Timestepping};
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemorySpace;

/// the post-step context of the in-process decomposed driver: each tile's work on its own
/// device, a count combined over the tiles in this process, and a halo refresh that drains
/// the devices, runs the schedule's exchange, and signs the polar bands
pub(super) struct ScheduledStep<'a, const D: usize, K, T> {
    pub(super) schedule: &'a Schedule<D>,
    pub(super) devices: &'a [i32],
    pub(super) transport: &'a T,
    pub(super) kernels: &'a [&'a K],
}

impl<'a, const D: usize, const DOF: usize, M, K, T> crate::stage::StepContext<D, DOF, M>
    for ScheduledStep<'a, D, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    fn on_tile(&self, k: usize, f: &mut dyn FnMut()) {
        symbi_xpu::with_device(self.devices[k], || f())
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(
        &mut self,
        stores: &[&FieldStore<D, DOF, M, f64>],
        _at: crate::stage::RefreshAt,
    ) {
        drain_devices::<M>(self.devices);
        exchange_grid(stores, self.schedule, self.devices, self.transport);
        flip_polar_bands(stores, self.kernels, self.schedule, self.devices);
        // the physical fill at the cut corners reads the exchanged halo
        for (k, store) in stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[k], || self.kernels[k].ghost_fill(store));
        }
    }
}

/// negate the odd components of every polar ghost band the antipodal legs filled: the band is
/// a rotated copy of the interior, and the components the half-turn reverses take their sign
/// here, once, before the physical-boundary refill reads the band's edge.
pub(super) fn flip_polar_bands<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    let Some(seam) = schedule.seam() else {
        return;
    };
    for (tile, side) in schedule.polar_bands() {
        symbi_xpu::with_device(devices[tile], || {
            kernels[tile].flip_polar_band(tiles[tile], seam.mirror, side, schedule.reach())
        });
    }
}

/// the user clamp `dt = min(dt, max_dt)` (0 disables), the single grid's `Hierarchy::clamp_dt`.
/// every tile carries the run's clamp; `min` is exact, so clamping the minimum over the tiles and
/// the remaining time equals the single grid's clamp-then-final-time order bit for bit
pub fn clamp_user_dt(dt: f64, max_dt: f64) -> f64 {
    if max_dt > 0.0 { dt.min(max_dt) } else { dt }
}

#[allow(clippy::too_many_arguments)]
pub fn evolve_decomposed<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    counts: [usize; D],
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    let schedule = Schedule::open(counts, stores[0].geom.ng);
    evolve_scheduled(
        stores,
        kernels,
        &schedule,
        devices,
        ts,
        start_time,
        t_final,
        interval,
        transport,
        on_checkpoint,
    )
}

/// march a decomposed grid whose halo schedule the caller derived, which is how a wrapping
/// axis gets its end-to-end legs. `evolve_decomposed` is this with an open topology.
#[allow(clippy::too_many_arguments)]
pub fn evolve_scheduled<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    evolve_scheduled_hooked(
        stores,
        kernels,
        schedule,
        devices,
        ts,
        start_time,
        t_final,
        interval,
        transport,
        &mut |_, _, _, _| {},
        &mut |_| ControlFlow::Continue(()),
        on_checkpoint,
    )
}

/// the zero-area faces on the spherical poles of the tiles of one process, derived across every
/// tile holding a part of their rings where the kernel sets derive them; `cells` repeats each
/// tile's face-to-cell conversion over the derived faces
pub fn derive_pole_faces<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    cells: bool,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    if !(0..tiles.len()).any(|i| kernels[i].derives_pole_faces(tiles[i]))
        || !crate::axis_ring::touches_pole_rings(tiles)
    {
        return;
    }
    drain_devices::<M>(devices);
    crate::axis_ring::derive_pole_faces_across(tiles);
    if cells {
        // a tile holding its rings whole converted its faces after deriving them in its curl
        for i in (0..tiles.len()).filter(|&i| !crate::axis_ring::holds_whole_pole_rings(tiles[i])) {
            symbi_xpu::with_device(devices[i], || kernels[i].cell_field_from_faces(tiles[i]));
        }
    }
}

/// the stage-entry contract over every tile: the pole faces derived across the tiles, primitives
/// and physical ghosts, the cut halos, and the physical ghosts again at the cut corners
pub fn prime_tiles<const D: usize, const DOF: usize, M, Sc, K, T>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    derive_pole_faces(tiles, kernels, devices, false);
    for i in 0..tiles.len() {
        symbi_xpu::with_device(devices[i], || {
            kernels[i].c2p(tiles[i]);
            kernels[i].ghost_fill(tiles[i]);
        });
    }
    refresh_halos(tiles, kernels, schedule, devices, transport);
    drain_devices::<M>(devices);
}

/// the halos of every tile from the tiles' interiors: the cut halos by the schedule's exchange,
/// the polar bands signed, then the physical ghosts, whose corners beside a cut read the
/// exchanged halo
pub fn refresh_halos<const D: usize, const DOF: usize, M, Sc, K, T>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    drain_devices::<M>(devices);
    exchange_grid(tiles, schedule, devices, transport);
    flip_polar_bands(tiles, kernels, schedule, devices);
    for i in 0..tiles.len() {
        symbi_xpu::with_device(devices[i], || kernels[i].ghost_fill(tiles[i]));
    }
}

/// one forward-euler stage of length `dt` over every tile, split as the march splits it: every
/// tile marks its troubled cells, the flags cross the cuts, and every tile corrects. the stored
/// clocks and the kernels' freeze counts stand at their entry afterwards. an admissibility redo that rejects the stage on any
/// tile is an error.
pub fn probe_stage<const D: usize, const DOF: usize, M, K, T>(
    tiles: &[&FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    dt: f64,
) -> Result<(), String>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    let n = tiles.len();
    let args = crate::stage::StageArgs::equilibrium_probe(dt);
    let mut troubled = 0u64;
    for i in 0..n {
        troubled += symbi_xpu::with_device(devices[i], || {
            crate::stage::fold_stage_through_mark(tiles[i], kernels[i], args, &mut |_| {})
        });
    }
    let mut cut_trouble = vec![false; n];
    if troubled > 0 {
        drain_devices::<M>(devices);
        let received = exchange_trouble(tiles, schedule, devices, transport);
        drain_devices::<M>(devices);
        for i in 0..n {
            cut_trouble[i] = symbi_xpu::with_device(devices[i], || {
                received[i]
                    .iter()
                    .any(|region| kernels[i].fofc_flags_in(tiles[i], region) > 0)
            });
        }
    }
    let mut rejected = false;
    for i in 0..n {
        // the probe is a diagnostic stage: each kernel's freeze count stands where the probe
        // found it, so the march's level-wide count starts equal on every tile
        let streak = kernels[i].freeze_streak();
        let outcome = symbi_xpu::with_device(devices[i], || {
            crate::stage::fold_stage_from_correction(
                tiles[i],
                kernels[i],
                args,
                cut_trouble[i],
                &mut |_| {},
            )
        });
        kernels[i].set_freeze_streak(streak);
        rejected |= outcome != crate::stage::StageOutcome::Accepted;
        tiles[i].reset_state_clock();
    }
    drain_devices::<M>(devices);
    if rejected {
        return Err("the probe stage was rejected by the admissibility redo".to_string());
    }
    Ok(())
}
