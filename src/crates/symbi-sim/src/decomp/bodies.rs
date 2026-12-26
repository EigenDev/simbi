// =============================================================================
// bodies.rs
//
// combine tile contributions and apply the resulting body step to the replicated
// system.
//
// usage:
//   let combined = merge_body_deltas(deltas);
// =============================================================================

use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// drive a decomposed simulation: `stores.len()` tiles evolved in lockstep at a shared dt,
/// with a same-level halo exchange after each ssp stage. the multi-gpu python entry and the
/// decomposition-equivalence checks drive this same loop, so there is one tested path.
///
/// - `stores[i]` / `kernels[i]`: tile i's field store + kernel set, in flat tile order
///   (matching `flatten(tile_coord, counts)`).
/// - `counts`: the per-axis tile grid; `devices[i]`: tile i's logical device (device identity
///   lives in the decomposition).
/// - `transport`: moves halos (`LocalCopy` host, `DeviceCopy`/`StagedCopy` single-gpu,
///   `PeerCopy` cross-gpu).
/// - `on_checkpoint(iteration, time)`: fires every `interval` steps (and once at the end);
///   returning `Break` stops the run. the device queue is drained before each call so the
///   callback can read coherent tile state for output.
///
/// the global dt is the min over all tiles' cfl -- identical to a monolithic run, since the
/// union of the tile interiors is the monolithic interior. rk2 exchanges between stages so the
/// corrector reconstructs from each neighbor's stage-updated interior.
/// the global per-body delta from each tile's exact partials: every component adds exactly across
/// the tiles and rounds once, so the global delta is the whole grid's whatever the partition
pub fn merge_body_deltas<const D: usize>(
    per_tile: impl IntoIterator<Item = Vec<symbi_ib::ExactBodyDelta<D>>>,
) -> Vec<symbi_ib::BodyDelta<f64, D>> {
    let mut global: Vec<symbi_ib::ExactBodyDelta<D>> = Vec::new();
    for deltas in per_tile {
        for d in deltas {
            match global.iter_mut().find(|g| g.idx == d.idx) {
                Some(g) => g.merge(&d),
                None => global.push(d),
            }
        }
    }
    global.iter().map(symbi_ib::ExactBodyDelta::round).collect()
}

/// apply the global per-body delta to every held tile's bodies: the prescribed advance, the
/// bonded fragments' subcycle under the summed fluid loads, the per-step history at the step's end
/// time, and the reset of each accumulator. identical input on every tile keeps the bodies in
/// lockstep.
pub fn apply_global_body_step<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    global: &[symbi_ib::BodyDelta<f64, D>],
    dt: f64,
) {
    use symbi_ib::apply_body_deltas;
    // the per-step exchange series at the step's end time, the clock the single grid books it at
    let time = stores.first().map_or(0.0, |s| {
        crate::driver::advance_clock(s.time, s.iteration, dt).0
    });
    for s in stores.iter_mut() {
        let Some(im) = s.immersed.as_mut() else {
            continue;
        };
        apply_body_deltas(&mut im.bodies, global, dt);
        // bonded fragments: the cross-tile-summed fluid loads drive the dem subcycle (bonds +
        // contact + mutual gravity + gas drag), replicated identically on every tile. the bodies
        // and the summed external loads are identical on every tile, so the fragment motion is
        // too -- the decomposed analog of the single-grid `evolve_bodies` fragment step. a fragment
        // straddling a cut gets its total fluid load from the reduction above, so the cluster moves
        // as one regardless of which tiles its pieces sit in.
        if let Some(sys) = im.fragment_physics.as_mut() {
            let n_src = im.bodies.source_count();
            let mut external = vec![symbi_ib::ExternalLoad::zero(); im.bodies.len()];
            for d in global {
                if d.idx >= n_src && d.idx < external.len() {
                    external[d.idx].force = d.force_delta;
                    external[d.idx].torque = d.torque_delta;
                }
            }
            sys.advance(&mut im.bodies, dt, &external);
        }
        im.history.push(time, dt, global);
        im.diagnostics.reset();
    }
}
