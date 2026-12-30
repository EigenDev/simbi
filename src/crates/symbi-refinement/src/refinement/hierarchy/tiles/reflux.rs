// =============================================================================
// reflux.rs
//
// exchange flux contributions across tile boundaries.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    ExecutionSpace, HaloTransport, Hierarchy, KernelSet, LevelExchange, MemorySpace, Metric, Regime,
    drain_devices, flatten, unflatten,
};

/// the register units of one stage of level `level + 1` across the cuts of level `level`: each
/// tile's contributing face (a patch face of level `level + 1` on a cut of level `level`) lands in
/// the inbox of the same patch face on the level-`level` tile across the cut, which holds the cells
/// its reflux corrects; every contributing face is then cleared for the next stage and every landed
/// unit folded into its receiving face, in the order the single hierarchy's register accumulates.
/// the level's tile at position `k` of `order` sits at flat position `k` of `counts`
pub(super) fn exchange_flux_contributions<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    plan: &LevelExchange<NDIM>,
    transport: &T,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    let (level, order, devices) = (plan.level, &plan.order, &plan.devices);
    let counts = plan.schedule.counts();
    if !order.iter().any(|&i| tiles[i].flux_registers.get(level).is_some_and(|r| r.has_contributing() || r.has_receiving())) {
        return;
    }
    drain_devices::<Mem>(devices);
    for (k, &i) in order.iter().enumerate() {
        let Some(reg) = tiles[i].flux_registers.get(level) else { continue };
        for (idx, faces, src_region) in reg.contributing() {
            let (ax, side) = (idx / 2, idx % 2);
            let mut tc = unflatten(k, counts);
            tc[ax] = match side {
                0 => tc[ax].checked_sub(1),
                _ => Some(tc[ax] + 1).filter(|&c| c < counts[ax]),
            }
            .unwrap_or_else(|| {
                panic!(
                    "level-{level} tile {i}'s patch face {idx} lies on the periodic seam of axis {ax}: register units \
                     cross the cuts inside the domain alone"
                )
            });
            let kk = flatten(tc, counts);
            let j = order[kk];
            let (_, units, dst_region) = tiles[j]
                .flux_registers
                .get(level)
                .and_then(|r| r.inboxes().into_iter().find(|(f, _, _)| *f == idx))
                .unwrap_or_else(|| panic!("level-{level} tile {j} across the cut holds no receiving face {idx} for tile {i}'s patch face"));
            for (face, unit) in faces.iter().zip(&units) {
                transport.copy_region(face, src_region, unit, dst_region, devices[k], devices[kk]);
            }
        }
    }
    transport.complete();
    drain_devices::<Mem>(devices);
    for (k, &i) in order.iter().enumerate() {
        if let Some(reg) = tiles[i].flux_registers.get(level) {
            symbi_xpu::with_device(devices[k], || {
                reg.zero_contributions();
                reg.fold_inboxes();
            });
        }
    }
}
