// =============================================================================
// hydro_ops.rs
//
// free helper functions that operate on SimState fields directly (not a trait).
//   - host_read_barrier, storage_read_barrier — drain the device queue before a host read
//   - recovery_failure_detail    — the evidence of a failed stage recovery
//   - flagged_cells              — interior cells the first-order flux correction flagged
//   - scan_c2p_errors            — bitwise or of the c2p error codes over interior
//   - first_c2p_error            — the first failed c2p cell of the decision regions
//   - first_c2p_failure_state    — host snapshot of the first rejected primitive
// =============================================================================

use crate::state::*;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemorySpace;

/// drain the device queue before a host read of device-accessible fields.
/// field storage is unified memory, so a synced host read returns the kernels'
/// bytes; without the sync the read races in-flight launches. no-op on host.
pub(crate) fn host_read_barrier<Mem: MemorySpace>() {
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_xpu::ctx_sync();
    }
}

/// drain the device queue before a host read of a store whose storage the device may hold; no-op
/// on host memory
pub fn storage_read_barrier<Mem: symbi_xpu::MemoryStorage>() {
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_xpu::ctx_sync();
    }
}

/// the evidence of a failed stage recovery: the stage, the recovery code, and where the storage
/// is host-readable the first failing decision cell with its conserved values, density, momenta,
/// total energy and specific internal energy. a fatal-path report: it drains the queue
pub fn recovery_failure_detail<const D: usize, const DOF: usize, Mem: symbi_xpu::MemoryStorage, Sc: Scalar + OrderedNumeric>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    stage: usize,
    code: u8,
) -> String {
    storage_read_barrier::<Mem>();
    let head = format!(
        "recovery failed at step {} stage {stage}, t = {:e} (code {code}: {})",
        sim.iteration,
        sim.time,
        symbi_hydro::c2p_result::ErrorCode(code).describe()
    );
    let Some(host) = sim.host() else {
        return format!("{head}; the cell is on storage without host access");
    };
    let Some((coord, cell_code)) = first_c2p_error(host) else {
        return format!("{head}; no decision cell holds the code on the host read");
    };
    let c = &host.fields.cons;
    let den = c.den.view().at(coord).to_f64();
    let mom: Vec<f64> = (0..DOF).map(|k| c.mom[k].view().at(coord).to_f64()).collect();
    let nrg = c.nrg_field().map(|f| f.view().at(coord).to_f64());
    let kinetic = 0.5 * mom.iter().map(|m| m * m).sum::<f64>() / den;
    let specific = nrg.map(|e| (e - kinetic) / den);
    let global: Vec<isize> = (0..D).map(|ax| coord[ax] + sim.geom.index_offset[ax]).collect();
    format!(
        "{head}; first cell {global:?} (code {}): rho {den:e}, momentum {mom:?}, total energy {nrg:?}, kinetic energy {kinetic:e}, specific internal energy {specific:?}",
        cell_code.0
    )
}

/// the interior cells the first-order flux correction flagged troubled, by whole-grid index (the
/// third index zero on a plane), read on the host after the queue drains; `None` on storage
/// without host access
pub fn flagged_cells<const D: usize, const DOF: usize, Mem: symbi_xpu::MemoryStorage, Sc: Scalar + OrderedNumeric>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> Option<Vec<[isize; 3]>> {
    storage_read_barrier::<Mem>();
    let host = sim.host()?;
    let flag = host.workspace.fofc_flag.view();
    let mut cells = Vec::new();
    for coord in host.geom.interior.iter() {
        if flag.at(coord).to_f64() > 0.0 {
            let mut at = [0isize; 3];
            for ax in 0..D.min(3) {
                at[ax] = coord[ax] + sim.geom.index_offset[ax];
            }
            cells.push(at);
        }
    }
    Some(cells)
}

/// scan the c2p error field over the cells the run-wide decisions read (the interior less a
/// covered core no evolved cell reads) and return the bitwise or of all error codes.
/// zero = all cells clean. nonzero = at least one cell had a recovery.
pub fn scan_c2p_errors<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> symbi_hydro::c2p_result::ErrorCode
where
    Mem: Sync,
{
    let mut combined = 0u8;
    for coord in sim.composite_ownership.decision_regions(&sim.geom.interior).iter().flat_map(|region| region.iter()) {
        combined |= sim.fields.c2p_error.view().at(coord).to_f64() as u8;
    }
    symbi_hydro::c2p_result::ErrorCode(combined)
}

/// the first failed c2p cell of the decision regions, box by box in lexicographic order. a fatal-path
/// diagnostic: on a device backend it drains the queue and reads the unified
/// fields from the host, so it is only for call sites about to abort.
pub fn first_c2p_error<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> Option<([isize; D], symbi_hydro::c2p_result::ErrorCode)>
where
    Mem: Sync,
{
    host_read_barrier::<Mem>();
    for coord in sim.composite_ownership.decision_regions(&sim.geom.interior).iter().flat_map(|region| region.iter()) {
        let code = sim.fields.c2p_error.view().at(coord).to_f64() as u8;
        if code != 0 {
            return Some((coord, symbi_hydro::c2p_result::ErrorCode(code)));
        }
    }
    None
}

/// host snapshot of the first primitive rejected by the post-c2p validity
/// contract. values are converted only at the diagnostic boundary. on a device
/// backend it drains the queue first (fatal-path use only). the recovery writes the primitives and
/// the status alone, so the conserved fields, the cell and face fields and the closure printed here
/// are the recovery's inputs. the snapshot carries the raw status code and the interior acceptance
/// re-evaluated on the printed values, which separates a state the rule rejects from a status the
/// printed state does not explain
pub fn first_c2p_failure_state<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> Option<String>
where
    Mem: Sync,
{
    host_read_barrier::<Mem>();
    for coord in sim.composite_ownership.decision_regions(&sim.geom.interior).iter().flat_map(|region| region.iter()) {
        let status = sim.fields.c2p_error.view().at(coord).to_f64() as u8;
        if status == 0 {
            continue;
        }
        let rho = sim.fields.prim.rho.view().at(coord).to_f64();
        let pre = sim
            .fields
            .prim
            .pre_field()
            .map(|field| field.view().at(coord).to_f64());
        let vel: Vec<f64> = sim
            .fields
            .prim
            .vel
            .iter()
            .map(|field| field.view().at(coord).to_f64())
            .collect();
        let den = sim.fields.cons.den.view().at(coord).to_f64();
        let mom: Vec<f64> = sim
            .fields
            .cons
            .mom
            .iter()
            .map(|field| field.view().at(coord).to_f64())
            .collect();
        let nrg = sim
            .fields
            .cons
            .nrg_field()
            .map(|field| field.view().at(coord).to_f64());
        let mag: Option<Vec<f64>> = sim.fields.mhd.as_ref().map(|mhd| {
            mhd.bcell
                .b
                .iter()
                .map(|field| field.view().at(coord).to_f64())
                .collect()
        });
        // the two faces bounding the cell on each grid axis
        let bface: Option<Vec<(f64, f64)>> = sim.fields.mhd.as_ref().map(|mhd| {
            (0..D)
                .map(|dd| {
                    let mut hi = coord;
                    hi[dd] += 1;
                    (mhd.bface.b[dd].view().at(coord).to_f64(), mhd.bface.b[dd].view().at(hi).to_f64())
                })
                .collect()
        });
        let cs2 = sim.fields.cs2.as_ref().map(|field| field.view().at(coord).to_f64());
        let accepted = symbi_hydro::traced_recovery::host_interior_accepts::<DOF>(
            rho,
            pre,
            &symbi_algebra::Tensor::new(std::array::from_fn(|k| vel[k])),
            mag.as_ref()
                .map(|m| symbi_algebra::Tensor::new(std::array::from_fn(|k| m.get(k).copied().unwrap_or(0.0))))
                .as_ref(),
        );
        return Some(format!(
            "coord={coord:?}, status={} (code {status}), interior rule on these values: {}, \
             prim=(rho={rho:.17e}, vel={vel:?}, pre={pre:?}), cons=(den={den:.17e}, mom={mom:?}, nrg={nrg:?}), \
             bcell={mag:?}, bface={bface:?}, cs2={cs2:?}",
            symbi_hydro::c2p_result::ErrorCode(status),
            if accepted { "accepted" } else { "rejected" },
        ));
    }
    None
}
