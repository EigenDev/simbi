// =============================================================================
// diagnostics.rs
//
// report recovery failures and step diagnostics.
//
// usage:
//   cargo check -p symbi
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use super::{
    Eos, ExecutionSpace, FieldStore, MemorySpace, MemoryStorage, Metric, Regime,
    SimStateGeneric,
};

/// the combined c2p status of the decision regions. host-dereferenceable storage scans the status
/// channel in place; device-local storage reduces it on the device to its largest code, and a
/// failed recovery alone downloads the channel to combine the codes of every failed cell.
pub(crate) fn c2p_status<const D: usize, const DOF: usize, Mem, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, Mem, Sc>,
) -> symbi_hydro::c2p_result::ErrorCode
where
    Mem: MemoryStorage + Sync,
{
    if let Some(host) = store.host() {
        return crate::sim::hydro_ops::scan_c2p_errors(host);
    }
    let regions = store.composite_ownership.decision_regions(&store.geom.interior);
    let status = &store.fields.c2p_error;
    let worst = regions
        .iter()
        .map(|region| crate::regimes::substrate_gpu::field_reduce(status, region, symbi_ir::emit::ReductionOp::Max))
        .fold(0.0, f64::max);
    if worst == 0.0 {
        return symbi_hydro::c2p_result::ErrorCode(0);
    }
    let codes = status.download().expect("the c2p status transfer");
    let allocated = status.domain();
    let combined = regions
        .iter()
        .flat_map(|region| region.iter())
        .fold(0u8, |acc, c| acc | codes[allocated.flat_index(c)].to_f64() as u8);
    symbi_hydro::c2p_result::ErrorCode(combined)
}

/// on a failed CFL estimate, locate the first nonfinite interior state and report
/// its cell index, physical coordinates and values in one host scan.
pub(super) fn report_first_nonfinite_cell<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
) -> Option<[isize; D]>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    let mhd = sim.fields.mhd.as_ref();
    for c in sim.geom.interior.iter() {
        let den = sim.fields.cons.den.view().at(c).to_f64();
        let nrg = sim
            .fields
            .cons
            .nrg_field()
            .map(|f| f.view().at(c).to_f64())
            .unwrap_or(0.0);
        let b_bad = mhd.map_or(false, |m| {
            (0..DOF).any(|k| !m.bcell[k].view().at(c).to_f64().is_finite())
        });
        if !den.is_finite() || !nrg.is_finite() || b_bad {
            let x = sim.geom.cell_coord(c);
            eprintln!(
                "[nan-locator] iter {}: first non-finite interior cell at index {:?} (x = {:?}): \
                 den={:e} nrg={:e}{}",
                sim.iteration,
                c,
                x,
                den,
                nrg,
                if b_bad { " cell-B non-finite" } else { "" },
            );
            return Some(c);
        }
    }
    eprintln!(
        "[nan-locator] iter {}: dt went non-finite but no non-finite conserved cell was found in the \
         interior — the NaN is in a transient stage (flux / prim / ghost) or a staggered face B; \
         rerun with SYMBI_TRACE_CELL=i,j[,k] to trace a suspect cell across stages.",
        sim.iteration,
    );
    None
}

// emit a 3-wide-on-each-axis neighborhood of trace lines around `center`.
// for D=2 -> 9 lines; for D=3 -> 27 lines. each line is tagged with its
// offset from center so diff'd output shows which neighbor first
// diverges between CPU and GPU.
pub(super) fn emit_trace_neighborhood<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    center: [isize; D],
) where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    fn rec<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
        sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
        center: [isize; D],
        offset: [isize; D],
        axis: usize,
    ) where
        Sc: Scalar + OrderedNumeric,
        R: Regime<Sc, D>,
        M: Metric<Sc, D> + Copy,
        E: Eos<Sc>,
        S: ExecutionSpace,
        Mem: MemorySpace,
    {
        if axis == D {
            let mut c = center;
            for a in 0..D {
                c[a] += offset[a];
            }
            emit_trace_line(sim, c, &offset);
        } else {
            // SYMBI_TRACE_RADIUS env var sets the half-width; default 1 -> 3x3.
            // 2 -> 5x5 covers PLM stencil reach (radius-2 along each axis).
            let r: isize = std::env::var("SYMBI_TRACE_RADIUS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            for d in -r..=r {
                let mut o = offset;
                o[axis] = d;
                rec(sim, center, o, axis + 1);
            }
        }
    }
    rec(sim, center, [0; D], 0);
}

// emit one trace line for the SYMBI_TRACE_CELL diagnostic. format chosen
// for easy `diff` between CPU and GPU runs: fixed columns, hex floats so
// rounding differences show up exactly. coord must be inside the
// allocated domain or the line is suppressed.
fn emit_trace_line<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    coord: [isize; D],
    offset: &[isize; D],
) where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    if !sim.geom.allocated.contains(coord) {
        return;
    }
    // print as both decimal (human-readable) and bit pattern (exact compare)
    // so both value inspection and a `diff` across runs can find the first iter
    // where any bit changes.
    let fmt = |value: Sc| {
        let value = value.to_f64();
        if size_of::<Sc>() == size_of::<f32>() {
            format!("{value:.8e}({:08x})", (value as f32).to_bits())
        } else {
            format!("{value:.16e}({:016x})", value.to_bits())
        }
    };
    // tag with offset so multiple cells per iter are distinguishable in diff
    let off_tag = match D {
        2 => format!("[{:+},{:+}]", offset[0], offset[1]),
        3 => format!("[{:+},{:+},{:+}]", offset[0], offset[1], offset[2]),
        _ => format!("{:?}", offset),
    };
    let den = *sim.fields.cons.den.view().at(coord);
    let mut parts = format!(
        "iter={} off={} t={:.6e} den={}",
        sim.iteration,
        off_tag,
        sim.time,
        fmt(den)
    );
    for dd in 0..D {
        parts.push_str(&format!(
            " mom{}={}",
            dd,
            fmt(*sim.fields.cons.mom[dd].view().at(coord))
        ));
    }
    if let Some(nrg) = sim.fields.cons.nrg_field() {
        parts.push_str(&format!(" nrg={}", fmt(*nrg.view().at(coord))));
    }
    parts.push_str(&format!(
        " rho={}",
        fmt(*sim.fields.prim.rho.view().at(coord))
    ));
    for dd in 0..D {
        parts.push_str(&format!(
            " v{}={}",
            dd,
            fmt(*sim.fields.prim.vel[dd].view().at(coord))
        ));
    }
    if let Some(pre) = sim.fields.prim.pre_field() {
        parts.push_str(&format!(" p={}", fmt(*pre.view().at(coord))));
    }
    if let Some(mhd) = sim.fields.mhd.as_ref() {
        for dd in 0..D {
            parts.push_str(&format!(
                " bcell{}={}",
                dd,
                fmt(*mhd.bcell[dd].view().at(coord))
            ));
        }
        // bface[d] at coord = value at lower-d face of cell coord
        for dd in 0..D {
            parts.push_str(&format!(
                " bface{}={}",
                dd,
                fmt(*mhd.bface[dd].view().at(coord))
            ));
        }
        // bflux[dir][k] = direction-dir flux of B-component-k. value at the
        // lower-dir face of cell coord. dump all D*D for full visibility into
        // the magnetic chain (some are zero by construction in pure MHD).
        for dir in 0..D {
            for k in 0..D {
                parts.push_str(&format!(
                    " bflux{}{}={}",
                    dir,
                    k,
                    fmt(*mhd.bflux[dir][k].view().at(coord))
                ));
            }
        }
        // efield[d] at coord. for 2D only efield[0] (= Ez at cell corner)
        // is meaningful; for 3D all three components.
        for dd in 0..D {
            parts.push_str(&format!(
                " ef{}={}",
                dd,
                fmt(*mhd.efield[dd].view().at(coord))
            ));
        }
    }
    eprintln!("SYMBI_TRACE: {}", parts);
}
