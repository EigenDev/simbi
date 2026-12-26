// =============================================================================
// transfers.rs
//
// generate ghost fills and grid transfer kernels.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Geom, MAX_SOURCE_BODIES, chi_c2p_gv, chi_flux_gv, chi_godunov_gv, chi_snapshot_gv, emit_gv,
    godunov_mass_gv,
};

// the single-scalar lattice-map ghost fill — the staggered bface transverse-halo
// fill dispatches it per component (any cell- or face-anchored scalar works; the
// buffer resolves coords against its own staggered lo).
pub(super) fn gen_scalar_ghost_fill(out_dir: &str) {
    let program = symbi_discretize::scalar_ghost_fill_gv(3);
    emit_gv(out_dir, "scalar_ghost_fill_3d", 3, &program);
}

// amr transfer kernels (gv_refinement.rs builders): one restrict + three prolong
// orders per dimension, refinement ratio 2. field-agnostic single scalar
// src/dst, dispatched per component via dispatch_fields_each.
pub(super) fn gen_refine_transfer(out_dir: &str, ndim: u8) {
    use symbi_discretize::{
        ProlongOrder, field_axpy_shift_gv, field_copy_gv, field_fill_gv, field_lincomb_gv,
        field_product_gv, refine_acc_face_gv,
        refine_prolong_gv, refine_restrict_face_gv, refine_restrict_gv,
    };
    // names via `KernelId` — the same source the dispatch reads, so the registry
    // key and the lookup key stay in lockstep.
    use symbi_ir::{KernelId, ProlongTag};
    let nd = ndim as usize;
    let program = refine_restrict_gv(nd, 2);
    emit_gv(
        out_dir,
        KernelId::RefineRestrict { ndim }.name(),
        ndim,
        &program,
    );
    // register / snapshot utilities (the amr gpu pass).
    let program = field_copy_gv(nd);
    emit_gv(
        out_dir,
        KernelId::FieldCopy { ndim }.name(),
        ndim,
        &program,
    );
    let program = field_fill_gv(nd);
    emit_gv(
        out_dir,
        KernelId::FieldFill { ndim }.name(),
        ndim,
        &program,
    );
    let program = field_axpy_shift_gv(nd);
    emit_gv(
        out_dir,
        KernelId::FieldAxpyShift { ndim }.name(),
        ndim,
        &program,
    );
    // the Krylov recurrences of the implicit magnetic-slip solve: the in-place linear combination
    // and the inner-product integrand (reduced by the field reduction).
    let program = field_lincomb_gv(nd);
    emit_gv(
        out_dir,
        KernelId::FieldLincomb { ndim }.name(),
        ndim,
        &program,
    );
    let program = field_product_gv(nd);
    emit_gv(
        out_dir,
        KernelId::FieldProduct { ndim }.name(),
        ndim,
        &program,
    );
    // the coincident-node accumulation of the two-dimensional corner-EMF register.
    let program = symbi_discretize::refine_acc_node_gv(nd, 2);
    emit_gv(out_dir, &format!("refine_acc_node_{ndim}d"), ndim, &program);
    // staggered face restriction + prolongation (mhd bface) + the accumulating
    // child sum (fine flux register): one instance per face-normal axis.
    for ax in 0..ndim {
        let axu = ax as usize;
        let program = refine_restrict_face_gv(nd, 2, axu);
        emit_gv(
            out_dir,
            KernelId::RefineRestrictFace { axis: ax, ndim }.name(),
            ndim,
            &program,
        );
        let program = symbi_discretize::refine_prolong_face_gv(nd, 2, axu);
        emit_gv(
            out_dir,
            KernelId::RefineProlongFace { axis: ax, ndim }.name(),
            ndim,
            &program,
        );
        let program = refine_acc_face_gv(nd, 2, axu);
        emit_gv(
            out_dir,
            KernelId::RefineAccFace { axis: ax, ndim }.name(),
            ndim,
            &program,
        );
        let program = symbi_discretize::refine_acc_edge_gv(nd, 2, axu);
        emit_gv(
            out_dir,
            KernelId::RefineAccEdge { axis: ax, ndim }.name(),
            ndim,
            &program,
        );
    }
    for (tag, order) in [
        (ProlongTag::Pcm, ProlongOrder::Pcm),
        (ProlongTag::Plm, ProlongOrder::Plm),
        (ProlongTag::Ppm, ProlongOrder::Ppm),
        (ProlongTag::Quartic, ProlongOrder::Quartic),
    ] {
        let program = refine_prolong_gv(nd, 2, order);
        emit_gv(
            out_dir,
            KernelId::RefineProlong { order: tag, ndim }.name(),
            ndim,
            &program,
        );
        // multi-field (prim batch) prolong: 3D hot path only, ncomp 4 (isothermal)
        // and 5 (adiabatic/rhd) — one launch over the whole prim set. the `_1t`
        // twin reads a single pre-lerped coarse buffer per component (half the
        // gather traffic); `field_lerp` is the coarse-side pass that feeds it.
        if ndim == 3 {
            for ncomp in [4u8, 5u8] {
                let program =
                    symbi_discretize::refine_prolong_multi_gv(nd, 2, order, ncomp as usize);
                emit_gv(
                    out_dir,
                    KernelId::RefineProlongMulti {
                        order: tag,
                        ncomp,
                        ndim,
                    }
                    .name(),
                    ndim,
                    &program,
                );
                let program =
                    symbi_discretize::refine_prolong_multi_1t_gv(nd, 2, order, ncomp as usize);
                emit_gv(
                    out_dir,
                    KernelId::RefineProlongMulti1t {
                        order: tag,
                        ncomp,
                        ndim,
                    }
                    .name(),
                    ndim,
                    &program,
                );
                // the axis-split sweep passes: one per axis.
                for axis in 0..3u8 {
                    let program = symbi_discretize::refine_prolong_sweep_multi_gv(
                        nd,
                        2,
                        order,
                        axis as usize,
                        ncomp as usize,
                    );
                    emit_gv(
                        out_dir,
                        KernelId::RefineProlongSweep {
                            order: tag,
                            axis,
                            ncomp,
                            ndim,
                        }
                        .name(),
                        ndim,
                        &program,
                    );
                }
            }
        }
    }
    if ndim == 3 {
        for ncomp in [4u8, 5u8] {
            let program = symbi_discretize::field_lerp_multi_gv(nd, ncomp as usize);
            emit_gv(
                out_dir,
                KernelId::FieldLerpMulti { ncomp, ndim }.name(),
                ndim,
                &program,
            );
        }
    }
    // the balance-aware coarse-fine transfer pair: the fused lerp+encode over
    // the coarse parent region and the fine-ghost decode, bracketing the
    // unchanged prolong kernels so departures from one hydrostatic anchor are
    // what gets interpolated. cartesian gamma-law, ncomp = ndim + 2.
    let program = symbi_discretize::wb_cf_lerp_encode_gv(nd, nd + 2, MAX_SOURCE_BODIES);
    emit_gv(
        out_dir,
        KernelId::WbCfLerpEncode { ndim }.name(),
        ndim,
        &program,
    );
    let program = symbi_discretize::wb_cf_decode_gv(nd, MAX_SOURCE_BODIES);
    emit_gv(
        out_dir,
        KernelId::WbCfDecode { ndim }.name(),
        ndim,
        &program,
    );
    for ncomp in [ndim + 1, ndim + 2] {
        let program = symbi_discretize::wb_target_decode_gv(nd, ncomp as usize);
        emit_gv(
            out_dir,
            KernelId::WbTargetDecode { ncomp, ndim }.name(),
            ndim,
            &program,
        );
    }
    let program = symbi_discretize::wb_band_decode_gv(nd, MAX_SOURCE_BODIES);
    emit_gv(
        out_dir,
        KernelId::WbBandDecode { ndim }.name(),
        ndim,
        &program,
    );
    // the balanced restriction triple: the fine encode under a coarse seam band
    // (chained from the uncovered coarse cell across the seam), the band decode
    // with its conservative fallback, and the gamma-law energy rebuild.
    for axis in 0..nd {
        let program = symbi_discretize::wb_band_encode_gv(nd, MAX_SOURCE_BODIES, axis);
        emit_gv(
            out_dir,
            KernelId::WbBandEncode {
                ndim,
                axis: axis as u8,
            }
            .name(),
            ndim,
            &program,
        );
    }
    for axis in 0..nd {
        let program = symbi_discretize::wb_band_encode_anchored_gv(nd, MAX_SOURCE_BODIES, axis);
        emit_gv(
            out_dir,
            KernelId::WbBandEncodeAnchored {
                ndim,
                axis: axis as u8,
            }
            .name(),
            ndim,
            &program,
        );
    }
    let program = symbi_discretize::band_energy_gv(nd);
    emit_gv(
        out_dir,
        KernelId::BandEnergy { ndim }.name(),
        ndim,
        &program,
    );
}

// passive-scalar (dye) transport: the donor-cell D_chi update from the
// materialized mass flux, plus its concentration recovery and rk snapshot.
// cartesian flat charts, every dimension; euler + rk2 stage forms.
pub(super) fn gen_chi_kernels(out_dir: &str, ndim: u8) {
    // the per-axis interface dye flux, one kernel per sweep direction like the gas flux.
    for dir in 0..ndim as usize {
        let program = chi_flux_gv(ndim as usize, dir);
        emit_gv(
            out_dir,
            &format!("chi_flux_{dir}_{ndim}d"),
            ndim,
            &program,
        );
    }
    let program = chi_godunov_gv(ndim as usize);
    emit_gv(out_dir, &format!("chi_godunov_{ndim}d"), ndim, &program);
    let program = chi_c2p_gv();
    emit_gv(out_dir, &format!("chi_c2p_{ndim}d"), ndim, &program);
    let program = chi_snapshot_gv();
    emit_gv(out_dir, &format!("chi_snapshot_{ndim}d"), ndim, &program);
}

// single mass law, writing to a separate output buffer — the gv divergence + update.
pub(super) fn gen_godunov_mass_1d(out_dir: &str) {
    let g = Geom::cart(1);
    let program = godunov_mass_gv(g.coords, &g.spacing, &g.axes, 1);
    emit_gv(out_dir, "godunov_mass_1d", 1, &program);
}
