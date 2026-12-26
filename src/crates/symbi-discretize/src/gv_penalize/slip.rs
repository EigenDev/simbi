// =============================================================================
// slip.rs
//
// form the slip electric field from gathered currents.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Coords, CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, Gv, KernelProgram, KernelWrite, PhysComp,
    Spacing, Tensor, TraceCx, body_mask_sdf, cell_geometry_gv, centroid_to_cartesian,
    gv_axis_width, tag_body_mask, trace, trace_kernel,
};

/// the magnetic-slip cell pass (3D cartesian): the per-cell quadrature vector
/// `F_q = A(B_q) (R J)_q`, the intermediate the edge pass scatters to the oriented edge EMF.
/// `B_q` is the cell-centered field `bcell` (the forward face-average). `(R J)_q[d]` gathers the
/// four `d`-edge currents bounding the cell (forward transverse offsets, weight 1/4), each edge
/// current the discrete `curl B` from backward face differences. the dyad coefficient
/// `a_B chi_B` closes on the local drain rate `lambda_rho` (the same `spherical_drain_rate` the
/// material drain applies) and the shell mask `chi_B`, so `a_B = ell_B^2 lambda_rho / ((|B|^2 +
/// B_0^2) D_B)`. writes `fq_0..2`. explicit oracle: it validates the operator's signs, staggering,
/// and energy law and carries the diffusive stability limit `dt <~ dx^2 / eta_B`.
/// the gathered midpoint current `(R J)_q[d]` at the cell, `d = 0..3`: 1/4 the sum over the four
/// d-edges bounding the cell (forward transverse offsets) of the edge current
/// `(curl B)_d = dB_p2/dx_p1 - dB_p1/dx_p2`, each from backward differences of the staggered
/// face field `bf_c` (`CtFaceCt::BFaceComp`). the slip cell pass forms its dyad on this gather and
/// the dissipation pass contracts it with the dyad output, so `<(R J)_q, F_q>` per cell is the
/// midpoint quadratic of the operator.
fn gathered_current_gv<'t>(cx: TraceCx<'t>, inv_dx: &[Gv<'t>]) -> Vec<Gv<'t>> {
    let bface = |c: usize, off: &[i32]| {
        crate::gv::gv_field_at(cx, &format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c)), 3, off)
    };
    let quarter = Gv::from_f64(0.25);
    (0..3)
        .map(|d| {
            let p1 = (d + 1) % 3;
            let p2 = (d + 2) % 3;
            let curl_at = |eoff: [i32; 3]| -> Gv<'t> {
                let mut o_mp1 = eoff;
                o_mp1[p1] -= 1;
                let mut o_mp2 = eoff;
                o_mp2[p2] -= 1;
                (bface(p2, &eoff) - bface(p2, &o_mp1)) * inv_dx[p1]
                    - (bface(p1, &eoff) - bface(p1, &o_mp2)) * inv_dx[p2]
            };
            let mut e1 = [0, 0, 0];
            e1[p1] = 1;
            let mut e2 = [0, 0, 0];
            e2[p2] = 1;
            let mut e12 = [0, 0, 0];
            e12[p1] = 1;
            e12[p2] = 1;
            (curl_at([0, 0, 0]) + curl_at(e1) + curl_at(e2) + curl_at(e12)) * quarter
        })
        .collect()
}

/// the entering gas internal energy density of the magnetic-slip predictor,
/// `e_g^0 = E - |mom|^2/(2 rho) - |B_cell|^2/2`, written to the `slip_ge` cell scratch the slip
/// coefficient's sound speed reads. 3D cartesian adiabatic MHD.
pub fn slip_gas_energy_3d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let den = cx.field("den", symbi_ir::FieldRef::cons_den());
        let mom: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("mom_{c}"), symbi_ir::FieldRef::cons_mom(c as u8)))
            .collect();
        let nrg = cx.field("nrg", symbi_ir::FieldRef::cons_nrg());
        let b_q: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();
        let half = Gv::from_f64(0.5);
        let mom_sq = mom.iter().fold(Gv::ZERO, |s, m| s + *m * *m);
        let b_sq = b_q.iter().fold(Gv::ZERO, |s, b| s + *b * *b);
        let e_g = nrg - half * mom_sq / den - half * b_sq;
        vec![KernelWrite::new("slip_ge_new", CtCellCt::SlipGasEnergy, e_g.node())]
    });
    KernelProgram::new(kernel, writes)
}

/// the per-cell magnetic dissipation rate of the slip operator on the state the quadrature was
/// formed on, `qdot_c = (R J)_c . F_q,c`, with `(R J)_c` gathered from the staggered field the
/// kernel is bound to and `F_q` the slip cell pass output. nonnegative cell by cell, since
/// `F_q = A (R J)` with `A` positive semidefinite. 3D cartesian.
pub fn slip_dissipation_3d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let inv_dx: Vec<Gv> = (0..3)
            .map(|a| Gv::ONE / cx.scalar(&format!("dx_{a}")))
            .collect();
        let j_q = gathered_current_gv(cx, &inv_dx);
        let f_q: Vec<Gv> = (0..3)
            .map(|c| crate::gv::ct_field(cx, CtCellCt::SlipQuadrature(PhysComp::new(c))))
            .collect();
        let qdot = (0..3).fold(Gv::ZERO, |s, c| s + j_q[c] * f_q[c]);
        vec![KernelWrite::new("slip_qdot_new", CtCellCt::SlipDissipation, qdot.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the magnetic-slip commit's energy deposit through the face-to-cell defect bridge:
/// `E += (M_cc^1 - M_cc^0) + dt qdot`, with `M_cc^1 = |B_cell|^2/2` from the committed cell field,
/// `M_cc^0 = |interp(B^0)|^2/2` from the substep-input faces the kernel is bound to (the forward
/// face average), and `qdot` the midpoint dissipation rate. the gas internal energy then gains
/// exactly `dt qdot` per cell and the cell-summed total energy changes by the operator's
/// face-Hodge dissipation alone. 3D cartesian adiabatic MHD; writes the total energy in place.
pub fn slip_commit_energy_3d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let nrg = cx.field("nrg", symbi_ir::FieldRef::cons_nrg());
        let b_new: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();
        let half = Gv::from_f64(0.5);
        let b_old: Vec<Gv> = (0..3)
            .map(|c| {
                let mut up = [0, 0, 0];
                up[c] = 1;
                let lo = crate::gv::gv_field_at(
                    cx,
                    &format!("bf_{c}"),
                    CtFaceCt::BFaceComp(PhysComp::new(c)),
                    3,
                    &[0, 0, 0],
                );
                let hi = crate::gv::gv_field_at(
                    cx,
                    &format!("bf_{c}"),
                    CtFaceCt::BFaceComp(PhysComp::new(c)),
                    3,
                    &up,
                );
                half * (lo + hi)
            })
            .collect();
        let qdot = crate::gv::ct_field(cx, CtCellCt::SlipDissipation);
        let m_new = b_new.iter().fold(Gv::ZERO, |s, b| s + *b * *b) * half;
        let m_old = b_old.iter().fold(Gv::ZERO, |s, b| s + *b * *b) * half;
        let e = nrg + (m_new - m_old) + dt * qdot;
        vec![KernelWrite::new("nrg_new", symbi_ir::FieldRef::cons_nrg(), e.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the magnetic-energy shift around the material drain on a magnetized gas, pointwise:
/// `E += scale |B_cell|^2`, with `scale = -1/2` stripping the cell magnetic energy before the
/// hydrodynamic drain acts on the gas energy alone and `+1/2` restoring it after. `B_cell` is
/// untouched by the drain, so the sandwich is exact. the `dof` cell components sum in order.
pub fn mhd_energy_shift_gv(dof: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let scale = cx.scalar("scale");
        let energy = cx.field("e", "e");
        let b: Vec<Gv> = (0..dof)
            .map(|k| {
                let key = format!("b_{k}");
                cx.field(&key, key.as_str())
            })
            .collect();
        let bsq = b.iter().fold(Gv::ZERO, |sum, v| sum + *v * *v);
        let e = energy + scale * bsq;
        vec![KernelWrite::new("e", "e", e.node())]
    })
}

/// the local Alfven stiffness `|B_cell|^2 / rho` of a cell, pointwise, zero where the density is
/// not positive: the field the drain's fast-magnetosonic rate lift reads at its domain maximum.
pub fn mhd_alfven_stiffness_gv(dof: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("rho", "rho");
        let b: Vec<Gv> = (0..dof)
            .map(|k| {
                let key = format!("b_{k}");
                cx.field(&key, key.as_str())
            })
            .collect();
        let bsq = b.iter().fold(Gv::ZERO, |sum, v| sum + *v * *v);
        let positive = rho.cmp_gt(Gv::ZERO);
        let v = Gv::select(positive, bsq / rho, Gv::ZERO);
        vec![KernelWrite::new("s", "s", v.node())]
    })
}

/// the frozen dyad coefficient `a_B chi_B` of the slip operator at the cell, from the coefficient
/// state `b_q` (the cell-centered field the operator is frozen on) and the cell gas state. the
/// local drain rate lambda_rho = 1/tau_rho is the one the material drain reads: the fast-
/// magnetosonic cell-crossing rate on the cell's own local Alfven term |B|^2/rho lifted by free
/// fall. on an adiabatic closure the gas sound speed comes from the predicted midpoint gas
/// internal energy density e_g* staged in `slip_ge` (cs^2 = gamma(gamma-1) e_g*/rho), so the
/// drain clock tracks the substep-midpoint gas state without consulting the endpoint-reconciled
/// total energy; on an isothermal closure it is the prescribed sound speed `cs`, and the kernel
/// binds no energy slot. the shell mask chi_B reads the physical distance from the cell center to
/// the body surface, and a_B = ell_B^2 / ((|B|^2 + B_0^2) D_B tau_rho) with
/// ell_B = slip_length_ratio w.
fn slip_dyad_coefficient_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    has_energy: bool,
    b_q: &[Gv<'t>],
) -> Gv<'t> {
    let den = cx.field("den", symbi_ir::FieldRef::cons_den());
    let b_sq = b_q.iter().fold(Gv::ZERO, |s, b| s + *b * *b);
    let cs = if has_energy {
        let gamma = cx.scalar("gamma");
        let e_g = crate::gv::ct_field(cx, CtCellCt::SlipGasEnergy);
        (gamma * (gamma - Gv::ONE) * e_g / den).sqrt()
    } else {
        crate::gv::iso_cs2_gv(cx).sqrt()
    };
    let c_drain = cx.scalar("c_drain");
    let mut min_w = gv_axis_width(cx, 0, Spacing::Uniform);
    for ax in 1..ndim {
        min_w = min_w.min(gv_axis_width(cx, ax, Spacing::Uniform));
    }
    let inv_cd_dx = Gv::ONE / (c_drain * min_w);
    let lambda_rho = symbi_ib::drain::local_drain_rate(
        cs,
        b_sq,
        den,
        inv_cd_dx,
        cx.scalar("body_0_mass"),
        cx.scalar("body_0_racc"),
    );

    let geo = cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], &axes[..ndim], ndim);
    // the body position carries one scalar per gridded axis; an ungridded slot sits at zero for
    // both the center and the cell, so the mask distance of a 2.5D run is the in-plane distance:
    // the removal region is a cylinder along the missing axis.
    let center: [Gv; 3] = std::array::from_fn(|a| {
        if a < ndim {
            cx.scalar(&format!("body_0_pos_{a}"))
        } else {
            Gv::ZERO
        }
    });
    let x_cart = centroid_to_cartesian(coords, ndim, axes, &geo.centroid);
    let x: [Gv; 3] = std::array::from_fn(|a| if a < x_cart.len() { x_cart[a] } else { Gv::ZERO });
    let phi = body_mask_sdf(cx, center).dist(x);
    let w = cx.scalar("slip_w");
    let placement = cx.scalar("slip_placement");
    let chi_b = symbi_ib::magnetic_slip::chi_shell(phi, w, placement);
    tag_body_mask(cx, &chi_b, coords, ndim, axes, None, false);

    let ell_b = cx.scalar("slip_ell_ratio") * w;
    let a_b = symbi_ib::magnetic_slip::slip_coefficient(
        ell_b,
        b_sq,
        cx.scalar("slip_b0"),
        cx.scalar("slip_d_b"),
        Gv::ONE / lambda_rho,
    );
    a_b * chi_b
}

/// the 2.5D current of the operand at the cell, `R B = (D_y B_z, -D_x B_z, G_z(B_x, B_y))`: central
/// differences of the operand's cell `B_z` (`slip_bz`) and the 1/4-weighted gather of the four corner
/// z-edge currents from backward differences of the staggered faces `bf_c`.
fn mixed_current_2d_gv<'t>(cx: TraceCx<'t>, inv_dx: &[Gv<'t>]) -> [Gv<'t>; 3] {
    let half = Gv::from_f64(0.5);
    let bz = |off: &[i32]| crate::gv::gv_field_at(cx, &CtWireName::SlipBz.render(), CtCellCt::SlipOperandBz, 2, off);
    let bface = |c: usize, off: &[i32]| {
        crate::gv::gv_field_at(cx, &format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c)), 2, off)
    };
    let j_x = (bz(&[0, 1]) - bz(&[0, -1])) * half * inv_dx[1];
    let j_y = Gv::ZERO - (bz(&[1, 0]) - bz(&[-1, 0])) * half * inv_dx[0];
    let curl_at = |eoff: [i32; 2]| -> Gv<'t> {
        let mx = [eoff[0] - 1, eoff[1]];
        let my = [eoff[0], eoff[1] - 1];
        (bface(1, &eoff) - bface(1, &mx)) * inv_dx[0] - (bface(0, &eoff) - bface(0, &my)) * inv_dx[1]
    };
    let j_z = (curl_at([0, 0]) + curl_at([1, 0]) + curl_at([0, 1]) + curl_at([1, 1]))
        * Gv::from_f64(0.25);
    [j_x, j_y, j_z]
}

/// the 2.5D per-cell magnetic dissipation rate `qdot = (R B) . F_q` with the mixed current gathered
/// from the bound faces and the operand's cell `B_z`: all three components of the current enter,
/// so the predicted heat and the committed heat carry the out-of-plane channel.
pub fn slip_dissipation_2d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let inv_dx: Vec<Gv> = (0..2)
            .map(|a| Gv::ONE / cx.scalar(&format!("dx_{a}")))
            .collect();
        let j = mixed_current_2d_gv(cx, &inv_dx);
        let f_q: Vec<Gv> = (0..3)
            .map(|c| crate::gv::ct_field(cx, CtCellCt::SlipQuadrature(PhysComp::new(c))))
            .collect();
        let qdot = (0..3).fold(Gv::ZERO, |s, c| s + j[c] * f_q[c]);
        vec![KernelWrite::new("slip_qdot_new", CtCellCt::SlipDissipation, qdot.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the 2.5D commit's energy deposit through the face-to-cell defect bridge:
/// `E += dM_cell + dt qdot` with `dM_cell = dM_xy,interp + (B_z^1)^2/2 - (B_z^0)^2/2`. the in-plane
/// part is the change of the interpolated cell energy, `M_xy^1` from the committed cell field and
/// `M_xy^0` from the substep-input faces the kernel is bound to; the out-of-plane part carries no
/// defect, `B_z` being cell-centered in both states, with `B_z^0` read from the bound `slip_bz`.
pub fn slip_commit_energy_2d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let nrg = cx.field("nrg", symbi_ir::FieldRef::cons_nrg());
        let b_new: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();
        let half = Gv::from_f64(0.5);
        let b_old_xy: Vec<Gv> = (0..2)
            .map(|c| {
                let mut up = [0, 0];
                up[c] = 1;
                let lo = crate::gv::gv_field_at(cx, &format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c)), 2, &[0, 0]);
                let hi = crate::gv::gv_field_at(cx, &format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c)), 2, &up);
                half * (lo + hi)
            })
            .collect();
        let bz_old = crate::gv::ct_field(cx, CtCellCt::SlipOperandBz);
        let qdot = crate::gv::ct_field(cx, CtCellCt::SlipDissipation);
        let m_new = b_new.iter().fold(Gv::ZERO, |s, b| s + *b * *b) * half;
        let m_old = (b_old_xy[0] * b_old_xy[0] + b_old_xy[1] * b_old_xy[1] + bz_old * bz_old) * half;
        let e = nrg + (m_new - m_old) + dt * qdot;
        vec![KernelWrite::new("nrg_new", symbi_ir::FieldRef::cons_nrg(), e.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the 2.5D slip cell pass (cartesian x-y grid, three vector components). the operand lives on the
/// mixed complex F_x + F_y + C_z: the in-plane components on staggered faces, the out-of-plane
/// `B_z` at cell centers (`slip_bz`). its current at the cell is
///   R B = (D_y B_z, -D_x B_z, G_z(B_x, B_y)),
/// with D_x, D_y central differences of the cell `B_z` and G_z the 1/4-weighted gather of the four
/// corner z-edge currents (backward face differences), so the dissipative operator R* A R closes on
/// the face-plus-cell inner product with R* the exact transpose. the dyad coefficient is frozen on
/// the cell field `bc_c` (the interpolated in-plane components and the coefficient state's `B_z`),
/// which coincides with the operand for the explicit operator. writes F_q = a_B chi_B (|B|^2 I - B B) R B.
pub fn body_slip_quadrature_2d_gv(coords: Coords, has_energy: bool) -> KernelProgram {
    let ndim = 2usize;
    let axes: &[usize] = &[0, 1];
    let (kernel, writes) = trace(|cx| {
        let b_q: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();
        let inv_dx: Vec<Gv> = (0..2)
            .map(|a| Gv::ONE / cx.scalar(&format!("dx_{a}")))
            .collect();
        let [j_x, j_y, j_z] = mixed_current_2d_gv(cx, &inv_dx);

        let coeff = slip_dyad_coefficient_gv(cx, coords, ndim, axes, has_energy, &b_q);
        let b_vec = Tensor::new([b_q[0], b_q[1], b_q[2]]);
        let j_vec = Tensor::new([j_x, j_y, j_z]);
        let f_q = symbi_ib::magnetic_slip::slip_apply(coeff, &b_vec, &j_vec);
        (0..3)
            .map(|c| {
                KernelWrite::new(
                    format!("fq_{c}_new"),
                    CtCellCt::SlipQuadrature(PhysComp::new(c)),
                    f_q[c].node(),
                )
            })
            .collect::<Vec<_>>()
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the 2.5D slip edge pass: scatter the out-of-plane quadrature component to the corner z-edge EMF,
/// `efield += (R^* F)_z`, reading `fq_2` at the four cells sharing the corner (backward offsets,
/// weight 1/4): the exact transpose of the cell pass's corner gather. the shared CT curl then
/// consumes the augmented EMF, so the in-plane transport is div-B-clean.
pub fn body_slip_emf_2d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let emf = crate::gv::ct_field(cx, CtEdgeCt::Emf);
        let fq = |off: &[i32]| {
            crate::gv::gv_field_at(
                cx,
                &CtWireName::Fq(PhysComp::new(2)).render(),
                CtCellCt::SlipQuadrature(PhysComp::new(2)),
                2,
                off,
            )
        };
        let scattered = (fq(&[0, 0]) + fq(&[-1, 0]) + fq(&[0, -1]) + fq(&[-1, -1])) * Gv::from_f64(0.25);
        let emf_new = emf + scattered;
        vec![KernelWrite::new("emf_new", CtEdgeCt::Emf, emf_new.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the 2.5D slip out-of-plane update, `B_z -= dt (D_x F_y - D_y F_x)`: the transpose of the cell
/// current gather `(D_y B_z, -D_x B_z)` applied to the in-plane quadrature components, in flux form
/// (the central difference is the divergence of the face-averaged flux `(F_y, -F_x)`, so the update
/// telescopes). in place on the operand's `B_z` slot.
pub fn body_slip_bz_2d_gv() -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let inv_dx: Vec<Gv> = (0..2)
            .map(|a| Gv::ONE / cx.scalar(&format!("dx_{a}")))
            .collect();
        let half = Gv::from_f64(0.5);
        let bz = crate::gv::ct_field(cx, CtCellCt::SlipOperandBz);
        let fq = |c: usize, off: &[i32]| {
            crate::gv::gv_field_at(cx, &format!("fq_{c}"), CtCellCt::SlipQuadrature(PhysComp::new(c)), 2, off)
        };
        let dx_fy = (fq(1, &[1, 0]) - fq(1, &[-1, 0])) * half * inv_dx[0];
        let dy_fx = (fq(0, &[0, 1]) - fq(0, &[0, -1])) * half * inv_dx[1];
        let bz_new = bz - dt * (dx_fy - dy_fx);
        vec![KernelWrite::new("bz_new", CtCellCt::SlipOperandBz, bz_new.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

pub fn body_slip_quadrature_3d_gv(coords: Coords, has_energy: bool) -> KernelProgram {
    let ndim = 3usize;
    let axes: &[usize] = &[0, 1, 2];
    let (kernel, writes) = trace(|cx| {
        // B_q: the cell-centered magnetic field (the forward face-average bcell).
        let b_q: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();

        let inv_dx: Vec<Gv> = (0..3)
            .map(|a| Gv::ONE / cx.scalar(&format!("dx_{a}")))
            .collect();

        let j_q = gathered_current_gv(cx, &inv_dx);

        let coeff = slip_dyad_coefficient_gv(cx, coords, ndim, axes, has_energy, &b_q);
        let b_vec = Tensor::new([b_q[0], b_q[1], b_q[2]]);
        let j_vec = Tensor::new([j_q[0], j_q[1], j_q[2]]);
        let f_q = symbi_ib::magnetic_slip::slip_apply(coeff, &b_vec, &j_vec);

        (0..3)
            .map(|c| {
                KernelWrite::new(
                    format!("fq_{c}_new"),
                    CtCellCt::SlipQuadrature(PhysComp::new(c)),
                    f_q[c].node(),
                )
            })
            .collect::<Vec<_>>()
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the magnetic-slip edge pass (3D cartesian) along edge `dir`: scatter the cell-quadrature vector
/// to the oriented edge EMF, `efield[dir] += (R^* F)_dir`. the weighted-adjoint scatter reads the
/// `dir`-component `fq_dir` at the four cells sharing the edge (backward transverse offsets, the
/// exact transpose of the cell pass's forward gather), weight 1/4. the augmented EMF rides the
/// shared CT curl, so the slip transport is div-B-clean. explicit oracle.
pub fn body_slip_emf_3d_dir_gv(dir: usize, _coords: Coords) -> KernelProgram {
    let p1 = (dir + 1) % 3;
    let p2 = (dir + 2) % 3;
    let (kernel, writes) = trace(|cx| {
        let emf = crate::gv::ct_field(cx, CtEdgeCt::Emf);
        let fq = |off: &[i32]| {
            crate::gv::gv_field_at(cx, &format!("fq_{dir}"), CtCellCt::SlipQuadrature(PhysComp::new(dir)), 3, off)
        };
        let mut om1 = [0, 0, 0];
        om1[p1] = -1;
        let mut om2 = [0, 0, 0];
        om2[p2] = -1;
        let mut om12 = [0, 0, 0];
        om12[p1] = -1;
        om12[p2] = -1;
        let scattered =
            (fq(&[0, 0, 0]) + fq(&om1) + fq(&om2) + fq(&om12)) * Gv::from_f64(0.25);
        let emf_new = emf + scattered;
        vec![KernelWrite::new("emf_new", CtEdgeCt::Emf, emf_new.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}
