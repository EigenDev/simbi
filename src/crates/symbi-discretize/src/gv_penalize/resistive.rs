// =============================================================================
// resistive.rs
//
// trace resistive edge electric fields.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    Coords, CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, Gv, KernelProgram, KernelWrite,
    Spacing, Transverse, body_mask_sdf, cell_geometry_gv, centroid_to_cartesian, tag_body_mask,
    trace,
};

/// the 2.5D immersed-body ohmic resistive edge EMF: adds a body-localized resistive current
/// `eta * chi(x) * J_z` to the out-of-plane edge EMF `ez` (`efield[0]`) in place, where `J_z =
/// dB_y/dx - dB_x/dy` is the same adjoint current as the generic resistive kernel and `chi` is the
/// body mask (`0.5(1 - tanh(phi/w))`, 1 inside the body, 0 outside, mollified over one cell). the
/// localized resistivity dissipates the magnetic field threading the body while leaving the exterior
/// flux untouched. div-B-clean: the same curl consumes the augmented EMF (`div(curl) = 0`). stability:
/// the composed operator `-curl(eta chi J)` is `-C diag(eta chi) C^T`, negative-definite for any
/// `eta chi >= 0` — the mask reweights the edges of the already-adjoint current, so the body's
/// action is purely dissipative. `chi` is sampled at the E_z corner (the edge location), half a cell
/// below the traced cell centroid on each in-plane axis.
pub fn body_resistive_emf_2d_gv(coords: Coords) -> KernelProgram {
    let ndim = 2usize;
    let axes: &[usize] = &[0, 1, 2][..ndim];
    let (kernel, writes) = trace(|cx| {
        let ez = crate::gv::ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez));
        let eta = cx.scalar("eta");
        let bx = crate::gv::ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
        );
        let by = crate::gv::ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
        );
        let bx_jm = crate::gv::ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
            2,
            &[0, -1],
        ); // B_x at the neighbor below in y
        let by_im = crate::gv::ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
            2,
            &[-1, 0],
        ); // B_y at the neighbor behind in x
        let dx0 = cx.scalar("dx_0");
        let dx1 = cx.scalar("dx_1");
        let jz = (Gv::ONE / dx0) * (by - by_im) - (Gv::ONE / dx1) * (bx - bx_jm);

        // the geometry scaffold yields the cell centroid; the E_z corner is half a cell below it on each
        // in-plane axis. sample the body mask at that corner so the dissipation registers with the edge.
        let geo = cell_geometry_gv(
            cx,
            coords,
            &vec![Spacing::Uniform; ndim],
            &axes[..ndim],
            ndim,
        );
        let half = Gv::from_f64(0.5);
        let corner = vec![geo.centroid[0] - half * dx0, geo.centroid[1] - half * dx1];
        let x_cart = centroid_to_cartesian(coords, ndim, axes, &corner);
        let x: [Gv; 3] = std::array::from_fn(|a| if a < ndim { x_cart[a] } else { Gv::ZERO });
        let center: [Gv; 3] = std::array::from_fn(|a| {
            if a < ndim {
                cx.scalar(&format!("body_0_pos_{a}"))
            } else {
                Gv::ZERO
            }
        });
        let min_w = dx0.min(dx1);
        let phi = body_mask_sdf(cx, center).dist(x);
        let chi = symbi_ib::sdf::chi(phi, min_w);
        tag_body_mask(cx, &chi, coords, ndim, axes, None, false);

        let ez_new = ez + eta * chi * jz;
        vec![KernelWrite::new(
            "ez_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
            ez_new.node(),
        )]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// the 3D cartesian body-masked ohmic resistive edge EMF along edge `dir`: adds `eta * chi * J_dir`
/// to that edge's EMF in place, where `chi` is the body indicator sampled at the dir-edge and
/// `J_dir = dB_p2/dx_p1 - dB_p1/dx_p2` (p1=(dir+1)%3, p2=(dir+2)%3) is the current from the two
/// transverse faces. it is the bulk 3D resistive EMF (`rmhd_resistive_emf_3d_dir_gv`) gated by the
/// mask, so the same div-B-clean 3D curl consumes it and the composed operator is the mask-weighted
/// negative-definite laplacian: the body can only shed the field threading it.
pub fn body_resistive_emf_3d_dir_gv(dir: usize, coords: Coords) -> KernelProgram {
    let ndim = 3usize;
    let axes: &[usize] = &[0, 1, 2][..ndim];
    let p1 = (dir + 1) % 3;
    let p2 = (dir + 2) % 3;
    let (kernel, writes) = trace(|cx| {
        let emf = crate::gv::ct_field(cx, CtEdgeCt::Emf);
        let eta = cx.scalar("eta");
        let b_p1 = crate::gv::ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
        );
        let b_p2 = crate::gv::ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
        );
        let back = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = -1;
            o
        };
        let b_p1_m = crate::gv::ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
            3,
            &back(p2),
        ); // dB_p1/dx_p2, backward
        let b_p2_m = crate::gv::ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
            3,
            &back(p1),
        ); // dB_p2/dx_p1, backward
        let dxp1 = cx.scalar(&format!("dx_{p1}"));
        let dxp2 = cx.scalar(&format!("dx_{p2}"));
        let j = (Gv::ONE / dxp1) * (b_p2 - b_p2_m) - (Gv::ONE / dxp2) * (b_p1 - b_p1_m);

        // the dir-edge sits at the cell centroid shifted half a cell back on the two transverse axes
        // (p1, p2) and centered along dir. sample the body mask at that edge so the dissipation registers
        // with the edge EMF.
        let dx: Vec<Gv> = (0..ndim).map(|a| cx.scalar(&format!("dx_{a}"))).collect();
        let geo = cell_geometry_gv(
            cx,
            coords,
            &vec![Spacing::Uniform; ndim],
            &axes[..ndim],
            ndim,
        );
        let half = Gv::from_f64(0.5);
        let corner: Vec<Gv> = (0..ndim)
            .map(|a| {
                if a == dir {
                    geo.centroid[a]
                } else {
                    geo.centroid[a] - half * dx[a]
                }
            })
            .collect();
        let x_cart = centroid_to_cartesian(coords, ndim, axes, &corner);
        let x: [Gv; 3] = std::array::from_fn(|a| if a < ndim { x_cart[a] } else { Gv::ZERO });
        let center: [Gv; 3] = std::array::from_fn(|a| {
            if a < ndim {
                cx.scalar(&format!("body_0_pos_{a}"))
            } else {
                Gv::ZERO
            }
        });
        let min_w = dx.iter().copied().reduce(|a, b| a.min(b)).unwrap();
        let phi = body_mask_sdf(cx, center).dist(x);
        let chi = symbi_ib::sdf::chi(phi, min_w);
        tag_body_mask(cx, &chi, coords, ndim, axes, None, false);

        let emf_new = emf + eta * chi * j;
        vec![KernelWrite::new("emf_new", CtEdgeCt::Emf, emf_new.node())]
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}
