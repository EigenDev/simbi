// =============================================================================
// porous.rs
//
// trace porous drag inside a body.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Adiabatic, BodyKin, ConsG, Coords, Dyed, EnergyModel, EnergySlot, Gv, IsoModel,
    KernelProgram, PenalizationRelaxation, Property, SdfExpr, Spacing, Tensor,
    body_mask_sdf_shaped, body_mask_sdf_spinning, cartesian_receipt, cell_geometry_gv,
    centroid_to_cartesian, gv_axis_width, penalize_cell, penalize_writes, signal_speed,
    solid_velocity_phys, tag_body_mask, trace, vector_from_cartesian,
};

/// trace the [PorousAccretor]-stack penalization for the adiabatic regime,
/// cartesian, DOF = ndim. the porosity dial `p` scales the drain channel and
/// `(1 - p)` the wall channels; the wall rates are `k_eta_n/t * c_s / dx`
/// (sound-crossings per cell width — multiplicative dials so zero is an exact
/// off switch: `k_eta_t = 0` is free-slip with the tangential velocity
/// bit-untouched). the velocity target is the body's translational velocity
/// (`body_0_vel_*`); the surface normal is the sphere's, `x_rel / |x_rel|`,
/// with the division guarded by a subnormal floor so the body-center cell
/// (|x_rel| = 0) degrades to a zero normal — its whole du is treated as
/// tangential, exact and finite. at p = 1 every wall factor carries an exact
/// (1 - p) = 0 and the kernel reduces bit-for-bit to `penalize_drain`.
pub fn penalize_porous_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<Adiabatic>(coords, ndim, dof, None, false, axes, has_dye)
}

/// the arbitrary-shape porous wall: the same relaxation stack as `penalize_porous_gv`, but the
/// mask and the surface normal come from the config CSG `shape` (body-local, translated to the
/// runtime body position). built at sim setup, once the body's shape is
/// known — a per-body CSG is a runtime fact, so it reaches the kernel after the AOT bake.
pub fn penalize_porous_gv_shaped(
    coords: Coords,
    ndim: usize,
    dof: usize,
    shape: &SdfExpr<f64, 3>,
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<Adiabatic>(
        coords,
        ndim,
        dof,
        Some(shape),
        false,
        &[0, 1, 2][..ndim],
        has_dye,
    )
}

/// the spinning arbitrary-shape porous wall: like `penalize_porous_gv_shaped`, but the mask is
/// rotated by the runtime orientation matrix (the 9 scalars `body_0_rot_0..8`) and the surface
/// velocity carries the spin `omega x r` (the vector `body_0_omega_0..2`), so the wall drags the
/// gas around as it turns — an arbitrary spin axis.
pub fn penalize_porous_gv_spinning(
    coords: Coords,
    ndim: usize,
    dof: usize,
    shape: &SdfExpr<f64, 3>,
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<Adiabatic>(
        coords,
        ndim,
        dof,
        Some(shape),
        true,
        &[0, 1, 2][..ndim],
        has_dye,
    )
}

/// the isothermal [PorousAccretor] twin: the same porous surface as
/// `penalize_porous_gv` for the isothermal regime — the sound speed is the
/// constant `cs` param and the delta outputs are mass + force.
/// `p = 1` reduces bit-for-bit to `penalize_drain_iso`.
pub fn penalize_porous_iso_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<IsoModel>(coords, ndim, dof, None, false, axes, has_dye)
}

/// the arbitrary-shape iso porous wall: the energy-free counterpart of
/// `penalize_porous_gv_shaped` — mask + normal from the config CSG, den + mom channels.
pub fn penalize_porous_iso_gv_shaped(
    coords: Coords,
    ndim: usize,
    dof: usize,
    shape: &SdfExpr<f64, 3>,
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<IsoModel>(
        coords,
        ndim,
        dof,
        Some(shape),
        false,
        &[0, 1, 2][..ndim],
        has_dye,
    )
}

/// the spinning iso porous wall: the energy-free counterpart of `penalize_porous_gv_spinning`.
pub fn penalize_porous_iso_gv_spinning(
    coords: Coords,
    ndim: usize,
    dof: usize,
    shape: &SdfExpr<f64, 3>,
    has_dye: bool,
) -> KernelProgram {
    penalize_porous_impl::<IsoModel>(
        coords,
        ndim,
        dof,
        Some(shape),
        true,
        &[0, 1, 2][..ndim],
        has_dye,
    )
}

/// the porous surface traced once, generic over the energy model (see
/// `penalize_drain_impl` for the gating rule).
fn penalize_porous_impl<E: EnergyModel>(
    coords: Coords,
    ndim: usize,
    dof: usize,
    shape: Option<&SdfExpr<f64, 3>>,
    spin: bool,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim) && (ndim..=3).contains(&dof),
        "penalize_porous_gv: need 1<=ndim<=dof<=3"
    );
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        // the regime's eos handle: adiabatic reads `gamma` (the sound speed is recovered from the
        // conserved state below); isothermal reads the constant sound speed `cs` directly.
        let eos = if E::HAS_ENERGY {
            cx.scalar("gamma")
        } else {
            crate::gv::iso_cs2_gv(cx).sqrt()
        };
        let c_drain = cx.scalar("c_drain");
        let porosity = cx.scalar("porosity");
        let k_eta_n = cx.scalar("k_eta_n");
        let k_eta_t = cx.scalar("k_eta_t");

        // the wall normal + velocity target are ndim (in-plane); the momentum runs over dof so the
        // out-of-plane component is carried as a purely tangential velocity (relaxed by k_eta_t) and its
        // kinetic energy enters c_s. it exists in 2.5D MHD, where the drain and the wall both act on
        // it; hydro runs at dof == ndim.
        let den = cx.field("den", symbi_ir::FieldRef::cons_den());
        let mom: Vec<Gv> = (0..dof)
            .map(|c| cx.field(&format!("mom_{c}"), symbi_ir::FieldRef::cons_mom(c as u8)))
            .collect();
        let nrg: E::Slot<Gv> = if E::HAS_ENERGY {
            <E::Slot<Gv> as EnergySlot<Gv>>::from_scalar(
                cx.field("nrg", symbi_ir::FieldRef::cons_nrg()),
            )
        } else {
            <E::Slot<Gv> as EnergySlot<Gv>>::zero()
        };

        let geo = cell_geometry_gv(
            cx,
            coords,
            &vec![Spacing::Uniform; ndim],
            &axes[..ndim],
            ndim,
        );
        let dv = Gv::ONE / geo.inv_volume;
        let mut min_w = gv_axis_width(cx, 0, Spacing::Uniform);
        for ax in 1..ndim {
            min_w = min_w.min(gv_axis_width(cx, ax, Spacing::Uniform));
        }

        let center: [Gv; 3] = std::array::from_fn(|a| {
            if a < ndim {
                cx.scalar(&format!("body_0_pos_{a}"))
            } else {
                Gv::ZERO
            }
        });
        // the mask distance is physical: map the coordinate centroid to cartesian.
        let x_cart = centroid_to_cartesian(coords, ndim, axes, &geo.centroid);
        let x: [Gv; 3] = std::array::from_fn(|a| if a < ndim { x_cart[a] } else { Gv::ZERO });
        let sdf = if spin {
            body_mask_sdf_spinning(
                cx,
                center,
                shape.expect("a spinning wall must have a shape"),
            )
        } else {
            body_mask_sdf_shaped(cx, center, shape)
        };
        let phi = sdf.dist(x);
        let chi = symbi_ib::sdf::chi(phi, min_w);
        tag_body_mask(cx, &chi, coords, ndim, axes, shape, spin);

        // tau = c_drain dx / c_s. the adiabatic c_s comes from the just-updated conserved
        // state (post-godunov, pre-c2p); the isothermal c_s is the constant scalar.
        let cs = if E::HAS_ENERGY {
            let mut mom_sq = Gv::ZERO;
            for m in &mom {
                mom_sq = mom_sq + *m * *m;
            }
            symbi_ib::drain::sound_speed_from_cons(den, mom_sq, nrg.value(), eos)
        } else {
            eos
        };
        let sound_rate = signal_speed(cx, cs) / (c_drain * min_w);
        let inv_tau = if shape.is_none() {
            symbi_ib::drain::spherical_drain_rate(
                sound_rate,
                cx.scalar("body_0_mass"),
                cx.scalar("body_0_racc"),
            )
        } else {
            sound_rate
        };
        let rate_scale = signal_speed(cx, cs) / min_w;

        // the outward surface normal in the cell's physical frame (the cartesian normal rotated into
        // the orthonormal basis; identity on a cartesian grid). the sphere path is r_hat =
        // x_rel/|x_rel|, with |x_rel| = 0 guarded to a zero normal (its whole du is tangential,
        // finite). the shaped path is the exact CSG gradient — the SDF outward unit normal via Dual
        // autodiff — which is the arbitrary surface's normal everywhere the distance is smooth.
        let n_cart: Vec<Gv> = match shape {
            None => {
                let x_rel = Tensor::<Gv, 3>::new(std::array::from_fn(|a| x[a] - center[a]));
                let r = x_rel.dot(&x_rel).sqrt();
                let nonzero = r.cmp_gt(Gv::ZERO);
                let divisor = Gv::select(nonzero, r, Gv::ONE);
                let inv_r = Gv::select(nonzero, Gv::ONE / divisor, Gv::ZERO);
                (0..ndim).map(|a| x_rel[a] * inv_r).collect()
            }
            Some(_) => {
                let n = sdf.normal(x);
                (0..ndim).map(|a| n[a]).collect()
            }
        };
        let n_phys = vector_from_cartesian(coords, ndim, axes, &geo.centroid, &n_cart);
        let normal = Tensor::<Gv, 3>::new(std::array::from_fn(|a| {
            if a < ndim { n_phys[a] } else { Gv::ZERO }
        }));

        let u_solid = Tensor::<Gv, 3>::new(std::array::from_fn(|a| {
            if a < ndim {
                cx.scalar(&format!("body_0_vel_{a}"))
            } else {
                Gv::ZERO
            }
        }));
        // a spinning wall's surface moves at u_solid + omega x r with the full world-frame
        // angular-velocity vector (an arbitrary rotation axis; z-spin is the [0, 0, w] case).
        let omega = if spin {
            // the full angular-velocity vector (world frame): the surface drags the gas at omega x r
            // about the (evolving) rotation axis.
            Tensor::<Gv, 3>::new([
                cx.scalar("body_0_omega_0"),
                cx.scalar("body_0_omega_1"),
                cx.scalar("body_0_omega_2"),
            ])
        } else {
            Tensor::zeros()
        };
        let base_kin = BodyKin::<Gv, 3> {
            u_solid,
            omega,
            e_wall: Gv::ZERO,
        };
        // a spinning wall's velocity target is the local rigid-motion velocity u_solid + omega x r_cell;
        // `at` bakes omega x r into u_solid per cell (the contribute path reads u_solid directly). the
        // static path keeps the bare translational u_solid, bit-identical to before.
        let kin_cart = if spin {
            let x_rel = Tensor::<Gv, 3>::new(std::array::from_fn(|a| x[a] - center[a]));
            base_kin.at(&x_rel)
        } else {
            base_kin
        };
        // the surface velocity is assembled in the cartesian world frame; the gas
        // momentum is stored in physical components, so the target rotates into the
        // cell's orthonormal basis before the normal/tangential decomposition.
        let kin = BodyKin::<Gv, 3> {
            u_solid: solid_velocity_phys(coords, ndim, axes, &geo.centroid, &kin_cart.u_solid),
            ..kin_cart
        };
        let mut acc = PenalizationRelaxation::<Gv, 3>::none();
        Property::PorousAccretor {
            p: porosity,
            inv_tau,
            inv_eta_n: k_eta_n * rate_scale,
            inv_eta_t: k_eta_t * rate_scale,
        }
        .contribute(chi, &kin, &mut acc);
        // an undyed kernel traces a constant-zero dye: `penalize_cell` still scales it by the
        // drain factor, the result feeds no write, and the tracer eliminates the dead arithmetic.
        let chi_val = if has_dye {
            cx.field("chi", symbi_ir::FieldRef::cons_chi())
        } else {
            Gv::ZERO
        };
        let mut slots: Vec<Gv> = vec![den];
        slots.extend((0..3).map(|a| if a < dof { mom[a] } else { Gv::ZERO }));
        slots.push(nrg.value());
        let cons = ConsG::<Gv, 3, E, Dyed>::from_slots(&slots).with_chi(chi_val);
        let (out, delta) = penalize_cell(&cons, &acc, normal, dt, dv, 0);
        let (f_cart, torque) = cartesian_receipt(
            coords,
            ndim,
            axes,
            &geo.centroid,
            &x,
            &center,
            &delta.force_delta,
        );

        penalize_writes::<E>(ndim, dof, has_dye, &out, &delta, &f_cart, &torque, &n_cart)
    });

    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}
