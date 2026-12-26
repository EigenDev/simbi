// =============================================================================
// torque_free.rs
//
// trace torque-free removal in immersed cells.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Adiabatic, BodyKin, ConsG, Coords, Dyed, EnergyModel, EnergySlot, Gv, IsoModel,
    KernelProgram, PenalizationRelaxation, Property, Spacing, Tensor, body_mask_sdf,
    cartesian_receipt, cell_geometry_gv, centroid_to_cartesian, gv_axis_width, penalize_cell,
    penalize_writes, signal_speed, solid_velocity_phys, tag_body_mask, trace,
    vector_from_cartesian,
};

/// the adiabatic torque-free accretor: the drain plus a tangential
/// anti-relaxation `lambda_t = -xi lambda_rho` about the sphere normal, so the
/// accreted mass delivers zero net angular momentum to the body (the dittmann &
/// ryan 2021 torque-free sink, coordinate-free via the SDF normal). the
/// retention floor (`PenalizationRelaxation.ut_growth_cap`, set by the property) bounds the
/// growing tangential factor at the evacuation limit. the sound speed is
/// recovered from the conserved state and the energy channel is carried (delta
/// outputs mass + force + energy + torque). `xi = 0` reduces to
/// `penalize_drain`; `xi = 1` is torque-free. the velocity target is the
/// body's translational velocity `body_0_vel_*` (the accretion is torque-free
/// relative to the moving sink).
pub fn penalize_torque_free_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_torque_free_impl::<Adiabatic>(coords, ndim, dof, axes, has_dye)
}

/// the isothermal torque-free twin: the same torque-free surface as
/// `penalize_torque_free_gv` on the den + mom channels (iso, the thin-disk
/// regime) — the sound speed is the constant `cs` param, delta outputs
/// mass + force + torque. `xi = 0` reduces bit-for-bit to `penalize_drain_iso`.
pub fn penalize_torque_free_iso_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_torque_free_impl::<IsoModel>(coords, ndim, dof, axes, has_dye)
}

/// the torque-free surface traced once, generic over the energy model (see
/// `penalize_drain_impl` for the gating rule).
fn penalize_torque_free_impl<E: EnergyModel>(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim) && (ndim..=3).contains(&dof),
        "penalize_torque_free_gv: need 1<=ndim<=dof<=3"
    );
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let eos = if E::HAS_ENERGY {
            cx.scalar("gamma")
        } else {
            crate::gv::iso_cs2_gv(cx).sqrt()
        };
        let c_drain = cx.scalar("c_drain");
        let xi = cx.scalar("xi");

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
        let sphere = body_mask_sdf(cx, center);
        let chi = symbi_ib::sdf::chi(sphere.dist(x), min_w);
        tag_body_mask(cx, &chi, coords, ndim, axes, None, false);

        let cs = if E::HAS_ENERGY {
            let mom_sq = mom.iter().fold(Gv::ZERO, |sum, m| sum + *m * *m);
            symbi_ib::drain::sound_speed_from_cons(den, mom_sq, nrg.value(), eos)
        } else {
            eos
        };
        let sound_rate = signal_speed(cx, cs) / (c_drain * min_w);
        let inv_tau = symbi_ib::drain::spherical_drain_rate(
            sound_rate,
            cx.scalar("body_0_mass"),
            cx.scalar("body_0_racc"),
        );

        // the outward surface normal in the cell's physical frame: the cartesian
        // r_hat from the body center rotated into the orthonormal basis (identity on
        // a cartesian grid; e_r for a centered accretor). the torque-free channel's
        // radial/tangential split is about this normal, so it must match the frame
        // the momentum lives in.
        let x_rel = Tensor::<Gv, 3>::new(std::array::from_fn(|a| x[a] - center[a]));
        let r = x_rel.dot(&x_rel).sqrt();
        let nonzero = r.cmp_gt(Gv::ZERO);
        let divisor = Gv::select(nonzero, r, Gv::ONE);
        let inv_r = Gv::select(nonzero, Gv::ONE / divisor, Gv::ZERO);
        let n_cart: Vec<Gv> = (0..ndim).map(|a| x_rel[a] * inv_r).collect();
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
        // the body's translational velocity is a cartesian world vector; rotate it
        // into the cell's physical basis to match the stored momentum components.
        let kin = BodyKin::<Gv, 3> {
            u_solid: solid_velocity_phys(coords, ndim, axes, &geo.centroid, &u_solid),
            omega: Tensor::zeros(),
            e_wall: Gv::ZERO,
        };
        let mut acc = PenalizationRelaxation::<Gv, 3>::none();
        Property::TorqueFreeAccretor { inv_tau, xi }.contribute(chi, &kin, &mut acc);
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
