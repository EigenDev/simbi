// =============================================================================
// drain.rs
//
// trace mass drain terms in immersed cells.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_carrier::Scalar;
use symbi_algebra::Numeric;
use super::{
    Adiabatic, BodyKin, ConsG, Coords, Dyed, EnergyModel, EnergySlot, Gv, IsoModel,
    KernelProgram, PenalizationRelaxation, Property, Spacing, Tensor, body_mask_sdf,
    cartesian_receipt, cell_geometry_gv, centroid_to_cartesian, gv_axis_width, penalize_cell,
    penalize_writes, signal_speed, tag_body_mask, trace,
};

/// trace the `Drain`-stack penalization for the adiabatic regime, cartesian. `ndim` is the spatial
/// grid dimension (geometry, mask, force receipt); `dof` is the momentum count (the conserved
/// 3-vector's active components). `dof == ndim` for hydro and full 3D MHD; `dof = 3, ndim = 2` for
/// 2.5D MHD, where the out-of-plane momentum must be drained too (else its velocity blows up as the
/// density is evacuated). dimension-generic over 1..=3.
pub fn penalize_drain_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_drain_impl::<Adiabatic>(coords, ndim, dof, axes, has_dye)
}

/// the isothermal twin: the drain scales den + mom and the sound speed is the
/// constant `cs` param, so the delta outputs are mass + force. same `Drain`
/// stack, same integrator — the iso energy slot is zero-sized, so the e-channel
/// drops out by construction.
pub fn penalize_drain_iso_gv(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    penalize_drain_impl::<IsoModel>(coords, ndim, dof, axes, has_dye)
}

/// the second-order material drain for the magnetic-slip path (cartesian), traced once over the
/// energy model: the adiabatic kernel recovers the sound speed from the energy slot and gamma, the
/// isothermal kernel reads the prescribed `cs` and binds no energy slot. the drain
/// rate `lambda = max(sqrt(cs^2 + |B|^2/rho) inv_cd_dx, sqrt(GM/r_acc^3))` stiffens as the density
/// drains at fixed field, so evaluating it at the entering state is first-order in time. this kernel
/// takes the local Alfven speed from the cell's own `bcell` (not the domain-wide max) and integrates
/// the masked step with `event_split_drain_factor`: exact free-fall to the acoustic/free-fall crossing
/// density, then a midpoint on the acoustic remainder, so the drain stays second-order accurate even
/// for a cell that crosses branches mid-step. the resulting factor `f` scales den/mom/energy (and the
/// dissolved dye) uniformly; `B` is untouched. `penalize_cell` applies `exp(-chi dt inv_tau)`, so the
/// effective rate reproducing `f` is `-ln(f)/(chi dt)`, with a guard leaving `chi = 0` an exact no-op.
pub fn penalize_drain_midpoint_gv(coords: Coords, ndim: usize, dof: usize, has_dye: bool) -> KernelProgram {
    penalize_drain_midpoint_impl::<Adiabatic>(coords, ndim, dof, has_dye)
}

/// the isothermal twin of [`penalize_drain_midpoint_gv`].
pub fn penalize_drain_midpoint_iso_gv(coords: Coords, ndim: usize, dof: usize, has_dye: bool) -> KernelProgram {
    penalize_drain_midpoint_impl::<IsoModel>(coords, ndim, dof, has_dye)
}

fn penalize_drain_midpoint_impl<E: EnergyModel>(coords: Coords, ndim: usize, dof: usize, has_dye: bool) -> KernelProgram {
    let axes: &[usize] = &[0, 1, 2][..ndim];
    assert!(
        coords == Coords::Cartesian && (ndim == 3 || ndim == 2) && dof == 3,
        "the midpoint material drain is a cartesian slip-path kernel on a 3D grid or a 2.5D x-y grid \
         (three momentum components); the {coords:?} chart in {ndim}D with dof {dof} uses the \
         global-c_a2 penalize_drain"
    );
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let eos = if E::HAS_ENERGY {
            cx.scalar("gamma")
        } else {
            crate::gv::iso_cs2_gv(cx).sqrt()
        };
        let c_drain = cx.scalar("c_drain");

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
        // the cell-centered field: the local Alfven speed c_a^2 = |B|^2/rho, the density-dependent
        // stiffness the midpoint tracks.
        let b_q: Vec<Gv> = (0..3)
            .map(|c| cx.field(&format!("bc_{c}"), symbi_ir::FieldRef::BCell(c as u8)))
            .collect();
        let b_sq = b_q.iter().fold(Gv::ZERO, |s, b| s + *b * *b);

        let geo = cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], &axes[..ndim], ndim);
        let dv = Gv::ONE / geo.inv_volume;
        let mut min_w = gv_axis_width(cx, 0, Spacing::Uniform);
        for ax in 1..ndim {
            min_w = min_w.min(gv_axis_width(cx, ax, Spacing::Uniform));
        }

        // an ungridded slot sits at zero for the center and the cell alike: the 2.5D removal region
        // is the in-plane ball extruded along the missing axis.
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
        let chi = symbi_ib::sdf::chi(phi, min_w);
        tag_body_mask(cx, &chi, coords, ndim, axes, None, false);

        // the sound speed is invariant under the uniform drain (e_int is preserved on an adiabatic
        // closure, prescribed on an isothermal one), so the drain rate shifts only through the
        // local Alfven term |B|^2/rho.
        let cs = if E::HAS_ENERGY {
            let mom_sq = mom.iter().fold(Gv::ZERO, |sum, m| sum + *m * *m);
            symbi_ib::drain::sound_speed_from_cons(den, mom_sq, nrg.value(), eos)
        } else {
            eos
        };
        let mass = cx.scalar("body_0_mass");
        let r_acc = cx.scalar("body_0_racc");
        let inv_cd_dx = Gv::ONE / (c_drain * min_w);
        let lambda_ff = (mass / (r_acc * r_acc * r_acc)).sqrt();

        // the event-split second-order factor: exact free-fall to the acoustic/free-fall crossing, then
        // midpoint on the acoustic remainder. penalize_cell applies exp(-chi dt inv_tau), so the
        // effective rate reproducing the factor f is -ln(f)/(chi dt); the guard keeps chi = 0 an exact
        // no-op (f = 1, inv_tau = 0).
        let f = symbi_ib::drain::event_split_drain_factor(den, chi, dt, cs, b_sq, inv_cd_dx, lambda_ff);
        let inv_tau_eff = effective_rate(f, chi, dt);

        let kin = BodyKin::<Gv, 3> {
            u_solid: Tensor::zeros(),
            omega: Tensor::zeros(),
            e_wall: Gv::ZERO,
        };
        let mut acc = PenalizationRelaxation::<Gv, 3>::none();
        Property::Drain { inv_tau: inv_tau_eff }.contribute(chi, &kin, &mut acc);
        let chi_val = if has_dye {
            cx.field("chi", symbi_ir::FieldRef::cons_chi())
        } else {
            Gv::ZERO
        };
        let mut slots: Vec<Gv> = vec![den];
        slots.extend((0..3).map(|a| if a < dof { mom[a] } else { Gv::ZERO }));
        slots.push(nrg.value());
        let cons = ConsG::<Gv, 3, E, Dyed>::from_slots(&slots).with_chi(chi_val);
        let (out, delta) = penalize_cell(&cons, &acc, Tensor::zeros(), dt, dv, 0);
        let n_cart: Vec<Gv> = vec![Gv::ZERO; ndim];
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

/// the [Drain] stack traced once, generic over the energy model: the adiabatic and
/// isothermal kernels are the same graph up to the energy channel, so one builder
/// carries both. `E::HAS_ENERGY` gates the `nrg` field read/write, the sound-speed
/// recovery, and the `pen_0_energy` receipt; the iso energy slot is zero-sized, so
/// the iso trace carries den + mom alone.
fn penalize_drain_impl<E: EnergyModel>(
    coords: Coords,
    ndim: usize,
    dof: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim) && (ndim..=3).contains(&dof),
        "penalize_drain_gv: need 1<=ndim<=dof<=3"
    );
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let eos = if E::HAS_ENERGY {
            cx.scalar("gamma")
        } else {
            crate::gv::iso_cs2_gv(cx).sqrt()
        };
        let c_drain = cx.scalar("c_drain");

        // conserved reads (in-place: the same fields are the writes). the momentum runs over dof (all
        // active components), so a 2.5D MHD sink drains the out-of-plane momentum and its kinetic energy.
        // the energy field exists only in the adiabatic regime; the iso slot is zero-sized.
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

        // the cell centroid + volume from the shared geometry scaffold — the coordinate
        // map every other body kernel of this chart evaluates.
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

        // the mask geometry as a traced SDF: phi = |x - body_pos| - r_mask, and
        // chi = 0.5 (1 - tanh(phi / w)). the distance is physical, so the coordinate
        // centroid is mapped to cartesian first (identity on a cartesian grid).
        let center: [Gv; 3] = std::array::from_fn(|a| {
            if a < ndim {
                cx.scalar(&format!("body_0_pos_{a}"))
            } else {
                Gv::ZERO
            }
        });
        let x_cart = centroid_to_cartesian(coords, ndim, axes, &geo.centroid);
        let x: [Gv; 3] = std::array::from_fn(|a| if a < ndim { x_cart[a] } else { Gv::ZERO });
        let sphere = body_mask_sdf(cx, center);
        let phi = sphere.dist(x);
        let chi = symbi_ib::sdf::chi(phi, min_w);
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

        // the property stack: [Drain]. contribute at Gv, then
        // the same integrator that runs at f64.
        let kin = BodyKin::<Gv, 3> {
            u_solid: Tensor::zeros(),
            omega: Tensor::zeros(),
            e_wall: Gv::ZERO,
        };
        let mut acc = PenalizationRelaxation::<Gv, 3>::none();
        Property::Drain { inv_tau }.contribute(chi, &kin, &mut acc);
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
        let (out, delta) = penalize_cell(&cons, &acc, Tensor::zeros(), dt, dv, 0);
        // a bare drain has no wall surface -> a zero normal -> zero form drag (all force is accretion).
        let n_cart: Vec<Gv> = vec![Gv::ZERO; ndim];
        // the angular-momentum receipt: the lab-frame moment r_cart x F_cart of the
        // cell's force receipt about the body center. exactly zero beyond the support
        // ball (F vanishes there). 3d books all three components; 2d only z; 1d none.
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

    // the delta outputs vanish exactly beyond the tanh saturation radius; the
    // in-place cons writes are unchanged-value there, so the ball bounds
    // everything the reduction needs (dispatch may clip to it).
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// recover the relaxation rate whose exponential applies the midpoint factor.
fn effective_rate<S: Scalar>(factor: S, coverage: S, dt: S) -> S {
    let tiny = symbi_ib::drain::drain_guard::<S>();
    (S::ZERO - factor.max(tiny).ln()) / (coverage * dt).max(tiny)
}

#[cfg(test)]
mod tests {
    use super::effective_rate;

    #[test]
    fn drain_rate_preserves_uncovered_cells_and_limits_a_zero_factor() {
        assert_eq!(effective_rate(1.0f32, 0.0, 0.5), 0.0);
        assert_eq!(effective_rate(1.0f64, 0.0, 0.5), 0.0);
        assert_eq!(effective_rate(0.0f32, 1.0, 1.0), -f32::MIN_POSITIVE.ln());
        assert_eq!(effective_rate(0.0f64, 1.0, 1.0), -1e-300f64.ln());
        assert_eq!(effective_rate(0.5f32, 0.5, 0.5), -0.5f32.ln() / 0.25);
    }
}
