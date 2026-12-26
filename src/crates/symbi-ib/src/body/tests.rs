// =============================================================================
// tests.rs
//
// body checks.
//
// usage:
//   cargo test -p symbi-ib --lib tests::
// =============================================================================

use super::*;

type V2 = Tensor<f64, 2>;
type V3 = Tensor<f64, 3>;

#[test]
fn passive_body() {
    let b = Body::passive(0, V2::new([1.0, 2.0]), V2::zeros(), 1.0, 0.1);
    assert!(!b.has_gravity());
    assert!(!b.has_accretion());
    assert!(!b.has_rigid());
}

#[test]
fn gravitational_body() {
    let b = Body::gravitational(0, V2::new([0.0, 0.0]), V2::zeros(), 1.0, 0.1, 0.04);
    assert!(b.has_gravity());
    assert!(!b.has_accretion());
    assert_eq!(b.softening(), Some(0.04));
}

#[test]
fn every_kind_has_the_name_a_checkpoint_records() {
    let (zero, one) = (V2::zeros(), 1.0);
    let names = [
        Body::<f64, 2>::passive(0, zero, zero, one, 0.1).kind.name(),
        Body::<f64, 2>::gravitational(0, zero, zero, one, 0.1, 0.04).kind.name(),
        Body::<f64, 2>::black_hole(0, zero, zero, one, 0.1, 0.04, 10.0, 0.0, 0.2).kind.name(),
        Body::<f64, 2>::horizon(0, 1.6, 3.0).kind.name(),
        Body::<f64, 2>::planet(0, zero, zero, one, 0.1, 1.0, true).kind.name(),
        Body::<f64, 2>::rigid_sphere(0, zero, zero, one, 0.1, 1.0, true).kind.name(),
    ];
    assert_eq!(names, ["passive", "gravitational", "black_hole", "horizon", "planet", "rigid_sphere"]);
}

#[test]
fn black_hole() {
    let b = Body::black_hole(
        0,
        V3::new([1.0, 0.0, 0.0]),
        V3::zeros(),
        1.0,
        0.1,
        0.04,
        10.0,
        0.0,
        0.2,
    );
    assert!(b.has_gravity());
    assert!(b.has_accretion());
    assert_eq!(b.softening(), Some(0.04));
    assert_eq!(b.accretion_radius(), Some(0.2));
    assert_eq!(b.sink_rate(), Some(10.0));
    assert_eq!(b.sink_delta(), Some(0.0));
}

#[test]
fn planet() {
    let b = Body::planet(0, V2::new([1.0, 0.0]), V2::zeros(), 0.001, 0.05, 0.1, true);
    assert!(b.has_gravity());
    assert!(b.has_rigid());
    assert!(!b.has_accretion());
    assert_eq!(b.inertia(), Some(0.1));
    assert_eq!(b.no_slip(), Some(true));
}

#[test]
fn rigid_sphere() {
    let b = Body::rigid_sphere(0, V2::new([0.0, 0.0]), V2::zeros(), 1.0, 0.5, 0.3, false);
    assert!(!b.has_gravity());
    assert!(b.has_rigid());
    assert_eq!(b.inertia(), Some(0.3));
    assert_eq!(b.no_slip(), Some(false));
}

#[test]
fn immutable_updates() {
    let b = Body::passive(0, V2::new([1.0, 2.0]), V2::zeros(), 1.0, 0.1);
    let moved = b.at_position(V2::new([3.0, 4.0]));
    assert_eq!(moved.position, V2::new([3.0, 4.0]));
    assert_eq!(b.position, V2::new([1.0, 2.0])); // original unchanged (copy)

    let fast = b.with_velocity(V2::new([1.0, 0.0]));
    assert_eq!(fast.velocity, V2::new([1.0, 0.0]));

    let heavy = b.with_mass(10.0);
    assert_eq!(heavy.mass, 10.0);
}

#[test]
fn with_two_way_coupling() {
    let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1).with_two_way_coupling(true);
    assert!(b.two_way_coupling);
}

#[test]
fn body_spec_defaults_to_the_drain_and_no_magnetic_coupling() {
    // base() relies on the default being the drain (the accretor) with a magnetic
    // coupling of None -- transparent to B, so an MHD run with a non-magnetic body
    // is bit-identical to the hydro path.
    let b = Body::<f64, 2>::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
    assert_eq!(b.spec, BodySpec::default());
    assert_eq!(b.spec.surface, SurfaceSpec::Drain);
    assert_eq!(b.spec.magnetic, MagneticSpec::None);
    // the builders route through `spec`, and the surface stack is untouched by the
    // magnetic declaration. a rigid sphere carries the mask a declared surface needs.
    let wall = SurfaceSpec::Porous {
        porosity: 0.0,
        k_eta_n: 50.0,
        k_eta_t: 50.0,
    };
    let b = Body::<f64, 2>::rigid_sphere(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 1.0, false)
        .with_surface(wall)
        .with_magnetic(MagneticSpec::None);
    assert_eq!(b.spec.surface, wall);
    assert_eq!(b.spec.magnetic, MagneticSpec::None);
}

#[test]
#[should_panic(expected = "no penalization mask")]
fn a_surface_on_a_maskless_body_is_refused() {
    // the penalize step keys on mask_radius, which a passive body lacks; a declared
    // surface stack there would be silently ignored, so the declaration itself refuses.
    let _ = Body::<f64, 2>::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1).with_surface(
        SurfaceSpec::Porous {
            porosity: 0.0,
            k_eta_n: 50.0,
            k_eta_t: 50.0,
        },
    );
}

fn valid_slip() -> MagneticSpec {
    MagneticSpec::Slip {
        diffusivity_ratio: 2.0,
        shell_width: 0.05,
        slip_length_ratio: 1.0,
        field_regularization: 0.1,
        placement: 0.0,
    }
}

#[test]
fn a_valid_magnetic_slip_declares_cleanly() {
    let b = Body::<f64, 2>::rigid_sphere(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 1.0, false)
        .with_magnetic(valid_slip());
    assert_eq!(b.spec.magnetic, valid_slip());
    assert!(b.spec.magnetic.requires_material_drain());
    assert!(!MagneticSpec::None.requires_material_drain());
    assert!(!MagneticSpec::Resistive { eta: 0.1 }.requires_material_drain());
}

// the transport length is ell_B = slip_length_ratio * w, distinct from the mollification width
// w; the couplings that carry no transport length report None.
#[test]
fn transport_length_is_the_ratio_times_the_width() {
    let spec = MagneticSpec::Slip {
        diffusivity_ratio: 2.0,
        shell_width: 0.05,
        slip_length_ratio: 3.0,
        field_regularization: 0.1,
        placement: 0.0,
    };
    assert!((spec.transport_length().unwrap() - 0.15).abs() < 1e-15);
    assert_eq!(MagneticSpec::None.transport_length(), None);
    assert_eq!(MagneticSpec::Resistive { eta: 0.1 }.transport_length(), None);
}

#[test]
#[should_panic(expected = "diffusivity_ratio D_B must be finite and positive")]
fn a_nonpositive_diffusivity_ratio_is_refused() {
    MagneticSpec::Slip {
        diffusivity_ratio: 0.0,
        shell_width: 0.05,
        slip_length_ratio: 1.0,
        field_regularization: 0.1,
        placement: 0.0,
    }
    .validate();
}

#[test]
#[should_panic(expected = "slip_length_ratio ell_B/w must be finite and positive")]
fn a_nonpositive_slip_length_ratio_is_refused() {
    MagneticSpec::Slip {
        diffusivity_ratio: 2.0,
        shell_width: 0.05,
        slip_length_ratio: 0.0,
        field_regularization: 0.1,
        placement: 0.0,
    }
    .validate();
}

#[test]
#[should_panic(expected = "field_regularization B_0 must be finite and positive")]
fn a_zero_field_regularization_is_refused() {
    MagneticSpec::Slip {
        diffusivity_ratio: 2.0,
        shell_width: 0.05,
        slip_length_ratio: 1.0,
        field_regularization: 0.0,
        placement: 0.0,
    }
    .validate();
}

#[test]
#[should_panic(expected = "placement must be finite")]
fn a_nonfinite_placement_is_refused() {
    MagneticSpec::Slip {
        diffusivity_ratio: 2.0,
        shell_width: 0.05,
        slip_length_ratio: 1.0,
        field_regularization: 0.1,
        placement: f64::INFINITY,
    }
    .validate();
}

// the drain predicate: draining surfaces supply tau_rho; a sealed porous wall does not.
#[test]
fn only_draining_surfaces_provide_a_material_drain() {
    assert!(SurfaceSpec::Drain.provides_material_drain());
    assert!(SurfaceSpec::TorqueFree { xi: 1.0 }.provides_material_drain());
    assert!(
        SurfaceSpec::Porous { porosity: 0.5, k_eta_n: 1.0, k_eta_t: 1.0 }
            .provides_material_drain()
    );
    assert!(
        !SurfaceSpec::Porous { porosity: 0.0, k_eta_n: 1.0, k_eta_t: 1.0 }
            .provides_material_drain()
    );
}

#[test]
fn softening_none_on_passive() {
    let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
    assert_eq!(b.softening(), None);
}

#[test]
fn accretion_radius_none_on_grav() {
    let b = Body::gravitational(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 0.04);
    assert_eq!(b.accretion_radius(), None);
}

#[test]
fn inertia_none_on_passive() {
    let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
    assert_eq!(b.inertia(), None);
}
