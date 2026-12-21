// =============================================================================
// motion.rs
//
// keplerian orbital evolution for binary systems.
// provides pure functions for advancing body positions and velocities: a
// circular orbit rotates them by the orbital angle omega * dt; an eccentric
// orbit solves kepler's equation from the separation the bodies hold, with
// pericenter on the +x axis.
//
// usage:
//   let advanced = advance_binary(&collection, dt);
//   collection.snapshot(&advanced);
// =============================================================================

use crate::body::{Body, BodyKind};
use crate::body_delta::BodyDelta;
use crate::collection::{BinaryParams, BodyCollection, ReferenceFrame};
use symbi_algebra::{OrderedNumeric, Tensor};
use symbi_carrier::Scalar;

/// rotate a 2D vector by angle theta (radians) in the xy-plane.
pub fn rotate_2d<S: Scalar>(v: Tensor<S, 2>, theta: S) -> Tensor<S, 2> {
    let c = theta.cos();
    let s = theta.sin();
    Tensor::new([v[0] * c - v[1] * s, v[0] * s + v[1] * c])
}

/// rotate a 3D vector by angle theta (radians) about the z-axis.
pub fn rotate_3d<S: Scalar>(v: Tensor<S, 3>, theta: S) -> Tensor<S, 3> {
    let c = theta.cos();
    let s = theta.sin();
    Tensor::new([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]])
}

/// compute advanced body positions for an inertial binary system.
///
/// a circular orbit rotates all bodies by omega * dt where omega = sqrt(M / a^3); an eccentric orbit
/// advances the mean anomaly by the same omega * dt.
/// returns Some only for a 2D or 3D binary in an inertial frame; a corotating or
/// stationary frame, a 1D system, or any other body count yields None.
pub fn advance_binary<S: Scalar + OrderedNumeric, const D: usize>(
    coll: &BodyCollection<S, D>,
    dt: S,
) -> Option<Vec<Body<S, D>>> {
    if D < 2 {
        return None;
    }
    if !coll.is_binary() {
        return None;
    }
    if coll.frame != ReferenceFrame::Inertial {
        return None;
    }

    let bp = coll.binary_params.as_ref()?;
    let omega = (bp.total_mass / (bp.semi_major * bp.semi_major * bp.semi_major)).sqrt();
    let d_theta = omega * dt;

    if !bp.is_circular {
        return Some(advance_eccentric(coll, bp, d_theta));
    }

    let mut advanced = Vec::with_capacity(coll.len());
    for body in coll.bodies() {
        let new_pos = rotate_nd(body.position, d_theta);
        let new_vel = rotate_nd(body.velocity, d_theta);
        advanced.push(body.at_position(new_pos).with_velocity(new_vel));
    }
    Some(advanced)
}

/// the two components one mean-anomaly step `d_mean` along their ellipse. the eccentric anomaly comes
/// from the separation the components hold, so the checkpointed positions carry the orbital phase
/// and a resumed run continues it. the center of mass rests at the origin
fn advance_eccentric<S: Scalar + OrderedNumeric, const D: usize>(
    coll: &BodyCollection<S, D>,
    bp: &BinaryParams<S>,
    d_mean: S,
) -> Vec<Body<S, D>> {
    assert!(coll.len() >= 2, "an eccentric binary orbit advances two components; the collection holds {}", coll.len());
    let e = bp.eccentricity;
    let a = bp.semi_major;
    let minor = (S::ONE - e * e).sqrt();
    let (p1, p2) = (coll.get(0).position, coll.get(1).position);
    let anomaly = ((p1[1] - p2[1]) / (a * minor)).atan2((p1[0] - p2[0]) / a + e);
    let mean = anomaly - e * anomaly.sin() + d_mean;
    let (separation, relative) = kepler_relative_state(bp, eccentric_anomaly(mean, e));
    let (f1, f2) = component_fractions(bp.mass_ratio);
    let mut advanced: Vec<Body<S, D>> = coll.bodies().to_vec();
    for (body, share) in advanced.iter_mut().take(2).zip([f1, -f2]) {
        for ax in 0..2 {
            body.position[ax] = separation[ax] * share;
            body.velocity[ax] = relative[ax] * share;
        }
    }
    advanced
}

/// each component's share of the separation vector: its distance from the center of mass over the
/// separation, body 1 the heavier for q < 1
fn component_fractions<S: Scalar>(mass_ratio: S) -> (S, S) {
    let one_plus_q = S::ONE + mass_ratio;
    (mass_ratio / one_plus_q, S::ONE / one_plus_q)
}

/// the separation (body 1 minus body 2) and its rate at eccentric anomaly `anomaly`, pericenter on
/// the +x axis, moving counterclockwise
fn kepler_relative_state<S: Scalar>(bp: &BinaryParams<S>, anomaly: S) -> ([S; 2], [S; 2]) {
    let (e, a) = (bp.eccentricity, bp.semi_major);
    let minor = (S::ONE - e * e).sqrt();
    let omega = (bp.total_mass / (a * a * a)).sqrt();
    let (sin, cos) = (anomaly.sin(), anomaly.cos());
    let rate = omega / (S::ONE - e * cos);
    (
        [a * (cos - e), a * minor * sin],
        [S::ZERO - a * sin * rate, a * minor * cos * rate],
    )
}

/// the solution E of kepler's equation E - e sin E = mean, 0 <= e < 1, in [-pi, pi]. newton's method
/// from E = pi converges monotonically for every mean anomaly in [0, pi] and every e < 1
/// (Charles & Tatum 1998)
fn eccentric_anomaly<S: Scalar + OrderedNumeric>(mean: S, e: S) -> S {
    let wrapped = mean.sin().atan2(mean.cos());
    let negative = wrapped < S::ZERO;
    let target = if negative { S::ZERO - wrapped } else { wrapped };
    let tolerance = S::from_f64(4.0 * f64::EPSILON);
    let mut anomaly = S::from_f64(std::f64::consts::PI);
    for _ in 0..KEPLER_MAX_ITERATIONS {
        let step = (anomaly - e * anomaly.sin() - target) / (S::ONE - e * anomaly.cos());
        anomaly = anomaly - step;
        if step <= tolerance && S::ZERO - step <= tolerance {
            break;
        }
    }
    if negative { S::ZERO - anomaly } else { anomaly }
}

/// more than the monotone newton iteration takes from E = pi at the highest eccentricity gated
const KEPLER_MAX_ITERATIONS: usize = 200;

/// apply per-body diagnostic deltas (force / torque / would-be accreted mass) to a body collection,
/// then advance the prescribed binary orbit. shared by the single-grid `evolve_bodies` (which passes
/// its own consolidated per-step deltas) and the decomposed body step (which passes the cross-tile
/// sum of every tile's partials). the gravitating mass is held fixed (a fixed-potential sink):
/// force/torque are recorded for output, total_accreted_mass accumulates the would-be accretion, and
/// the binary motion is prescribed (Keplerian, independent of the feedback). applying identical deltas
/// to two identical collections yields identical state -- the property the decomposed loop relies on
/// to keep every tile's bodies in lockstep (same global delta + same prescribed advance on each tile).
/// a horizon's accreted totals and rates are owned by its shell receipt and pass through unchanged.
/// the source prefix is what integrates here: fragments (bodies beyond
/// `source_count()`) get their ledger fields booked but their motion belongs to
/// the bonded-fragment subcycle, which consumes the same deltas as frozen
/// external loads.
pub fn apply_body_deltas<const D: usize>(
    bodies: &mut BodyCollection<f64, D>,
    deltas: &[BodyDelta<f64, D>],
    dt: f64,
) {
    let n_src = bodies.source_count();
    for delta in deltas {
        if delta.idx < bodies.len() {
            let body = bodies.get_mut(delta.idx);
            body.force = delta.force_delta;
            body.torque = delta.torque_delta;
            // translational reaction: force_delta is the drag force the gas exerts on the body
            // (momentum-transfer rate = absorbed_momentum * volume / dt). the body gains the impulse
            // over the step divided by its mass: dv = force_delta * dt / mass. gated on two_way +
            // mass > 0. the rotational reaction (torque_delta, likewise a torque = rate) is integrated
            // over dt in the orientation advance below via Euler's equations.
            if delta.idx < n_src && body.two_way_coupling && body.mass > 0.0 {
                let m = body.mass;
                for a in 0..D {
                    body.velocity[a] = body.velocity[a] + delta.force_delta[a] * dt / m;
                }
            }
            body.slip_heat_total += delta.slip_heat_delta;
            body.slip_heat_rate = if dt > 0.0 { delta.slip_heat_delta / dt } else { 0.0 };
            if let BodyKind::BlackHole {
                total_accreted_mass,
                accretion_rate,
                ..
            } = &mut body.kind
            {
                *total_accreted_mass += delta.mass_delta;
                *accretion_rate = if dt > 0.0 { delta.mass_delta / dt } else { 0.0 };
            }
            // a horizon's totals and rates belong to its shell receipt (`Body::book_shell_receipt`),
            // booked once per accepted step: this update leaves them as the receipt set them. a
            // delta that carries mass or energy for a horizon would be a second booking of the shell.
            if matches!(body.kind, BodyKind::Horizon { .. }) {
                assert!(
                    delta.mass_delta == 0.0 && delta.energy_delta == 0.0,
                    "body {}: the ledger of a horizon belongs to its shell receipt; the body update was \
                     handed the mass delta {:e} and the energy delta {:e}",
                    delta.idx,
                    delta.mass_delta,
                    delta.energy_delta
                );
            }
        }
    }
    // a prescribed binary orbit (fixed-potential) governs position/velocity when present and takes
    // precedence over the force-driven update below.
    let binary = advance_binary(bodies, dt);
    if let Some(advanced) = &binary {
        for ii in 0..advanced.len().min(bodies.len()) {
            bodies.get_mut(ii).position = advanced[ii].position;
            bodies.get_mut(ii).velocity = advanced[ii].velocity;
        }
    }
    for ii in 0..n_src {
        let body = bodies.get_mut(ii);
        // force-driven translation: a two-way body drifts under the velocity the gas reaction gave
        // it (position += velocity * dt). a prescribed binary orbit takes precedence where present.
        if binary.is_none() && body.two_way_coupling {
            for a in 0..D {
                body.position[a] = body.position[a] + body.velocity[a] * dt;
            }
        }
        // advance the full rigid-body rotation (Euler's equations + orientation roll). a two-way
        // body feels the reaction torque (world-frame per-step angular momentum on `body.torque`); a
        // prescribed body evolves torque-free, still precessing if its inertia is anisotropic.
        let torque = if body.two_way_coupling {
            body.torque
        } else {
            Tensor::zeros()
        };
        body.advance_rotation(torque, dt);
    }
}

/// rotate an N-dimensional vector by theta in the xy-plane.
/// D=1: identity. D=2: rotate_2d. D>=3: rotate about z-axis.
fn rotate_nd<S: Scalar, const D: usize>(v: Tensor<S, D>, theta: S) -> Tensor<S, D> {
    if D < 2 {
        return v;
    }

    let c = theta.cos();
    let s = theta.sin();
    let mut out = v;
    out[0] = v[0] * c - v[1] * s;
    out[1] = v[0] * s + v[1] * c;
    out
}

/// compute keplerian initial conditions for a binary system.
///
/// given total mass M, semi-major axis a, and mass ratio q = m2/m1:
///   m1 = M / (1 + q), m2 = M - m1
///   a1 = a q / (1 + q), a2 = a - a1  (distances from the center of mass)
///   v1 = omega * a1,  v2 = -omega * a2  (each body at omega times its own radius, so
///   m1 v1 + m2 v2 = 0)
///
/// returns (pos1, vel1, mass1, pos2, vel2, mass2).
pub fn keplerian_binary<S: Scalar>(
    total_mass: S,
    semi_major: S,
    mass_ratio: S,
) -> (Tensor<S, 2>, Tensor<S, 2>, S, Tensor<S, 2>, Tensor<S, 2>, S) {
    let one = S::ONE;
    let one_plus_q = one + mass_ratio;

    let m1 = total_mass / one_plus_q;
    let m2 = total_mass - m1;

    // body 1 (heavier for q<1) is closer to com
    let a1 = semi_major * mass_ratio / one_plus_q;
    let a2 = semi_major - a1;

    let a3 = semi_major * semi_major * semi_major;
    let omega = (total_mass / a3).sqrt();

    let v1 = omega * a1;
    let v2 = -omega * a2;

    (
        Tensor::new([a1, S::ZERO]),
        Tensor::new([S::ZERO, v1]),
        m1,
        Tensor::new([-a2, S::ZERO]),
        Tensor::new([S::ZERO, v2]),
        m2,
    )
}

/// the circular binary's components as measured in `frame`: (position, velocity, mass) of each,
/// body 1 the heavier for q < 1. the corotating frame turns with the orbit at omega, so both
/// components rest in it at their keplerian positions; the inertial and the stationary frame carry
/// the keplerian velocities of `keplerian_binary`.
pub fn circular_binary_state<S: Scalar>(
    total_mass: S,
    semi_major: S,
    mass_ratio: S,
    frame: ReferenceFrame,
) -> [(Tensor<S, 2>, Tensor<S, 2>, S); 2] {
    let (p1, v1, m1, p2, v2, m2) = keplerian_binary(total_mass, semi_major, mass_ratio);
    match frame {
        ReferenceFrame::Corotating => [(p1, Tensor::zeros(), m1), (p2, Tensor::zeros(), m2)],
        ReferenceFrame::Inertial | ReferenceFrame::Stationary => [(p1, v1, m1), (p2, v2, m2)],
    }
}

/// the eccentric binary's components at pericenter in the inertial frame: (position, velocity,
/// mass) of each, body 1 the heavier for q < 1, the center of mass at rest at the origin. the
/// separation lies on the +x axis and the orbit runs counterclockwise
pub fn eccentric_binary_state<S: Scalar + OrderedNumeric>(
    total_mass: S,
    semi_major: S,
    eccentricity: S,
    mass_ratio: S,
) -> [(Tensor<S, 2>, Tensor<S, 2>, S); 2] {
    let bp = BinaryParams::new(total_mass, semi_major, eccentricity, mass_ratio);
    let (separation, relative) = kepler_relative_state(&bp, S::ZERO);
    let (f1, f2) = component_fractions(mass_ratio);
    let m1 = total_mass / (S::ONE + mass_ratio);
    let component = |share: S, mass: S| {
        (
            Tensor::new([separation[0] * share, separation[1] * share]),
            Tensor::new([relative[0] * share, relative[1] * share]),
            mass,
        )
    };
    [component(f1, m1), component(S::ZERO - f2, total_mass - m1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-10 * a.abs().max(b.abs()).max(1.0)
    }

    #[test]
    fn rotate_2d_quarter_turn() {
        let v = Tensor::new([1.0_f64, 0.0]);
        let r = rotate_2d(v, std::f64::consts::FRAC_PI_2);
        assert!(approx(r[0], 0.0));
        assert!(approx(r[1], 1.0));
    }

    #[test]
    fn rotate_2d_full_turn() {
        let v = Tensor::new([3.0_f64, 4.0]);
        let r = rotate_2d(v, 2.0 * std::f64::consts::PI);
        assert!(approx(r[0], 3.0));
        assert!(approx(r[1], 4.0));
    }

    #[test]
    fn advance_spin_integrates_the_orientation() {
        // spin about z at rate 1, advanced 90 deg: R becomes R_z(pi/2) = [[0,-1,0],[1,0,0],[0,0,1]].
        let mut b = crate::Body::<f64, 3>::rigid_sphere(
            0,
            Tensor::zeros(),
            Tensor::zeros(),
            1.0,
            0.1,
            1.0,
            true,
        )
        .with_angular_velocity(Tensor::new([0.0, 0.0, 1.0]));
        // isotropic + torque-free: omega is constant, so the orientation rolls by omega*dt about z.
        b.advance_rotation(Tensor::zeros(), std::f64::consts::FRAC_PI_2);
        let r = b.orientation;
        assert!(approx(r[0][0], 0.0) && approx(r[0][1], -1.0) && approx(r[0][2], 0.0));
        assert!(approx(r[1][0], 1.0) && approx(r[1][1], 0.0) && approx(r[1][2], 0.0));
        assert!(approx(r[2][0], 0.0) && approx(r[2][1], 0.0) && approx(r[2][2], 1.0));
    }

    #[test]
    fn two_way_off_axis_torque_tilts_omega_free_tumbling() {
        // a body spinning about z hit by a reaction torque about x: free 3D rotation integrates the
        // full torque vector, so omega tilts off z (gains an x component). integrating all three
        // components is what lets an asymmetric body tumble; a fixed-axis rotor holds omega on z.
        let mut coll = BodyCollection::new().add(
            crate::Body::<f64, 3>::rigid_sphere(
                0,
                Tensor::zeros(),
                Tensor::zeros(),
                1.0,
                0.1,
                1.0,
                true,
            )
            .with_angular_velocity(Tensor::new([0.0, 0.0, 5.0]))
            .with_two_way_coupling(true),
        );
        let mut delta = crate::BodyDelta::<f64, 3>::new(0);
        delta.torque_delta = Tensor::new([2.0, 0.0, 0.0]); // torque about x; I = 1, dt = 1e-3
        apply_body_deltas(&mut coll, &[delta], 1e-3);
        let w = coll.get(0).omega;
        // Euler integrates I domega = torque dt, so domega_x = 2 * 1e-3 = 2e-3; z spin untouched.
        assert!(
            approx(w[0], 2e-3),
            "omega should tilt toward x (free tumbling): {w:?}"
        );
        assert!(
            approx(w[2], 5.0),
            "the z spin is unchanged by the x torque: {w:?}"
        );
    }

    #[test]
    fn two_way_force_accelerates_by_the_impulse_over_mass() {
        // force_delta is the drag force; the body gains the impulse over the step, dv = F dt / mass.
        // a large force over a tiny step is a small velocity kick.
        let mut coll = BodyCollection::new().add(
            crate::Body::<f64, 3>::rigid_sphere(
                0,
                Tensor::zeros(),
                Tensor::zeros(),
                4.0,
                0.1,
                1.0,
                true,
            )
            .with_two_way_coupling(true),
        );
        let mut delta = crate::BodyDelta::<f64, 3>::new(0);
        delta.force_delta = Tensor::new([8.0, 0.0, 0.0]); // F = 8, mass = 4, dt = 1e-3
        apply_body_deltas(&mut coll, &[delta], 1e-3);
        // dv = F dt / m = 8 * 1e-3 / 4 = 2e-3.
        assert!(
            approx(coll.get(0).velocity[0], 2e-3),
            "{:?}",
            coll.get(0).velocity
        );
    }

    #[test]
    fn anisotropic_torque_free_body_precesses() {
        // torque-free motion of an anisotropic body spinning about a non-principal axis: Euler's
        // gyroscopic term `omega x (I omega)` makes omega precess — it develops a z component absent
        // from the initial state. isotropic (equal) moments zero the gyroscopic term, holding omega
        // fixed.
        let mut aniso = crate::Body::<f64, 3>::rigid_sphere(
            0,
            Tensor::zeros(),
            Tensor::zeros(),
            1.0,
            0.1,
            1.0,
            true,
        )
        .with_inertia_principal([1.0, 2.0, 3.0])
        .with_angular_velocity(Tensor::new([1.0, 1.0, 0.0]));
        aniso.advance_rotation(Tensor::zeros(), 0.05); // torque-free
        assert!(
            aniso.omega[2].abs() > 1e-6,
            "an anisotropic body should precess (omega gains a z component): {:?}",
            aniso.omega,
        );

        let mut iso = crate::Body::<f64, 3>::rigid_sphere(
            0,
            Tensor::zeros(),
            Tensor::zeros(),
            1.0,
            0.1,
            1.0,
            true,
        )
        .with_angular_velocity(Tensor::new([1.0, 1.0, 0.0])); // isotropic default (1,1,1)
        iso.advance_rotation(Tensor::zeros(), 0.05);
        assert!(
            iso.omega[2].abs() < 1e-15,
            "an isotropic body must not precess (zero gyroscopic term): {:?}",
            iso.omega,
        );
    }

    #[test]
    fn rotate_3d_preserves_z() {
        let v = Tensor::new([1.0_f64, 0.0, 5.0]);
        let r = rotate_3d(v, std::f64::consts::FRAC_PI_2);
        assert!(approx(r[2], 5.0));
    }

    #[test]
    fn keplerian_binary_equal_mass() {
        let (p1, v1, m1, p2, v2, m2) = keplerian_binary(2.0_f64, 1.0, 1.0);
        assert!(approx(m1, 1.0));
        assert!(approx(m2, 1.0));
        // equal mass -> equal separation from center
        assert!(approx(p1[0], 0.5));
        assert!(approx(p2[0], -0.5));
        // velocities opposite
        assert!(approx(v1[1], -v2[1]));
    }

    #[test]
    fn keplerian_binary_center_of_mass() {
        let (p1, _, m1, p2, _, m2) = keplerian_binary(3.0_f64, 1.0, 0.5);
        // m1*x1 + m2*x2 = 0
        let com = m1 * p1[0] + m2 * p2[0];
        assert!(approx(com, 0.0));
    }

    #[test]
    fn advance_binary_returns_none_for_non_binary() {
        let coll = BodyCollection::<f64, 2>::new().add(Body::passive(
            0,
            Tensor::zeros(),
            Tensor::zeros(),
            1.0,
            0.1,
        ));
        assert!(advance_binary(&coll, 0.01).is_none());
    }

    #[test]
    fn advance_binary_returns_none_for_corotating() {
        let coll = BodyCollection::<f64, 2>::new()
            .add(Body::gravitational(
                0,
                Tensor::new([0.5, 0.0]),
                Tensor::zeros(),
                1.0,
                0.1,
                0.04,
            ))
            .add(Body::gravitational(
                1,
                Tensor::new([-0.5, 0.0]),
                Tensor::zeros(),
                1.0,
                0.1,
                0.04,
            ))
            .with_name("binary_system")
            .as_binary()
            .with_frame(ReferenceFrame::Corotating)
            .with_binary_params(BinaryParams::new(2.0, 1.0, 0.0, 1.0));
        assert!(advance_binary(&coll, 0.01).is_none());
    }

    #[test]
    fn advance_binary_rotates() {
        let coll = BodyCollection::new()
            .add(Body::gravitational(
                0,
                Tensor::new([0.5, 0.0]),
                Tensor::new([0.0, 1.0]),
                1.0,
                0.1,
                0.04,
            ))
            .add(Body::gravitational(
                1,
                Tensor::new([-0.5, 0.0]),
                Tensor::new([0.0, -1.0]),
                1.0,
                0.1,
                0.04,
            ))
            .with_name("binary_system")
            .as_binary()
            .with_frame(ReferenceFrame::Inertial)
            .with_binary_params(BinaryParams::new(2.0, 1.0, 0.0, 1.0));

        let advanced = advance_binary(&coll, 0.01).unwrap();
        assert_eq!(advanced.len(), 2);

        // positions should have rotated slightly
        let r0 = advanced[0].position.norm();
        assert!(approx(r0, 0.5)); // radius preserved
        assert!(advanced[0].position[1] > 0.0); // rotated counterclockwise
    }

    /// the circular binary of total mass `m`, separation `a` and mass ratio `q` as a prescribed
    /// inertial collection, built from `keplerian_binary`
    fn inertial_binary(m: f64, a: f64, q: f64) -> BodyCollection<f64, 2> {
        let (p1, v1, m1, p2, v2, m2) = keplerian_binary(m, a, q);
        BodyCollection::new()
            .add(Body::gravitational(0, p1, v1, m1, 0.1, 0.04))
            .add(Body::gravitational(1, p2, v2, m2, 0.1, 0.04))
            .as_binary()
            .with_frame(ReferenceFrame::Inertial)
            .with_binary_params(BinaryParams::new(m, a, 0.0, q))
    }

    const MASS_RATIOS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

    #[test]
    fn keplerian_binary_has_zero_center_of_mass_momentum_and_position() {
        for q in MASS_RATIOS {
            let (p1, v1, m1, p2, v2, m2) = keplerian_binary(1.0_f64, 1.0, q);
            assert!(approx(m2 / m1, q), "q = {q}: mass ratio {}", m2 / m1);
            for ax in 0..2 {
                assert!(approx(m1 * v1[ax] + m2 * v2[ax], 0.0), "q = {q}: momentum {ax} = {}", m1 * v1[ax] + m2 * v2[ax]);
                assert!(approx(m1 * p1[ax] + m2 * p2[ax], 0.0), "q = {q}: center of mass {ax} = {}", m1 * p1[ax] + m2 * p2[ax]);
            }
        }
    }

    #[test]
    fn each_keplerian_velocity_is_omega_times_its_own_radius_counterclockwise() {
        for q in MASS_RATIOS {
            let (m, a) = (1.0_f64, 1.0);
            let omega = (m / (a * a * a)).sqrt();
            let (p1, v1, _, p2, v2, _) = keplerian_binary(m, a, q);
            for (pos, vel, label) in [(p1, v1, "body 1"), (p2, v2, "body 2")] {
                assert!(approx(vel.norm(), omega * pos.norm()), "q = {q}, {label}: |v| = {} against omega r = {}", vel.norm(), omega * pos.norm());
                // tangential: v . r = 0; counterclockwise: (r x v)_z = omega r^2 > 0
                assert!(approx(pos[0] * vel[0] + pos[1] * vel[1], 0.0), "q = {q}, {label}: velocity has a radial part");
                let lz = pos[0] * vel[1] - pos[1] * vel[0];
                assert!(approx(lz, omega * pos.norm() * pos.norm()), "q = {q}, {label}: (r x v)_z = {lz}");
            }
        }
    }

    #[test]
    fn the_stored_velocity_is_the_rate_of_the_prescribed_trajectory() {
        // central difference of the prescribed positions over steps of omega h = 1e-3: its error
        // relative to |v| is (omega h)^2 / 6 = 1.7e-7, held here to 1e-6
        for q in MASS_RATIOS {
            let h = 1e-3_f64;
            let mut coll = inertial_binary(1.0, 1.0, q);
            let mut history = Vec::new();
            for _ in 0..200 {
                history.push(coll.bodies().iter().map(|b| (b.position, b.velocity)).collect::<Vec<_>>());
                let advanced = advance_binary(&coll, h).expect("an inertial binary advances");
                for (ii, body) in advanced.iter().enumerate() {
                    coll.get_mut(ii).position = body.position;
                    coll.get_mut(ii).velocity = body.velocity;
                }
            }
            for step in [1, 50, 198] {
                for body in 0..2 {
                    let (before, after) = (history[step - 1][body].0, history[step + 1][body].0);
                    let v = history[step][body].1;
                    for ax in 0..2 {
                        let rate = (after[ax] - before[ax]) / (2.0 * h);
                        assert!((rate - v[ax]).abs() <= 1e-6 * v.norm(),
                                "q = {q}, body {body}, step {step}, axis {ax}: trajectory rate {rate} against stored {}", v[ax]);
                    }
                }
            }
        }
    }

    #[test]
    fn inertial_prescribed_positions_follow_the_circular_orbit() {
        // the positions depend on the initial positions and omega alone: p_1 = a_1 (cos wt, sin wt),
        // p_2 = -a_2 (cos wt, sin wt)
        let (m, a, q, dt, steps) = (1.0_f64, 1.0, 0.5, 0.01, 300);
        let omega = (m / (a * a * a)).sqrt();
        let a1 = a * q / (1.0 + q);
        let a2 = a - a1;
        let mut coll = inertial_binary(m, a, q);
        for _ in 0..steps {
            let advanced = advance_binary(&coll, dt).unwrap();
            for (ii, body) in advanced.iter().enumerate() {
                coll.get_mut(ii).position = body.position;
                coll.get_mut(ii).velocity = body.velocity;
            }
        }
        let phase = omega * dt * steps as f64;
        let (c, s) = (phase.cos(), phase.sin());
        let want = [[a1 * c, a1 * s], [-a2 * c, -a2 * s]];
        for body in 0..2 {
            for ax in 0..2 {
                let got = coll.get(body).position[ax];
                assert!((got - want[body][ax]).abs() < 1e-12, "body {body} axis {ax}: {got} against {}", want[body][ax]);
            }
        }
    }

    #[test]
    fn a_corotating_binary_rests_at_its_keplerian_positions() {
        let (p1, v1, m1, p2, v2, m2) = keplerian_binary(1.0_f64, 1.0, 0.5);
        let corotating = circular_binary_state(1.0_f64, 1.0, 0.5, ReferenceFrame::Corotating);
        assert_eq!([corotating[0].0, corotating[1].0], [p1, p2]);
        assert_eq!([corotating[0].2, corotating[1].2], [m1, m2]);
        assert_eq!([corotating[0].1, corotating[1].1], [Tensor::zeros(), Tensor::zeros()]);
        for frame in [ReferenceFrame::Inertial, ReferenceFrame::Stationary] {
            let state = circular_binary_state(1.0_f64, 1.0, 0.5, frame);
            assert_eq!([state[0].1, state[1].1], [v1, v2], "{frame:?} carries the keplerian velocities");
        }
    }

    #[test]
    fn a_corotating_binary_stays_at_rest_under_the_body_update() {
        let state = circular_binary_state(1.0_f64, 1.0, 0.5, ReferenceFrame::Corotating);
        let mut coll = BodyCollection::new()
            .add(Body::gravitational(0, state[0].0, state[0].1, state[0].2, 0.1, 0.04))
            .add(Body::gravitational(1, state[1].0, state[1].1, state[1].2, 0.1, 0.04))
            .as_binary()
            .with_frame(ReferenceFrame::Corotating)
            .with_binary_params(BinaryParams::new(1.0, 1.0, 0.0, 0.5));
        for _ in 0..100 {
            apply_body_deltas(&mut coll, &[], 0.01);
        }
        for (ii, (position, _, _)) in state.iter().enumerate() {
            assert_eq!(coll.get(ii).position, *position, "body {ii} moved in its corotating frame");
            assert_eq!(coll.get(ii).velocity, Tensor::zeros(), "body {ii} gained a frame-relative velocity");
        }
    }

    fn horizon_ledger(coll: &BodyCollection<f64, 3>) -> (f64, f64, f64, f64) {
        match coll.get(0).kind {
            BodyKind::Horizon { total_accreted_mass, total_accreted_energy, mdot, edot, .. } => (total_accreted_mass, total_accreted_energy, mdot, edot),
            _ => panic!("body 0 is the horizon"),
        }
    }

    /// the body update of one step of a run whose kernels book nothing onto the horizon: the
    /// consolidated deltas of an empty accumulator
    fn update_without_deltas(coll: &mut BodyCollection<f64, 3>, dt: f64) {
        let deltas = crate::DiagnosticAccumulator::<f64, 3>::new(1).consolidate();
        assert_eq!((deltas.len(), deltas[0].mass_delta, deltas[0].energy_delta), (1, 0.0, 0.0));
        apply_body_deltas(coll, &deltas, dt);
    }

    #[test]
    fn the_body_update_keeps_the_rates_of_the_accepted_shell_receipt() {
        let dt = 0.15;
        let mut coll = BodyCollection::<f64, 3>::new().add(Body::horizon(0, 1.6, 3.0));

        // first accepted step: the receipt, then the body update of the same step
        coll.get_mut(0).book_shell_receipt(60.0, -4.0, dt);
        update_without_deltas(&mut coll, dt);
        let first = horizon_ledger(&coll);
        assert_eq!(first, (60.0 * dt, -4.0 * dt, 60.0, -4.0), "after the first step");

        // second accepted step with another flux: the rates are the second receipt's, and each
        // rate times the step is that step's change of its total, the energy with its sign
        coll.get_mut(0).book_shell_receipt(62.0, -3.5, dt);
        update_without_deltas(&mut coll, dt);
        let second = horizon_ledger(&coll);
        assert_eq!((second.2, second.3), (62.0, -3.5), "after the second step");
        assert_eq!((second.0, second.1), (first.0 + 62.0 * dt, first.1 + -3.5 * dt));
        assert!(second.0 - first.0 > 0.0 && second.1 - first.1 < 0.0, "the second step booked nothing");
        assert!((second.2 * dt - (second.0 - first.0)).abs() < 4.0 * f64::EPSILON * second.0);
        assert!((second.3 * dt - (second.1 - first.1)).abs() < 4.0 * f64::EPSILON * second.1.abs());

        // third accepted step through a shell that carries no flux: both rates read zero and the
        // totals stand
        coll.get_mut(0).book_shell_receipt(0.0, 0.0, dt);
        let zero = horizon_ledger(&coll);
        assert_eq!(zero, (second.0, second.1, 0.0, 0.0), "after a receipt of zero flux");
        update_without_deltas(&mut coll, dt);
        assert_eq!(horizon_ledger(&coll), zero, "after the body update of the zero step");

        // a body update between receipts leaves the ledger as the last receipt set it
        coll.get_mut(0).book_shell_receipt(7.0, -0.5, dt);
        let fourth = horizon_ledger(&coll);
        for _ in 0..3 {
            update_without_deltas(&mut coll, dt);
        }
        assert_eq!(horizon_ledger(&coll), fourth);
    }

    #[test]
    #[should_panic(expected = "belongs to its shell receipt")]
    fn a_mass_delta_for_a_horizon_is_refused_by_the_body_update() {
        let mut coll = BodyCollection::<f64, 3>::new().add(Body::horizon(0, 1.6, 3.0));
        let mut delta = crate::BodyDelta::<f64, 3>::new(0);
        delta.mass_delta = 9.0;
        delta.energy_delta = -0.6;
        apply_body_deltas(&mut coll, &[delta], 0.15);
    }

    #[test]
    fn a_sink_books_its_mass_delta_and_its_rate_through_the_body_update() {
        let mut coll = BodyCollection::<f64, 3>::new().add(Body::black_hole(0, Tensor::zeros(), Tensor::zeros(), 1.0, 0.1, 0.04, 10.0, 0.0, 0.2));
        let ledger = |coll: &BodyCollection<f64, 3>| match coll.get(0).kind {
            BodyKind::BlackHole { total_accreted_mass, accretion_rate, .. } => (total_accreted_mass, accretion_rate),
            _ => panic!("body 0 is the sink"),
        };
        let mut delta = crate::BodyDelta::<f64, 3>::new(0);
        delta.mass_delta = 0.3;
        apply_body_deltas(&mut coll, &[delta], 0.1);
        assert_eq!(ledger(&coll), (0.3, 0.3 / 0.1));
        // a step that removes nothing leaves the total and sets the rate to zero
        apply_body_deltas(&mut coll, &[crate::BodyDelta::<f64, 3>::new(0)], 0.1);
        assert_eq!(ledger(&coll), (0.3, 0.0));
        // a receipt meant for a horizon leaves a sink as it is
        coll.get_mut(0).book_shell_receipt(60.0, -4.0, 0.1);
        assert_eq!(ledger(&coll), (0.3, 0.0));
    }

    fn eccentric(q: f64, e: f64) -> BodyCollection<f64, 2> {
        let [(p1, v1, m1), (p2, v2, m2)] = eccentric_binary_state(1.0, 0.8, e, q);
        BodyCollection::new()
            .add(crate::Body::gravitational(0, p1, v1, m1, 0.0, 0.1))
            .add(crate::Body::gravitational(1, p2, v2, m2, 0.0, 0.1))
            .as_binary()
            .with_binary_params(BinaryParams::new(1.0, 0.8, e, q))
    }

    fn step(coll: &mut BodyCollection<f64, 2>, dt: f64) {
        let advanced = advance_binary(coll, dt).expect("an inertial binary advances");
        for ii in 0..2 {
            coll.get_mut(ii).position = advanced[ii].position;
            coll.get_mut(ii).velocity = advanced[ii].velocity;
        }
    }

    /// the analytic ellipse at time t after pericenter: the separation vector and its rate
    fn analytic(e: f64, t: f64) -> ([f64; 2], [f64; 2]) {
        let bp = BinaryParams::new(1.0, 0.8, e, 0.5);
        let omega = (1.0_f64 / 0.8_f64.powi(3)).sqrt();
        kepler_relative_state(&bp, eccentric_anomaly(omega * t, e))
    }

    #[test]
    fn keplers_equation_holds_at_every_mean_anomaly_and_eccentricity() {
        for e in [1e-12, 0.01, 0.3, 0.5, 0.9, 0.99, 0.999] {
            for kk in -400..=400 {
                let mean = kk as f64 * 0.0157;
                let anomaly = eccentric_anomaly(mean, e);
                assert!(anomaly.abs() <= std::f64::consts::PI + 1e-15, "e {e}, mean {mean}: {anomaly}");
                let got = anomaly - e * anomaly.sin();
                let residual = (got - mean).sin().abs();
                assert!(residual < 3e-15, "e {e}, mean {mean}: E {anomaly}, residual {residual:e}");
            }
        }
    }

    #[test]
    fn an_eccentric_binary_starts_at_pericenter_with_zero_total_momentum() {
        for q in [0.25, 0.5, 1.0, 2.0] {
            for e in [0.1, 0.5, 0.9] {
                let [(p1, v1, m1), (p2, v2, m2)] = eccentric_binary_state(1.0, 0.8, e, q);
                assert!(approx(p1[0] - p2[0], 0.8 * (1.0 - e)), "q {q}, e {e}: pericenter separation");
                assert!(approx(p1[1], 0.0) && approx(p2[1], 0.0) && approx(v1[0], 0.0) && approx(v2[0], 0.0));
                // the vis-viva speed at pericenter, counterclockwise
                let speed = ((1.0 + e) / (1.0 - e) / 0.8_f64).sqrt();
                assert!(approx(v1[1] - v2[1], speed), "q {q}, e {e}: {} against {speed}", v1[1] - v2[1]);
                assert!((m1 * p1[0] + m2 * p2[0]).abs() < 1e-15, "q {q}, e {e}: center of mass");
                assert!((m1 * v1[1] + m2 * v2[1]).abs() < 1e-15, "q {q}, e {e}: total momentum");
            }
        }
    }

    #[test]
    fn an_eccentric_binary_follows_the_ellipse_and_conserves_its_invariants() {
        let omega = (1.0_f64 / 0.8_f64.powi(3)).sqrt();
        let period = 2.0 * std::f64::consts::PI / omega;
        for e in [0.1, 0.5, 0.9] {
            let mut coll = eccentric(0.5, e);
            let steps = 4000;
            let dt = 3.0 * period / steps as f64;
            let h = 0.8 * (1.0 - e * e) * (1.0 / (0.8 * (1.0 - e * e))).sqrt();
            for kk in 1..=steps {
                step(&mut coll, dt);
                let (a, b) = (coll.get(0), coll.get(1));
                let r = [a.position[0] - b.position[0], a.position[1] - b.position[1]];
                let v = [a.velocity[0] - b.velocity[0], a.velocity[1] - b.velocity[1]];
                let (want_r, want_v) = analytic(e, kk as f64 * dt);
                for ax in 0..2 {
                    assert!((r[ax] - want_r[ax]).abs() < 2e-11, "e {e}, step {kk}: r {r:?} against {want_r:?}");
                    assert!((v[ax] - want_v[ax]).abs() < 2e-10, "e {e}, step {kk}: v {v:?} against {want_v:?}");
                }
                let dist = r[0].hypot(r[1]);
                let energy = 0.5 * (v[0] * v[0] + v[1] * v[1]) - 1.0 / dist;
                assert!((energy + 1.0 / 1.6).abs() < 1e-11, "e {e}, step {kk}: specific energy {energy}");
                assert!((r[0] * v[1] - r[1] * v[0] - h).abs() < 1e-11, "e {e}, step {kk}: specific angular momentum");
                let (m1, m2) = (a.mass, b.mass);
                for ax in 0..2 {
                    assert!((m1 * a.position[ax] + m2 * b.position[ax]).abs() < 1e-14, "center of mass moved");
                    assert!((m1 * a.velocity[ax] + m2 * b.velocity[ax]).abs() < 1e-13, "total momentum");
                }
            }
        }
    }

    #[test]
    fn an_eccentric_step_depends_on_the_positions_alone() {
        // the stored velocity plays no part in the phase, so a state restored from its positions
        // takes the identical step
        let mut coll = eccentric(0.5, 0.5);
        step(&mut coll, 0.37);
        let want = advance_binary(&coll, 0.11).unwrap();
        coll.get_mut(0).velocity = Tensor::new([3.0, -7.0]);
        coll.get_mut(1).velocity = Tensor::new([-2.0, 5.0]);
        let got = advance_binary(&coll, 0.11).unwrap();
        for ii in 0..2 {
            for ax in 0..2 {
                assert_eq!(got[ii].position[ax].to_bits(), want[ii].position[ax].to_bits());
                assert_eq!(got[ii].velocity[ax].to_bits(), want[ii].velocity[ax].to_bits());
            }
        }
    }

    #[test]
    fn a_zero_eccentricity_takes_the_rotation_bit_for_bit() {
        let (p1, v1, m1, p2, v2, m2) = keplerian_binary(1.0_f64, 0.8, 0.5);
        let coll = BodyCollection::new()
            .add(crate::Body::gravitational(0, p1, v1, m1, 0.0, 0.1))
            .add(crate::Body::gravitational(1, p2, v2, m2, 0.0, 0.1))
            .as_binary()
            .with_binary_params(BinaryParams::new(1.0, 0.8, 0.0, 0.5));
        let advanced = advance_binary(&coll, 0.3).unwrap();
        let theta = (1.0_f64 / 0.8_f64.powi(3)).sqrt() * 0.3;
        assert_eq!(advanced[0].position[0].to_bits(), (p1[0] * theta.cos() - p1[1] * theta.sin()).to_bits());
        assert_eq!(advanced[0].position[1].to_bits(), (p1[0] * theta.sin() + p1[1] * theta.cos()).to_bits());
    }
}
