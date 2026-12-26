// =============================================================================
// body_snapshot.rs
//
// capture body and fragment state and encode the body group for a checkpoint.
//
// usage:
//   let snapshot = body_state_snap(bodies);
// =============================================================================

use crate::state::ImmersedBodies;
use symbi_io::{DataRef, Dataset, Tree};

// =============================================================================
// body state round-trip: the per-body kinematic + accretion ledger a restart
// must restore. bodies re-attach from the config on restart, so without this
// group a moving body's orbit phase and a sink's cumulative accreted mass
// silently reset — wrong physics for binaries, a broken cumulative ledger for
// accretors.
// =============================================================================

/// the materialized per-body state buffers a write borrows (Snapshot-style).
pub(super) struct BodyStateSnap {
    pos: Vec<f64>,             // [nb, D]
    vel: Vec<f64>,             // [nb, D]
    mass: Vec<f64>,            // [nb]
    accreted: Vec<f64>,        // [nb] cumulative rest mass (0 for non-sinks)
    rate: Vec<f64>,            // [nb] instantaneous Mdot (0 for non-sinks)
    accreted_energy: Vec<f64>, // [nb] cumulative covariant (killing) energy (GR horizon only)
    energy_rate: Vec<f64>,     // [nb] instantaneous Edot (GR horizon only)
    slip_heat: Vec<f64>,       // [nb] cumulative magnetic-slip heat released by the body's shell
    slip_heat_rate: Vec<f64>,  // [nb] its rate over the last step
    ang_mom: Vec<f64>,         // [nb, 3] world-frame angular momentum L = I omega
    ke_trans: Vec<f64>,        // [nb] translational kinetic energy 0.5 m |v|^2
    ke_rot: Vec<f64>,          // [nb] rotational kinetic energy 0.5 omega.I.omega
    orientation: Vec<f64>,     // [nb, 3, 3] row-major rotation matrix (evolved spin state)
    omega: Vec<f64>,           // [nb, 3] angular-velocity vector
    shape_json: Vec<String>,   // per-body CSG wire (empty = the analytic sphere), for viz
    kind: Vec<&'static str>, // per-body kind name: the horizon of a ledger is the body of kind "horizon"
    nb: usize,
    fragments: Option<FragmentSnap>,
}

/// the evolving state of a bonded assembly: each bond's pair, rest length, tangential slip and
/// intact flag in bond-list order, and each touching pair's contact slip in pair order. the bond
/// list is rebuilt from the configuration at every start; these restore what it has lived through
struct FragmentSnap {
    bond_pairs: Vec<u64>,    // [nbond, 2]
    bond_rest: Vec<f64>,     // [nbond]
    bond_slip: Vec<f64>,     // [nbond, 3]
    bond_intact: Vec<u64>,   // [nbond] 1 intact, 0 broken
    contact_pairs: Vec<u64>, // [ncontact, 2]
    contact_slip: Vec<f64>,  // [ncontact, 3]
}

fn fragment_snap(physics: &symbi_ib::FragmentPhysics) -> FragmentSnap {
    let mut snap = FragmentSnap {
        bond_pairs: Vec::new(),
        bond_rest: Vec::new(),
        bond_slip: Vec::new(),
        bond_intact: Vec::new(),
        contact_pairs: Vec::new(),
        contact_slip: Vec::new(),
    };
    for bond in &physics.bonds {
        snap.bond_pairs.extend([bond.i as u64, bond.j as u64]);
        snap.bond_rest.push(bond.rest_length);
        snap.bond_slip.extend((0..3).map(|k| bond.slip[k]));
        snap.bond_intact.push(bond.intact as u64);
    }
    if let Some(contacts) = &physics.contacts {
        for ((i, j), slip) in contacts.slip_pairs() {
            snap.contact_pairs.extend([i as u64, j as u64]);
            snap.contact_slip.extend((0..3).map(|k| slip[k]));
        }
    }
    snap
}

pub(super) fn body_state_snap<const D: usize>(im: &ImmersedBodies<D>) -> BodyStateSnap {
    let nb = im.bodies.len();
    let mut snap = BodyStateSnap {
        pos: Vec::with_capacity(nb * D),
        vel: Vec::with_capacity(nb * D),
        mass: Vec::with_capacity(nb),
        accreted: Vec::with_capacity(nb),
        rate: Vec::with_capacity(nb),
        accreted_energy: Vec::with_capacity(nb),
        energy_rate: Vec::with_capacity(nb),
        slip_heat: Vec::with_capacity(nb),
        slip_heat_rate: Vec::with_capacity(nb),
        ang_mom: Vec::with_capacity(nb * 3),
        ke_trans: Vec::with_capacity(nb),
        ke_rot: Vec::with_capacity(nb),
        orientation: Vec::with_capacity(nb * 9),
        omega: Vec::with_capacity(nb * 3),
        shape_json: Vec::with_capacity(nb),
        kind: Vec::with_capacity(nb),
        nb,
        fragments: im.fragment_physics.as_ref().map(fragment_snap),
    };
    for b in 0..nb {
        // the CSG shape wire (empty for the analytic sphere) — a self-describing silhouette for viz.
        snap.shape_json.push(
            im.shapes
                .get(b)
                .and_then(|s| s.as_ref())
                .map(|s| s.to_json())
                .unwrap_or_default(),
        );
        let body = im.bodies.get(b);
        snap.kind.push(body.kind.name());
        for a in 0..D {
            snap.pos.push(body.position[a]);
            snap.vel.push(body.velocity[a]);
        }
        // the evolved rigid-body rotation: the orientation matrix (row-major) + angular velocity.
        for i in 0..3 {
            for j in 0..3 {
                snap.orientation.push(body.orientation[i][j]);
            }
        }
        for k in 0..3 {
            snap.omega.push(body.omega[k]);
        }
        // the rigid-body ledgers: world-frame angular momentum + the split kinetic energy, so viz can
        // draw an L glyph and plot the translational/rotational energy budget.
        let l = body.angular_momentum();
        for k in 0..3 {
            snap.ang_mom.push(l[k]);
        }
        snap.ke_trans.push(body.translational_ke());
        snap.ke_rot.push(body.rotational_ke());
        snap.mass.push(body.mass);
        let (acc, rate) = match body.kind {
            symbi_ib::BodyKind::BlackHole {
                total_accreted_mass,
                accretion_rate,
                ..
            } => (total_accreted_mass, accretion_rate),
            // the GR horizon books the shell-flux rest-mass ledger into the same datasets (Mdot).
            symbi_ib::BodyKind::Horizon {
                total_accreted_mass,
                mdot,
                ..
            } => (total_accreted_mass, mdot),
            _ => (0.0, 0.0),
        };
        snap.accreted.push(acc);
        snap.rate.push(rate);
        // the GR horizon also books the covariant (killing) energy ledger (Edot, cumulative E).
        let (acc_e, rate_e) = match body.kind {
            symbi_ib::BodyKind::Horizon {
                total_accreted_energy,
                edot,
                ..
            } => (total_accreted_energy, edot),
            _ => (0.0, 0.0),
        };
        snap.accreted_energy.push(acc_e);
        snap.energy_rate.push(rate_e);
        snap.slip_heat.push(body.slip_heat_total);
        snap.slip_heat_rate.push(body.slip_heat_rate);
    }
    snap
}

/// the frame a body's position and velocity components are written in: cartesian, with the
/// meridional (x, z) pair on the 2D spherical (r, theta) section
const BODY_POSITION_FRAME: &str = "meridional";

pub(super) fn body_state_group<'a, const D: usize>(
    snap: &'a BodyStateSnap,
    heat_name: &str,
) -> Tree<'a> {
    let nb = snap.nb;
    let mut t = Tree::new("bodies")
        .with_attr("n_bodies", nb as u64)
        .with_attr("position_frame", BODY_POSITION_FRAME)
        .with_dataset(Dataset::new(
            "position",
            vec![nb, D],
            DataRef::F64(&snap.pos),
        ))
        .with_dataset(Dataset::new(
            "velocity",
            vec![nb, D],
            DataRef::F64(&snap.vel),
        ))
        .with_dataset(Dataset::new("mass", vec![nb], DataRef::F64(&snap.mass)))
        .with_dataset(Dataset::new(
            "total_accreted_mass",
            vec![nb],
            DataRef::F64(&snap.accreted),
        ))
        .with_dataset(Dataset::new(
            "accretion_rate",
            vec![nb],
            DataRef::F64(&snap.rate),
        ))
        .with_dataset(Dataset::new(
            "total_accreted_energy",
            vec![nb],
            DataRef::F64(&snap.accreted_energy),
        ))
        .with_dataset(Dataset::new(
            "accretion_energy_rate",
            vec![nb],
            DataRef::F64(&snap.energy_rate),
        ))
        .with_dataset(Dataset::new(
            heat_name.to_string(),
            vec![nb],
            DataRef::F64(&snap.slip_heat),
        ))
        .with_dataset(Dataset::new(
            format!("{heat_name}_rate"),
            vec![nb],
            DataRef::F64(&snap.slip_heat_rate),
        ))
        .with_dataset(Dataset::new(
            "orientation",
            vec![nb, 3, 3],
            DataRef::F64(&snap.orientation),
        ))
        .with_dataset(Dataset::new(
            "omega",
            vec![nb, 3],
            DataRef::F64(&snap.omega),
        ))
        .with_dataset(Dataset::new(
            "angular_momentum",
            vec![nb, 3],
            DataRef::F64(&snap.ang_mom),
        ))
        .with_dataset(Dataset::new(
            "ke_translational",
            vec![nb],
            DataRef::F64(&snap.ke_trans),
        ))
        .with_dataset(Dataset::new(
            "ke_rotational",
            vec![nb],
            DataRef::F64(&snap.ke_rot),
        ));
    // the per-body CSG shape wire as a string attr (empty = analytic sphere); viz reconstructs the
    // body silhouette from it + the position/orientation.
    for (b, wire) in snap.shape_json.iter().enumerate() {
        t.push_attr(format!("shape_{b}"), wire.clone());
    }
    // the kind of every body as a string attr: a reader identifies the horizon of the ledger, and
    // tells a sink from a wall, by name
    for (b, kind) in snap.kind.iter().enumerate() {
        t.push_attr(format!("kind_{b}"), kind.to_string());
    }
    if let Some(f) = &snap.fragments {
        let nbond = f.bond_rest.len();
        let ncontact = f.contact_pairs.len() / 2;
        t.push_group(
            Tree::new("fragments")
                .with_dataset(Dataset::new(
                    "bond_pairs",
                    vec![nbond, 2],
                    DataRef::U64(&f.bond_pairs),
                ))
                .with_dataset(Dataset::new(
                    "bond_rest_length",
                    vec![nbond],
                    DataRef::F64(&f.bond_rest),
                ))
                .with_dataset(Dataset::new(
                    "bond_slip",
                    vec![nbond, 3],
                    DataRef::F64(&f.bond_slip),
                ))
                .with_dataset(Dataset::new(
                    "bond_intact",
                    vec![nbond],
                    DataRef::U64(&f.bond_intact),
                ))
                .with_dataset(Dataset::new(
                    "contact_pairs",
                    vec![ncontact, 2],
                    DataRef::U64(&f.contact_pairs),
                ))
                .with_dataset(Dataset::new(
                    "contact_slip",
                    vec![ncontact, 3],
                    DataRef::F64(&f.contact_slip),
                )),
        );
    }
    t
}
