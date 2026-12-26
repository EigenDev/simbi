// =============================================================================
// body_restore.rs
//
// check the stored body frame and restore body, sink and fragment state.
//
// usage:
//   restore_bodies(group, bodies)?;
// =============================================================================

use super::{IoError, Result};
use crate::state::ImmersedBodies;
use symbi_io::TreeBuf;

/// restore a bonded assembly's evolving state onto the bond list the configuration rebuilt: the
/// file's bonds must join the same pairs in the same order, or the restart is refused
/// every check `restore_fragments` makes, before it writes: the recorded bond list is the run's,
/// every record the restore indexes is long enough, and the file carries contact state only where
/// the run configures a contact model
fn check_fragments(fragments_g: &TreeBuf, physics: &symbi_ib::FragmentPhysics) -> Result<()> {
    let f64_len = |name: &str| -> Result<usize> {
        fragments_g
            .find_dataset(name)
            .and_then(|d| d.data.as_f64().map(|v| v.len()))
            .ok_or_else(|| IoError::MissingPath(format!("bodies/fragments/{name}")))
    };
    let pairs = fragments_g
        .find_dataset("bond_pairs")
        .and_then(|d| d.data.as_u64().map(|v| v.to_vec()))
        .ok_or_else(|| IoError::MissingPath("bodies/fragments/bond_pairs".into()))?;
    let configured: Vec<u64> = physics
        .bonds
        .iter()
        .flat_map(|b| [b.i as u64, b.j as u64])
        .collect();
    if pairs != configured {
        return Err(IoError::Backend(format!(
            "the checkpoint records {} bond(s) joining {pairs:?}; this run configures {} joining \
             {configured:?}. a bonded assembly resumes onto the bond list it was written with",
            pairs.len() / 2,
            configured.len() / 2
        )));
    }
    let short = |name: &str, have: usize, want: usize| -> Result<()> {
        if have < want {
            return Err(IoError::ShapeMismatch {
                path: format!("bodies/fragments/{name}"),
                expected: vec![want],
                actual: vec![have],
            });
        }
        Ok(())
    };
    let n = physics.bonds.len();
    short("bond_rest_length", f64_len("bond_rest_length")?, n)?;
    short("bond_slip", f64_len("bond_slip")?, 3 * n)?;
    let intact = fragments_g
        .find_dataset("bond_intact")
        .and_then(|d| d.data.as_u64().map(|v| v.len()))
        .ok_or_else(|| IoError::MissingPath("bodies/fragments/bond_intact".into()))?;
    short("bond_intact", intact, n)?;
    let contact_pairs = fragments_g
        .find_dataset("contact_pairs")
        .and_then(|d| d.data.as_u64().map(|v| v.len()))
        .ok_or_else(|| IoError::MissingPath("bodies/fragments/contact_pairs".into()))?;
    short(
        "contact_slip",
        f64_len("contact_slip")?,
        3 * (contact_pairs / 2),
    )?;
    if physics.contacts.is_none() && contact_pairs > 0 {
        return Err(IoError::Backend(
            "the checkpoint records contact state; this run configures no contact model".into(),
        ));
    }
    Ok(())
}

fn restore_fragments(fragments_g: &TreeBuf, physics: &mut symbi_ib::FragmentPhysics) -> Result<()> {
    check_fragments(fragments_g, physics)?;
    let f64s = |name: &str| -> Result<Vec<f64>> {
        fragments_g
            .find_dataset(name)
            .and_then(|d| d.data.as_f64().map(|v| v.to_vec()))
            .ok_or_else(|| IoError::MissingPath(format!("bodies/fragments/{name}")))
    };
    let u64s = |name: &str| -> Result<Vec<u64>> {
        fragments_g
            .find_dataset(name)
            .and_then(|d| d.data.as_u64().map(|v| v.to_vec()))
            .ok_or_else(|| IoError::MissingPath(format!("bodies/fragments/{name}")))
    };
    let pairs = u64s("bond_pairs")?;
    let configured: Vec<u64> = physics
        .bonds
        .iter()
        .flat_map(|b| [b.i as u64, b.j as u64])
        .collect();
    if pairs != configured {
        return Err(IoError::Backend(format!(
            "the checkpoint records {} bond(s) joining {pairs:?}; this run configures {} joining \
             {configured:?}. a bonded assembly resumes onto the bond list it was written with",
            pairs.len() / 2,
            configured.len() / 2
        )));
    }
    let (rest, slip, intact) = (
        f64s("bond_rest_length")?,
        f64s("bond_slip")?,
        u64s("bond_intact")?,
    );
    for (k, bond) in physics.bonds.iter_mut().enumerate() {
        bond.rest_length = rest[k];
        for a in 0..3 {
            bond.slip[a] = slip[3 * k + a];
        }
        bond.intact = intact[k] != 0;
    }
    let contact_pairs = u64s("contact_pairs")?;
    let contact_slip = f64s("contact_slip")?;
    match physics.contacts.as_mut() {
        Some(contacts) => contacts.set_slip_pairs((0..contact_pairs.len() / 2).map(|c| {
            (
                (
                    contact_pairs[2 * c] as usize,
                    contact_pairs[2 * c + 1] as usize,
                ),
                symbi_algebra::Tensor::new([
                    contact_slip[3 * c],
                    contact_slip[3 * c + 1],
                    contact_slip[3 * c + 2],
                ]),
            )
        })),
        None if !contact_pairs.is_empty() => {
            return Err(IoError::Backend(
                "the checkpoint records contact state; this run configures no contact model".into(),
            ));
        }
        None => {}
    }
    Ok(())
}

/// every check `restore_bodies` makes before it writes: the records it indexes are present and
/// long enough for the run's bodies, and the file and the run carry a bonded assembly together
pub(super) fn check_bodies<const D: usize>(
    bodies_g: &TreeBuf,
    im: &ImmersedBodies<D>,
    chart: symbi_geometry::Geometry,
) -> Result<()> {
    let len = |name: &str| -> Option<usize> {
        bodies_g
            .find_dataset(name)
            .and_then(|d| d.data.as_f64().map(|v| v.len()))
    };
    let need = |name: &str| -> Result<usize> {
        len(name).ok_or_else(|| IoError::MissingPath(format!("bodies/{name}")))
    };
    let nb = im.bodies.len().min(need("mass")?);
    let short = |name: &str, have: usize, want: usize| -> Result<()> {
        if have < want {
            return Err(IoError::ShapeMismatch {
                path: format!("bodies/{name}"),
                expected: vec![want],
                actual: vec![have],
            });
        }
        Ok(())
    };
    for (name, per) in [
        ("position", D),
        ("velocity", D),
        ("total_accreted_mass", 1),
        ("accretion_rate", 1),
    ] {
        short(name, need(name)?, nb * per)?;
    }
    check_body_frame::<D>(bodies_g, im, chart, nb)?;
    for (name, per) in [
        ("magnetic_slip_heating", 1),
        ("exported_slip_heat", 1),
        ("magnetic_slip_heating_rate", 1),
        ("exported_slip_heat_rate", 1),
        ("total_accreted_energy", 1),
        ("accretion_energy_rate", 1),
        ("orientation", 9),
        ("omega", 3),
    ] {
        if let Some(have) = len(name) {
            short(name, have, nb * per)?;
        }
    }
    match (
        bodies_g.find_group("fragments"),
        im.fragment_physics.as_ref(),
    ) {
        (Some(g), Some(physics)) => check_fragments(g, physics),
        (None, Some(_)) => Err(IoError::Backend(
            "the checkpoint records no bonded-assembly state; this run configures a bonded \
             assembly, whose bonds and contacts would restart from their formation"
                .into(),
        )),
        (Some(_), None) => Err(IoError::Backend(
            "the checkpoint records a bonded assembly; this run configures none".into(),
        )),
        (None, None) => Ok(()),
    }
}

/// a checkpoint written before its bodies recorded `position_frame` placed a penalizing body
/// (drain, porous, rigid, torque-free, shaped) on the 2D spherical chart with its two components
/// read as (z, x); the body source, the feedback and the census read the same pair as (x, z). a
/// body whose two components agree sits on the symmetry line where both readings coincide, and
/// restarts unchanged; any other penalizing body is refused by name: the run it belongs to placed
/// one body at two points, which no configuration under the meridional frame reproduces
fn check_body_frame<const D: usize>(
    bodies_g: &TreeBuf,
    im: &ImmersedBodies<D>,
    chart: symbi_geometry::Geometry,
    nb: usize,
) -> Result<()> {
    if D != 2
        || chart != symbi_geometry::Geometry::Spherical
        || bodies_g.find_attr("position_frame").is_some()
    {
        return Ok(());
    }
    let values = |name: &str| {
        bodies_g
            .find_dataset(name)
            .and_then(|d| d.data.as_f64().map(|v| v.to_vec()))
            .unwrap_or_default()
    };
    let (pos, vel) = (values("position"), values("velocity"));
    for b in 0..nb {
        if im.bodies.get(b).mask_radius().is_none() {
            continue;
        }
        let (p, v) = (&pos[b * D..b * D + 2], &vel[b * D..b * D + 2]);
        if p[0] != p[1] || v[0] != v[1] {
            return Err(IoError::Backend(format!(
                "immersed body {b} penalizes the gas on the 2D spherical chart, and this checkpoint \
                 predates the meridional body frame: its mask sat at x = {}, z = {} (position read \
                 as (z, x)) while its gravity and census exclusion sat at x = {}, z = {}. bodies \
                 now read (x, z) in every operator, so no configuration reproduces that run: \
                 swapping the components (position ({}, {}), velocity ({}, {})) keeps the mask \
                 where it was and moves the gravity with it. a run on this body needs review, \
                 and a restart starts a new run from a fresh configuration",
                p[1], p[0], p[0], p[1], p[1], p[0], v[1], v[0]
            )));
        }
    }
    Ok(())
}

/// restore the per-body kinematic and accretion state recorded under `bodies` over the
/// config-attached collection `im`: without it a restart resets a moving body's orbit phase and
/// a sink's cumulative accreted mass. files written before a dataset existed keep the config
/// value for that quantity.
pub(super) fn restore_bodies<const D: usize>(
    bodies_g: &TreeBuf,
    im: &mut ImmersedBodies<D>,
) -> Result<()> {
    let get = |name: &str| -> Result<Vec<f64>> {
        Ok(bodies_g
            .find_dataset(name)
            .ok_or_else(|| IoError::MissingPath(format!("bodies/{name}")))?
            .data
            .as_f64()
            .ok_or_else(|| IoError::MissingPath(format!("bodies/{name}: not f64")))?
            .to_vec())
    };
    let (pos, vel) = (get("position")?, get("velocity")?);
    let (mass, accreted, rate) = (
        get("mass")?,
        get("total_accreted_mass")?,
        get("accretion_rate")?,
    );
    let nb = im.bodies.len().min(mass.len());
    // the slip heat under either closure's name; files written before the receipt existed
    // leave the counters at zero.
    let optional = |name: &str| -> Option<Vec<f64>> {
        bodies_g
            .find_dataset(name)
            .and_then(|d| d.data.as_f64().map(|v| v.to_vec()))
    };
    let heat = optional("magnetic_slip_heating").or_else(|| optional("exported_slip_heat"));
    let (accreted_energy, energy_rate) = (
        optional("total_accreted_energy"),
        optional("accretion_energy_rate"),
    );
    let heat_rate =
        optional("magnetic_slip_heating_rate").or_else(|| optional("exported_slip_heat_rate"));
    for b in 0..nb {
        let body = im.bodies.get_mut(b);
        for a in 0..D {
            body.position[a] = pos[b * D + a];
            body.velocity[a] = vel[b * D + a];
        }
        body.mass = mass[b];
        // the slip heat belongs to the body that owns the slip; a gravity-only proxy of it on
        // a coarser level carries the coupling stripped and books nothing.
        if matches!(body.spec.magnetic, symbi_ib::MagneticSpec::Slip { .. }) {
            if let Some(h) = heat.as_ref() {
                body.slip_heat_total = h[b];
            }
            if let Some(h) = heat_rate.as_ref() {
                body.slip_heat_rate = h[b];
            }
        }
        if let symbi_ib::BodyKind::BlackHole {
            total_accreted_mass,
            accretion_rate,
            ..
        } = &mut body.kind
        {
            *total_accreted_mass = accreted[b];
            *accretion_rate = rate[b];
        }
        // the horizon's ledger continues across a restart: its accreted rest mass and covariant
        // energy and the last step's rates, as the file holds them
        if let symbi_ib::BodyKind::Horizon {
            total_accreted_mass,
            total_accreted_energy,
            mdot,
            edot,
            ..
        } = &mut body.kind
        {
            *total_accreted_mass = accreted[b];
            *mdot = rate[b];
            if let Some(e) = accreted_energy.as_ref() {
                *total_accreted_energy = e[b];
            }
            if let Some(e) = energy_rate.as_ref() {
                *edot = e[b];
            }
        }
    }
    // restore the evolved rigid-body rotation (orientation matrix + angular velocity) so a
    // spinning / tumbling body resumes its exact pose. checkpoints written before these datasets
    // existed keep the config values (identity orientation, prescribed omega).
    let get_opt = |name: &str| -> Option<Vec<f64>> {
        bodies_g
            .find_dataset(name)?
            .data
            .as_f64()
            .map(|d| d.to_vec())
    };
    // a bonded assembly's bonds and contacts: the file and the run carry an assembly together
    match (
        bodies_g.find_group("fragments"),
        im.fragment_physics.as_mut(),
    ) {
        (Some(g), Some(physics)) => restore_fragments(g, physics)?,
        (None, Some(_)) => {
            return Err(IoError::Backend(
                "the checkpoint records no bonded-assembly state; this run configures a bonded \
                 assembly, whose bonds and contacts would restart from their formation"
                    .into(),
            ));
        }
        (Some(_), None) => {
            return Err(IoError::Backend(
                "the checkpoint records a bonded assembly; this run configures none".into(),
            ));
        }
        (None, None) => {}
    }
    if let (Some(orient), Some(omega)) = (get_opt("orientation"), get_opt("omega")) {
        for b in 0..nb {
            let body = im.bodies.get_mut(b);
            for i in 0..3 {
                for j in 0..3 {
                    body.orientation[i][j] = orient[b * 9 + i * 3 + j];
                }
            }
            for k in 0..3 {
                body.omega[k] = omega[b * 3 + k];
            }
        }
    }
    Ok(())
}
