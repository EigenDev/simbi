// =============================================================================
// bodies.rs
//
// construct bodies and their surface geometry in configuration order.
//
// usage:
//  let bodies = build_bodies_and_horizon::<D>(cfg);
// =============================================================================

pub(super) mod admission;
pub(super) mod samples;

use symbi_algebra::Tensor;
use symbi_ib::{Body, BodyCollection};

use crate::config::{BinaryCfg, BodyParams, BondedAssemblyParams, Config};

/// parse each body's optional shape wire into an `SdfExpr`, parallel to `build_bodies`. `None` =
/// the analytic sphere. `get_shape_json` admits only a wire the shape parser accepts, so every
/// stored wire parses here.
fn build_body_shapes(params: &[BodyParams]) -> Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>> {
    params
        .iter()
        .map(|b| {
            b.shape_json.as_ref().map(|j| {
                symbi_ib::sdf::SdfExpr::<f64, 3>::from_json(j).unwrap_or_else(|e| {
                    panic!("immersed body shape admitted at configuration fails to parse: {e}")
                })
            })
        })
        .collect()
}

/// build a typed `BodyCollection<f64, D>` from the parsed params. an accretion
/// body becomes a black-hole sink (gravity + accretion onto the body);
/// otherwise it is a fixed-potential gravitating mass. the `two_way_coupling`
/// feedback flag is carried from config.
fn build_bodies<const D: usize>(
    params: &[BodyParams],
    binary: Option<&BinaryCfg>,
) -> BodyCollection<f64, D> {
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let mut coll = BodyCollection::new();
    for (idx, b) in params.iter().enumerate() {
        // the body position and velocity are cartesian components on every grid: the
        // immersed-body kernels map the cell centroid to cartesian and take |x_cart - position|.
        // a 3D spherical or cylindrical run gives (x, y, z); the 2D spherical (r, theta) and
        // cylindrical (R, z) planes are the meridional x-z plane and give (x, z); the cylindrical
        // (R, phi) plane gives (x, y). a centered accretor is the origin on every chart.
        let pos = Tensor::new(std::array::from_fn(|ax| {
            b.position.get(ax).copied().unwrap_or(0.0)
        }));
        let vel = Tensor::new(std::array::from_fn(|ax| {
            b.velocity.get(ax).copied().unwrap_or(0.0)
        }));
        let body = if b.capability & ACCRETION != 0 {
            let bh = Body::black_hole(
                idx,
                pos,
                vel,
                b.mass,
                b.radius,
                b.softening,
                b.sink_rate,
                // sink_delta: the sunset dittmann torque-free dial. the baked
                // uniform-scaling drain ignores it; the backend field lingers
                // only as the body_{idx}_delta expression scalar (defaults 1.0).
                1.0,
                b.accretion_radius,
            );
            // the declared surface stack selects the penalization kernel: a
            // torque-free xi or a porosity dial
            // switches off the pure drain. they are mutually exclusive
            // (the python config rejects declaring both).
            match (b.torque_free_xi, b.porosity) {
                (Some(xi), _) => bh.with_surface(symbi_ib::SurfaceSpec::TorqueFree { xi }),
                (None, Some(porosity)) => bh.with_surface(symbi_ib::SurfaceSpec::Porous {
                    porosity,
                    k_eta_n: b.k_eta_n,
                    k_eta_t: b.k_eta_t,
                }),
                (None, None) => bh,
            }
        } else if b.capability & RIGID != 0 {
            // a rigid wall: the drain-off porous surface. porosity 0 seals the drain
            // channel (no mass removed); the normal channel (k_eta_n) enforces
            // no-penetration and the tangential channel (k_eta_t, zero for free slip)
            // enforces no-slip, both relaxing the gas velocity toward the body.
            {
                let mut body =
                    Body::rigid_sphere(idx, pos, vel, b.mass, b.radius, b.inertia, b.no_slip)
                        .with_surface(symbi_ib::SurfaceSpec::Porous {
                            porosity: 0.0,
                            k_eta_n: b.k_eta_n,
                            k_eta_t: b.k_eta_t,
                        })
                        .with_spin_about(b.omega, Tensor::new(b.spin_axis));
                // anisotropic principal moments override the isotropic default when specified
                // (all-zero sentinel = unspecified).
                if b.inertia_principal.iter().any(|&m| m > 0.0) {
                    body = body.with_inertia_principal(b.inertia_principal);
                }
                body
            }
        } else {
            Body::gravitational(idx, pos, vel, b.mass, b.radius, b.softening)
        };
        // the softening family, applied after the capability branch so neither arm can miss it.
        // an accreting body and a bare gravitating one both carry a softening length, and both
        // need to say which field that length describes.
        let body = body.with_softening_kind(if b.softening_kind > 0.5 {
            symbi_ib::SofteningKind::Compact
        } else {
            symbi_ib::SofteningKind::Plummer
        });
        // the magnetic coupling, applied on top of the surface stack: the force-selective slip when
        // the wire carries the `magnetic.slip` group, the Ohmic sink for a positive resistivity, and
        // transparency otherwise (a no-op on B for a hydro body). `validate_magnetic_slip_bodies`
        // has already refused a body declaring both.
        let body = match (b.magnetic_slip, b.magnetic_resistivity) {
            (Some(slip), _) => body.with_magnetic(symbi_ib::MagneticSpec::Slip {
                diffusivity_ratio: slip.diffusivity_ratio,
                shell_width: slip.shell_width,
                slip_length_ratio: slip.slip_length_ratio,
                field_regularization: slip.field_regularization,
                placement: slip.placement,
            }),
            (None, Some(eta)) if eta > 0.0 => {
                body.with_magnetic(symbi_ib::MagneticSpec::Resistive { eta })
            }
            _ => body,
        };
        coll = coll.add(body.with_two_way_coupling(b.two_way_coupling));
    }
    // attach the prescribed binary orbit so `apply_body_deltas` advances the two components on their
    // Keplerian orbit each step (the components were built at the Keplerian ICs in parse_binary_components).
    if let Some(bin) = binary {
        // `as_binary` flips the orbital-advance capability `advance_binary` gates on; `with_binary_params`
        // supplies the orbit. both are required (the flag and the params are separate).
        coll = coll
            .as_binary()
            .with_frame(bin.frame)
            .with_binary_params(symbi_ib::BinaryParams::new(
                bin.total_mass,
                bin.semi_major,
                bin.eccentricity,
                bin.mass_ratio,
            ));
    }
    coll
}

/// build the immersed bodies and, for a cartesian kerr-schild excision run, auto-append the GR
/// excision horizon as a first-class diagnostic body. the horizon is not a user-placed body — it is
/// the excision surface itself — so it is synthesized from the spacetime config: the shell-flux
/// accretion ledger is measured through a coordinate sphere at `diagnostic_radius = 1.5 r_+ = 3 M`
/// (outside the horizon, where the flux is well-posed and, with the covariant energy, radius-
/// invariant at steady state). cartesian GR always uses the kerr-schild chart (schwarzschild is
/// spherical), so `spacetime != minkowski && coord == cartesian && r_exc > 0` selects it.
/// append the bonded-assembly fragments beyond the source prefix and build
/// the pair-physics carrier. every fragment is a sealed rigid sphere (the
/// drain-off porous wall); bond indices shift by the source-body count. the
/// caller pushes the returned physics through `attach_fragment_physics` and
/// keeps `shapes` parallel to the collection (fragments are analytic spheres).
pub(super) fn append_fragments<const D: usize>(
    coll: BodyCollection<f64, D>,
    shapes: &mut Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>>,
    asm: &BondedAssemblyParams,
) -> (BodyCollection<f64, D>, symbi_ib::FragmentPhysics) {
    let base = coll.len();
    let mut coll = coll;
    for k in 0..asm.positions.len() {
        let pos = Tensor::new(std::array::from_fn(|ax| {
            asm.positions[k].get(ax).copied().unwrap_or(0.0)
        }));
        let vel = Tensor::new(std::array::from_fn(|ax| {
            asm.velocities[k].get(ax).copied().unwrap_or(0.0)
        }));
        let body = Body::rigid_sphere(
            base + k,
            pos,
            vel,
            asm.masses[k],
            asm.radii[k],
            asm.inertias[k],
            true,
        )
        .with_surface(symbi_ib::SurfaceSpec::Porous {
            porosity: 0.0,
            k_eta_n: asm.k_eta_n,
            k_eta_t: asm.k_eta_t,
        })
        .with_two_way_coupling(asm.mobile[k]);
        coll = coll.add_fragment(body);
        shapes.push(None);
    }
    let bonds = asm
        .bonds
        .iter()
        .map(|&(i, j)| {
            symbi_ib::Bond::form(
                base + i,
                base + j,
                coll.get(base + i),
                coll.get(base + j),
                asm.bond_material,
            )
        })
        .collect();
    let physics = symbi_ib::FragmentPhysics {
        bonds,
        contacts: asm.contact.map(symbi_ib::Contacts::new),
        gravity: asm.gravity,
    };
    (coll, physics)
}

/// whether a run carries the horizon body, whose ledger books the accretion through the shell
/// around the excised core: an excised curved spacetime on the cartesian chart
pub(super) fn builds_horizon_body(cfg: &Config) -> bool {
    cfg.spacetime != "minkowski" && cfg.coord_system == "cartesian" && cfg.excision_radius > 0.0
}

/// the radius of the horizon ledger's diagnostic shell: 1.5 r_+ of the schwarzschild hole, outside
/// the horizon and the excised core
fn horizon_diagnostic_radius(cfg: &Config) -> f64 {
    3.0 * cfg.schwarzschild_mass
}

/// whether the run books a horizon ledger: the run asks for it (`horizon_ledger`) on an excised
/// cartesian kerr-schild box, and the horizon body that books it is the run's only body there
fn carries_horizon_ledger(cfg: &Config) -> bool {
    builds_horizon_body(cfg) && cfg.horizon_ledger
}

/// whether the run carries an immersed body: a declared one, or the horizon body of a ledger
pub(super) fn carries_bodies(cfg: &Config) -> bool {
    !cfg.bodies.is_empty() || carries_horizon_ledger(cfg)
}

/// the shapes parallel to `build_bodies_and_horizon`: each user body's shape, then the horizon's
/// analytic sphere when the run carries it
pub(super) fn build_body_shapes_and_horizon(cfg: &Config) -> Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>> {
    let mut shapes = build_body_shapes(&cfg.bodies);
    if carries_horizon_ledger(cfg) {
        shapes.push(None);
    }
    shapes
}

pub(super) fn build_bodies_and_horizon<const D: usize>(cfg: &Config) -> BodyCollection<f64, D> {
    let mut coll = build_bodies::<D>(&cfg.bodies, cfg.binary.as_ref());
    if carries_horizon_ledger(cfg) {
        let diagnostic_radius = horizon_diagnostic_radius(cfg);
        let idx = coll.len();
        coll = coll.add(symbi_ib::Body::horizon(
            idx,
            cfg.excision_radius,
            diagnostic_radius,
        ));
    }
    coll
}

#[cfg(test)]
mod diagnostics_tests;
#[cfg(test)]
mod magnetic_slip_boundary_tests;
