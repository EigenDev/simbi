// =============================================================================
// emission.rs
//
// emit photons from the fluid state.
//
// usage:
//   cargo check -p symbi-afterglow
// =============================================================================

use super::{
    CellState, Energy, HydroFields, Mesh, PI, PhotonEvent, QuantScales, Rng, SimConditions,
    beam_direction, cell_state, delta_doppler, radial_shell_edges, sample_emission_frequency,
};

/// emit `n_packets` equal-weight packets from one cell at lab-frame `position` [cm] whose fluid
/// moves along the unit direction `vhat` with speed `cell.beta`: each isotropic in the fluid
/// frame, aberrated about the velocity direction (not the radius — this is what captures lateral
/// spreading), with a comoving frequency drawn from the cell's broken-power-law spectrum. shared
/// by the radial mesh / spherical generators (vhat = rhat) and the cell path (vhat = velocity dir).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_packets(
    out: &mut Vec<PhotonEvent>,
    rng: &mut Rng,
    cell: &CellState,
    p: f64,
    t_emission: f64,
    position: [f64; 3],
    vhat: [f64; 3],
    packet_weight: f64,
    n_packets: u64,
    max_events: u64,
    cell_id: u32,
) {
    // sample comoving frequencies over the same band the packet energy was integrated over,
    // so the equal-weight packets tile exactly the band-integrated emitted energy.
    let (nu_lo, nu_hi) = cell.band();
    let beta_vec = [
        cell.beta * vhat[0],
        cell.beta * vhat[1],
        cell.beta * vhat[2],
    ];

    for _ in 0..n_packets {
        if out.len() as u64 >= max_events {
            break;
        }
        // isotropic emission direction in the fluid frame, aberrated about the velocity to the lab.
        let phi_prime = 2.0 * PI * rng.uniform();
        let mu_prime = 2.0 * rng.uniform() - 1.0;
        let sin_t = (1.0 - mu_prime * mu_prime).max(0.0).sqrt();
        let nprime = [sin_t * phi_prime.cos(), sin_t * phi_prime.sin(), mu_prime];
        let dir = beam_direction(vhat, nprime, cell.beta);
        let nu_emit = sample_emission_frequency(p, nu_lo, nu_hi, cell.nu_c, cell.nu_m, rng);

        out.push(PhotonEvent {
            t_emission,
            x: position[0],
            y: position[1],
            z: position[2],
            nu_emit,
            energy_weight: packet_weight,
            px: dir[0],
            py: dir[1],
            pz: dir[2],
            stokes_i: 1.0,
            stokes_q: 0.0,
            stokes_u: 0.0,
            stokes_v: 0.0,
            doppler_factor: delta_doppler(cell.w, beta_vec, dir),
            beta_vec,
            optical_depth: 0.0,
            cell_id,
            absorbed: false,
            n_scatter: 0,
        });
    }
}

/// generate relativistically-beamed synchrotron photon packets from a hydro snapshot.
///
/// each cell radiates a total synchrotron energy over the snapshot timestep; that energy is
/// split into `photons_per_cell` equal-weight packets (or `max(10, max_events / n_cells)` if
/// 0). each packet is emitted isotropically in the fluid frame, aberrated into the lab frame,
/// and assigned a comoving frequency drawn from the cell's broken-power-law spectrum. `seed`
/// makes the catalog reproducible; `max_events` caps total packets. RHD emission is
/// unpolarized (`stokes = [1,0,0,0]`); srmhd polarization is a later increment.
pub fn generate_photon_events(
    cond: &SimConditions,
    scales: &QuantScales,
    fields: &HydroFields,
    mesh: &Mesh,
    seed: u64,
    max_events: u64,
    photons_per_cell: u64,
) -> Vec<PhotonEvent> {
    let mut rng = Rng::seed(seed);
    let mut events = Vec::new();

    let x1 = mesh.x1;
    let x2 = mesh.x2;
    let x3 = mesh.x3;
    let ni = x1.len();
    let nj = x2.len();
    let nk = x3.map_or(1, |a| a.len());
    if ni == 0 || nj == 0 {
        return events;
    }

    let p = cond.p;
    let t_prime = cond.current_time * scales.time;
    let t_prime_s = t_prime.value();
    let dt = cond.dt * scales.time;

    // a 2d (r, theta) sim is axisymmetric — the physical 3d blast is the slice swept around the
    // jet axis. when phi is not a resolved data axis, revolve each (r, theta) cell over this many
    // azimuths to fill the ring (else everything collapses onto the phi=0 plane and the sky image
    // is a flat cross-section).
    const AXISYM_N_PHI: usize = 64;
    let resolved_phi = x3.is_some() && mesh.data_dim > 2;
    let n_azimuth = if resolved_phi { nk } else { AXISYM_N_PHI };

    let total_cells = (ni * nj * n_azimuth) as u64;
    let photons_target = if photons_per_cell > 0 {
        photons_per_cell
    } else {
        (max_events / total_cells).max(4)
    };

    for ii in 0..ni {
        if events.len() as u64 >= max_events {
            break;
        }
        let (x1l, x1r) = radial_shell_edges(x1, ii);

        for jj in 0..nj {
            let dx2 = if nj > 1 { x2[1] - x2[0] } else { 2.0 * PI };
            // mu bounds of the polar cell (mu = cos theta decreases with theta).
            let (mu_hi, mu_lo) = if nj > 1 {
                (x2[jj].cos(), (x2[jj] + dx2).cos())
            } else {
                (1.0, -1.0)
            };
            let dcos = (mu_hi - mu_lo).abs();
            let jreal = if mesh.data_dim > 1 { jj } else { 0 };

            for kk in 0..n_azimuth {
                if events.len() as u64 >= max_events {
                    break;
                }
                // resolved phi cells in 3d, else revolve the axisymmetric data: dphi =
                // 2pi / n_azimuth (summing over kk recovers 2pi).
                let (phi_lo, dx3) = if resolved_phi {
                    let a = x3.unwrap();
                    let d = if a.len() > 1 { a[1] - a[0] } else { 2.0 * PI };
                    (a[kk] - 0.5 * d, d)
                } else {
                    let d = 2.0 * PI / n_azimuth as f64;
                    (kk as f64 * d, d)
                };
                let kreal = if resolved_phi { kk } else { 0 };

                let idx = kreal * ni * nj + jreal * ni + ii;
                let cell = cell_state(cond, scales, fields, idx, p, t_prime_s);

                let dvolume = (dx3 * dcos * (1.0 / 3.0) * (x1r * x1r * x1r - x1l * x1l * x1l))
                    * scales.length.cubed();

                // total comoving energy radiated in the sampled band over the represented lab
                // interval: (band-integrated SPN98 emissivity) x dV_lab x dt_lab. the proper
                // volume is W dV_lab and the comoving interval is dt_lab / W, so the lorentz
                // factors cancel and the lab pair is exact. split into equal packet weights.
                let total_energy: Energy = cell.band_power_density(p) * dvolume * dt;
                let packet_weight = (total_energy / photons_target as f64).value();

                // each packet's position is sampled continuously within the cell (volume-weighted
                // radius, uniform mu and phi): cell-centered positions would quantize the EATS
                // arrival time t_em - r.n/c onto the angular grid, biasing any observer window
                // narrower than the lattice spacing. radial flow: velocity along the sampled rhat.
                for _ in 0..photons_target {
                    if events.len() as u64 >= max_events {
                        break;
                    }
                    let mu = mu_lo + rng.uniform() * (mu_hi - mu_lo);
                    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
                    let phi = phi_lo + rng.uniform() * dx3;
                    let u = rng.uniform();
                    let r3 = x1l * x1l * x1l + u * (x1r * x1r * x1r - x1l * x1l * x1l);
                    let r = r3.cbrt() * scales.length.value();
                    let rhat = [sin_theta * phi.cos(), sin_theta * phi.sin(), mu];
                    let position = [r * rhat[0], r * rhat[1], r * rhat[2]];
                    emit_packets(
                        &mut events,
                        &mut rng,
                        &cell,
                        p,
                        t_prime_s,
                        position,
                        rhat,
                        packet_weight,
                        1,
                        max_events,
                        idx as u32,
                    );
                }
            }
        }
    }

    events
}

/// the (n_mu, n_phi) angular tessellation that fits `max_events` over `ni` radial cells at
/// `photons_per_dir` packets per direction — sized so every radial cell emits. a fixed
/// tessellation larger than the budget would make the `max_events` cap truncate the radial
/// loop, silently dropping the outer shells (where the shock lives). packet positions are
/// jittered uniformly within each (mu, phi) cell, so a coarse tessellation still covers the
/// full sphere without bias.
pub fn spherical_tessellation_for_budget(
    ni: usize,
    photons_per_dir: u64,
    max_events: u64,
) -> (u64, u64) {
    let ni = ni.max(1) as u64;
    let ppd = photons_per_dir.max(1);
    let per_cell = (max_events / (ni * ppd)).max(8);
    let n_mu = ((per_cell as f64 / 2.0).sqrt().floor() as u64).max(2);
    let n_phi = (per_cell / n_mu).max(2);
    (n_mu, n_phi)
}

/// generate photon packets from a 1D radial profile over a synthesized equal-solid-angle
/// sphere — the right tool for imaging a spherically-symmetric (e.g., Blandford-McKee) blast,
/// where the emission sphere must be tessellated independently of the (degenerate) hydro
/// angular mesh. directions are sampled as `mu = cos(theta)` uniform on `[cos(theta_max), 1]`
/// (so every direction cell has equal solid angle) crossed with uniform `phi`; the radial
/// profile (`fields` indexed by the radial cell, length `x1.len()`) is read at each direction.
///
/// `theta_max` is the half-opening angle `[rad]` (use pi for a full sphere); `n_mu` x `n_phi` is
/// the angular resolution; `photons_per_dir` packets are emitted per (radius, direction) patch.
#[allow(clippy::too_many_arguments)]
pub fn generate_photon_events_spherical(
    cond: &SimConditions,
    scales: &QuantScales,
    fields: &HydroFields,
    x1: &[f64],
    seed: u64,
    theta_max: f64,
    n_mu: u64,
    n_phi: u64,
    photons_per_dir: u64,
    max_events: u64,
) -> Vec<PhotonEvent> {
    let mut rng = Rng::seed(seed);
    let mut events = Vec::new();
    let ni = x1.len();
    if ni == 0 || n_mu == 0 || n_phi == 0 {
        return events;
    }

    let p = cond.p;
    let t_prime = cond.current_time * scales.time;
    let t_prime_s = t_prime.value();
    let dt = cond.dt * scales.time;

    // equal-solid-angle direction grid: mu = cos(theta) uniform on [cos(theta_max), 1].
    let mu_lo = theta_max.cos();
    let dmu = (1.0 - mu_lo) / n_mu as f64;
    let dphi = 2.0 * PI / n_phi as f64;

    for ii in 0..ni {
        if events.len() as u64 >= max_events {
            break;
        }
        let (x1l, x1r) = radial_shell_edges(x1, ii);

        let cell = cell_state(cond, scales, fields, ii, p, t_prime_s);

        // patch volume = (radial shell) x (solid angle dmu*dphi); same energy in every direction
        // because the profile is radial, so the packet weight is computed once per radius. the
        // energy is the band-integrated SPN98 emissivity x dV_lab x dt_lab (proper volume W dV
        // and comoving interval dt/W cancel), the same normalization the deposit integrates.
        let dvolume = ((1.0 / 3.0) * (x1r * x1r * x1r - x1l * x1l * x1l) * dmu * dphi)
            * scales.length.cubed();
        let total_energy: Energy = cell.band_power_density(p) * dvolume * dt;
        let packet_weight = (total_energy / photons_per_dir as f64).value();

        for km in 0..n_mu {
            if events.len() as u64 >= max_events {
                break;
            }
            for kp in 0..n_phi {
                if events.len() as u64 >= max_events {
                    break;
                }
                // every packet's position is sampled continuously within its (r, mu, phi) cell —
                // volume-weighted in radius, uniform in mu (solid angle) and phi. cell-centered
                // positions would quantize the EATS arrival time t_em - r mu / c onto an n_mu
                // lattice, so an observer window narrower than the lattice spacing catches either
                // a whole mu-ring or nothing: a large flux bias and a hollow image center (the
                // mu -> 1 forward material has no lattice point). continuous sampling makes every
                // arrival window catch a packet share proportional to its width, leaving only
                // shot noise.
                for _ in 0..photons_per_dir {
                    if events.len() as u64 >= max_events {
                        break;
                    }
                    let mu = mu_lo + (km as f64 + rng.uniform()) * dmu;
                    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
                    let phi = (kp as f64 + rng.uniform()) * dphi;
                    let u = rng.uniform();
                    let r3 = x1l * x1l * x1l + u * (x1r * x1r * x1r - x1l * x1l * x1l);
                    let r = r3.cbrt() * scales.length.value();
                    let rhat = [sin_theta * phi.cos(), sin_theta * phi.sin(), mu];
                    let position = [r * rhat[0], r * rhat[1], r * rhat[2]];
                    emit_packets(
                        &mut events,
                        &mut rng,
                        &cell,
                        p,
                        t_prime_s,
                        position,
                        rhat,
                        packet_weight,
                        1,
                        max_events,
                        ii as u32,
                    );
                }
            }
        }
    }

    events
}
