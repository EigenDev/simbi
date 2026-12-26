// =============================================================================
// transfer.rs
//
// the monte-carlo photon-transfer path:
//   - `generate_photon_events` samples relativistically-beamed synchrotron photon
//     packets from a hydro snapshot. each packet's comoving frequency is drawn from
//     the cell's broken-power-law synchrotron spectrum, and it carries an equal share
//     of the cell's emitted energy. (this is the proper energy/frequency model:
//     storing a single `energy` and misusing energy/h as a frequency would prevent the
//     monte-carlo spectrum from reproducing the analytic one; separate fields do.)
//   - `monte_carlo_radiative_transfer` propagates packets through the medium with
//     synchrotron self-absorption, thomson scattering, and optional pair production.
//
// cell physics (equipartition field, electron density, breaks, emitted energy) is
// computed with typed `Quantity` values; results are stored into raw-f64 `PhotonEvent`s.
// the one exception is the empirical SSA coefficient, whose calibrated prefactor carries
// implicit units and is therefore computed in raw f64 (documented at its site).
//
// design properties:
//   - the proper energy/frequency model above (separate nu_emit and energy_weight),
//   - seeded deterministic rng (src/rng.rs) for reproducibility,
//   - correct relativistic-aberration beaming (a direction rotation),
//   - per-photon absorption path length (0.1 * emission radius),
//   - SSA / pair-production keyed on the photon energy h*nu_emit, which sets the spectral band.
//
// usage:
//  let mut ev = generate_photon_events(&cond, &scales, &fields, &mesh, seed, 1_000_000, 0);
//  monte_carlo_radiative_transfer(&mut ev, &cond, &scales, &fields, &mesh, seed, true, false);
// =============================================================================

mod emission;
pub(crate) use emission::emit_packets;
pub use emission::{
    generate_photon_events, spherical_tessellation_for_budget, generate_photon_events_spherical,
};

use crate::constants::{H_PLANCK, M_P, PI, SIGMA_THOMSON};

use crate::event::PhotonEvent;

use crate::rng::Rng;

use crate::synchrotron::{
    band_integrated_shape, beta, critical_lorentz, delta_doppler, emissivity, gyration_frequency,
    lorentz_factor, minimum_lorentz, nu, power_integral, shock_bfield, spectral_segments,
};

use crate::units::{Energy, EnergyDensity, Length, MagneticField, NumberDensity, PowerDensity};

use crate::{HydroFields, Mesh, QuantScales, SimConditions};

// the comoving emission spectrum is sampled over this many decades on each side of the
// outer/inner spectral break, broad enough to cover the observable bands after boosting.
const SPECTRUM_DECADES: f64 = 4.0;

// small fixed-size vector helpers (3-component lab-frame directions / positions).
#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// the lower/upper radial edges of cell `i` as geometric midpoints between neighbors (boundary
/// cells extrapolate the local ratio). works for any radial spacing — log-spaced sim meshes or
/// the quasi-linear Blandford-McKee shell alike — so the shell volume is correct either way.
#[inline]
pub(crate) fn radial_shell_edges(x1: &[f64], i: usize) -> (f64, f64) {
    let ni = x1.len();
    let lo = if i > 0 {
        (x1[i - 1] * x1[i]).sqrt()
    } else if ni > 1 {
        x1[0] * (x1[0] / x1[1]).sqrt()
    } else {
        x1[0]
    };
    let hi = if i + 1 < ni {
        (x1[i] * x1[i + 1]).sqrt()
    } else if ni > 1 {
        x1[ni - 1] * (x1[ni - 1] / x1[ni - 2]).sqrt()
    } else {
        x1[0]
    };
    (lo, hi)
}

/// draw a frequency from `nu^a` on [lo, hi] by inverse-cdf of a uniform deviate `v`.
#[inline]
fn sample_power_segment(a: f64, lo: f64, hi: f64, v: f64) -> f64 {
    if (a + 1.0).abs() < 1.0e-9 {
        lo * (hi / lo).powf(v)
    } else {
        let g = a + 1.0;
        (lo.powf(g) + v * (hi.powf(g) - lo.powf(g))).powf(1.0 / g)
    }
}

/// sample a comoving photon frequency from the broken-power-law synchrotron spectrum
/// F_nu (Sari, Piran & Narayan 1998) on [nu_lo, nu_hi]. the spectrum is three power-law
/// segments split at the breaks nu_m, nu_c; the frequency is drawn proportional to F_nu
/// (energy spectrum) by an exact piecewise inverse-cdf: choose a segment with probability
/// equal to its integrated energy, then invert the power-law cdf within it. equal-energy
/// packets drawn this way reproduce F_nu when histogrammed as `sum(weight) / d_nu`.
fn sample_emission_frequency(
    p: f64,
    nu_lo: f64,
    nu_hi: f64,
    nu_c: f64,
    nu_m: f64,
    rng: &mut Rng,
) -> f64 {
    // the segment structure is the same decomposition the band-energy integral uses
    // (synchrotron::spectral_segments), so the sampled packet frequencies and the packet
    // energy normalization describe one spectrum by construction.
    let seg = spectral_segments(p, nu_lo, nu_hi, nu_c, nu_m);

    // integrated energy per segment -> segment selection probabilities.
    let w: [f64; 3] = core::array::from_fn(|k| {
        seg.amps[k] * power_integral(seg.exps[k], seg.bounds[k], seg.bounds[k + 1])
    });
    let total = w[0] + w[1] + w[2];
    if !(total > 0.0) {
        return (nu_lo * nu_hi).sqrt();
    }

    let mut u = rng.uniform() * total;
    let mut k = 0;
    while k < 2 && u > w[k] {
        u -= w[k];
        k += 1;
    }
    sample_power_segment(seg.exps[k], seg.bounds[k], seg.bounds[k + 1], rng.uniform())
}

/// the lab-frame propagation direction of a photon emitted isotropically along `nprime`
/// (unit vector, fluid frame) by a fluid element moving along `rhat` (unit vector) with
/// speed `beta` (units of c). relativistic aberration changes the angle to `rhat` from
/// acos(mu') to acos((mu'+beta)/(1+beta mu')); the result is that rotation applied in the
/// (rhat, nprime) plane — a proper rotation yielding a unit vector. (scaling
/// `nprime` by cos(rotation) would de-normalize the direction; the rotation does not.)
fn beam_direction(rhat: [f64; 3], nprime: [f64; 3], beta: f64) -> [f64; 3] {
    let mu = dot(rhat, nprime);
    let mu_beam = (mu + beta) / (1.0 + beta * mu);
    // the component of nprime perpendicular to rhat, normalized (the in-plane tangent).
    let perp = [
        nprime[0] - mu * rhat[0],
        nprime[1] - mu * rhat[1],
        nprime[2] - mu * rhat[2],
    ];
    let sin_a = norm(perp);
    if sin_a < 1.0e-12 {
        // emission along the boost axis: aberration leaves it along rhat.
        return rhat;
    }
    let that = [perp[0] / sin_a, perp[1] / sin_a, perp[2] / sin_a];
    let sin_beam = (1.0 - mu_beam * mu_beam).max(0.0).sqrt();
    [
        mu_beam * rhat[0] + sin_beam * that[0],
        mu_beam * rhat[1] + sin_beam * that[1],
        mu_beam * rhat[2] + sin_beam * that[2],
    ]
}

/// per-cell physical state needed to weight, beam, and spectrally sample a photon packet.
pub(crate) struct CellState {
    pub(crate) bfield: MagneticField,
    pub(crate) n_e: NumberDensity,
    pub(crate) beta: f64,
    pub(crate) w: f64,
    pub(crate) nu_c: f64,
    pub(crate) nu_m: f64,
}

impl CellState {
    /// the sampled comoving band [nu_lo, nu_hi] [Hz]: SPECTRUM_DECADES decades beyond the
    /// outer/inner spectral break, broad enough to cover the observable bands after boosting.
    /// the frequency sampler and the packet energy normalization both use this band, so the
    /// equal-weight packets sum to exactly the band-integrated emitted energy.
    pub(crate) fn band(&self) -> (f64, f64) {
        let lo_break = self.nu_c.min(self.nu_m);
        // an effectively-uncooled cell (emitter time -> 0 gives gamma_c -> inf) has no finite
        // cooling break; the ~nu^{-(p-1)/2} segment then diverges with the band top, so cap
        // the upper break a fixed 2x SPECTRUM_DECADES above the lower one.
        let hi_break = self
            .nu_c
            .max(self.nu_m)
            .min(lo_break * 10.0_f64.powf(2.0 * SPECTRUM_DECADES));
        (
            lo_break * 10.0_f64.powf(-SPECTRUM_DECADES),
            hi_break * 10.0_f64.powf(SPECTRUM_DECADES),
        )
    }

    /// the comoving synchrotron power density radiated in the sampled band [erg/(s cm^3)]:
    /// `emissivity x int spectral_shape dnu` — the same per-Hz emissivity the deterministic
    /// deposit integrates, so the monte-carlo catalog and the deposit share one normalization.
    /// (a bolometric (4/3) sigma_T c gamma^2 u_B budget is not equivalent: for p < 3 the
    /// gamma^2 average is dominated by the tail up to gamma_c and a gamma_min^2 truncation
    /// underestimates the radiated power by (p-1)/(3-p) (gamma_c/gamma_min)^{3-p}.)
    pub(crate) fn band_power_density(&self, p: f64) -> PowerDensity {
        let (nu_lo, nu_hi) = self.band();
        emissivity(self.bfield, self.n_e, p)
            * band_integrated_shape(p, nu_lo, nu_hi, self.nu_c, self.nu_m)
    }

    /// build from physical cgs quantities: proper mass density `rho` [g/cm^3], pressure `pre`
    /// [erg/cm^3], speed `beta` (units of c), adiabatic index, microphysics, and the emitter-frame
    /// time `t_emitter_s` [s] (sets the cooling break). this is the geometry-agnostic entry shared
    /// by the radial mesh path and the coordinate-agnostic cell path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_physical(
        rho: f64,
        pre: f64,
        beta: f64,
        adiabatic_index: f64,
        eps_e: f64,
        eps_b: f64,
        p: f64,
        t_emitter_s: f64,
    ) -> CellState {
        let w = 1.0 / (1.0 - (beta * beta).min(1.0 - 1e-15)).sqrt();
        let rho_e = EnergyDensity::new(pre / (adiabatic_index - 1.0));
        let bfield = shock_bfield(rho_e, eps_b);
        let n_e = NumberDensity::new(rho / M_P.value());
        let nu_g = gyration_frequency(bfield);
        let gamma_min = minimum_lorentz(eps_e, rho_e, n_e, p);
        let gamma_crit = critical_lorentz(bfield, crate::units::Time::new(t_emitter_s));
        CellState {
            bfield,
            n_e,
            beta,
            w,
            nu_c: nu(gamma_crit, nu_g).value(),
            nu_m: nu(gamma_min, nu_g).value(),
        }
    }
}

/// compute the cell state for the radial mesh path: `gamma_beta` is the four-velocity magnitude;
/// `t_prime_s` is the lab snapshot time (the emitter-frame time is t_prime_s / W).
pub(crate) fn cell_state(
    cond: &SimConditions,
    scales: &QuantScales,
    fields: &HydroFields,
    idx: usize,
    p: f64,
    t_prime_s: f64,
) -> CellState {
    let gb = fields.gamma_beta[idx];
    let w = lorentz_factor(gb);
    let rho = (fields.rho[idx] * scales.rho).value();
    let pre = (fields.pre[idx] * scales.pre).value();
    CellState::from_physical(
        rho,
        pre,
        beta(gb),
        cond.adiabatic_index,
        cond.eps_e,
        cond.eps_b,
        p,
        t_prime_s / w,
    )
}

/// synchrotron self-absorption optical depth over `path_length` (dimensionless). the SSA
/// coefficient alpha ~ n_e B (nu_g/nu)^{(p+4)/2} below the synchrotron peak; the `3.3e-10`
/// prefactor is an empirical grb-afterglow calibration that absorbs implicit units, so this
/// one product is computed in raw f64 — it sits outside the dimensional system by design.
fn ssa_optical_depth(
    photon_energy: Energy,
    n_e: NumberDensity,
    bfield: MagneticField,
    path_length: Length,
    p: f64,
) -> f64 {
    let nu_photon = photon_energy / H_PLANCK; // Frequency
    // cyclotron frequency nu_g = e B / (2 pi m_e c); reuse the synchrotron gyration scale,
    // which is (3/4 pi)(e/m_e c) B, and rescale to the (1/2 pi) cyclotron convention.
    let nu_gyro = gyration_frequency(bfield) * (2.0 / 3.0);
    let nu_ratio = (nu_gyro / nu_photon).value();
    if nu_ratio < 1.0 {
        return 0.0; // above the synchrotron peak, SSA is negligible
    }
    let alpha_ssa = 3.3e-10 * n_e.value() * bfield.value() * nu_ratio.powf((p + 4.0) / 2.0);
    alpha_ssa * path_length.value()
}

/// thomson scattering optical depth over `path_length` (dimensionless): tau = n_e sigma_T L.
/// fully typed — number density x area x length is dimensionless.
fn thomson_optical_depth(n_e: NumberDensity, path_length: Length) -> f64 {
    (n_e * SIGMA_THOMSON * path_length).value()
}

/// isotropically redirect a scattered photon and partially depolarize it.
fn scatter_photon(photon: &mut PhotonEvent, rng: &mut Rng) {
    let phi = 2.0 * PI * rng.uniform();
    let mu = 2.0 * rng.uniform() - 1.0;
    let sin_t = (1.0 - mu * mu).max(0.0).sqrt();
    photon.px = sin_t * phi.cos();
    photon.py = sin_t * phi.sin();
    photon.pz = mu;
    // each scatter reduces linear/circular polarization by a factor 1/e.
    let depol = (-1.0_f64).exp();
    photon.stokes_q *= depol;
    photon.stokes_u *= depol;
    photon.stokes_v *= depol;
    photon.n_scatter += 1;
}

/// propagate `events` through the medium, filling `optical_depth` and updating `absorbed` /
/// `n_scatter` in place. processes: synchrotron self-absorption + thomson scattering (an
/// absorbed photon may instead scatter and survive), and optional gamma-gamma pair production
/// above the ~0.5 MeV threshold. self-absorption and pair production are keyed on the photon
/// energy h*nu_emit (not the packet weight). `seed` makes the transfer reproducible.
pub fn monte_carlo_radiative_transfer(
    events: &mut [PhotonEvent],
    cond: &SimConditions,
    scales: &QuantScales,
    fields: &HydroFields,
    _mesh: &Mesh,
    seed: u64,
    include_scattering: bool,
    include_pair_production: bool,
) {
    let mut rng = Rng::seed(seed);
    let p = cond.p;
    // gamma-gamma -> e+e- threshold ~ 0.5 MeV ~ 8e-7 erg.
    const PAIR_THRESHOLD_ERG: f64 = 8.0e-7;

    for photon in events.iter_mut() {
        let idx = photon.cell_id as usize;
        let rho_e: EnergyDensity = fields.pre[idx] * scales.pre / (cond.adiabatic_index - 1.0);
        let bfield = shock_bfield(rho_e, cond.eps_b);
        let n_e: NumberDensity = fields.rho[idx] * scales.rho / M_P;
        let photon_energy = Energy::new(H_PLANCK.value() * photon.nu_emit);

        // path length ~ 10% of the photon's emission radius (per-photon).
        let path_length = Length::new(0.1 * photon.radius());

        let tau_ssa = ssa_optical_depth(photon_energy, n_e, bfield, path_length, p);
        let tau_thomson = thomson_optical_depth(n_e, path_length);
        let tau_total = tau_ssa + tau_thomson;
        photon.optical_depth = tau_total;

        // monte-carlo absorption test against the survival probability exp(-tau).
        if rng.uniform() > (-tau_total).exp() {
            photon.absorbed = true;
            // an "absorbed" photon may instead have scattered (and thus survive).
            if include_scattering && tau_thomson > 0.0 {
                let scatter_prob = tau_thomson / tau_total;
                if rng.uniform() < scatter_prob {
                    scatter_photon(photon, &mut rng);
                    photon.absorbed = false;
                }
            }
        }

        if include_pair_production && photon_energy.value() > PAIR_THRESHOLD_ERG {
            // simplified: destroy photons above the pair-production threshold. a full treatment
            // would integrate the gamma-gamma opacity against the ambient photon field.
            photon.absorbed = true;
        }
    }
}

#[cfg(test)]
mod tests;
