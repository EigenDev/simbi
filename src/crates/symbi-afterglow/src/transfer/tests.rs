// =============================================================================
// tests.rs
//
// radiation transfer checks.
//
// usage:
//   cargo test -p symbi-afterglow --lib tests::
// =============================================================================

use super::*;
use crate::constants::C_LIGHT;
use crate::synchrotron::powerlaw_flux;
use crate::units::{
    EnergyDensity, Frequency, Length, MassDensity, SpectralPower, Time, Velocity,
};

fn conditions() -> SimConditions {
    SimConditions {
        dt: 1.0,
        theta_obs: 0.0,
        adiabatic_index: 4.0 / 3.0,
        current_time: 1.0e6,
        p: 2.5,
        redshift: 0.0,
        eps_e: 0.1,
        eps_b: 0.01,
        d_l: Length::new(1.0e26),
        nus: vec![],
    }
}
fn scales() -> QuantScales {
    QuantScales {
        time: Time::new(1.0),
        pre: EnergyDensity::new(1.0),
        rho: MassDensity::new(1.0),
        velocity: Velocity::new(1.0),
        length: Length::new(1.0),
    }
}

struct Snap {
    x1: Vec<f64>,
    x2: Vec<f64>,
    rho: Vec<f64>,
    gb: Vec<f64>,
    pre: Vec<f64>,
}
fn snapshot() -> Snap {
    let ni = 6;
    let nj = 4;
    let x1: Vec<f64> = (0..ni)
        .map(|i| 1.0e16 * 10.0_f64.powf(i as f64 / (ni as f64 - 1.0)))
        .collect();
    let x2: Vec<f64> = (0..nj).map(|j| 0.2 + 0.4 * j as f64).collect();
    Snap {
        x1,
        x2,
        rho: vec![1.0e-24; ni],
        gb: vec![10.0; ni],
        pre: vec![1.0e-6; ni],
    }
}

// the frequency sampler reproduces the analytic broken power law: histogramming many
// equal-weight draws as count/d_nu recovers the canonical Sari slopes in every segment.
// this is the "is the monte-carlo working" test bed — the MC spectrum == the analytic one.
#[test]
fn sampled_spectrum_matches_broken_power_law() {
    let p = 2.5;
    let (nu_m, nu_c) = (1.0e10_f64, 1.0e14_f64); // slow cooling
    let nu_lo = 1.0e6_f64;
    let nu_hi = 1.0e18_f64;
    let n = 4_000_000;

    // log-spaced histogram bins; count/d_nu (linear bin width) estimates F_nu.
    let nbins = 48;
    let lg_lo = nu_lo.log10();
    let lg_hi = nu_hi.log10();
    let edges: Vec<f64> = (0..=nbins)
        .map(|i| 10.0_f64.powf(lg_lo + (lg_hi - lg_lo) * i as f64 / nbins as f64))
        .collect();
    let mut counts = vec![0.0f64; nbins];

    let mut rng = Rng::seed(2024);
    for _ in 0..n {
        let nu = sample_emission_frequency(p, nu_lo, nu_hi, nu_c, nu_m, &mut rng);
        let lg = nu.log10();
        let b = (((lg - lg_lo) / (lg_hi - lg_lo)) * nbins as f64) as usize;
        if b < nbins {
            counts[b] += 1.0;
        }
    }

    // recovered F_nu at each bin center, and the analytic shape there.
    let center = |b: usize| (edges[b] * edges[b + 1]).sqrt();
    let f_mc = |b: usize| counts[b] / (edges[b + 1] - edges[b]);
    let f_an = |nu: f64| {
        powerlaw_flux(
            SpectralPower::new(1.0),
            p,
            Frequency::new(nu),
            Frequency::new(nu_c),
            Frequency::new(nu_m),
        )
        .value()
    };

    // compare recovered vs analytic slope across each spectral segment (two interior bins
    // a decade-ish apart). the slope is regime-independent of the unknown overall scale.
    let slope = |fa: f64, fb: f64, na: f64, nb: f64| (fb / fa).ln() / (nb / na).ln();
    let probe = |nu_a: f64, nu_b: f64, expected: f64| {
        let (ba, bb) = (bin_of(&edges, nu_a), bin_of(&edges, nu_b));
        let s_mc = slope(f_mc(ba), f_mc(bb), center(ba), center(bb));
        let s_an = slope(f_an(center(ba)), f_an(center(bb)), center(ba), center(bb));
        assert!(
            (s_mc - expected).abs() < 0.08,
            "mc slope {s_mc} vs {expected} (analytic {s_an})"
        );
    };
    probe(1.0e7, 1.0e9, 1.0 / 3.0); // below nu_m
    probe(1.0e11, 1.0e13, -0.5 * (p - 1.0)); // nu_m..nu_c
    probe(1.0e15, 1.0e17, -0.5 * p); // above nu_c
}

fn bin_of(edges: &[f64], nu: f64) -> usize {
    for i in 0..edges.len() - 1 {
        if nu >= edges[i] && nu < edges[i + 1] {
            return i;
        }
    }
    edges.len() - 2
}

// beaming returns a unit vector at the aberrated angle; beta=0 leaves the direction alone.
#[test]
fn beaming_is_a_unit_rotation() {
    let rhat = [0.0, 0.0, 1.0];
    let nprime = {
        let v = [0.3, 0.4, 0.6];
        let n = norm(v);
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let same = beam_direction(rhat, nprime, 0.0);
    for k in 0..3 {
        assert!((same[k] - nprime[k]).abs() < 1e-12);
    }
    let beta = 0.8;
    let dir = beam_direction(rhat, nprime, beta);
    assert!(
        (norm(dir) - 1.0).abs() < 1e-12,
        "beamed direction must be a unit vector"
    );
    let mu = dot(rhat, nprime);
    let mu_beam = (mu + beta) / (1.0 + beta * mu);
    assert!(
        (dot(rhat, dir) - mu_beam).abs() < 1e-12,
        "aberrated angle mismatch"
    );
}

// generation is reproducible, respects the event cap, emits finite positive weights, and
// assigns each packet a positive comoving frequency.
#[test]
fn generation_is_reproducible_and_bounded() {
    let cond = conditions();
    let sc = scales();
    let s = snapshot();
    let fields = HydroFields {
        rho: &s.rho,
        gamma_beta: &s.gb,
        pre: &s.pre,
    };
    let mesh = Mesh {
        x1: &s.x1,
        x2: &s.x2,
        x3: None,
        data_dim: 1,
    };

    let a = generate_photon_events(&cond, &sc, &fields, &mesh, 1, 10_000, 5);
    let b = generate_photon_events(&cond, &sc, &fields, &mesh, 1, 10_000, 5);
    assert_eq!(a, b, "same seed -> identical catalog");
    assert!(!a.is_empty());
    assert!(
        a.iter()
            .all(|e| e.energy_weight.is_finite() && e.energy_weight > 0.0)
    );
    assert!(
        a.iter().all(|e| e.nu_emit.is_finite() && e.nu_emit > 0.0),
        "positive frequencies"
    );
    assert!(
        a.iter()
            .all(|e| (norm([e.px, e.py, e.pz]) - 1.0).abs() < 1e-9),
        "unit directions"
    );

    let capped = generate_photon_events(&cond, &sc, &fields, &mesh, 1, 7, 5);
    assert!(capped.len() as u64 <= 7, "max_events respected");
}

// transfer is reproducible and only flips photons to absorbed (or scatters them).
#[test]
fn transfer_is_reproducible() {
    let cond = conditions();
    let sc = scales();
    let s = snapshot();
    let fields = HydroFields {
        rho: &s.rho,
        gamma_beta: &s.gb,
        pre: &s.pre,
    };
    let mesh = Mesh {
        x1: &s.x1,
        x2: &s.x2,
        x3: None,
        data_dim: 1,
    };

    let base = generate_photon_events(&cond, &sc, &fields, &mesh, 1, 10_000, 5);
    let mut e1 = base.clone();
    let mut e2 = base.clone();
    monte_carlo_radiative_transfer(&mut e1, &cond, &sc, &fields, &mesh, 9, true, false);
    monte_carlo_radiative_transfer(&mut e2, &cond, &sc, &fields, &mesh, 9, true, false);
    assert_eq!(e1, e2, "same seed -> identical transfer outcome");
    assert!(
        e1.iter().all(|e| e.optical_depth >= 0.0),
        "non-negative optical depth"
    );
}

// the spherical generator synthesizes a full sphere from a 1d radial profile with
// equal-solid-angle sampling: <mu> ~ 0 and both hemispheres are populated (tying
// emission directions to the hydro mesh would leave a 1d run with no sphere at all).
#[test]
fn spherical_generation_fills_the_sphere_uniformly() {
    let cond = conditions();
    let sc = scales();
    let ni = 4;
    let x1: Vec<f64> = (0..ni)
        .map(|i| 1.0e16 * 10.0_f64.powf(i as f64 / (ni as f64 - 1.0)))
        .collect();
    let (rho, gb, pre) = (vec![1.0e-24; ni], vec![10.0; ni], vec![1.0e-6; ni]);
    let fields = HydroFields {
        rho: &rho,
        gamma_beta: &gb,
        pre: &pre,
    };

    let a =
        generate_photon_events_spherical(&cond, &sc, &fields, &x1, 5, PI, 20, 40, 2, 1_000_000);
    let b =
        generate_photon_events_spherical(&cond, &sc, &fields, &x1, 5, PI, 20, 40, 2, 1_000_000);
    assert_eq!(a, b, "same seed -> identical catalog");
    assert!(!a.is_empty());

    let mus: Vec<f64> = a.iter().map(|e| e.z / e.radius()).collect();
    let mean = mus.iter().sum::<f64>() / mus.len() as f64;
    assert!(
        mean.abs() < 0.05,
        "equal-solid-angle sampling -> <mu> ~ 0, got {mean}"
    );
    assert!(
        mus.iter().any(|&m| m > 0.5) && mus.iter().any(|&m| m < -0.5),
        "both hemispheres"
    );
}

// a budget-sized tessellation reaches the outermost radial cell: with a tessellation
// larger than the budget, the max_events cap truncates the ascending radius loop and the
// outer shells (the shock, in a blast-wave profile) silently never emit — a large flux
// bias toward the blast interior.
#[test]
fn budget_tessellation_covers_all_radii() {
    let cond = conditions();
    let sc = scales();
    let ni = 500;
    let x1: Vec<f64> = (0..ni)
        .map(|i| 1.0e17 * (1.0 + 1.0e-4 * i as f64))
        .collect();
    let (rho, gb, pre) = (vec![1.0e-24; ni], vec![2.0; ni], vec![1.0e-6; ni]);
    let fields = HydroFields {
        rho: &rho,
        gamma_beta: &gb,
        pre: &pre,
    };

    let budget = 50_000_u64;
    let (n_mu, n_phi) = spherical_tessellation_for_budget(ni, 1, budget);
    let ev = generate_photon_events_spherical(
        &cond, &sc, &fields, &x1, 3, PI, n_mu, n_phi, 1, budget,
    );
    assert!(!ev.is_empty());
    let r_max_seen = ev.iter().map(|e| e.radius()).fold(0.0_f64, f64::max);
    let (x1l_last, _) = radial_shell_edges(&x1, ni - 1);
    assert!(
        r_max_seen >= x1l_last,
        "outermost shell never emitted: max packet radius {r_max_seen} < shell edge {x1l_last}"
    );
}

// packet positions are sampled continuously within their (r, mu, phi) cells, so EATS
// arrival times t_obs = t_em - r.n/c fill their span continuously.
// cell-centered positions quantize the arrivals into n_mu discrete rings ~span/n_mu
// apart; an observer window narrower than that spacing then catches either one full ring or
// nothing — a 200x flux bias and a hollow image. the gate: windows much narrower than the
// old lattice spacing must each catch a packet share proportional to their width.
#[test]
fn spherical_arrival_times_are_continuous() {
    let cond = conditions();
    let sc = scales();
    let ni = 8;
    let x1: Vec<f64> = (0..ni).map(|i| 1.0e17 * (1.0 + 0.001 * i as f64)).collect();
    let (rho, gb, pre) = (vec![1.0e-24; ni], vec![10.0; ni], vec![1.0e-6; ni]);
    let fields = HydroFields {
        rho: &rho,
        gamma_beta: &gb,
        pre: &pre,
    };

    let n_mu = 16;
    let ev = generate_photon_events_spherical(
        &cond, &sc, &fields, &x1, 11, PI, n_mu, 32, 8, 1_000_000,
    );
    assert!(!ev.is_empty());

    // observer along +z: arrival = t_em - z/c; the span is set by the sphere diameter.
    let c = C_LIGHT.value();
    let arrivals: Vec<f64> = ev.iter().map(|e| e.t_emission - e.z / c).collect();
    let lo = arrivals.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = arrivals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = hi - lo;
    assert!(span > 0.0);

    // 8 windows, each 1/8 of the old lattice spacing (span/n_mu), spread across the span:
    // continuous sampling puts packets in every one; lattice sampling leaves most empty.
    let w = span / (n_mu as f64 * 8.0);
    for k in 0..8 {
        let center = lo + span * (k as f64 + 0.5) / 8.0;
        let n_in = arrivals
            .iter()
            .filter(|&&t| (t - center).abs() <= 0.5 * w)
            .count();
        assert!(
            n_in > 0,
            "window {k} at {center} (width {w}) caught no packets: arrivals are latticed"
        );
    }

    // the packet radii fill the shells continuously.
    let radii: Vec<f64> = ev.iter().map(|e| e.radius()).collect();
    let distinct = {
        let mut r = radii.clone();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        r.dedup_by(|a, b| (*a - *b).abs() < 1.0e-3);
        r.len()
    };
    assert!(
        distinct > 4 * ni,
        "only {distinct} distinct radii for {ni} shells: radii are latticed"
    );
}

// the unification gate: the monte-carlo packet catalog and the deterministic deposit
// measure the same flux density, because both are normalized by the SPN98 per-Hz
// emissivity (packets carry the band-integrated energy, importance-sampled in frequency;
// the deposit integrates emissivity x shape directly). one wide observer-time bin over the
// full arrival span, one frequency, z = 0: F_mc / F_deposit = 1 up to shot noise. the shared
// normalization is what makes the ratio meaningful: a bolometric gamma_min^2 energy budget on
// one path against a spectral emissivity on the other puts the two ~50x apart.
#[test]
fn monte_carlo_flux_matches_deposit() {
    let cond = conditions();
    let sc = scales();
    let ni = 16;
    let x1: Vec<f64> = (0..ni).map(|i| 1.0e17 * (1.0 + 0.01 * i as f64)).collect();
    let (rho, gb, pre) = (vec![1.0e-24; ni], vec![2.0; ni], vec![1.0e-6; ni]);
    let fields = HydroFields {
        rho: &rho,
        gamma_beta: &gb,
        pre: &pre,
    };

    let nu0 = 1.0e9;
    let d_l = 1.0e26;
    let c = C_LIGHT.value();
    let day = 86_400.0;

    // one observer-time bin covering the whole shell's arrival span [t_em - r/c, t_em + r/c].
    let r_max = x1[ni - 1];
    let t_lo_s = cond.current_time - 1.05 * r_max / c;
    let t_hi_s = cond.current_time + 1.05 * r_max / c;

    // monte-carlo flux [mJy] from the packet catalog.
    let ev =
        generate_photon_events_spherical(&cond, &sc, &fields, &x1, 42, PI, 64, 64, 4, u64::MAX);
    let lc = crate::observe::compute_lightcurve_from_events(
        &ev,
        [0.0, 0.0, 1.0],
        &[nu0],
        0.0,
        d_l,
        &[t_lo_s / day, t_hi_s / day],
        3.0,
        0.2,
    );
    let f_mc = lc.fluxes[0];

    // deposit flux [mJy]: image sum / (4 pi d_L^2 dt_obs), same window and frequency.
    let n_pix = 96;
    let img = crate::deposit::compute_skymap_deposit_spherical(
        &cond,
        &sc,
        &fields,
        &x1,
        [0.0, 0.0, 1.0],
        0.5 * (t_lo_s + t_hi_s),
        0.5 * (t_hi_s - t_lo_s),
        nu0,
        0.0,
        2.0,
        n_pix,
        1.3e17,
        cond.dt,
        PI,
        64,
        128,
    );
    let f_dep = img.iter().sum::<f64>() / (4.0 * PI * d_l * d_l * (t_hi_s - t_lo_s)) * 1.0e26;

    assert!(
        f_mc > 0.0 && f_dep > 0.0,
        "both paths must see flux: mc {f_mc} dep {f_dep}"
    );
    let ratio = f_mc / f_dep;
    assert!(
        (0.8..1.25).contains(&ratio),
        "unified emissivity: F_mc / F_deposit = {ratio} (mc {f_mc} mJy, deposit {f_dep} mJy)"
    );
}

// pair production destroys photons whose energy h*nu_emit is above threshold.
#[test]
fn pair_production_absorbs_high_energy() {
    let cond = conditions();
    let sc = scales();
    let s = snapshot();
    let fields = HydroFields {
        rho: &s.rho,
        gamma_beta: &s.gb,
        pre: &s.pre,
    };
    let mesh = Mesh {
        x1: &s.x1,
        x2: &s.x2,
        x3: None,
        data_dim: 1,
    };
    // nu_emit chosen so h*nu_emit >> 8e-7 erg threshold.
    let mut ev = vec![PhotonEvent {
        t_emission: 0.0,
        x: 1.0e16,
        y: 0.0,
        z: 0.0,
        nu_emit: 1.0e21,
        energy_weight: 1.0,
        px: 1.0,
        py: 0.0,
        pz: 0.0,
        stokes_i: 1.0,
        stokes_q: 0.0,
        stokes_u: 0.0,
        stokes_v: 0.0,
        doppler_factor: 1.0,
        beta_vec: [0.0, 0.0, 0.0],
        optical_depth: 0.0,
        cell_id: 0,
        absorbed: false,
        n_scatter: 0,
    }];
    monte_carlo_radiative_transfer(&mut ev, &cond, &sc, &fields, &mesh, 3, false, true);
    assert!(
        ev[0].absorbed,
        "super-threshold photon should pair-produce away"
    );
}
