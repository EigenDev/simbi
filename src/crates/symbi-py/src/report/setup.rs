// =============================================================================
// setup.rs
//
// summarize a configured run for the opening display.
//
// usage:
//  let rows = problem_setup_rows(cfg);
// =============================================================================

use symbi::prelude::Timestepping;

use crate::build_source_label;
use crate::config::Config;

/// the slope-limiter name for the PLM reconstruction, keyed on `plm_theta` (mirrors `plm_theta_gv`):
/// theta < 0 = van Leer; theta == 1 = minmod; theta == 2 = MC (monotonized central); otherwise the
/// theta-MC family with the compression value shown.
fn limiter_label(theta: f64) -> String {
    if theta < 0.0 {
        "van Leer".to_string()
    } else if (theta - 1.0).abs() < 1e-9 {
        "minmod".to_string()
    } else if (theta - 2.0).abs() < 1e-9 {
        "MC (monotonized central)".to_string()
    } else {
        format!("minmod-MC (theta = {theta:.2})")
    }
}

/// the narrowest physical cell width of a uniformly spaced grid, min over cells and grid axes
/// of h_a dx_a: the length an explicit diffusion step crosses. the scale factors of the
/// cylindrical and spherical charts take their extremes in the corner cells, so the corners are
/// read. a cartesian grid returns its narrowest coordinate width, the (r, phi) disk the narrower
/// of dr and its innermost arc, the (r, z) plane the narrower of dr and dz
fn narrowest_physical_width(coord_system: &str, rz_plane: bool, x_lo: &[f64], dx: &[f64], n_cells: &[usize]) -> f64 {
    let dims = dx.len();
    // the coordinate each grid axis runs along: the cylindrical (r, z) plane skips phi
    let coordinate = |axis: usize| if coord_system == "cylindrical" && dims == 2 && rz_plane && axis == 1 { 2 } else { axis };
    let mut narrowest = f64::INFINITY;
    for corner in 0..(1usize << dims) {
        let mut pos = [0.0_f64; 3];
        for axis in 0..dims {
            let cell = if (corner >> axis) & 1 == 0 { 0 } else { n_cells[axis] - 1 };
            pos[coordinate(axis)] = x_lo[axis] + (cell as f64 + 0.5) * dx[axis];
        }
        for axis in 0..dims {
            let scale = match (coord_system, coordinate(axis)) {
                ("spherical", 1) | ("cylindrical", 1) => pos[0],
                ("spherical", 2) => pos[0] * pos[1].sin(),
                _ => 1.0,
            };
            narrowest = narrowest.min(scale * dx[axis]);
        }
    }
    narrowest
}

/// the live-monitor "problem setup" sub-table rows (category, property, value).
/// the single source of truth for run identification — the parts of the run
/// summary a user actually watches: regime + eos, geometry + zone count, the
/// numerical scheme, boundaries, and the resource estimate.
pub(crate) fn problem_setup_rows(cfg: &Config) -> Vec<[String; 3]> {
    let n_zones: u64 = (0..cfg.dims).map(|ax| cfg.n_cells[ax] as u64).product();
    let res = (0..cfg.dims)
        .map(|ax| cfg.n_cells[ax].to_string())
        .collect::<Vec<_>>()
        .join(" x ");
    // the run reports time in the natural unit. for code units (label "t") the
    // suffix is dropped; otherwise the cadence + t_final read in that unit (the
    // cadence is stored in natural units; t_final in code units -> /time_unit).
    let unit = &cfg.time_unit_label;
    let custom_unit = unit != "t" && cfg.time_unit != 1.0;
    let suffix = if custom_unit {
        format!(" {unit}")
    } else {
        String::new()
    };
    let cp = if cfg.checkpoint_interval > 0.0 {
        format!("{:.4}{suffix}", cfg.checkpoint_interval)
    } else {
        "final only".to_string()
    };
    let t_final_disp = format!("{:.4}{suffix}", cfg.t_final / cfg.time_unit);
    // physical domain extent per axis: [x_lo, x_lo + dx*n].
    let domain = (0..cfg.dims)
        .map(|ax| {
            let hi = cfg.x_lo[ax] + cfg.dx[ax] * cfg.n_cells[ax] as f64;
            format!("[{:.3}, {:.3}]", cfg.x_lo[ax], hi)
        })
        .collect::<Vec<_>>()
        .join(" x ");
    // build the panel section by section (the display renders each `[section, ..]` group under a
    // divider header). order = the section order shown. keep each section's rows contiguous.
    let mut rows: Vec<[String; 3]> = Vec::new();
    let mut push = |sec: &str, prop: &str, val: String| rows.push([sec.into(), prop.into(), val]);

    // physics: the regime, EOS, and whatever physics the run actually engages (present-only).
    push("Physics", "regime", cfg.regime.clone());
    push("Physics", "eos", eos_label(cfg));
    if !cfg.bodies.is_empty() {
        push("Physics", "immersed bodies", cfg.bodies.len().to_string());
    }
    // the operator support of every sink on a refined staggered grid, in finest cells: the
    // accretion sphere, the drain mask and the slip shell to their f64 support, and the stencil
    // reach. the finest level contains it, so the margin from the sink to the innermost region's
    // boundary is the number to read when a run is refused.
    if cfg.refinement_enabled && cfg.regime.contains("mhd") {
        if let Some(inner) = cfg.refinement_regions.last() {
            let levels = cfg.refinement_regions.len() as i32;
            let dx_fine = cfg.dx[0] / 2f64.powi(levels);
            let widths = symbi_ib::sdf::mask_support_widths();
            for (idx, b) in cfg.bodies.iter().enumerate() {
                if b.capability & 2 == 0 {
                    continue;
                }
                let r = b.accretion_radius;
                let drain = r + widths * dx_fine;
                let slip = b.magnetic_slip.map_or(r, |m| r + m.placement * m.shell_width + widths * m.shell_width);
                let support = drain.max(slip) + 3.0 * dx_fine;
                let margin = (0..cfg.dims)
                    .map(|ax| {
                        let (lo, hi) = (inner[2 * ax], inner[2 * ax + 1]);
                        let p = b.position.get(ax).copied().unwrap_or(0.0);
                        (p - lo).min(hi - p)
                    })
                    .fold(f64::INFINITY, f64::min);
                push(
                    "Physics",
                    &format!("sink {idx} support"),
                    format!(
                        "{:.1} fine cells of {:.1} to the innermost boundary",
                        support / dx_fine,
                        margin / dx_fine
                    ),
                );
            }
        }
    }
    if !cfg.source_jsons.is_empty() {
        push("Physics", "source term", "active".into());
    }
    if cfg.motion_json.is_some() {
        push("Physics", "mesh motion", "active".into());
    }
    let n_bc = cfg.driven_exprs.len() + cfg.gradient_bcs.len();
    if n_bc > 0 {
        push("Physics", "driven/gradient BCs", n_bc.to_string());
    }

    // geometry
    push("Geometry", "coords", cfg.coord_system.clone());
    push("Geometry", "dimensions", format!("{}D", cfg.dims));
    push(
        "Geometry",
        "resolution",
        format!("{res}  ({n_zones} zones)"),
    );
    push("Geometry", "domain", domain);
    push("Geometry", "boundaries", boundary_label(cfg));

    // numerics: the discretization + solver knobs.
    push("Numerics", "solver", cfg.solver_name.clone());
    push(
        "Numerics",
        "reconstruction",
        cfg.reconstruction_name.clone(),
    );
    if cfg.reconstruction_name == "plm" {
        push("Numerics", "limiter", limiter_label(cfg.plm_theta));
    }
    if cfg.eos_name != "ideal" {
        push("Numerics", "eos", cfg.eos_name.clone());
    }
    if cfg.ppm_flatten_full > cfg.ppm_flatten_onset && cfg.ppm_flatten_full > 0.0 {
        push(
            "Numerics",
            "ppm flatten",
            format!(
                "{:.3} -> {:.3}",
                cfg.ppm_flatten_onset, cfg.ppm_flatten_full
            ),
        );
    }
    push(
        "Numerics",
        "timestepping",
        timestepping_label(cfg.timestepping),
    );
    push("Numerics", "cfl", format!("{:.3}", cfg.cfl));
    if cfg.n_gpus > 1 {
        push("Numerics", "gpus", cfg.n_gpus.to_string());
    }

    // scales: characteristic numbers the physics sets (present-only). timescales
    // are quoted at a unit fiducial radius r = 1 (code units); Omega_k = sqrt(GM/r^3)
    // uses the central body's mass. shown only when the run engages viscosity — the
    // viscous dt cap in particular explains a step pinned far below the advective CFL.
    if cfg.viscosity > 0.0 || cfg.alpha > 0.0 {
        let pi = std::f64::consts::PI;
        let rz_plane = cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
        let min_dx = narrowest_physical_width(&cfg.coord_system, rz_plane, &cfg.x_lo[..cfg.dims], &cfg.dx[..cfg.dims], &cfg.n_cells[..cfg.dims]);
        // central mass + center: body 0 when present, else GM = 1 about the origin.
        let gm = cfg.bodies.first().map(|b| b.mass).unwrap_or(1.0);
        let center = cfg
            .bodies
            .first()
            .map(|b| b.position.clone())
            .unwrap_or_else(|| vec![0.0; cfg.dims]);
        let omega_k = |r: f64| (gm / (r * r * r)).sqrt();
        // outer radius: the farthest domain corner from the center in the disk plane
        // (first two axes) — where alpha's nu(r) = alpha cs^2 / Omega_k(r) is largest,
        // so it sets the viscous CFL cap (matches the substrate's nu_max).
        let plane = cfg.dims.min(2);
        let mut r_out2 = 0.0_f64;
        for corner in 0..(1usize << plane) {
            let mut d2 = 0.0;
            for a in 0..plane {
                let hi = cfg.x_lo[a] + cfg.dx[a] * cfg.n_cells[a] as f64;
                let x = if corner & (1 << a) != 0 {
                    hi
                } else {
                    cfg.x_lo[a]
                };
                let d = x - center.get(a).copied().unwrap_or(0.0);
                d2 += d * d;
            }
            r_out2 = r_out2.max(d2);
        }
        let r_out = r_out2.sqrt().max(1e-30);
        let is_alpha = cfg.alpha > 0.0;
        let nu_at = |r: f64| {
            if is_alpha {
                cfg.alpha * cfg.cs * cfg.cs / omega_k(r)
            } else {
                cfg.viscosity
            }
        };
        // the explicit parabolic CFL cap dt <= C_visc w^2 / nu_max, C_visc = 0.1
        // (the 2D/3D Navier-Stokes von-Neumann factor), w the narrowest physical cell
        // width. nu_max at the outer radius.
        let dt_cap = 0.1 * min_dx * min_dx / nu_at(r_out);
        push(
            "Scales",
            if is_alpha { "alpha" } else { "nu" },
            format!("{:.4}", if is_alpha { cfg.alpha } else { cfg.viscosity }),
        );
        push("Scales", "viscous dt cap", format!("{dt_cap:.2e}"));
        // viscous diffusion time t_nu = r^2 / nu at the fiducial radius.
        let nu1 = nu_at(1.0);
        let t_nu = 1.0 / nu1;
        if cfg.bodies.is_empty() {
            push("Scales", "viscous time @r=1", format!("{t_nu:.3}"));
        } else {
            let t_orb = 2.0 * pi / omega_k(1.0);
            push(
                "Scales",
                "viscous time @r=1",
                format!("{t_nu:.2}  ({:.1} orbits)", t_nu / t_orb),
            );
            push("Scales", "orbital time @r=1", format!("{t_orb:.3}"));
            // Reynolds = r v_kep / nu, Mach = v_kep / cs, with v_kep = Omega_k r at r=1.
            let v_kep = omega_k(1.0);
            push("Scales", "Reynolds @r=1", format!("{:.0}", v_kep / nu1));
            if cfg.cs > 0.0 {
                push("Scales", "Mach @r=1", format!("{:.1}", v_kep / cfg.cs));
            }
        }
    }

    // run: the schedule + outputs.
    push("Run", "t_final", t_final_disp);
    push("Run", "checkpoint dt", cp);
    push("Run", "backend build", build_source_label());
    push(
        "Run",
        "config sha256",
        cfg.config_sha256.chars().take(12).collect(),
    );
    if custom_unit {
        push(
            "Run",
            "time unit",
            format!("1 {unit} = {:.4} code", cfg.time_unit),
        );
    }
    push(
        "Run",
        "est. memory",
        format!("{:.3} GB", est_memory_gb(cfg)),
    );
    push("Run", "output", cfg.data_dir.clone());

    drop(push);
    // the config author's own params, grouped by their ProblemParam(group=...); appended last so the
    // core panel reads first, then each config's bespoke parameters.
    rows.extend(cfg.custom_params.iter().cloned());
    rows
}

/// equation-of-state one-liner: ideal gas carries gamma; isothermal regimes
/// carry the (global or position-dependent) sound speed instead. the taub-mathews
/// gas is parameter-free — the gamma it carries is an inert placeholder, and printing
/// it would name a closure the run is not integrating.
fn eos_label(cfg: &Config) -> String {
    let isothermal = cfg.regime.contains("iso") || cfg.regime == "imhd";
    if cfg.locally_isothermal {
        "locally isothermal cs(x)".to_string()
    } else if isothermal {
        format!("isothermal (cs = {:.4})", cfg.cs)
    } else if cfg.eos_name == "synge" {
        "taub-mathews (gamma_eff: 5/3 cold -> 4/3 hot)".to_string()
    } else {
        format!("ideal gas (gamma = {:.4})", cfg.gamma)
    }
}

/// per-axis boundary tags joined for display (e.g., "reflecting | outflow").
fn boundary_label(cfg: &Config) -> String {
    if cfg.boundaries.is_empty() {
        "—".to_string()
    } else {
        cfg.boundaries
            .iter()
            .map(|b| format!("{b:?}").to_lowercase())
            .collect::<Vec<_>>()
            .join(" | ")
    }
}

fn timestepping_label(ts: Timestepping) -> String {
    match ts {
        Timestepping::Euler => "euler (rk1)".to_string(),
        Timestepping::Rk2 => "rk2".to_string(),
        Timestepping::Rk3 => "rk3".to_string(),
    }
}

/// the working-set memory estimate (gb), mirroring the python rich summary:
/// (cons + prim + flux) buffers of `nvars` f64 per zone, plus the rk2 stage
/// copy. mhd carries 9 vars (rho, v3, B3, e, chi); hydro carries dims + 3.
fn est_memory_gb(cfg: &Config) -> f64 {
    let n_zones: f64 = (0..cfg.dims).map(|ax| cfg.n_cells[ax] as f64).product();
    let is_mhd = cfg.regime.contains("mhd");
    let nvars = if is_mhd { 9.0 } else { cfg.dims as f64 + 3.0 };
    let zbytes = 8.0 * nvars * n_zones;
    let (ncons, nprims, nfluxes) = (1.0, 1.0, cfg.dims as f64);
    let mut bytes = (ncons + nprims + nfluxes) * zbytes;
    if matches!(cfg.timestepping, Timestepping::Rk2) {
        bytes += 2.0 * ncons * zbytes;
    }
    bytes / 1024f64.powi(3)
}

#[cfg(test)]
mod tests {
    // the width of the viscous cap is a length on every chart: the coordinate width of a
    // cartesian grid, the innermost arc of a disk whose arc is its narrowest width, min(dr, dz)
    // on the (r, z) plane at any radius, and the azimuthal arc beside the pole of a sphere
    #[test]
    fn the_narrowest_physical_width_is_a_length_on_every_chart() {
        use super::narrowest_physical_width as width;
        let pi = std::f64::consts::PI;
        assert_eq!(width("cartesian", true, &[0.0, 0.0], &[0.25, 0.125], &[8, 8]), 0.125);
        let (dr, dphi) = (0.25 / 8.0, 2.0 * pi / 64.0);
        assert_eq!(width("cylindrical", false, &[0.25, 0.0], &[dr, dphi], &[8, 64]), (0.25 + 0.5 * dr) * dphi);
        assert_eq!(width("cylindrical", false, &[4.0, 0.0], &[dr, dphi], &[8, 64]), dr);
        for r0 in [0.25, 2.0, 10.0] {
            assert_eq!(width("cylindrical", true, &[r0, 0.0], &[dr, 0.0625], &[8, 16]), dr);
            assert_eq!(width("cylindrical", true, &[r0, 0.0], &[0.125, 0.0625], &[8, 16]), 0.0625);
        }
        let (dtheta, daz) = (pi / 16.0, 2.0 * pi / 32.0);
        let polar = (1.0 + 0.5 * 0.5) * (0.5 * dtheta).sin() * daz;
        assert_eq!(width("spherical", true, &[1.0, 0.0, 0.0], &[0.5, dtheta, daz], &[4, 16, 32]), polar);
        assert_eq!(width("spherical", true, &[1.0], &[0.5], &[4]), 0.5);
    }
}
