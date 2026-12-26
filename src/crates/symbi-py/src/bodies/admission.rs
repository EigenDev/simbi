// =============================================================================
// admission.rs
//
// check body couplings and horizon clearance against the requested grid.
//
// usage:
//  check_horizon_shell_clearance(cfg)?;
// =============================================================================

use super::{carries_horizon_ledger, horizon_diagnostic_radius};
use crate::config::{BodyParams, Config};

/// the public-boundary contract of a magnetic-slip body: exactly one magnetic coupling, a run the
/// slip operator is built for (adiabatic Newtonian MHD on a cartesian grid, 3D or 2.5D), and a
/// surface that removes mass, since the slip coefficient closes on that drain's timescale tau_rho.
pub(crate) fn validate_magnetic_slip_bodies(
    bodies: &[BodyParams],
    regime: &str,
    dims: usize,
    coord_system: &str,
    locally_isothermal: bool,
) -> Result<(), String> {
    const ACCRETION: u64 = 2;
    for (idx, b) in bodies.iter().enumerate() {
        if b.magnetic_slip.is_none() {
            continue;
        }
        if b.magnetic_resistivity.is_some_and(|eta| eta > 0.0) {
            return Err(format!(
                "immersed body {idx} declares both a resistivity and the magnetic slip; a body \
                 carries exactly one magnetic coupling"
            ));
        }
        // the slip runs under two thermal closures: adiabatic Newtonian MHD, where the released
        // magnetic energy heats the gas, and isothermal MHD, where the closure exports it to the
        // cooling bath and the body books it. an adiabatic run flagged locally isothermal is
        // neither and is refused.
        let closure_ok = (regime == "nmhd" && !locally_isothermal) || regime == "imhd";
        if !closure_ok {
            return Err(format!(
                "immersed body {idx}: the magnetic slip runs in adiabatic Newtonian MHD (regime \
                 nmhd, not locally isothermal) or in isothermal MHD (regime imhd); this run is \
                 regime {regime} (locally_isothermal {locally_isothermal})"
            ));
        }
        if !(dims == 3 || dims == 2) || coord_system != "cartesian" {
            return Err(format!(
                "immersed body {idx}: the magnetic slip runs on a cartesian grid in 3D or in 2.5D \
                 (an x-y grid with three vector components); this run is {}D {}",
                dims, coord_system
            ));
        }
        let drains = b.capability & ACCRETION != 0
            && (b.torque_free_xi.is_some() || b.porosity.is_none_or(|p| p > 0.0));
        if !drains {
            return Err(format!(
                "immersed body {idx}: the magnetic slip closes its coefficient on the sink's drain \
                 time, so the body must remove mass (capability ACCRETION with a plain drain, a \
                 torque-free drain, or porosity > 0)"
            ));
        }
    }
    Ok(())
}

/// the public-boundary contract of a magnetized drain: a mass-removing body under any MHD regime
/// relaxes each cell at its local Alfven rate through a kernel baked for the cartesian grid in 3D
/// or 2.5D, so every other chart is refused here, before the grid exists.
pub(crate) fn validate_magnetized_drain_bodies(
    bodies: &[BodyParams],
    regime: &str,
    dims: usize,
    coord_system: &str,
) -> Result<(), String> {
    const ACCRETION: u64 = 2;
    if !regime.ends_with("mhd") {
        return Ok(());
    }
    for (idx, b) in bodies.iter().enumerate() {
        let drains = b.capability & ACCRETION != 0
            && (b.torque_free_xi.is_some() || b.porosity.is_none_or(|p| p > 0.0));
        if !drains {
            continue;
        }
        if !(dims == 3 || dims == 2) || coord_system != "cartesian" {
            return Err(format!(
                "immersed body {idx}: a magnetized drain relaxes at its local Alfven rate on a \
                 cartesian grid in 3D or in 2.5D (an x-y grid with three vector components); this \
                 run is {dims}D {coord_system} under regime {regime}"
            ));
        }
    }
    Ok(())
}

/// immersed bodies on a refined staggered-field hierarchy: adiabatic Newtonian MHD or isothermal
/// MHD on a 3D or 2.5D cartesian grid, every body a drain (transparent, resistive, or magnetic-slip coupling) with
/// no rigid surface. the hierarchy itself checks that each sink's operator support lies inside
/// the finest level once the grid exists.
pub(crate) fn validate_refined_mhd_bodies(
    bodies: &[BodyParams],
    regime: &str,
    dims: usize,
    coord_system: &str,
    locally_isothermal: bool,
) -> Result<(), String> {
    const RIGID: u64 = 1 << 4;
    let closure_ok = (regime == "nmhd" && !locally_isothermal) || regime == "imhd";
    if !closure_ok {
        return Err(format!(
            "immersed bodies with refinement run in adiabatic Newtonian MHD (regime nmhd, not \
             locally isothermal) or in isothermal MHD (regime imhd); this run is regime {regime} \
             (locally_isothermal {locally_isothermal})"
        ));
    }
    if !(dims == 3 || dims == 2) || coord_system != "cartesian" {
        return Err(format!(
            "immersed bodies with refinement in MHD run on a 3D or 2.5D cartesian grid; this run is \
             {dims}D {coord_system}"
        ));
    }
    for (idx, b) in bodies.iter().enumerate() {
        if b.capability & RIGID != 0 {
            return Err(format!(
                "immersed body {idx} carries a rigid surface; a rigid body on a refined staggered \
                 grid is refused (the wall would meet a coarse-fine face)"
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_porous_body_overlaps(bodies: &[BodyParams]) -> Result<(), String> {
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let mask_radius = |body: &BodyParams| {
        if body.capability & ACCRETION != 0 {
            body.accretion_radius
        } else if body.capability & RIGID != 0 {
            body.radius
        } else {
            0.0
        }
    };
    for ii in 0..bodies.len() {
        for jj in ii + 1..bodies.len() {
            if bodies[ii].porosity.is_none() && bodies[jj].porosity.is_none() {
                continue;
            }
            let radius_sum = mask_radius(&bodies[ii]) + mask_radius(&bodies[jj]);
            if radius_sum <= 0.0 {
                continue;
            }
            let distance_sq = (0..3)
                .map(|axis| {
                    let left = bodies[ii].position.get(axis).copied().unwrap_or(0.0);
                    let right = bodies[jj].position.get(axis).copied().unwrap_or(0.0);
                    (left - right) * (left - right)
                })
                .sum::<f64>();
            if distance_sq < radius_sum * radius_sum {
                return Err(format!(
                    "porous immersed-body masks {ii} and {jj} overlap: sequential wall targets \
                     are order-dependent; separate the masks or represent them as one CSG body"
                ));
            }
        }
    }
    Ok(())
}

/// the horizon ledger is the root's (single owning level): the root books the flux through the
/// diagnostic shell once per accepted root step, as an unrefined grid does, and every refinement
/// region keeps clear of the shell and the band of root cells whose state the shell faces read. a
/// patch over that band would replace the root's evolution there with restricted and refluxed fine
/// data, so the ledger would book a flux the root never applied. the shell stays where the horizon
/// sets it; a patch that needs to cross it is refused, and a composite ledger booking each level's
/// share of the shell is the alternative this restriction defers.
///
/// the band reaches `(reach + 1) dx + diagonal / 2` either side of the oblate kerr-schild shell
/// `r_ks = r_diag`: a shell face reads root cells up to `reach` along its normal from a cell whose
/// centroid lies within half a root-cell diagonal of the shell, and a covered cell beside one of
/// those cells would have the reflux correct it, so a box farther than that from the shell covers
/// no cell the shell faces read. a region box meets the band when it reaches inside the outer
/// spheroid and does not lie wholly inside the inner one; the spheroid's quadratic form is
/// separable, so its least and greatest values over a box are exact
pub(crate) fn check_horizon_shell_clearance(cfg: &Config) -> Result<(), String> {
    if !(cfg.refinement_enabled && carries_horizon_ledger(cfg)) {
        return Ok(());
    }
    let reach = match cfg.reconstruction_name.as_str() {
        "pcm" => 1.0,
        "ppm" => 3.0,
        _ => 2.0,
    };
    horizon_shell_clearance(&cfg.refinement_regions, &cfg.dx[..cfg.dims], reach, horizon_diagnostic_radius(cfg), cfg.kerr_spin)
}

/// the band test of `check_horizon_shell_clearance` over the regions' boxes on a root of spacing
/// `dx` (one entry per axis), a stencil of `reach` cells, the shell `r_diag` and the spin
fn horizon_shell_clearance(regions: &[Vec<f64>], dx: &[f64], reach: f64, r_diag: f64, spin: f64) -> Result<(), String> {
    let dims = dx.len();
    let diagonal = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
    let widest = dx.iter().copied().fold(0.0, f64::max);
    let width = (reach + 1.0) * widest + 0.5 * diagonal;
    let (r_out, r_in) = (r_diag + width, r_diag - width);
    let a2 = spin * spin;
    // the spheroid r_ks = r: (x^2 + y^2) / (r^2 + a^2) + z^2 / r^2 = 1; the polar axis is z in 3d
    let weights = |r: f64| -> Vec<f64> {
        (0..dims).map(|ax| if dims == 3 && ax == 2 { 1.0 / (r * r) } else { 1.0 / (r * r + a2) }).collect()
    };
    let least_square = |lo: f64, hi: f64| if lo > 0.0 { lo * lo } else if hi < 0.0 { hi * hi } else { 0.0 };
    for region in regions.iter().filter(|r| r.len() >= 2 * dims) {
        let w_out = weights(r_out);
        let least: f64 = (0..dims).map(|ax| w_out[ax] * least_square(region[2 * ax], region[2 * ax + 1])).sum();
        let inside_inner = r_in > 0.0 && {
            let w_in = weights(r_in);
            let greatest: f64 = (0..dims)
                .map(|ax| w_in[ax] * region[2 * ax].powi(2).max(region[2 * ax + 1].powi(2)))
                .sum();
            greatest < 1.0
        };
        if least <= 1.0 && !inside_inner {
            return Err(format!(
                "refinement region {region:?} meets the horizon ledger's diagnostic shell (r_ks = \
                 {r_diag:.3}) or its band of {width:.3} either side, the root cells the shell faces \
                 read; the root books the horizon ledger and a patch there would replace the flux it \
                 applies. keep the refinement region outside r_ks = {r_out:.3} or inside r_ks = \
                 {:.3}",
                r_in.max(0.0)
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod horizon_shell_clearance_tests {
    use super::horizon_shell_clearance;

    /// a plm root of spacing 0.1 around a unit-mass hole, the shell at r = 3: the band reaches
    /// 3 cells and half a diagonal, 0.3 + 0.087 = 0.387, either side
    fn check(region: [f64; 6], spin: f64) -> Result<(), String> {
        horizon_shell_clearance(&[region.to_vec()], &[0.1; 3], 2.0, 3.0, spin)
    }

    #[test]
    fn a_region_across_the_shell_is_refused_by_name() {
        let err = check([2.5, 4.0, -0.2, 0.2, -0.2, 0.2], 0.0).expect_err("admitted");
        assert!(err.contains("meets the horizon ledger's diagnostic shell"), "{err}");
    }

    #[test]
    fn a_region_inside_the_band_is_refused_and_one_clear_of_it_admitted() {
        assert!(check([3.3, 4.5, -0.1, 0.1, -0.1, 0.1], 0.0).is_err());
        assert!(check([3.45, 4.5, -0.1, 0.1, -0.1, 0.1], 0.0).is_ok());
    }

    #[test]
    fn a_region_inside_the_inner_spheroid_is_admitted() {
        // wholly inside r_ks = 3 - 0.387 = 2.61, and refused when it reaches into the band
        assert!(check([1.5, 2.0, -0.3, 0.3, -0.3, 0.3], 0.0).is_ok());
        assert!(check([1.5, 2.7, -0.3, 0.3, -0.3, 0.3], 0.0).is_err());
    }

    #[test]
    fn the_shell_is_the_oblate_spheroid_of_the_spin() {
        // a = 0.9 widens the equator to sqrt(r^2 + a^2): a box clear of the a = 0 band at x = 3.45
        // meets the spinning shell, and along the spin axis the same box stays clear
        assert!(check([3.45, 4.5, -0.1, 0.1, -0.1, 0.1], 0.9).is_err());
        assert!(check([-0.1, 0.1, -0.1, 0.1, 3.45, 4.5], 0.9).is_ok());
    }
}
