// =============================================================================
// admission.rs
//
// spacetime admission rules of a configured run, stated over plain values:
// - check_horizon_containment: the mass and the spin describe a horizon, and
//   a spherical schwarzschild grid starts outside it
// - check_excision_request: a positive excision radius names an admissible
//   chart, lies between the metric guard radius M/2 and the outer horizon,
//   and stays clear of every refinement region
// each returns Ok(()) or the refusal text the caller reports.
//
// usage:
//   admission::check_horizon_containment(spacetime, mass, spin, coords, r_min)?;
//   admission::check_excision_request(
//       r_exc, spacetime, coords, dims, mass, spin, refined, &regions, n_gpus,
//   )?;
// =============================================================================

/// the outer horizon r_+ containment gate for a GR accretion run. a well-posed
/// accretion-rate certificate needs the innermost flux surface to be causally one-way;
/// the domain's inner radius must sit on the correct side of the horizon for the chart:
///   schwarzschild  singular at r_+ = 2M (lapse -> 0)  -> r_min > r_+   (stay outside)
///   schwarzschild_ks  horizon-penetrating, r_+ = 2M      -> r_min < r_+   (swallow it)
///   kerr_ks           horizon-penetrating, r_+ = M + sqrt(M^2 - a^2)  -> r_min < r_+
/// the gate is a radial (spherical/cylindrical) condition; the cartesian equatorial
/// slice places the origin inside the box, a containment condition on the box bounds,
/// so it is left to those bounds. flat minkowski has no horizon.
pub(super) fn check_horizon_containment(
    spacetime: &str,
    mass: f64,
    spin: f64,
    coord_system: &str,
    r_min: f64,
) -> Result<(), String> {
    if spacetime == "minkowski" {
        return Ok(());
    }
    if mass <= 0.0 {
        return Err(format!(
            "GR spacetime '{spacetime}' requires a positive mass; got M = {mass}"
        ));
    }
    // a NaN mass compares false against zero and an infinite one is positive:
    // both reach this test, and neither places a horizon.
    if !mass.is_finite() {
        return Err(format!(
            "GR spacetime '{spacetime}' requires a finite mass; got M = {mass}"
        ));
    }
    let r_plus = match spacetime {
        "schwarzschild" | "schwarzschild_ks" => 2.0 * mass,
        "kerr_ks" => {
            // a NaN spin compares false against the mass, so the finiteness
            // test precedes the comparison.
            if !spin.is_finite() {
                return Err(format!("kerr spin a = {spin} is not finite"));
            }
            if spin.abs() > mass {
                return Err(format!(
                    "kerr spin |a| = {} exceeds mass M = {mass}: no horizon (a naked \
                     singularity), the accretion certificate is undefined",
                    spin.abs()
                ));
            }
            mass + (mass * mass - spin * spin).sqrt()
        }
        other => return Err(format!("unknown GR spacetime '{other}'")),
    };
    // the radial-coordinate check applies to spherical charts only: coordinate
    // slot 0 is the cylindrical R on a cylindrical chart (the spherical radius
    // depends on the z bounds too) and a box coordinate on cartesian. and only
    // the singular schwarzschild chart forbids a radius — a kerr-schild patch
    // entirely outside the horizon is a legitimate chart choice (the metric is
    // regular everywhere); the excision-request gate separately enforces the
    // swallow-the-horizon geometry where excision demands it.
    if coord_system == "spherical" && spacetime == "schwarzschild" && r_min <= r_plus {
        return Err(format!(
            "schwarzschild inner radius r_min = {r_min} <= r_+ = 2M = {r_plus}: the \
             metric is singular at and inside the horizon (lapse alpha = sqrt(1 - 2M/r) \
             is imaginary). use r_min > 2M, or the horizon-penetrating schwarzschild_ks chart."
        ));
    }
    Ok(())
}

/// the excision-request gate: a positive excision radius is only meaningful on a
/// baked combination — the 2d or 3d cartesian kerr-schild chart with the sphere strictly
/// inside the horizon r_+ = 2M (excising exterior gas would delete causally connected
/// flow) and strictly above the metric-guard radius M/2 (below it the metric is frozen
/// and the fill would read constant-metric cells as if they were physical). refinement
/// and multi-gpu paths do not carry the excision pass.
pub(super) fn check_excision_request(
    excision_radius: f64,
    spacetime: &str,
    coord_system: &str,
    dims: usize,
    mass: f64,
    spin: f64,
    refinement_enabled: bool,
    refinement_regions: &[Vec<f64>],
    n_gpus: usize,
) -> Result<(), String> {
    if excision_radius <= 0.0 {
        return Ok(());
    }
    // every relativistic regime excises: MHD fills the gas state only (a vacuum floor
    // on rho/v/p + a magnetized conserved rebuild reading the cell B); the staggered
    // faces stay CT-owned, so div(sqrt(gamma) B) is untouched. non-relativistic
    // regimes never reach here (a curved spacetime on a newtonian/iso regime is
    // rejected upstream).
    // the admissible charts. 3d cartesian: the excised region is the kerr-schild-radius level set,
    // staircased across the lattice. 1d radial and 2d (r, theta) spherical: r is a coordinate, so
    // the excision surface is a coordinate surface — no staircase, and the region is an exact slab
    // of innermost cells.
    //
    // a 2d cartesian slice is excluded for a reason that does not carry over: it is
    // z-translation-invariant, a black string rather than a point black hole, so its spherical
    // metric evaluated at z = 0 is inconsistent with the planar dynamics, and its staircased
    // excision circle seeds an m = 4 mode that grows into the exterior. the spherical reductions
    // are genuine symmetry reductions (spherical symmetry in 1d, axisymmetry in 2d), not slices of
    // a 3d problem, and their excision surface carries no grid imprint at all.
    let chart_ok = match coord_system {
        "cartesian" => dims == 3,
        "spherical" => dims == 1 || dims == 2,
        _ => false,
    };
    if !matches!(spacetime, "schwarzschild_ks" | "kerr_ks") || !chart_ok {
        return Err(format!(
            "excision_radius = {excision_radius} requires a horizon-penetrating kerr-schild chart \
             (spacetime schwarzschild_ks or kerr_ks) on a 3d cartesian box or a 1d/2d spherical \
             grid; got (dims={dims}, coords={coord_system}, spacetime={spacetime}). a 2d cartesian \
             slice is z-translation-invariant — a black string, not a point black hole: its \
             spherical metric evaluated at z = 0 is inconsistent with the planar dynamics, and the \
             excision circle is grid-staircased (it seeds an m = 4 mode that grows into the \
             exterior)."
        ));
    }
    // the excision surface is the kerr-schild-radius level set r_ks = r_exc, which
    // must sit strictly inside the outer horizon: r_+ = 2M at a = 0,
    // r_+ = M + sqrt(M^2 - a^2) at spin (|a| <= M is validated by the horizon gate).
    let r_plus = if spacetime == "kerr_ks" {
        mass + (mass * mass - spin * spin).max(0.0).sqrt()
    } else {
        2.0 * mass
    };
    if excision_radius >= r_plus {
        return Err(format!(
            "excision_radius = {excision_radius} >= r_+ = {r_plus}: the excision surface \
             must sit strictly inside the horizon (excised cells are causally disconnected \
             ONLY there)."
        ));
    }
    if excision_radius <= 0.5 * mass {
        return Err(format!(
            "excision_radius = {excision_radius} <= M/2 = {}: the metric is clamped constant \
             below M/2, so the excision surface must sit above it (recommended ~0.7 r_+ = {}).",
            0.5 * mass,
            0.7 * r_plus
        ));
    }
    // refinement + decomposition + excision compose: the decomposed driver runs the root excise
    // (`level_tail_excise`) in the same position the uni-grid tail does, and the overlap check below
    // — which applies to every gpu count — keeps fine patches off the excised surface, which is the
    // condition that makes a root-only excise correct in the first place.
    let _ = n_gpus;
    if refinement_enabled {
        // the excise pass runs on the root level only; a fine patch overlapping the
        // excised region would evolve its copy of those cells and restrict them back
        // over the fill. the excised spheroid spans +-sqrt(r^2 + a^2) equatorially
        // and +-r on the spin axis; reject any refinement region whose box intersects
        // it, with one root cell of margin so a box that merely abuts the surface is
        // rejected too.
        let semi_xy = (excision_radius * excision_radius + spin * spin).sqrt();
        for region in refinement_regions {
            if region.len() < 2 * dims {
                continue;
            }
            let mut overlaps = true;
            for ax in 0..dims {
                let ext = if dims == 3 && ax == 2 {
                    excision_radius
                } else {
                    semi_xy
                };
                let (lo, hi) = (region[2 * ax], region[2 * ax + 1]);
                if hi < -ext || lo > ext {
                    overlaps = false;
                    break;
                }
            }
            if overlaps {
                return Err(format!(
                    "refinement region {region:?} overlaps the excised region \
                     (equatorial extent {semi_xy:.3}, polar {excision_radius:.3}); the \
                     excise pass runs on the root level only, so a fine patch there \
                     would restrict un-excised values back over the fill. move the \
                     refinement region off the horizon."
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod excision_gate_tests {
    use super::check_excision_request;

    #[test]
    fn zero_radius_is_always_fine() {
        assert!(
            check_excision_request(0.0, "minkowski", "spherical", 1, 0.0, 0.0, true, &[], 4)
                .is_ok()
        );
    }

    #[test]
    fn excision_needs_a_3d_cartesian_ks_chart() {
        // a 2d cartesian slice is a z-translation-invariant black string, not a point hole;
        // excision demands a genuine 3d cartesian box (or a spherical / cylindrical chart
        // that hides the horizon behind r_min).
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_ok()
        );
        assert!(
            check_excision_request(1.4, "kerr_ks", "cartesian", 3, 1.0, 0.9, false, &[], 1).is_ok()
        );
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                2,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "spherical",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
        assert!(
            check_excision_request(1.4, "kerr_ks", "spherical", 3, 1.0, 0.9, false, &[], 1)
                .is_err()
        );
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                1,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
    }

    #[test]
    fn excision_surface_must_sit_between_the_guard_and_the_horizon() {
        // a = 0, M = 1: the valid band is (M/2, 2M) = (0.5, 2.0).
        assert!(
            check_excision_request(
                2.0,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
        assert!(
            check_excision_request(
                0.5,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_err()
        );
        assert!(
            check_excision_request(
                0.6,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_ok()
        );
        assert!(
            check_excision_request(
                1.9,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                1
            )
            .is_ok()
        );
    }

    #[test]
    fn spinning_horizon_shrinks_the_band() {
        // a = 0.9, M = 1: r_+ = 1 + sqrt(1 - 0.81) ~ 1.436.
        assert!(
            check_excision_request(1.9, "kerr_ks", "cartesian", 3, 1.0, 0.9, false, &[], 1)
                .is_err()
        );
        assert!(
            check_excision_request(1.4, "kerr_ks", "cartesian", 3, 1.0, 0.9, false, &[], 1).is_ok()
        );
        assert!(
            check_excision_request(0.5, "kerr_ks", "cartesian", 3, 1.0, 0.9, false, &[], 1)
                .is_err()
        );
    }

    #[test]
    fn decomposition_refinement_and_their_combination_are_all_allowed() {
        // the excise pass is owned by whichever level contains the excised region, and the decomposed
        // driver runs the root excise in the same position the uni-grid tail does, so decomposition
        // and refinement compose. the condition that makes a root-only excise correct is that no fine
        // patch overlaps the excised surface, which the overlap check enforces at every gpu count.
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                false,
                &[],
                2
            )
            .is_ok()
        );
        let far = vec![vec![5.0, 8.0, 5.0, 8.0, 5.0, 8.0]];
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                true,
                &far,
                1
            )
            .is_ok()
        );
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                true,
                &far,
                2
            )
            .is_ok()
        );
    }

    #[test]
    fn refinement_region_on_the_horizon_is_rejected() {
        // a central fine box overlapping the excised spheroid would restrict
        // un-excised values back over the root-level fill.
        let central = vec![vec![-2.0, 2.0, -2.0, 2.0, -2.0, 2.0]];
        assert!(
            check_excision_request(
                1.4,
                "schwarzschild_ks",
                "cartesian",
                3,
                1.0,
                0.0,
                true,
                &central,
                1
            )
            .is_err()
        );
        // at spin the equatorial extent widens to sqrt(r^2 + a^2): a box clear of
        // r_exc on x but inside the widened extent still overlaps.
        let graze = vec![vec![1.5, 3.0, -0.5, 0.5, -0.5, 0.5]];
        assert!(
            check_excision_request(1.4, "kerr_ks", "cartesian", 3, 1.0, 0.9, true, &graze, 1)
                .is_err()
        );
        let clear = vec![vec![2.0, 4.0, 2.0, 4.0, -0.5, 0.5]];
        assert!(
            check_excision_request(1.4, "kerr_ks", "cartesian", 3, 1.0, 0.9, true, &clear, 1)
                .is_ok()
        );
    }

    #[test]
    fn the_horizon_overlap_check_governs_at_every_gpu_count() {
        // the protection that matters is the patch/spheroid overlap test, not the gpu count: a fine
        // patch on the horizon would evolve its own copy of the excised cells and restrict them back
        // over the root fill, and that is equally wrong on one device or many. so the same region is
        // accepted or refused identically however the grid is split.
        let far = vec![vec![5.0, 8.0, 5.0, 8.0, 5.0, 8.0]];
        let central = vec![vec![-2.0, 2.0, -2.0, 2.0, -2.0, 2.0]];
        for gpus in [1usize, 2, 4] {
            assert!(
                check_excision_request(
                    1.4,
                    "schwarzschild_ks",
                    "cartesian",
                    3,
                    1.0,
                    0.0,
                    true,
                    &far,
                    gpus
                )
                .is_ok(),
                "a far patch was refused at gpus = {gpus}"
            );
            assert!(
                check_excision_request(
                    1.4,
                    "schwarzschild_ks",
                    "cartesian",
                    3,
                    1.0,
                    0.0,
                    true,
                    &central,
                    gpus
                )
                .is_err(),
                "a patch ON the excised spheroid was accepted at gpus = {gpus}"
            );
        }
    }
}

#[cfg(test)]
mod horizon_gate_tests {
    use super::check_horizon_containment;

    #[test]
    fn minkowski_has_no_horizon_to_gate() {
        assert!(check_horizon_containment("minkowski", 0.0, 0.0, "spherical", 0.5).is_ok());
    }

    #[test]
    fn schwarzschild_must_stay_outside_the_horizon() {
        // the standard-chart configs use r_min = 3 > 2M = 2.
        assert!(check_horizon_containment("schwarzschild", 1.0, 0.0, "spherical", 3.0).is_ok());
        // at or inside r_+ = 2M the lapse is imaginary.
        assert!(check_horizon_containment("schwarzschild", 1.0, 0.0, "spherical", 2.0).is_err());
        assert!(check_horizon_containment("schwarzschild", 1.0, 0.0, "spherical", 1.5).is_err());
    }

    #[test]
    fn schwarzschild_ks_allows_any_regular_patch() {
        // the horizon-penetrating chart is regular everywhere: inside-horizon
        // inner boundaries (the accretion configs) and entirely-outside patches
        // are both legitimate. only excision demands the swallow geometry, and
        // its own request gate enforces that.
        assert!(check_horizon_containment("schwarzschild_ks", 1.0, 0.0, "spherical", 1.5).is_ok());
        assert!(check_horizon_containment("schwarzschild_ks", 1.0, 0.0, "spherical", 3.0).is_ok());
        // the cylindrical chart's slot 0 is a cylindrical R, so the spherical-radius gate is exempt.
        assert!(
            check_horizon_containment("schwarzschild_ks", 1.0, 0.0, "cylindrical", 4.0).is_ok()
        );
    }

    #[test]
    fn kerr_rejects_only_the_naked_singularity() {
        assert!(check_horizon_containment("kerr_ks", 1.0, 0.6, "spherical", 1.7).is_ok());
        // |a| > M is a naked singularity: no horizon at all.
        assert!(check_horizon_containment("kerr_ks", 1.0, 1.5, "spherical", 0.5).is_err());
    }

    #[test]
    fn cartesian_slice_is_gated_by_box_bounds_not_r_min() {
        // the origin sits inside the box; r_min (a corner distance) does not gate it.
        assert!(check_horizon_containment("schwarzschild_ks", 1.0, 0.0, "cartesian", 5.0).is_ok());
    }

    #[test]
    fn gr_chart_requires_positive_mass() {
        assert!(check_horizon_containment("schwarzschild_ks", 0.0, 0.0, "spherical", 1.0).is_err());
        assert!(check_horizon_containment("schwarzschild", -1.0, 0.0, "spherical", 3.0).is_err());
    }

    const CURVED: [&str; 3] = ["schwarzschild", "schwarzschild_ks", "kerr_ks"];

    #[test]
    fn a_curved_background_requires_a_finite_mass() {
        for spacetime in CURVED {
            for (mass, shown) in [(f64::NAN, "NaN"), (f64::INFINITY, "inf")] {
                for chart in ["spherical", "cartesian", "cylindrical"] {
                    let refusal = check_horizon_containment(spacetime, mass, 0.0, chart, 3.0)
                        .expect_err("a mass that is not finite has no horizon radius");
                    assert_eq!(
                        refusal,
                        format!("GR spacetime '{spacetime}' requires a finite mass; got M = {shown}")
                    );
                }
            }
        }
    }

    #[test]
    fn kerr_requires_a_finite_spin() {
        for (spin, shown) in [
            (f64::NAN, "NaN"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            for mass in [1.0, 2.5] {
                let refusal = check_horizon_containment("kerr_ks", mass, spin, "cartesian", 5.0)
                    .expect_err("a spin that is not finite has no horizon radius");
                assert_eq!(refusal, format!("kerr spin a = {shown} is not finite"));
            }
        }
    }

    #[test]
    fn the_positive_mass_and_naked_singularity_refusals_keep_their_text() {
        for spacetime in CURVED {
            for (mass, shown) in [(0.0, "0"), (-1.0, "-1"), (f64::NEG_INFINITY, "-inf")] {
                assert_eq!(
                    check_horizon_containment(spacetime, mass, 0.0, "spherical", 3.0).unwrap_err(),
                    format!("GR spacetime '{spacetime}' requires a positive mass; got M = {shown}")
                );
            }
        }
        for (mass, spin, size) in [(1.0, 1.001, "1.001"), (2.5, -2.6, "2.6")] {
            assert_eq!(
                check_horizon_containment("kerr_ks", mass, spin, "cartesian", 5.0).unwrap_err(),
                format!(
                    "kerr spin |a| = {size} exceeds mass M = {mass}: no horizon (a naked \
                     singularity), the accretion certificate is undefined"
                )
            );
        }
    }

    #[test]
    fn finite_positive_masses_and_spins_up_to_extremal_pass() {
        for mass in [f64::MIN_POSITIVE, 1.0e-3, 1.0, 2.5, 1.0e12, f64::MAX] {
            for chart in ["spherical", "cartesian", "cylindrical"] {
                assert!(check_horizon_containment("schwarzschild_ks", mass, 0.0, chart, 3.0).is_ok());
                for fraction in [0.0, 0.5, -0.5, 0.9, -0.9, 1.0, -1.0] {
                    let spin = fraction * mass;
                    assert!(
                        check_horizon_containment("kerr_ks", mass, spin, chart, 3.0).is_ok(),
                        "M = {mass}, a = {spin}, {chart}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_flat_background_reads_neither_mass_nor_spin() {
        for mass in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for spin in [0.0, 3.0, f64::NAN, f64::NEG_INFINITY] {
                assert!(check_horizon_containment("minkowski", mass, spin, "cartesian", 0.5).is_ok());
            }
        }
    }

    #[test]
    fn a_schwarzschild_background_reads_the_mass_alone() {
        for spacetime in ["schwarzschild", "schwarzschild_ks"] {
            for spin in [0.0, 3.0, f64::NAN, f64::INFINITY] {
                assert!(check_horizon_containment(spacetime, 1.0, spin, "spherical", 3.0).is_ok());
            }
        }
    }
}
