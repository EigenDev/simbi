// =============================================================================
// excision.rs
//
// apply excision sweeps and determine which exterior cells need correction.
//
// usage:
//   dispatch_excise(sim, gamma, r_exc, rho_atmosphere, pre_atmosphere);
// =============================================================================

use super::super::exec::dispatch_fields;
use super::super::params::{ScalarBind, geom_scalar, kernel_geom, scalars_for};
use super::feedback::feedback_scratch;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// dispatch the constant-nu viscous operator (`viscous_iso_2d`):
/// accumulate `dt div(tau)` into `cons.mom` over the interior. isothermal, 2D
/// cartesian; the caller gates on `nu > 0`. reads `prim.rho` / `prim.vel` (current
/// post-c2p) at the halo-1 3x3 stencil and writes `cons.mom` at the center cell —
/// hazard-free in place because the stencil is on the read-only primitives.
/// horizon excision (cartesian kerr-schild 2d): freeze every cell inside the
/// excision sphere |x| < r_exc about the chart origin at a cold vacuum floor, then
/// rebuild the conserved state with the cell's own metric. runs as the store's fill
/// pass count of the fill/writeback pair + one conserved rebuild, dispatched over
/// the sphere's index bbox. inside the horizon every characteristic points inward,
/// so the frozen cells are numerical padding, causally sealed off from the exterior.
pub fn dispatch_excise<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        for _ in 0..excise_pass_count_for(sim, r_exc) {
            dispatch_excise_inner(
                sim,
                gamma,
                r_exc,
                rho_atmosphere,
                pre_atmosphere,
                ExcisePhase::Sweep,
            );
        }
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Finalize,
        );
    });
}

/// a single fill pass (fill + writeback) — the decomposed loop drives the passes itself
/// and exchanges halos around them, so both drivers run the pass count the store
/// reports and the tiled sequence stays bit-identical to the monolithic one.
pub fn dispatch_excise_sweep<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Sweep,
        )
    });
}

/// the conserved rebuild of the excised cells, once after the last sweep.
pub fn dispatch_excise_finalize<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Finalize,
        )
    });
}

/// the number of fill passes the excision region needs. identical across tiles of
/// one run (the spacing and radius are global), so the decomposed loop can take
/// any tile's.
pub fn excise_pass_count_for<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
) -> usize
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if r_exc <= 0.0 {
        return 0;
    }
    // one pass. the fill is pointwise: every excised cell is set to the vacuum floor from its own
    // state, so the pass is idempotent and repeating it reproduces the same field exactly (gated
    // by `excision_freezes_the_vacuum_floor_and_is_idempotent`). the count is
    // a function of the store because a fill that propagated values inward would need as many
    // passes as the region is cells deep, and a halo exchange between each of them on the
    // decomposed driver.
    let _ = sim;
    1
}

/// the freeze acts outside the euclidean sphere `|x| < radius` about the chart origin, by cell
/// center, over the interior of a uniform cartesian grid: the decision evidence of a legacy
/// euclidean-sphere retry exclusion
pub fn dispatch_fofc_evidence_outside_sphere<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    radius: f64,
    freeze: &Field<Sc, D, Mem>,
    evidence: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    assert!(
        geom.coords == symbi_geometry::Geometry::Cartesian && geom.maps.is_none(),
        "the euclidean-sphere retry exclusion is defined on a uniform cartesian grid"
    );
    let name = format!("fofc_evidence_outside_sphere_{D}d");
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) if &**s == "retry_exclusion_radius" => radius,
            ScalarBind::Ref(sref) => {
                geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref).unwrap_or_else(
                    || panic!("fofc_evidence_outside_sphere: unexpected scalar {sref:?}"),
                )
            }
            other => panic!("fofc_evidence_outside_sphere: unexpected scalar {other:?}"),
        })
    };
    let scalars = scalars_for(&name, &resolve);
    super::super::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &[freeze],
        &[evidence],
        &[],
        &scalars,
    );
}

/// the troubled-cell flag over the interior from the recovery status, with every cell of the
/// excised region `r_ks < r_exc` dropped: the excision fill overwrites those cells, so they start
/// no first-order correction. the mask is the fill's own, on the same charts the fill is baked for;
/// the status channel is read and left untouched.
pub fn dispatch_fofc_flag_unexcised<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let name = match geom.coords {
        symbi_geometry::Geometry::Cartesian if D == 2 || D == 3 => {
            format!("fofc_flag_unexcised_{D}d")
        }
        symbi_geometry::Geometry::Spherical if D == 1 || D == 2 => {
            format!("fofc_flag_unexcised_sph_{D}d")
        }
        other => panic!(
            "excision is baked for the 2d/3d cartesian and 1d/2d spherical kerr-schild charts, not {other:?} at {D}d"
        ),
    };
    let spin = geom
        .spacetime_scalars
        .iter()
        .find(|(n, _)| n == "kerr_spin")
        .map(|(_, v)| *v)
        .unwrap_or(0.0);
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Ref(ScalarRef::KerrSpin) => spin,
            ScalarBind::Spec(s) if &**s == "excision_radius" => r_exc,
            ScalarBind::Spec(s) if &**s == "kerr_spin" => spin,
            ScalarBind::Ref(sref) => {
                geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref)
                    .unwrap_or_else(|| panic!("fofc_flag_unexcised: unexpected scalar {sref:?}"))
            }
            other => panic!("fofc_flag_unexcised: unexpected scalar {other:?}"),
        })
    };
    let scalars = scalars_for(&name, &resolve);
    super::super::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &[&sim.fields.c2p_error],
        &[flag],
        &[],
        &scalars,
    );
}

#[derive(Clone, Copy, PartialEq)]
enum ExcisePhase {
    Sweep,
    Finalize,
}

fn dispatch_excise_inner<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
    phase: ExcisePhase,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let spherical = geom.coords == symbi_geometry::Geometry::Spherical;
    assert!(
        match geom.coords {
            symbi_geometry::Geometry::Cartesian => D == 2 || D == 3,
            symbi_geometry::Geometry::Spherical => D == 1 || D == 2,
            _ => false,
        },
        "excision is baked for the 2d/3d cartesian and 1d/2d spherical kerr-schild charts, \
         not {:?} at {D}d",
        geom.coords
    );
    assert!(
        matches!(
            geom.spacetime,
            symbi_geometry::Spacetime::SchwarzschildKS | symbi_geometry::Spacetime::KerrKS
        ),
        "excision requires a horizon-penetrating kerr-schild chart"
    );
    // the spin widens the excised region: r_ks < r_exc is the oblate spheroid with
    // equatorial semi-major axis sqrt(r_exc^2 + a^2) and polar semi-axis r_exc.
    let spin = geom
        .spacetime_scalars
        .iter()
        .find(|(n, _)| n == "kerr_spin")
        .map(|(_, v)| *v)
        .unwrap_or(0.0);
    let semi_xy = (r_exc * r_exc + spin * spin).sqrt();

    // the region's index bbox, one cell of margin so every cell whose sampling point is inside is
    // covered, clamped to the interior.
    //
    // a spherical chart's excised region is an exact slab of innermost radial cells — r is a
    // coordinate, so the region is axis-aligned and every transverse axis is covered in full. the
    // radial extent is found by scanning cell faces rather than inverting the index map, because
    // the radial axis may be log-spaced, which makes `x_lo + i dx` an index coordinate rather than
    // a radius. the spin leaves the extent alone: the cartesian chart's oblate spheroid is this
    // chart's r = const surface.
    //
    // a cartesian chart's region is a sphere (a = 0) or an oblate spheroid staircased across the
    // lattice: the polar (z) semi-axis is r_exc and the equatorial axes carry the spin widening
    // sqrt(r_exc^2 + a^2), a 2d grid being the equatorial slice.
    //
    // positions live on the whole grid: a tile's cell i sits at whole-grid index i + index_offset,
    // so the region's whole-grid bounds shift back by the offset onto the tile's interior.
    let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
        let s = &geom.interior.spaces[a];
        let off = geom.index_offset[a];
        if spherical {
            if a > 0 {
                return s.clone();
            }
            // the axis map when the radial axis is non-uniform (log / geometric); the plain
            // affine face otherwise. inverting `x_lo + i dx` would read an index coordinate as a
            // radius on a log grid.
            let face = |i: isize| match &geom.maps {
                Some(m) => m[0].face(i + off),
                None => geom.x_lo[0] + (i + off) as f64 * geom.dx[0],
            };
            let mut hi = s.lo;
            while hi < s.hi && face(hi) < r_exc {
                hi += 1;
            }
            return symbi_algebra::Space {
                name: s.name,
                lo: s.lo,
                hi: (hi + 1).min(s.hi),
            };
        }
        let ext = if D == 3 && a == 2 { r_exc } else { semi_xy };
        let lo_x = (-ext - geom.x_lo[a]) / geom.dx[a];
        let hi_x = (ext - geom.x_lo[a]) / geom.dx[a];
        let lo = (lo_x.floor() as isize - 1 - off).clamp(s.lo, s.hi);
        let hi = (hi_x.ceil() as isize + 2 - off).clamp(s.lo, s.hi);
        symbi_algebra::Space {
            name: s.name,
            lo,
            hi,
        }
    });
    if spaces.iter().any(|sp| sp.lo >= sp.hi) {
        return;
    }
    let bbox = Domain::new(spaces);

    // the kernel-space geometry pair. the kernel's face map is `x_lo + i dx` on a uniform axis and
    // `x_lo * 10^(i dx)` on a log one, so `dx` carries the axis map's own parameter — the log
    // slope where the axis is logarithmic. passing the raw `geom.dx` fed the log map a linear
    // width, which put every cell center far outside the excision surface and silently masked
    // nothing. every other dispatch converts through here; on a uniform axis the conversion is the
    // identity, which is why cartesian charts read the same either way.
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Ref(ScalarRef::Gamma) => gamma,
            ScalarBind::Ref(ScalarRef::SchwarzschildMass) => geom
                .spacetime_scalars
                .iter()
                .find(|(n, _)| n == "schwarzschild_mass")
                .map(|(_, v)| *v)
                .expect("excise: the kerr-schild metric supplies schwarzschild_mass"),
            ScalarBind::Ref(ScalarRef::KerrSpin) => spin,
            ScalarBind::Spec(s) if &**s == "excision_radius" => r_exc,
            ScalarBind::Spec(s) if &**s == "excision_rho" => rho_atmosphere,
            ScalarBind::Spec(s) if &**s == "excision_pre" => pre_atmosphere,
            ScalarBind::Ref(sref) => {
                geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref)
                    .unwrap_or_else(|| panic!("excise: unexpected scalar {sref:?}"))
            }
            other => panic!("excise: unexpected scalar {other:?}"),
        })
    };
    // the magnetized state rides the DOF-lifted momentum set (DOF = 3 on the 2d
    // equatorial slice); the gas fill carries rho + DOF velocities + pre either way.
    // the staggered faces stay CT-owned and keep their values through the fill, so
    // the densitized div(B) invariant survives excision identically. the magnetized p2c
    // additionally reads the cell B (the face average) to fold the ideal-MHD stress
    // into (D, S_i, tau).
    let mhd = sim.fields.mhd.is_some();
    if !mhd {
        assert_eq!(DOF, D, "hydro excision needs the full velocity DOF");
    }
    let (fill_name, wb_name, p2c_name) = if spherical {
        (
            format!("excise_fill_sph_{D}d"),
            format!("excise_writeback_sph_{D}d"),
            format!("excise_p2c_sph_ks_{D}d"),
        )
    } else {
        (
            if mhd && D == 2 {
                "excise_fill_dof3_2d".to_string()
            } else {
                format!("excise_fill_{D}d")
            },
            if mhd && D == 2 {
                "excise_writeback_dof3_2d".to_string()
            } else {
                format!("excise_writeback_{D}d")
            },
            if mhd {
                format!("excise_p2c_mhd_cart_ks_{D}d")
            } else {
                format!("excise_p2c_cart_ks_{D}d")
            },
        )
    };
    let fill_scalars = scalars_for(&fill_name, &resolve);
    let wb_scalars = scalars_for(&wb_name, &resolve);
    let p2c_scalars = scalars_for(&p2c_name, &resolve);

    // the primitive set is rho + DOF velocities + pre; the conserved set den + DOF momenta + nrg.
    let pre = sim
        .fields
        .prim
        .pre_field()
        .expect("excision requires prim.pre (GR)");
    let mut prim: Vec<&Field<Sc, D, Mem>> = vec![&sim.fields.prim.rho];
    for kk in 0..DOF {
        prim.push(&sim.fields.prim.vel[kk]);
    }
    prim.push(pre);
    let nf = DOF + 2;
    let scratch = feedback_scratch(sim, nf);
    let scratch_refs: Vec<&Field<Sc, D, Mem>> = (0..nf).map(|kk| &scratch[kk]).collect();

    match phase {
        // one sweep of fill (prim -> scratch) + writeback (scratch -> prim): the
        // parallel stencil reads the sweep's input buffer throughout. the
        // caller drives the sweep count (excise_pass_count_for).
        ExcisePhase::Sweep => {
            dispatch_fields::<Sc, Mem, D>(
                &fill_name,
                &geom.allocated,
                &bbox,
                &prim,
                &scratch_refs,
                &[],
                &fill_scalars,
            );
            dispatch_fields::<Sc, Mem, D>(
                &wb_name,
                &geom.allocated,
                &bbox,
                &scratch_refs,
                &prim,
                &[],
                &wb_scalars,
            );
        }
        // the conserved rebuild: prim (+ cell B when magnetized) reads, cons
        // in-place (live cells pass through).
        ExcisePhase::Finalize => {
            let mut p2c_in = prim.clone();
            if let Some(mhd_fields) = sim.fields.mhd.as_ref() {
                for kk in 0..3 {
                    p2c_in.push(&mhd_fields.bcell[kk]);
                }
            }
            let mut cons: Vec<&Field<Sc, D, Mem>> = vec![&sim.fields.cons.den];
            for kk in 0..DOF {
                cons.push(&sim.fields.cons.mom[kk]);
            }
            cons.push(
                sim.fields
                    .cons
                    .nrg_field()
                    .expect("excision requires cons.nrg (GR)"),
            );
            dispatch_fields::<Sc, Mem, D>(
                &p2c_name,
                &geom.allocated,
                &bbox,
                &p2c_in,
                &cons,
                &[],
                &p2c_scalars,
            );
        }
    }
}
