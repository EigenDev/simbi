// =============================================================================
// induction.rs
//
// evolve cell magnetic fields from magnetic flux divergence.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    CellGeometryGv, Coords, FieldRef, Gv, KernelProgram, KernelWrite, Spacetime, Spacing,
    TraceCx, cell_geometry_covariant_gv, cell_geometry_gv, gv_axis_face_at, gv_axis_width,
    gv_field_at, gv_lapse_weight, gv_register_field, oop_curl_geometry_sph_r_gv,
    oop_curl_geometry_sph_rtheta_gv, trace_kernel,
};

/// the cell-B induction-flux divergence for component `c` (mirror of `rmhd::bcell_flux_div`):
/// cartesian `sum_d (bf_d_c[+e_d] - bf_d_c)/dx_d`; curvilinear the area-weighted `inv_V sum_d
/// (A_hi_d bf_d_c[+e_d] - A_lo_d bf_d_c)` from `geo` — the same divergence the gas godunov uses.
fn bcell_flux_div_gv<'t>(
    cx: TraceCx<'t>,
    c: usize,
    ndim: usize,
    geo: &Option<CellGeometryGv<'t>>,
    dx: &[Gv<'t>],
) -> Gv<'t> {
    let off = |d: usize| -> Vec<i32> {
        let mut o = vec![0i32; ndim];
        o[d] = 1;
        o
    };
    let zero = vec![0i32; ndim];
    let mut div: Option<Gv> = None;
    for d in 0..ndim {
        let key = format!("bf_{d}_{c}");
        let here = gv_field_at(cx, &key, &key, ndim, &zero);
        let plus = gv_field_at(cx, &key, &key, ndim, &off(d));
        let term = match geo {
            None => (plus - here) / dx[d],
            Some(g) => g.area_hi[d] * plus - g.area_lo[d] * here,
        };
        div = Some(match div {
            None => term,
            Some(a) => a + term,
        });
    }
    let div = div.unwrap();
    match geo {
        Some(g) => g.inv_volume * div,
        None => div,
    }
}

/// the plain (metric-free) cell-B induction-flux divergence `sum_d (bf_d_c[+e_d] - bf_d_c)/width_d`
/// with the per-axis coordinate width read in-kernel (gv_axis_face_at). used for the out-of-plane
/// B component whose curl carries unit lame factors — see `metric_free_oop_component`.
fn bcell_flux_div_plain_gv<'t>(
    cx: TraceCx<'t>,
    c: usize,
    ndim: usize,
    spacing: &[Spacing],
) -> Gv<'t> {
    let off = |d: usize| -> Vec<i32> {
        let mut o = vec![0i32; ndim];
        o[d] = 1;
        o
    };
    let zero = vec![0i32; ndim];
    let mut div: Option<Gv> = None;
    for d in 0..ndim {
        let key = format!("bf_{d}_{c}");
        let here = gv_field_at(cx, &key, &key, ndim, &zero);
        let plus = gv_field_at(cx, &key, &key, ndim, &off(d));
        let width = gv_axis_face_at(cx, d, spacing[d], 1) - gv_axis_face_at(cx, d, spacing[d], 0);
        let term = (plus - here) / width;
        div = Some(match div {
            None => term,
            Some(a) => a + term,
        });
    }
    div.unwrap()
}

/// the divergence operator for an out-of-plane B component (one whose coordinate lies outside
/// `axes`) on a flat background, where the stored component is physical (orthonormal) and its
/// induction curl is `d_t B_c = -(1/(h1 h2))[d_1(h2 F^1) + d_2(h1 F^2)]` over the lame factors
/// of the two other coordinates — which only sometimes coincides with the gas area-weighted
/// divergence.
enum OopDiv<'t> {
    /// the other two lame factors are both 1 (cylindrical B_phi: (curl E)_phi = d_z E_r -
    /// d_r E_z), so the operator is the plain unweighted divergence; the gas h_phi = r cell
    /// volume would inject a spurious F_r/r source.
    Plain,
    /// a non-unit lame factor rides the curl as a face weight (spherical: h_theta = r, so
    /// `d_t B_phi = -(1/r)[d_r(r F^r) + d_theta F^theta]`, and the radial part of
    /// `d_t B_theta` is the same `-(1/r) d_r(r F^r)`); the gas r^2 sin(theta) measure would
    /// inject spurious `-F^r/r - cot(theta) F^theta/r` sources.
    Curl(CellGeometryGv<'t>),
}

/// the out-of-plane B components whose curl divergence differs from the gas divergence on a
/// flat (physical-component) chart, each with its operator:
/// - cyl r-z (axes [0,2]) -> B_phi (comp 1), metric-free (Plain).
/// - sph r-theta (axes [0,1]) -> B_phi (comp 2), the (r, 1)-weighted curl on the r dr dtheta
///   measure (Curl).
/// - cyl radial line (axes [0]) -> B_phi (comp 1), metric-free (Plain); B_z keeps the gas
///   divergence, its z-curl `(1/r) d_r(r F^r)` being the r-measure divergence.
/// - sph radial line (axes [0]) -> B_theta and B_phi (comps 1, 2), the r-weighted curl
///   `(1/r) d_r(r F^r)` on the r dr measure (Curl).
/// - cyl r-phi (axes [0,1]) -> B_z: the z-curl `(1/R)[d_R(R F^R) + d_phi F^phi]` is the gas
///   R-measure divergence -> empty (the gas path is already the curl).
/// - cartesian / fully-gridded (3D): empty (plain == gas, or the out-of-plane set is empty).
/// on a curved spacetime every component takes the covariant law: B is stored
/// contravariant and obeys the densitized conservation `d_t(sqrt(gamma) B^i) + d_j(alpha
/// sqrt(gamma) G^j) = 0` — the covariant area-weighted divergence with the lapse weight.
fn flat_oop_divergence<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ncomp: usize,
) -> Vec<(usize, OopDiv<'t>)> {
    match (coords, axes) {
        (Coords::Cylindrical, [0, 2] | [0]) if ncomp > 1 => vec![(1, OopDiv::Plain)],
        (Coords::Spherical, [0, 1]) if ncomp > 2 => vec![(
            2,
            OopDiv::Curl(oop_curl_geometry_sph_rtheta_gv(cx, spacing)),
        )],
        (Coords::Spherical, [0]) => (1..ncomp)
            .map(|c| (c, OopDiv::Curl(oop_curl_geometry_sph_r_gv(cx, spacing))))
            .collect(),
        _ => Vec::new(),
    }
}

/// the per-component induction-flux divergences for the cell-B predictor, GR-lapse-weighted.
/// flat: the gas area-weighted divergence, except the out-of-plane components' curl operators
/// (`flat_oop_divergence`). curved: the covariant `alpha sqrt(gamma)` measure for every
/// component, times the lapse `alpha(centroid)` — the same densitization contract as the gas
/// godunov (the face kernel writes `G = F - (beta^n/alpha) U`, deferring one alpha to the
/// divergence; see `gv_lapse_weight`). flat spacetime elides the weight (bit-identical).
fn bcell_flux_divs_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    ndim: usize,
    comps: &[usize],
    ncomp: usize,
    axes: &[usize],
) -> Vec<Gv<'t>> {
    let (geo, dx) = bcell_godunov_geom(cx, coords, spacetime, spacing, ndim, axes);
    let oop = match spacetime {
        Spacetime::Minkowski => flat_oop_divergence(cx, coords, spacing, axes, ncomp),
        _ => Vec::new(),
    };
    // coordinate-indexed cell centroid for the lapse alpha(x) (matching the gas godunov's
    // convention: gridded axes at their centroids, ungridded slots zero). the curved path
    // always carries a geometry (bcell_godunov_geom), so the centroid exists whenever the
    // lapse is non-unit.
    let coord_centroid: Vec<Gv> = match &geo {
        Some(g) => {
            let mut c = vec![Gv::ZERO; 3];
            for d in 0..ndim {
                c[axes[d]] = g.centroid[d];
            }
            c
        }
        None => Vec::new(),
    };
    let lapse = gv_lapse_weight(cx, coords, spacetime, &coord_centroid);
    // one divergence per requested component (the predictor evaluates only the out-of-plane set),
    // returned in `comps` order.
    comps
        .iter()
        .map(|&c| {
            let div = match oop.iter().find(|(co, _)| *co == c) {
                Some((_, OopDiv::Plain)) => bcell_flux_div_plain_gv(cx, c, ndim, spacing),
                Some((_, OopDiv::Curl(g))) => {
                    bcell_flux_div_gv(cx, c, ndim, &Some(g.clone()), &dx)
                }
                None => bcell_flux_div_gv(cx, c, ndim, &geo, &dx),
            };
            match lapse {
                Some(a) => a * div,
                None => div,
            }
        })
        .collect()
}

/// the out-of-plane (non-CT) magnetic components for a chart: the B-vector slots whose coordinate
/// lies outside the grid axes. the in-plane slots live on staggered faces and are re-derived
/// cell-centered by `bcell_from_bface = interp(bface)`, so the predictor leaves them alone; the
/// complement — the out-of-plane components — live purely at cell centers and are evolved here as
/// conserved variables. cartesian `[0..ndim)` grid -> `[ndim..ncomp)`; cyl r-z (axes [0,2])
/// -> {phi=1}; sph r-theta (axes [0,1]) -> {phi=2}; a fully-gridded 3D chart -> empty.
fn oop_components(ncomp: usize, axes: &[usize]) -> Vec<usize> {
    (0..ncomp).filter(|c| !axes.contains(c)).collect()
}

/// the RMHD cell-B flux predictor (euler): `bcell[c] -= dt*div(bflux_c)`, in-place, for the
/// out-of-plane components (`oop_components`). those are the genuinely cell-centered magnetic
/// slots — stored at cell centers, hence flux-evolved (reduced-dimension MHD) while CT governs the
/// staggered faces. the in-plane components are re-derived by `bcell_from_bface = interp(bface)`
/// and keep that value through this pass: a transient predictor value on them poisons the FOFC/c2p
/// recoverability probe once the magnetic-energy patch is gone. on a fully-gridded chart (3D) the
/// out-of-plane set is empty and the kernel comes out empty — its dispatch is elided at
/// `ndim==ncomp`.
pub fn rmhd_bcell_godunov_euler_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let oop = oop_components(ncomp, axes);
        let bc: Vec<Gv> = oop
            .iter()
            .map(|&c| cx.field(&format!("bc_{c}"), FieldRef::BCell(c as u8)))
            .collect();
        // pin the ndim*|oop| induction-flux inputs in d-outer/c-inner order (the positional dispatch
        // order [bf_0_c, bf_1_c, ..]) before bcell_flux_div_gv reads them (it loops d).
        for d in 0..ndim {
            for &c in &oop {
                gv_register_field(cx, &format!("bf_{d}_{c}"), &format!("bf_{d}_{c}"));
            }
        }
        let dt = cx.scalar("dt");
        let divs = bcell_flux_divs_gv(cx, coords, spacetime, spacing, ndim, &oop, ncomp, axes);
        let writes = (0..oop.len())
            .map(|i| {
                let c = oop[i];
                let bnew = bc[i] - dt * divs[i];
                KernelWrite::new(format!("bc_{c}_new"), format!("bc_{c}"), bnew.node())
            })
            .collect();
        writes
    })
}

/// the RMHD cell-B flux predictor (RK2 stage 2): `bcell[c] = 0.5*(bcell_n[c] + (bcell[c] -
/// dt*div(bflux_c)))`, in-place, for the out-of-plane components (`oop_components`; see the
/// euler predictor). a fully-gridded chart (3D) yields an empty kernel (dispatch elided).
pub fn rmhd_bcell_godunov_rk2_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let oop = oop_components(ncomp, axes);
        let bcn: Vec<Gv> = oop
            .iter()
            .map(|&c| cx.field(&format!("bcn_{c}"), FieldRef::BCellN(c as u8)))
            .collect();
        let bc: Vec<Gv> = oop
            .iter()
            .map(|&c| cx.field(&format!("bc_{c}"), FieldRef::BCell(c as u8)))
            .collect();
        for d in 0..ndim {
            for &c in &oop {
                gv_register_field(cx, &format!("bf_{d}_{c}"), &format!("bf_{d}_{c}"));
            }
        }
        let dt = cx.scalar("dt");
        let half = Gv::from_f64(0.5);
        let divs = bcell_flux_divs_gv(cx, coords, spacetime, spacing, ndim, &oop, ncomp, axes);
        let writes = (0..oop.len())
            .map(|i| {
                let c = oop[i];
                let bc_star = bc[i] - dt * divs[i];
                let bnew = half * (bcn[i] + bc_star);
                KernelWrite::new(format!("bc_{c}_new"), format!("bc_{c}"), bnew.node())
            })
            .collect();
        writes
    })
}

/// the cell-B godunov geometry: curvilinear or curved -> the gv cell geometry (area-weighted
/// div); flat cartesian -> the uniform `dx_d` scalars. a curved cartesian chart (kerr-schild)
/// still carries the (flat-equal) cartesian geometry so the lapse weight has a centroid to
/// evaluate at — its covariant measure `alpha sqrt(gamma) = 1` equals the coordinate volume.
fn bcell_godunov_geom<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    ndim: usize,
    axes: &[usize],
) -> (Option<CellGeometryGv<'t>>, Vec<Gv<'t>>) {
    if coords == Coords::Cartesian && spacetime == Spacetime::Minkowski {
        (
            None,
            // per-cell widths: an unmapped axis reduces to its `dx_d` scalar, a graded one
            // differences its own faces.
            (0..ndim)
                .map(|d| gv_axis_width(cx, d, spacing[d]))
                .collect(),
        )
    } else {
        // axes maps grid axis -> coordinate (identity for sph/3d-cyl; [0,2] for cyl r-z) so the
        // area-weighted divergence uses the right radial axis for the cylindrical metric. a
        // curved spacetime takes the covariant (alpha sqrt(gamma)) measure — the mag rows are
        // densitized conserved laws of the same form as the gas (d_t(sqrt(g) B) + coordinate
        // divergence), exactly like the gas godunov's geometry selection.
        let g = match spacetime {
            Spacetime::Minkowski => cell_geometry_gv(cx, coords, spacing, axes, ndim),
            Spacetime::KerrKS => cell_geometry_covariant_gv(
                cx,
                coords,
                spacing,
                axes,
                ndim,
                Some(cx.scalar("kerr_spin")),
            ),
            _ => cell_geometry_covariant_gv(cx, coords, spacing, axes, ndim, None),
        };
        (Some(g), Vec::new())
    }
}
