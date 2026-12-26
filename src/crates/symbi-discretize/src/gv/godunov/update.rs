// =============================================================================
// update.rs
//
// assemble a conservative stage from face fluxes and local sources.
//
// usage:
//   let program = stage.trace(&sources);
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    AdmittedSources, Coords, Dual, FieldRef, GeoSource, Gv, KernelProgram, KernelWrite, KerrKS,
    KerrKSCartesian, KerrKSCylindrical, NodeId, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical, Spacetime, Spacing, Tensor, cell_geometry_covariant_gv,
    cell_geometry_gv, grhd_covariant_source, grmhd_covariant_source, gv_axis_face_at,
    gv_cell_midpoints, gv_divergence, gv_divergence_axisymmetric_torque, gv_divergence_coord,
    gv_geometric_source, gv_lapse_weight, gv_metric_volume_factor_at, gv_ungridded_slot,
    is_cartesian_uniform, planar_vertical_slot, splice_fused_sources_to_contribs, trace_kernel,
};

/// the ssp stage core with an optional per-cell geometric-source multiplier.
///
/// `weighted_geo_source` is reserved for the grmhd fofc replay: the flux divergence,
/// mesh dilution, user sources, and immersed-body operators remain unchanged while the
/// local metric source is multiplied by the typed scratch field. the ordinary stage
/// delegates here with `false`, so its graph and abi are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn godunov_stage_gv_with_fused_bodies_and_geo_weight(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    source: GeoSource,
    sources: &AdmittedSources,
    mag_from_bcell: bool,
    n_bodies: usize,
    weighted_geo_source: bool,
) -> KernelProgram {
    GodunovStage {
        coords, spacetime, spacing, axes, ndim, ncomp, has_energy, source,
        mag_from_bcell, n_bodies, weighted_geo_source,
    }.trace(sources)
}

/// the spatial update and the local operators traced into a single SSP stage.
/// the chart defines the flux divergence. the source splice consumes only
/// programs admitted against the regime's state law.
pub struct GodunovStage<'a> {
    pub coords: Coords,
    pub spacetime: Spacetime,
    pub spacing: &'a [Spacing],
    pub axes: &'a [usize],
    pub ndim: u8,
    pub ncomp: usize,
    pub has_energy: bool,
    pub source: GeoSource,
    /// read the evolved cell magnetic field when forming the stress.
    pub mag_from_bcell: bool,
    /// number of immersed-body slots applied after the SSP combination.
    pub n_bodies: usize,
    /// multiply the metric source by the local correction weight.
    pub weighted_geo_source: bool,
}

impl GodunovStage<'_> {
    pub fn trace(self, sources: &AdmittedSources) -> KernelProgram {
        let Self {
            coords, spacetime, spacing, axes, ndim, ncomp, has_energy, source,
            mag_from_bcell, n_bodies, weighted_geo_source,
        } = self;
        trace_kernel(|cx| {
            let dt = cx.scalar("dt");
            let a0 = cx.scalar("a0");
            let ac = cx.scalar("ac");
            // the SSP source weight. computed as `ac*dt` so it is bit-identical to the standalone
            // `source_apply_gv` pass's `dt` scalar (the driver fills that with `ac*sim.dt` — the same IEEE
            // f64 product). this is what makes `fused == plain godunov + source_apply` bit-exact: the
            // user source rides as a separate post-combine term at this weight; folding it into the
            // `ac*fe` multiply would distribute the rounding differently.
            let ac_dt = ac * dt;
            // flat spacetime: the physical (orthonormal) finite-volume geometry. curved (GR): the
            // covariant geometry — coordinate-form angular face weights (the alpha sqrt(gamma) measure),
            // matching the covariant momentum S_i and the contravariant fluxes v^i; the orthonormal
            // angular weights would leave every theta-direction force on S_theta short by a factor r.
            // radial faces and the volume coincide, so 1D radial GR is bit-identical.
            // a curved spacetime always needs the geometry (the metric position + the alpha sqrt(gamma)
            // densitization measure), even on a cartesian-uniform grid where flat hydro skips it.
            let geo = (!is_cartesian_uniform(coords, spacing) || spacetime != Spacetime::Minkowski)
                .then(|| {
                    match spacetime {
                        Spacetime::Minkowski => {
                            cell_geometry_gv(cx, coords, spacing, axes, ndim as usize)
                        }
                        // spinning kerr: the densitized measure is Sigma sin(theta) — the spin rides the
                        // `kerr_spin` kernel scalar into the face/volume moments.
                        Spacetime::KerrKS => cell_geometry_covariant_gv(
                            cx,
                            coords,
                            spacing,
                            axes,
                            ndim as usize,
                            Some(cx.scalar("kerr_spin")),
                        ),
                        _ => cell_geometry_covariant_gv(cx, coords, spacing, axes, ndim as usize, None),
                    }
                });
            // GR hydro evolves the fully densitized state (gammie et al. 2003; stone et al. 2024 eq. 20):
            // U = sqrt(-g)[rho u^t, T^t_i, -(T^t_t + rho u^t)] with the flux carrying the same measure, so
            // the divergence is plain coordinate differencing with the lapse absorbed into the measure on
            // both sides, the geometry arrives through the pointwise connection source
            // (1/2) sqrt(-g) (d_i g_ab) T^ab, and the energy source is identically zero because the metric
            // is stationary. GR MHD keeps the area-weighted valencia path (its induction and CT seam carry
            // the area-weighted form).
            let densitized =
                spacetime != Spacetime::Minkowski && matches!(source, GeoSource::Hydro { .. });
            assert!(
                !densitized || (sources.is_empty() && n_bodies == 0),
                "a densitized GR state cannot take undensitized user-source or immersed-body rates"
            );
            let rho = cx.field("rho", FieldRef::cons_den());
            let mom: Vec<Gv> = (0..ncomp)
                .map(|k| cx.field(&format!("mom_{k}"), FieldRef::cons_mom(k as u8)))
                .collect();
            // on a curved background the covariant momentum S_i takes its inertial blocks from the
            // covariant stress-energy contraction below (the flat velocity-quadratic inertial treats the
            // components as flat), so the hydro geometric source keeps only its
            // discrete well-balanced pressure form `p (A_hi - A_lo) / V` — which cancels the pressure flux
            // divergence bit-exactly at a uniform-p hydrostatic state, while the analytic pressure block
            // `p d_j ln(alpha sqrt(gamma))` of the contraction cancels only to truncation order.
            // the ideal-MHD stress moves to the covariant contraction on the GR path too — the flat
            // Rmhd curvilinear source would double-count the inertia/tension with the flat contraction
            // for covariant S_i; only the gas-pressure discrete block stays.
            let source_discrete = match (spacetime, source) {
                (Spacetime::Minkowski, s) => s,
                (_, GeoSource::Hydro { .. }) | (_, GeoSource::Rmhd) => {
                    GeoSource::Hydro { inertial: false }
                }
                (_, s) => s,
            };
            // under densitization the whole geometric momentum contribution — pressure block included —
            // arrives through the connection source below, so the discrete area-weighted form is retired.
            let src = (!densitized).then(|| geo.as_ref()).flatten().map(|g| {
                gv_geometric_source(
                    cx,
                    coords,
                    axes,
                    ndim as usize,
                    ncomp,
                    g,
                    source_discrete,
                    &mom,
                    mag_from_bcell,
                )
            });

            let contribs = splice_fused_sources_to_contribs(
                cx,
                coords,
                spacing,
                axes,
                ndim,
                ncomp,
                has_energy,
                &geo,
                Some((rho, &mom)),
                sources.pairs(),
            );

            // the plain forward-euler stage carries the flux divergence + the (well-balanced)
            // geometric source; the user sources ride outside it, added after the combine.
            // `cons_new = a0*u_n + ac*fe`, identical to `godunov_stage_gv`. the homologous-mesh
            // dilution `-mesh_hdil * u` (with `mesh_hdil = ndim * a_dot / a`, the comoving
            // volume-growth rate) rides every conserved law; the static binding mesh_hdil = 0
            // subtracts an exact zero.
            let h_dil = cx.scalar("mesh_hdil");
            // GR densitization (valencia 3+1, static diagonal background): the spatial RHS — the flux
            // divergence + the geometric momentum source — is weighted by the lapse `alpha(x)`. the `u`
            // snapshot and the mesh-dilution term stay unweighted: they are the time / comoving parts.
            // flat spacetime -> `None` -> untouched, bit-identical (see `gv_lapse_weight`).
            // the coordinate-indexed cell centroid (r at slot 0) for the lapse alpha(x); only the
            // curvilinear path carries one (cartesian-uniform geo = None is always minkowski -> unused).
            let coord_centroid: Vec<Gv> = match &geo {
                Some(g) => {
                    // the densitized law's cell average is over the plain coordinate volume, so its metric
                    // sampling point is the arithmetic midpoint; the area-weighted law's average carries
                    // the chart's volume element and reads the volume-weighted centroid.
                    let mid = densitized.then(|| gv_cell_midpoints(cx, spacing, ndim as usize));
                    let mut c = vec![Gv::ZERO; 3];
                    for d in 0..(ndim as usize) {
                        c[axes[d]] = match &mid {
                            Some(m) => m[d],
                            None => g.centroid[d],
                        };
                    }
                    c
                }
                None => Vec::new(),
            };
            assert!(
                spacetime == Spacetime::Minkowski
                    || matches!(source, GeoSource::Rmhd | GeoSource::Hydro { .. }),
                "the GR godunov source carries the perfect-fluid or ideal-MHD stress only"
            );
            // the cell lapse. on the valencia path it weights the spatial RHS; under densitization it is
            // one factor of the measure sqrt(-g) = alpha sqrt(det gamma), and the RHS weight is identically
            // 1 (sqrt(-g) sits on both the state and the flux, so the whole lapse is already placed).
            let cell_lapse = gv_lapse_weight(cx, coords, spacetime, &coord_centroid);
            let lapse = if densitized { None } else { cell_lapse };
            // coordinate-indexed metric position: each gridded coordinate at its centroid, each ungridded
            // coordinate at its chart symmetry default (spherical polar -> pi/2, else 0). a flat spacetime
            // leaves this `None`: its metric is constant, and a cartesian-uniform grid's centroid nodes are
            // absent from the trace.
            let x_cell: Option<Tensor<Gv, 3>> = (spacetime != Spacetime::Minkowski).then(|| {
                Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                    if axes.contains(&c) {
                        coord_centroid[c]
                    } else {
                        gv_ungridded_slot(coords, c)
                    }
                }))
            });
            // the cell measure, evaluated at the metric's full spatial dimension so a reduced grid keeps
            // the suppressed directions' volume element. the state carries sqrt(det gamma), the flux and
            // the connection source carry sqrt(-g) = alpha sqrt(det gamma).
            let sqrt_gamma_cell = densitized.then(|| {
                gv_metric_volume_factor_at(
                    cx,
                    spacetime,
                    coords,
                    x_cell.expect("a curved spacetime has a metric position"),
                )
            });
            let sqrt_neg_g =
                sqrt_gamma_cell.map(|g| cell_lapse.expect("a curved spacetime has a lapse") * g);
            let geodesic = self.geodesic(cx, rho, x_cell, sqrt_gamma_cell, densitized);
            // the connection source is the right side of d_t U + d_j F^j = sqrt(-g)(1/2)(d_i g_ab) T^ab, so
            // it takes the same measure the state and the flux carry.
            let geodesic = match (geodesic, sqrt_neg_g) {
                (Some((s_mom, s_tau)), Some(m)) => Some((s_mom.scale(m), s_tau)),
                (g, _) => g,
            };
            // the well-balanced pressure block of the densitized momentum source.
            //
            // the momentum flux carries sqrt(-g) p delta^j_i, so its divergence contributes
            // p d_i sqrt(-g) + sqrt(-g) d_i p, while the connection source's pressure part is
            // (1/2) sqrt(-g) p g^{ab} d_i g_ab = p d_i sqrt(-g). the two p d_i sqrt(-g) terms cancel
            // analytically, leaving sqrt(-g) d_i p — identically zero at uniform pressure. discrete
            // cancellation requires both sides to use one operator: differencing sqrt(-g) p across the
            // faces on the flux side while taking a pointwise derivative at the center on the source side
            // leaves an O(dx^2) mismatch, the same order as the truncation error, landing on exactly the
            // momentum components.
            //
            // so the pressure block is discretized with the same operator the divergence uses — a face
            // difference of the measure over the coordinate width — and a uniform-p state then cancels the
            // pressure flux divergence bit-exactly. only a gridded coordinate has a pressure gradient.
            let mom_pressure: Option<Vec<Gv>> = densitized.then(|| {
                let p = cx.field("pre", FieldRef::PrimPre);
                // the measure at a face of this cell: the swept coordinate at the face, every other slot
                // where the flux kernel puts it — gridded slots at the cell midpoint, ungridded slots at
                // the chart's symmetry default. taking the raw centroid vector instead would leave an
                // ungridded spherical polar slot at theta = 0, where sin(theta) zeroes the measure and the
                // whole block with it.
                let base = x_cell.expect("a curved spacetime has a metric position");
                let measure_at = |slot: usize, offset: i64| {
                    let d = axes
                        .iter()
                        .position(|&a| a == slot)
                        .expect("a gridded coordinate");
                    let face = gv_axis_face_at(cx, d, spacing[d], offset);
                    let xf: Vec<Gv> = (0..3)
                        .map(|c| if c == slot { face } else { base[c] })
                        .collect();
                    let lapse_f = gv_lapse_weight(cx, coords, spacetime, &xf)
                        .expect("a curved spacetime has a lapse");
                    let xt = Tensor::<Gv, 3>::new(std::array::from_fn(|c| xf[c]));
                    lapse_f * gv_metric_volume_factor_at(cx, spacetime, coords, xt)
                };
                (0..ncomp)
                    .map(|coord| match axes.iter().position(|&c| c == coord) {
                        Some(d) => {
                            let width = gv_axis_face_at(cx, d, spacing[d], 1)
                                - gv_axis_face_at(cx, d, spacing[d], 0);
                            p * (measure_at(coord, 1) - measure_at(coord, 0)) / width
                        }
                        None => Gv::ZERO,
                    })
                    .collect()
            });
            let mom_gravity: Option<Tensor<Gv, 3>> = geodesic.map(|(s_mom, _)| s_mom);
            // the GR geodesic energy source S_tau — the second output of the contraction (gravity's rate
            // of work on the infalling gas). zero on a flat background.
            let nrg_gravity: Option<Gv> = geodesic.map(|(_, s_tau)| s_tau);
            let geo_weight =
                weighted_geo_source.then(|| cx.field("geo_source_weight", FieldRef::Scratch));
            let fe = |u, div, geo_src: Option<_>| {
                let div = match lapse {
                    Some(a) => a * div,
                    None => div,
                };
                let mut r = u - dt * div - dt * (h_dil * u);
                if let Some(s) = geo_src {
                    let s = geo_weight.map_or(s, |w| w * s);
                    let s = match lapse {
                        Some(a) => a * s,
                        None => s,
                    };
                    r = r + dt * s;
                }
                r
            };
            // the densitized law differences the face fluxes in plain coordinates — sqrt(-g) already
            // carries the geometry, so every chart differences with unit weights.
            let divergence = |base: &str| {
                if densitized {
                    gv_divergence_coord(cx, base, ndim, spacing)
                } else {
                    gv_divergence(cx, base, ndim, &geo, spacing)
                }
            };
            let combine = |un, fe| a0 * un + ac * fe;
            // the user sources ride as a separate additive term after the combine: `+ \sum ac*dt*contrib`,
            // accumulated exactly as `source_apply_gv` accumulates it (start from the combine result,
            // `+= ac_dt*contrib` per spec). so the fused kernel equals `plain godunov + the additive pass`,
            // bit-for-bit, fused into one launch (proven by the fused-equivalence test).
            let with_sources = |base, srcs: &[NodeId]| {
                let mut r = base;
                for c in srcs {
                    r = r + ac_dt * cx.gv(*c);
                }
                r
            };

            let u_n_rho = cx.field("u_n_rho", FieldRef::un_den());
            let rho_g = with_sources(
                combine(u_n_rho, fe(rho, divergence("mass_flux"), None)),
                &contribs.den,
            );
            let mut mom_g: Vec<Gv> = Vec::with_capacity(ncomp);
            // the azimuthal momentum of a flat newtonian axisymmetric plane: the torque form, whose
            // telescoping carries the azimuthal geometric source, so that source is dropped
            let azimuthal_slot = (spacetime == Spacetime::Minkowski
                && matches!(source, GeoSource::Hydro { inertial: true })
                && ndim == 2
                && ncomp == 3)
                .then(|| match coords {
                    Coords::Spherical => Some(2),
                    Coords::Cylindrical if axes == [0, 2] => Some(1),
                    _ => None,
                })
                .flatten();
            // the planar disk conserves its vertical momentum: that slot takes a zero geometric source
            let planar_vertical = planar_vertical_slot(spacetime, coords, axes);
            for k in 0..ncomp {
                let u_n_mom = cx.field(&format!("u_n_mom_{k}"), FieldRef::un_mom(k as u8));
                let azimuthal = azimuthal_slot == Some(k);
                let div = if azimuthal {
                    let g = geo.as_ref().expect("an axisymmetric plane carries its cell geometry");
                    gv_divergence_axisymmetric_torque(cx, &format!("mom_flux_{k}"), coords, spacing, g)
                } else {
                    divergence(&format!("mom_flux_{k}"))
                };
                let geo_src = if azimuthal { None } else { src.as_ref().map(|s| s[k]) };
                // every momentum slot carries its covariant geodesic block (gravity + covariant
                // centrifugal, coordinate k of the contraction) on top of the discrete pressure form in
                // geo_src; a suppressed axisymmetric slot's block is identically zero (the metric is
                // independent of phi, so its autodiff tangent vanishes — angular-momentum conservation).
                let mom_src = match mom_gravity {
                    Some(_) if planar_vertical == Some(k) => geo_src,
                    Some(g) => Some(geo_src.map_or(g[k], |s| s + g[k])),
                    None => geo_src,
                };
                // the densitized path's pressure block, in the divergence's own face-difference form.
                let mom_src = match &mom_pressure {
                    Some(pb) => Some(mom_src.map_or(pb[k], |s| s + pb[k])),
                    None => mom_src,
                };
                // valencia covariant storage: the conserved momentum is the covariant S_i = rho h W^2
                // gamma_ij v^j (the metric-aware c2p + flux), and the geodesic source is written for that
                // covariant S_i, so d_t S_i = -alpha div(F) + alpha S — a single, uniform lapse on every
                // conserved law, supplied by the `fe` weight. the lapse enters at one power, matching the
                // contravariant v^n the flux kernel carries (the orthonormal V_rhat would bring an alpha^2
                // asymmetry), and the metric coefficient gamma_ij rides inside S_i, above the densitization.
                mom_g.push(with_sources(
                    combine(u_n_mom, fe(mom[k], div, mom_src)),
                    &contribs.mom[k],
                ));
            }
            // relativistic hydro and MHD on a curved background evolve the covariant (killing) energy ehat,
            // whose flux is the free-index-down `-sqrt(-g)(T^t_t + rho u^t)` current and whose source vanishes
            // on a stationary metric (HARM/AthenaK; docs/covariant_energy.md). RHD builds f_ehat in the regime;
            // RMHD builds it as a linear re-split of the valencia numerical fluxes in the flux kernel (keeping
            // the valencia-native HLLD / CT machinery). both feed the same pure-conservation energy law here.
            let is_covariant_energy = spacetime != Spacetime::Minkowski
                && matches!(source, GeoSource::Hydro { .. } | GeoSource::Rmhd);
            let nrg_g = has_energy.then(|| {
                let nrg = cx.field("nrg", FieldRef::cons_nrg());
                let u_n_nrg = cx.field("u_n_nrg", FieldRef::un_nrg());
                let div = divergence("nrg_flux");
                let stage = if is_covariant_energy {
                    // conservation of the killing energy, d_t(sqrt(gm) ehat) + d_n(sqrt(gm) f_ehat) = 0,
                    // reduced to the code's flat coordinate measure (sqrt(gm) = sqrt(gm_flat)/alpha, static):
                    // d_t ehat + alpha_cell * div_flat(f_ehat/alpha_face) = 0. the flux kernel stores
                    // f_ehat/alpha at the face; the cell lapse rides here through `fe` — the same uniform
                    // lapse every other conserved law takes. the geodesic energy source is identically zero
                    // for the killing energy on a stationary metric (the normal-observer tau carries one),
                    // so this law is pure conservation.
                    fe(nrg, div, None)
                } else {
                    fe(nrg, div, nrg_gravity)
                };
                with_sources(combine(u_n_nrg, stage), &contribs.nrg)
            });

            // immersed-body wrap: `(cons_g + ac_dt*S_grav(cons))*f` with `f = exp(-drain*ac_dt)`. the body
            // contribution is evaluated at the stage input — `rho`/`mom`/`nrg`, which is what this kernel
            // reads `cons` as — and applied to the flux-combined `cons_g`. an explicit scheme evaluates
            // the flux divergence and every source at one state and sums them into one convex update;
            // evaluating the body at the combined state instead would compose two operators sequentially,
            // which is first order in dt at any Runge-Kutta order and leaks internal energy one-signed
            // every stage.
            //
            // that is exactly the two-pass execution order (godunov -> source_apply -> body_source, every
            // stage at weight ac*dt), so the fused sweep stays bit-identical to plain godunov followed by
            // the standalone `body_source` pass: storing cons_g to an f64 buffer and reading it back is
            // exact, so the register-resident cons_g the body reads here equals the memory value the
            // two-pass body reads. gravity is additive and the accretion drain multiplicative, so the body
            // wraps the final nodes, outside the additive `contribs` accumulation.
            // adiabatic (energy) only; the iso body (`body_source_iso_gv`, cs from prim.pre) is a follow-on.
            let (rho_final, mom_final, nrg_final) = if n_bodies > 0 {
                if let Some(nrg_in) = nrg_g {
                    let gamma = cx.scalar("gamma");
                    // the stage input, re-bound: these hash-cons to the same nodes the flux read.
                    let us_nrg = cx.field("nrg", FieldRef::cons_nrg());
                    let (den_b, mom_b, nrg_b, _drain) = crate::gv_immersed::body_applied_gv(
                        cx,
                        rho_g,
                        &mom_g,
                        nrg_in,
                        rho,
                        &mom,
                        us_nrg,
                        ac_dt,
                        gamma,
                        n_bodies,
                        coords,
                        ndim as usize,
                        ncomp,
                        axes,
                        None,
                    );
                    (den_b, mom_b, Some(nrg_b))
                } else {
                    let pre = cx.field("prim_pre", FieldRef::PrimPre);
                    let (den_b, mom_b) = crate::gv_immersed::body_applied_iso_gv(
                        cx,
                        rho_g,
                        &mom_g,
                        rho,
                        &mom,
                        pre,
                        ac_dt,
                        n_bodies,
                        coords,
                        ndim as usize,
                        ncomp,
                        axes,
                    );
                    (den_b, mom_b, None)
                }
            } else {
                (rho_g, mom_g, nrg_g)
            };

            let mut writes = vec![KernelWrite::new(
                "rho",
                FieldRef::cons_den(),
                rho_final.node(),
            )];
            for (k, m) in mom_final.iter().enumerate() {
                writes.push(KernelWrite::new(
                    format!("mom_{k}"),
                    FieldRef::cons_mom(k as u8),
                    m.node(),
                ));
            }
            if let Some(nrg_new) = nrg_final {
                writes.push(KernelWrite::new(
                    "nrg",
                    FieldRef::cons_nrg(),
                    nrg_new.node(),
                ));
            }
            writes
        })
    }

    /// contract the gas or magnetic stress with the metric derivatives at
    /// the cell position. the densitized pressure contribution uses the
    /// same face differences as the momentum flux in the stage update.
    fn geodesic<'t>(
        &self,
        cx: symbi_ir::TraceCx<'t>,
        rho: Gv<'t>,
        x_cell: Option<Tensor<Gv<'t>, 3>>,
        sqrt_gamma_cell: Option<Gv<'t>>,
        densitized: bool,
    ) -> Option<(Tensor<Gv<'t>, 3>, Gv<'t>)> {
        let Self { coords, spacetime, source, ncomp, mag_from_bcell, .. } = *self;
        match spacetime {
            Spacetime::Minkowski => None,
            _ => {
                let mass = Dual::constant(cx.scalar("schwarzschild_mass")); // constant w.r.t. position
                let x = x_cell.expect("a curved spacetime has a metric position");
                // the effective inertia e = rho h W^2 for the covariant stress. reconstructed metric-free
                // as h D^2 / rho_prim (W = D/rho_prim) — independent of the energy variable, so it holds
                // whether the nrg slot stores the valencia tau (RMHD) or the killing energy (RHD, whose
                // stored value differs from D + tau + p). the mass slot is densitized on the GR
                // hydro path, so the baryon density D is recovered as cons_den / sqrt(det gamma).
                let p = cx.field("pre", FieldRef::PrimPre);
                let e = {
                    let prim_rho = cx.field("prim_rho", FieldRef::PrimRho);
                    let gamma_eos = cx.scalar("gamma");
                    let h_enth = Gv::ONE + gamma_eos / (gamma_eos - Gv::ONE) * p / prim_rho;
                    let d_baryon = match sqrt_gamma_cell {
                        Some(g) => rho / g,
                        None => rho,
                    };
                    h_enth * d_baryon * d_baryon / prim_rho
                };
                // the contravariant velocity in coordinate slots (the metric-aware c2p output);
                // spherical GR momentum slots are coordinate-ordered, so slot k == coordinate k.
                // a coordinate beyond the momentum slots carries zero.
                let v = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                    if c < ncomp {
                        cx.field(&format!("prim_v{c}"), FieldRef::PrimVel(c as u8))
                    } else {
                        Gv::ZERO
                    }
                }));
                if matches!(source, GeoSource::Rmhd) {
                    // GRMHD: the ideal-MHD stress in the same contraction. the source takes the
                    // metric-free rest enthalpy density rho_h = rho + Gamma/(Gamma-1) p (it builds
                    // W and b^mu from the harvested gamma internally); B reads the cell field under
                    // the same key convention as the discrete magnetic geo source. the momentum call
                    // takes p = 0 (the gas-pressure block rides the discrete well-balanced form) but
                    // keeps the full magnetic stress — the b^2/2 isotropic block is analytic; the
                    // one-step-residual instrument adjudicates its balance. this path applies on a
                    // static background: the dragging-consistent reconstruction extends to the gas alone.
                    let gamma_eos = cx.scalar("gamma");
                    let prim_rho = cx.field("prim_rho", FieldRef::PrimRho);
                    let rho_h = prim_rho + gamma_eos / (gamma_eos - Gv::ONE) * p;
                    let b = Tensor::<Gv, 3>::new(std::array::from_fn(|k| {
                        if mag_from_bcell {
                            cx.field(&format!("bc_{k}"), FieldRef::BCell(k as u8))
                        } else {
                            cx.field(&format!("prim_b{k}"), &format!("prim.mag[{k}]"))
                        }
                    }));
                    let src_at = |pp| match spacetime {
                        Spacetime::SchwarzschildKS if coords == Coords::Cartesian => {
                            grmhd_covariant_source(
                                &SchwarzschildKSCartesian { mass },
                                x,
                                rho_h,
                                v,
                                pp,
                                b,
                            )
                        }
                        Spacetime::SchwarzschildKS if coords == Coords::Cylindrical => {
                            grmhd_covariant_source(
                                &SchwarzschildKSCylindrical { mass },
                                x,
                                rho_h,
                                v,
                                pp,
                                b,
                            )
                        }
                        Spacetime::SchwarzschildKS => {
                            grmhd_covariant_source(&SchwarzschildKS { mass }, x, rho_h, v, pp, b)
                        }
                        Spacetime::KerrKS if coords == Coords::Cartesian => {
                            // cartesian spinning kerr: the rank-1 kerr-schild metric at the full
                            // cartesian position; derivatives ride the same autodiff Dual pass.
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grmhd_covariant_source(
                                &KerrKSCartesian { mass, spin },
                                x,
                                rho_h,
                                v,
                                pp,
                                b,
                            )
                        }
                        Spacetime::KerrKS if coords == Coords::Cylindrical => {
                            // cylindrical spinning kerr: the rank-1 update on the diag(1, R^2, 1)
                            // base at the full (R, phi, z) position; same autodiff Dual pass.
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grmhd_covariant_source(
                                &KerrKSCylindrical { mass, spin },
                                x,
                                rho_h,
                                v,
                                pp,
                                b,
                            )
                        }
                        Spacetime::KerrKS => {
                            // the generic covariant stress contraction S_j = (1/2) T^{mu nu} d_j g_{mu nu}
                            // with the EM stress; the non-diagonal kerr metric enters through the
                            // autodiff Dual pass alone, which keeps the contraction generic.
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grmhd_covariant_source(&KerrKS { mass, spin }, x, rho_h, v, pp, b)
                        }
                        Spacetime::Minkowski => unreachable!("flat handled above"),
                    };
                    let (s_mom, _) = src_at(Gv::ZERO);
                    let (_, s_tau) = src_at(p);
                    Some((s_mom, s_tau))
                } else {
                    let src_at = |pp| match spacetime {
                        Spacetime::SchwarzschildKS if coords == Coords::Cartesian => {
                            grhd_covariant_source(&SchwarzschildKSCartesian { mass }, x, e, v, pp)
                        }
                        Spacetime::SchwarzschildKS if coords == Coords::Cylindrical => {
                            grhd_covariant_source(&SchwarzschildKSCylindrical { mass }, x, e, v, pp)
                        }
                        Spacetime::SchwarzschildKS => {
                            grhd_covariant_source(&SchwarzschildKS { mass }, x, e, v, pp)
                        }
                        Spacetime::KerrKS if coords == Coords::Cartesian => {
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grhd_covariant_source(&KerrKSCartesian { mass, spin }, x, e, v, pp)
                        }
                        Spacetime::KerrKS if coords == Coords::Cylindrical => {
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grhd_covariant_source(&KerrKSCylindrical { mass, spin }, x, e, v, pp)
                        }
                        Spacetime::KerrKS => {
                            let spin = Dual::constant(cx.scalar("kerr_spin"));
                            grhd_covariant_source(&KerrKS { mass, spin }, x, e, v, pp)
                        }
                        Spacetime::Minkowski => unreachable!("flat handled above"),
                    };
                    if densitized {
                        // the momentum call takes p = 0: the pressure block rides the discrete
                        // well-balanced form below, exactly as it does on the flat curvilinear path.
                        // the free-index-down energy source vanishes on a stationary metric.
                        let (s_mom, _) = src_at(Gv::ZERO);
                        Some((s_mom, Gv::ZERO))
                    } else {
                        let (s_mom, _) = src_at(Gv::ZERO);
                        let (_, s_tau) = src_at(p);
                        Some((s_mom, s_tau))
                    }
                }
            }
        }
    }
}
