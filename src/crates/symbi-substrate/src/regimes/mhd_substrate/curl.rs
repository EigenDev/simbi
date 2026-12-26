// =============================================================================
// curl.rs
//
// advance staggered fields from the EMF curl and reconstruct cell fields.
//
// usage:
//   ct_curl(sim, dt);
// =============================================================================

use super::{ct_face_curl, origin_shell_radial_field};
use crate::regimes::substrate_kernels::{
    ScalarBind, bind_by_manifest, ct_role, dispatch_fields_each, geom_scalar, kernel_geom,
    mhd_geom_suffix, scalars_for, spacetime_slug,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{CtEdgeCt, CtFaceCt, CtScratch, FieldBind, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the CT curl `bface -= dt*curl(efield)` per in-plane face axis (`dir`), from that face's incident
/// edge EMFs. cartesian binds the transverse inverse-widths; curvilinear the per-cell geom weights;
/// GR the densitized coordinate lengths + metric scalars. a face with no incident edges (e.g. Bx in
/// 1.5D) is not updated. reads `efield` (whatever is currently there — the HO averaged EMF in the HO
/// path, or the FOFC-spliced EMF in the CT redo), writes `bface` in place. standing apart from
/// `post_godunov` so the FOFC redo can curl the restored `bface_n` from the spliced EMF.
pub fn ct_curl<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let interior = &sim.geom.interior;
    let axes = sim.geom.axes;
    let curvilinear = sim.geom.coords != symbi_geometry::Geometry::Cartesian;
    let sfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
    let st = spacetime_slug(sim.geom.spacetime);
    let (x_lo_k, dx_k) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let id: Vec<f64> = (0..D).map(|d| 1.0 / sim.geom.dx[d]).collect();
    for dir in 0..D {
        let (incident, id_axes) = ct_face_curl::<D>(dir, &axes);
        let Some(incident) = incident else {
            continue;
        };
        // the spacing + spacetime slugs ride the name (uniform flat -> both empty, unchanged): a
        // log-radial grid selects the geometric-mean curl (`_logr`); a curved background adds the
        // densitized-space curl (coordinate lengths + the per-face sqrt(gamma) weight).
        let ct_name = format!("rmhd_ct_curl_{D}d_{dir}{sfx}{st}");
        let scalars: Vec<Sc> = if !st.is_empty() || curvilinear {
            // by manifest (dt + the log-aware grid scalars incl. the per-axis map_kind + the metric
            // mass/spin on GR). manifest-driven so a curvilinear kernel that grew the `map_kind`
            // spacing selector is resolved by name from the manifest; the mass/spin arms
            // are simply never requested by a flat curvilinear kernel's manifest.
            scalars_for(&ct_name, |bind| {
                let ScalarBind::Ref(sref) = bind else {
                    panic!("gr ct curl: unexpected spec scalar {bind:?}");
                };
                match *sref {
                    ScalarRef::Dt => Sc::from_f64(dt),
                    ScalarRef::SchwarzschildMass => Sc::from_f64(
                        sim.geom
                            .spacetime_scalars
                            .iter()
                            .find(|(n, _)| n == "schwarzschild_mass")
                            .map(|(_, v)| *v)
                            .expect("gr ct curl needs schwarzschild_mass"),
                    ),
                    ScalarRef::KerrSpin => Sc::from_f64(
                        sim.geom
                            .spacetime_scalars
                            .iter()
                            .find(|(n, _)| n == "kerr_spin")
                            .map(|(_, v)| *v)
                            .expect("gr ct curl needs kerr_spin"),
                    ),
                    other => Sc::from_f64(
                        geom_scalar(
                            &x_lo_k,
                            &dx_k,
                            &sim.geom.maps,
                            &sim.geom.index_offset,
                            other,
                        )
                        .unwrap_or_else(|| panic!("gr ct curl: unexpected scalar {other:?}")),
                    ),
                }
            })
        } else {
            // flat cartesian curl: metric-free, so no face-position map (no x_lo/dx/map_kind) — just
            // dt + the per-in-plane-axis inverse width.
            let mut s = vec![Sc::from_f64(dt)];
            for &a in &id_axes {
                s.push(Sc::from_f64(id[a]));
            }
            s
        };
        // bind by manifest: slot `b` (the in-place bface) + the incident edges (`e_p1`/`e_p2` in
        // 3D, `ez` in 2.5D) -> this face's actual fields, ordered by the recorded manifest.
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(b) {
                Some(CtScratch::Face(CtFaceCt::BFaceSweep)) => &mhd.bface[dir],
                Some(CtScratch::Edge(CtEdgeCt::EmfIncident(t))) => &mhd.efield[incident.of(t)],
                Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[incident.sole()],
                _ => panic!("rmhd_ct_curl: unknown manifest slot '{}'", b.name()),
            }
        };
        let (inputs, outputs) = bind_by_manifest(&ct_name, slot);
        dispatch_fields_each::<Sc, Mem, D>(
            &ct_name,
            &interior.extend(dir, 0, 1),
            &inputs,
            &outputs,
            &[],
            &scalars,
        );
    }
}

/// whether the zero-area theta faces on the poles of this grid are derived from the ring beside
/// them: a spherical grid on a flat background, whose stored field is the physical component
pub(crate) fn derives_pole_faces<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> bool
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    sim.geom.coords == symbi_geometry::Geometry::Spherical
        && spacetime_slug(sim.geom.spacetime).is_empty()
}

/// the zero-area theta faces on the poles of a flat spherical grid from the azimuthal faces of
/// the cells beside them (`symbi_sim::axis_ring`), on a store holding its rings whole. the curl
/// carries no flux through a pole face, and the polar flux and the face-to-cell average read the
/// value stored there: the faces are derived after the stage's curl and ahead of every fill of
/// their halos
pub(crate) fn derive_pole_faces<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if derives_pole_faces(sim) {
        symbi_sim::axis_ring::derive_whole_pole_faces(sim);
    }
}

/// face->cell B interpolation (the D in-plane components) + magnetic-energy correction, in place on
/// bcell + cons.nrg over the interior. `bcell = interp(bface)` and `nrg += (1/2)(gamma_ij B^i B^j |
/// interp - | bcell_old)` keeps the cell B and the total energy consistent with the CT-updated face
/// field. bind by manifest: the kernel is component-agnostic (positional), each slot mapped to its
/// actual field, axis-role'd, ordered by the recorded manifest: `bf_{c}` (grid face c, the reserved
/// CT face scratch `BFaceComp(c)`) -> `bface[c]`; `bc_{c}` (in-place cell, grid face c carries physical
/// component `axes[c]`) -> `bcell[axes[c]]`. the interpolation leaves the energy untouched: `cons.nrg`
/// already carries the magnetic energy and is conserved by the godunov flux. idempotent: once
/// `bcell == interp(bface)` a second call is the identity, so the gas-only FOFC redo re-runs it to
/// re-attach the consistent cell B onto the FOFC'd gas.
pub fn bcell_from_bface<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let interior = &sim.geom.interior;
    let axes = sim.geom.axes;
    let sfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
    let st = spacetime_slug(sim.geom.spacetime);
    let (x_lo_k, dx_k) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let gr = !st.is_empty();
    let bname = if gr {
        // the GR interpolation: the energy patch contracts through the spatial metric, and the
        // kernel's bc_ indices are physical components (all three enter the contraction).
        format!("rmhd_bcell_from_bface{sfx}{st}_{D}d")
    } else if has_energy {
        format!("rmhd_bcell_from_bface_{D}d")
    } else {
        format!("imhd_bcell_from_bface_{D}d")
    };
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if let Some(CtScratch::Face(CtFaceCt::BFaceComp(c))) = ct_role(b) {
            return &mhd.bface[c.index()];
        }
        if let FieldBind::Ref(symbi_ir::FieldRef::BCell(c)) = b {
            let c = *c as usize;
            return &mhd.bcell[if gr { c } else { axes[c] }];
        }
        panic!(
            "rmhd_bcell_from_bface: unknown manifest slot '{}'",
            b.name()
        );
    };
    let (inputs, outputs) = bind_by_manifest(&bname, slot);
    let bscalars: Vec<Sc> = if gr {
        scalars_for(&bname, |bind| {
            let ScalarBind::Ref(sref) = bind else {
                panic!("gr bcell_from_bface: unexpected spec scalar {bind:?}");
            };
            match *sref {
                ScalarRef::SchwarzschildMass => Sc::from_f64(
                    sim.geom
                        .spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "schwarzschild_mass")
                        .map(|(_, v)| *v)
                        .expect("gr bcell_from_bface needs schwarzschild_mass"),
                ),
                ScalarRef::KerrSpin => Sc::from_f64(
                    sim.geom
                        .spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "kerr_spin")
                        .map(|(_, v)| *v)
                        .expect("gr bcell_from_bface needs kerr_spin"),
                ),
                other => Sc::from_f64(
                    geom_scalar(
                        &x_lo_k,
                        &dx_k,
                        &sim.geom.maps,
                        &sim.geom.index_offset,
                        other,
                    )
                    .unwrap_or_else(|| panic!("gr bcell_from_bface: unexpected scalar {other:?}")),
                ),
            }
        })
    } else {
        Vec::new()
    };
    dispatch_fields_each::<Sc, Mem, D>(&bname, interior, &inputs, &outputs, &[], &bscalars);
    if !gr {
        origin_shell_radial_field(sim);
    }
}
