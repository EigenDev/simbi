// =============================================================================
// resistive.rs
//
// apply resistivity from the grid or immersed bodies to the edge field.
//
// usage:
//   apply_resistive_emf(sim, eta);
// =============================================================================

use super::resistive_edges::{resistive_emf_2d, resistive_emf_3d, resistive_emf_cyl_rz};
use super::{CtEdgeMap, ct_edges};
use crate::regimes::substrate_kernels::{
    ScalarBind, bind_by_manifest, body_scalar, ct_role, dispatch_fields_each, geom_scalar,
    kernel_geom, mhd_geom_suffix, scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{CtEdgeCt, CtFaceCt, CtScratch, FieldBind, ScalarRef, Transverse};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// dispatch the Ohmic resistive edge EMF `efield += eta * J` for the running chart, where `J` is the
/// mimetic adjoint of the induction curl with respect to the physical dec energy weights. the
/// adjoint is metric-free on every orthogonal chart (the metric lives in the induction curl and
/// the face-area weights and cancels in the transpose), so the plain staggered difference serves
/// 3D cartesian/spherical/cylindrical alike; the 2.5D charts key on the in-plane handedness (cyl
/// r-z is left-handed, its own kernel; the ortho kernel serves cyl r-phi and sph r-theta).
/// explicit limitation, fail-loud (never a hidden floor): any other chart has no adjoint-verified
/// resistive curl, so refuse; silently running as if ideal would drop the resistive term.
pub fn apply_resistive_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let live: Vec<&Field<Sc, D, Mem>> = mhd.bface.b.iter().collect();
    apply_resistive_emf_on::<D, DOF, Mem, Sc>(sim, eta, &live);
}

/// `apply_resistive_emf` with the current read from `faces`, one field per face axis: the live
/// faces, or the stage-entry faces a first-order redo recomputes the stage EMF from
pub fn apply_resistive_emf_on<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
    faces: &[&Field<Sc, D, Mem>],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_geometry::Geometry::{Cartesian, Cylindrical, Spherical};
    let sfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
    match (sim.geom.coords, D) {
        (Cartesian, 2) => resistive_emf_2d::<D, DOF, Mem, Sc>(sim, eta, faces),
        // the resistive J is metric-free for every orthogonal chart (the metric lives in the induction
        // curl + the physical energy weights), so the plain difference curl is the adjoint in 3D
        // cartesian and 3D curvilinear (identity axes -> the cyclic curl is right-handed for all of
        // cartesian / spherical / cylindrical); a geometry-agnostic reference verifies each.
        (Cartesian, 3) | (Spherical, 3) | (Cylindrical, 3) => {
            resistive_emf_3d::<D, DOF, Mem, Sc>(sim, eta, faces)
        }
        // 2.5D: cyl r-z is metric-free in-plane and left-handed (its own kernel); the ortho kernel
        // serves the right-handed cyl r-phi and spherical r-theta.
        (Cylindrical, 2) if sfx == "_cyl_rz" => {
            resistive_emf_cyl_rz::<D, DOF, Mem, Sc>(sim, eta, faces)
        }
        (Cylindrical, 2) if sfx == "_cyl_rphi" => {
            resistive_emf_ortho::<D, DOF, Mem, Sc>(sim, eta, "_cyl_rphi", faces)
        }
        (Spherical, 2) if sfx == "_sph" => {
            resistive_emf_ortho::<D, DOF, Mem, Sc>(sim, eta, "_sph", faces)
        }
        (coords, d) => panic!(
            "resistive MHD (resistivity > 0) has an adjoint-verified resistive curl for the cartesian \
             2.5D/3D, cylindrical r-z/r-phi, spherical r-theta, and 3D spherical/cylindrical charts \
             only; the {coords:?} chart in {d}D (suffix {sfx:?}) is not yet built. use a supported \
             chart or set resistivity = 0."
        ),
    }
}

/// dispatch the covariant orthogonal-chart resistive edge EMF (`rmhd_resistive_emf{sfx}`): the dec
/// codifferential written through the chart's Lamé scale factors, binding the poloidal face field
/// (`b0`/`b1`) + the log-aware face-position geom scalars. serves cyl r-phi and spherical r-theta.
fn resistive_emf_ortho<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
    sfx: &str,
    faces: &[&Field<Sc, D, Mem>],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let (x_lo_k, dx_k) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let name = format!("rmhd_resistive_emf{sfx}");
    let scalars = scalars_for(&name, |bind| match bind {
        ScalarBind::Spec(s) if &**s == "eta" => Sc::from_f64(eta),
        ScalarBind::Ref(sref) => Sc::from_f64(
            geom_scalar(
                &x_lo_k,
                &dx_k,
                &sim.geom.maps,
                &sim.geom.index_offset,
                *sref,
            )
            .unwrap_or_else(|| panic!("resistive_emf_ortho: unexpected scalar {sref:?}")),
        ),
        o => panic!("resistive_emf_ortho: unexpected scalar {o:?}"),
    });
    let edge = CtEdgeMap::<D>::grid_ordered(&sim.geom.axes)
        .unwrap_or_else(|e| panic!("resistive_emf_ortho: {e}"));
    let (g1, g2) = (edge.g1.index(), edge.g2.index());
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(b) {
            Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => faces[g1],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => faces[g2],
            _ => panic!("resistive_emf_ortho: unknown manifest slot '{}'", b.name()),
        }
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    dispatch_fields_each::<Sc, Mem, D>(
        &name,
        mhd.efield[edge.slot].domain(),
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

/// dispatch the immersed-body localized resistive edge EMF for every body running
/// `MagneticSpec::Resistive { eta }`: `eta*chi(x)*J_z` over the body's mask, added in place to the
/// out-of-plane edge EMF at the grid-ordered edge map's slot — the same edge EMF the curl consumes
/// (div-B-clean, dissipation-only). the field threading the body is
/// dissipated; the exterior flux (where `chi = 0`) is untouched. explicit limitation, fail-loud: the
/// masked adjoint J + body-mask SDF are the cartesian 2.5D pair only; a resistive body on any other
/// chart/dimension panics; silently ignoring the coupling would drop the body term.
pub fn body_resistive_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let live: Vec<&Field<Sc, D, Mem>> = mhd.bface.b.iter().collect();
    body_resistive_emf_on::<D, DOF, Mem, Sc>(sim, &live);
}

/// `body_resistive_emf` with the current read from `faces`, one field per face axis: the live
/// faces, or the stage-entry faces a first-order redo recomputes the stage EMF from
/// refuse a magnetized body operator on a graded (log or geometric) axis by name. the resistive
/// body EMF and the magnetic slip take the current, the corner shift and the mask width from the
/// uniform cell width `dx`, which a graded axis does not have
pub(super) fn refuse_graded_axes<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    operator: &str,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    if let Some(maps) = sim.geom.maps.as_ref() {
        for (axis, map) in maps.iter().enumerate() {
            assert!(
                matches!(map, symbi_geometry::AxisMap::Uniform { .. }),
                "{operator} runs on uniformly spaced axes; axis {axis} is graded ({map:?}). use uniform \
                 spacing or drop the magnetic coupling"
            );
        }
    }
}

pub fn body_resistive_emf_on<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    faces: &[&Field<Sc, D, Mem>],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let Some(im) = sim.immersed.as_ref() else {
        return;
    };
    let bodies = &im.bodies;
    for b in 0..bodies.len() {
        let symbi_ib::MagneticSpec::Resistive { eta } = bodies.get(b).spec.magnetic else {
            continue;
        };
        if eta <= 0.0 {
            continue;
        }
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian && (D == 2 || D == 3),
            "MagneticSpec::Resistive (a resistive immersed body) has a masked-adjoint resistive EMF for \
             the cartesian 2.5D and 3D charts only; the {:?} chart in {D}D needs its own body-mask + \
             adjoint pair, not yet built. use a cartesian grid or drop the magnetic coupling.",
            sim.geom.coords
        );
        refuse_graded_axes(sim, "a resistive immersed body (MagneticSpec::Resistive)");
        let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
        // the shared body/geom scalar resolver: the body's eta, the body-0 position (mask center), and
        // the geom scalars (dx_a) the mask + current differences read. reused across every edge.
        let resolve = |bind: &ScalarBind| -> Sc {
            Sc::from_f64(match bind {
                ScalarBind::Spec(s) if &**s == "eta" => eta,
                ScalarBind::Ref(ScalarRef::Body { idx: 0, field }) => {
                    body_scalar::<D>(Some(bodies), b as u8, *field)
                }
                ScalarBind::Ref(other) => geom_scalar(
                    &sim.geom.x_lo,
                    &sim.geom.dx,
                    &sim.geom.maps,
                    &sim.geom.index_offset,
                    *other,
                )
                .unwrap_or_else(|| panic!("body_resistive_emf: unexpected scalar {other:?}")),
                o => panic!("body_resistive_emf: unexpected scalar {o:?}"),
            })
        };
        // the (edge slot, transverse faces, kernel name) list to fill: 2.5D has only the out-of-plane
        // E_z from the two in-plane faces (the chart kernel spells them in grid order); 3D has all
        // three edges, each from its two transverse faces in the cyclic edge frame.
        let edges: Vec<(usize, usize, usize, String)> = if D == 2 {
            let edge = CtEdgeMap::<D>::grid_ordered(&sim.geom.axes)
                .unwrap_or_else(|e| panic!("body_resistive_emf: {e}"));
            vec![(
                edge.slot,
                edge.g1.index(),
                edge.g2.index(),
                "body_resistive_emf_2d".to_string(),
            )]
        } else {
            ct_edges::<D>(&sim.geom.axes)
                .into_iter()
                .map(|edge| {
                    (
                        edge.slot,
                        edge.g1.index(),
                        edge.g2.index(),
                        format!("body_resistive_emf_3d_{}", edge.name_k.index()),
                    )
                })
                .collect()
        };
        for (eslot, g1, g2, name) in edges {
            let scalars = scalars_for(&name, &resolve);
            // slot names differ by dim: the 2.5D kernel binds (ez, bx, by); the 3D kernels bind
            // (emf, b_p1, b_p2) for the edge's two transverse faces.
            let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
                match ct_role(b) {
                    Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[eslot],
                    Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => faces[g1],
                    Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => faces[g2],
                    _ => panic!("body_resistive_emf: unknown manifest slot '{}'", b.name()),
                }
            };
            let (inputs, outputs) = bind_by_manifest(&name, slot);
            dispatch_fields_each::<Sc, Mem, D>(
                &name,
                mhd.efield[eslot].domain(),
                &inputs,
                &outputs,
                &[],
                &scalars,
            );
        }
    }
}
