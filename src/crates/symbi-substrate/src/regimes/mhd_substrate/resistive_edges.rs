// =============================================================================
// resistive_edges.rs
//
// bind resistive edge kernels for each magnetic mesh layout.
//
// usage:
//   resistive_emf_2d(sim, eta, faces);
// =============================================================================

use super::{CtEdgeMap, ct_edges};
use crate::regimes::substrate_kernels::{
    ScalarBind, bind_by_manifest, ct_role, dispatch_fields_each, geom_scalar, kernel_geom,
    scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{CtEdgeCt, CtFaceCt, CtScratch, FieldBind, Transverse};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// add the 2.5D Cartesian Ohmic resistive edge EMF `eta * J_z` to the out-of-plane edge EMF (the
/// grid-ordered edge map's slot) in place, from the staggered face field on the map's transverse
/// faces. the curl then consumes the augmented EMF, so `bface` picks up the resistive
/// diffusion with no new monopole (`div(curl) = 0`). exec over the edge (efield) domain.
pub(super) fn resistive_emf_2d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
    faces: &[&Field<Sc, D, Mem>],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let id: Vec<f64> = (0..D).map(|d| 1.0 / sim.geom.dx[d]).collect();
    let edge = CtEdgeMap::<D>::grid_ordered(&sim.geom.axes)
        .unwrap_or_else(|e| panic!("resistive_emf_2d: {e}"));
    let (g1, g2) = (edge.g1.index(), edge.g2.index());
    let name = "rmhd_resistive_emf_2d";
    let scalars = scalars_for(name, |bind| {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) if &**s == "eta" => eta,
            ScalarBind::Spec(s) if &**s == "idx" => id[g1],
            ScalarBind::Spec(s) if &**s == "idy" => id[g2],
            ScalarBind::Ref(symbi_ir::ScalarRef::InvDx(ax)) => id[*ax as usize],
            o => panic!("resistive_emf_2d: unexpected scalar {o:?}"),
        })
    });
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(b) {
            Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => faces[g1],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => faces[g2],
            _ => panic!("resistive_emf_2d: unknown manifest slot '{}'", b.name()),
        }
    };
    let (inputs, outputs) = bind_by_manifest(name, slot);
    dispatch_fields_each::<Sc, Mem, D>(
        name,
        mhd.efield[edge.slot].domain(),
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

/// the 3D Cartesian Ohmic resistive edge EMF: for each of the three CT edges, add `eta * J_dir` to
/// that edge's EMF from the two transverse face components, before the curl consumes it. one kernel
/// per edge (the offsets are baked per direction); div-B-clean via the shared curl.
pub(super) fn resistive_emf_3d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
    faces: &[&Field<Sc, D, Mem>],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let id: Vec<f64> = (0..D).map(|d| 1.0 / sim.geom.dx[d]).collect();
    for edge in ct_edges::<D>(&sim.geom.axes) {
        let dir = edge.name_k.index();
        let (g1, g2) = (edge.g1.index(), edge.g2.index());
        let name = format!("rmhd_resistive_emf_3d_{dir}");
        let scalars = scalars_for(&name, |bind| {
            Sc::from_f64(match bind {
                ScalarBind::Spec(s) if &**s == "eta" => eta,
                ScalarBind::Spec(s) if &**s == "id_p1" => id[g1],
                ScalarBind::Spec(s) if &**s == "id_p2" => id[g2],
                o => panic!("resistive_emf_3d: unexpected scalar {o:?}"),
            })
        });
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(b) {
                Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
                Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => faces[g1],
                Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => faces[g2],
                _ => panic!("resistive_emf_3d: unknown manifest slot '{}'", b.name()),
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
}

/// add the 2.5D cylindrical r-z Ohmic resistive edge EMF `eta * J_phi` to the corner `E_phi` (the
/// grid-ordered edge map's slot) in place, from the poloidal face field on the map's transverse
/// faces (`B_r` on the grid-axis-0 faces, `B_z` on the grid-axis-1 faces). `J_phi` is
/// the mimetic adjoint of the cyl-rz induction curl, so once the curl consumes the augmented EMF the
/// resistive operator `-curl(eta J)` is negative-definite (stable Ohmic decay), div-B-clean via the
/// same curl. binds the face-position geom scalars by manifest (log-radial aware), like the curl.
pub(super) fn resistive_emf_cyl_rz<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    eta: f64,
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
    let name = "rmhd_resistive_emf_cyl_rz";
    let scalars = scalars_for(name, |bind| match bind {
        ScalarBind::Spec(s) if &**s == "eta" => Sc::from_f64(eta),
        ScalarBind::Ref(sref) => Sc::from_f64(
            geom_scalar(
                &x_lo_k,
                &dx_k,
                &sim.geom.maps,
                &sim.geom.index_offset,
                *sref,
            )
            .unwrap_or_else(|| panic!("resistive_emf_cyl_rz: unexpected scalar {sref:?}")),
        ),
        o => panic!("resistive_emf_cyl_rz: unexpected scalar {o:?}"),
    });
    let edge = CtEdgeMap::<D>::grid_ordered(&sim.geom.axes)
        .unwrap_or_else(|e| panic!("resistive_emf_cyl_rz: {e}"));
    let (g1, g2) = (edge.g1.index(), edge.g2.index());
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(b) {
            Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => faces[g1],
            Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => faces[g2],
            _ => panic!("resistive_emf_cyl_rz: unknown manifest slot '{}'", b.name()),
        }
    };
    let (inputs, outputs) = bind_by_manifest(name, slot);
    dispatch_fields_each::<Sc, Mem, D>(
        name,
        mhd.efield[edge.slot].domain(),
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}
