// =============================================================================
// correction.rs
//
// splice corrected induction fluxes and edge fields into a troubled stage.
//
// usage:
//   fofc_ct_save(sim);
// =============================================================================

use super::{ct_edges, ct_face_curl, fofc_copy_fields};
use crate::regimes::substrate_kernels::{bind_by_manifest, ct_role, dispatch_fields_each};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{CtCellCt, CtEdgeCt, CtFaceCt, CtScratch, FieldBind, FieldRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// FOFC CT save: `bflux -> bflux_ho` (the HO induction flux) + `efield -> efield_ho` (the HO edge
/// EMF), before the first-order redo overwrites them. paired with the bflux splice + emf splice.
pub(crate) fn fofc_ct_save<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let mut pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = Vec::with_capacity(D * DOF + D);
    for d in 0..D {
        for c in 0..DOF {
            pairs.push((&mhd.bflux[d][c], &mhd.bflux_ho[d][c]));
        }
    }
    for e in 0..D {
        pairs.push((&mhd.efield[e], &mhd.efield_ho[e]));
    }
    fofc_copy_fields(&pairs);
}

/// the poynting transfer's fields of a store that enabled it.
fn poynting_fields<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> &symbi_sim::state::PoyntingTransferFields<D, DOF, Mem, Sc>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    sim.fields
        .mhd
        .as_ref()
        .and_then(|mhd| mhd.poynting.as_ref())
        .expect("the poynting energy-flux transfer runs on a store with MhdStaggeredFields::alloc_poynting")
}

/// the poynting energy-flux transfer on the interior faces of every sweep axis
/// (`rmhd_poynting_transfer_{D}d_{dir}`): from the live edge field, induction flux, resolved face
/// field and energy flux, the riemann energy flux to `face_nrg` and the transferred flux in place
/// to `flux.nrg`.
pub(crate) fn poynting_transfer<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let poynting = poynting_fields(sim);
    for dir in 0..D {
        let (incident, _) = ct_face_curl::<D>(dir, &sim.geom.axes);
        let incident = incident.expect("CT energy transport requires incident edges");
        let name = format!("rmhd_poynting_transfer_{D}d_{dir}");
        let energy_flux = sim.fields.flux[dir]
            .nrg_field()
            .expect("the poynting transfer moves the energy flux");
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            match b {
                FieldBind::Ref(FieldRef::FluxMag(c)) => &mhd.bflux[dir][*c as usize],
                FieldBind::Ref(FieldRef::FaceMag(c)) => &poynting.face_mag[dir][*c as usize],
                FieldBind::Ref(FieldRef::FaceNrg) => &poynting.face_nrg[dir],
                FieldBind::Ref(r) if *r == FieldRef::flux_nrg() => energy_flux,
                _ => match ct_role(b) {
                    Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[incident.a],
                    Some(CtScratch::Edge(CtEdgeCt::EmfIncident(t))) => &mhd.efield[incident.of(t)],
                    _ => panic!("poynting_transfer: unknown slot '{}'", b.name()),
                },
            }
        };
        let (inputs, outputs) = bind_by_manifest(&name, slot);
        let faces = sim.geom.interior.extend(dir, 0, 1);
        dispatch_fields_each::<Sc, Mem, D>(&name, &faces, &inputs, &outputs, &[], &[]);
    }
}

/// save the stage's own edge field `efield -> efield_own` ahead of the RK2 average, the edge
/// field the first-order redo keeps on the edges outside its rebuild.
pub(crate) fn save_own_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let poynting = poynting_fields(sim);
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = (0..D)
        .map(|e| (&mhd.efield[e], &poynting.efield_own[e]))
        .collect();
    fofc_copy_fields(&pairs);
}

/// FOFC save of the poynting transfer, after the high-order gas flux save: the resolved face
/// field `face_mag -> face_mag_ho`, and the riemann energy flux `face_nrg -> flux_ho.nrg`, so the
/// gas splice keeps the high-order riemann flux on every face outside the replaced set and the
/// rebuild applies the transfer to it once.
pub(crate) fn fofc_poynting_save<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let poynting = poynting_fields(sim);
    let mut pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = Vec::with_capacity(D * DOF + D);
    for d in 0..D {
        for c in 0..DOF {
            pairs.push((&poynting.face_mag[d][c], &poynting.face_mag_ho[d][c]));
        }
        let saved = sim.workspace.flux_ho[d]
            .nrg_field()
            .expect("the poynting redo saves the energy flux");
        pairs.push((&poynting.face_nrg[d], saved));
    }
    fofc_copy_fields(&pairs);
}

/// FOFC rebuild of the poynting transfer once the redo has recomputed the stage's own edge field
/// from the spliced induction flux and before the RK2 average: the own edge field keeps its
/// high-order value on every edge touching no flagged cell, the resolved face field takes the
/// face rule of the gas splice, and the transfer runs again on every face. a face whose riemann
/// flux, induction flux, resolved field and both edges are the high-order ones reproduces its
/// high-order transferred flux bit for bit.
pub(crate) fn fofc_poynting_rebuild<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let poynting = poynting_fields(sim);
    fofc_emf_splice_from(sim, flag, &poynting.efield_own);
    fofc_splice_face_fields(sim, prefix, flag, &poynting.face_mag, &poynting.face_mag_ho);
    poynting_transfer(sim);
}

/// FOFC: restore the stage-input cell B `bcell <- bcell_stage_input()`, so the cell-B
/// predictor + the recomputed edge EMF read the correct base (matching the high-order
/// stage). the accessor resolves the stage-0 elision: `snapshot_stage` (which captures
/// `bcell -> bcell_stage`) is skipped at the first stage, where `bcell_n` — the
/// step-entry snapshot, never elided — is the stage input; a direct `bcell_stage`
/// read there restores a stale field and the redone EMF leaks energy.
pub(crate) fn fofc_restore_bcell_stage<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let src = sim.bcell_stage_input();
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> =
        (0..DOF).map(|c| (&src[c], &mhd.bcell[c])).collect();
    fofc_copy_fields(&pairs);
}

/// copy the live face field, transverse ghosts included, into the stage-entry snapshot.
pub(crate) fn snapshot_stage_faces<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = (0..D)
        .map(|d| (&mhd.bface[d], &mhd.bface_stage[d]))
        .collect();
    fofc_copy_fields(&pairs);
}

/// FOFC: restore the pre-curl face field `bface <- bface_n`, so the CT redo re-applies the curl
/// exactly once from the spliced edge EMF.
pub(crate) fn fofc_restore_bface_n<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> =
        (0..D).map(|d| (&mhd.bface_n[d], &mhd.bface[d])).collect();
    fofc_copy_fields(&pairs);
}

/// FOFC: splice the induction flux `bflux[d][c] = face_flag ? FO : HO` per axis / B-component, over
/// the axis-`d` interior faces and one face beyond them transversally, the induction mirror of
/// the gas flux splice. FO-on-flagged
/// faces feed the cell-B predictor + the Contact FO edge EMF; HO off the fallback region.
pub(crate) fn fofc_splice_induction<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    fofc_splice_face_fields(sim, prefix, flag, &mhd.bflux, &mhd.bflux_ho);
}

/// FOFC: the face splice `live[d][c] = face_flag ? live : high_order` of a per-axis, per-component
/// face-field group, by the induction-flux splice kernel and over its window. the induction flux
/// and the resolved face field of the poynting transfer splice by the same face rule as the gas
/// flux.
pub(crate) fn fofc_splice_face_fields<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    flag: &Field<Sc, D, Mem>,
    live: &[symbi_sim::state::BfluxFields<D, DOF, Mem, Sc>; D],
    high_order: &[symbi_sim::state::BfluxFields<D, DOF, Mem, Sc>; D],
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use crate::kernels::support::FaceDomain;
    for dir in 0..D {
        let name = format!("{prefix}_fofc_bflux_splice_{D}d_{dir}");
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(b) {
                Some(CtScratch::Cell(CtCellCt::FofcFlag)) => flag,
                Some(CtScratch::Face(CtFaceCt::BFluxFirstOrder(c))) => &live[dir][c.index()],
                Some(CtScratch::Face(CtFaceCt::BFluxHighOrder(c))) => &high_order[dir][c.index()],
                _ => panic!("fofc_splice_face_fields: unknown slot '{}'", b.name()),
            }
        };
        let (inputs, outputs) = bind_by_manifest(&name, slot);
        // the window of the flux sweep: the interior faces and one face beyond them on every
        // transverse axis. the edge EMF on an edge of the interior's boundary reads two
        // transverse faces in that outer column, and they carry the same spliced flux an
        // interior face would, chosen by the flags of their own two cells in the first ghost
        // layer. an edge on a periodic seam, on a tile cut, or against a physical boundary is
        // then corrected by the rule of an interior edge.
        let mut window = sim.geom.interior.face_domain(dir);
        for ax in (0..D).filter(|ax| *ax != dir) {
            window = window.expand(ax, 1);
        }
        dispatch_fields_each::<Sc, Mem, D>(&name, &window, &inputs, &outputs, &[], &[]);
    }
}

/// FOFC: splice the edge EMF `efield[edge] = edge_flag ? E_FO : E_HO` per CT edge, over the edge
/// domain — E_FO is the live Contact/HLL EMF (just recomputed), E_HO the saved `efield_ho`. the edge
/// flag ORs the cell flag over the edge's four incident corner cells (matching the edge-EMF gather).
pub(crate) fn fofc_emf_splice<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    fofc_emf_splice_from(sim, flag, &mhd.efield_ho);
}

/// FOFC: the edge splice `efield[edge] = edge_flag ? efield : high_order` with the high-order
/// edge field taken from `high_order`, by the edge-EMF splice kernel over the edge domain.
pub(crate) fn fofc_emf_splice_from<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
    high_order: &symbi_sim::state::EfieldFields<D, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    for edge in ct_edges::<D>(&sim.geom.axes) {
        let name = format!("fofc_emf_splice_{D}d_{}", edge.name_k.index());
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(b) {
                Some(CtScratch::Cell(CtCellCt::FofcFlag)) => flag,
                Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
                Some(CtScratch::Edge(CtEdgeCt::EmfHighOrder)) => &high_order[edge.slot],
                _ => panic!("fofc_emf_splice_from: unknown slot '{}'", b.name()),
            }
        };
        let (inputs, outputs) = bind_by_manifest(&name, slot);
        dispatch_fields_each::<Sc, Mem, D>(
            &name,
            mhd.efield[edge.slot].domain(),
            &inputs,
            &outputs,
            &[],
            &[],
        );
    }
}
