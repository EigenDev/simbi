// =============================================================================
// buffers.rs
//
// copy and splice corrected state and flux buffers.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use crate::kernels::support::FaceDomain;
use super::{
    ConsFieldsGeneric, CtCellCt, CtScratch, Field, FieldBind, FieldRef, FieldStore,
    MemoryStorage, OrderedNumeric, PrimFieldsGeneric, ReductionOp, Scalar, bind_by_manifest,
    coord_suffix, ct_role, dispatch_fields_each, field_reduce, free_payload,
    resolve_body_scalars,
};

/// resolve a FOFC copy/select slot name to its field: `den`/`mom_k`/`nrg` (conserved),
/// `rho`/`vel_k`/`pre` (primitive). regime-generic over the degrees of freedom `DOF`.
pub(crate) fn fofc_comp<'a, const D: usize, const DOF: usize, Mem, Sc>(
    cons: &'a ConsFieldsGeneric<D, DOF, Mem, Sc>,
    prim: &'a PrimFieldsGeneric<D, DOF, Mem, Sc>,
    name: &str,
) -> &'a Field<Sc, D, Mem>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    match name {
        "den" => &cons.den,
        "nrg" => cons.nrg_field().expect("fofc: energy field"),
        "rho" => &prim.rho,
        "pre" => prim.pre_field().expect("fofc: pressure field"),
        s if s.starts_with("mom_") => &cons.mom[s[4..].parse::<usize>().unwrap()],
        s if s.starts_with("vel_") => &prim.vel[s[4..].parse::<usize>().unwrap()],
        o => panic!("fofc_comp: unknown component '{o}'"),
    }
}

/// dispatch the componentwise copy kernel `{prefix}_fofc_{tag}_{D}d` (src `s_*` -> dst `d_*`),
/// over the whole allocated domain (ghosts too, so the first-order reconstruction has valid
/// ghost inputs).
pub(crate) fn fofc_copy<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dof_sfx: &str,
    tag: &str,
    src: (
        &ConsFieldsGeneric<D, DOF, Mem, Sc>,
        &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    ),
    dst: (
        &ConsFieldsGeneric<D, DOF, Mem, Sc>,
        &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    ),
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("{prefix}_fofc_{tag}{dof_sfx}_{D}d");
    // every slot is free scratch spelled `s_{comp}` / `d_{comp}`.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        let s = free_payload("fofc_copy", b);
        if let Some(comp) = s.strip_prefix("s_") {
            fofc_comp(src.0, src.1, comp)
        } else if let Some(comp) = s.strip_prefix("d_") {
            fofc_comp(dst.0, dst.1, comp)
        } else {
            panic!("fofc_copy: unknown slot '{s}'")
        }
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    dispatch_fields_each::<Sc, Mem, D>(&name, &sim.geom.allocated, &inputs, &outputs, &[], &[]);
}

/// the store's one-shot inadmissible candidate: at the correction of (iteration, stage tag) it names,
/// the interior cell's candidate energy becomes the negative of its stage-input energy, a state below
/// the rest-mass energy and so outside the admissible set, with the stage input left admissible as
/// the projection's anchor. the slot is marked fired; a regime without an energy field carries no
/// such cell.
pub(super) fn push_candidate_outside<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, stage: u8)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let mut slot = sim.workspace.inadmissible_once.lock().expect("the inadmissible-candidate slot");
    let Some((iteration, at_stage, cell, fired)) = *slot else { return };
    if fired || (iteration, at_stage) != (sim.iteration, stage) {
        return;
    }
    *slot = Some((iteration, at_stage, cell, true));
    let (Some(candidate), Some(anchor)) = (sim.fields.cons.nrg_field(), sim.stage_input().nrg_field()) else {
        return;
    };
    if !sim.geom.interior.contains(cell) {
        return;
    }
    let anchor_energy = anchor.read_one(cell).expect("the anchor energy transfer").to_f64();
    candidate
        .write_one(cell, Sc::from_f64(-anchor_energy.abs()))
        .expect("the candidate energy transfer");
}

/// dispatch the freeze-tier select kernel `{prefix}_fofc_select_{D}d` over the interior: keep the
/// live spliced first-order conserved (`x_*` = the in-place cons/prim) where physical, else freeze to
/// the stage input (`us_*` = u_stage). the face-based splice already made every kept cell
/// conservative; this handles only the rare cell no flux can update admissibly (the documented
/// single-cell conservation waiver). only the conserved is chosen; the primitive is re-derived by the
/// c2p after the select.
pub fn fofc_select<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dof_sfx: &str,
    u_stage: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    cons: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    prim: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    freeze: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("{prefix}_fofc_select{dof_sfx}_{D}d");
    // the isothermal closure field is the one physical read; every other slot is free scratch:
    // `freeze`, `us_{comp}`, `x_{comp}`.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if matches!(b, FieldBind::Ref(FieldRef::IsoCs2)) {
            return sim.fields.cs2.as_ref().expect("iso.cs2 bound but the run carries no isothermal closure field");
        }
        let s = free_payload("fofc_select", b);
        if s == "freeze" {
            // the FreezeApplied channel: the select reports its own act.
            freeze
        } else if let Some(c) = s.strip_prefix("us_") {
            // the stage-input freeze tier: conserved only (den/mom/nrg); the prim arg is unread.
            fofc_comp(u_stage, prim, c)
        } else if let Some(c) = s.strip_prefix("x_") {
            // the in-place cons: read (spliced first-order) + write (select result), one binding. the
            // prim (x_rho/x_pre) is read-only for the physicality test.
            fofc_comp(cons, prim, c)
        } else {
            panic!("fofc_select: unknown slot '{s}'")
        }
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    dispatch_fields_each::<Sc, Mem, D>(&name, &sim.geom.interior, &inputs, &outputs, &[], &[]);
}

/// the freeze-tier select with the immersed-body source composed inline: the `has_bodies` twin of
/// `fofc_select`. dispatches `{prefix}_fofc_select_with_body{coords}_{D}d`, whose freeze parachute is
/// the stage input evolved by the body source (gravity + accretion) over `dt`, guarded to a physical
/// state — so a frozen cell near a body keeps its body-evolved gravity (the raw pre-body `u_stage` would lose it). field
/// binding is identical to `fofc_select` (us_* stage input, x_* live cons/prim); the body + grid
/// scalars are resolved by the kernel manifest exactly as for the standalone body source.
pub fn fofc_select_with_body<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dt: f64,
    gamma: f64,
    freeze: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the lifted planes carry the azimuthal momentum and bake their own parachute
    let chart = if DOF > D { symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D) } else { coord_suffix(sim.geom.coords) };
    let name = format!("{prefix}_fofc_select_with_body{chart}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    let u_stage = sim.stage_input();
    let cons = &sim.fields.cons;
    let prim = &sim.fields.prim;
    // the isothermal closure field is the one physical read (the parachute's drain and sound
    // speed take the cell's own cs^2); every other slot is free scratch: `freeze`, `us_{comp}`,
    // `x_{comp}`.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if matches!(b, FieldBind::Ref(FieldRef::IsoCs2)) {
            return sim.fields.cs2.as_ref().expect("iso.cs2 bound but the run carries no isothermal closure field");
        }
        let s = free_payload("fofc_select_with_body", b);
        if s == "freeze" {
            // the FreezeApplied channel: the select reports its own act.
            freeze
        } else if let Some(c) = s.strip_prefix("us_") {
            fofc_comp(u_stage, prim, c)
        } else if let Some(c) = s.strip_prefix("x_") {
            fofc_comp(cons, prim, c)
        } else {
            panic!("fofc_select_with_body: unknown slot '{s}'")
        }
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    dispatch_fields_each::<Sc, Mem, D>(&name, &sim.geom.interior, &inputs, &outputs, &[], &scalars);
}

/// materialize the TroubledCell mask into `out` by decoding the authoritative
/// C2pStatus channel over the interior: 1 where the recovery rejected the
/// cell, else 0. the recovery classified this very state (nothing mutates the
/// primitives between the recovery and the fallback pass), so the decode
/// carries the same fact in the splice kernels' encoding.
pub(crate) fn troubled_from_status<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    out: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("fofc_flag_from_status_{D}d");
    dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &sim.geom.interior,
        &[&sim.fields.c2p_error],
        &[out],
        &[],
        &[],
    );
}

/// the number of set cells in a 0/1 interior mask.
pub(crate) fn fofc_flag_count<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    field_reduce(flag, &sim.geom.interior, ReductionOp::Add) as u64
}

/// dispatch the face-based flux splice kernel `{prefix}_fofc_splice_{D}d_{dir}` over the axis-`dir`
/// interior face domain: on each face the live first-order flux (`fo_*` = `fields.flux[dir]`, spliced
/// in place) is kept where either adjacent cell is flagged, else replaced with the saved high-order
/// flux (`ho_*` = `flux_ho[dir]`). the flag is the 0/1 cell field. after all axes are spliced every
/// face carries one flux and the following godunov telescopes conservatively.
pub(crate) fn fofc_splice<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dof_sfx: &str,
    dir: usize,
    flag: &Field<Sc, D, Mem>,
    flux_ho: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("{prefix}_fofc_splice{dof_sfx}_{D}d_{dir}");
    let flux = &sim.fields.flux[dir];
    let prim = &sim.fields.prim;
    // the flag is the reserved CT cell scratch `FofcFlag`; the flux slots are free scratch
    // spelled `fo_{comp}` / `ho_{comp}`.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if ct_role(b) == Some(CtScratch::Cell(CtCellCt::FofcFlag)) {
            return flag;
        }
        let s = free_payload("fofc_splice", b);
        if let Some(c) = s.strip_prefix("fo_") {
            // the live flux buffer: read (first-order) + write (spliced), one in-place binding.
            fofc_comp(flux, prim, c)
        } else if let Some(c) = s.strip_prefix("ho_") {
            fofc_comp(flux_ho, prim, c)
        } else {
            panic!("fofc_splice: unknown slot '{s}'")
        }
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    // the conservative update reads the interior faces. a magnetized run also feeds the mass
    // flux of the faces one column beyond them, on every transverse axis, to the edge EMF of
    // the interior's boundary edges, which upwinds on its sign; the first- and high-order
    // mass fluxes of a face can differ in sign, so there the splice covers the flux sweep's
    // own window and an outer face carries the flux the same face would carry one cell inside.
    let mut window = sim.geom.interior.face_domain(dir);
    if sim.fields.mhd.is_some() {
        for ax in (0..D).filter(|ax| *ax != dir) {
            window = window.expand(ax, 1);
        }
    }
    dispatch_fields_each::<Sc, Mem, D>(&name, &window, &inputs, &outputs, &[], &[]);
}
