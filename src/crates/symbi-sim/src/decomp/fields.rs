// =============================================================================
// fields.rs
//
// select fields and their wire order for each kind of halo exchange.
//
// usage:
//   let fields = prim_fields(store);
// =============================================================================

use super::TROUBLE_REACH;
use crate::atlas::FieldSchema;
use crate::stage::PhaseKind;
use crate::stage_readiness::{StageHalos, gates_of};
use crate::substrate_seam::KernelSet;
use symbi_ir::FieldRef;
use crate::state::FieldStore;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// which field set a cut exchange moves. the steady-state loop exchanges primitives (plus the
/// mhd cell/face fields): the flux stage reconstructs from prim, and its doc's invariant --
/// "cons ghosts are never read by the flux stage" -- is true for every stage of the evolve loop.
/// construction breaks it: seeding a fine level whose coverage touches a cut prolongs the
/// conserved components through the root's cut ghosts, so a decomposed seeding pass must first
/// move the conserved set. one strip computation serves both; only the field list differs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExchangeSet {
    Prim,
    Cons,
}

pub(super) fn exchange_set_fields<
    'a,
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &'a FieldStore<D, DOF, M, Sc>,
    set: ExchangeSet,
) -> Vec<&'a Field<Sc, D, M>> {
    match set {
        ExchangeSet::Prim => prim_fields(store),
        ExchangeSet::Cons => store.fields.cons.exchange_fields(),
    }
}

/// the reconstruction reads primitive and magnetic cell fields together.
fn cell_slots<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> impl Iterator<Item = (FieldRef, &Field<Sc, D, M>)> {
    store.fields.prim.exchange_slots().chain(
        store.fields.mhd.iter().flat_map(|mhd| {
            mhd.bcell.b.iter().enumerate().map(|(ii, field)| (FieldRef::BCell(ii as u8), field))
        }),
    )
}

pub(super) fn prim_fields<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let components = store.fields.mhd.as_ref().map_or(0, |mag| mag.bcell.b.len());
    let mut fields = Vec::with_capacity(DOF + 3 + components);
    fields.extend(cell_slots(store).map(|(_, field)| field));
    fields
}

/// the schema indexes this list directly. the optional correction reads
/// the final slot, so all state positions are independent of its gate.
pub fn plan_fields<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let magnetic = store.fields.mhd.as_ref().map_or(0, |mag| mag.bcell.b.len() + mag.bface.b.len());
    let mut fields = Vec::with_capacity(DOF + 4 + magnetic);
    fields.extend(cell_slots(store).map(|(_, field)| field));
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bface.b.iter());
    }
    fields.push(&store.workspace.fofc_flag);
    fields
}

/// the conserved cell fields a fine level's seed prolongs from: density, momentum, energy
/// when present, and the conserved dye when the run carries one. a plan over
/// `plan_cons_schema` moves them across the cuts at the prime, the one exchange of conserved
/// halos a run makes.
pub fn plan_cons_fields<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let cons = &store.fields.cons;
    let mut fields = vec![&cons.den];
    fields.extend(cons.mom.iter());
    if let Some(nrg) = cons.nrg_field() {
        fields.push(nrg);
    }
    if let Some(chi) = cons.chi_field() {
        fields.push(chi);
    }
    fields
}

/// the schema `plan_cons_fields` realizes
pub fn plan_cons_schema<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> crate::atlas::FieldSchema {
    let mut schema = crate::atlas::FieldSchema::new().cell("den");
    for i in 0..DOF {
        schema = schema.cell(&format!("mom{i}"));
    }
    if store.fields.cons.has_energy() {
        schema = schema.cell("nrg");
    }
    if store.fields.cons.chi.is_some() {
        schema = schema.cell("chi");
    }
    debug_assert_eq!(schema.len(), plan_cons_fields(store).len());
    schema.held_in(Sc::ELEMENT)
}

/// the full exchange for a store without a selected kernel set.
pub fn plan_schema<const D: usize, const DOF: usize, M: MemorySpace, Sc>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> FieldSchema
where
    Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue,
{
    state_schema(store, TROUBLE_REACH)
}

/// bind the active stage operators once at launch. the opening reads
/// establish the minimum cell halo. boundary fills, rollback and parent
/// stencils consume the full state, including any extra allocated layers.
pub fn stage_schema<const D: usize, const DOF: usize, M: MemorySpace, Sc, K>(
    store: &FieldStore<D, DOF, M, Sc>,
    kernels: &K,
) -> Result<FieldSchema, String>
where
    Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue,
    K: KernelSet<D, DOF, M, Sc>,
{
    let reads = StageHalos::derive(
        kernels.stage_pipeline(store),
        gates_of(store, kernels),
        kernels.reconstruction_reach(),
        |kind| match kind {
            PhaseKind::Flux => kernels.flux_inputs(store),
            PhaseKind::Efield => kernels.efield_inputs(store),
            PhaseKind::Godunov => kernels.godunov_inputs(store),
            PhaseKind::StageCurl => kernels.curl_inputs(store),
            PhaseKind::C2p => kernels.c2p_inputs(store),
            _ => None,
        },
    )?;
    let mut schema = state_schema(store, reads.correction);
    schema.minimum_reach = reads.primitives.max(reads.magnetic);
    schema.check_reach(store.geom.ng)?;
    Ok(schema)
}

fn state_schema<const D: usize, const DOF: usize, M: MemorySpace, Sc>(
    store: &FieldStore<D, DOF, M, Sc>,
    correction: usize,
) -> FieldSchema
where
    Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue,
{
    let mut schema = FieldSchema::new();
    for (slot, _) in cell_slots(store) {
        schema = match slot {
            FieldRef::PrimRho => schema.cell("rho"),
            FieldRef::PrimVel(ii) => schema.cell(&format!("v{ii}")),
            FieldRef::PrimPre => schema.cell("pre"),
            FieldRef::PrimChi => schema.cell("chi"),
            FieldRef::BCell(ii) => schema.cell(&format!("b{ii}")),
            _ => unreachable!("unexpected halo cell slot {slot:?}"),
        };
    }
    if let Some(mhd) = store.fields.mhd.as_ref() {
        for dd in 0..mhd.bface.b.len() {
            schema = schema.face(&format!("bface{dd}"), dd as u8);
        }
    }
    if correction > 0 {
        schema = schema.cell_band("fofc_flag", correction as u8);
    }
    schema.held_in(Sc::ELEMENT)
}

/// the schema of a level's band plan: the primitive density and the band equilibria over the
/// one ghost layer beside each cut, the cells a balanced band chain resumes from
pub fn plan_band_schema() -> crate::atlas::FieldSchema {
    crate::atlas::FieldSchema::new()
        .state_band("rho", 1)
        .state_band("band_anchor", 1)
}

/// the fields `plan_band_schema` realizes on a level's store, the band equilibria in `anchor`
pub fn plan_band_fields<'a, const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &'a FieldStore<D, DOF, M, Sc>,
    anchor: &'a Field<Sc, D, M>,
) -> Vec<&'a Field<Sc, D, M>> {
    vec![&store.fields.prim.rho, anchor]
}
