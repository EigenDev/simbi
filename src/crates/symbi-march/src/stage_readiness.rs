// =============================================================================
// stage_readiness.rs
//
// whether a stage operator may run on a store at the moment its stage opens,
// ahead of its place in the stage pipeline, decided from what the operator
// declares it consumes:
// - each input names a field, the part of it read (interior or halo), the
//   version of the value (the one the stage opens with, or the one a named
//   phase of the stage leaves), and the reach of the read into the halo
// - an input of the stage-entry version is in place at the stage's opening
//   when every active phase the pipeline puts ahead of the operator leaves
//   that part of that field as it is; the first phase that writes it is named
// - the store's own facts close the decision: its interior primitives are
//   recovered, and its primitive halo holds the neighbors' values of the
//   exchange that followed the last recovery
// - an operator run at its own place, apart from the span that folds the phases
//   around it, consumes what the store holds there: for each input, the value
//   the last active phase ahead of it left, or the entry value. the step-entry
//   and the stage-entry values of a field are one value at the first stage of a
//   step and two values at every later stage. the stage hook fired as the
//   recovery phase opens may adjust the conserved state, so the recovery's
//   dispatch holds the hook's version of it
// - the table states what a phase writes where it runs. a store's gates say which phases its
//   kernel set runs: a speed pass where a flux fan or an edge electric field reads the wave
//   speeds, the constrained transport on a magnetized store, the ring reconciliation on a store
//   holding edges on a coordinate axis. a phase a store leaves out writes nothing there, so a
//   gas store's plan holds no magnetic phase
// - a ring whose copies lie on several tiles is reconciled across them, between the tiles'
//   complete edge fields and their curls: the curl of such a tile waits for that fact
// - an observation the stage books beside its phases (the wall transport, the extrema of the
//   stage output) declares what it measures in the same terms: the wall transport reads the
//   face fluxes the accepted update used, the corrected ones where the correction runs; the
//   extrema read the conserved state the recovery's hook leaves. the operands of an
//   observation are available wherever the store holds that version of each. where the stage
//   books it also fixes which attempts book it: the wall transport is booked past the
//   correction's decision, so a stage rejected there books none, whether or not its fluxes
//   already stood
// an operator that declares nothing is held in the span.
//
// usage:
//  let inputs = kernels.flux_inputs(store).ok_or(Declined::Undeclared)?;
//  ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs, facts)?;
//  ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &update_inputs, stage)?;
// =============================================================================
use crate::stage::{FieldSet, Phase, PhaseKind};
pub use crate::stage::Gates;

mod halo;
pub use halo::{StageHalos, TROUBLE_REACH};

/// the part of a cell field a read or a write touches
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    Interior,
    Halo,
}

/// which value of a field an operator consumes
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Version {
    /// the value the step opened with
    StepEntry,
    /// the value the stage opens with
    StageEntry,
    /// the value the named phase of this stage leaves
    After(PhaseKind),
    /// the value the stage hook leaves as the named phase opens, ahead of that phase's dispatch
    AfterHook(PhaseKind),
}

/// one input of a stage operator
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageInput {
    pub field: FieldSet,
    pub part: Part,
    pub version: Version,
    /// cells of the halo the read reaches: how far past the tile's own cells and faces an
    /// exchange must have filled. zero where every operand lies on the tile, which a read of
    /// several of the tile's own cells or faces also is (the update reads both faces bounding
    /// a cell); the count says nothing of the operator's stencil within the tile
    pub reach: u8,
}

/// whether a store under `gates` runs `phase`
pub fn performed(phase: &Phase, gates: Gates) -> bool {
    phase.gate.active(gates)
        && match phase.kind {
            PhaseKind::WaveSpeeds => gates.speeds,
            PhaseKind::Efield | PhaseKind::StageEmf | PhaseKind::StageCurl => gates.magnetic,
            PhaseKind::AxisEmf => gates.magnetic && gates.rings,
            _ => true,
        }
}

/// the phases a store under `gates` runs, in the stage order
pub fn performed_phases(pipeline: &[Phase], gates: Gates) -> Vec<&'static str> {
    pipeline.iter().filter(|phase| performed(phase, gates)).map(|phase| phase.name).collect()
}

/// the phases that write `part` of `field` ahead of the operator of kind `kind` on a store under
/// `gates`, in the stage order: the chain of producers whose last link leaves the value the
/// operator consumes
pub fn producers(pipeline: &[Phase], gates: Gates, kind: PhaseKind, field: FieldSet, part: Part) -> Vec<&'static str> {
    let at = pipeline.iter().position(|phase| phase.kind == kind).expect("the pipeline holds the operator's phase");
    pipeline[..at]
        .iter()
        .filter(|phase| performed(phase, gates) && phase.writes.meets(field) && written_part(phase) == part)
        .map(|phase| phase.name)
        .collect()
}

/// each input of the operator of kind `kind` with the chain of phases that produce it ahead of
/// the operator, in words: an input no phase writes is the value the stage opens with
pub fn explain(pipeline: &[Phase], gates: Gates, kind: PhaseKind, inputs: &[StageInput]) -> Vec<String> {
    let at = pipeline.iter().position(|phase| phase.kind == kind).expect("the pipeline holds the operator's phase");
    inputs
        .iter()
        .map(|input| {
            let chain = producers(pipeline, gates, kind, input.field, input.part);
            let part = if input.part == Part::Halo { " halo" } else { "" };
            let from = if chain.is_empty() { "as the stage opens".to_string() } else { format!("after {}", chain.join(" -> ")) };
            format!("{} consumes {}{part} {from}", pipeline[at].name, input.field.name())
        })
        .collect()
}

/// what a store holds as its stage opens
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StoreFacts {
    /// the interior primitives are recovered from the conserved fields
    pub interior_recovered: bool,
    /// the primitive halo holds the neighbors' values exchanged after the last recovery
    pub halo_current: bool,
}

/// why an operator stays at its place in the pipeline
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Declined {
    /// the operator declares no inputs
    Undeclared,
    /// the input is a value a phase of this stage produces
    ProducedInStage(StageInput),
    /// the named phase, ahead of the operator, writes the input
    WrittenAhead(StageInput, &'static str),
    /// the store's interior primitives are yet to be recovered
    InteriorUnrecovered,
    /// the store's primitive halo is behind its neighbors' interiors
    HaloBehind(StageInput),
    /// at the operator's place the store holds another version of the input, the one named
    HoldsOtherVersion(StageInput, Version),
    /// the input is the reconciled edge field of a ring whose copies await their reconciliation
    RingUnreconciled(StageInput),
}

impl Declined {
    /// the refusal in words
    pub fn reason(&self) -> &'static str {
        match self {
            Declined::Undeclared => "a tile's kernel set declares no inputs for its flux",
            Declined::ProducedInStage(_) => "the flux consumes a value a phase of its own stage produces",
            Declined::WrittenAhead(..) => "a phase ahead of the flux writes a field the flux reads",
            Declined::InteriorUnrecovered => "a tile's interior primitives are yet to be recovered",
            Declined::HaloBehind(_) => "a tile's primitive halo is behind its neighbors: the exchange after the last recovery has yet to complete",
            Declined::HoldsOtherVersion(..) => "at an operator's place a tile holds another version of a field than the one the operator declares",
            Declined::RingUnreconciled(_) => "the copies of an axis ring a tile shares await their reconciliation across the tiles",
        }
    }
}

/// the part of its written fields a phase touches: the ghost fill writes the halo, every other
/// phase the interior
fn written_part(phase: &Phase) -> Part {
    if phase.kind == PhaseKind::GhostFill { Part::Halo } else { Part::Interior }
}

/// the version of `part` of `field` a store holds when the operator of kind `kind` runs at its
/// place in `pipeline` under `gates`: the one the last active phase ahead of it left, or the
/// entry value, which for the step snapshot is the step's and for every other field the stage's
pub fn held_before(pipeline: &[Phase], gates: Gates, kind: PhaseKind, field: FieldSet, part: Part) -> Version {
    let at = pipeline.iter().position(|phase| phase.kind == kind).expect("the pipeline holds the operator's phase");
    let hooked = |phase: &Phase| part == Part::Interior && hook_writes_ahead_of(phase.kind).meets(field);
    // the operator's own phase opens with its hook, ahead of the dispatch
    if hooked(&pipeline[at]) {
        return Version::AfterHook(kind);
    }
    for phase in pipeline[..at].iter().rev().filter(|phase| performed(phase, gates)) {
        if phase.writes.meets(field) && written_part(phase) == part {
            return Version::After(phase.kind);
        }
        if hooked(phase) {
            return Version::AfterHook(phase.kind);
        }
    }
    if field == FieldSet::UN { Version::StepEntry } else { Version::StageEntry }
}

/// the fields the stage hook may write as the phase of kind `kind` opens, ahead of that phase's
/// dispatch: the hook before the recovery adjusts the stage's conserved output
fn hook_writes_ahead_of(kind: PhaseKind) -> FieldSet {
    if kind == PhaseKind::C2p { FieldSet::CONS } else { FieldSet::NONE }
}

/// whether a store holding `facts` holds what `inputs` consume of its primitives and its
/// magnetic field, which one exchange moves together, as a stage opens: the part of the opening
/// decision that changes from stage to stage
pub fn holds_at_stage_open(inputs: &[StageInput], facts: StoreFacts) -> Result<(), Declined> {
    for input in inputs.iter().filter(|input| input.field.meets(FieldSet::PRIM.or(FieldSet::MAG))) {
        match input.part {
            Part::Interior if !facts.interior_recovered => return Err(Declined::InteriorUnrecovered),
            Part::Halo if input.reach > 0 && !facts.halo_current => return Err(Declined::HaloBehind(*input)),
            Part::Interior | Part::Halo => {}
        }
    }
    Ok(())
}

/// whether the operator of kind `kind`, consuming `inputs`, may run at its place in `pipeline`
/// at stage `stage` (zero-based) apart from the span that folds the phases around it: every
/// input's declared version is the one the store holds there
pub fn ready_at_its_place(pipeline: &[Phase], gates: Gates, kind: PhaseKind, inputs: &[StageInput], stage: usize) -> Result<(), Declined> {
    let at = pipeline.iter().position(|phase| phase.kind == kind).expect("the pipeline holds the operator's phase");
    for input in inputs {
        assert!(pipeline[at].reads.contains(input.field), "the operator declares an input its phase does not read");
        let held = held_before(pipeline, gates, kind, input.field, input.part);
        // the step opens with its first stage: the two entry values are one there
        let entries = |version| matches!(version, Version::StepEntry | Version::StageEntry);
        let same = input.version == held || (stage == 0 && entries(input.version) && entries(held));
        if !same {
            return Err(Declined::HoldsOtherVersion(*input, held));
        }
    }
    Ok(())
}

/// an observation a stage books beside its phases
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Observation {
    /// the transport through the domain walls, from the face fluxes
    WallTransport,
    /// the lowest density and specific internal energy of the stage output, from the interior
    /// conserved density, momentum and energy
    StageExtremes,
}

impl Observation {
    /// what the observation measures on a store under `gates`: the wall transport the face
    /// fluxes the correction leaves, or the flux phase's where no correction runs; the extrema
    /// the conserved state the recovery's hook leaves, ahead of the recovery
    pub fn inputs(self, gates: Gates) -> Vec<StageInput> {
        let own = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
        match self {
            Observation::WallTransport => vec![own(FieldSet::FLUX, Version::After(if gates.fofc { PhaseKind::Fofc } else { PhaseKind::Flux }))],
            Observation::StageExtremes => vec![own(FieldSet::CONS, Version::AfterHook(PhaseKind::C2p))],
        }
    }

    /// the phase the stage books the observation ahead of: the wall transport once the
    /// correction's place is passed, the extrema between the recovery's hook and its dispatch
    pub fn booked_ahead_of(self) -> PhaseKind {
        match self {
            Observation::WallTransport => PhaseKind::ChiUpdate,
            Observation::StageExtremes => PhaseKind::C2p,
        }
    }
}

/// whether the operands of an observation measuring `inputs` are available ahead of the phase
/// of kind `kind` in `pipeline` on a store under `gates`: the store holds there the declared
/// version of every quantity it measures. ahead of a phase means past that phase's hook. this
/// is the availability of the operands alone. a place is one the observation may be booked at
/// when, besides, the same attempts reach it: a stage that asks for a retry at the correction's
/// place has booked what stands ahead of that place and nothing past it
pub fn operands_available_ahead_of(pipeline: &[Phase], gates: Gates, kind: PhaseKind, inputs: &[StageInput]) -> Result<(), Declined> {
    for input in inputs {
        let held = held_before(pipeline, gates, kind, input.field, input.part);
        if held != input.version {
            return Err(Declined::HoldsOtherVersion(*input, held));
        }
    }
    Ok(())
}

/// an opening face partition supplies the edges that consume its fluxes.
/// a cell speed pass may travel with the edges if it reads the same stage
/// entry and owns the speed scratch. the caller checks spatial support.
pub fn edges_follow_opening_flux(pipeline: &[Phase], gates: Gates, inputs: &[StageInput]) -> bool {
    use FieldSet as F;
    use PhaseKind::{Efield, Flux};

    let Some(at) = pipeline.iter().position(|phase| phase.kind == Efield) else {
        return false;
    };
    let edge = &pipeline[at];
    if !performed(edge, gates) || edge.writes != F::EMF
        || pipeline[..at].iter().any(|ph| performed(ph, gates) && ph.reads.or(ph.writes).meets(F::EMF))
    {
        return false;
    }
    let mut required = F::FLUX.or(F::PRIM).or(F::MAG);
    if gates.speeds {
        let prefix = &pipeline[..at];
        let Some(ii) = prefix.iter().position(|ph| ph.kind == PhaseKind::WaveSpeeds) else {
            return false;
        };
        let speed = &prefix[ii];
        if !performed(speed, gates) || speed.reads != F::PRIM.or(F::MAG)
            || speed.writes != F::WAVE_SPEEDS
            || prefix[..ii].iter().any(|ph| performed(ph, gates)
                && ph.reads.or(ph.writes).meets(F::WAVE_SPEEDS))
        {
            return false;
        }
        required = required.or(F::WAVE_SPEEDS);
    }
    let mut reads = F::NONE;
    for input in inputs {
        let available = match input.version {
            Version::StageEntry => F::PRIM.or(F::MAG),
            Version::After(Flux) => F::FLUX,
            Version::After(PhaseKind::WaveSpeeds) if gates.speeds => F::WAVE_SPEEDS,
            _ => return false,
        };
        if input.part != Part::Interior || !available.contains(input.field) {
            return false;
        }
        reads = reads.or(input.field);
    }
    reads == required
        && operands_available_ahead_of(pipeline, gates, Efield, inputs).is_ok()
}

/// whether the operator of kind `kind`, consuming `inputs`, may run on a store holding `facts`
/// as its stage opens, under the stage order `pipeline` and the store's `gates`
pub fn ready_at_stage_open(pipeline: &[Phase], gates: Gates, kind: PhaseKind, inputs: &[StageInput], facts: StoreFacts) -> Result<(), Declined> {
    let at = pipeline.iter().position(|phase| phase.kind == kind).expect("the pipeline holds the operator's phase");
    for input in inputs {
        assert!(pipeline[at].reads.contains(input.field), "the operator declares an input its phase does not read");
        if input.version != Version::StageEntry {
            return Err(Declined::ProducedInStage(*input));
        }
        let writer = pipeline[..at]
            .iter()
            .filter(|phase| performed(phase, gates))
            .find(|phase| phase.writes.meets(input.field) && written_part(phase) == input.part);
        if let Some(phase) = writer {
            return Err(Declined::WrittenAhead(*input, phase.name));
        }
    }
    holds_at_stage_open(inputs, facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{Gate, STAGE_PIPELINE};

    const READY: StoreFacts = StoreFacts { interior_recovered: true, halo_current: true };
    const INTERIOR: StageInput = StageInput { field: FieldSet::PRIM, part: Part::Interior, version: Version::StageEntry, reach: 0 };
    const HALO: StageInput = StageInput { field: FieldSet::PRIM, part: Part::Halo, version: Version::StageEntry, reach: 2 };
    const FLUX: [StageInput; 2] = [INTERIOR, HALO];

    #[test]
    fn edges_can_follow_the_opening_flux_with_each_required_producer() {
        let gates = Gates { magnetic: true, ..Gates::gas(false, false, true, false) };
        let mag = StageInput { field: FieldSet::MAG, ..INTERIOR };
        let contact = [INTERIOR, mag, HIGH_ORDER];
        assert!(edges_follow_opening_flux(STAGE_PIPELINE, gates, &contact));
        assert!(!edges_follow_opening_flux(STAGE_PIPELINE, gates, &[INTERIOR, mag]));
        let speeds = StageInput {
            field: FieldSet::WAVE_SPEEDS,
            version: Version::After(PhaseKind::WaveSpeeds),
            ..INTERIOR
        };
        let uct = [INTERIOR, mag, HIGH_ORDER, speeds];
        let with_speeds = Gates { speeds: true, ..gates };
        assert!(!edges_follow_opening_flux(STAGE_PIPELINE, gates, &uct));
        assert!(!edges_follow_opening_flux(STAGE_PIPELINE, with_speeds, &contact));
        assert!(edges_follow_opening_flux(STAGE_PIPELINE, with_speeds, &uct));
        assert!(!edges_follow_opening_flux(crate::stage::POYNTING_PIPELINE, gates, &contact));

        let prior = |reads, writes| with_ahead(Phase {
            name: "prior", kind: PhaseKind::SnapshotStage, reads, writes, gate: Gate::Always,
        });
        let speed_observer = prior(FieldSet::WAVE_SPEEDS, FieldSet::NONE);
        assert!(!edges_follow_opening_flux(&speed_observer, with_speeds, &uct));
        let mut extra_input = STAGE_PIPELINE.to_vec();
        let speed = extra_input.iter_mut().find(|ph| ph.kind == PhaseKind::WaveSpeeds).unwrap();
        speed.reads = speed.reads.or(FieldSet::CONS);
        assert!(!edges_follow_opening_flux(&extra_input, with_speeds, &uct));
        for pipeline in [
            prior(FieldSet::EMF, FieldSet::NONE),
            prior(FieldSet::NONE, FieldSet::EMF),
            prior(FieldSet::NONE, FieldSet::MAG),
        ] {
            assert!(!edges_follow_opening_flux(&pipeline, gates, &contact));
        }
    }

    fn every_gate() -> Vec<Gates> {
        (0..16).map(|bits| Gates::gas(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0)).collect()
    }

    /// the stage order with `phase` placed ahead of everything
    fn with_ahead(phase: Phase) -> Vec<Phase> {
        let mut pipeline = vec![phase];
        pipeline.extend(STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }));
        pipeline
    }

    #[test]
    fn the_flux_is_ready_at_the_opening_of_the_canonical_stage_under_every_gate() {
        for gates in every_gate() {
            assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &FLUX, READY), Ok(()), "{gates:?}");
            // the decision the fold made before the inputs were declared: no phase ahead of the
            // flux writes a field its phase reads
            assert!(crate::stage::flux_leads_the_stage());
        }
    }

    #[test]
    fn a_write_to_the_interior_primitives_ahead_of_the_flux_holds_it_at_its_place() {
        let limiter = |gate| Phase { name: "limit_primitives", kind: PhaseKind::ChiUpdate, reads: FieldSet::PRIM, writes: FieldSet::PRIM, gate };
        let pipeline = with_ahead(limiter(Gate::Always));
        for gates in every_gate() {
            assert_eq!(ready_at_stage_open(&pipeline, gates, PhaseKind::Flux, &FLUX, READY), Err(Declined::WrittenAhead(INTERIOR, "limit_primitives")));
        }
        // the write is seen only where its gate is active
        let gated = with_ahead(limiter(Gate::PassiveScalar));
        for gates in every_gate() {
            let expected = if gates.chi { Err(Declined::WrittenAhead(INTERIOR, "limit_primitives")) } else { Ok(()) };
            assert_eq!(ready_at_stage_open(&gated, gates, PhaseKind::Flux, &FLUX, READY), expected, "{gates:?}");
        }
    }

    #[test]
    fn a_ghost_fill_ahead_of_the_flux_holds_it_on_its_halo_input() {
        let pipeline = with_ahead(Phase { name: "early_fill", kind: PhaseKind::GhostFill, reads: FieldSet::PRIM, writes: FieldSet::PRIM, gate: Gate::Always });
        let gates = every_gate()[0];
        assert_eq!(ready_at_stage_open(&pipeline, gates, PhaseKind::Flux, &FLUX, READY), Err(Declined::WrittenAhead(HALO, "early_fill")));
        // an operator reading the interior alone is untouched by a halo write
        assert_eq!(ready_at_stage_open(&pipeline, gates, PhaseKind::Flux, &[INTERIOR], READY), Ok(()));
    }

    #[test]
    fn a_write_to_a_field_the_flux_leaves_unread_changes_nothing() {
        let pipeline = with_ahead(Phase { name: "early_source", kind: PhaseKind::SourceApply, reads: FieldSet::CONS, writes: FieldSet::CONS, gate: Gate::Always });
        for gates in every_gate() {
            assert_eq!(ready_at_stage_open(&pipeline, gates, PhaseKind::Flux, &FLUX, READY), Ok(()));
        }
    }

    #[test]
    fn the_interior_and_the_halo_are_separate_prerequisites() {
        let gates = every_gate()[0];
        let behind = StoreFacts { halo_current: false, ..READY };
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &FLUX, behind), Err(Declined::HaloBehind(HALO)));
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &[INTERIOR], behind), Ok(()));
        let unrecovered = StoreFacts { interior_recovered: false, ..READY };
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &FLUX, unrecovered), Err(Declined::InteriorUnrecovered));
    }

    const U_STAGE: StageInput = StageInput { field: FieldSet::CONS, part: Part::Interior, version: Version::StageEntry, reach: 0 };
    const U_N: StageInput = StageInput { field: FieldSet::UN, part: Part::Interior, version: Version::StepEntry, reach: 0 };
    const HIGH_ORDER: StageInput = StageInput { field: FieldSet::FLUX, part: Part::Interior, version: Version::After(PhaseKind::Flux), reach: 0 };
    const UPDATE: [StageInput; 3] = [U_STAGE, U_N, HIGH_ORDER];

    #[test]
    fn the_update_is_ready_at_its_place_in_the_canonical_stage_at_every_stage_under_every_gate() {
        for gates in every_gate() {
            for stage in 0..3 {
                assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &UPDATE, stage), Ok(()), "{gates:?} stage {stage}");
            }
        }
    }

    #[test]
    fn the_step_entry_and_the_stage_entry_states_are_one_at_the_first_stage_alone() {
        let gates = every_gate()[0];
        // the stage's own conserved state declared as the step's, and the step snapshot as the
        // stage's: each passes where the two coincide and is refused from the second stage on
        let own_as_step = StageInput { version: Version::StepEntry, ..U_STAGE };
        let snapshot_as_stage = StageInput { version: Version::StageEntry, ..U_N };
        for (wrong, held) in [(own_as_step, Version::StageEntry), (snapshot_as_stage, Version::StepEntry)] {
            assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &[wrong, HIGH_ORDER], 0), Ok(()));
            for stage in 1..3 {
                assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &[wrong, HIGH_ORDER], stage), Err(Declined::HoldsOtherVersion(wrong, held)));
            }
        }
    }

    #[test]
    fn the_update_holds_the_high_order_flux_and_the_phases_past_the_correction_the_corrected_one() {
        for gates in every_gate() {
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::Godunov, FieldSet::FLUX, Part::Interior), Version::After(PhaseKind::Flux));
            // the dye update follows the correction and consumes its spliced mass flux
            let past = if gates.fofc { Version::After(PhaseKind::Fofc) } else { Version::After(PhaseKind::Flux) };
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::ChiUpdate, FieldSet::FLUX, Part::Interior), past, "{gates:?}");
            // an update declared on the corrected flux is refused: the correction follows it
            let corrected = StageInput { version: Version::After(PhaseKind::Fofc), ..HIGH_ORDER };
            assert_eq!(
                ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &[U_STAGE, U_N, corrected], 1),
                Err(Declined::HoldsOtherVersion(corrected, Version::After(PhaseKind::Flux)))
            );
        }
    }

    #[test]
    fn a_flux_rewritten_between_the_flux_and_the_update_holds_the_update_in_its_span() {
        let mut pipeline: Vec<Phase> = STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }).collect();
        let at = pipeline.iter().position(|ph| ph.kind == PhaseKind::Godunov).unwrap();
        pipeline.insert(at, Phase { name: "early_splice", kind: PhaseKind::Fofc, reads: FieldSet::FLUX, writes: FieldSet::FLUX, gate: Gate::Always });
        for stage in 0..2 {
            assert_eq!(
                ready_at_its_place(&pipeline, every_gate()[0], PhaseKind::Godunov, &UPDATE, stage),
                Err(Declined::HoldsOtherVersion(HIGH_ORDER, Version::After(PhaseKind::Fofc)))
            );
        }
    }

    #[test]
    fn the_recovery_consumes_the_conserved_state_its_hook_leaves_and_the_correction_its_status() {
        let hooked = StageInput { field: FieldSet::CONS, part: Part::Interior, version: Version::AfterHook(PhaseKind::C2p), reach: 0 };
        for gates in every_gate() {
            for stage in 0..3 {
                assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::C2p, &[hooked], stage), Ok(()), "{gates:?}");
            }
            // a recovery declared on the update's raw output, or on a source's, would run ahead
            // of the hook: it is refused with the version the dispatch holds
            for raw in [PhaseKind::Godunov, PhaseKind::SourceApply, PhaseKind::BodySource] {
                let ahead_of_hook = StageInput { version: Version::After(raw), ..hooked };
                assert_eq!(
                    ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::C2p, &[ahead_of_hook], 1),
                    Err(Declined::HoldsOtherVersion(ahead_of_hook, Version::AfterHook(PhaseKind::C2p)))
                );
            }
            // the correction holds the recovery's status and primitives, and the hook's
            // conserved state
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::Fofc, FieldSet::STATUS, Part::Interior), Version::After(PhaseKind::C2p));
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::Fofc, FieldSet::PRIM, Part::Interior), Version::After(PhaseKind::C2p));
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::Fofc, FieldSet::CONS, Part::Interior), Version::AfterHook(PhaseKind::C2p));
            // a source ahead of the recovery holds what the last active writer left
            let ahead = if gates.additive { Version::After(PhaseKind::SourceApply) } else { Version::After(PhaseKind::Godunov) };
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::BodySource, FieldSet::CONS, Part::Interior), ahead);
        }
    }

    #[test]
    fn the_operands_of_an_observation_are_available_where_the_store_holds_their_versions() {
        for gates in every_gate() {
            let walls = Observation::WallTransport.inputs(gates);
            let extremes = Observation::StageExtremes.inputs(gates);
            // each at the place the stage books it
            assert_eq!(operands_available_ahead_of(STAGE_PIPELINE, gates, Observation::WallTransport.booked_ahead_of(), &walls), Ok(()), "{gates:?}");
            assert_eq!(operands_available_ahead_of(STAGE_PIPELINE, gates, Observation::StageExtremes.booked_ahead_of(), &extremes), Ok(()), "{gates:?}");
            // no phase past the correction writes a face flux: the wall transport may move to the
            // stage's end
            assert_eq!(operands_available_ahead_of(STAGE_PIPELINE, gates, PhaseKind::GhostFill, &walls), Ok(()), "{gates:?}");
            // ahead of the correction the store holds the high-order fluxes, which are the ones
            // measured only where no correction runs. their availability there leaves the
            // booking where it is: the stage decides its retry at the correction's place, and a
            // rejected stage books no wall transport
            let early = operands_available_ahead_of(STAGE_PIPELINE, gates, PhaseKind::Fofc, &walls);
            let expected = if gates.fofc { Err(Declined::HoldsOtherVersion(walls[0], Version::After(PhaseKind::Flux))) } else { Ok(()) };
            assert_eq!(early, expected, "{gates:?}");
            // the recovery leaves the conserved state as its hook left it: the extrema may move
            // past it, up to the phase that next writes the conserved state
            assert_eq!(operands_available_ahead_of(STAGE_PIPELINE, gates, PhaseKind::Fofc, &extremes), Ok(()), "{gates:?}");
            let past_correction = operands_available_ahead_of(STAGE_PIPELINE, gates, PhaseKind::ChiUpdate, &extremes);
            let expected = if gates.fofc { Err(Declined::HoldsOtherVersion(extremes[0], Version::After(PhaseKind::Fofc))) } else { Ok(()) };
            assert_eq!(past_correction, expected, "{gates:?}");
            // ahead of the last source the hook has yet to fire
            let ahead_of_hook = operands_available_ahead_of(STAGE_PIPELINE, gates, PhaseKind::BodySource, &extremes);
            assert!(matches!(ahead_of_hook, Err(Declined::HoldsOtherVersion(input, held)) if input == extremes[0] && held != extremes[0].version), "{gates:?}: {ahead_of_hook:?}");
            // the extrema measure no face flux
            assert!(extremes.iter().all(|input| !input.field.meets(FieldSet::FLUX)));
        }
    }

    #[test]
    fn the_stage_facts_alone_decide_what_a_settled_flux_asks_of_a_stage() {
        assert_eq!(holds_at_stage_open(&FLUX, READY), Ok(()));
        assert_eq!(holds_at_stage_open(&FLUX, StoreFacts { halo_current: false, ..READY }), Err(Declined::HaloBehind(HALO)));
        assert_eq!(holds_at_stage_open(&FLUX, StoreFacts { interior_recovered: false, ..READY }), Err(Declined::InteriorUnrecovered));
    }

    #[test]
    fn an_input_produced_within_the_stage_is_never_ready_at_its_opening() {
        let recovered = StageInput { version: Version::After(PhaseKind::C2p), ..INTERIOR };
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, every_gate()[0], PhaseKind::Flux, &[recovered], READY), Err(Declined::ProducedInStage(recovered)));
    }

    const MAGNETIC: [&str; 5] = ["wave_speeds", "efield", "stage_emf", "axis_emf", "stage_curl"];
    const OWN: fn(FieldSet, Version) -> StageInput = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };

    /// the stage order with the phases of kinds `a` and `b` exchanged
    fn exchanged(a: PhaseKind, b: PhaseKind) -> Vec<Phase> {
        let mut pipeline: Vec<Phase> = STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }).collect();
        let (ia, ib) = (pipeline.iter().position(|ph| ph.kind == a).unwrap(), pipeline.iter().position(|ph| ph.kind == b).unwrap());
        pipeline.swap(ia, ib);
        pipeline
    }

    #[test]
    fn a_gas_store_runs_no_speed_pass_and_no_constrained_transport() {
        for gates in every_gate() {
            let run = performed_phases(STAGE_PIPELINE, gates);
            assert!(MAGNETIC.iter().all(|name| !run.contains(name)), "a gas store runs {run:?}");
            assert!(run.contains(&"flux") && run.contains(&"godunov_stage") && run.contains(&"c2p"));
            // no phase of a gas store produces a wave speed, an edge field or a magnetic field
            for field in [FieldSet::WAVE_SPEEDS, FieldSet::EMF, FieldSet::MAG] {
                assert!(producers(STAGE_PIPELINE, gates, PhaseKind::GhostFill, field, Part::Interior).is_empty());
            }
            // the curl's place leaves a gas store's conserved state to the update and the sources
            assert_eq!(held_before(STAGE_PIPELINE, gates, PhaseKind::SourceApply, FieldSet::CONS, Part::Interior), Version::After(PhaseKind::Godunov));
        }
        let magnetized = Gates { speeds: true, magnetic: true, rings: true, ..Gates::gas(false, false, false, false) };
        let run = performed_phases(STAGE_PIPELINE, magnetized);
        assert!(MAGNETIC.iter().all(|name| run.contains(name)), "the fixture's magnetized store runs {run:?}");
    }

    #[test]
    fn a_flux_whose_fan_reads_the_wave_speeds_waits_for_the_speed_pass() {
        let speeds = OWN(FieldSet::WAVE_SPEEDS, Version::After(PhaseKind::WaveSpeeds));
        let reads_them = [INTERIOR, HALO, speeds];
        let pass = Gates { speeds: true, magnetic: true, ..Gates::gas(false, false, false, false) };
        // at the stage's opening the speeds are yet to be produced
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, pass, PhaseKind::Flux, &reads_them, READY), Err(Declined::ProducedInStage(speeds)));
        // at its place, behind the pass, the flux holds them
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, pass, PhaseKind::Flux, &reads_them, 0), Ok(()));
        assert_eq!(producers(STAGE_PIPELINE, pass, PhaseKind::Flux, FieldSet::WAVE_SPEEDS, Part::Interior), vec!["wave_speeds"]);
        assert_eq!(explain(STAGE_PIPELINE, pass, PhaseKind::Flux, &[speeds]), vec!["flux consumes the wave speeds after wave_speeds"]);
        // a flux placed ahead of the pass holds the speeds the stage opened with
        let early = exchanged(PhaseKind::WaveSpeeds, PhaseKind::Flux);
        assert_eq!(ready_at_its_place(&early, pass, PhaseKind::Flux, &reads_them, 0), Err(Declined::HoldsOtherVersion(speeds, Version::StageEntry)));
        // a set that reads the speeds and runs no pass holds stale ones
        let no_pass = Gates { speeds: false, ..pass };
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, no_pass, PhaseKind::Flux, &reads_them, 0), Err(Declined::HoldsOtherVersion(speeds, Version::StageEntry)));
        // a flux that claims the opening speeds while a pass rewrites them is declined by name
        let claims_opening = OWN(FieldSet::WAVE_SPEEDS, Version::StageEntry);
        assert_eq!(ready_at_stage_open(STAGE_PIPELINE, pass, PhaseKind::Flux, &[claims_opening], READY), Err(Declined::WrittenAhead(claims_opening, "wave_speeds")));
    }

    #[test]
    fn a_flux_with_its_own_fan_opens_the_stage_whether_or_not_another_operator_takes_the_speeds() {
        let own_fan = [INTERIOR, HALO, OWN(FieldSet::MAG, Version::StageEntry)];
        for speeds in [false, true] {
            let gates = Gates { speeds, magnetic: true, ..Gates::gas(false, false, false, false) };
            assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &own_fan, READY), Ok(()));
            assert_eq!(performed_phases(STAGE_PIPELINE, gates).contains(&"wave_speeds"), speeds);
        }
        // the edge field of an upwind method is the operator that takes them
        let upwind = [OWN(FieldSet::FLUX, Version::After(PhaseKind::Flux)), OWN(FieldSet::WAVE_SPEEDS, Version::After(PhaseKind::WaveSpeeds))];
        let gates = Gates { speeds: true, magnetic: true, ..Gates::gas(false, false, false, false) };
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Efield, &upwind, 0), Ok(()));
        assert_eq!(
            explain(STAGE_PIPELINE, gates, PhaseKind::Efield, &upwind),
            vec!["efield consumes the face fluxes after flux", "efield consumes the wave speeds after wave_speeds"]
        );
    }

    #[test]
    fn the_curl_consumes_the_edge_field_the_stage_completes_and_reconciles() {
        let flat = Gates { magnetic: true, ..Gates::gas(false, false, false, false) };
        let polar = Gates { rings: true, ..flat };
        let completed = OWN(FieldSet::EMF, Version::After(PhaseKind::StageEmf));
        let reconciled = OWN(FieldSet::EMF, Version::After(PhaseKind::AxisEmf));
        assert_eq!(producers(STAGE_PIPELINE, flat, PhaseKind::StageCurl, FieldSet::EMF, Part::Interior), vec!["efield", "stage_emf"]);
        assert_eq!(producers(STAGE_PIPELINE, polar, PhaseKind::StageCurl, FieldSet::EMF, Part::Interior), vec!["efield", "stage_emf", "axis_emf"]);
        assert_eq!(
            explain(STAGE_PIPELINE, polar, PhaseKind::StageCurl, &[reconciled]),
            vec!["stage_curl consumes the edge electric field after efield -> stage_emf -> axis_emf"]
        );
        for stage in 0..2 {
            assert_eq!(ready_at_its_place(STAGE_PIPELINE, flat, PhaseKind::StageCurl, &[completed], stage), Ok(()));
            assert_eq!(ready_at_its_place(STAGE_PIPELINE, polar, PhaseKind::StageCurl, &[reconciled], stage), Ok(()));
            // a curl that takes the completed field on a store with axis rings holds the reconciled one
            assert_eq!(
                ready_at_its_place(STAGE_PIPELINE, polar, PhaseKind::StageCurl, &[completed], stage),
                Err(Declined::HoldsOtherVersion(completed, Version::After(PhaseKind::AxisEmf)))
            );
            // a curl placed ahead of the reconciliation holds the completed, unreconciled field
            let early = exchanged(PhaseKind::AxisEmf, PhaseKind::StageCurl);
            assert_eq!(
                ready_at_its_place(&early, polar, PhaseKind::StageCurl, &[reconciled], stage),
                Err(Declined::HoldsOtherVersion(reconciled, Version::After(PhaseKind::StageEmf)))
            );
            // and one placed ahead of the completion holds the ideal field alone
            let earlier = exchanged(PhaseKind::StageEmf, PhaseKind::StageCurl);
            assert_eq!(
                ready_at_its_place(&earlier, flat, PhaseKind::StageCurl, &[completed], stage),
                Err(Declined::HoldsOtherVersion(completed, Version::After(PhaseKind::Efield)))
            );
        }
    }
}
