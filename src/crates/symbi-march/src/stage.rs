// =============================================================================
// stage.rs
//
// shared RK stage order, dispatch gates and the fields each operator reads and writes.
// a driver folds a contiguous span or selects the producers of a separate flux.
//
// usage:
//  let schedule = StageSpan::Whole.schedule();
//  for phase in schedule.phases { /* dispatch the operator */ }
// =============================================================================

mod graph;
mod span;
pub use span::{StageExit, StageSpan, Schedule};

/// the regime-independent data-flow sets a phase reads/writes; the fold
/// asserts (debug) that a phase's reads were produced earlier in the stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FieldSet(u16);

impl FieldSet {
    pub const NONE: Self = FieldSet(0);
    pub const CONS: Self = FieldSet(1 << 0);
    pub const PRIM: Self = FieldSet(1 << 1);
    pub const FLUX: Self = FieldSet(1 << 2);
    pub const USTAGE: Self = FieldSet(1 << 3);
    /// the conserved state at the step's entry, held by the per-step snapshot
    pub const UN: Self = FieldSet(1 << 4);
    /// the recovery's per-cell status
    pub const STATUS: Self = FieldSet(1 << 5);
    /// the per-cell left and right wave speeds a speed pass materializes for a flux fan or an
    /// edge electric field that reads them
    pub const WAVE_SPEEDS: Self = FieldSet(1 << 6);
    /// the edge electric field of the constrained transport
    pub const EMF: Self = FieldSet(1 << 7);
    /// the magnetic field: the staggered faces and the cell field interpolated from them
    pub const MAG: Self = FieldSet(1 << 8);
    /// the resolved transverse field and unmodified face energy from the Riemann solve
    pub const RIEMANN_FACE: Self = FieldSet(1 << 9);
    pub const fn or(self, o: Self) -> Self {
        FieldSet(self.0 | o.0)
    }
    pub const fn contains(self, need: Self) -> bool {
        self.0 & need.0 == need.0
    }
    /// whether the two sets share a field
    pub const fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    /// the fields of the set by name
    pub fn name(self) -> String {
        const NAMES: [(FieldSet, &str); 10] = [
            (FieldSet::CONS, "the conserved state"),
            (FieldSet::PRIM, "the primitives"),
            (FieldSet::FLUX, "the face fluxes"),
            (FieldSet::USTAGE, "the stage-entry snapshot"),
            (FieldSet::UN, "the step-entry snapshot"),
            (FieldSet::STATUS, "the recovery status"),
            (FieldSet::WAVE_SPEEDS, "the wave speeds"),
            (FieldSet::EMF, "the edge electric field"),
            (FieldSet::MAG, "the magnetic field"),
            (FieldSet::RIEMANN_FACE, "the Riemann field and energy flux"),
        ];
        NAMES.iter().filter(|(field, _)| self.meets(*field)).map(|(_, name)| *name).collect::<Vec<_>>().join(" and ")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhaseKind {
    SnapshotStage,
    WaveSpeeds,
    Flux,
    Efield,
    Godunov,
    StageEmf,
    AxisEmf,
    StageCurl,
    SourceApply,
    BodySource,
    C2p,
    Fofc,
    ChiUpdate,
    GhostFill,
}

/// when a phase runs: unconditional, or gated by an additive source overlay /
/// immersed bodies / fofc / the passive scalar.
#[derive(Clone, Copy)]
pub enum Gate {
    Always,
    AdditiveSource,
    Bodies,
    Fofc,
    /// every consumer of the stage-input snapshot.
    StageInputConsumer,
    PassiveScalar,
}

/// the gates of a store's stage
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gates {
    pub additive: bool,
    pub bodies: bool,
    pub fofc: bool,
    pub chi: bool,
    /// the kernel set runs a wave-speed pass: a flux fan or an edge electric field reads the speeds
    pub speeds: bool,
    /// the store carries a magnetic field: the constrained-transport phases run
    pub magnetic: bool,
    /// the store holds edges on a coordinate axis: their rings are reconciled ahead of the curl
    pub rings: bool,
}

impl Gates {
    /// the gates of a gas store: no speed pass, no magnetic field, no axis ring
    pub const fn gas(additive: bool, bodies: bool, fofc: bool, chi: bool) -> Self {
        Self { additive, bodies, fofc, chi, speeds: false, magnetic: false, rings: false }
    }
}

impl Gate {
    /// whether the fold dispatches the phase. speed and magnetic kernels decide
    /// on the store whether that dispatch produces a field.
    #[inline]
    pub fn active(self, gates: Gates) -> bool {
        let Gates { additive, bodies, fofc, chi, .. } = gates;
        match self {
            Gate::Always => true,
            Gate::AdditiveSource => additive,
            Gate::Bodies => bodies,
            Gate::Fofc => fofc,
            // the stage-input snapshot serves every source that evaluates against the state
            // the stage began from, plus the FOFC first-order redo that restarts from it: the
            // additive source pass, the immersed-body pass, and FOFC. an explicit scheme
            // evaluates the flux divergence and every source at one state, so a body run
            // without this snapshot would leave the body reading zeros and applying no force.
            Gate::StageInputConsumer => additive || bodies || fofc,
            Gate::PassiveScalar => chi,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Phase {
    pub name: &'static str,
    pub kind: PhaseKind,
    pub reads: FieldSet,
    pub writes: FieldSet,
    pub gate: Gate,
}

/// the same operator contracts drive the fold and the operand checks.
pub const STAGE_PIPELINE: &[Phase] = &graph::schedule(operators(false));
pub const POYNTING_PIPELINE: &[Phase] = &graph::schedule(operators(true));

/// each access names its incoming version. a disabled writer passes the
/// previous value along the chain. CT energy transport makes the edge
/// solve the last writer of the face flux before the gas update.
const fn operators(transfer: bool) -> [graph::Operator; graph::N] {
    use FieldSet as F;
    use Gate::{AdditiveSource, Always, Bodies, PassiveScalar, StageInputConsumer};
    use PhaseKind::*;
    use graph::{Operator as Op, Origin::{After, Entry}};

    let mut fan = Op::new(Flux, "flux", Always)
        .read(Entry, F::PRIM.or(F::MAG))
        .read(After(WaveSpeeds), F::WAVE_SPEEDS)
        .write(Entry, F::FLUX);
    let mut edge = Op::new(Efield, "efield", Always)
        .read(Entry, F::PRIM.or(F::MAG))
        .read(After(WaveSpeeds), F::WAVE_SPEEDS)
        .read(After(Flux), F::FLUX)
        .write(Entry, F::EMF);
    let transport = if transfer {
        fan = fan.write(Entry, F::RIEMANN_FACE);
        edge = edge.read(After(Flux), F::RIEMANN_FACE).write(After(Flux), F::FLUX);
        After(Efield)
    } else {
        After(Flux)
    };
    // the correction splices first-order faces into the troubled region.
    // a CT redo repeats the energy transfer using the corrected edges.
    let mut correction = Op::new(Fofc, "fofc", Gate::Fofc)
        .read(After(SnapshotStage), F::USTAGE)
        .read(After(C2p), F::STATUS)
        .update(After(C2p), F::PRIM)
        .update(After(BodySource), F::CONS)
        .write(transport, F::FLUX);
    if transfer {
        correction = correction
            .read(transport, F::FLUX)
            .update(After(Flux), F::RIEMANN_FACE)
            .update(After(AxisEmf), F::EMF)
            .write(After(StageCurl), F::MAG);
    }

    [
        Op::new(SnapshotStage, "snapshot_stage", StageInputConsumer)
            .read(Entry, F::CONS)
            .write(Entry, F::USTAGE),
        Op::new(WaveSpeeds, "wave_speeds", Always)
            .read(Entry, F::PRIM.or(F::MAG))
            .write(Entry, F::WAVE_SPEEDS),
        fan,
        edge,
        Op::new(Godunov, "godunov_stage", Always)
            .read(Entry, F::UN.or(F::PRIM))
            .read(transport, F::FLUX)
            .update(Entry, F::CONS),
        // the axis collective reconciles the complete edge field before the curl.
        Op::new(StageEmf, "stage_emf", Always)
            .read(Entry, F::MAG)
            .read(After(Godunov), F::CONS)
            .update(After(Efield), F::EMF),
        Op::new(AxisEmf, "axis_emf", Always)
            .update(After(StageEmf), F::EMF),
        Op::new(StageCurl, "stage_curl", Always)
            .read(After(AxisEmf), F::EMF)
            .update(Entry, F::MAG)
            .update(After(Godunov), F::CONS),
        // both sources evaluate the same stage snapshot. the body work
        // also uses the transported face mass and the advanced gas state.
        Op::new(SourceApply, "source_apply", AdditiveSource)
            .read(After(SnapshotStage), F::USTAGE)
            .write(After(StageCurl), F::CONS),
        Op::new(BodySource, "body_source", Bodies)
            .read(Entry, F::PRIM)
            .read(After(SnapshotStage), F::USTAGE)
            .read(transport, F::FLUX)
            .update(After(SourceApply), F::CONS),
        Op::new(C2p, "c2p", Always)
            .read(After(BodySource), F::CONS)
            .write(Entry, F::PRIM.or(F::STATUS)),
        correction,
        // the dye uses the accepted mass flux and final density.
        Op::new(ChiUpdate, "chi_update", PassiveScalar)
            .read(After(Fofc), F::FLUX)
            .update(After(Fofc), F::CONS.or(F::PRIM)),
        Op::new(GhostFill, "ghost_fill", Always)
            .update(After(ChiUpdate), F::PRIM),
    ]
}

/// whether a face flux that consumes the stage's opening state alone may run ahead of the span
/// that opens a stage: every phase the pipeline places before it leaves the primitives and the
/// magnetic field as they are. a flux whose fan reads the wave speeds waits for the speed pass;
/// the readiness decision declines it (`stage_readiness::ready_at_stage_open`)
pub fn flux_leads_the_stage() -> bool {
    let at = STAGE_PIPELINE.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    let opening = FieldSet::PRIM.or(FieldSet::MAG);
    STAGE_PIPELINE[at].reads.contains(opening) && STAGE_PIPELINE[..at].iter().all(|ph| !ph.writes.meets(opening))
}

/// the phases of `pipeline` that produce an operand of its flux phase: each phase placed ahead
/// of the flux whose writes meet the flux phase's reads, in pipeline order. the selection is one
/// level deep and reads the table alone: a phase whose product only another producer reads is
/// left out (`flux_operand_unmet` names such a chain, and the fold of a flux apart from a stage
/// refuses it), and a producer is listed whatever its gate, its kernel set deciding on the store
/// whether it has work (`KernelSet::wave_speeds` returns at once where no operator reads the
/// speeds). the canonical order holds one producer, the speed pass, which reads the primitives
/// and the magnetic field a recovered store already holds
pub fn flux_operand_phases(pipeline: &[Phase]) -> Vec<&Phase> {
    let at = pipeline.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    pipeline[..at].iter().filter(|ph| ph.writes.meets(pipeline[at].reads)).collect()
}

/// the first producer of a flux operand, in pipeline order, that reads the product of a phase
/// placed ahead of it and left out of the direct selection, with that earlier phase: the direct
/// selection would run the producer over a value its own producer never wrote. `None` on a
/// pipeline whose producers read the state a recovered store already holds, which the
/// canonical order is
pub fn flux_operand_unmet(pipeline: &[Phase]) -> Option<(&Phase, &Phase)> {
    let at = pipeline.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    let direct = |ph: &Phase| ph.writes.meets(pipeline[at].reads);
    pipeline[..at].iter().enumerate().filter(|(_, ph)| direct(ph)).find_map(|(place, ph)| {
        pipeline[..place].iter().find(|earlier| !direct(earlier) && earlier.writes.meets(ph.reads)).map(|earlier| (ph, earlier))
    })
}
