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
    pub fn contains(self, need: Self) -> bool {
        self.0 & need.0 == need.0
    }
    /// whether the two sets share a field
    pub fn meets(self, other: Self) -> bool {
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

pub struct Phase {
    pub name: &'static str,
    pub kind: PhaseKind,
    pub reads: FieldSet,
    pub writes: FieldSet,
    pub gate: Gate,
}

/// the canonical stage order shared by every driver.
pub const STAGE_PIPELINE: &[Phase] = &PHASES;

/// the CT solve consumes the Riemann data and rewrites face energy
/// from the same edge field that enters the curl. a first-order correction
/// repeats the transfer on the spliced faces and edges.
pub const POYNTING_PIPELINE: &[Phase] = &{
    let mut phases = PHASES;
    let mut ii = 0;
    while ii < phases.len() {
        let phase = &mut phases[ii];
        match phase.kind {
            PhaseKind::Flux => phase.writes = phase.writes.or(FieldSet::RIEMANN_FACE),
            PhaseKind::Efield => {
                phase.reads = phase.reads.or(FieldSet::RIEMANN_FACE);
                phase.writes = phase.writes.or(FieldSet::FLUX);
            }
            PhaseKind::Fofc => {
                phase.reads = phase.reads.or(FieldSet::RIEMANN_FACE).or(FieldSet::EMF).or(FieldSet::FLUX);
                phase.writes = phase.writes.or(FieldSet::EMF).or(FieldSet::MAG).or(FieldSet::RIEMANN_FACE);
            }
            _ => {}
        }
        ii += 1;
    }
    phases
};

const PHASES: [Phase; 14] = [
    Phase {
        name: "snapshot_stage",
        kind: PhaseKind::SnapshotStage,
        reads: FieldSet::CONS,
        writes: FieldSet::USTAGE,
        gate: Gate::StageInputConsumer,
    },
    Phase {
        name: "wave_speeds",
        kind: PhaseKind::WaveSpeeds,
        reads: FieldSet::PRIM.or(FieldSet::MAG),
        // on a store whose kernel set runs a speed pass (`KernelSet::runs_speed_pass`)
        writes: FieldSet::WAVE_SPEEDS,
        gate: Gate::Always,
    },
    Phase {
        name: "flux",
        kind: PhaseKind::Flux,
        // the primitives and the magnetic field the stage opens with, and the wave speeds where
        // the solver's fan reads them; a kernel set's declaration names which it consumes
        reads: FieldSet::PRIM.or(FieldSet::MAG).or(FieldSet::WAVE_SPEEDS),
        writes: FieldSet::FLUX,
        gate: Gate::Always,
    },
    Phase {
        name: "efield",
        kind: PhaseKind::Efield,
        // the ideal edge electric field from the induction fluxes and the stage's state, its
        // upwind coefficients from the wave speeds where the method reads them
        reads: FieldSet::FLUX.or(FieldSet::PRIM).or(FieldSet::MAG).or(FieldSet::WAVE_SPEEDS),
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "godunov_stage",
        kind: PhaseKind::Godunov,
        // the shu-osher update a0*u_n + ac*fe(cons): the step-entry snapshot, the stage's own
        // conserved state, the face fluxes, and the primitives a geometric source reads
        reads: FieldSet::CONS.or(FieldSet::FLUX).or(FieldSet::UN).or(FieldSet::PRIM),
        writes: FieldSet::CONS,
        gate: Gate::Always,
    },
    // the constrained-transport update in three phases: the stage's complete edge EMF, the
    // edges on a coordinate axis reconciled to one value per ring, then the curl. a driver
    // holding a ring over several tiles folds the stage apart at the reconciliation and
    // reconciles across its tiles in between.
    Phase {
        name: "stage_emf",
        kind: PhaseKind::StageEmf,
        // the resistive current from the live faces, added to the ideal field in place
        reads: FieldSet::CONS.or(FieldSet::EMF).or(FieldSet::MAG),
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "axis_emf",
        kind: PhaseKind::AxisEmf,
        // on a store holding edges on a coordinate axis
        reads: FieldSet::EMF,
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "stage_curl",
        kind: PhaseKind::StageCurl,
        // the faces from the curl of the edge field, the cell field from the faces, and the
        // energy carrying the cell field's magnetic part
        reads: FieldSet::CONS.or(FieldSet::EMF).or(FieldSet::MAG),
        writes: FieldSet::MAG.or(FieldSet::CONS),
        gate: Gate::Always,
    },
    Phase {
        name: "source_apply",
        kind: PhaseKind::SourceApply,
        reads: FieldSet::USTAGE,
        writes: FieldSet::CONS,
        gate: Gate::AdditiveSource,
    },
    Phase {
        name: "body_source",
        kind: PhaseKind::BodySource,
        // ustage because the body contribution is evaluated at the stage input, the state this
        // stage's flux divergence was also evaluated at, and applied to the advanced cons. an
        // explicit scheme sums the flux and every source over one state; evaluating a complete
        // source operator on an already-advanced state composes them sequentially instead, which
        // is first order in dt at any Runge-Kutta order. flux because a static potential's energy
        // work on an axisymmetric plane reads this stage's face mass flux.
        reads: FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::USTAGE).or(FieldSet::FLUX),
        writes: FieldSet::CONS,
        gate: Gate::Bodies,
    },
    Phase {
        name: "c2p",
        kind: PhaseKind::C2p,
        reads: FieldSet::CONS,
        writes: FieldSet::PRIM.or(FieldSet::STATUS),
        gate: Gate::Always,
    },
    // first-order flux correction: redo any zone whose high-order c2p went
    // unphysical with a first-order update from the stage input; host-gated
    // internally on the failure reduction.
    Phase {
        name: "fofc",
        kind: PhaseKind::Fofc,
        // the correction's decision reads the status the recovery left
        reads: FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::USTAGE).or(FieldSet::STATUS),
        // the redo splices the first-order fluxes into the troubled cells' faces and rewrites
        // those cells' conserved and primitive state
        writes: FieldSet::PRIM.or(FieldSet::CONS).or(FieldSet::FLUX),
        gate: Gate::Fofc,
    },
    // the dye rides after fofc: it consumes the (possibly spliced) mass flux
    // and divides by the stage-final density.
    Phase {
        name: "chi_update",
        kind: PhaseKind::ChiUpdate,
        reads: FieldSet::CONS.or(FieldSet::FLUX).or(FieldSet::PRIM),
        writes: FieldSet::CONS.or(FieldSet::PRIM),
        gate: Gate::PassiveScalar,
    },
    Phase {
        name: "ghost_fill",
        kind: PhaseKind::GhostFill,
        reads: FieldSet::PRIM,
        writes: FieldSet::PRIM,
        gate: Gate::Always,
    },
];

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
