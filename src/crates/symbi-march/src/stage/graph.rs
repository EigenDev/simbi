// =============================================================================
// graph.rs
//
// derive the RK stage at compile time from the version each operator consumes
// or replaces. a gated operator forwards its incoming values when disabled.
//
// usage:
//   const ORDER: &[Phase] = &schedule(operators(false));
// =============================================================================

use super::{FieldSet, Gate, Phase, PhaseKind};

pub(super) const N: usize = 14;
const OPEN: FieldSet = FieldSet::CONS
    .or(FieldSet::PRIM)
    .or(FieldSet::MAG)
    .or(FieldSet::UN);

#[derive(Clone, Copy)]
pub(super) enum Origin {
    Entry,
    After(PhaseKind),
}

impl Origin {
    const fn index(self) -> usize {
        match self {
            Self::Entry => N,
            Self::After(kind) => kind as usize,
        }
    }
}

/// reads and overwrites are indexed by the producer of the previous value.
/// a fresh output claims its storage at entry. an in-place update does both.
#[derive(Clone, Copy)]
pub(super) struct Operator {
    phase: Phase,
    reads: [FieldSet; N + 1],
    replaces: [FieldSet; N + 1],
}

impl Operator {
    pub(super) const fn new(kind: PhaseKind, name: &'static str, gate: Gate) -> Self {
        Self {
            phase: Phase {
                kind,
                name,
                gate,
                reads: FieldSet::NONE,
                writes: FieldSet::NONE,
            },
            reads: [FieldSet::NONE; N + 1],
            replaces: [FieldSet::NONE; N + 1],
        }
    }

    pub(super) const fn read(mut self, from: Origin, fields: FieldSet) -> Self {
        let ii = from.index();
        assert!(!self.phase.reads.meets(fields), "ambiguous input version");
        self.reads[ii] = self.reads[ii].or(fields);
        self.phase.reads = self.phase.reads.or(fields);
        self
    }

    pub(super) const fn write(mut self, from: Origin, fields: FieldSet) -> Self {
        let ii = from.index();
        assert!(!self.phase.writes.meets(fields), "ambiguous output version");
        self.replaces[ii] = self.replaces[ii].or(fields);
        self.phase.writes = self.phase.writes.or(fields);
        self
    }

    pub(super) const fn update(self, from: Origin, fields: FieldSet) -> Self {
        self.read(from, fields).write(from, fields)
    }
}

/// each version has one producer and at most one successor on the same
/// storage. its readers finish before that successor overwrites it.
const fn dependencies(ops: &[Operator; N]) -> [u16; N] {
    let mut waits = [0; N];
    let mut ii = 0;
    while ii < N {
        let op = &ops[ii];
        assert!(OPEN.contains(op.reads[N]), "unavailable stage entry field");
        let mut jj = 0;
        while jj < N {
            let other = &ops[jj];
            let source = other.phase.kind as usize;
            assert!(
                ii == jj || op.phase.kind as usize != source,
                "duplicate phase"
            );
            let needed = op.reads[source].or(op.replaces[source]);
            if needed.0 != 0 {
                assert!(
                    other.phase.writes.contains(needed),
                    "missing producer output"
                );
                waits[ii] |= 1 << jj;
            }
            if ii != jj {
                let mut kk = 0;
                while kk <= N {
                    let old = op.replaces[kk];
                    assert!(
                        !old.meets(other.replaces[kk]),
                        "competing writers of one version"
                    );
                    if old.meets(other.reads[kk]) {
                        waits[ii] |= 1 << jj;
                    }
                    kk += 1;
                }
            }
            jj += 1;
        }
        ii += 1;
    }
    waits
}

/// emit a stable topological order. the phase discriminant breaks ties
/// between independent operators, keeping declaration order immaterial.
pub(super) const fn schedule(ops: [Operator; N]) -> [Phase; N] {
    let waits = dependencies(&ops);
    let mut result = [ops[0].phase; N];
    let mut emitted = 0;
    let mut ii = 0;
    while ii < N {
        let mut next = N;
        let mut jj = 0;
        while jj < N {
            if emitted & (1 << jj) == 0
                && waits[jj] & !emitted == 0
                && (next == N || (ops[jj].phase.kind as usize) < ops[next].phase.kind as usize)
            {
                next = jj;
            }
            jj += 1;
        }
        assert!(next < N, "cyclic stage dependencies");
        result[ii] = ops[next].phase;
        emitted |= 1 << next;
        ii += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::super::operators;
    use super::Origin::{After, Entry};
    use super::PhaseKind::*;
    use super::*;

    #[test]
    fn rotations_and_reversals_preserve_dispatch_and_handoff_order() {
        let expected = [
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
        ];
        for transfer in [false, true] {
            let mut ops = operators(transfer);
            for _ in 0..N {
                ops.rotate_right(1);
                assert_eq!(schedule(ops).map(|phase| phase.kind), expected);
                ops.reverse();
                assert_eq!(schedule(ops).map(|phase| phase.kind), expected);
                ops.reverse();
            }
        }
    }

    #[test]
    fn a_new_input_takes_precedence_over_the_tie_break() {
        let mut ops = operators(false);
        let snapshot = ops
            .iter_mut()
            .find(|op| op.phase.kind == SnapshotStage)
            .unwrap();
        *snapshot = snapshot.read(After(WaveSpeeds), FieldSet::WAVE_SPEEDS);
        let plan = schedule(ops);
        assert_eq!(plan[0].kind, WaveSpeeds);
        assert_eq!(plan[1].kind, SnapshotStage);
    }

    #[test]
    fn split_folds_keep_every_reader_between_ring_assembly_and_curl() {
        use crate::stage::StageSpan::*;
        // the fan and edge solver compute their speeds inline. the separate
        // speed pass reads the reconciled edges and supplies the curl.
        const PLAN: &[Phase] = &{
            let mut ops = operators(false);
            ops[Flux as usize] = Operator::new(Flux, "flux", Gate::Always)
                .read(Entry, FieldSet::PRIM.or(FieldSet::MAG))
                .write(Entry, FieldSet::FLUX);
            ops[Efield as usize] = Operator::new(Efield, "efield", Gate::Always)
                .read(After(Flux), FieldSet::FLUX)
                .write(Entry, FieldSet::EMF);
            ops[WaveSpeeds as usize] = Operator::new(WaveSpeeds, "speeds", Gate::Always)
                .read(After(AxisEmf), FieldSet::EMF)
                .write(Entry, FieldSet::WAVE_SPEEDS);
            ops[StageCurl as usize] = ops[StageCurl as usize]
                .read(After(WaveSpeeds), FieldSet::WAVE_SPEEDS);
            schedule(ops)
        };
        let expected: Vec<_> = PLAN.iter().map(|ph| ph.kind).collect();
        assert!(expected.windows(3).any(|w| w == [AxisEmf, WaveSpeeds, StageCurl]));
        let kinds = |span: crate::stage::StageSpan| {
            span.schedule_for(PLAN).phases.iter().map(|ph| ph.kind)
        };
        for resume in [vec![FromStageCurlThroughMark], vec![StageCurlAlone, AfterStageCurlThroughMark]] {
            let actual: Vec<_> = kinds(ThroughStageEmf)
                .chain([AxisEmf])
                .chain(resume.into_iter().flat_map(kinds))
                .chain(kinds(FromCorrection))
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn overwrites_wait_for_readers_and_ct_owns_the_transferred_flux() {
        for transfer in [false, true] {
            let ops = operators(transfer);
            let waits = dependencies(&ops);
            let at = |kind| ops.iter().position(|op| op.phase.kind == kind).unwrap();
            let needs = |consumer, producer| waits[at(consumer)] & (1 << at(producer)) != 0;
            assert!(needs(Godunov, SnapshotStage));
            assert!(needs(C2p, BodySource));
            assert!(needs(StageCurl, AxisEmf));
            assert!(needs(Fofc, BodySource));
            assert!(needs(ChiUpdate, Fofc));
            assert!(needs(GhostFill, ChiUpdate));
            assert_eq!(needs(Godunov, Efield), transfer);
            assert_eq!(needs(Godunov, Flux), !transfer);
            assert_eq!(needs(BodySource, Efield), transfer);
            assert_eq!(needs(BodySource, Flux), !transfer);
            assert!(!needs(WaveSpeeds, SnapshotStage));
        }
    }

    #[test]
    #[should_panic(expected = "missing producer output")]
    fn an_input_names_the_producer_of_that_field() {
        let mut ops = operators(false);
        let snapshot = ops
            .iter_mut()
            .find(|op| op.phase.kind == SnapshotStage)
            .unwrap();
        *snapshot = snapshot.read(After(Flux), FieldSet::STATUS);
        schedule(ops);
    }

    #[test]
    #[should_panic(expected = "competing writers")]
    fn one_value_cannot_be_overwritten_twice() {
        let mut ops = operators(false);
        ops[0] = ops[0].write(Entry, FieldSet::FLUX);
        schedule(ops);
    }

    #[test]
    #[should_panic(expected = "cyclic stage dependencies")]
    fn a_snapshot_cannot_wait_for_recovery_of_its_own_stage() {
        let mut ops = operators(false);
        let snapshot = ops
            .iter_mut()
            .find(|op| op.phase.kind == SnapshotStage)
            .unwrap();
        *snapshot = snapshot.read(After(C2p), FieldSet::STATUS);
        schedule(ops);
    }
}
