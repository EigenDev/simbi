// =============================================================================
// halo.rs
//
// collect the widest halo read of each opening field across active operators.
// the correction consumes the flags produced at the mark.
//
// usage:
//   let reads = StageHalos::derive(pipeline, gates, reach, inputs)?;
// =============================================================================

use super::{FieldSet, Gates, Part, Phase, PhaseKind, StageInput, Version, held_before, performed};

/// adjacent cells decide the corrected flux on their shared face.
pub const TROUBLE_REACH: usize = 1;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct StageHalos {
    pub primitives: u8,
    pub magnetic: u8,
    pub correction: usize,
}

impl StageHalos {
    /// a fan without a manifest uses the reconstruction stencil. a speed
    /// pass that supplies the fan reads the same opening fields.
    pub fn derive(
        pipeline: &[Phase],
        gates: Gates,
        reconstruction: u8,
        mut inputs: impl FnMut(PhaseKind) -> Option<Vec<StageInput>>,
    ) -> Result<Self, String> {
        let available = if gates.magnetic {
            FieldSet::PRIM.or(FieldSet::MAG)
        } else {
            FieldSet::PRIM
        };
        let mut reads = Self::default();
        for phase in pipeline.iter().filter(|phase| performed(phase, gates)) {
            if phase.kind == PhaseKind::Fofc {
                reads.correction = TROUBLE_REACH;
            }
            let Some(operands) = inputs(phase.kind) else {
                if matches!(phase.kind, PhaseKind::Flux | PhaseKind::WaveSpeeds) {
                    reads.primitives = reads.primitives.max(reconstruction);
                    if gates.magnetic {
                        reads.magnetic = reads.magnetic.max(reconstruction);
                    }
                }
                continue;
            };
            for input in operands {
                if input.part != Part::Halo || input.reach == 0 {
                    continue;
                }
                let fields = input.field;
                if fields == FieldSet::NONE
                    || !phase.reads.contains(fields)
                    || !available.contains(fields)
                    || input.version != Version::StageEntry
                    || held_before(pipeline, gates, phase.kind, fields, Part::Halo) != input.version
                {
                    return Err(format!(
                        "{} requests an unavailable halo of {} at {:?}",
                        phase.name,
                        fields.name(),
                        input.version
                    ));
                }
                if fields.meets(FieldSet::PRIM) {
                    reads.primitives = reads.primitives.max(input.reach);
                }
                if fields.meets(FieldSet::MAG) {
                    reads.magnetic = reads.magnetic.max(input.reach);
                }
            }
        }
        Ok(reads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{POYNTING_PIPELINE, STAGE_PIPELINE};

    const GAS: Gates = Gates::gas(false, false, false, false);

    fn opening(field: FieldSet, reach: u8) -> StageInput {
        StageInput {
            field,
            reach,
            version: Version::StageEntry,
            part: Part::Halo,
        }
    }

    #[test]
    fn widest_live_consumer_sets_each_reach_independently() {
        let gates = Gates {
            magnetic: true,
            fofc: true,
            ..GAS
        };
        for pipeline in [STAGE_PIPELINE, POYNTING_PIPELINE] {
            for reverse in [false, true] {
                let reads = StageHalos::derive(pipeline, gates, 2, |kind| match kind {
                    PhaseKind::Flux => {
                        let mut reads =
                            vec![opening(FieldSet::PRIM, 3), opening(FieldSet::PRIM, 1)];
                        if reverse {
                            reads.reverse();
                        }
                        Some(reads)
                    }
                    PhaseKind::Efield => Some(vec![opening(FieldSet::PRIM.or(FieldSet::MAG), 2)]),
                    PhaseKind::WaveSpeeds => panic!("the speed pass is disabled"),
                    _ => None,
                })
                .unwrap();
                assert_eq!(
                    reads,
                    StageHalos {
                        primitives: 3,
                        magnetic: 2,
                        correction: 1
                    }
                );
            }
        }
    }

    #[test]
    fn interior_and_inactive_reads_leave_the_halo_alone() {
        let reads = StageHalos::derive(STAGE_PIPELINE, GAS, 3, |kind| match kind {
            PhaseKind::Flux => Some(vec![
                StageInput {
                    part: Part::Interior,
                    ..opening(FieldSet::PRIM, 0)
                },
                opening(FieldSet::PRIM, 0),
            ]),
            PhaseKind::Fofc | PhaseKind::Efield => panic!("disabled operator"),
            _ => None,
        })
        .unwrap();
        assert_eq!(reads, StageHalos::default());
        let fallback = StageHalos::derive(STAGE_PIPELINE, GAS, 3, |_| None).unwrap();
        assert_eq!(
            fallback,
            StageHalos {
                primitives: 3,
                magnetic: 0,
                correction: 0
            }
        );
    }

    #[test]
    fn the_active_speed_pass_sets_the_stencil_even_with_a_local_flux() {
        let gates = Gates {
            magnetic: true,
            speeds: true,
            ..GAS
        };
        let reads = StageHalos::derive(STAGE_PIPELINE, gates, 2, |kind| {
            (kind == PhaseKind::Flux).then(|| vec![opening(FieldSet::PRIM, 0)])
        })
        .unwrap();
        assert_eq!((reads.primitives, reads.magnetic), (2, 2));
    }

    #[test]
    fn a_halo_overwritten_before_its_reader_refuses_the_opening_version() {
        let mut pipeline = STAGE_PIPELINE.to_vec();
        let fill = pipeline
            .iter()
            .position(|phase| phase.kind == PhaseKind::GhostFill)
            .unwrap();
        let writer = pipeline.remove(fill);
        pipeline.insert(0, writer);
        // the opening version has expired. a later halo needs its own
        // exchange after the writer, even if it is locally available.
        for version in [Version::StageEntry, Version::After(PhaseKind::GhostFill)] {
            let result = StageHalos::derive(&pipeline, GAS, 2, |kind| {
                (kind == PhaseKind::Flux).then(|| {
                    vec![StageInput {
                        version,
                        ..opening(FieldSet::PRIM, 2)
                    }]
                })
            });
            assert!(result.unwrap_err().contains("flux"));
        }
    }

    #[test]
    fn missing_fields_and_later_versions_refuse_the_schedule() {
        for bad in [
            opening(FieldSet::MAG, 1),
            opening(FieldSet::CONS, 1),
            StageInput {
                version: Version::After(PhaseKind::C2p),
                ..opening(FieldSet::PRIM, 1)
            },
        ] {
            let result = StageHalos::derive(STAGE_PIPELINE, GAS, 2, |kind| {
                (kind == PhaseKind::Flux).then(|| vec![bad])
            });
            assert!(result.unwrap_err().contains("flux"));
        }
    }
}
