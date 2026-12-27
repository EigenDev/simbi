// =============================================================================
// stage_inputs.rs
//
// derive the operands of the selected face and gas kernels from their
// manifests. the driver supplies the halo reach and the flux producer.
// usage:
//   let inputs = gas_update(&name, PhaseKind::Flux);
// =============================================================================

use super::kernel_bindings;
use symbi_ir::{FieldRef, StateSlot};
use symbi_sim::stage::{FieldSet, PhaseKind};
use symbi_sim::stage_readiness::{Part, StageInput, Version};

fn interior(field: FieldSet, version: Version) -> StageInput {
    StageInput {
        field,
        part: Part::Interior,
        version,
        reach: 0,
    }
}

fn include(inputs: &mut Vec<StageInput>, input: StageInput) {
    if !inputs.contains(&input) {
        inputs.push(input);
    }
}

/// the union over sweeps carries one halo requirement per opening field.
/// materialized wave speeds come from the stage's own speed pass.
pub(crate) fn face_sweeps(
    names: impl IntoIterator<Item = String>,
    reach: u8,
) -> Option<Vec<StageInput>> {
    let mut inputs = Vec::new();
    for name in names {
        for &(field, written) in kernel_bindings(&name).iter() {
            if written {
                continue;
            }
            match field {
                FieldRef::PrimRho | FieldRef::PrimPre | FieldRef::PrimVel(_) => {
                    opening(&mut inputs, FieldSet::PRIM, reach);
                }
                FieldRef::PrimMag(_)
                | FieldRef::BCell(_)
                | FieldRef::ConsMag(_)
                | FieldRef::BFaceNormal => {
                    opening(&mut inputs, FieldSet::MAG, reach);
                }
                FieldRef::WaveSpeedL(_) | FieldRef::WaveSpeedR(_) => {
                    include(
                        &mut inputs,
                        interior(FieldSet::WAVE_SPEEDS, Version::After(PhaseKind::WaveSpeeds)),
                    );
                }
                _ => return None,
            }
        }
    }
    (!inputs.is_empty()).then_some(inputs)
}

fn opening(inputs: &mut Vec<StageInput>, field: FieldSet, reach: u8) {
    let own = interior(field, Version::StageEntry);
    include(inputs, own);
    include(
        inputs,
        StageInput {
            part: Part::Halo,
            reach,
            ..own
        },
    );
}

/// an in-place conserved output carries the stage-entry read in the same
/// manifest slot. the step snapshot and the face fluxes have distinct clocks.
pub(crate) fn gas_update(name: &str, producer: PhaseKind) -> Option<Vec<StageInput>> {
    update_fields(&kernel_bindings(name), producer)
}

fn update_fields(fields: &[(FieldRef, bool)], producer: PhaseKind) -> Option<Vec<StageInput>> {
    let mut inputs = Vec::new();
    for &(field, written) in fields {
        let input = match (field, written) {
            (
                FieldRef::State {
                    slot: StateSlot::Cons,
                    ..
                },
                _,
            ) => interior(FieldSet::CONS, Version::StageEntry),
            (
                FieldRef::State {
                    slot: StateSlot::UN,
                    ..
                },
                false,
            ) => interior(FieldSet::UN, Version::StepEntry),
            (FieldRef::MassFlux(_) | FieldRef::NrgFlux(_) | FieldRef::MomFlux { .. }, false) => {
                interior(FieldSet::FLUX, Version::After(producer))
            }
            (FieldRef::PrimRho | FieldRef::PrimPre | FieldRef::PrimVel(_), false) => {
                interior(FieldSet::PRIM, Version::StageEntry)
            }
            _ => return None,
        };
        include(&mut inputs, input);
    }
    (!inputs.is_empty()).then_some(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gas_roles_follow_the_selected_manifest_and_flux_version() {
        let fields = [
            (FieldRef::un_den(), false),
            (FieldRef::MassFlux(1), false),
            (FieldRef::NrgFlux(1), false),
            (FieldRef::cons_den(), true),
            (FieldRef::PrimVel(2), false),
        ];
        for producer in [PhaseKind::Flux, PhaseKind::Efield] {
            assert_eq!(
                update_fields(&fields, producer).unwrap(),
                [
                    interior(FieldSet::UN, Version::StepEntry),
                    interior(FieldSet::FLUX, Version::After(producer)),
                    interior(FieldSet::CONS, Version::StageEntry),
                    interior(FieldSet::PRIM, Version::StageEntry),
                ]
            );
        }
        assert_eq!(
            update_fields(&fields[..1], PhaseKind::Flux).unwrap(),
            [interior(FieldSet::UN, Version::StepEntry)]
        );
    }

    #[test]
    fn baked_fans_union_halos_and_read_the_speed_pass_once() {
        let names = (0..2).map(|dd| format!("rmhd_face_flux_2d_{dd}"));
        let inputs = face_sweeps(names, 3).unwrap();
        assert_eq!(inputs.len(), 5);
        for field in [FieldSet::PRIM, FieldSet::MAG] {
            assert!(inputs.contains(&interior(field, Version::StageEntry)));
            assert!(inputs.contains(&StageInput {
                field,
                part: Part::Halo,
                version: Version::StageEntry,
                reach: 3,
            }));
        }
        assert!(inputs.contains(&interior(
            FieldSet::WAVE_SPEEDS,
            Version::After(PhaseKind::WaveSpeeds),
        )));
        let update = gas_update("rmhd_godunov_stage_2d", PhaseKind::Efield).unwrap();
        assert_eq!(update.len(), 3);
        assert!(update.contains(&interior(FieldSet::UN, Version::StepEntry)));
        assert!(update.contains(&interior(FieldSet::CONS, Version::StageEntry)));
        assert!(update.contains(&interior(FieldSet::FLUX, Version::After(PhaseKind::Efield))));
    }

    #[test]
    fn an_unknown_read_or_foreign_write_declines_the_whole_declaration() {
        assert!(update_fields(&[], PhaseKind::Flux).is_none());
        assert!(face_sweeps([], 1).is_none());
        for extra in [
            (FieldRef::Scratch, false),
            (FieldRef::NrgFlux(0), true),
            (FieldRef::un_den(), true),
        ] {
            let fields = [(FieldRef::cons_den(), true), extra];
            assert_eq!(update_fields(&fields, PhaseKind::Flux), None);
        }
    }
}
