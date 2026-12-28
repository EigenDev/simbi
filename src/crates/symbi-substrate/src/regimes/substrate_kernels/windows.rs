// =============================================================================
// windows.rs
//
// partition a face sweep at the halo dependency of its reconstruction.
//
// usage:
//   let split = split_faces(store, reach, face_domain, dispatch);
// =============================================================================

use crate::kernels::support::FaceDomain;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_sim::stage::FieldSet;
use symbi_sim::stage_readiness::{Part, StageInput, Version};
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::{FluxApart, SplitFlux};
use symbi_xpu::MemoryStorage;

pub(crate) fn opening_reach(inputs: &[StageInput], fields: FieldSet) -> Option<usize> {
    let mut halos = FieldSet::NONE;
    let mut reach = 0;
    for input in inputs {
        if input.version != Version::StageEntry || !fields.contains(input.field) {
            return None;
        }
        if input.part == Part::Halo {
            halos = halos.or(input.field);
            reach = reach.max(input.reach);
        }
    }
    (halos == fields && reach > 0).then_some(usize::from(reach))
}

pub(crate) fn stationary_tile<const D: usize, const DOF: usize, Mem, Sc>(
    store: &FieldStore<D, DOF, Mem, Sc>,
) -> bool
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    Mem::IS_HOST_RESIDENT
        && !Mem::IS_DEVICE_ACCESSIBLE
        && store.geom.coords == symbi_geometry::Geometry::Cartesian
        && store.motion_law.is_none()
        && !store.motion.homologous
        && store.immersed.is_none()
}

/// face i reads cells [i - reach, i + reach) on its own row. intersect
/// with the tile's rows so every extra transverse strip waits for scatter.
/// a narrow axis keeps its entire sweep in the boundary pass.
pub(crate) fn split_faces<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    reach: usize,
    full: impl Fn(&Domain<D>, usize) -> Domain<D>,
    sweep: impl Fn(&FieldStore<D, DOF, Mem, Sc>, usize, &[Domain<D>]) + Clone + Send + Sync + 'static,
) -> Option<SplitFlux<D, DOF, Mem, Sc>>
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if !stationary_tile(sim) || sim.geom.ng < reach {
        return None;
    }
    let cells = &sim.geom.interior;
    let mut boundary = std::array::from_fn(|_| Vec::new());
    let interior = std::array::from_fn(|dd| {
        let faces = cells.face_domain(dd);
        let all = full(cells, dd);
        if faces.spaces[dd].size() <= 2 * reach {
            boundary[dd].push(all);
            return Vec::new();
        }
        let inner = faces.contract_axis(dd, reach as isize);
        boundary[dd] = all.guillotine_difference(&inner);
        vec![inner]
    });
    if interior.iter().all(Vec::is_empty) {
        return None;
    }
    let bind = |regions: [Vec<Domain<D>>; D]| -> FluxApart<D, DOF, Mem, Sc> {
        let spaces = cells.spaces.clone();
        let dispatch = sweep.clone();
        Box::new(move |store, dd| {
            assert_eq!(store.geom.interior.spaces, spaces);
            assert!(store.geom.ng >= reach);
            if !regions[dd].is_empty() {
                dispatch(store, dd, &regions[dd]);
            }
        })
    };
    Some(SplitFlux {
        interior: bind(interior),
        boundary: bind(boundary),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_sim::stage::PhaseKind;

    #[test]
    fn the_widest_opening_halo_sets_the_cut() {
        let fields = FieldSet::PRIM.or(FieldSet::MAG);
        let prim = StageInput {
            part: Part::Halo,
            version: Version::StageEntry,
            field: FieldSet::PRIM,
            reach: 2,
        };
        let mag = StageInput {
            field: FieldSet::MAG,
            reach: 3,
            ..prim
        };
        assert_eq!(opening_reach(&[prim, mag], fields), Some(3));
        assert_eq!(opening_reach(&[mag, prim], fields), Some(3));
        assert_eq!(opening_reach(&[prim], fields), None);
        assert_eq!(opening_reach(&[prim, mag], FieldSet::PRIM), None);
        let refreshed = StageInput {
            version: Version::After(PhaseKind::StageCurl),
            ..mag
        };
        assert_eq!(opening_reach(&[prim, refreshed], fields), None);
        let speeds = StageInput {
            field: FieldSet::WAVE_SPEEDS,
            version: Version::After(PhaseKind::WaveSpeeds),
            part: Part::Interior,
            reach: 0,
        };
        assert_eq!(opening_reach(&[prim, mag, speeds], fields), None);
    }
}
