// =============================================================================
// boundary.rs
//
// apply physical boundaries to particles and coefficient ghosts.
//
// usage:
//   use crate::tracers::apply_continuous_boundaries_host;
// =============================================================================

use super::{ContinuousTracerSet, ItoCoefficientFields};

/// apply physical face laws to each accepted continuous trajectory segment.
pub fn apply_continuous_boundaries_host<const D: usize, Mem: symbi_xpu::MemorySpace>(
    tracers: &mut ContinuousTracerSet<D, Mem>,
    bounds: [(f64, f64); D],
    boundaries: crate::state::Boundaries<D>,
) -> Result<(), String> {
    if !Mem::IS_HOST_ACCESSIBLE {
        return Err("host tracer boundaries require host-accessible memory".to_string());
    }
    for dd in 0..D {
        let (lo, hi) = bounds[dd];
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("invalid tracer bounds [{lo}, {hi}] on axis {dd}"));
        }
    }
    // safety: the boundary pass owns the host position and crossing columns and visits each
    // initialized particle once.
    unsafe {
        for ii in 0..tracers.len {
            if *tracers.escaped.as_ptr::<u8>().add(ii) != 0
                || *tracers.crossed_sink.as_ptr::<u8>().add(ii) != 0
            {
                continue;
            }
            let mut point: [f64; D] =
                std::array::from_fn(|dd| *tracers.step_x[dd].as_ptr::<f64>().add(ii));
            let endpoint: [f64; D] =
                std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii));
            let mut remaining: [f64; D] = std::array::from_fn(|dd| endpoint[dd] - point[dd]);
            let mut escaped = false;
            for _event in 0..(8 * D + 8) {
                let mut hit: Option<(f64, usize, bool)> = None;
                for dd in 0..D {
                    let candidate = if remaining[dd] < 0.0 {
                        Some(((bounds[dd].0 - point[dd]) / remaining[dd], false))
                    } else if remaining[dd] > 0.0 {
                        Some(((bounds[dd].1 - point[dd]) / remaining[dd], true))
                    } else {
                        None
                    };
                    if let Some((fraction, high)) = candidate {
                        if fraction >= 0.0
                            && fraction <= 1.0
                            && hit.is_none_or(|(best, _, _)| fraction < best)
                        {
                            hit = Some((fraction, dd, high));
                        }
                    }
                }
                let Some((fraction, axis, high)) = hit else {
                    for dd in 0..D {
                        point[dd] += remaining[dd];
                    }
                    remaining = [0.0; D];
                    break;
                };
                for dd in 0..D {
                    point[dd] += fraction * remaining[dd];
                    remaining[dd] *= 1.0 - fraction;
                }
                let boundary = if high {
                    boundaries.hi(axis)
                } else {
                    boundaries.lo(axis)
                };
                match boundary {
                    crate::state::BoundaryType::Periodic => {
                        point[axis] = if high { bounds[axis].0 } else { bounds[axis].1 };
                    }
                    crate::state::BoundaryType::Reflect | crate::state::BoundaryType::Axis => {
                        remaining[axis] = -remaining[axis];
                    }
                    crate::state::BoundaryType::CoarseFine => {
                        return Err(
                            "continuous tracer reached an unresolved coarse-fine boundary"
                                .to_string(),
                        );
                    }
                    crate::state::BoundaryType::Outflow
                    | crate::state::BoundaryType::Driven(_)
                    | crate::state::BoundaryType::Neumann(_)
                    | crate::state::BoundaryType::Robin(_) => {
                        remaining = [0.0; D];
                        escaped = true;
                        break;
                    }
                }
            }
            if remaining.iter().any(|value| *value != 0.0) {
                return Err(format!(
                    "continuous tracer {} crossed too many boundaries in one step",
                    *tracers.id.as_ptr::<u64>().add(ii)
                ));
            }
            for dd in 0..D {
                *tracers.x[dd].as_mut_ptr::<f64>().add(ii) = point[dd];
            }
            if escaped {
                *tracers.escaped.as_mut_ptr::<u8>().add(ii) = 1;
            }
        }
    }
    Ok(())
}

pub fn partition_physical_bounds<const D: usize>(
    geometry: &crate::state::PartitionGeometry<D>,
) -> [(f64, f64); D] {
    std::array::from_fn(|dd| {
        let face = |ii: isize| {
            let mut idx = [0isize; D];
            idx[dd] = ii;
            geometry.stagger_coord(idx, [crate::state::Loc::Face; D])[dd]
        };
        (
            face(geometry.interior.spaces[dd].lo),
            face(geometry.interior.spaces[dd].hi),
        )
    })
}

/// fill physical coefficient ghosts with the parity of the trajectory law.
pub fn fill_ito_coefficient_boundaries_host<const D: usize, Mem: symbi_xpu::MemorySpace>(
    coefficients: &ItoCoefficientFields<D, Mem>,
    geometry: &crate::state::PartitionGeometry<D>,
    boundaries: crate::state::Boundaries<D>,
) -> Result<(), String> {
    if !Mem::IS_HOST_ACCESSIBLE {
        return Err("host ito boundary fill requires host-accessible memory".to_string());
    }
    for coord in geometry.allocated.iter() {
        if geometry.interior.contains(coord) {
            continue;
        }
        let mut donor = coord;
        let mut normal_sign = [1.0; D];
        let mut unresolved = false;
        for axis in 0..D {
            let space = &geometry.interior.spaces[axis];
            while donor[axis] < space.lo || donor[axis] >= space.hi {
                let high = donor[axis] >= space.hi;
                let boundary = if high {
                    boundaries.hi(axis)
                } else {
                    boundaries.lo(axis)
                };
                match boundary {
                    crate::state::BoundaryType::Periodic => {
                        let size = space.size() as isize;
                        donor[axis] = space.lo + (donor[axis] - space.lo).rem_euclid(size);
                    }
                    crate::state::BoundaryType::Reflect | crate::state::BoundaryType::Axis => {
                        donor[axis] = if high {
                            2 * space.hi - 1 - donor[axis]
                        } else {
                            2 * space.lo - 1 - donor[axis]
                        };
                        normal_sign[axis] = -normal_sign[axis];
                    }
                    crate::state::BoundaryType::CoarseFine => {
                        unresolved = true;
                        break;
                    }
                    crate::state::BoundaryType::Outflow
                    | crate::state::BoundaryType::Driven(_)
                    | crate::state::BoundaryType::Neumann(_)
                    | crate::state::BoundaryType::Robin(_) => {
                        donor[axis] = if high { space.hi - 1 } else { space.lo };
                    }
                }
            }
            if unresolved {
                break;
            }
        }
        if unresolved {
            continue;
        }
        for dd in 0..D {
            let sign = normal_sign[dd];
            coefficients.drift[dd]
                .view_mut()
                .set(coord, sign * *coefficients.drift[dd].view().at(donor));
            coefficients.variance[dd]
                .view_mut()
                .set(coord, *coefficients.variance[dd].view().at(donor));
            coefficients.third[dd]
                .view_mut()
                .set(coord, sign * *coefficients.third[dd].view().at(donor));
        }
    }
    Ok(())
}
