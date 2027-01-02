// =============================================================================
// advection.rs
//
// advance continuous positions on stationary or affine meshes using particle-indexed
// draws.
//
// usage:
//   use crate::tracers::advance_continuous_tracers;
// =============================================================================

use super::{ContinuousTracerSet, ItoCoefficientFields};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// advance continuous tracers on host-accessible storage.
///
/// this is the reference the accelerator kernels are checked against: one counter value
/// identifies a complete dimensional update, while the axis selects independent
/// samples without making results depend on traversal order.
pub fn advance_continuous_tracers_host<const D: usize, Mem: symbi_xpu::MemorySpace>(
    tracers: &mut ContinuousTracerSet<D, Mem>,
    coefficients: &ItoCoefficientFields<D, Mem>,
    geometry: &crate::state::PartitionGeometry<D>,
    dt: f64,
) -> Result<(), String> {
    advance_continuous_tracers_affine_mesh_host(
        tracers,
        coefficients,
        geometry,
        1.0,
        1.0,
        [0.0; D],
        [0.0; D],
        dt,
    )
}

/// advance continuous tracers while an affine mesh map changes over the step.
///
/// physical positions satisfy `x = scale * q + offset`, where `q` is the
/// fixed logical coordinate used by cic. accepted ito displacements are
/// relative to the moving faces and are added after mapping `q` to the new
/// mesh geometry.
pub fn advance_continuous_tracers_affine_mesh_host<const D: usize, Mem: symbi_xpu::MemorySpace>(
    tracers: &mut ContinuousTracerSet<D, Mem>,
    coefficients: &ItoCoefficientFields<D, Mem>,
    geometry: &crate::state::PartitionGeometry<D>,
    scale_start: f64,
    scale_end: f64,
    offset_start: [f64; D],
    offset_end: [f64; D],
    dt: f64,
) -> Result<(), String> {
    if !Mem::IS_HOST_ACCESSIBLE {
        return Err("host tracer advancement requires host-accessible memory".to_string());
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err("ito tracer timestep must be positive and finite".to_string());
    }
    if !scale_start.is_finite()
        || !scale_end.is_finite()
        || scale_start <= 0.0
        || scale_end <= 0.0
        || offset_start.iter().any(|value| !value.is_finite())
        || offset_end.iter().any(|value| !value.is_finite())
    {
        return Err("continuous tracer mesh map must be finite with positive scales".to_string());
    }
    // safety: the host pass owns the live tracer prefix. each column has its declared scalar
    // layout and the writable columns use separate allocations.
    unsafe {
        let ids = std::slice::from_raw_parts(tracers.id.as_ptr::<u64>(), tracers.len);
        let escaped = std::slice::from_raw_parts(tracers.escaped.as_ptr::<u8>(), tracers.len);
        let crossed_sink =
            std::slice::from_raw_parts(tracers.crossed_sink.as_ptr::<u8>(), tracers.len);
        let counters =
            std::slice::from_raw_parts_mut(tracers.random_counter.as_mut_ptr::<u64>(), tracers.len);
        for ii in 0..tracers.len {
            // an escaped tracer and one a sink absorbed are frozen at their exit state
            if escaped[ii] != 0 || crossed_sink[ii] != 0 {
                continue;
            }
            let position: [f64; D] =
                std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii));
            for dd in 0..D {
                *tracers.step_x[dd].as_mut_ptr::<f64>().add(ii) = position[dd];
            }
            let logical: [f64; D] =
                std::array::from_fn(|dd| (position[dd] - offset_start[dd]) / scale_start);
            let rates = coefficients.interpolate(geometry, logical)?;
            for dd in 0..D {
                let unit = crate::mass_transport::ito_unit_sample(
                    tracers.run_seed,
                    ids[ii],
                    counters[ii],
                    dd,
                );
                let displacement = match tracers.order {
                    crate::mass_transport::ItoOrder::Two => {
                        crate::mass_transport::ito2_displacement(rates[dd], dt, unit)?
                    }
                    crate::mass_transport::ItoOrder::Three => {
                        crate::mass_transport::ito3_displacement(rates[dd], dt, unit).map_err(
                            |detail| {
                                format!(
                                    "{detail}; particle={}, axis={dd}, position={position:?}, \
                                     rates={:?}",
                                    ids[ii], rates[dd]
                                )
                            },
                        )?
                    }
                };
                let mapped = scale_end * logical[dd] + offset_end[dd];
                *tracers.x[dd].as_mut_ptr::<f64>().add(ii) = mapped + displacement;
            }
            counters[ii] = counters[ii].wrapping_add(1);
        }
    }
    Ok(())
}

/// execute the affine cic/ito update on the selected memory backend.
///
/// uniform and mapped grids launch one gpu thread per particle when
/// device-accessible storage is active.
pub fn advance_continuous_tracers<const D: usize, Mem: symbi_xpu::MemorySpace>(
    tracers: &mut ContinuousTracerSet<D, Mem>,
    coefficients: &ItoCoefficientFields<D, Mem>,
    geometry: &crate::state::PartitionGeometry<D>,
    scale_start: f64,
    scale_end: f64,
    offset_start: [f64; D],
    offset_end: [f64; D],
    dt: f64,
) -> Result<(), String> {
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        if !dt.is_finite() || dt <= 0.0 {
            return Err("ito tracer timestep must be positive and finite".to_string());
        }
        if !scale_start.is_finite()
            || !scale_end.is_finite()
            || scale_start <= 0.0
            || scale_end <= 0.0
            || offset_start.iter().any(|value| !value.is_finite())
            || offset_end.iter().any(|value| !value.is_finite())
        {
            return Err(
                "continuous tracer mesh map must be finite with positive scales".to_string(),
            );
        }
        return crate::tracer_device::advance_device(
            tracers,
            coefficients,
            geometry,
            scale_start,
            scale_end,
            offset_start,
            offset_end,
            dt,
        );
    }
    advance_continuous_tracers_affine_mesh_host(
        tracers,
        coefficients,
        geometry,
        scale_start,
        scale_end,
        offset_start,
        offset_end,
        dt,
    )
}

/// affine logical-to-physical maps at the endpoints of one accepted step.
pub fn continuous_tracer_mesh_step<
    const D: usize,
    const DOF: usize,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
) -> (f64, f64, [f64; D], [f64; D])
where
    Mem: MemorySpace,
{
    if sim.motion.homologous {
        let scale_end = sim
            .motion_law
            .as_ref()
            .map_or(sim.motion.a + sim.motion.a_dot * dt, |law| {
                law.a_at(sim.time + dt)
            });
        (sim.motion.a, scale_end, [0.0; D], [0.0; D])
    } else {
        let offset_start = std::array::from_fn(|dd| {
            if dd == 0 {
                sim.motion.a_dot * sim.time
            } else {
                0.0
            }
        });
        let offset_end = std::array::from_fn(|dd| {
            if dd == 0 {
                sim.motion.a_dot * (sim.time + dt)
            } else {
                0.0
            }
        });
        (1.0, 1.0, offset_start, offset_end)
    }
}

pub fn map_continuous_tracer_bounds<const D: usize>(
    bounds: [(f64, f64); D],
    scale: f64,
    offset: [f64; D],
) -> [(f64, f64); D] {
    std::array::from_fn(|dd| {
        (
            scale * bounds[dd].0 + offset[dd],
            scale * bounds[dd].1 + offset[dd],
        )
    })
}

pub(super) fn candidate_choices_by_storage_order(
    ids: &[u64],
    selections: Vec<(u64, bool)>,
) -> Result<Vec<bool>, String> {
    let by_id: std::collections::BTreeMap<_, _> = selections.into_iter().collect();
    ids.iter()
        .map(|id| {
            by_id
                .get(id)
                .copied()
                .ok_or_else(|| format!("missing ssp ancestry selection for tracer {id}"))
        })
        .collect()
}

pub(super) fn particle_blocks<const D: usize, Mem: symbi_xpu::MemorySpace, T>(
    capacity: usize,
) -> Result<[symbi_xpu::MemoryBlock<Mem>; D], String> {
    let mut blocks = Vec::with_capacity(D);
    for _dd in 0..D {
        blocks.push(
            symbi_xpu::MemoryBlock::<Mem>::for_elements::<T>(capacity)
                .map_err(|err| err.to_string())?,
        );
    }
    match blocks.try_into() {
        Ok(array) => Ok(array),
        Err(_) => unreachable!("particle block count equals the dimension"),
    }
}
