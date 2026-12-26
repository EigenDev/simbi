// =============================================================================
// tracer_restore.rs
//
// recover tracer populations from HDF5 and assign records to the owning tile.
//
// usage:
//   let tracers = read_tracer_population(group)?;
// =============================================================================

use super::{IoError, Result};
use crate::tracers as symbi_sim_tracers;
use symbi_io::TreeBuf;
use symbi_xpu::MemorySpace;

/// the discrete tracer population recorded under `tracers`: ids, cohorts, owners, flags and the
/// spawn bookkeeping, with the step-entry owners and flags equal to the stored ones
pub(super) fn read_tracer_population<const D: usize>(
    tg: &TreeBuf,
) -> Result<symbi_sim_tracers::TracerSet<D>> {
    let getf = |name: &str| -> Result<Vec<f64>> {
        Ok(tg
            .find_dataset(name)
            .ok_or_else(|| IoError::MissingPath(format!("tracers/{name}")))?
            .data
            .as_f64()
            .ok_or_else(|| IoError::MissingPath(format!("tracers/{name}: not f64")))?
            .to_vec())
    };
    let getu = |name: &str| -> Result<Vec<u64>> {
        Ok(tg
            .find_dataset(name)
            .ok_or_else(|| IoError::MissingPath(format!("tracers/{name}")))?
            .data
            .as_u64()
            .ok_or_else(|| IoError::MissingPath(format!("tracers/{name}: not u64")))?
            .to_vec())
    };
    let xs = getf("position")?;
    let ids = getu("id")?;
    let cohorts = getu("cohort")?;
    let owners = getu("owner")?;
    let (esc, crx, ct) = (
        getf("escaped")?,
        getf("crossed_sink")?,
        getf("crossing_time")?,
    );
    let weight = getf("weight")?.first().copied().unwrap_or(0.0);
    let n = ids.len();
    let run_seed = tg
        .find_attr("run_seed")
        .ok_or_else(|| IoError::MissingPath("tracers/run_seed".to_string()))?
        .as_u64("tracers/run_seed")?;
    let next_id = tg
        .find_attr("next_id")
        .ok_or_else(|| IoError::MissingPath("tracers/next_id".to_string()))?
        .as_u64("tracers/next_id")?;
    let injection_remainder = tg
        .find_attr("injection_remainder")
        .ok_or_else(|| IoError::MissingPath("tracers/injection_remainder".to_string()))?
        .as_f64("tracers/injection_remainder")?;
    let mut tr = symbi_sim_tracers::TracerSet::<D> {
        weight,
        run_seed,
        next_id,
        injection_remainder,
        ..Default::default()
    };
    for i in 0..n {
        let mut p = [0.0; D];
        for a in 0..D {
            p[a] = xs[i * D + a];
        }
        tr.x.push(p);
        tr.id.push(ids[i]);
        tr.cohort.push(
            u16::try_from(cohorts[i])
                .map_err(|_| IoError::Backend("tracer cohort exceeds u16".to_string()))?,
        );
        tr.owner.push(crate::mass_transport::ContainerId(owners[i]));
        tr.flags.push(symbi_sim_tracers::TracerFlags {
            escaped: esc[i] != 0.0,
            crossed_sink: crx[i] != 0.0,
            crossing_time: ct[i],
        });
    }
    tr.step_owner = tr.owner.clone();
    tr.step_flags = tr.flags.clone();
    Ok(tr)
}

/// the continuous tracer population recorded under `continuous_tracers`, in its stored order
pub(super) fn read_continuous_population<const D: usize, Mem: MemorySpace>(
    group: &TreeBuf,
) -> Result<symbi_sim_tracers::ContinuousTracerSet<D, Mem>> {
    let getf = |name: &str| -> Result<Vec<f64>> {
        Ok(group
            .find_dataset(name)
            .ok_or_else(|| IoError::MissingPath(format!("continuous_tracers/{name}")))?
            .data
            .as_f64()
            .ok_or_else(|| IoError::MissingPath(format!("continuous_tracers/{name}: not f64")))?
            .to_vec())
    };
    let getu = |name: &str| -> Result<Vec<u64>> {
        Ok(group
            .find_dataset(name)
            .ok_or_else(|| IoError::MissingPath(format!("continuous_tracers/{name}")))?
            .data
            .as_u64()
            .ok_or_else(|| IoError::MissingPath(format!("continuous_tracers/{name}: not u64")))?
            .to_vec())
    };
    let x = getf("position")?;
    let step_x = getf("step_position")?;
    let id = getu("id")?;
    let cohort = getu("cohort")?;
    let owner = getu("owner")?;
    let escaped = getu("escaped")?;
    let crossed_sink = getu("crossed_sink")?;
    let crossing_time = getf("crossing_time")?;
    let random_counter = getu("random_counter")?;
    let weight = getf("weight")?.first().copied().unwrap_or(0.0);
    let n = id.len();
    if [
        x.len() / D,
        step_x.len() / D,
        cohort.len(),
        owner.len(),
        escaped.len(),
        crossed_sink.len(),
        crossing_time.len(),
        random_counter.len(),
    ]
    .into_iter()
    .any(|length| length != n)
    {
        return Err(IoError::Backend(
            "continuous tracer checkpoint arrays have inconsistent lengths".to_string(),
        ));
    }
    let order = match group
        .find_attr("order")
        .ok_or_else(|| IoError::MissingPath("continuous_tracers/order".to_string()))?
        .as_u64("continuous_tracers/order")?
    {
        2 => crate::mass_transport::ItoOrder::Two,
        3 => crate::mass_transport::ItoOrder::Three,
        value => {
            return Err(IoError::Backend(format!(
                "unsupported continuous tracer order {value}"
            )));
        }
    };
    let mut tracers = symbi_sim_tracers::ContinuousTracerSet::<D, Mem>::allocate(n, order)
        .map_err(IoError::Backend)?;
    tracers.weight = weight;
    tracers.run_seed = group
        .find_attr("run_seed")
        .ok_or_else(|| IoError::MissingPath("continuous_tracers/run_seed".to_string()))?
        .as_u64("continuous_tracers/run_seed")?;
    tracers.next_id = group
        .find_attr("next_id")
        .ok_or_else(|| IoError::MissingPath("continuous_tracers/next_id".to_string()))?
        .as_u64("continuous_tracers/next_id")?;
    tracers.injection_remainder = group
        .find_attr("injection_remainder")
        .ok_or_else(|| IoError::MissingPath("continuous_tracers/injection_remainder".to_string()))?
        .as_f64("continuous_tracers/injection_remainder")?;
    for ii in 0..n {
        tracers
            .push_host(symbi_sim_tracers::ContinuousTracerRecord {
                x: std::array::from_fn(|dd| x[ii * D + dd]),
                step_x: std::array::from_fn(|dd| step_x[ii * D + dd]),
                id: id[ii],
                cohort: u16::try_from(cohort[ii]).map_err(|_| {
                    IoError::Backend("continuous tracer cohort exceeds u16".to_string())
                })?,
                owner: crate::mass_transport::ContainerId(owner[ii]),
                escaped: u8::try_from(escaped[ii]).map_err(|_| {
                    IoError::Backend("continuous tracer escaped flag exceeds u8".to_string())
                })?,
                crossed_sink: u8::try_from(crossed_sink[ii]).map_err(|_| {
                    IoError::Backend("continuous tracer crossed-sink flag exceeds u8".to_string())
                })?,
                crossing_time: crossing_time[ii],
                random_counter: random_counter[ii],
            })
            .map_err(IoError::Backend)?;
    }
    Ok(tracers)
}

/// whether the tile at whole-grid `offset` with `local` interior cells holds a tracer `owner`: a
/// root-level cell owner is held by the tile containing the cell; an owner naming no cell
/// (escaped, or a sink reservoir) by the first tile alone
pub(super) fn tile_holds_owner<const D: usize>(
    owner: crate::mass_transport::ContainerId,
    offset: [isize; D],
    local: [usize; D],
    cells: [usize; D],
    first_tile: bool,
) -> std::result::Result<bool, String> {
    let Some((level, mut linear)) = symbi_sim_tracers::cell_container_address(owner) else {
        return Ok(first_tile);
    };
    if level != 0 {
        return Err(format!(
            "a tracer owned on refinement level {level}; a partitioned restart repartitions root-level owners only"
        ));
    }
    let mut held = true;
    for ax in 0..D {
        let index = (linear % cells[ax]) as isize;
        linear /= cells[ax];
        held &= index >= offset[ax] && index < offset[ax] + local[ax] as isize;
    }
    Ok(held)
}
