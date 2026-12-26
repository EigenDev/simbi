// =============================================================================
// census.rs
//
// persist census samples and sampling clocks, then check or restore the schedule on
// restart.
//
// usage:
//   restore_census_state(path, censuses, levels, restart_time)?;
// =============================================================================

use super::metadata::reduction_op_tag;
use super::validation::edges_apart;
use super::{FieldScalar, IoError, RestorePass, Result};
use crate::state::FieldStore;
use std::path::Path;
use symbi_io::{DataRef, Dataset, Tree, TreeBuf};

/// the sampling schedule of every registered census, one group each, written whether or not the
/// census has sampled this segment: `levels` and, for each level that has sampled, the time of its
/// latest sample as `last_sample_{level}`. a restart reads it to continue the cadence the run had
pub(super) fn census_schedule_groups<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: symbi_xpu::MemorySpace,
    Sc: FieldScalar,
>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
) -> Vec<Tree<'a>> {
    sim.censuses
        .iter()
        .map(|registered| {
            let mut group = Tree::new(&format!(
                "census_schedule/{}",
                registered.evaluator.spec().name()
            ))
            .with_attr("levels", registered.last_sample.len() as u64);
            for (level, last) in registered.last_sample.iter().enumerate() {
                if let Some(t) = last {
                    group = group.with_attr(&format!("last_sample_{level}"), *t);
                }
            }
            group
        })
        .collect()
}

/// continue each registered census from the checkpoint at `path`: its per-level sampling
/// schedule, so the first sample after the restart falls where the uninterrupted run's would,
/// and the rows of an accumulating census, which go on folding the resumed samples. a plain
/// census starts its history empty, so the records before and after the restart concatenate
/// without a repeated row.
///
/// a file written before the schedule was recorded holds no schedule: the census then takes the
/// restart time as its latest sample on every one of `levels` levels, so its next sample falls
/// one interval after the restart, and the returned warning says the cadence before and after the
/// restart may differ in phase by up to one interval. a census the file does not name starts fresh.
pub fn restore_census_state(
    path: &str,
    censuses: &mut [crate::census::RegisteredCensus],
    levels: usize,
    restart_time: f64,
) -> Result<Vec<String>> {
    census_pass(path, censuses, levels, restart_time, RestorePass::Check)?;
    census_pass(path, censuses, levels, restart_time, RestorePass::Apply)
}

/// every read and check `restore_census_state` performs, the accumulated rows restored onto copies
/// of the histories, with no write to the registrations
pub fn check_census_state(
    path: &str,
    censuses: &mut [crate::census::RegisteredCensus],
    levels: usize,
    restart_time: f64,
) -> Result<()> {
    census_pass(path, censuses, levels, restart_time, RestorePass::Check).map(|_| ())
}

fn census_pass(
    path: &str,
    censuses: &mut [crate::census::RegisteredCensus],
    levels: usize,
    restart_time: f64,
    pass: RestorePass,
) -> Result<Vec<String>> {
    if censuses.is_empty() {
        return Ok(Vec::new());
    }
    // the two census groups alone are read: the sampling schedules and the accumulated rows
    let root_of = |root: &str| -> Result<Option<TreeBuf>> {
        if symbi_io::has_link(Path::new(path), root)? {
            symbi_io::read_group(Path::new(path), root).map(Some)
        } else {
            Ok(None)
        }
    };
    let (schedules, rows) = (root_of("census_schedule")?, root_of("census")?);
    let named = |root: &str, name: &str| -> Option<&TreeBuf> {
        let held = if root == "census_schedule" {
            schedules.as_ref()
        } else {
            rows.as_ref()
        };
        held.and_then(|g| {
            g.find_group(name)
                .or_else(|| g.find_group(&format!("{root}/{name}")))
        })
    };
    let mut warnings = Vec::new();
    for registered in censuses.iter_mut() {
        let name = registered.evaluator.spec().name().to_string();
        match named("census_schedule", &name) {
            Some(schedule) => {
                let stored = match schedule.find_attr("levels") {
                    Some(a) => a.as_u64(&format!("census_schedule/{name}/levels"))? as usize,
                    None => 0,
                };
                let last_sample = (0..stored)
                    .map(|level| {
                        schedule
                            .find_attr(&format!("last_sample_{level}"))
                            .map(|a| {
                                a.as_f64(&format!("census_schedule/{name}/last_sample_{level}"))
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                if pass.writes() {
                    registered.last_sample = last_sample;
                }
            }
            None if registered.evaluator.spec().sample_interval().is_some() => {
                if pass.writes() {
                    registered.last_sample = vec![Some(restart_time); levels];
                }
                warnings.push(format!(
                    "census '{name}': checkpoint '{path}' records no sampling schedule; the next \
                     sample falls one interval after the restart time {restart_time}, and the \
                     cadence may differ in phase from the run before the restart by up to one \
                     interval"
                ));
            }
            None => {}
        }
        if registered.history.accumulate()
            && let Some(rows) = named("census", &name)
        {
            // the stored row is a fold over the bins its edges cut; it continues on those bins alone
            for (k, axis) in registered.evaluator.spec().axes().iter().enumerate() {
                let stored = rows
                    .find_dataset(&format!("axis{k}_edges"))
                    .and_then(|x| x.data.as_f64());
                if let Some(why) = stored.and_then(|stored| edges_apart(stored, axis.edges())) {
                    return Err(IoError::Backend(format!(
                        "census '{name}' in '{path}': the accumulated row was binned on other edges of axis '{}' than this                          run registers ({why}); the accumulation continues on the stored bins alone. register the stored                          edges, or start the accumulation anew under another census name",
                        axis.name()
                    )));
                }
            }
            let f64s = |d: &str| {
                rows.find_dataset(d)
                    .and_then(|x| x.data.as_f64().map(|v| v.to_vec()))
            };
            let u64s = |d: &str| {
                rows.find_dataset(d)
                    .and_then(|x| x.data.as_u64().map(|v| v.to_vec()))
            };
            let (
                Some(time),
                Some(level),
                Some(values),
                Some(dropped),
                Some(n_samples),
                Some(t_start),
            ) = (
                f64s("time"),
                u64s("level"),
                f64s("values"),
                u64s("dropped"),
                u64s("n_samples"),
                f64s("t_start"),
            )
            else {
                return Err(IoError::Backend(format!(
                    "census '{name}' in '{path}': the accumulated rows are incomplete; the \
                     accumulation cannot continue"
                )));
            };
            let restored = match pass {
                RestorePass::Check => registered
                    .history
                    .clone()
                    .restore_rows(&time, &level, &values, &dropped, &n_samples, &t_start),
                RestorePass::Apply => registered
                    .history
                    .restore_rows(&time, &level, &values, &dropped, &n_samples, &t_start),
            };
            restored.map_err(|e| IoError::Backend(format!("census '{name}' in '{path}': {e}")))?;
        }
    }
    Ok(warnings)
}

/// the recorded census groups of a store, one per registration carrying at least one sample.
///
/// extracted so both checkpoint writers emit them. the uni-grid writer and the hierarchy writer
/// build their trees separately, and a census group written by only one of them leaves every run
/// on the other driver recording nothing — a checkpoint with no census group reads exactly like a
/// run that registered none, so the omission carries no signal at all.
pub(super) fn census_groups<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: symbi_xpu::MemorySpace,
    Sc: FieldScalar,
>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
) -> Vec<Tree<'a>> {
    // the registered binned reductions, one group each. like the body series these cover
    // this run segment only and restart empty on checkpoint load, so a restart chain
    // concatenates offline rather than the run carrying its whole history forward.
    let mut out = Vec::new();
    for registered in &sim.censuses {
        let spec = registered.evaluator.spec();
        let history = &registered.history;
        if history.is_empty() {
            continue;
        }
        let (n, n_seg, n_val) = (history.len(), history.n_segments(), history.n_values());
        let mut group = Tree::new(&format!("census/{}", spec.name()))
            .with_attr("n_segments", n_seg as u64)
            .with_attr("n_values", n_val as u64)
            // the accumulator labels, in the order the `values` axis carries them, so a
            // reader names a column without re-deriving the registration order.
            .with_attr("value_names", spec.value_names().join(","))
            .with_attr("op", reduction_op_tag(spec.op()))
            // the size of the compiled per-cell graph: what a census actually costs, since
            // the cost scales with the dag rather than with the accumulator count.
            .with_attr("node_count", registered.evaluator.node_count() as u64)
            // an accumulating census stores one row folded from many samples rather than a row
            // apiece, so the row alone does not say what it is an accumulation of. the count and
            // the two endpoints make it self-describing: a reader forms the time average by
            // dividing an additive row by the count, and two run segments combine as a
            // count-weighted sum without either having stored its samples.
            .with_attr("accumulated", u64::from(history.accumulate()))
            .with_attr("cadence", spec.cadence().tag().to_string())
            .with_dataset(Dataset::new("time", vec![n], DataRef::F64(history.time())))
            // segment-major within a sample. a reader reshapes the segment axis to the
            // per-axis bin counts in registration order, last axis varying fastest.
            .with_dataset(Dataset::new(
                "values",
                vec![n, n_seg, n_val],
                DataRef::F64(history.values()),
            ))
            // cells that fell outside the binning. a census that silently under-covers its
            // domain is indistinguishable from a physics result, so the shortfall travels
            // with the numbers.
            .with_dataset(Dataset::new(
                "dropped",
                vec![n],
                DataRef::U64(history.dropped()),
            ))
            // which level produced each row, and the span it covers. an accumulating row is folded
            // from many samples, so without the count there is no way to recover a time average
            // from a running sum, and without the level a per-level row is indistinguishable from a
            // composite one. all ones and all zeros respectively in the ordinary case, which costs
            // sixteen bytes a row and makes every row self-describing.
            .with_dataset(Dataset::new(
                "level",
                vec![n],
                DataRef::U64(history.level()),
            ))
            .with_dataset(Dataset::new(
                "n_samples",
                vec![n],
                DataRef::U64(history.n_samples()),
            ))
            .with_dataset(Dataset::new(
                "t_start",
                vec![n],
                DataRef::F64(history.t_start()),
            ));
        // the edges are a property of the registration, not of a sample, so they are
        // written once per axis rather than per row.
        for (k, axis) in spec.axes().iter().enumerate() {
            group = group
                .with_attr(&format!("axis{k}_name"), axis.name().to_string())
                .with_dataset(Dataset::new(
                    &format!("axis{k}_edges"),
                    vec![axis.edges().len()],
                    DataRef::F64(axis.edges()),
                ));
        }
        out.push(group);
    }
    out
}

#[cfg(test)]
mod census_edge_tests {
    use super::edges_apart;

    #[test]
    fn stored_census_edges_compare_bit_for_bit_with_the_registered_ones() {
        let registered = [0.01, 0.025118864315095794, 0.1];
        assert_eq!(edges_apart(&registered, &registered), None);
        // the neighboring float of one edge is another bin definition
        let mut stored = registered;
        stored[1] = f64::from_bits(registered[1].to_bits() + 1);
        assert_ne!(stored[1], registered[1]);
        let why =
            edges_apart(&stored, &registered).expect("an edge one representable value away passed");
        assert_eq!(
            why,
            "edge 1: stored 0.025118864315095798, registered 0.025118864315095794"
        );
        assert_eq!(
            edges_apart(&registered[..2], &registered).as_deref(),
            Some("2 stored edges, 3 registered")
        );
    }
}
