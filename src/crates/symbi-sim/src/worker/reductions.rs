// =============================================================================
// reductions.rs
//
// combine horizon, census, and exact sum partials in the agreed order.
//
// usage:
//   use super::reductions::combine_census_partials;
// =============================================================================

use super::receipts::tally_receipts;
use super::{WorkerError, fail};
use std::time::Duration;
use symbi_fabric::{Fabric, Link};

/// the whole run's horizon partial from every worker's: each worker supplies its own partial's
/// words at its own window, every worker receives every partial, and the merge is exact, so every
/// worker holds the integer the whole grid's sum holds whatever the partition
pub fn combine_horizon_partials<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &crate::driver::HorizonPartial,
    deadline: Duration,
) -> Result<crate::driver::HorizonPartial, WorkerError> {
    use crate::driver::HorizonPartial;
    let words = HorizonPartial::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local
        .to_words()
        .into_iter()
        .enumerate()
        .map(|(i, w)| (base + i as u64, w))
        .collect();
    let assembled = fabric
        .assemble_windowed((workers * words) as u64, &entries, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    let mut total = HorizonPartial::default();
    for w in 0..workers {
        let block = &assembled[w * words..(w + 1) * words];
        let partial = HorizonPartial::from_words(block).map_err(|e| {
            fail(
                fabric,
                WorkerError::Numerics(format!(
                    "worker {w}'s horizon partial is missing or malformed: {e}"
                )),
            )
        })?;
        total.merge(&partial);
    }
    Ok(total)
}

/// the whole run's census partials from every worker's: each worker supplies, at its own window,
/// one tag per registration and then the payload of each due one, every worker receives every
/// block, and the merge by each census's op is exact, so every worker holds the whole grid's
/// sample whatever the partition. every worker reaches the same due registrations from the same
/// clock and schedule; a block whose tags differ from this worker's is refused
pub fn combine_census_partials<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    registrations: &[crate::census::RegisteredCensus],
    local: &[crate::census::CensusPartial],
    deadline: Duration,
) -> Result<Vec<crate::census::CensusPartial>, WorkerError> {
    use crate::census::CensusPartial;
    let slots: Vec<usize> = registrations
        .iter()
        .map(|r| r.evaluator.spec().n_segments() * r.evaluator.spec().n_values())
        .collect();
    let tags: Vec<u64> = local.iter().map(CensusPartial::tag).collect();
    let mut block = tags.clone();
    local.iter().for_each(|p| block.extend(p.payload_words()));
    let words = block.len();
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = block
        .into_iter()
        .enumerate()
        .map(|(i, w)| (base + i as u64, w))
        .collect();
    let assembled = fabric
        .assemble_windowed((workers * words) as u64, &entries, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    let ops: Vec<_> = registrations
        .iter()
        .map(|r| r.evaluator.spec().op())
        .collect();
    let mut total = vec![CensusPartial::None; local.len()];
    for w in 0..workers {
        let block = &assembled[w * words..(w + 1) * words];
        if block[..tags.len()] != tags[..] {
            return Err(fail(
                fabric,
                WorkerError::Numerics(format!(
                    "worker {w} sampled another set of censuses: tags {:?} against {tags:?}",
                    &block[..tags.len()]
                )),
            ));
        }
        let mut at = tags.len();
        for (ii, (&tag, &n)) in tags.iter().zip(&slots).enumerate() {
            let len = CensusPartial::payload_len(tag, n);
            let partial =
                CensusPartial::from_payload(tag, n, &block[at..at + len]).map_err(|e| {
                    fail(
                        fabric,
                        WorkerError::Numerics(format!(
                            "worker {w}'s census partial {ii} is missing or malformed: {e}"
                        )),
                    )
                })?;
            total[ii].merge(&partial, ops[ii]);
            at += len;
        }
    }
    Ok(total)
}

/// the level's exact sum from every worker's share: each worker supplies its accumulator's words at
/// its own window, every worker receives every share and merges them exactly
pub fn combine_exact_sum<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &symbi_algebra::ExactSum,
    deadline: Duration,
) -> Result<symbi_algebra::ExactSum, WorkerError> {
    use symbi_algebra::ExactSum;
    let words = ExactSum::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local
        .to_words()
        .into_iter()
        .enumerate()
        .map(|(i, w)| (base + i as u64, w))
        .collect();
    let assembled = fabric
        .assemble_windowed((workers * words) as u64, &entries, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    let mut total = ExactSum::new();
    for w in 0..workers {
        let share = ExactSum::from_words(&assembled[w * words..(w + 1) * words]).map_err(|e| {
            fail(
                fabric,
                WorkerError::Numerics(format!(
                    "worker {w}'s slip sum is missing or malformed: {e}"
                )),
            )
        })?;
        total.merge(&share);
    }
    Ok(total)
}

/// the operations an assembly of `len` words takes and the words `entries` of them put on the
/// link: one operation per window of the session's frame bound, each carrying the window's
/// length and an (index, word) pair per entry
pub(super) fn assembly_cost<L: Link>(
    fabric: &mut Fabric<L>,
    len: u64,
    entries: u64,
    deadline: Duration,
) -> Result<(u64, u64), WorkerError> {
    let limit = fabric.agreed_max_payload(deadline)?;
    let windows = symbi_fabric::assemble_windows(len, limit)
        .map_err(WorkerError::Numerics)?
        .len() as u64;
    Ok((windows, windows + 2 * entries))
}

/// the whole run's exact sums from every worker's, one for one, on every worker: each worker
/// supplies its sums' words at its own window, every worker receives every share and merges them
/// exactly. the comparison reference of `reduce_exact_sums`
pub fn combine_exact_sums<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &[symbi_algebra::ExactSum],
    deadline: Duration,
) -> Result<Vec<symbi_algebra::ExactSum>, WorkerError> {
    use symbi_algebra::ExactSum;
    let words = local.len() * ExactSum::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local
        .iter()
        .flat_map(ExactSum::to_words)
        .enumerate()
        .map(|(i, w)| (base + i as u64, w))
        .collect();
    let len = (workers * words) as u64;
    let (rounds, sent) = assembly_cost(fabric, len, entries.len() as u64, deadline)?;
    let assembled = fabric.assemble_windowed(len, &entries, deadline)?;
    tally_receipts(
        rounds,
        rounds,
        sent,
        len,
        len + words as u64,
        ((local.len() + 1) * ExactSum::WORDS) as u64,
        0,
    );
    let mut total = vec![ExactSum::new(); local.len()];
    for w in 0..workers {
        for (ii, sum) in total.iter_mut().enumerate() {
            let at = w * words + ii * ExactSum::WORDS;
            let share =
                ExactSum::from_words(&assembled[at..at + ExactSum::WORDS]).map_err(|e| {
                    WorkerError::Numerics(format!(
                        "worker {w}'s receipt sum {ii} is missing or malformed: {e}"
                    ))
                })?;
            sum.merge(&share);
        }
    }
    Ok(total)
}

/// the whole run's exact sums from every worker's, one for one, on the coordinator alone: each
/// worker leaves its sums with the coordinator in their compact form, a payload that follows its
/// own sums whatever the number of workers, and receives one word; the coordinator merges them
/// exactly. `None` on every other worker
pub fn reduce_exact_sums<L: Link>(
    fabric: &mut Fabric<L>,
    local: &[symbi_algebra::ExactSum],
    deadline: Duration,
) -> Result<Option<Vec<symbi_algebra::ExactSum>>, WorkerError> {
    use symbi_algebra::ExactSum;
    let mut payload = Vec::new();
    local
        .iter()
        .for_each(|sum| sum.to_compact_words(&mut payload));
    let (_, rounds) = fabric.deposit(0, &payload, deadline)?;
    let rounds = u64::from(rounds);
    let sent = rounds + payload.len() as u64;
    if !fabric.is_coordinator() {
        tally_receipts(rounds, rounds, sent, rounds, payload.len() as u64, 0, 0);
        return Ok(None);
    }
    let shares = fabric.take_deposits();
    let held: u64 = shares.iter().map(|share| share.len() as u64).sum();
    tally_receipts(
        rounds,
        rounds,
        sent,
        rounds + held - payload.len() as u64,
        held,
        ((local.len() + 1) * ExactSum::WORDS) as u64,
        0,
    );
    let mut total = vec![ExactSum::new(); local.len()];
    for (w, share) in shares.iter().enumerate() {
        let mut at = 0;
        for (ii, sum) in total.iter_mut().enumerate() {
            let (part, used) = ExactSum::from_compact_words(&share[at..]).map_err(|e| {
                WorkerError::Numerics(format!(
                    "worker {w}'s receipt sum {ii} is missing or malformed: {e}"
                ))
            })?;
            sum.merge(&part);
            at += used;
        }
        if at != share.len() {
            return Err(WorkerError::Numerics(format!(
                "worker {w} left {} words beyond its {} receipt sums",
                share.len() - at,
                local.len()
            )));
        }
    }
    Ok(Some(total))
}
