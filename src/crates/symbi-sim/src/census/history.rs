// =============================================================================
// history.rs
//
// retain samples in census order.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::ReductionOp;

/// the per-sample time series a registered census produces, columnar so the checkpoint
/// writer borrows each series as one flat dataset.
///
/// the series covers this run segment only and restarts empty on checkpoint load — earlier
/// segments live in the earlier checkpoint files, and segments concatenate offline. keeping
/// the accumulator out of restart state is what lets a chain of restarts be combined by a
/// reader without the run having to carry the whole history forward.
#[derive(Clone, Debug)]
pub struct CensusHistory {
    pub(super) n_segments: usize,
    pub(super) n_values: usize,
    /// how two samples combine when accumulating: the census's own reduce op, extended over time.
    pub(super) op: ReductionOp,
    /// fold every sample into one row rather than storing a row apiece.
    pub(super) accumulate: bool,
    /// simulation time of each stored row: shape [len]. for an accumulating row this is the time
    /// of the last sample folded into it; `t_start` carries the other end.
    pub(super) time: Vec<f64>,
    /// which refinement level produced each row: shape [len]. always zero for a census sampled at
    /// root-step cadence, where every level's partial is combined into one row before it is
    /// recorded; a per-level census records each level's own subcycle separately, and without the
    /// tag a consumer could not tell a level-2 row taken four times per root step from a root row.
    pub(super) level: Vec<u64>,
    /// the accumulators, segment-major within a row: shape [len, n_segments, n_values].
    pub(super) values: Vec<f64>,
    /// cells that fell outside the binning, per row: shape [len]. accumulating, this is the
    /// running total over every sample folded in, since it is a count of the same kind.
    pub(super) dropped: Vec<u64>,
    /// samples folded into each row: shape [len]. all ones unless accumulating, and the divisor
    /// that turns an accumulated additive row back into a time average.
    pub(super) n_samples: Vec<u64>,
    /// simulation time of the first sample folded into each row: shape [len].
    pub(super) t_start: Vec<f64>,
}

impl CensusHistory {
    pub fn new(n_segments: usize, n_values: usize) -> Self {
        Self::with_mode(n_segments, n_values, ReductionOp::Add, false)
    }

    pub fn with_mode(
        n_segments: usize,
        n_values: usize,
        op: ReductionOp,
        accumulate: bool,
    ) -> Self {
        CensusHistory {
            n_segments,
            n_values,
            op,
            accumulate,
            time: Vec::new(),
            level: Vec::new(),
            values: Vec::new(),
            dropped: Vec::new(),
            n_samples: Vec::new(),
            t_start: Vec::new(),
        }
    }

    /// record one sample taken on the root level.
    pub fn push(&mut self, time: f64, values: &[f64], dropped: u64) {
        self.push_at_level(time, 0, values, dropped);
    }

    /// record one sample from refinement level `level`. the accumulator count is fixed by the
    /// registration, so a mismatch is a wiring error rather than a data condition.
    ///
    /// accumulating, the sample is folded into that level's existing row with the census's reduce
    /// op rather than appended — the same operator that merges two refinement levels' partials, so
    /// a row is the reduction over its whole space-time segment and no separate combining rule
    /// exists to disagree with the spatial one. the fold is per level: levels subcycle at
    /// different rates and cover different volumes, so merging their rows would weight the segment
    /// by the subcycle ratio rather than by anything physical.
    pub fn push_at_level(&mut self, time: f64, level: u64, values: &[f64], dropped: u64) {
        assert_eq!(
            values.len(),
            self.n_segments * self.n_values,
            "census sample has {} accumulators; the registration declares {} segments x {} values",
            values.len(),
            self.n_segments,
            self.n_values
        );
        let stride = self.n_segments * self.n_values;
        if self.accumulate
            && let Some(row) = self.level.iter().position(|&l| l == level)
        {
            for (acc, add) in self.values[row * stride..(row + 1) * stride]
                .iter_mut()
                .zip(values)
            {
                *acc = combine(self.op, *acc, *add);
            }
            self.time[row] = time;
            self.dropped[row] += dropped;
            self.n_samples[row] += 1;
            return;
        }
        self.time.push(time);
        self.level.push(level);
        self.values.extend_from_slice(values);
        self.dropped.push(dropped);
        self.n_samples.push(1);
        self.t_start.push(time);
    }

    /// whether this history folds its samples into one row per level.
    pub fn accumulate(&self) -> bool {
        self.accumulate
    }

    /// take up the rows a checkpoint holds, in place of this history's own: an accumulating
    /// census continues folding into them after a restart, as the uninterrupted run would.
    /// `values` holds `time.len()` rows of this registration's segments times values; a shape
    /// that differs from the registration's is an error
    pub fn restore_rows(
        &mut self,
        time: &[f64],
        level: &[u64],
        values: &[f64],
        dropped: &[u64],
        n_samples: &[u64],
        t_start: &[f64],
    ) -> Result<(), String> {
        let n = time.len();
        let stride = self.n_segments * self.n_values;
        if [level.len(), dropped.len(), n_samples.len(), t_start.len()].iter().any(|&l| l != n) || values.len() != n * stride {
            return Err(format!(
                "the checkpoint holds {n} rows of {} accumulators, the registration {stride} per row",
                values.len().checked_div(n).unwrap_or(0)
            ));
        }
        self.time = time.to_vec();
        self.level = level.to_vec();
        self.values = values.to_vec();
        self.dropped = dropped.to_vec();
        self.n_samples = n_samples.to_vec();
        self.t_start = t_start.to_vec();
        Ok(())
    }

    /// samples folded into each row; all ones unless accumulating.
    pub fn n_samples(&self) -> &[u64] {
        &self.n_samples
    }

    /// simulation time of the first sample folded into each row.
    pub fn t_start(&self) -> &[f64] {
        &self.t_start
    }

    /// the refinement level each row was sampled on.
    pub fn level(&self) -> &[u64] {
        &self.level
    }

    pub fn len(&self) -> usize {
        self.time.len()
    }

    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }

    pub fn n_segments(&self) -> usize {
        self.n_segments
    }

    pub fn n_values(&self) -> usize {
        self.n_values
    }

    pub fn time(&self) -> &[f64] {
        &self.time
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn dropped(&self) -> &[u64] {
        &self.dropped
    }
}

/// fold two accumulator values with a reduce op.
///
/// the one definition of a census's combining rule outside the rendered reduction kernel: it
/// merges two refinement levels' partials and two samples of an accumulating history. requiring
/// one commutative monoid for both is what makes those combinations order-agnostic — levels are
/// visited in whatever order the hierarchy holds them, and samples arrive at whatever cadence the
/// timestepper produces. a NaN in either operand gives NaN under every op, as the grid reducer's
/// combine gives it, so a bin holding an undefined cell reports NaN whatever the partition, the
/// level layout or the merge order.
pub fn combine(op: ReductionOp, a: f64, b: f64) -> f64 {
    match op {
        ReductionOp::Add => a + b,
        ReductionOp::Min => if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) },
        ReductionOp::Max => if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) },
        ReductionOp::Mul => a * b,
    }
}

/// one census's sample over part of the grid (a level, a tile, a worker), before the parts are
/// combined: an additive census on host memory carries exact sums, which merge into the whole
/// grid's integers and round once, whatever the partition; otherwise the values combine by the
/// census's op (an extremal census exact in any order). `None` where the census was not due
#[derive(Clone, Debug)]
pub enum CensusPartial {
    None,
    Sums { values: Vec<symbi_algebra::ExactSum>, dropped: u64 },
    Values { values: Vec<f64>, dropped: u64 },
}

/// whether the partials of a census with reduce op `op`, sampled from storage the host can read,
/// travel as exact sums: an additive census over host-readable storage (host memory and managed
/// device memory) sums every cell exactly, so the partials of any split of the grid merge into the
/// whole grid's sums and round once. the other ops combine exactly in any order and travel as values
pub fn sums_exactly(op: ReductionOp, host_readable: bool) -> bool {
    op == ReductionOp::Add && host_readable
}

impl CensusPartial {
    /// the partial of a part holding no cells of the reduction, in the form a holder's partial
    /// takes (`sums_exactly`): exact zero sums, or every accumulator at the identity of the reduce
    /// op. merging it changes nothing
    pub fn identity(op: ReductionOp, slots: usize, host_readable: bool) -> CensusPartial {
        if sums_exactly(op, host_readable) {
            return CensusPartial::Sums { values: vec![symbi_algebra::ExactSum::new(); slots], dropped: 0 };
        }
        let value = match op {
            ReductionOp::Add => 0.0,
            ReductionOp::Mul => 1.0,
            ReductionOp::Min => f64::INFINITY,
            ReductionOp::Max => f64::NEG_INFINITY,
        };
        CensusPartial::Values { values: vec![value; slots], dropped: 0 }
    }

    /// fold `other` into this partial with the census's reduce op
    pub fn merge(&mut self, other: &CensusPartial, op: ReductionOp) {
        match (self, other) {
            (_, CensusPartial::None) => {}
            (me @ CensusPartial::None, theirs) => *me = theirs.clone(),
            (CensusPartial::Sums { values, dropped }, CensusPartial::Sums { values: v, dropped: d }) => {
                for (a, b) in values.iter_mut().zip(v) {
                    a.merge(b);
                }
                *dropped += d;
            }
            (CensusPartial::Values { values, dropped }, CensusPartial::Values { values: v, dropped: d }) => {
                for (a, b) in values.iter_mut().zip(v) {
                    *a = combine(op, *a, *b);
                }
                *dropped += d;
            }
            _ => panic!("census partials of an additive and an extremal reduction cannot merge"),
        }
    }

    /// the tag word a partial travels under: not due, exact sums, combined values
    pub fn tag(&self) -> u64 {
        match self {
            CensusPartial::None => 0,
            CensusPartial::Sums { .. } => 1,
            CensusPartial::Values { .. } => 2,
        }
    }

    /// the partial's payload on the wire, after its tag: the dropped count and every accumulator,
    /// each word below 2^32 so none takes the bits of an absent word. an exact sum travels as its
    /// carried digits, a value as the two halves of its bits
    pub fn payload_words(&self) -> Vec<u64> {
        let halves = |bits: u64| [bits & 0xffff_ffff, bits >> 32];
        match self {
            CensusPartial::None => Vec::new(),
            CensusPartial::Sums { values, dropped } => {
                let mut words = halves(*dropped).to_vec();
                values.iter().for_each(|v| words.extend(v.to_words()));
                words
            }
            CensusPartial::Values { values, dropped } => {
                let mut words = halves(*dropped).to_vec();
                values.iter().for_each(|v| words.extend(halves(v.to_bits())));
                words
            }
        }
    }

    /// the number of payload words a partial of `tag` over `slots` accumulators carries
    pub fn payload_len(tag: u64, slots: usize) -> usize {
        match tag {
            0 => 0,
            1 => 2 + slots * symbi_algebra::ExactSum::WORDS,
            _ => 2 + slots * 2,
        }
    }

    /// read back a partial of `tag` over `slots` accumulators from its payload words
    pub fn from_payload(tag: u64, slots: usize, words: &[u64]) -> Result<CensusPartial, String> {
        if words.len() != Self::payload_len(tag, slots) {
            return Err(format!("a census partial of tag {tag} over {slots} slots travels as {} words, not {}", Self::payload_len(tag, slots), words.len()));
        }
        if let Some(w) = words.iter().find(|w| **w > 0xffff_ffff) {
            return Err(format!("a census partial's word {w:#x} leaves its 32 bits"));
        }
        let joined = |pair: &[u64]| pair[0] | (pair[1] << 32);
        Ok(match tag {
            0 => CensusPartial::None,
            1 => CensusPartial::Sums {
                dropped: joined(&words[..2]),
                values: words[2..]
                    .chunks(symbi_algebra::ExactSum::WORDS)
                    .map(symbi_algebra::ExactSum::from_words)
                    .collect::<Result<_, _>>()?,
            },
            2 => CensusPartial::Values {
                dropped: joined(&words[..2]),
                values: words[2..].chunks(2).map(|pair| f64::from_bits(joined(pair))).collect(),
            },
            other => return Err(format!("census partial tag {other} names no partial")),
        })
    }

    /// the sample this partial rounds to: each accumulator once, and the cells outside the edges;
    /// an empty sample where the census was not due
    pub fn round(&self) -> (Vec<f64>, u64) {
        match self {
            CensusPartial::None => (Vec::new(), 0),
            CensusPartial::Sums { values, dropped } => (values.iter().map(|v| v.value()).collect(), *dropped),
            CensusPartial::Values { values, dropped } => (values.clone(), *dropped),
        }
    }
}
