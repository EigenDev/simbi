// =============================================================================
// census.rs
//
// the binning algebra of a census: a pointwise map followed by a segmented reduce.
// a census declares
// - a list of bin axes, each a set of explicit edges over some coordinate;
// - a list of accumulators;
// - a reduce op,
// and this module turns per-cell axis coordinates into the destination bucket the
// segmented reduction scatters into.
//
// axes take an outer product, so one radial axis gives shell profiles, a radial and
// an angular-momentum axis give the histogram per shell, and an empty axis list gives
// a global reduction over the whole grid.
//
// the accumulated object must be a commutative monoid — associative and
// order-agnostic — for the reduction to run in parallel, blocked, and combined across
// restart segments. sums and extrema qualify; means, variances and percentiles are
// functions of sums and stand outside it. so a census registers `m*v` and `m` and the
// reader divides.
//
// usage:
//  let axis = BinAxis::new("log_r", log_spaced_edges)?;
//  let spec = CensusSpec::new("shells", vec![axis], value_names, ReductionOp::Add)?;
//  let segment = spec.segment(&[log_r_at_cell]);
// =============================================================================

mod evaluator;
pub use evaluator::CensusEvaluator;
use evaluator::{CENSUS_FIELD, resolve_census_param};

mod history;
pub use history::{CensusHistory, combine, CensusPartial, sums_exactly};

mod sampling;
pub use sampling::{CensusFields, tile_census_partials, sample_tile_censuses};

use symbi_carrier::Scalar;

use symbi_ir::emit::ReductionOp;

/// how far past the last bucket the excluded marker sits — a cell outside the reduction's scope
/// entirely: covered by finer data, inside an immersed body's mask, a ghost, or otherwise
/// something other than physical gas. distinct from a cell that falls outside the declared bin
/// edges, which was in scope and is a genuine shortfall of the binning, counted as such.
///
/// an offset rather than a fixed sentinel because the segment travels on the scalar carrier, so
/// every marker must stay a small integer to be exact in f32 as well as f64.
pub use symbi_ir::SEGMENT_EXCLUDED_OFFSET;

/// one bin axis: a coordinate to bin on, plus the edges that cut it.
///
/// edges are supplied explicitly rather than as a spacing rule, so linear spacing, log
/// spacing and hand-chosen edges all work through one representation. `n` edges give
/// `n - 1` bins, and bin `k` covers `[edges[k], edges[k+1])`; the last bin is closed at
/// its upper edge, so a value sitting exactly on the domain's outer boundary lands in
/// that bin.
#[derive(Clone, Debug, PartialEq)]
pub struct BinAxis {
    name: String,
    edges: Vec<f64>,
}

impl BinAxis {
    /// validate and take a set of edges. edges must be finite and strictly increasing:
    /// a repeated edge would create an empty bin that no value can ever land in, and a
    /// decreasing one would make the search silently return the wrong bin.
    pub fn new(name: impl Into<String>, edges: Vec<f64>) -> Result<Self, String> {
        let name = name.into();
        if edges.len() < 2 {
            return Err(format!(
                "bin axis '{name}': {} edge(s) define no bin; at least 2 are needed",
                edges.len()
            ));
        }
        for (k, e) in edges.iter().enumerate() {
            if !e.is_finite() {
                return Err(format!("bin axis '{name}': edge {k} is not finite ({e})"));
            }
        }
        for (k, w) in edges.windows(2).enumerate() {
            if !(w[1] > w[0]) {
                return Err(format!(
                    "bin axis '{name}': edges must strictly increase, but edge {k} = {} is not \
                     below edge {} = {}",
                    w[0],
                    k + 1,
                    w[1]
                ));
            }
        }
        Ok(BinAxis { name, edges })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn edges(&self) -> &[f64] {
        &self.edges
    }

    /// how many bins this axis cuts its coordinate into.
    pub fn n_bins(&self) -> usize {
        self.edges.len() - 1
    }

    /// which bin `x` falls in, or `None` when it lies outside the edges. NaN is outside
    /// every bin: a comparison against it is false in both directions, so placing it
    /// anywhere would be arbitrary.
    pub fn bin(&self, x: f64) -> Option<usize> {
        if !(x >= self.edges[0]) || x > self.edges[self.n_bins()] {
            return None;
        }
        // the index of the last edge at or below x. saturates at the final bin so a value
        // exactly on the outer edge lands in the last bin rather than one past it.
        let k = self.edges.partition_point(|&e| e <= x);
        Some(k.saturating_sub(1).min(self.n_bins() - 1))
    }
}

/// when a census samples on a refinement hierarchy.
///
/// levels are time-aligned at root-step boundaries: level `l` subcycles once per parent step,
/// so its clock runs ahead of its parent's within a step and meets it again at the end.
///
/// `RootStep` reduces every level's leaf cells into one sample at that meeting point, so a row is
/// a consistent snapshot of the whole composite domain. `PerLevelStep` instead lets each level
/// sample on its own subcycle, tagged with its own time and level. the second is the better
/// statistic wherever refinement tracks the flow: with cell width scaling as radius and a sound
/// speed going as `r^{-1/2}`, a level's timestep scales as `r^{3/2}` — the same scaling as the
/// eddy turnover time — so samples per correlation time come out level-independent, and every
/// radius is sampled equally well in units of its own decorrelation. root-step sampling
/// under-resolves exactly the innermost, fastest-decorrelating shells.
///
/// what per-level sampling costs is a time skew of at most one root step between levels, which is
/// below the coarse level's own turnover; each row carries its level's time so a consumer can
/// account for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cadence {
    #[default]
    RootStep,
    PerLevelStep,
}

impl Cadence {
    /// the wire tag, matching the python front door.
    pub fn tag(&self) -> &'static str {
        match self {
            Cadence::RootStep => "root_step",
            Cadence::PerLevelStep => "per_level_step",
        }
    }

    pub fn from_tag(tag: &str) -> Result<Self, String> {
        match tag {
            "root_step" => Ok(Cadence::RootStep),
            "per_level_step" => Ok(Cadence::PerLevelStep),
            other => Err(format!(
                "unknown census cadence '{other}' (expected root_step or per_level_step)"
            )),
        }
    }
}

/// a registered census: what to bin on, what to accumulate, and how to combine.
#[derive(Clone, Debug, PartialEq)]
pub struct CensusSpec {
    name: String,
    /// shortest simulation-time interval between samples; `None` samples every step.
    sample_interval: Option<f64>,
    /// fold every sample into a single running row rather than emitting a row apiece.
    accumulate: bool,
    /// whether a hierarchy samples at root-step boundaries or on each level's own subcycle.
    cadence: Cadence,
    axes: Vec<BinAxis>,
    /// one label per accumulator, in the order the value fields are supplied. the labels
    /// travel with the output so a reader can name a column without re-deriving the
    /// registration order.
    value_names: Vec<String>,
    op: ReductionOp,
}

impl CensusSpec {
    /// validate a registration. a census with no axes is a global reduction over the grid
    /// and is explicitly allowed — that is the case total mass and energy occupy.
    pub fn new(
        name: impl Into<String>,
        axes: Vec<BinAxis>,
        value_names: Vec<String>,
        op: ReductionOp,
    ) -> Result<Self, String> {
        let name = name.into();
        if value_names.is_empty() {
            return Err(format!("census '{name}': registers no values"));
        }
        // a product over a bin's cells overflows to zero or infinity at any realistic cell
        // count, which puts it outside the set of usable census statistics.
        if matches!(op, ReductionOp::Mul) {
            return Err(format!(
                "census '{name}': a product over a bin is not a meaningful reduction; use \
                 Add, Min or Max"
            ));
        }
        for (i, a) in axes.iter().enumerate() {
            for b in &axes[..i] {
                if a.name() == b.name() {
                    return Err(format!(
                        "census '{name}': two bin axes are both named '{}'",
                        a.name()
                    ));
                }
            }
        }
        Ok(CensusSpec {
            name,
            sample_interval: None,
            accumulate: false,
            cadence: Cadence::default(),
            axes,
            value_names,
            op,
        })
    }

    /// set the shortest simulation-time interval between samples. `None` samples every step.
    ///
    /// a non-positive interval is refused rather than clamped: zero would sample every step, which
    /// is what `None` already means, and a negative one is a sign the caller computed it rather
    /// than chose it.
    pub fn every(mut self, interval: Option<f64>) -> Result<Self, String> {
        if let Some(dt) = interval
            && !(dt > 0.0)
        {
            return Err(format!(
                "census '{}': sample interval {dt} is not positive; omit it to sample every step",
                self.name
            ));
        }
        self.sample_interval = interval;
        Ok(self)
    }

    /// whether a sample is due at `now`, given when the last one was taken.
    ///
    /// `last` is `None` before the first sample, which is always due — a census that recorded
    /// nothing until one interval had elapsed would silently omit the initial state, which is the
    /// one sample a reader can check against the problem's own setup.
    pub fn is_due(&self, now: f64, last: Option<f64>) -> bool {
        match (self.sample_interval, last) {
            (None, _) | (_, None) => true,
            (Some(dt), Some(prev)) => now - prev >= dt,
        }
    }

    /// the configured interval, for a caller reporting the registration.
    pub fn sample_interval(&self) -> Option<f64> {
        self.sample_interval
    }

    /// fold every sample into a single running row in place of a row apiece.
    ///
    /// the fold is the census's own reduce op, extended over time: an additive census carries the
    /// running total, from which the reader forms a time average by dividing by the sample count,
    /// and an extremal one carries the extremum over space and time together. that consistency is
    /// what makes the mode safe — one commutative monoid merges two cells, two refinement levels
    /// and two samples alike, so a single combining rule governs all three.
    ///
    /// the motivation is storage: a two-dimensional histogram runs to order a hundred kilobytes
    /// per sample, and a run that only ever wanted the segment's time average would otherwise
    /// write every one of them to disk in order to average them back down.
    pub fn accumulating(mut self, accumulate: bool) -> Self {
        self.accumulate = accumulate;
        self
    }

    pub fn accumulate(&self) -> bool {
        self.accumulate
    }

    /// set when a hierarchy samples this census.
    pub fn at_cadence(mut self, cadence: Cadence) -> Self {
        self.cadence = cadence;
        self
    }

    pub fn cadence(&self) -> Cadence {
        self.cadence
    }

    /// build a spec from the serialized wire form the python front door emits. the expression
    /// dags themselves are lowered separately (`expr_bridge::build_census_expressions`); this
    /// takes the binning and the reduce, which are what the spec is responsible for.
    pub fn from_config(cfg: &symbi_source_compile::CensusConfig) -> Result<Self, String> {
        let op = match cfg.op.as_str() {
            "add" => ReductionOp::Add,
            "min" => ReductionOp::Min,
            "max" => ReductionOp::Max,
            // add, min and max are the commutative monoids that reduce in parallel and combine
            // across restart segments. a product overflows, and mean/variance/percentile depend
            // on order; those are functions of sums the reader forms offline.
            other => {
                return Err(format!(
                    "census '{}': unknown reduce op '{other}' (expected add, min or max)",
                    cfg.name
                ));
            }
        };
        let axes = cfg
            .axes
            .iter()
            .map(|a| BinAxis::new(a.name.clone(), a.edges.clone()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("census '{}': {e}", cfg.name))?;
        let cadence =
            Cadence::from_tag(&cfg.cadence).map_err(|e| format!("census '{}': {e}", cfg.name))?;
        Ok(
            Self::new(cfg.name.clone(), axes, cfg.value_names.clone(), op)?
                .every(cfg.sample_interval)?
                .accumulating(cfg.accumulate)
                .at_cadence(cadence),
        )
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn axes(&self) -> &[BinAxis] {
        &self.axes
    }

    pub fn value_names(&self) -> &[String] {
        &self.value_names
    }

    pub fn n_values(&self) -> usize {
        self.value_names.len()
    }

    pub fn op(&self) -> ReductionOp {
        self.op
    }

    /// the total bucket count: the product of the per-axis bin counts. an empty product is
    /// one, which is exactly right — a census with no axes has a single bucket holding the
    /// global reduction.
    pub fn n_segments(&self) -> usize {
        self.axes.iter().map(|a| a.n_bins()).product()
    }

    /// the bucket a cell lands in, given its coordinate on each axis in registration
    /// order. `None` when any axis places the cell outside its edges — a counted cell falls
    /// inside every axis, since the bucket is a point in their outer product.
    ///
    /// the last axis varies fastest, so a reader reshaping the flat output to
    /// `[n_0, .., n_{K-1}]` in row-major order recovers the axes in registration order.
    pub fn segment(&self, coords: &[f64]) -> Option<usize> {
        assert_eq!(
            coords.len(),
            self.axes.len(),
            "census '{}': expects one coordinate per bin axis",
            self.name
        );
        let mut flat = 0usize;
        for (axis, &x) in self.axes.iter().zip(coords) {
            flat = flat * axis.n_bins() + axis.bin(x)?;
        }
        Some(flat)
    }

    /// the marker for a cell outside the reduction's scope — a ghost, a cell a finer level
    /// resolves, anything other than physical gas. it sits strictly above the outside-the-edges
    /// marker so the reduction can tell the two apart: a cell that fell outside the declared edges
    /// was in scope and is a shortfall worth reporting, while an excluded one sits outside scope
    /// by construction.
    pub fn excluded_marker(&self) -> f64 {
        (self.n_segments() + SEGMENT_EXCLUDED_OFFSET as usize) as f64
    }

    /// the segment index to write for a cell, ready for the segmented reduction: the
    /// bucket if the cell bins, else an index past the last bucket so the reduction counts
    /// it as outside the binning.
    /// delegates to the carrier-generic form, so the host and any traced device kernel run the
    /// same binning by construction rather than by two implementations happening to agree.
    pub fn segment_marker(&self, coords: &[f64]) -> u32 {
        segment_marker_generic::<f64>(&self.axes, coords, self.n_segments()) as u32
    }
}

/// the bucket a cell's axis coordinates fall in, as a carrier-generic branch-free expression:
/// the flat segment index, or `n_segments` (one past the last bucket) when any axis coordinate
/// lies outside its declared edges, which is what the reduction counts as dropped.
///
/// one definition for every carrier. `S = f64` evaluates it on the host; `S = Gv` traces it into a
/// kernel. the binning is the part of a census a device path would otherwise have to reimplement,
/// and a host/device split there hides itself: both produce a smooth, plausible profile, and their
/// disagreement — which nothing would be comparing — is the sole tell.
///
/// the search is a count rather than a branchy partition point: `bin = #{edges at or below x} - 1`,
/// saturated at the last bin so a value sitting exactly on the outer edge lands in it rather than
/// one past. edges are known at registration, so the loop unrolls at trace time. a NaN coordinate
/// compares false against both bounds and is therefore dropped.
pub fn segment_marker_generic<S: Scalar>(axes: &[BinAxis], coords: &[S], n_segments: usize) -> S {
    debug_assert_eq!(axes.len(), coords.len(), "one coordinate per bin axis");
    let mut flat = S::ZERO;
    let mut all_in_range = S::ONE.cmp_gt(S::ZERO); // a true mask, carrier-generically
    for (axis, &x) in axes.iter().zip(coords) {
        let edges = axis.edges();
        let n_bins = axis.n_bins();
        let lo = S::from_f64(edges[0]);
        let hi = S::from_f64(edges[n_bins]);
        all_in_range = all_in_range & x.cmp_ge(lo) & x.cmp_le(hi);

        let mut count = S::ZERO;
        for &edge in edges {
            count = count + S::select(x.cmp_ge(S::from_f64(edge)), S::ONE, S::ZERO);
        }
        // count >= 1 on any in-range x, so `count - 1` is the index of the last edge at or
        // below it; the clamp keeps the outer edge in the final bin.
        let bin = (count - S::ONE)
            .min(S::from_f64((n_bins - 1) as f64))
            .max(S::ZERO);
        flat = flat * S::from_f64(n_bins as f64) + bin;
    }
    S::select(all_in_range, flat, S::from_f64(n_segments as f64))
}

/// a registered census plus the samples taken so far this run segment.
pub struct RegisteredCensus {
    pub evaluator: CensusEvaluator,
    pub history: CensusHistory,
    /// the time of the most recent sample per refinement level, or `None` before the first.
    ///
    /// per level because levels subcycle independently: a shared marker would let whichever level
    /// happened to sample first satisfy the interval for all of them, so the coarse levels would
    /// record only the fraction of samples the finest one left them.
    ///
    /// carried on the registration rather than derived from the history because the history
    /// restarts empty on a checkpoint load, and a restarted run should resume its cadence rather
    /// than sample immediately and then drift by one interval for the rest of the segment.
    pub last_sample: Vec<Option<f64>>,
}

impl RegisteredCensus {
    /// whether this registration is due to sample level `level` at `now`.
    pub fn is_due_at_level(&self, now: f64, level: usize) -> bool {
        let last = self.last_sample.get(level).copied().flatten();
        self.evaluator.spec().is_due(now, last)
    }

    /// whether this registration is due on the root level.
    pub fn is_due(&self, now: f64) -> bool {
        self.is_due_at_level(now, 0)
    }

    /// record that level `level` sampled at `now`.
    pub fn mark_sampled(&mut self, level: usize, now: f64) {
        if self.last_sample.len() <= level {
            self.last_sample.resize(level + 1, None);
        }
        self.last_sample[level] = Some(now);
    }

    pub fn new(evaluator: CensusEvaluator) -> Self {
        let spec = evaluator.spec();
        let history = CensusHistory::with_mode(
            spec.n_segments(),
            spec.n_values(),
            spec.op(),
            spec.accumulate(),
        );
        RegisteredCensus {
            evaluator,
            history,
            last_sample: Vec::new(),
        }
    }
}

impl std::fmt::Debug for RegisteredCensus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredCensus")
            .field("evaluator", &self.evaluator)
            .field("samples", &self.history.len())
            .finish()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod generic_binning_tests;
