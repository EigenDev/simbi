// =============================================================================
// stationarity.rs
//
// measure the residual of a stationary target and compare its variation across levels.
//
// usage:
//   let report = hierarchy.target_imbalance_convergence(pair);
// =============================================================================

use super::super::equilibrium::residual_components;
use super::{Hierarchy, RATIO};
use symbi_algebra::{Domain, Space};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
    R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, NDIM> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
{
    /// the declared target must actually be a steady state of the equations being solved.
    ///
    /// the method takes the declaration as given: the imbalance is measured and subtracted whatever
    /// it is, so a state merely asserted to be stationary gets held motionless and the run proceeds
    /// silently on the wrong problem. that silence is this feature's sharpest edge.
    ///
    /// the discriminator is how the imbalance behaves under refinement. for a genuine steady state
    /// `R` is pure truncation error, `C(x) dx^p`, so halving the cell width cuts its norm over a
    /// fixed region by `2^p`. for a state that departs from the equations, `R` converges to the
    /// continuum residual, a property of the state alone that holds flat under refinement. every
    /// level pair measures this for free, over the region they both cover.
    ///
    /// the test is source-agnostic — gravity, rotation, the curvilinear geometric terms and any
    /// user source all enter `R` through the stage that produced it.
    /// report how the declared target's discrete imbalance behaves under refinement.
    ///
    /// this is advisory: it reports and lets the run continue. the deviation method carries it as a
    /// diagnostic, because declaring a non-stationary state is a silent error — the scheme holds
    /// whatever it is given, so the run proceeds quietly on the wrong problem.
    ///
    /// it is advisory because soundness and completeness pull apart here. a genuine steady state's
    /// imbalance is truncation error, which converges where the grid resolves the target; a
    /// non-stationary state leaves the continuum residual, which holds flat everywhere. for a
    /// strongly stratified target those two populations overlap — the imbalance is large where the
    /// profile is steep, and steep is where convergence stays undemonstrable either way. a check
    /// that refused on that basis would reject correct equilibria for being sharp, which is the
    /// more damaging error: it blocks valid science, where a missed warning leaves a mistake the
    /// user can still find by other means.
    ///
    /// what it reports is therefore evidence for the reader to weigh. a median near 1 on resolved
    /// cells is strong evidence the target departs from these equations; anything else is
    /// inconclusive.
    pub(super) fn report_target_stationarity(&self) {
        for ll in 0..self.levels.len().saturating_sub(1) {
            let Some(measured) = self.target_imbalance_convergence(ll) else {
                continue;
            };
            let table: Vec<String> = (0..measured.ratio.len())
                .map(|cc| {
                    format!(
                        "[{cc}] ratio {:.3} scale {:.3e} cells {}",
                        measured.ratio[cc], measured.scale[cc], measured.sampled[cc]
                    )
                })
                .collect();
            // no component with broadly distributed signal on resolved cells: nothing was
            // measured. say so, because silence would otherwise read as "checked and clean".
            if (0..measured.ratio.len()).all(|cc| measured.sampled[cc] < MIN_CONVERGENCE_SAMPLE) {
                eprintln!(
                    "note: the declared stationary target between levels {ll} and {} was not \
                     checked. its imbalance is concentrated where the grid does not resolve it \
                     ({} of {} overlapping cells resolved), so no component carries signal on \
                     cells that could show convergence either way. this is expected for a sharply \
                     stratified target and is NOT evidence of a problem; it is also not evidence \
                     of correctness. every component: {}",
                    ll + 1,
                    measured.resolved,
                    measured.considered,
                    table.join("  ")
                );
                continue;
            }
            let suspect = (0..measured.ratio.len()).any(|cc| {
                measured.sampled[cc] >= MIN_CONVERGENCE_SAMPLE && measured.ratio[cc] <= 1.5
            });
            if suspect {
                eprintln!(
                    "warning: the declared stationary target may not be a steady state of these \
                     equations. between levels {ll} and {}, a conserved component's discrete \
                     imbalance did not shrink when the cell width halved, on cells where the grid \
                     resolves the target. truncation error falls by at least 2; what does not fall \
                     is the continuum residual. if that is so, well-balancing this state would \
                     hold the run motionless in something that is not an equilibrium. \
                     {} of {} overlapping cells resolved; every component: {}",
                    ll + 1,
                    measured.resolved,
                    measured.considered,
                    table.join("  ")
                );
            }
        }
    }

    /// how the target's discrete imbalance behaves under refinement, measured per cell and reduced
    /// with a median — the raw evidence behind the steady-state check, threshold-free.
    ///
    /// each coarse cell in the overlap is compared against the mean of its own children, so the
    /// statistic is local. that is what makes it usable: a ratio of summed norms is dominated by
    /// wherever the imbalance happens to be largest, and for a target with an unresolved feature —
    /// the `1/r` cusp of a point-mass atmosphere at the center of a refinement box, say — that is a
    /// handful of cells whose error stays flat because both grids under-resolve them. those cells
    /// are real, and they are silent on whether the declared state solves the equations. a median
    /// over cells is robust to them.
    ///
    /// `None` when the two levels share too little interior to compare. the region is the coverage
    /// trimmed by two coarse cells on every side: the fine level's outermost cells reconstruct
    /// through prolonged coarse-fine ghosts, whose error converges at the prolongation's order
    /// rather than the scheme's, and a mixture of the two measures neither.
    pub fn target_imbalance_convergence(&self, pair: usize) -> Option<ImbalanceConvergence> {
        const TRIM: isize = 2;
        // the imbalance is written by device kernels and read here on the host; the read goes
        // through unified memory, which leaves the barrier below to order it against the queue.
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        let coarse = self.levels.get(pair)?;
        let fine = self.levels.get(pair + 1)?;
        let coverage = coarse.coverage.as_ref()?;

        let inner = Domain::new(std::array::from_fn(|aa| {
            let s = &coverage.spaces[aa];
            Space {
                name: s.name,
                lo: s.lo + TRIM,
                hi: s.hi - TRIM,
            }
        }));
        if (0..NDIM).any(|aa| inner.spaces[aa].hi <= inner.spaces[aa].lo) {
            return None;
        }

        // the cells the question can be asked of. truncation error is a statement about a
        // solution the grid resolves; where the target changes by a large factor across one cell
        // the reconstruction is clipping rather than approximating, and its error carries no
        // order. such cells are real and are corrected like any other — they are silent on whether
        // the declared state solves the equations, so they stay out of the statistic instead of
        // setting it.
        let target = coarse.cons_eq.as_ref()?;
        let den = target.den.view();
        // a cell testifies about convergence when the grid resolves the target there: where the
        // density turns over inside one width the reconstruction is clipping rather than
        // approximating, and its error carries no order either way.
        // inside a sink the drain removes mass and energy, so the target departs from a steady
        // state of the applied equations there and those cells report the drain rather than
        // truncation, setting the statistic from a region the declaration left out.
        let mask = self.resolved_equilibrium_mask();
        let geom = &coarse.state.geom;
        let offered: Vec<[isize; NDIM]> = inner
            .iter()
            .filter(|c| {
                if mask <= 0.0 {
                    return true;
                }
                let x = geom.cell_coord(*c);
                let r2: f64 = (0..NDIM).map(|ax| x[ax] * x[ax]).sum();
                r2 >= mask * mask
            })
            .collect();
        let resolved: Vec<[isize; NDIM]> = offered
            .iter()
            .copied()
            .filter(|c| {
                let here = den.at(*c).to_f64().abs().max(f64::MIN_POSITIVE);
                (0..NDIM).all(|ax| {
                    [-1isize, 1].iter().all(|step| {
                        let mut nb = *c;
                        nb[ax] += step;
                        (den.at(nb).to_f64() - den.at(*c).to_f64()).abs() / here
                            < RESOLVED_VARIATION
                    })
                })
            })
            .collect();

        let coarse_comps = residual_components(coarse.residual_eq.as_ref()?);
        let fine_comps = residual_components(fine.residual_eq.as_ref()?);

        // the scale is the component's peak over the whole overlap, the resolved subset included.
        // it sets what counts as real signal, and a floor derived from the quiet cells alone would
        // admit their own roundoff as evidence.
        let scale: Vec<f64> = coarse_comps
            .iter()
            .map(|field| {
                let view = field.view();
                inner
                    .iter()
                    .map(|c| view.at(c).to_f64().abs())
                    .fold(0.0_f64, f64::max)
            })
            .collect();

        let mut ratio = Vec::with_capacity(coarse_comps.len());
        let mut sampled = Vec::with_capacity(coarse_comps.len());
        for (cc, (cf, ff)) in coarse_comps.iter().zip(&fine_comps).enumerate() {
            let (cv, fv) = (cf.view(), ff.view());
            let mut ratios = Vec::new();
            for c in &resolved {
                let numerator = cv.at(*c).to_f64().abs();
                // a cell whose own imbalance sits at roundoff reports noise over noise, so the
                // sample is restricted to cells that are resolved and carrying signal. a cell
                // whose residual is a millionth of this component's peak is reporting roundoff,
                // and a median of such cells reads 1 whatever the target is — the same reading a
                // genuine non-convergence gives.
                if numerator < SIGNAL_FLOOR * scale[cc].max(f64::MIN_POSITIVE) {
                    continue;
                }
                let mut child_sum = 0.0;
                let mut children = 0usize;
                for_each_child::<NDIM>(*c, RATIO, |fc| {
                    child_sum += fv.at(fc).to_f64().abs();
                    children += 1;
                });
                let child_mean = child_sum / children as f64;
                if child_mean > 0.0 {
                    ratios.push(numerator / child_mean);
                }
            }
            sampled.push(ratios.len());
            ratio.push(median(&mut ratios));
        }
        Some(ImbalanceConvergence {
            ratio,
            scale,
            sampled,
            resolved: resolved.len(),
            considered: offered.len(),
        })
    }
}

// =============================================================================
// helpers
// =============================================================================

/// how a declared stationary target's discrete imbalance behaves under one halving of the cell
/// width, per conserved component.
pub struct ImbalanceConvergence {
    /// median over resolved coarse cells of `|R_coarse(cell)| / mean |R_fine(its children)|`.
    /// truncation error gives `2^p` (4 for a second-order scheme); a continuum residual gives 1.
    pub ratio: Vec<f64>,
    /// the largest single-cell `|R|` over the resolved cells — the scale below which a
    /// component's ratios are quotients of roundoff and say nothing.
    pub scale: Vec<f64>,
    /// how many resolved cells carried enough signal to contribute a ratio, per component.
    pub sampled: Vec<usize>,
    /// how many cells the target is resolved on, out of `considered`.
    pub resolved: usize,
    /// how many cells the overlap offered before the resolution filter.
    pub considered: usize,
}

/// the fewest cells a median may be taken over before it is a statistic rather than an accident.
const MIN_CONVERGENCE_SAMPLE: usize = 8;

/// the largest fractional change in the target's density across one cell for that cell to count as
/// resolved. beyond it a limited reconstruction is clipping rather than approximating and its
/// error carries no order, leaving the cell silent about convergence either way. a stratified
/// atmosphere spread over its grid sits far below this; the cells it excludes are the ones where
/// the profile turns over inside a single width — a `1/r` cusp at a box center, typically.
const RESOLVED_VARIATION: f64 = 0.25;

/// the smallest share of a component's peak imbalance a cell must carry to vote on convergence.
/// below it the cell reports roundoff, and a median of such cells reads 1 whatever the target is —
/// which is exactly the value a genuinely non-stationary target gives, so admitting them makes the
/// two indistinguishable.
const SIGNAL_FLOOR: f64 = 1.0e-3;

/// the median of `values`, or 0 when empty. sorts in place; the caller owns the buffer.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// visit the `ratio^D` fine cells covering one coarse cell. levels share absolute index space, so
/// the children of coarse cell `c` start at `ratio * c`.
fn for_each_child<const D: usize>(c: [isize; D], ratio: usize, mut f: impl FnMut([isize; D])) {
    let base: [isize; D] = std::array::from_fn(|ax| c[ax] * ratio as isize);
    let total = ratio.pow(D as u32);
    for n in 0..total {
        let mut child = base;
        let mut rem = n;
        for slot in child.iter_mut() {
            *slot += (rem % ratio) as isize;
            rem /= ratio;
        }
        f(child);
    }
}
