// =============================================================================
// conservation_ledger.rs
//
// the production receipts of a run's conserved totals: what crossed each domain wall, what the
// viscous operator moved and heated, and the lowest density and specific internal energy any stage
// produced. the shared stage and post-step folds book them; the step transaction commits a step's
// receipts when the step is accepted and discards them on retry, so the accepted totals describe
// only the solution. a run's change in mass, angular momentum and E + rho Phi then closes against
// these receipts:
//   mass:              change + outflow = 0
//   angular momentum:  change + advective outflow = viscous torque in
//   E + rho Phi:       change + advective outflow = viscous stress work in
// the first-order flux correction books the cells it corrected: their count summed over stages,
// the largest count in one stage, and the count per cell (`take_corrections`), so a reader sees how
// often and where the high-order update left the admissible set.
// the viscous heating is internal conversion: the operator's change of internal energy, its total
// energy change less its kinetic energy change. the operator's own total energy change equals the
// stress work through the walls, and the ledger keeps both so a reader checks the identity.
//
// each stage's wall transport is a rate the kernel set reports from the stage's stored fluxes;
// the fold books it times dt times the stage's weight ac times its downstream shu-osher weight,
// the factor by which the stage's flux reaches the accepted step (rk2: 1/2 and 1/2 overall).
//
// a stage's receipts are booked in parts and closed once. every tile holding a piece of the grid
// books its part while it folds the stage: the exact sums of each wall channel over the wall faces
// it owns (a wall face belongs to the one tile whose interior touches the domain wall there; a cut
// between tiles is no wall and books nothing), its lowest density and specific internal energy,
// and the cells it corrected. the stage's agreement across the tiles closes the stage: the parts'
// sums merge exactly and round once, the minima merge with the lowest cell winning a tie, the
// corrected cells count together, and the result is booked as one stage. one grid is one part, so
// a partition of the grid books what the grid books, bit for bit. a kernel set whose wall sums
// round as they accumulate books rounded rates, which stand for one part alone.
//
// beside the accepted totals the book keeps attempted totals: every stage part any tile booked,
// those of rejected attempts included. they are a partial diagnostic of the attempts. a tile that
// asks for a retry has booked its minima and stops ahead of its wall transport and its corrected
// cells, so a rejected stage holds the walls of the tiles that finished it: none on one grid,
// the other tiles' on a partition. the attempted totals add each stage as it closes and the
// accepted ones each step as it commits, so the two agree on the same stages to roundoff. the attempted stage
// count rises once for a stage in which some tile booked a wall part, so it follows the
// partition; the count of rejected attempts is the step transaction's, which the drivers report.
//
// ownership follows the projection ledger: the book is thread-local, a run opens a scope on its
// execution thread, and the folds book only while a scope is open. the single grid and the flat
// tiles of one process open one; a run shape that books nothing declares its receipts absent.
//
// usage:
//   let scope = conservation_ledger::open_scope();
//   ... per stage: book_stage_walls / book_stage_extremes / book_stage_correction, close_stage ...
//   let (attempted, accepted) = conservation_ledger::ledger_report();
// =============================================================================

mod coverage;
pub use coverage::{
    Coverage, COVERAGE_VERIFIED, set_coverage, coverage, DISABLED, request, requested,
    requested_status, declare_absent, declare_booked, declare, decided, absent, carried,
    set_restart_seed, take_restart_seed, take_window, scope_is_open, scope_was_opened,
};
use coverage::{with_book, require_open};

mod merge;
pub use merge::{
    StagePart, take_stage_part, take_stage_compact, StageMerge, put_merged_compact_stage,
    stage_part_corrected, put_merged_stage, record_stage,
};
use merge::stage_is_open;

mod receipts;
pub use receipts::{
    record_correction, corrections_report, set_corrections_seed, record_extremes,
    record_viscous, step_commit, step_discard, ledger_report, ledger_adopt, to_values,
    from_values, try_from_values, VALUES,
};

use std::cell::{Cell, RefCell};

use std::marker::PhantomData;

use symbi_algebra::ExactSum;

/// one quantity set crossing a surface: the net outward mass, angular momentum about the symmetry
/// axis, and total energy with the potential energy the mass carries, and the gross mass entering
/// through the faces whose mass flux points inward, a nonnegative amount
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Transport {
    pub mass: f64,
    pub angular_momentum: f64,
    pub energy: f64,
    pub mass_in: f64,
}

impl Transport {
    fn add_scaled(&mut self, o: &Transport, w: f64) {
        self.mass += w * o.mass;
        self.angular_momentum += w * o.angular_momentum;
        self.energy += w * o.energy;
        self.mass_in += w * o.mass_in;
    }
}

/// one wall's channel sums over the wall faces one part of the grid owns, exact until the stage
/// closes: the mass flux, the inflowing mass flux, the energy flux, the angular momentum flux and
/// the potential energy the mass flux carries, each times its face area
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallSums {
    pub mass: ExactSum,
    pub mass_in: ExactSum,
    pub energy: ExactSum,
    pub angular_momentum: ExactSum,
    pub potential: ExactSum,
}

impl WallSums {
    fn merge(&mut self, o: &WallSums) {
        self.mass.merge(&o.mass);
        self.mass_in.merge(&o.mass_in);
        self.energy.merge(&o.energy);
        self.angular_momentum.merge(&o.angular_momentum);
        self.potential.merge(&o.potential);
    }

    /// the wall's transport along `sign`, the outward direction of its side: each sum rounded once
    pub fn outward(&self, sign: f64) -> Transport {
        Transport {
            mass: sign * self.mass.value(),
            angular_momentum: sign * self.angular_momentum.value(),
            energy: sign * (self.energy.value() + self.potential.value()),
            mass_in: self.mass_in.value(),
        }
    }
}

/// a part's wall receipt for one stage
pub enum StageWalls {
    /// the exact sums of each wall the part touches, as (axis, side, sums)
    Sums(Vec<(usize, usize, WallSums)>),
    /// rates already rounded, which stand for the whole grid
    Rounded([[Transport; 2]; 3]),
}

/// the outward sign of a wall's side: low faces point down the axis
pub fn outward_sign(side: usize) -> f64 {
    if side == 0 { -1.0 } else { 1.0 }
}

/// an extreme value and the interior cell holding it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extreme {
    pub value: f64,
    pub cell: [isize; 3],
}

impl Default for Extreme {
    fn default() -> Self {
        Extreme { value: f64::INFINITY, cell: [0; 3] }
    }
}

impl Extreme {
    /// the lower of two parts' minima of one stage. a NaN is lower than everything; equal values
    /// keep the cell lowest along the last axis, then the one before it, which is the cell one
    /// grid's reduction reports
    fn lower_of_parts(&mut self, o: &Extreme) {
        let key = |e: &Extreme| (e.cell[2], e.cell[1], e.cell[0]);
        let takes = match (o.value.is_nan(), self.value.is_nan()) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => key(o) < key(self),
            (false, false) => o.value < self.value || (o.value == self.value && key(o) < key(self)),
        };
        if takes {
            *self = *o;
        }
    }

    fn lower(&mut self, o: &Extreme) {
        // a NaN is lower than everything: it reports the cell that holds it
        if o.value.is_nan() || o.value < self.value {
            *self = *o;
        }
    }
}

/// the viscous operator's receipt for one application
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViscousReceipt {
    /// the torque and the stress work the walls passed into the domain, time-integrated
    pub torque_in: f64,
    pub work_in: f64,
    /// the operator's change of total energy, of kinetic energy and of angular momentum
    pub energy_change: f64,
    pub kinetic_change: f64,
    pub angular_momentum_change: f64,
}

/// the totals of a run's receipts
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservationLedger {
    /// outward transport through each wall, indexed by axis and side (0 low, 1 high)
    pub outflow: [[Transport; 2]; 3],
    pub viscous_torque_in: f64,
    pub viscous_work_in: f64,
    /// internal energy the viscous operator created: its total less its kinetic energy change
    pub viscous_heating: f64,
    pub viscous_energy_change: f64,
    pub viscous_angular_momentum_change: f64,
    pub lowest_density: Extreme,
    pub lowest_specific_internal: Extreme,
    pub stages: u64,
    pub viscous_steps: u64,
    /// the cells the first-order flux correction corrected, summed over stages
    pub corrected_cell_stages: u64,
    /// the largest number of cells the correction corrected in one stage
    pub max_corrected_in_stage: u64,
}

impl ConservationLedger {
    /// the sum over every wall
    pub fn total_outflow(&self) -> Transport {
        let mut t = Transport::default();
        for side in self.outflow.iter().flatten() {
            t.add_scaled(side, 1.0);
        }
        t
    }

    fn fold(&mut self, o: &ConservationLedger) {
        for (mine, theirs) in self.outflow.iter_mut().flatten().zip(o.outflow.iter().flatten()) {
            mine.add_scaled(theirs, 1.0);
        }
        self.viscous_torque_in += o.viscous_torque_in;
        self.viscous_work_in += o.viscous_work_in;
        self.viscous_heating += o.viscous_heating;
        self.viscous_energy_change += o.viscous_energy_change;
        self.viscous_angular_momentum_change += o.viscous_angular_momentum_change;
        self.lowest_density.lower(&o.lowest_density);
        self.lowest_specific_internal.lower(&o.lowest_specific_internal);
        self.stages += o.stages;
        self.viscous_steps += o.viscous_steps;
        self.corrected_cell_stages += o.corrected_cell_stages;
        self.max_corrected_in_stage = self.max_corrected_in_stage.max(o.max_corrected_in_stage);
    }

    fn is_identity(&self) -> bool {
        self.stages == 0 && self.viscous_steps == 0 && self.corrected_cell_stages == 0
    }
}

#[derive(Clone, Copy, Default)]
struct Book {
    open: bool,
    /// a scope opened on this thread: its totals describe this thread's run after the scope closes
    opened: bool,
    attempted: ConservationLedger,
    pending: ConservationLedger,
    accepted: ConservationLedger,
    /// the accepted minima since the last [`take_window`]
    window: (Extreme, Extreme),
}

/// the per-cell correction counts, pending for the open step and accepted for the run
#[derive(Default)]
struct CorrectionMap {
    pending: std::collections::HashMap<[isize; 3], u64>,
    accepted: std::collections::HashMap<[isize; 3], u64>,
}

/// the parts booked for the stage being folded, until its close
#[derive(Default)]
struct OpenStage {
    weight: Option<f64>,
    sums: Vec<(usize, usize, WallSums)>,
    rounded: Option<[[Transport; 2]; 3]>,
    wall_parts: usize,
    extremes: Option<(Extreme, Extreme)>,
    corrected: Option<Vec<[isize; 3]>>,
}

thread_local! {
    static CORRECTIONS: std::cell::RefCell<CorrectionMap> = std::cell::RefCell::new(CorrectionMap::default());
    // Rust drivers book receipts by default. the frontend sets the run's choice
    // on the march thread that owns the ledger.
    static REQUESTED: Cell<bool> = const { Cell::new(true) };
    static BOOK: Cell<Book> = Cell::new(Book::default());
    static RESTART_SEED: Cell<Option<ConservationLedger>> = const { Cell::new(None) };
    static STAGE: RefCell<OpenStage> = RefCell::new(OpenStage::default());
    // the accepted steps the accepted totals cover: a fresh run's cover it from its start
    static COVERAGE: Cell<Coverage> = const { Cell::new(Coverage::From(0)) };
    // whether this thread's run decided that it books receipts, ahead of its scope
    static BOOKED: Cell<bool> = const { Cell::new(false) };
    // whether a restart set the accepted per-cell correction counts for the scope about to open
    static CORRECTIONS_SEEDED: Cell<bool> = const { Cell::new(false) };
    // why this thread's run books no receipts, where its driver declared so
    static ABSENT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// the open run scope. dropping it closes the scope and leaves the totals queryable
pub struct LedgerScope {
    _single_thread: PhantomData<*const ()>,
}

/// open this thread's scope with a cleared book
pub fn open_scope() -> LedgerScope {
    CORRECTIONS.with(|c| *c.borrow_mut() = CorrectionMap::default());
    open_scope_from(ConservationLedger::default())
}

/// open this thread's scope with accepted totals carried from a restart checkpoint
pub fn open_scope_from(accepted: ConservationLedger) -> LedgerScope {
    with_book(|b| {
        assert!(!b.open, "conservation ledger scope already open on this thread");
        *b = Book { open: true, opened: true, accepted, ..Book::default() };
    });
    // the accepted per-cell counts are the restart seed's where a restart set them for this scope;
    // otherwise the run starts from none, whatever an earlier run on this thread left
    let seeded = CORRECTIONS_SEEDED.with(|flag| flag.replace(false));
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        c.pending.clear();
        if !seeded {
            c.accepted.clear();
        }
    });
    STAGE.with(|s| *s.borrow_mut() = OpenStage::default());
    declare_booked();
    LedgerScope { _single_thread: PhantomData }
}

impl LedgerScope {
    /// the accepted totals booked under this scope
    pub fn accepted(&self) -> ConservationLedger {
        BOOK.with(|cell| cell.get().accepted)
    }
}

impl Drop for LedgerScope {
    fn drop(&mut self) {
        let unresolved = with_book(|b| {
            let unresolved = !b.pending.is_identity();
            b.pending = ConservationLedger::default();
            b.open = false;
            unresolved
        });
        if !std::thread::panicking() {
            assert!(!unresolved, "conservation ledger scope closed with a step neither committed nor discarded");
        }
    }
}

/// book one part's wall receipt for the stage being folded, at `weight` = dt x ac x the stage's
/// downstream weight, the same for every part of the stage
pub fn book_stage_walls(walls: StageWalls, weight: f64) {
    with_book(|b| require_open(b, "book_stage_walls"));
    STAGE.with(|s| {
        let mut stage = s.borrow_mut();
        match stage.weight {
            None => stage.weight = Some(weight),
            Some(held) => assert_eq!(held.to_bits(), weight.to_bits(), "conservation ledger: the parts of one stage book different weights"),
        }
        stage.wall_parts += 1;
        match walls {
            StageWalls::Rounded(rates) => stage.rounded = Some(rates),
            StageWalls::Sums(parts) => {
                for (axis, side, sums) in parts {
                    match stage.sums.iter_mut().find(|(a, s, _)| (*a, *s) == (axis, side)) {
                        Some((_, _, held)) => held.merge(&sums),
                        None => stage.sums.push((axis, side, sums)),
                    }
                }
            }
        }
    });
}

/// book one part's lowest density and specific internal energy of the stage being folded
pub fn book_stage_extremes(density: Extreme, specific_internal: Extreme) {
    with_book(|b| require_open(b, "book_stage_extremes"));
    STAGE.with(|s| {
        let mut stage = s.borrow_mut();
        match &mut stage.extremes {
            None => stage.extremes = Some((density, specific_internal)),
            Some((held_density, held_specific)) => {
                held_density.lower_of_parts(&density);
                held_specific.lower_of_parts(&specific_internal);
            }
        }
    });
}

/// book the cells one part's first-order flux correction corrected in the stage being folded,
/// each by its whole-grid index
pub fn book_stage_correction(cells: &[[isize; 3]]) {
    with_book(|b| require_open(b, "book_stage_correction"));
    STAGE.with(|s| s.borrow_mut().corrected.get_or_insert_with(Vec::new).extend_from_slice(cells));
}

/// close the stage being folded: its parts' wall sums merged and rounded once, its minima and its
/// corrected cells, booked as one stage. a stage no part booked closes as nothing
pub fn close_stage() {
    let stage = STAGE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if stage.wall_parts > 0 {
        let rates = match stage.rounded {
            Some(rates) => {
                assert!(
                    stage.wall_parts == 1 && stage.sums.is_empty(),
                    "conservation ledger: {} parts booked one stage's walls with rounded rates among them; rounded rates stand for the whole grid",
                    stage.wall_parts
                );
                rates
            }
            None => {
                let mut rates = [[Transport::default(); 2]; 3];
                for (axis, side, sums) in &stage.sums {
                    rates[*axis][*side] = sums.outward(outward_sign(*side));
                }
                rates
            }
        };
        record_stage(&rates, stage.weight.expect("a stage with wall parts holds their weight"));
    }
    if let Some((density, specific_internal)) = stage.extremes {
        record_extremes(density, specific_internal);
    }
    if let Some(cells) = stage.corrected {
        record_correction(&cells);
    }
}

/// the words of one stage part ahead of its corrected cells: the marks, the weight, the count of
/// wall parts, the count of corrected cells, the two minima with their cells, and for each of the
/// six walls a presence word and its five sums
pub const STAGE_PART_WORDS: usize = 12 + 6 * (1 + 5 * ExactSum::WORDS);

const PART_HAS_WEIGHT: u64 = 1;

const PART_HAS_ROUNDED: u64 = 2;

const PART_HAS_EXTREMES: u64 = 4;

const PART_HAS_CORRECTED: u64 = 8;

#[cfg(test)]
mod tests;
