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

/// the accepted steps a run's accepted totals cover
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// every accepted step since this root iteration, as the runs that booked them recorded
    From(u64),
    /// every accepted step since the run's start, established at this root iteration by totals
    /// whose stage count equaled the stages of that many steps; their file recorded no coverage
    Counted(u64),
    /// totals whose steps neither a record nor a stage count establishes; they stay readable and
    /// close against no state
    Unknown,
}

impl Coverage {
    /// the text a checkpoint carries
    pub fn text(self) -> String {
        match self {
            Self::From(start) => start.to_string(),
            Self::Counted(at) => format!("0 counted at {at}"),
            Self::Unknown => "unknown".to_string(),
        }
    }

    /// the coverage a checkpoint's text records
    pub fn parse(text: &str) -> Result<Self, String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let number = |word: &str| word.parse::<u64>().map_err(|_| format!("the receipts' coverage reads {text:?}"));
        match words[..] {
            ["unknown"] => Ok(Self::Unknown),
            [start] => Ok(Self::From(number(start)?)),
            ["0", "counted", "at", at] => Ok(Self::Counted(number(at)?)),
            _ => Err(format!("the receipts' coverage reads {text:?}")),
        }
    }

    /// what a restart continues from a checkpoint at root `iteration`: `stages` is the stage
    /// count of the totals the file carries, `recorded` the coverage it records, `verified`
    /// whether its writer marked the record as following this rule, and `stages_per_step` the
    /// stages the file's integrator takes per step, where the file names one.
    /// - a file without totals starts the coverage at its iteration;
    /// - a verified record is handed on, and so is unknown coverage;
    /// - a record without the mark comes from a writer that took totals without a record as
    ///   covering the run from its start. it stands exactly when the totals' stage count is that
    ///   of every step since the iteration it names, each accepted stage being counted once;
    /// - totals without a record cover the run from its start under the same count.
    /// a count that differs leaves the coverage unknown: the file's iteration and integrator
    /// establish no set of steps the totals cover
    pub fn of_restart(stages: Option<u64>, recorded: Option<Self>, verified: bool, iteration: u64, stages_per_step: Option<u64>) -> Self {
        let Some(stages) = stages else {
            return Self::From(iteration);
        };
        let counted_from = |start: u64| start <= iteration && stages_per_step.is_some_and(|per_step| stages == (iteration - start) * per_step);
        match recorded {
            Some(Self::Unknown) => Self::Unknown,
            Some(recorded) if verified => recorded,
            Some(Self::From(start)) if counted_from(start) => Self::From(start),
            Some(Self::Counted(at)) if counted_from(0) => Self::Counted(at),
            None if counted_from(0) => Self::Counted(iteration),
            _ => Self::Unknown,
        }
    }
}

/// the mark a checkpoint carries beside its coverage record when the record follows the
/// stage-count rule of [`Coverage::of_restart`]
pub const COVERAGE_VERIFIED: &str = "stage count";

/// what the receipts of this thread's run cover, set by a restart before its driver opens the scope
pub fn set_coverage(coverage: Coverage) {
    COVERAGE.with(|c| c.set(coverage));
}

pub fn coverage() -> Coverage {
    COVERAGE.with(Cell::get)
}

/// the reason a run that asked for no receipts records in its checkpoints
pub const DISABLED: &str = "disabled by configuration";

/// select conservation diagnostics for the run on this march thread
pub fn request(receipts: bool) {
    REQUESTED.with(|enabled| enabled.set(receipts));
}

/// whether this march thread's run requested conservation diagnostics
pub fn requested() -> bool {
    REQUESTED.with(Cell::get)
}

/// `Ok` where the run asked for its receipts, the reason its checkpoints carry otherwise
pub fn requested_status() -> Result<(), String> {
    if requested() { Ok(()) } else { Err(DISABLED.to_string()) }
}

/// declare that this thread's run books no receipts, with the reason a reader of its
/// checkpoints sees: the run's own choice where it asked for none, `reason` otherwise
pub fn declare_absent(reason: &str) {
    let reason = if requested() { reason } else { DISABLED };
    BOOKED.with(|b| b.set(false));
    ABSENT.with(|a| *a.borrow_mut() = Some(reason.to_string()));
}

/// declare that this thread's run books receipts, ahead of the scope its driver opens: a
/// checkpoint written before the first step then carries the totals the run starts from
pub fn declare_booked() {
    BOOKED.with(|b| b.set(true));
    ABSENT.with(|a| *a.borrow_mut() = None);
}

/// declare what a driver's receipt status decides
pub fn declare(status: Result<(), String>) {
    match status {
        Ok(()) => declare_booked(),
        Err(reason) => declare_absent(&reason),
    }
}

/// whether this thread's run declared that it books receipts or that it books none
pub fn decided() -> bool {
    BOOKED.with(Cell::get) || absent().is_some()
}

/// the reason this thread's run books no receipts, where its driver declared one
pub fn absent() -> Option<String> {
    ABSENT.with(|a| a.borrow().clone())
}

/// the accepted totals a checkpoint written on this thread carries: the open or closed scope's,
/// or before the scope opens the totals the run starts from, a restart's seed or none booked
pub fn carried() -> Option<ConservationLedger> {
    if scope_was_opened() {
        return Some(ledger_report().1);
    }
    let seed = RESTART_SEED.with(|cell| {
        let seed = cell.take();
        cell.set(seed);
        seed
    });
    seed.or_else(|| BOOKED.with(Cell::get).then(ConservationLedger::default))
}

/// the accepted totals a restarted run continues, set on the run's thread before its driver
/// opens the scope
pub fn set_restart_seed(accepted: ConservationLedger) {
    RESTART_SEED.with(|cell| cell.set(Some(accepted)));
}

/// the restart seed, once
pub fn take_restart_seed() -> Option<ConservationLedger> {
    RESTART_SEED.with(|cell| cell.take())
}

/// the accepted lowest density and specific internal energy since the previous call, which a
/// checkpoint writer records beside the cumulative totals
pub fn take_window() -> (Extreme, Extreme) {
    with_book(|b| std::mem::take(&mut b.window))
}

fn with_book<R>(f: impl FnOnce(&mut Book) -> R) -> R {
    BOOK.with(|cell| {
        let mut b = cell.get();
        let r = f(&mut b);
        cell.set(b);
        r
    })
}

fn require_open(b: &Book, what: &str) {
    assert!(b.open, "conservation ledger {what} outside a scope: the run opens one before any fold books");
}

/// whether this thread's scope is open; the folds book only then
pub fn scope_is_open() -> bool {
    BOOK.with(|cell| cell.get().open)
}

/// whether a scope opened on this thread; its run's totals stay readable after it closes, for the
/// final checkpoint the run writes after its march
pub fn scope_was_opened() -> bool {
    BOOK.with(|cell| cell.get().opened)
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

/// one participant's part of the stage being folded, in the words the participants of a
/// distributed march hand one another before the stage closes
pub struct StagePart {
    /// `STAGE_PART_WORDS` words
    pub fixed: Vec<u64>,
    /// the corrected cells, three words each
    pub cells: Vec<u64>,
}

/// take this thread's part of the stage being folded, leaving the stage empty
pub fn take_stage_part() -> StagePart {
    let stage = STAGE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let mut fixed = vec![0u64; STAGE_PART_WORDS];
    fixed[0] = if stage.weight.is_some() { PART_HAS_WEIGHT } else { 0 }
        | if stage.rounded.is_some() { PART_HAS_ROUNDED } else { 0 }
        | if stage.extremes.is_some() { PART_HAS_EXTREMES } else { 0 }
        | if stage.corrected.is_some() { PART_HAS_CORRECTED } else { 0 };
    fixed[1] = stage.weight.unwrap_or(0.0).to_bits();
    fixed[2] = stage.wall_parts as u64;
    let corrected = stage.corrected.unwrap_or_default();
    fixed[3] = corrected.len() as u64;
    let (density, specific) = stage.extremes.unwrap_or_default();
    for (at, extreme) in [(4, density), (8, specific)] {
        fixed[at] = extreme.value.to_bits();
        for ax in 0..3 {
            fixed[at + 1 + ax] = extreme.cell[ax] as i64 as u64;
        }
    }
    for (axis, side, sums) in &stage.sums {
        let at = 12 + (2 * axis + side) * (1 + 5 * ExactSum::WORDS);
        fixed[at] = 1;
        for (ii, sum) in [&sums.mass, &sums.mass_in, &sums.energy, &sums.angular_momentum, &sums.potential].into_iter().enumerate() {
            let words = at + 1 + ii * ExactSum::WORDS;
            fixed[words..words + ExactSum::WORDS].copy_from_slice(&sum.to_words());
        }
    }
    let cells = corrected.iter().flat_map(|cell| cell.map(|x| x as i64 as u64)).collect();
    StagePart { fixed, cells }
}

/// take this thread's part of the stage being folded, leaving the stage empty, in the compact
/// words of `StagePart::compact`, written from the stage's own sums, and the count of
/// corrected-cell words among them
pub fn take_stage_compact() -> (Vec<u64>, usize) {
    let stage = STAGE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let marks = if stage.weight.is_some() { PART_HAS_WEIGHT } else { 0 }
        | if stage.rounded.is_some() { PART_HAS_ROUNDED } else { 0 }
        | if stage.extremes.is_some() { PART_HAS_EXTREMES } else { 0 }
        | if stage.corrected.is_some() { PART_HAS_CORRECTED } else { 0 };
    let corrected = stage.corrected.unwrap_or_default();
    let mut walls: Vec<(usize, &WallSums)> = stage.sums.iter().map(|(axis, side, sums)| (2 * axis + side, sums)).collect();
    walls.sort_by_key(|(wall, _)| *wall);
    let mask = walls.iter().fold(0u64, |mask, (wall, _)| mask | 1 << wall);
    let mut out = vec![marks, stage.weight.unwrap_or(0.0).to_bits(), stage.wall_parts as u64, corrected.len() as u64, mask];
    if let Some((density, specific)) = stage.extremes {
        for extreme in [density, specific] {
            out.push(extreme.value.to_bits());
            out.extend(extreme.cell.map(|x| x as i64 as u64));
        }
    }
    for (_, sums) in walls {
        for sum in [&sums.mass, &sums.mass_in, &sums.energy, &sums.angular_momentum, &sums.potential] {
            sum.to_compact_words(&mut out);
        }
    }
    out.extend(corrected.iter().flat_map(|cell| cell.map(|x| x as i64 as u64)));
    (out, 3 * corrected.len())
}

impl StagePart {
    /// the part in the words a participant leaves with the one that books the stage: the marks,
    /// the weight, the count of wall parts and of corrected cells, the minima where the part
    /// holds them, a mask of the walls the part touches with each one's five sums in their
    /// compact form, then the corrected cells. a part touching no wall travels in its head alone
    pub fn compact(&self) -> Vec<u64> {
        let fixed = &self.fixed;
        let wall_at = |wall: usize| 12 + wall * (1 + 5 * ExactSum::WORDS);
        let walls = (0..6).filter(|&wall| fixed[wall_at(wall)] == 1).fold(0u64, |mask, wall| mask | 1 << wall);
        let mut out = vec![fixed[0], fixed[1], fixed[2], fixed[3], walls];
        if fixed[0] & PART_HAS_EXTREMES != 0 {
            out.extend_from_slice(&fixed[4..12]);
        }
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            for ii in 0..5 {
                let words = wall_at(wall) + 1 + ii * ExactSum::WORDS;
                ExactSum::from_words(&fixed[words..words + ExactSum::WORDS]).expect("a part's own sum").to_compact_words(&mut out);
            }
        }
        out.extend_from_slice(&self.cells);
        out
    }

    /// the part `compact` wrote
    pub fn from_compact(words: &[u64]) -> Result<Self, String> {
        let short = || format!("a stage part of {} compact words ends inside its contents", words.len());
        let head = words.get(..5).ok_or_else(short)?;
        let mut fixed = vec![0u64; STAGE_PART_WORDS];
        fixed[..4].copy_from_slice(&head[..4]);
        let (walls, mut at) = (head[4], 5);
        if walls >= 1 << 6 {
            return Err(format!("a stage part's wall mask {walls:#x} names no set of walls"));
        }
        if head[0] & PART_HAS_EXTREMES != 0 {
            fixed[4..12].copy_from_slice(words.get(at..at + 8).ok_or_else(short)?);
            at += 8;
        }
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            let base = 12 + wall * (1 + 5 * ExactSum::WORDS);
            fixed[base] = 1;
            for ii in 0..5 {
                let (sum, used) = ExactSum::from_compact_words(words.get(at..).ok_or_else(short)?)?;
                let to = base + 1 + ii * ExactSum::WORDS;
                fixed[to..to + ExactSum::WORDS].copy_from_slice(&sum.to_words());
                at += used;
            }
        }
        let cells = words[at..].to_vec();
        if cells.len() as u64 != 3 * head[3] {
            return Err(format!("a stage part states {} corrected cells and carries {} words of cells", head[3], cells.len()));
        }
        Ok(Self { fixed, cells })
    }
}

/// a stage folded from the participants' parts one at a time, held apart from this thread's
/// open stage until every part has validated and `publish` makes it the open stage. the wall
/// sums merge exactly, the minima take the lower by the tie rule of one grid's reduction, the
/// weight is the one every part booked and the corrected cells join in the participants' order,
/// so the stage closes as the whole grid's whatever the partition. a part that fails to validate
/// leaves the merge to be dropped: nothing of it reaches the open stage
#[derive(Default)]
pub struct StageMerge {
    stage: OpenStage,
    parts: usize,
}

impl StageMerge {
    pub fn new() -> Self {
        Self::default()
    }

    /// the head every part carries: its marks, its weight, its count of wall parts and its minima
    fn fold_head(&mut self, marks: u64, weight_bits: u64, wall_parts: u64, minima: Option<&[u64]>) -> Result<(), String> {
        let part = self.parts;
        if marks & !(PART_HAS_WEIGHT | PART_HAS_ROUNDED | PART_HAS_EXTREMES | PART_HAS_CORRECTED) != 0 {
            return Err(format!("part {part} of the stage's receipts is missing or malformed"));
        }
        if marks & PART_HAS_ROUNDED != 0 {
            return Err(format!("part {part} of the stage's receipts holds rounded wall rates, which stand for one whole grid"));
        }
        if marks & PART_HAS_WEIGHT != 0 {
            let weight = f64::from_bits(weight_bits);
            match self.stage.weight {
                None => self.stage.weight = Some(weight),
                Some(held) if held.to_bits() == weight.to_bits() => {}
                Some(held) => return Err(format!("part {part} of the stage's receipts books the weight {weight:e} against {held:e}")),
            }
        }
        self.stage.wall_parts += wall_parts as usize;
        if let Some(words) = minima {
            let extreme = |at: usize| Extreme { value: f64::from_bits(words[at]), cell: std::array::from_fn(|ax| words[at + 1 + ax] as i64 as isize) };
            let (density, specific) = (extreme(0), extreme(4));
            match &mut self.stage.extremes {
                None => self.stage.extremes = Some((density, specific)),
                Some((held_density, held_specific)) => {
                    held_density.lower_of_parts(&density);
                    held_specific.lower_of_parts(&specific);
                }
            }
        }
        if marks & PART_HAS_CORRECTED != 0 {
            self.stage.corrected.get_or_insert_with(Vec::new);
        }
        Ok(())
    }

    /// one of a wall's five sums, merged exactly into the wall's held sum
    fn fold_sum(&mut self, wall: usize, channel: usize, sum: &ExactSum) {
        let (axis, side) = (wall / 2, wall % 2);
        let at = match self.stage.sums.iter().position(|(a, s, _)| (*a, *s) == (axis, side)) {
            Some(at) => at,
            None => {
                self.stage.sums.push((axis, side, WallSums::default()));
                self.stage.sums.len() - 1
            }
        };
        let held = &mut self.stage.sums[at].2;
        [&mut held.mass, &mut held.mass_in, &mut held.energy, &mut held.angular_momentum, &mut held.potential][channel].merge(sum);
    }

    /// the cells a part corrected, `stated` of them in three words each
    fn fold_cells(&mut self, stated: u64, cells: &[u64]) -> Result<(), String> {
        if stated.checked_mul(3) != Some(cells.len() as u64) {
            return Err(format!("part {} of the stage's receipts states {stated} corrected cells and carries {} words of cells", self.parts, cells.len()));
        }
        if stated > 0 {
            self.stage.corrected.get_or_insert_with(Vec::new).extend(cells.chunks_exact(3).map(|c| [c[0] as i64 as isize, c[1] as i64 as isize, c[2] as i64 as isize]));
        }
        Ok(())
    }

    /// fold the next participant's part from its compact form, one sum at a time
    pub fn fold_compact(&mut self, words: &[u64]) -> Result<(), String> {
        let part = self.parts;
        let short = move || format!("part {part} of the stage's receipts, {} compact words, ends inside its contents", words.len());
        let head = words.get(..5).ok_or_else(short)?;
        let (marks, walls, mut at) = (head[0], head[4], 5);
        if walls >= 1 << 6 {
            return Err(format!("part {} of the stage's receipts names the walls {walls:#x}, no set of walls", self.parts));
        }
        let minima = if marks & PART_HAS_EXTREMES != 0 {
            at += 8;
            Some(words.get(at - 8..at).ok_or_else(short)?)
        } else {
            None
        };
        self.fold_head(marks, head[1], head[2], minima)?;
        for wall in (0..6).filter(|wall| walls & 1 << wall != 0) {
            for channel in 0..5 {
                let (sum, used) = ExactSum::from_compact_words(words.get(at..).ok_or_else(short)?)
                    .map_err(|detail| format!("part {part} of the stage's receipts, sum {channel} of wall {wall}: {detail}"))?;
                self.fold_sum(wall, channel, &sum);
                at += used;
            }
        }
        self.fold_cells(head[3], &words[at..])?;
        self.parts += 1;
        Ok(())
    }

    /// fold the next participant's part from its fixed words and its corrected cells
    pub fn fold_fixed(&mut self, fixed: &[u64], cells: &[u64]) -> Result<(), String> {
        if fixed.len() != STAGE_PART_WORDS {
            return Err(format!("part {} of the stage's receipts holds {} words of {STAGE_PART_WORDS}", self.parts, fixed.len()));
        }
        self.fold_head(fixed[0], fixed[1], fixed[2], (fixed[0] & PART_HAS_EXTREMES != 0).then(|| &fixed[4..12]))?;
        for wall in 0..6 {
            let at = 12 + wall * (1 + 5 * ExactSum::WORDS);
            if fixed[at] != 1 {
                continue;
            }
            for channel in 0..5 {
                let words = at + 1 + channel * ExactSum::WORDS;
                self.fold_sum(wall, channel, &ExactSum::from_words(&fixed[words..words + ExactSum::WORDS])?);
            }
        }
        self.fold_cells(fixed[3], cells)?;
        self.parts += 1;
        Ok(())
    }

    /// the words the merge holds decoded, calculated from the lengths of its contents: its head
    /// and minima, five sums in their full digits for each wall some part touched, and the
    /// corrected cells. spare vector capacity and the allocator's overhead lie outside the count.
    /// the count of parts leaves it unchanged; one further sum is decoded at a time while a part
    /// folds
    pub fn decoded_words(&self) -> usize {
        12 + self.stage.sums.len() * 5 * ExactSum::WORDS + 3 * self.stage.corrected.as_ref().map_or(0, Vec::len)
    }

    /// make the merged stage this thread's open stage
    pub fn publish(self) {
        STAGE.with(|s| *s.borrow_mut() = self.stage);
    }
}

/// make this thread's stage the merge of the parts every participant left in their compact
/// form, in the participants' order
pub fn put_merged_compact_stage(parts: &[Vec<u64>]) -> Result<(), String> {
    let mut merge = StageMerge::new();
    parts.iter().try_for_each(|words| merge.fold_compact(words))?;
    merge.publish();
    Ok(())
}

/// the count of corrected cells a part's fixed words state
pub fn stage_part_corrected(fixed: &[u64]) -> usize {
    fixed[3] as usize
}

/// make this thread's stage the merge of every participant's part: `parts` holds each part's
/// fixed words in the participants' order and `cells` their corrected cells in the same order
pub fn put_merged_stage(parts: &[&[u64]], cells: &[u64]) -> Result<(), String> {
    let mut merge = StageMerge::new();
    let mut at = 0;
    for part in parts {
        // a count no part of this stage can hold leaves the part to be refused by its marks or cells
        let own = part.get(3).copied().unwrap_or(0).saturating_mul(3).min(cells.len() as u64 + 1) as usize;
        merge.fold_fixed(part, cells.get(at..at + own).unwrap_or(&[]))?;
        at += own;
    }
    if at != cells.len() {
        return Err(format!("the stage's parts state {} words of corrected cells and {} arrived", at, cells.len()));
    }
    merge.publish();
    Ok(())
}

/// whether a stage holds parts booked and not yet closed
fn stage_is_open() -> bool {
    STAGE.with(|s| {
        let stage = s.borrow();
        stage.wall_parts > 0 || stage.extremes.is_some() || stage.corrected.is_some()
    })
}

/// book one stage's wall transport rates, at `weight` = dt x ac x the stage's downstream weight
pub fn record_stage(rates: &[[Transport; 2]; 3], weight: f64) {
    assert!(weight.is_finite() && weight >= 0.0, "conservation ledger: stage weight {weight}");
    with_book(|b| {
        require_open(b, "record_stage");
        for target in [&mut b.attempted, &mut b.pending] {
            for (mine, rate) in target.outflow.iter_mut().flatten().zip(rates.iter().flatten()) {
                mine.add_scaled(rate, weight);
            }
            target.stages += 1;
        }
    });
}

/// the cells one stage's first-order flux correction corrected, each by its whole-grid index
pub fn record_correction(cells: &[[isize; 3]]) {
    let count = cells.len() as u64;
    with_book(|b| {
        require_open(b, "record_correction");
        for target in [&mut b.attempted, &mut b.pending] {
            target.corrected_cell_stages += count;
            target.max_corrected_in_stage = target.max_corrected_in_stage.max(count);
        }
    });
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        for cell in cells {
            *c.pending.entry(*cell).or_insert(0) += 1;
        }
    });
}

/// the accepted correction count per cell, sorted by cell
pub fn corrections_report() -> Vec<([isize; 3], u64)> {
    CORRECTIONS.with(|c| {
        let mut v: Vec<_> = c.borrow().accepted.iter().map(|(k, n)| (*k, *n)).collect();
        v.sort();
        v
    })
}

/// the accepted per-cell correction counts a restarted run continues, set before its scope opens
pub fn set_corrections_seed(counts: Vec<([isize; 3], u64)>) {
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        c.pending.clear();
        c.accepted = counts.into_iter().collect();
    });
    CORRECTIONS_SEEDED.with(|flag| flag.set(true));
}

/// book the lowest density and specific internal energy one stage's output holds
pub fn record_extremes(density: Extreme, specific_internal: Extreme) {
    with_book(|b| {
        require_open(b, "record_extremes");
        for target in [&mut b.attempted, &mut b.pending] {
            target.lowest_density.lower(&density);
            target.lowest_specific_internal.lower(&specific_internal);
        }
    });
}

/// book one application of the viscous operator
pub fn record_viscous(receipt: &ViscousReceipt) {
    with_book(|b| {
        require_open(b, "record_viscous");
        for target in [&mut b.attempted, &mut b.pending] {
            target.viscous_torque_in += receipt.torque_in;
            target.viscous_work_in += receipt.work_in;
            target.viscous_heating += receipt.energy_change - receipt.kinetic_change;
            target.viscous_energy_change += receipt.energy_change;
            target.viscous_angular_momentum_change += receipt.angular_momentum_change;
            target.viscous_steps += 1;
        }
    });
}

/// the accepted step: its pending receipts join the accepted totals
pub fn step_commit() {
    assert!(!stage_is_open(), "conservation ledger: a step commits with a stage's parts booked and never closed");
    with_book(|b| {
        require_open(b, "commit");
        let pending = b.pending;
        b.accepted.fold(&pending);
        b.window.0.lower(&pending.lowest_density);
        b.window.1.lower(&pending.lowest_specific_internal);
        b.pending = ConservationLedger::default();
    });
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        let pending = std::mem::take(&mut c.pending);
        for (cell, n) in pending {
            *c.accepted.entry(cell).or_insert(0) += n;
        }
    });
}

/// the retried step: its pending receipts describe a discarded state and leave the totals alone
pub fn step_discard() {
    with_book(|b| {
        require_open(b, "discard");
        b.pending = ConservationLedger::default();
    });
    STAGE.with(|s| *s.borrow_mut() = OpenStage::default());
    CORRECTIONS.with(|c| c.borrow_mut().pending.clear());
}

/// this thread's (attempted, accepted) totals, queryable during a run and after its scope closes.
/// the accepted totals describe the solution. the attempted totals add the parts the tiles that
/// finished a rejected stage booked, a partial diagnostic whose stage count follows the partition
pub fn ledger_report() -> (ConservationLedger, ConservationLedger) {
    BOOK.with(|cell| {
        let b = cell.get();
        (b.attempted, b.accepted)
    })
}

/// the totals of a run executed on another thread, handed to this one
pub fn ledger_adopt(attempted: ConservationLedger, accepted: ConservationLedger) {
    with_book(|b| {
        assert!(!b.open, "conservation ledger adopted inside an open scope");
        b.attempted = attempted;
        b.accepted = accepted;
    });
}

/// the totals as a flat list of numbers, for checkpoint metadata: the outflow by axis, side and
/// quantity, the viscous terms, the extremes with their cells, and the counts
pub fn to_values(l: &ConservationLedger) -> Vec<f64> {
    let mut out = Vec::new();
    for t in l.outflow.iter().flatten() {
        out.extend([t.mass, t.angular_momentum, t.energy, t.mass_in]);
    }
    out.extend([l.viscous_torque_in, l.viscous_work_in, l.viscous_heating, l.viscous_energy_change, l.viscous_angular_momentum_change]);
    for e in [l.lowest_density, l.lowest_specific_internal] {
        out.push(e.value);
        out.extend(e.cell.map(|c| c as f64));
    }
    out.extend([l.stages as f64, l.viscous_steps as f64, l.corrected_cell_stages as f64, l.max_corrected_in_stage as f64]);
    out
}

/// the inverse of [`to_values`]
pub fn from_values(v: &[f64]) -> ConservationLedger {
    // a ledger written before the correction counts holds the 39 values that precede them
    assert!(v.len() == VALUES || v.len() == VALUES - 2, "a conservation ledger holds {VALUES} values; {} given", v.len());
    let mut l = ConservationLedger::default();
    for (k, t) in l.outflow.iter_mut().flatten().enumerate() {
        *t = Transport { mass: v[4 * k], angular_momentum: v[4 * k + 1], energy: v[4 * k + 2], mass_in: v[4 * k + 3] };
    }
    let rest = &v[24..];
    l.viscous_torque_in = rest[0];
    l.viscous_work_in = rest[1];
    l.viscous_heating = rest[2];
    l.viscous_energy_change = rest[3];
    l.viscous_angular_momentum_change = rest[4];
    let extreme = |at: usize| Extreme { value: rest[at], cell: [rest[at + 1] as isize, rest[at + 2] as isize, rest[at + 3] as isize] };
    l.lowest_density = extreme(5);
    l.lowest_specific_internal = extreme(9);
    l.stages = rest[13] as u64;
    l.viscous_steps = rest[14] as u64;
    if v.len() == VALUES {
        l.corrected_cell_stages = rest[15] as u64;
        l.max_corrected_in_stage = rest[16] as u64;
    }
    l
}

/// the length of [`to_values`]
pub const VALUES: usize = 24 + 5 + 8 + 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_runs_keep_their_own_receipt_selection() {
        request(false);
        std::thread::spawn(|| {
            request(true);
            assert_eq!(requested_status(), Ok(()));
        })
        .join()
        .unwrap();
        assert_eq!(requested_status(), Err(DISABLED.to_owned()));
    }

    fn rates(mass: f64) -> [[Transport; 2]; 3] {
        let mut r = [[Transport::default(); 2]; 3];
        r[0][1] = Transport { mass, angular_momentum: 2.0 * mass, energy: 3.0 * mass, mass_in: 4.0 * mass };
        r
    }

    #[test]
    fn a_retried_step_leaves_the_accepted_totals_and_enters_the_attempted() {
        let scope = open_scope();
        record_stage(&rates(1.0), 0.5);
        record_extremes(Extreme { value: 2.0, cell: [1, 2, 0] }, Extreme { value: -1.0, cell: [3, 4, 0] });
        step_discard();
        record_stage(&rates(1.0), 0.25);
        record_viscous(&ViscousReceipt { torque_in: 1.0, work_in: 2.0, energy_change: 2.0, kinetic_change: 0.5, angular_momentum_change: 1.0 });
        step_commit();
        let accepted = scope.accepted();
        drop(scope);
        let (attempted, _) = ledger_report();
        assert_eq!(accepted.outflow[0][1], Transport { mass: 0.25, angular_momentum: 0.5, energy: 0.75, mass_in: 1.0 });
        assert_eq!(attempted.outflow[0][1].mass, 0.75);
        assert_eq!(accepted.stages, 1);
        assert_eq!(attempted.stages, 2);
        assert_eq!(accepted.lowest_specific_internal, Extreme::default(), "a discarded stage's extreme reached the accepted totals");
        assert_eq!(attempted.lowest_specific_internal.cell, [3, 4, 0]);
        assert_eq!(accepted.viscous_heating, 1.5);
        assert_eq!(accepted.viscous_work_in, 2.0);
    }

    #[test]
    fn the_totals_survive_their_flat_form_and_a_restart_continues_them() {
        let scope = open_scope();
        record_stage(&rates(0.125), 1.0);
        record_extremes(Extreme { value: 0.5, cell: [7, 8, 0] }, Extreme { value: f64::NAN, cell: [9, 1, 0] });
        record_viscous(&ViscousReceipt { torque_in: -1.0, work_in: 0.25, energy_change: 0.25, kinetic_change: -0.5, angular_momentum_change: -1.0 });
        step_commit();
        let first = scope.accepted();
        drop(scope);
        assert!(scope_was_opened() && !scope_is_open(), "a closed scope leaves its run's totals readable");
        // the bit patterns: the totals hold a NaN extreme, which compares unequal to itself
        let bits = |l: &ConservationLedger| to_values(l).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&ledger_report().1), bits(&first), "the totals after the scope closed");
        let values = to_values(&first);
        assert_eq!(values.len(), VALUES);
        let back = from_values(&values);
        assert_eq!(back.outflow, first.outflow);
        assert_eq!(back.lowest_density, first.lowest_density);
        assert!(back.lowest_specific_internal.value.is_nan() && back.lowest_specific_internal.cell == [9, 1, 0]);
        set_restart_seed(back);
        let resumed = open_scope_from(take_restart_seed().expect("the seed"));
        assert!(take_restart_seed().is_none(), "the seed is taken once");
        record_stage(&rates(0.125), 1.0);
        step_commit();
        assert_eq!(resumed.accepted().outflow[0][1].mass, 0.25);
        assert_eq!(resumed.accepted().stages, 2);
        drop(resumed);
    }

    // two participants' parts, handed over as words and merged, close as the stage one participant
    // holding both parts closes: the same totals, minima and corrected cells, bit for bit
    #[test]
    fn two_participants_parts_merge_into_the_stage_one_participant_books() {
        fn wall(seed: f64) -> WallSums {
            let sum = |values: &[f64]| {
                let mut s = ExactSum::new();
                values.iter().for_each(|v| s.add(*v));
                s
            };
            WallSums {
                mass: sum(&[seed, 1e-17 * seed, -0.3]),
                mass_in: sum(&[0.25 * seed]),
                energy: sum(&[1e16, seed, -1e16]),
                angular_momentum: sum(&[seed / 3.0]),
                potential: sum(&[-seed / 7.0]),
            }
        }
        // the first part owns the low radial wall and a share of the high polar one; the second
        // the high radial wall and the rest of the polar one
        let book = |part: usize| {
            if part == 0 {
                book_stage_walls(StageWalls::Sums(vec![(0, 0, wall(1.1)), (1, 1, wall(0.4))]), 0.125);
                book_stage_extremes(Extreme { value: 0.5, cell: [3, 2, 0] }, Extreme { value: 0.25, cell: [1, 1, 0] });
                book_stage_correction(&[[4, 2, 0]]);
            } else {
                book_stage_walls(StageWalls::Sums(vec![(0, 1, wall(2.3)), (1, 1, wall(0.9))]), 0.125);
                book_stage_extremes(Extreme { value: 0.5, cell: [9, 1, 0] }, Extreme { value: 0.75, cell: [8, 5, 0] });
                book_stage_correction(&[[11, 6, 0], [-1, 6, 0]]);
            }
        };
        let (together, together_cells) = std::thread::spawn(move || {
            let _scope = open_scope();
            book(0);
            book(1);
            close_stage();
            step_commit();
            (to_values(&ledger_report().1), corrections_report())
        })
        .join()
        .unwrap();
        let (merged, merged_cells) = std::thread::spawn(move || {
            let _scope = open_scope();
            book(0);
            let first = take_stage_part();
            assert!(!stage_is_open(), "the part was taken");
            book(1);
            let second = take_stage_part();
            assert_eq!((stage_part_corrected(&first.fixed), stage_part_corrected(&second.fixed)), (1, 2));
            let cells: Vec<u64> = first.cells.iter().chain(&second.cells).copied().collect();
            put_merged_stage(&[&first.fixed, &second.fixed], &cells).unwrap();
            close_stage();
            step_commit();
            (to_values(&ledger_report().1), corrections_report())
        })
        .join()
        .unwrap();
        // the compact form each participant leaves with the one that books merges to the same stage
        let (compact, compact_cells, lengths) = std::thread::spawn(move || {
            let _scope = open_scope();
            book(0);
            let first = take_stage_part().compact();
            book(1);
            let second = take_stage_part().compact();
            // the stage's own sums write the same words
            book(0);
            assert_eq!(take_stage_compact(), (first.clone(), 3));
            book(1);
            assert_eq!(take_stage_compact(), (second.clone(), 6));
            // a participant whose tiles touch no wall and corrected nothing leaves its head and minima
            book_stage_walls(StageWalls::Sums(vec![]), 0.125);
            book_stage_extremes(Extreme { value: 0.9, cell: [5, 5, 0] }, Extreme { value: 0.8, cell: [5, 5, 0] });
            book_stage_correction(&[]);
            let inner = take_stage_part().compact();
            let lengths = (first.len(), second.len(), inner.len());
            put_merged_compact_stage(&[first, second, inner]).unwrap();
            close_stage();
            step_commit();
            (to_values(&ledger_report().1), corrections_report(), lengths)
        })
        .join()
        .unwrap();
        assert_eq!(compact.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), together.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(compact_cells, together_cells);
        assert_eq!(lengths.2, 13, "a part without walls or corrected cells is its head and its minima");
        assert!(lengths.0 < 120 && lengths.1 < 120, "two walls of five sums and the cells took {lengths:?} words against {STAGE_PART_WORDS}");
        assert!(StagePart::from_compact(&[0, 0, 0, 0]).is_err() && StagePart::from_compact(&[0, 0, 0, 2, 0, 1, 2, 3]).is_err());
        assert!(together[0] != 0.0 && together[4] != 0.0, "the walls booked nothing");
        assert_eq!(merged.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), together.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(merged_cells, together_cells);
        assert_eq!(merged_cells.len(), 3);
        // the equal minima kept the cell lowest along the last axis
        assert_eq!(ledger_values_density_cell(&merged), [9.0, 1.0]);
        // a part of rounded rates, a part cut short and parts of different weights are refused
        std::thread::spawn(|| {
            let _scope = open_scope();
            book_stage_walls(StageWalls::Rounded([[Transport::default(); 2]; 3]), 0.125);
            let rounded = take_stage_part();
            assert!(put_merged_stage(&[&rounded.fixed], &[]).unwrap_err().contains("rounded"));
            assert!(put_merged_stage(&[&rounded.fixed[..40]], &[]).is_err());
            book_stage_walls(StageWalls::Sums(vec![]), 0.125);
            let one = take_stage_part();
            book_stage_walls(StageWalls::Sums(vec![]), 0.25);
            let other = take_stage_part();
            assert!(put_merged_stage(&[&one.fixed, &other.fixed], &[]).unwrap_err().contains("weight"));
            assert!(put_merged_stage(&[&vec![u64::MAX; STAGE_PART_WORDS]], &[]).unwrap_err().contains("missing"));
        })
        .join()
        .unwrap();
    }

    /// the cell of the lowest density in a ledger's flat form, its first two indices
    fn ledger_values_density_cell(values: &[f64]) -> [f64; 2] {
        [values[24 + 6], values[24 + 7]]
    }

    // the participant that books a stage folds the parts one at a time into a merge of its own
    // and publishes it after the last part validates: a last part cut short inside a sum, one
    // stating more cells than it carries, or one of another weight leaves this thread's stage
    // empty, so the stage closes as nothing and the step commits no receipt. the same parts with
    // a sound last one book the stage
    #[test]
    fn a_malformed_last_part_leaves_no_part_of_the_merge_visible() {
        fn parts() -> Vec<Vec<u64>> {
            let sum = |value: f64| {
                let mut s = ExactSum::new();
                s.add(value);
                s
            };
            let wall = |seed: f64| WallSums { mass: sum(seed), mass_in: sum(0.5 * seed), energy: sum(-seed), angular_momentum: sum(seed / 3.0), potential: sum(seed / 7.0) };
            (0..3)
                .map(|part| {
                    book_stage_walls(StageWalls::Sums(vec![(0, part % 2, wall(1.0 + part as f64))]), 0.125);
                    book_stage_extremes(Extreme { value: 0.5 - 0.1 * part as f64, cell: [part as isize, 0, 0] }, Extreme { value: 0.25, cell: [part as isize, 1, 0] });
                    book_stage_correction(&[[part as isize, 2, 0]]);
                    take_stage_part().compact()
                })
                .collect()
        }
        let attempt = |spoil: fn(&mut Vec<u64>)| {
            std::thread::spawn(move || {
                let _scope = open_scope();
                let mut parts = parts();
                spoil(&mut parts[2]);
                assert!(!stage_is_open(), "the parts were taken");
                let mut merge = StageMerge::new();
                let folded = parts.iter().try_for_each(|part| merge.fold_compact(part));
                // the first two parts are in the merge, and in the merge alone
                assert!(merge.decoded_words() > 12 + 5 * ExactSum::WORDS && !stage_is_open());
                let outcome = folded.map(|()| merge.publish());
                let visible = stage_is_open();
                close_stage();
                step_commit();
                (outcome, visible, ledger_report().1, corrections_report())
            })
            .join()
            .unwrap()
        };
        let (outcome, visible, ledger, cells) = attempt(|_| {});
        assert!(outcome.is_ok() && visible);
        assert_eq!((ledger.stages, ledger.lowest_density.cell, cells.len()), (1, [2, 0, 0], 3));
        assert!(ledger.outflow[0][0].mass != 0.0 && ledger.outflow[0][1].mass != 0.0);
        let spoiled: [(fn(&mut Vec<u64>), &str); 4] = [
            (|part| part.truncate(part.len() - 5), "of wall 0"),
            (|part| part.truncate(20), "of wall 0"),
            (|part| part[3] = 2, "cells"),
            (|part| part[1] = 0.25f64.to_bits(), "weight"),
        ];
        for (spoil, reason) in spoiled {
            let (outcome, visible, ledger, cells) = attempt(spoil);
            let detail = outcome.expect_err("a malformed last part merged");
            assert!(detail.contains("part 2") && detail.contains(reason), "{detail}");
            assert!(!visible, "a merge that failed on its last part reached the open stage ({reason})");
            assert_eq!(to_values(&ledger).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), to_values(&ConservationLedger::default()).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{reason}");
            assert!(cells.is_empty(), "{reason}");
        }
    }

    // a restart hands on the coverage its file records; totals without a record cover the run
    // exactly when every stage of every step the file took was counted, and a file without totals
    // starts the coverage where it stands
    #[test]
    fn a_restart_continues_recorded_coverage_and_counts_unrecorded_totals() {
        for coverage in [Coverage::From(0), Coverage::From(137), Coverage::Counted(300), Coverage::Unknown] {
            assert_eq!(Coverage::parse(&coverage.text()), Ok(coverage));
            assert_eq!(Coverage::of_restart(Some(8), Some(coverage), true, 500, Some(2)), coverage, "a verified record is handed on");
        }
        assert!(Coverage::parse("from the start").is_err() && Coverage::parse("").is_err());
        assert_eq!(Coverage::of_restart(Some(600), None, false, 300, Some(2)), Coverage::Counted(300));
        assert_eq!(Coverage::of_restart(Some(200), None, false, 300, Some(2)), Coverage::Unknown, "100 of 300 steps were booked");
        assert_eq!(Coverage::of_restart(Some(602), None, false, 300, Some(2)), Coverage::Unknown);
        assert_eq!(Coverage::of_restart(Some(600), None, false, 300, None), Coverage::Unknown, "a file naming no integrator counts against no step");
        assert_eq!(Coverage::of_restart(None, None, false, 200, Some(2)), Coverage::From(200));
        assert_eq!(Coverage::of_restart(None, None, false, 0, Some(2)), Coverage::From(0));
    }

    // a record without the mark stands exactly when the stage count is that of the steps since
    // the iteration it names: 200 stages at iteration 300 under an explicit 0 cover unknown steps
    #[test]
    fn an_unverified_record_stands_only_with_the_stage_count_of_its_steps() {
        let of = |stages, recorded| Coverage::of_restart(Some(stages), Some(recorded), false, 300, Some(2));
        assert_eq!(of(200, Coverage::From(0)), Coverage::Unknown);
        assert_eq!(of(600, Coverage::From(0)), Coverage::From(0));
        assert_eq!(of(200, Coverage::From(200)), Coverage::From(200), "a run resumed at 200 that booked every step since");
        assert_eq!(of(200, Coverage::From(250)), Coverage::Unknown);
        assert_eq!(of(0, Coverage::From(301)), Coverage::Unknown, "a record naming an iteration the file has not reached");
        assert_eq!(of(600, Coverage::Counted(100)), Coverage::Counted(100));
        assert_eq!(of(598, Coverage::Counted(100)), Coverage::Unknown);
        assert_eq!(of(200, Coverage::Unknown), Coverage::Unknown);
        assert_eq!(Coverage::of_restart(Some(200), Some(Coverage::From(0)), true, 300, Some(2)), Coverage::From(0), "the mark vouches for the record");
        assert_eq!(Coverage::of_restart(Some(200), Some(Coverage::From(200)), false, 300, None), Coverage::Unknown);
    }

    // a run that declared its receipts booked carries totals before its scope opens: none booked
    // on a fresh run, the seed on a restart; a run that declared none carries its reason
    #[test]
    fn a_declared_run_carries_its_decision_before_the_scope_opens() {
        std::thread::spawn(|| {
            assert!(!decided() && carried().is_none());
            declare(Ok(()));
            assert!(decided() && absent().is_none());
            assert_eq!(to_values(&carried().expect("a booked run carries totals")), to_values(&ConservationLedger::default()));
            let mut seed = ConservationLedger::default();
            seed.stages = 14;
            set_restart_seed(seed);
            assert_eq!(carried().expect("the seed").stages, 14);
            declare(Err("two parts".into()));
            assert_eq!(absent().as_deref(), Some("two parts"));
            let _scope = open_scope_from(take_restart_seed().expect("the seed"));
            assert!(absent().is_none() && decided(), "an opened scope is the booked decision");
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_second_run_on_a_thread_starts_from_no_corrections_and_a_restart_from_its_seed() {
        {
            let _scope = open_scope_from(ConservationLedger::default());
            record_correction(&[[3, 4, 0]]);
            step_commit();
        }
        assert_eq!(corrections_report(), vec![([3, 4, 0], 1)]);
        {
            let _scope = open_scope_from(ConservationLedger::default());
            assert!(corrections_report().is_empty(), "a fresh run began with the earlier run's corrections: {:?}", corrections_report());
        }
        set_corrections_seed(vec![([7, 8, 0], 2)]);
        let _scope = open_scope_from(ConservationLedger::default());
        assert_eq!(corrections_report(), vec![([7, 8, 0], 2)], "a restart's seeded counts");
    }

    #[test]
    fn a_retried_step_leaves_the_corrections_and_the_accepted_step_books_them() {
        let scope = open_scope();
        record_correction(&[[3, 4, 0], [5, 6, 0]]);
        step_discard();
        assert!(corrections_report().is_empty(), "a discarded step's corrections reached the accepted map");
        record_correction(&[[3, 4, 0]]);
        step_commit();
        record_correction(&[[3, 4, 0], [7, 1, 0], [8, 1, 0]]);
        step_commit();
        let accepted = scope.accepted();
        drop(scope);
        assert_eq!((accepted.corrected_cell_stages, accepted.max_corrected_in_stage), (4, 3));
        assert_eq!(corrections_report(), vec![([3, 4, 0], 2), ([7, 1, 0], 1), ([8, 1, 0], 1)]);
        let (attempted, _) = ledger_report();
        assert_eq!(attempted.corrected_cell_stages, 6, "the attempted totals hold the discarded correction");
        // the flat form carries the counts, and a ledger written before them reads as zero
        let back = from_values(&to_values(&accepted));
        assert_eq!((back.corrected_cell_stages, back.max_corrected_in_stage), (4, 3));
        let older = from_values(&to_values(&accepted)[..VALUES - 2]);
        assert_eq!((older.corrected_cell_stages, older.stages), (0, accepted.stages));
    }

    #[test]
    fn the_window_holds_the_accepted_minima_since_it_was_last_taken() {
        let scope = open_scope();
        record_extremes(Extreme { value: 1.0, cell: [1, 0, 0] }, Extreme { value: 0.5, cell: [2, 0, 0] });
        step_commit();
        assert_eq!(take_window().1.value, 0.5);
        record_extremes(Extreme { value: 3.0, cell: [3, 0, 0] }, Extreme { value: 0.75, cell: [4, 0, 0] });
        step_discard();
        assert_eq!(take_window(), (Extreme::default(), Extreme::default()), "a discarded stage reached the window");
        record_extremes(Extreme { value: 3.0, cell: [3, 0, 0] }, Extreme { value: 0.75, cell: [4, 0, 0] });
        step_commit();
        let (density, specific) = take_window();
        assert_eq!((density.value, specific.value, specific.cell), (3.0, 0.75, [4, 0, 0]));
        assert_eq!(scope.accepted().lowest_specific_internal.value, 0.5, "the cumulative minimum");
    }
}
