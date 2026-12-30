// =============================================================================
// phase_probe.rs
//
// a thread-local log of the state a hierarchy holds after each named operation
// of a root step: every stage (after the halo exchange on a decomposed grid),
// every prolongation into a finer level, the finest level's tail, and the
// restriction into a coarser level. the single hierarchy and the decomposed
// tiles feed the same labels in the same order per level, so a gate that runs
// both under the probe aligns the two logs level by level and ordinal by
// ordinal and names the first operation after which a field differs.
// sampling costs one branch while the log is off.
// the log also keeps every balanced band rewrite's operands (band): the coarse
// and fine cells of the band, its chain rows and its reference rows, with the
// seam, the geometry, the gamma and the body scalars the kernels read.
//
// usage:
//  phase_probe::start();
//  hier.evolve(t);
//  let log = phase_probe::take();
//  let bands = phase_probe::take_bands();
// =============================================================================
use std::cell::{Cell, RefCell};

use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// one level of one tile after one operation: every allocated cell's primitives, conserved
/// density and, on a magnetized level, cell magnetic field, with the cell coordinates in the
/// same order
pub struct PhaseSample {
    pub phase: &'static str,
    pub level: usize,
    pub tile: usize,
    pub cells: Vec<[isize; 3]>,
    pub interior_lo: [isize; 3],
    pub interior_hi: [isize; 3],
    pub fields: Vec<(&'static str, Vec<f64>)>,
}

pub const STAGE: [&str; 4] = ["stage0", "stage1", "stage2", "stage3"];
const VEL: [&str; 3] = ["v0", "v1", "v2"];
const BCELL: [&str; 3] = ["b0", "b1", "b2"];

/// the cells of one lattice a band rewrite reads or writes, by whole-lattice index (local index
/// plus the level's index offset), with every operand field's value at each, in the same order
pub struct OperandLattice {
    pub cells: Vec<[isize; 3]>,
    pub fields: Vec<(&'static str, Vec<f64>)>,
}

/// one balanced band rewrite of one tile, before ("band input") or after ("band output") it.
/// the departures and the references of the output are the values the decode read: the encode
/// and the copies write them ahead of the decode, which reads them only
pub struct BandSample {
    pub stage: &'static str,
    pub level: usize,
    pub tile: usize,
    /// the count of phase samples logged ahead of this record
    pub logged: usize,
    /// the seam normal, the seam's side on it, the whole-lattice index along it of the coarse
    /// chains' reference row, and the band's whole-lattice span along it (half-open)
    pub axis: usize,
    pub high: bool,
    pub reference: isize,
    pub band: (isize, isize),
    pub seam: String,
    pub scalars: Vec<(String, f64)>,
    pub coarse: OperandLattice,
    pub fine: OperandLattice,
}

thread_local! {
    static LOG: RefCell<Option<Vec<PhaseSample>>> = const { RefCell::new(None) };
    static BANDS: RefCell<Vec<BandSample>> = const { RefCell::new(Vec::new()) };
    static TILE: Cell<usize> = const { Cell::new(0) };
}

/// open the log; every sample until `take` is kept
pub fn start() {
    LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    BANDS.with(|b| b.borrow_mut().clear());
}

/// the band rewrites recorded since `start`, in order
pub fn take_bands() -> Vec<BandSample> {
    BANDS.with(|b| std::mem::take(&mut *b.borrow_mut()))
}

/// close the log and return its samples in order
pub fn take() -> Vec<PhaseSample> {
    LOG.with(|l| l.borrow_mut().take().unwrap_or_default())
}

pub fn enabled() -> bool {
    LOG.with(|l| l.borrow().is_some())
}

/// the tile the next samples belong to; a single hierarchy is tile 0
pub fn set_tile(tile: usize) {
    TILE.with(|t| t.set(tile));
}

use symbi_hydro::Scalar;
use symbi_algebra::OrderedNumeric;

pub(crate) fn sample<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    phase: &'static str,
    level: usize,
    state: &FieldStore<D, DOF, Mem, Sc>,
) {
    if !enabled() {
        return;
    }
    symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
    let cells: Vec<[isize; D]> = state.geom.allocated.iter().collect();
    let gather = |f: &symbi_grid::Field<Sc, D, Mem>| -> Vec<f64> {
        let v = f.view();
        cells.iter().map(|c| v.at(*c).to_f64()).collect()
    };
    let mut fields = vec![("rho", gather(&state.fields.prim.rho))];
    for a in 0..DOF {
        fields.push((VEL[a], gather(&state.fields.prim.vel[a])));
    }
    if let Some(p) = state.fields.prim.pre_field() {
        fields.push(("pre", gather(p)));
    }
    fields.push(("den", gather(&state.fields.cons.den)));
    if let Some(mhd) = state.fields.mhd.as_ref() {
        for (a, b) in mhd.bcell.b.iter().enumerate().take(3) {
            fields.push((BCELL[a], gather(b)));
        }
    }
    let pad = |c: &[isize; D]| -> [isize; 3] { std::array::from_fn(|a| if a < D { c[a] } else { 0 }) };
    let sample = PhaseSample {
        phase,
        level,
        tile: TILE.with(|t| t.get()),
        cells: cells.iter().map(pad).collect(),
        interior_lo: pad(&std::array::from_fn(|a| state.geom.interior.spaces[a].lo)),
        interior_hi: pad(&std::array::from_fn(|a| state.geom.interior.spaces[a].hi)),
        fields,
    };
    LOG.with(|l| {
        if let Some(log) = l.borrow_mut().as_mut() {
            log.push(sample);
        }
    });
}

/// the operand fields of one lattice over `region` clipped to `allocated`, by whole-lattice index
pub(crate) fn operand_lattice<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    region: &symbi_algebra::Domain<D>,
    allocated: &symbi_algebra::Domain<D>,
    offset: [isize; D],
    fields: &[(&'static str, &symbi_grid::Field<Sc, D, Mem>)],
) -> OperandLattice {
    let mut clipped = region.clone();
    for a in 0..D {
        clipped.spaces[a].lo = clipped.spaces[a].lo.max(allocated.spaces[a].lo);
        clipped.spaces[a].hi = clipped.spaces[a].hi.min(allocated.spaces[a].hi);
    }
    let cells: Vec<[isize; D]> = if (0..D).all(|a| clipped.spaces[a].lo < clipped.spaces[a].hi) { clipped.iter().collect() } else { Vec::new() };
    let fields = fields
        .iter()
        .map(|(name, f)| {
            let v = f.view();
            (*name, cells.iter().map(|c| v.at(*c).to_f64()).collect())
        })
        .collect();
    let whole = |c: &[isize; D]| -> [isize; 3] { std::array::from_fn(|a| if a < D { c[a] + offset[a] } else { 0 }) };
    OperandLattice { cells: cells.iter().map(whole).collect(), fields }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn band(
    stage: &'static str,
    level: usize,
    (axis, high, reference, band): (usize, bool, isize, (isize, isize)),
    seam: String,
    scalars: Vec<(String, f64)>,
    coarse: OperandLattice,
    fine: OperandLattice,
) {
    let logged = LOG.with(|l| l.borrow().as_ref().map_or(0, |log| log.len()));
    let tile = TILE.with(|t| t.get());
    BANDS.with(|b| b.borrow_mut().push(BandSample { stage, level, tile, logged, axis, high, reference, band, seam, scalars, coarse, fine }));
}
