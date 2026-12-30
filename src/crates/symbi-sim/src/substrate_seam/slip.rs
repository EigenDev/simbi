// =============================================================================
// slip.rs
//
// describe magnetic slip cuts and their sums.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{FieldStore, MemorySpace};

// =============================================================================
// KernelSet trait
// =============================================================================

/// one method per physics operation. each regime implements this with
/// concrete kernel dispatches. the driver calls only these methods —
/// never touches sim.fields directly.
///
/// source terms (gravity, geometric) are fused into godunov_euler and
/// godunov_rk2. unused sources produce zero via scalar parameters
/// (e.g., body_mass = 0.0). no separate source passes.
/// `NDIM` = grid dimension, `DOF` = vector (momentum-component) dimension;
/// they coincide for the natural case and diverge for axisymmetric (DOF>NDIM).
// the kernel-set sees only the `FieldStore`: its 4 storage params, never
// the physics tags `R`/`M`/`E` or the executor `S` (the concrete set bakes `R::SPEC` /
// `eos_param` at construction — it does not read them off the sim). this is the keystone
// decoupling: 4 params, and the energy/schema bounds off `R` stay local to
// `FieldStore`. impls name the `&FieldStore` argument `sim`.
/// what a level's magnetic-slip solve exchanges beyond each store's own halos: the faces and cells
/// at the cuts between the stores, and the sums over every process holding a share of the level
pub trait SlipCuts<const NDIM: usize, const DOF: usize, Mem: MemorySpace, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric = f64> {
    /// every store's production faces hold new values on its own faces: carry the faces a cut
    /// shares from their owner and the halo faces across every cut
    fn faces(&self, stores: &[&FieldStore<NDIM, DOF, Mem, Sc>]);
    /// `fields[k]` of store `k` holds new interior cells: carry its halo across every cut
    fn cells(&self, stores: &[&FieldStore<NDIM, DOF, Mem, Sc>], fields: &[&symbi_grid::Field<Sc, NDIM, Mem>]);
    /// the level's exact sum from this process's share
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum;
    /// the solve or the commit begins: the exchanges that follow belong to that part
    fn enter(&self, _part: SlipPart) {}
    /// pass `round` of the current part begins (0 the prologue, r the r-th iteration)
    fn pass(&self, _round: u32) {}
}

/// the two parts of a slip midpoint, each its own run of exchanges
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlipPart {
    Solve,
    Commit,
}

/// the cuts of a level held whole: nothing crosses
pub struct NoCuts;

impl<const NDIM: usize, const DOF: usize, Mem: MemorySpace, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric> SlipCuts<NDIM, DOF, Mem, Sc> for NoCuts {
    fn faces(&self, _stores: &[&FieldStore<NDIM, DOF, Mem, Sc>]) {}
    fn cells(&self, _stores: &[&FieldStore<NDIM, DOF, Mem, Sc>], _fields: &[&symbi_grid::Field<Sc, NDIM, Mem>]) {}
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        local
    }
}
