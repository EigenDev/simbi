// =============================================================================
// views.rs
//
// borrow the live tile fields in the order of the selected plan.
//
// usage:
//   let root = Views::new(tiles, held).root();
// =============================================================================

use super::super::hierarchy::{Hierarchy, PrimStencil};
use super::session::Held;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::decomp::{plan_cons_fields, plan_fields};
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

type Lists<'a, const D: usize, Mem> = Vec<Vec<&'a Field<f64, D, Mem>>>;
type Stencils<'a, const D: usize, Mem> = (
    Lists<'a, D, Mem>,
    Lists<'a, D, Mem>,
    Lists<'a, D, Mem>,
    Lists<'a, D, Mem>,
);

/// an exchange reads field lists by global tile id. a worker fills only
/// the slots it holds. each list borrows the tile fields for one exchange.
pub(super) struct Views<'a, R, const D: usize, const DOF: usize, M, E, S, Mem, K>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, f64>,
{
    tiles: &'a [Hierarchy<R, D, DOF, M, E, S, Mem, K>],
    held: &'a Held<'a>,
}

impl<'a, R, const D: usize, const DOF: usize, M, E, S, Mem, K> Views<'a, R, D, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, f64>,
{
    pub(super) fn new(
        tiles: &'a [Hierarchy<R, D, DOF, M, E, S, Mem, K>],
        held: &'a Held<'a>,
    ) -> Self {
        Self { tiles, held }
    }

    fn by_root(
        &self,
        mut fields: impl FnMut(&'a Hierarchy<R, D, DOF, M, E, S, Mem, K>) -> Vec<&'a Field<f64, D, Mem>>,
    ) -> Lists<'a, D, Mem> {
        let mut lists = vec![Vec::new(); self.held.n_root];
        for (kk, tile) in self.tiles.iter().enumerate() {
            lists[self.held.root_ids[kk].0 as usize] = fields(tile);
        }
        lists
    }

    pub(super) fn root(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| plan_fields(&h.levels[0].state))
    }

    pub(super) fn seed(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| plan_cons_fields(&h.levels[0].state))
    }

    pub(super) fn flux(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| {
            if h.has_flux_register(0) {
                h.flux_registers[0].plan_fields(&h.levels[0].state.fields.cons.den)
            } else {
                Vec::new()
            }
        })
    }

    pub(super) fn emf(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| match h.emf_registers.first() {
            Some(Some(reg)) => reg.plan_fields(&h.levels[0].state.fields.cons.den),
            _ => Vec::new(),
        })
    }

    pub(super) fn face(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| {
            h.levels[0]
                .state
                .fields
                .mhd
                .as_ref()
                .map(|mhd| mhd.bface.b.iter().collect())
                .unwrap_or_default()
        })
    }

    pub(super) fn entry(&self) -> Lists<'a, D, Mem> {
        self.by_root(|h| {
            h.face_entry()
                .map(|entry| entry.iter().collect())
                .unwrap_or_default()
        })
    }

    pub(super) fn level(
        &self,
        level: usize,
        fields: impl Fn(&'a FieldStore<D, DOF, Mem, f64>) -> Vec<&'a Field<f64, D, Mem>>,
    ) -> Lists<'a, D, Mem> {
        let ids = self.held.level_ids(level);
        let mut lists = vec![Vec::new(); self.held.level_tiles(level)];
        for (kk, tile) in self.tiles.iter().enumerate() {
            if let Some(id) = ids[kk] {
                lists[id.0 as usize] = fields(&tile.levels[level].state);
            }
        }
        lists
    }
    pub(super) fn nested(&self, level: usize) -> Stencils<'a, D, Mem> {
        let parent = level - 1;
        let n = self.held.level_tiles(parent);
        let mut old_src: Vec<Vec<&Field<f64, D, Mem>>> = (0..n).map(|_| Vec::new()).collect();
        let mut new_src: Vec<Vec<&Field<f64, D, Mem>>> = (0..n).map(|_| Vec::new()).collect();
        let mut old_dst: Vec<Vec<&Field<f64, D, Mem>>> = (0..n).map(|_| Vec::new()).collect();
        let mut new_dst: Vec<Vec<&Field<f64, D, Mem>>> = (0..n).map(|_| Vec::new()).collect();
        for (kk, h) in self.tiles.iter().enumerate() {
            if let Some(id) = self.held.level_ids(parent)[kk] {
                let t = id.0 as usize;
                if let Some(entry) = h.level_face_entry(parent) {
                    old_src[t] = entry.iter().collect();
                }
                if let Some(mhd) = h.levels[parent].state.fields.mhd.as_ref() {
                    new_src[t] = mhd.bface.b.iter().collect();
                }
                if let Some(stencil) = h.face_stencil_of(level) {
                    old_dst[t] = stencil.old.iter().collect();
                    new_dst[t] = stencil.new.iter().collect();
                }
            }
        }
        (old_src, new_src, old_dst, new_dst)
    }
    pub(super) fn prim(&self) -> Stencils<'a, D, Mem> {
        let empty = || -> Vec<Vec<&Field<f64, D, Mem>>> {
            (0..self.held.n_root).map(|_| Vec::new()).collect()
        };
        let (mut entry, mut now, mut old, mut new) = (empty(), empty(), empty(), empty());
        for (kk, h) in self.tiles.iter().enumerate() {
            let id = self.held.root_ids[kk].0 as usize;
            now[id] = PrimStencil::components(&h.levels[0].state.fields.prim);
            if let Some(e) = h.prim_entry() {
                entry[id] = PrimStencil::components(e);
            }
            if let Some(st) = h.prim_stencil() {
                old[id] = PrimStencil::components(&st.old);
                new[id] = PrimStencil::components(&st.new);
            }
        }
        (entry, now, old, new)
    }
    pub(super) fn stencils(&self) -> (Lists<'a, D, Mem>, Lists<'a, D, Mem>) {
        let mut old: Vec<Vec<&Field<f64, D, Mem>>> =
            (0..self.held.n_root).map(|_| Vec::new()).collect();
        let mut new: Vec<Vec<&Field<f64, D, Mem>>> =
            (0..self.held.n_root).map(|_| Vec::new()).collect();
        for (kk, h) in self.tiles.iter().enumerate() {
            if let Some(stencil) = h.face_stencil() {
                old[self.held.root_ids[kk].0 as usize] = stencil.old.iter().collect();
                new[self.held.root_ids[kk].0 as usize] = stencil.new.iter().collect();
            }
        }
        (old, new)
    }
}
