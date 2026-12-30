// =============================================================================
// stencils.rs
//
// prepare the coarse primitive and face samples used to prolong across a tile cut.
//
// usage:
//   let stencil = hierarchy.prim_stencil_at(level);
// =============================================================================

use super::super::transfer::{copy_field, face_stencil_boxes};
use super::{FaceStencil, Hierarchy, LevelData, PrimStencil};
use symbi_algebra::Domain;
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::state::{Boundaries, BoundaryType, PrimFieldsGeneric};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// the gathered parent stencil of the first refined level, when a patch face on a root cut
    /// prolongs past the root halo
    pub fn prim_stencil(&self) -> Option<&PrimStencil<NDIM, DOF, Mem, Sc>> {
        self.prim_stencil_at(1)
    }

    /// the gathered parent stencil of refined level `level`, when a patch face of that level on a
    /// cut of its parent level prolongs past the parent's halo
    pub fn prim_stencil_at(&self, level: usize) -> Option<&PrimStencil<NDIM, DOF, Mem, Sc>> {
        self.levels.get(level).and_then(|l| l.prim_stencil.as_ref())
    }

    /// whether a run of this tile prolongs every input from its gathered prim stencil: the gas
    /// primitives and the dye do, through the plain and the hydrostatically balanced transfer. an
    /// isothermal closure's sound speed is fixed at construction on every cell a tile allocates:
    /// a locally isothermal closure is sliced from the whole patch, and a uniform one continues
    /// exactly into a clipped seed band. the continuous tracers' ito coefficients and a declared
    /// stationary target read their parent past the root halo, and a tile carrying one of them
    /// with a stencil is refused by name
    pub fn prim_stencil_admission(&self) -> Result<(), String> {
        if self.levels.iter().all(|l| l.prim_stencil.is_none()) {
            return Ok(());
        }
        let refusal = |what: &str| {
            Err(format!(
                "a refinement patch face on a decomposition cut prolongs its fine ghosts past the root halo \
                 from a gathered parent stencil of the gas primitives and the dye; {what} prolongs further \
                 parent data past that halo; give the root the full prolongation reach in ghost cells or \
                 move the face off the cut"
            ))
        };
        if self
            .levels
            .iter()
            .any(|l| l.state.continuous_tracers.is_some())
        {
            return refusal("the continuous tracers' ito transport");
        }
        if self.levels.iter().any(|l| l.prim_eq.is_some()) {
            return refusal("a declared stationary target");
        }
        Ok(())
    }

    /// a continuing patch exchanges its own fine halos. a patch ending
    /// on a cut needs the adjacent parent cell's two normal faces for the
    /// cross slope. a local prime leaves that row and its corners to the
    /// collective. stencil planning includes it so the gather reaches it.
    pub(super) fn prolonged_face_boundaries(
        fine: &LevelData<R, NDIM, DOF, M, E, S, Mem, K, Sc>,
        deferred: [[bool; 2]; NDIM],
    ) -> Boundaries<NDIM> {
        let mut prolonged = fine.state.boundaries.clone();
        for dd in 0..NDIM {
            for side in 0..2 {
                if fine.cut_sides[dd][side] || deferred[dd][side] {
                    prolonged.0[dd][side] = BoundaryType::Outflow;
                }
            }
        }
        prolonged
    }

    /// advancing a magnetic interface on a cut needs the neighboring
    /// parent's faces and a driver that publishes the restricted face.
    pub(super) fn validate_local_faces(&self, ll: usize) -> symbi_xpu::Result<()> {
        let level = &self.levels[ll];
        if level.state.fields.mhd.is_some()
            && let Some(axis) = level.real_on_cut.iter().position(|side| side[0] || side[1])
        {
            return Err(symbi_xpu::XpuError {
                operation: "refinement",
                code: -1,
                detail: format!(
                    "level {ll}: a magnetic patch ending on a cut of axis {axis} requires a \
                     collective driver to exchange parent faces"
                ),
            });
        }
        Ok(())
    }

    /// both copies of a shared normal face keep the seed until the driver
    /// can verify them and publish the restriction to both owners.
    pub(super) fn deferred_faces(&self, level: usize) -> [[bool; 2]; NDIM] {
        let fine = &self.levels[level];
        if self.priming && fine.face_stencil.is_none() {
            fine.real_on_cut
        } else {
            [[false; 2]; NDIM]
        }
    }

    /// the parent faces the fine level's coarse-fine face halo reads, per component, in the
    /// parent's index space
    pub fn face_stencil_boxes(&self) -> [Option<Domain<NDIM>>; NDIM] {
        self.face_stencil_boxes_of(1)
    }

    /// the parent faces refined level `level`'s coarse-fine face halo reads, per component, in
    /// the parent's index space
    pub fn face_stencil_boxes_of(&self, level: usize) -> [Option<Domain<NDIM>>; NDIM] {
        let fine = &self.levels[level];
        face_stencil_boxes(
            &fine.state.geom.interior,
            &Self::prolonged_face_boundaries(fine, [[false; 2]; NDIM]),
        )
    }

    /// the parent face stencils of the nested levels of a run of `run_levels` levels: every
    /// refined level this tile holds below the first reads its parent's faces from a stencil the
    /// driver gathers, and every level this tile holds that parents a level of the run keeps its
    /// faces at each substep's start as the old time level of the finer level's stencils. the
    /// first refined level's stencil and the root's attempt-entry faces come from
    /// `enable_face_stencil`
    pub fn enable_nested_face_stencils(&mut self, run_levels: usize) -> symbi_xpu::Result<()> {
        if self.levels[0].state.fields.mhd.is_none() {
            return Ok(());
        }
        self.level_face_entry = (0..self.levels.len()).map(|_| None).collect();
        for level in 1..self.levels.len() {
            if level + 1 < run_levels {
                let mhd = self.levels[level]
                    .state
                    .fields
                    .mhd
                    .as_ref()
                    .expect("a magnetized level");
                let mut entry = Vec::with_capacity(NDIM);
                for d in 0..NDIM {
                    entry.push(Field::zeros(mhd.bface[d].domain())?);
                }
                self.level_face_entry[level] = Some(entry);
            }
        }
        for level in 2..self.levels.len() {
            let boxes = self.face_stencil_boxes_of(level);
            if boxes.iter().all(Option::is_none) {
                continue;
            }
            let mut old = Vec::with_capacity(NDIM);
            let mut new = Vec::with_capacity(NDIM);
            for b in &boxes {
                let b = b.as_ref().expect("a face halo reads every component");
                old.push(Field::zeros(b)?);
                new.push(Field::zeros(b)?);
            }
            self.levels[level].face_stencil = Some(FaceStencil {
                old,
                new,
                filled: std::cell::Cell::new(false),
                metric: std::sync::OnceLock::new(),
            });
        }
        Ok(())
    }

    /// keep refined level `level`'s faces at its substep's start, the old time level of the next
    /// level's stencil, and invalidate that stencil until the driver gathers it after the stages
    pub fn snapshot_level_faces(&self, level: usize) {
        if let (Some(Some(entry)), Some(mhd)) = (
            self.level_face_entry.get(level),
            self.levels
                .get(level)
                .and_then(|l| l.state.fields.mhd.as_ref()),
        ) {
            for d in 0..NDIM {
                copy_field(&mhd.bface[d], &entry[d]);
            }
        }
        if let Some(stencil) = self
            .levels
            .get(level + 1)
            .and_then(|l| l.face_stencil.as_ref())
        {
            stencil.filled.set(false);
        }
    }

    /// refined level `level`'s faces at its substep's start, the old-time source of a neighbor's
    /// stencil of the level below
    pub fn level_face_entry(&self, level: usize) -> Option<&[Field<Sc, NDIM, Mem>]> {
        self.level_face_entry.get(level).and_then(|e| e.as_deref())
    }

    /// refined level `level`'s parent face stencil
    pub fn face_stencil_of(&self, level: usize) -> Option<&FaceStencil<NDIM, Mem, Sc>> {
        self.levels.get(level).and_then(|l| l.face_stencil.as_ref())
    }

    /// refined level `level`'s stencil holds the gathered parent faces of the current substep
    pub fn mark_face_stencil_filled_of(&self, level: usize) {
        if let Some(stencil) = self.face_stencil_of(level) {
            stencil.filled.set(true);
        }
    }

    /// read the fine level's coarse-fine face halo from a parent face stencil the driver
    /// gathers, and keep the root's faces at every attempt's entry as that stencil's old time
    /// level; a magnetized hierarchy whose fine level reads no parent face holds no stencil
    pub fn enable_face_stencil(&mut self) -> symbi_xpu::Result<()> {
        let Some(mhd) = self.levels[0].state.fields.mhd.as_ref() else {
            return Ok(());
        };
        let mut entry = Vec::with_capacity(NDIM);
        for d in 0..NDIM {
            entry.push(Field::zeros(mhd.bface[d].domain())?);
        }
        self.face_entry = Some(entry);
        if self.levels.len() < 2 {
            return Ok(());
        }
        let boxes = self.face_stencil_boxes();
        if boxes.iter().all(Option::is_none) {
            return Ok(());
        }
        let mut old = Vec::with_capacity(NDIM);
        let mut new = Vec::with_capacity(NDIM);
        for b in &boxes {
            let b = b.as_ref().expect("a face halo reads every component");
            old.push(Field::zeros(b)?);
            new.push(Field::zeros(b)?);
        }
        self.levels[1].face_stencil = Some(FaceStencil {
            old,
            new,
            filled: std::cell::Cell::new(false),
            metric: std::sync::OnceLock::new(),
        });
        Ok(())
    }

    /// keep the root primitives over `cells` (this tile's index space) at every attempt's entry,
    /// the old-time source of the parent prim stencils this tile gives to
    pub fn enable_prim_entry(&mut self, cells: &Domain<NDIM>) -> symbi_xpu::Result<()> {
        self.enable_prim_entry_at(0, cells)
    }

    /// keep level `level`'s primitives over `cells` (the level's index space on this tile) at the
    /// entry of every step of the level, the old-time source of the finer level's parent prim
    /// stencils this tile gives to
    pub fn enable_prim_entry_at(
        &mut self,
        level: usize,
        cells: &Domain<NDIM>,
    ) -> symbi_xpu::Result<()> {
        let prim = &self.levels[level].state.fields.prim;
        let mut entry = PrimFieldsGeneric::zeros_with_pressure(cells, prim.pre_field().is_some())?;
        if prim.chi_field().is_some() {
            entry.alloc_chi(cells)?;
        }
        if self.prim_entry.len() <= level {
            self.prim_entry.resize_with(level + 1, || None);
        }
        self.prim_entry[level] = Some(entry);
        Ok(())
    }

    /// the root primitives this tile gives to parent prim stencils, at the attempt's entry
    pub fn prim_entry(&self) -> Option<&PrimFieldsGeneric<NDIM, DOF, Mem, Sc>> {
        self.prim_entry_at(0)
    }

    /// level `level`'s primitives this tile gives to the finer level's parent prim stencils, at
    /// the entry of the level's current step
    pub fn prim_entry_at(&self, level: usize) -> Option<&PrimFieldsGeneric<NDIM, DOF, Mem, Sc>> {
        self.prim_entry.get(level).and_then(Option::as_ref)
    }

    /// the first refined level's prim stencil holds both gathered time levels of this attempt
    pub fn mark_prim_stencil_filled(&self) {
        self.mark_prim_stencil_filled_of(1);
    }

    /// level `level`'s prim stencil holds both gathered time levels of the parent's current step
    pub fn mark_prim_stencil_filled_of(&self, level: usize) {
        if let Some(stencil) = self.prim_stencil_at(level) {
            stencil.old_filled.set(true);
            stencil.new_filled.set(true);
        }
    }

    /// prime refined level `level` again once its parent's cut halos crossed: the level prolonged
    /// at the current state, from its gathered prim stencil when it reads one, and physically filled,
    /// as the single hierarchy's prime does, when `prolong`; a resumed level keeps the coarse-fine
    /// ghosts it loaded. the level's stencil is invalidated after
    pub fn reprime_level(&mut self, level: usize, prolong: bool) {
        self.mark_prim_stencil_filled_of(level);
        if prolong {
            self.priming = true;
            self.prolong_cf(level, 1.0);
            self.fill_physical_ghosts(level);
            self.priming = false;
        }
        if let Some(stencil) = self.prim_stencil_at(level) {
            stencil.invalidate();
        }
    }

    /// the root's faces at the attempt's entry, the old-time source of a neighbor's stencil
    pub fn face_entry(&self) -> Option<&[Field<Sc, NDIM, Mem>]> {
        self.face_entry.as_deref()
    }

    /// keep the root's faces at the attempt's entry and invalidate the fine level's stencil
    /// until the driver gathers it after the root stages
    pub fn snapshot_face_entry(&self) {
        if let (Some(entry), Some(mhd)) = (
            self.face_entry.as_ref(),
            self.levels[0].state.fields.mhd.as_ref(),
        ) {
            for d in 0..NDIM {
                copy_field(&mhd.bface[d], &entry[d]);
            }
        }
        if let Some(stencil) = self.levels.get(1).and_then(|l| l.face_stencil.as_ref()) {
            stencil.filled.set(false);
        }
    }

    /// the fine level's stencil holds the gathered parent faces of the current attempt
    pub fn mark_face_stencil_filled(&self) {
        if let Some(stencil) = self.levels.get(1).and_then(|l| l.face_stencil.as_ref()) {
            stencil.filled.set(true);
        }
    }

    pub fn face_stencil(&self) -> Option<&FaceStencil<NDIM, Mem, Sc>> {
        self.levels.get(1).and_then(|l| l.face_stencil.as_ref())
    }
}

/// snapshot a level's prims (+ cell/face B for mhd) into the *_old buffers
/// via the copy kernel — parallel on the host, device-side on a gpu backend
/// (no host touch on unified memory). a serial host memcpy here was a
/// measured per-root-step stall at production sizes (~0.7 gb per step at
/// n = 256); the dispatch setup only matters on demo grids where the copy
/// is microseconds anyway.
pub(super) fn save_prim_old<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric,
>(
    lvl: &LevelData<R, NDIM, DOF, M, E, S, Mem, K, Sc>,
) where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let po = lvl
        .prim_old
        .as_ref()
        .expect("save_prim_old: prim_old allocated");
    let prim = &lvl.state.fields.prim;

    copy_field(&prim.rho, &po.rho);
    for dd in 0..DOF {
        copy_field(&prim.vel[dd], &po.vel[dd]);
    }
    if let (Some(p), Some(pp)) = (prim.pre_field(), po.pre_field()) {
        copy_field(p, pp);
    }
    if let (Some(c), Some(pc)) = (prim.chi_field(), po.chi_field()) {
        copy_field(c, pc);
    }
    if let (Some(mhd), Some(bo)) = (lvl.state.fields.mhd.as_ref(), lvl.bcell_old.as_ref()) {
        for dd in 0..DOF {
            copy_field(&mhd.bcell[dd], &bo[dd]);
        }
    }
    if let (Some(mhd), Some(bfo)) = (lvl.state.fields.mhd.as_ref(), lvl.bface_old.as_ref()) {
        for dd in 0..NDIM {
            copy_field(&mhd.bface[dd], &bfo[dd]);
        }
    }
}
