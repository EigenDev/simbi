// =============================================================================
// regimes/mhd_substrate.rs
//
// shared magnetic updates for Newtonian and relativistic regimes.
// the edge maps convert physical components to grid directions. stage dispatch
// binds the gas update, the edge EMF, and the curl on the staggered faces.
// the regime supplies the flux solver, recovery, and wave-speed estimate.
//
// usage:
//   mhd_substrate::complete_stage_emf(sim, args.ac, eta);
//   mhd_substrate::curl_stage_emf(sim, has_energy, args);
// =============================================================================

mod correction;
mod curl;
mod edges;
mod face_algebra;
mod ghost;
mod predictor;
mod resistive;
mod resistive_edges;
mod slip_cells;
mod slip_halo;
mod slip_operator;
mod slip_solve;
mod snapshot;
mod stage;

pub(crate) use correction::{
    fofc_ct_save, fofc_emf_splice, fofc_poynting_rebuild, fofc_poynting_save,
    fofc_restore_bcell_stage, fofc_restore_bface_n, fofc_splice_induction, poynting_transfer,
    save_own_emf, snapshot_stage_faces,
};
pub use curl::{bcell_from_bface, ct_curl};
pub(crate) use curl::{derive_pole_faces, derives_pole_faces};
pub use edges::unbuilt_edge_emf;
pub(crate) use edges::{continuous_contact, efield, flat_wave_kernel, refuse_unbuilt_edge_emf, split_edges, transport_metric};
pub(crate) use ghost::{flag_ghost_fill, ghost_fill};
pub use ghost::{wrap_periodic_conserved_ghosts, wrap_periodic_corner_ghosts};
pub use predictor::predictor_emf_kernels;
pub(crate) use predictor::{
    accumulate_emf, complete_stage_emf, curl_stage_emf, save_stage_emf,
};
pub use resistive::{
    apply_resistive_emf, apply_resistive_emf_on, body_resistive_emf, body_resistive_emf_on,
};
pub use slip_halo::{
    CutHalo, OwnHalo, SlipHalo, body_slip_emf, body_slip_emf_2p5d, slip_emf_tiles,
    store_has_magnetic_slip,
};
pub use slip_operator::{
    magnetic_slip_apply_operator, magnetic_slip_apply_operator_mixed, magnetic_slip_mixed_dot,
};
pub use slip_solve::{
    magnetic_slip_commit, magnetic_slip_commit_tiles, magnetic_slip_solve,
    magnetic_slip_solve_tiles,
};
pub(crate) use snapshot::{
    fofc_copy_fields, restore_step, snapshot, snapshot_retry, snapshot_stage,
};
pub use stage::alfven_stiffness_max;
pub(crate) use stage::{fill_cell_field, godunov_stage, godunov_stage_pcp, shift_magnetic_energy, transferred_gas_inputs};

use crate::regimes::substrate_kernels::dispatch_fields_each;
use face_algebra::field_fill_over;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{KernelId, Transverse};
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

// per-axis allocated lo / extent (where every buffer lives) + the volume.
pub(crate) fn alloc_layout<const D: usize>(allocated: &Domain<D>) -> ([i32; D], [u32; D], usize) {
    let mut lo = [0i32; D];
    let mut ext = [0u32; D];
    for ax in 0..D {
        lo[ax] = allocated.spaces[ax].lo as i32;
        ext[ax] = allocated.spaces[ax].size() as u32;
    }
    (lo, ext, allocated.volume())
}

// per-axis grid size / domain lo for the execution domain of a kernel launch.
pub(crate) fn exec_layout<const D: usize>(dom: &Domain<D>) -> ([u32; D], [i32; D]) {
    let mut grid = [0u32; D];
    let mut dlo = [0i32; D];
    for ax in 0..D {
        grid[ax] = dom.spaces[ax].size() as u32;
        dlo[ax] = dom.spaces[ax].lo as i32;
    }
    (grid, dlo)
}

// per-field layout (lo / extent / volume) from the field's own domain — bface
// and efield live on staggered domains (face / edge), off the cell-centered
// allocated domain, so their descriptor lo/extent must come from the field itself.
pub(crate) fn field_layout<const D: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>(
    f: &Field<Sc, D, Mem>,
) -> ([i32; D], [u32; D], usize) {
    let d = f.domain();
    let mut lo = [0i32; D];
    let mut ext = [0u32; D];
    for ax in 0..D {
        lo[ax] = d.spaces[ax].lo as i32;
        ext[ax] = d.spaces[ax].size() as u32;
    }
    (lo, ext, d.volume())
}

// =============================================================================
// the staggered de Rham complex for D-dimensional constrained transport.
//
// CT is the discrete exterior derivative on the staggered grid: B is a 2-form (faces),
// E a 1-form (edges), dB/dt = -dE (the curl), div B = dd = 0. the arity is a pure
// function of D — there is no per-dimensionality branch, only this table:
//
//   edges (E 1-forms): one per unordered axis-pair (p1,p2) whose dual axis is k; an
//     edge is present iff both plane axes are in-grid (< D). count = C(D,2):
//       1D -> 0 (no CT; B is pure flux divergence — the 1.5D rule, the empty product)
//       2D -> 1 (the corner E_z, dual k=2, plane (0,1) — the 2.5D rule)
//       3D -> 3 (the cyclic edge EMFs, dual k=0,1,2)
//   faces (B 2-forms): the DOF B-components partition into in-plane (c < D, face-
//     staggered, CT-evolved) and out-of-plane (c >= D, cell-centered, flux-evolved —
//     never in the complex, so "Bz rides the induction-flux divergence" is not special).
//
// efield[slot] stores edge `slot` (enumeration position, < C(D,2) <= D for D<=3).
// 1.5D / 2.5D / 3D are the same dispatch evaluated at different D.
// =============================================================================

// the grid-axis -> vector-component map (the axis-set seam) lives on the sim:
// `sim.geom.axes`. grid axis d carries physical component `axes[d]`; the complement of {axes}
// in 0..DOF is out-of-plane. identity for cartesian/spherical/3D; the cylindrical 2D plane is
// r-z [0,2] (default, phi out-of-plane) or r-phi [0,1] (disk, z out-of-plane) per
// `with_cyl_plane`. read directly off the sim — no recomputation here.

#[derive(Clone, Copy)]
struct CtEdgeMap<const D: usize> {
    /// efield storage slot (enumeration position).
    slot: usize,
    /// dual physical component -> kernel suffix `rmhd_edge_emf_{D}d_{name_k}`.
    name_k: symbi_ir::PhysComp,
    /// in-plane physical components (cyclic order — fixes the EMF sign): vel/bcell index.
    p1: symbi_ir::PhysComp,
    p2: symbi_ir::PhysComp,
    /// grid axes carrying p1/p2 (= axes.position) — flux/bflux-outer/face index.
    g1: symbi_ir::GridAxis<D>,
    g2: symbi_ir::GridAxis<D>,
}

impl<const D: usize> CtEdgeMap<D> {
    /// the validated role-resolution boundary: the one constructor that maps an
    /// edge's dual component `k` and the runtime axis map to typed in-plane
    /// physical components and their carrying grid axes. rejects an out-of-space
    /// dual component, a plane component absent from the axis map, an
    /// out-of-bounds grid position, and coincident carrying axes — before any
    /// field of the descriptor exists.
    fn try_new(slot: usize, k: usize, axes: &[usize]) -> Result<Self, String> {
        let name_k = symbi_ir::PhysComp::try_new(k)
            .ok_or_else(|| format!("edge dual component {k} out of the 3-vector space"))?;
        let (p1c, p2c) = ((k + 1) % 3, (k + 2) % 3);
        let pos = |c: usize| -> Result<symbi_ir::GridAxis<D>, String> {
            let p = axes
                .iter()
                .position(|&a| a == c)
                .ok_or_else(|| format!("plane component {c} is not a grid axis in {axes:?}"))?;
            symbi_ir::GridAxis::<D>::try_new(p)
                .ok_or_else(|| format!("grid position {p} out of the {D}-dimensional mesh"))
        };
        let g1 = pos(p1c)?;
        let g2 = pos(p2c)?;
        if g1 == g2 {
            return Err(format!(
                "edge {k}: plane components {p1c}/{p2c} map to one grid axis in {axes:?}"
            ));
        }
        Ok(Self {
            slot,
            name_k,
            p1: symbi_ir::PhysComp::new(p1c),
            p2: symbi_ir::PhysComp::new(p2c),
            g1,
            g2,
        })
    }

    /// the fixed-chart 2.5D map: the chart-spelled kernels (`bx`/`br`/`b0` and
    /// `by`/`bz`/`b1`) address their transverse faces in grid order — `A` is the
    /// grid-axis-0 face carrying `axes[0]`, `B` the grid-axis-1 face carrying
    /// `axes[1]` — and each chart formula owns its EMF sign, so the transverse
    /// order is the grid's rather than the cyclic edge frame's. the single
    /// out-of-plane edge is slot 0 and its dual component is the complement.
    fn grid_ordered(axes: &[usize]) -> Result<Self, String> {
        if D != 2 {
            return Err(format!(
                "grid-ordered edge map is the 2.5D chart map; the mesh is {D}-dimensional"
            ));
        }
        let [a0, a1] = axes else {
            return Err(format!(
                "grid-ordered edge map needs a 2-axis plane, got {axes:?}"
            ));
        };
        if *a0 >= 3 || *a1 >= 3 || a0 == a1 {
            return Err(format!(
                "axis map {axes:?} is not two distinct 3-vector components"
            ));
        }
        Ok(Self {
            slot: 0,
            name_k: symbi_ir::PhysComp::new(3 - a0 - a1),
            p1: symbi_ir::PhysComp::new(*a0),
            p2: symbi_ir::PhysComp::new(*a1),
            g1: symbi_ir::GridAxis::<D>::try_new(0)
                .ok_or_else(|| format!("grid axis 0 out of the {D}-dimensional mesh"))?,
            g2: symbi_ir::GridAxis::<D>::try_new(1)
                .ok_or_else(|| format!("grid axis 1 out of the {D}-dimensional mesh"))?,
        })
    }
}

/// the incident-edge efield slots of a face curl, in the face component's cyclic
/// plane order (the curl kernel's `e_p1`/`e_p2` slots); a 2.5D face has one
/// incident edge, carried by `a`. the accessors are the one place an
/// incident-edge role resolves to a storage slot.
#[derive(Clone, Copy)]
struct CtIncidentEdges {
    a: usize,
    b: Option<usize>,
}

impl CtIncidentEdges {
    fn of(&self, t: Transverse) -> usize {
        match t {
            Transverse::A => self.a,
            Transverse::B => self
                .b
                .expect("face curl: the 2.5D complex has one incident edge"),
        }
    }

    /// the sole incident edge of a 2.5D face (the out-of-plane corner EMF).
    fn sole(&self) -> usize {
        assert!(
            self.b.is_none(),
            "sole() on a 3D face with two incident edges"
        );
        self.a
    }
}

// edge dual-k is present iff its two plane physical components are both in-plane (grid axes).
#[inline]
fn ct_edge_present(k: usize, axes: &[usize]) -> bool {
    (0..3).filter(|&c| c != k).all(|c| axes.contains(&c))
}

// the CT edges (E 1-forms) over the axis-set, in dual-component order. 0 / 1 / 3 edges for
// D = 1/2/3. each edge separates its physical-component plane (p1,p2 — for the EMF sign)
// from the grid axes (g1,g2 — for offsets / flux indexing); identical when axes is identity.
fn ct_edges<const D: usize>(axes: &[usize]) -> Vec<CtEdgeMap<D>> {
    let mut out = Vec::new();
    for k in 0..3 {
        if ct_edge_present(k, axes) {
            let edge =
                CtEdgeMap::try_new(out.len(), k, axes).unwrap_or_else(|e| panic!("ct_edges: {e}"));
            out.push(edge);
        }
    }
    out
}

// for grid face `dir` (carrying physical component `axes[dir]`): the incident edge slots
// (curl inputs) + the transverse id-axes (cartesian inverse-width scalars), from the
// component's cyclic plane, filtered by edge presence. order matches the curl kernel ABI.
fn ct_face_curl<const D: usize>(
    dir: usize,
    axes: &[usize],
) -> (Option<CtIncidentEdges>, Vec<usize>) {
    let c = axes[dir];
    let plane = [(c + 1) % 3, (c + 2) % 3];
    let edges = ct_edges::<D>(axes);
    let slots: Vec<usize> = plane
        .iter()
        .filter_map(|&pk| {
            edges
                .iter()
                .find(|e| e.name_k.index() == pk)
                .map(|e| e.slot)
        })
        .collect();
    let incident = match slots[..] {
        [a] => Some(CtIncidentEdges { a, b: None }),
        [a, b] => Some(CtIncidentEdges { a, b: Some(b) }),
        _ => None,
    };
    // the transverse grid axes whose inverse-widths the cartesian curl reads (in-plane comps).
    let id_axes = plane
        .iter()
        .filter(|&&pk| axes.contains(&pk))
        .map(|&pk| axes.iter().position(|&a| a == pk).unwrap())
        .collect();
    (incident, id_axes)
}

/// the dissipation request of a slip pass: the substep the heat integrates over and the staggered
/// field and cell operand the rate's current is gathered from. with a request the pass stages every
/// body's dissipation rate `qdot_c = (R J)_c . F_q,c` into the workspace total while that body's own
/// quadrature vector is in the scratch, so the heat is attributed body by body.
pub struct SlipHeat<'a, const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> {
    pub dt: f64,
    pub bface_source: &'a [Field<Sc, D, Mem>],
    pub bz_source: Option<&'a Field<Sc, D, Mem>>,
}

// a set of references is copied freely regardless of the memory space's own traits.
impl<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> Clone
    for SlipHeat<'_, D, Mem, Sc>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> Copy
    for SlipHeat<'_, D, Mem, Sc>
{
}

/// what the slip operator of a run is, whichever tiles a worker holds: whether the grid is 2.5D
/// (the solve carries the cell B_z member), whether the gas carries energy, and the slip bodies.
/// every worker reads it alike, so every worker performs the same exchanges and sums, a worker
/// holding no tile of the slip level included
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlipShape {
    pub mixed: bool,
    pub has_energy: bool,
    pub bodies: Vec<usize>,
}

impl SlipShape {
    /// the shape of the run a store of any level belongs to: the bodies are replicated on every
    /// level and tile
    pub fn of<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> Self {
        let bodies = sim.immersed.as_ref().map_or(Vec::new(), |im| {
            (0..im.bodies.len())
                .filter(|&b| {
                    matches!(
                        im.bodies.get(b).spec.magnetic,
                        symbi_ib::MagneticSpec::Slip { .. }
                    )
                })
                .collect()
        });
        Self {
            mixed: D == 2,
            has_energy: sim.fields.cons.nrg_field().is_some(),
            bodies,
        }
    }
}

/// what one store's slip pass reads beyond the production state: on a 2.5D grid the operand's cell
/// B_z and the cell B_z it advances, and a heat request
pub struct SlipPass<'a, const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> {
    pub bz: Option<(&'a Field<Sc, D, Mem>, &'a Field<Sc, D, Mem>)>,
    pub heat: Option<SlipHeat<'a, D, Mem, Sc>>,
}

// =============================================================================
// the implicit magnetic-slip midpoint solve (transactional, host, 3D cartesian periodic).
// =============================================================================

/// the accepted receipt of a converged implicit magnetic-slip midpoint solve. an accepted receipt is
/// converged by construction; a nonconverged solve returns `converged = false` and its candidate is
/// discarded by the caller.
#[derive(Clone, Copy, Debug)]
pub struct MagneticSlipSolveReceipt {
    pub iterations: usize,
    pub initial_residual_norm: f64,
    pub final_residual_norm: f64,
    pub requested_tolerance: f64,
    pub converged: bool,
}

type Face<const D: usize, Mem, Sc> = symbi_sim::state::BfaceFields<D, Mem, Sc>;

/// a vector of the magnetic-slip solve: a face group and, on a 2.5D grid, its cell-centered B_z
/// member. the solve is one block conjugate gradient on this mixed complex, with one step length,
/// one conjugation coefficient, and one residual norm across both storage complexes.
struct Mixed<'a, const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> {
    faces: &'a Face<D, Mem, Sc>,
    z: Option<&'a Field<Sc, D, Mem>>,
}

// a pair of references is copied freely regardless of the memory space's own traits.
impl<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> Clone
    for Mixed<'_, D, Mem, Sc>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> Copy for Mixed<'_, D, Mem, Sc> {}

/// the weight w of the first shell's radial cell field B_1 + w (B_1 - B_2) on the radial faces at
/// r_1 < r_2 beyond r = 0. along a ray a smooth field has B_r = a + b r; the line through the two
/// faces, read at the middle r_1 / 2 of the shell, gives w = r_1 / (2 (r_2 - r_1)), one half on
/// equal shells. it is the average of the shell's two faces with the value at r = 0 taken on that
/// line, the point every other shell's face average reads a linear profile at.
pub fn origin_shell_weight(r1: f64, r2: f64) -> f64 {
    0.5 * r1 / (r2 - r1)
}

/// the radial cell field of the first shell of a spherical grid from r = 0, from the two radial
/// faces of positive area beyond it. the face at r = 0 has zero area and carries no flux, and its
/// stored value enters no part of the state.
fn origin_shell_radial_field<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let interior = &sim.geom.interior;
    if D < 2 || sim.geom.coords != symbi_geometry::Geometry::Spherical || sim.geom.axes[0] != 0 {
        return;
    }
    let lo = interior.spaces[0].lo;
    let radius = |face: isize| -> f64 {
        let mut c = [0isize; D];
        c[0] = face;
        sim.geom.stagger_coord(c, [symbi_sim::state::Loc::Face; D])[0]
    };
    let (r0, r1, r2) = (radius(lo), radius(lo + 1), radius(lo + 2));
    if r0.abs() > 1.0e-12 * r1 {
        return;
    }
    assert!(
        interior.spaces[0].hi - lo >= 2,
        "the first shell reads the two radial faces beyond r = 0"
    );
    let weight = origin_shell_weight(r1, r2);
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let mut shell = interior.clone();
    shell.spaces[0].hi = lo + 1;
    let radial = sim.geom.axes[0];
    let (cell, faces) = (&mhd.bcell[radial], &mhd.bface[radial]);
    field_fill_over(&shell, cell, 0.0);
    let mut shift = [0i32; D];
    for (faces_out, scale) in [(1, 1.0 + weight), (2, -weight)] {
        shift[0] = faces_out;
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::FieldAxpyShift { ndim: D as u8 }.name(),
            &shell,
            &[faces],
            &[cell],
            &shift,
            &[Sc::from_f64(scale)],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::CtEdgeMap;

    /// on unequal shells the first shell's radial field is the line through the faces at r_1 and
    /// r_2 read at r_1 / 2, and on equal shells the weight is one half.
    #[test]
    fn the_first_shell_reads_a_linear_radial_field_at_its_middle() {
        assert_eq!(super::origin_shell_weight(0.25, 0.5), 0.5);
        for (r1, r2) in [(0.25, 0.5), (0.1, 0.35), (1.0, 1.02)] {
            let w = super::origin_shell_weight(r1, r2);
            let line = |r: f64| 0.7 - 1.3 * r;
            let got = line(r1) + w * (line(r1) - line(r2));
            assert!(
                (got - line(0.5 * r1)).abs() < 1.0e-14,
                "faces at {r1}, {r2}: {got} against {}",
                line(0.5 * r1)
            );
        }
    }

    /// the grid-ordered constructor is the 2.5D chart map: it rejects any other
    /// mesh dimension, a malformed plane, and coincident components, and its
    /// accepted form carries grid axes 0/1 with the out-of-plane complement as
    /// the dual component (the r-z plane: A = B_r on grid axis 0, B = B_z on
    /// grid axis 1, dual = phi).
    #[test]
    fn grid_ordered_is_the_two_dimensional_chart_map() {
        assert!(CtEdgeMap::<3>::grid_ordered(&[0, 1]).is_err());
        assert!(CtEdgeMap::<1>::grid_ordered(&[0]).is_err());
        assert!(CtEdgeMap::<2>::grid_ordered(&[0, 1, 2]).is_err());
        assert!(CtEdgeMap::<2>::grid_ordered(&[0, 0]).is_err());
        assert!(CtEdgeMap::<2>::grid_ordered(&[0, 3]).is_err());
        let m = CtEdgeMap::<2>::grid_ordered(&[0, 2]).expect("the r-z plane");
        assert_eq!(m.slot, 0);
        assert_eq!(m.name_k.index(), 1);
        assert_eq!(m.p1.index(), 0);
        assert_eq!(m.p2.index(), 2);
        assert_eq!(m.g1.index(), 0);
        assert_eq!(m.g2.index(), 1);
    }

    /// the edge EMF binds through the cyclic map: the r-z plane's single edge is E_phi with
    /// (p1, p2) = (z, r) on grid axes (g1, g2) = (1, 0), the x-y plane's is E_z with (x, y) on
    /// (0, 1). the baked corner stencils `rmhd_edge_emf_2d_1` and `rmhd_edge_emf_2d_2` walk these
    /// same grid axes.
    #[test]
    fn the_cyclic_edge_map_carries_each_plane_component_on_its_own_grid_axis() {
        let rz = super::ct_edges::<2>(&[0, 2]);
        assert_eq!(rz.len(), 1);
        let e = &rz[0];
        assert_eq!((e.slot, e.name_k.index()), (0, 1));
        assert_eq!((e.p1.index(), e.p2.index()), (2, 0));
        assert_eq!((e.g1.index(), e.g2.index()), (1, 0));
        let xy = super::ct_edges::<2>(&[0, 1]);
        assert_eq!(xy.len(), 1);
        let e = &xy[0];
        assert_eq!((e.slot, e.name_k.index()), (0, 2));
        assert_eq!((e.p1.index(), e.p2.index()), (0, 1));
        assert_eq!((e.g1.index(), e.g2.index()), (0, 1));
    }
}
