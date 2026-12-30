// =============================================================================
// slip_halo.rs
//
// supply neighboring values for the magnetic slip passes on local and tiled domains.
//
// usage:
//   store_has_magnetic_slip(sim);
// =============================================================================

use super::face_algebra::extend_bface_periodic;
use super::slip_cells::{slip_cells_2p5d, slip_cells_3d, slip_edges_2p5d, slip_edges_3d};
use super::slip_operator::cell_halo_fill;
use super::{SlipHeat, SlipPass, SlipShape};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_exec::exact_sum::ExactSum;
use symbi_grid::Field;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

// =============================================================================
// the slip operator over the tiles of one level, in lockstep. a single grid is the one-tile case
// with its own halo rule; tiles regenerate their halos and exchange them across their cuts between
// the passes, and the exact sums of every tile merge into the whole level's before rounding.
// =============================================================================

/// the halo refreshes between the passes of the slip operator
pub trait SlipHalo<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>
{
    /// every store's production faces hold new values on its physical faces: regenerate the faces
    /// a gather reads beyond them
    fn faces(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>]);
    /// `fields[k]` of store `k` holds new interior cells: regenerate its halo
    fn cells(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>], fields: &[&Field<Sc, D, Mem>]);
    /// the level's exact sum from the stores' share
    fn sum(&self, local: ExactSum) -> ExactSum {
        local
    }
    /// pass `round` of the solve or the commit begins (0 the prologue, r the r-th iteration)
    fn pass(&self, _round: u32) {}
}

/// the halo rule of a grid held whole: each store regenerates its periodic images and boundary
/// images by its own boundary conditions
pub struct OwnHalo;

impl<const D: usize, const DOF: usize, Mem: MemorySpace + Sync, Sc: Scalar + OrderedNumeric>
    SlipHalo<D, DOF, Mem, Sc> for OwnHalo
{
    fn faces(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>]) {
        for sim in stores {
            extend_bface_periodic(*sim);
        }
    }

    fn cells(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>], fields: &[&Field<Sc, D, Mem>]) {
        for (sim, field) in stores.iter().zip(fields) {
            cell_halo_fill(*sim, field);
        }
    }
}

/// the halo rule of a level cut into tiles or spread over processes: each store regenerates its own
/// periodic and boundary images, then `cuts` carries the shared faces, the halos and the sums across
/// the cuts, so every halo a pass reads holds the value the whole level holds there
pub struct CutHalo<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub cuts: &'a dyn symbi_sim::substrate_seam::SlipCuts<D, DOF, Mem, Sc>,
}

impl<const D: usize, const DOF: usize, Mem, Sc: Scalar + OrderedNumeric> SlipHalo<D, DOF, Mem, Sc>
    for CutHalo<'_, D, DOF, Mem, Sc>
where
    Mem: MemorySpace + Sync,
{
    fn faces(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>]) {
        for sim in stores {
            extend_bface_periodic(*sim);
        }
        self.cuts.faces(stores);
    }

    fn cells(&self, stores: &[&FieldStore<D, DOF, Mem, Sc>], fields: &[&Field<Sc, D, Mem>]) {
        for (sim, field) in stores.iter().zip(fields) {
            cell_halo_fill(*sim, field);
        }
        self.cuts.cells(stores, fields);
    }

    fn sum(&self, local: ExactSum) -> ExactSum {
        self.cuts.sum(local)
    }

    fn pass(&self, round: u32) {
        self.cuts.pass(round);
    }
}

/// whether a store carries a magnetic-slip body
pub fn store_has_magnetic_slip<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> bool {
    sim.immersed.as_ref().is_some_and(|im| {
        (0..im.bodies.len()).any(|b| {
            matches!(
                im.bodies.get(b).spec.magnetic,
                symbi_ib::MagneticSpec::Slip { .. }
            )
        })
    })
}

/// the slip operator over the tiles of one level: every store's cell pass, the quadrature halo, then
/// every store's edge pass. with `heat`, returns per slip body the exact sum over the whole level of
/// its dissipation rate, every worker's share merged; `heat` is the caller's, so a worker holding no
/// tile of the level sums as the others do. empty on a run without a slip body
pub fn slip_emf_tiles<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    shape: &SlipShape,
    gamma: f64,
    dt: f64,
    passes: &[SlipPass<'_, D, Mem, Sc>],
    heat: bool,
    halo: &dyn SlipHalo<D, DOF, Mem, Sc>,
) -> Vec<(usize, ExactSum)>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if shape.bodies.is_empty() {
        return Vec::new();
    }
    assert!(
        passes.iter().all(|p| p.heat.is_some() == heat),
        "every store's pass requests the heat the level sums"
    );
    let mut totals: Vec<(usize, ExactSum)> =
        shape.bodies.iter().map(|&b| (b, ExactSum::new())).collect();
    for (sim, pass) in stores.iter().zip(passes) {
        let sums = match pass.bz {
            Some((operand, _)) => slip_cells_2p5d(*sim, gamma, dt, operand, pass.heat),
            None => slip_cells_3d(*sim, gamma, pass.heat),
        }
        .expect("a store of the slip level carries the run's slip bodies");
        for (b, part) in sums {
            let (_, total) = totals
                .iter_mut()
                .find(|(bb, _)| *bb == b)
                .expect("the run's slip bodies name every store's");
            total.merge(&part);
        }
    }
    if heat {
        totals = totals
            .into_iter()
            .map(|(b, sum)| (b, halo.sum(sum)))
            .collect();
    }
    for c in 0..3 {
        let quadrature: Vec<&Field<Sc, D, Mem>> = stores
            .iter()
            .map(|sim| {
                &sim.fields
                    .mhd
                    .as_ref()
                    .expect("MHD fields")
                    .slip_quadrature
                    .as_ref()
                    .expect("slip quadrature scratch")[c]
            })
            .collect();
        halo.cells(stores, &quadrature);
    }
    for (sim, pass) in stores.iter().zip(passes) {
        match pass.bz {
            Some((_, out)) => slip_edges_2p5d(*sim, dt, out),
            None => slip_edges_3d(*sim),
        }
    }
    totals
}

/// the 3D cartesian magnetic-slip operator on the staggered complex. for every slip body the cell
/// pass forms its quadrature vector F_q^b = A_b(B_q) (R J)_q into the slip-quadrature scratch and
/// the vectors sum in the workspace; one edge pass then scatters the sum to the oriented edge EMF,
/// efield += R^* sum_b F_q^b, so the operator is the sum of the bodies' operators and the
/// weighted-adjoint scatter stays the exact transpose of the gather. the coefficient of each body
/// reads its drain clock from the cell's own local Alfven term, the identical `local_drain_rate`
/// the material drain integrates. with a heat request each body's dissipation rate is staged on
/// its own vector and summed into the workspace total; the return lists (body index, sum over the
/// interior of qdot) per slip body. a store without a slip body returns empty and touches nothing.
pub fn body_slip_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    heat: Option<SlipHeat<'_, D, Mem, Sc>>,
) -> Vec<(usize, f64)>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let request = heat.is_some();
    slip_emf_tiles(
        &[sim],
        &SlipShape::of(sim),
        gamma,
        0.0,
        &[SlipPass { bz: None, heat }],
        request,
        &OwnHalo,
    )
    .into_iter()
    .map(|(b, sum)| (b, sum.value()))
    .collect()
}

/// the 2.5D magnetic-slip operator on the mixed complex F_x + F_y + C_z, for the slip bodies of a
/// cartesian x-y run with three vector components. for every slip body the cell pass forms
/// F_q^b = A_b(B_q) R B with the current gathered from the production faces and from `bz_operand`
/// (the operand's cell `B_z`), and the vectors sum; the edge pass then scatters the summed F_q,z to
/// the corner z-edge EMF the CT curl consumes, and the out-of-plane pass advances `bz_out` by
/// `-dt (D_x F_y - D_y F_x)` of the sum. `bz_out` holds the operand's `B_z` on entry; the explicit
/// operator binds both to the production cell field, and the frozen operator on a Krylov iterate
/// binds workspace vectors. the coefficient is frozen on production `bcell`. with a heat request
/// each body's dissipation rate is staged on its own vector and summed into the workspace total;
/// the return lists (body index, sum over the interior of qdot) per slip body.
pub fn body_slip_emf_2p5d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    dt: f64,
    bz_operand: &Field<Sc, D, Mem>,
    bz_out: &Field<Sc, D, Mem>,
    heat: Option<SlipHeat<'_, D, Mem, Sc>>,
) -> Vec<(usize, f64)>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let request = heat.is_some();
    slip_emf_tiles(
        &[sim],
        &SlipShape::of(sim),
        gamma,
        dt,
        &[SlipPass {
            bz: Some((bz_operand, bz_out)),
            heat,
        }],
        request,
        &OwnHalo,
    )
    .into_iter()
    .map(|(b, sum)| (b, sum.value()))
    .collect()
}
