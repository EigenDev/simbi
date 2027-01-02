// =============================================================================
// slip_operator.rs
//
// apply the coupled magnetic slip operator to face and cell fields.
//
// usage:
//   slip_cell_pass(sim, name, dt, bface_source, bz_source, dissipation);
// =============================================================================

use super::face_algebra::{
    face_copy_all, face_lincomb, field_copy_over, field_lincomb_over, restore_bface,
    zero_efield,
};
use super::{
    Face, Mixed, OwnHalo, SlipHalo, SlipPass, SlipShape, ct_curl, flag_ghost_fill, slip_emf_tiles,
};
use crate::regimes::substrate_kernels::{
    bind_by_manifest, ct_role, dispatch_fields_each, geom_scalar, scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_exec::engine::field_sums_exact;
use symbi_exec::exact_sum::ExactSum;
use symbi_grid::Field;
use symbi_ir::{CtCellCt, CtFaceCt, CtScratch, FieldBind, KernelId, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the slip solve's cell passes, bound by manifest. `bface_source` supplies the staggered field the
/// `bf_c` stencil reads: the production faces for the predictor and the midpoint dissipation, the
/// substep-input faces for the commit's energy deposit.
pub(super) fn slip_cell_pass<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    name: &str,
    dt: f64,
    bface_source: &[Field<Sc, D, Mem>],
    bz_source: Option<&Field<Sc, D, Mem>>,
    dissipation: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::{FieldRef, ScalarBind, StateComp, StateSlot};
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    let ws = mhd.magnetic_slip.as_ref().expect("magnetic-slip workspace");
    let slip_q = mhd
        .slip_quadrature
        .as_ref()
        .expect("slip-quadrature scratch");
    let scalars = scalars_for(name, |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Ref(ScalarRef::Dt) => dt,
            ScalarBind::Ref(other) => geom_scalar(
                &sim.geom.x_lo,
                &sim.geom.dx,
                &sim.geom.maps,
                &sim.geom.index_offset,
                *other,
            )
            .unwrap_or_else(|| panic!("{name}: unexpected scalar {other:?}")),
            o => panic!("{name}: unexpected scalar {o:?}"),
        })
    });
    let slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(bind) {
            Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
            Some(CtScratch::Cell(CtCellCt::SlipGasEnergy)) => ws
                .gas_energy
                .as_ref()
                .expect("adiabatic gas-energy staging"),
            Some(CtScratch::Cell(CtCellCt::SlipDissipation)) => dissipation,
            Some(CtScratch::Cell(CtCellCt::SlipOperandBz)) => {
                bz_source.unwrap_or_else(|| panic!("{name}: the operand's B_z slot has no binding"))
            }
            Some(CtScratch::Face(CtFaceCt::BFaceComp(c))) => &bface_source[c.index()],
            _ => match bind {
                FieldBind::Ref(FieldRef::BCell(c)) => &mhd.bcell[*c as usize],
                FieldBind::Ref(FieldRef::State {
                    slot: StateSlot::Cons,
                    comp,
                }) => match comp {
                    StateComp::Den => &sim.fields.cons.den,
                    StateComp::Mom(k) => &sim.fields.cons.mom[*k as usize],
                    StateComp::Nrg => sim.fields.cons.nrg_field().expect("adiabatic nrg"),
                    o => panic!("{name}: unexpected cons component {o:?}"),
                },
                FieldBind::Ref(FieldRef::IsoCs2) => {
                    sim.fields.cs2.as_ref().expect("isothermal closure field")
                }
                o => panic!("{name}: unknown manifest slot '{}'", o.name()),
            },
        }
    };
    let (inputs, outputs) = bind_by_manifest(name, slot);
    dispatch_fields_each::<Sc, Mem, D>(name, &sim.geom.interior, &inputs, &outputs, &[], &scalars);
}

// dst = src over every stored face and cell.
pub(super) fn mixed_copy_all<const D: usize, Mem, Sc>(
    src: Mixed<'_, D, Mem, Sc>,
    dst: Mixed<'_, D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    face_copy_all(src.faces, dst.faces);
    if let (Some(sz), Some(dz)) = (src.z, dst.z) {
        field_copy_over(sz.domain(), sz, dz);
    }
}

// dst = a * dst + b * src over the interior faces and cells (the degrees of freedom).
pub(super) fn mixed_lincomb<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    a: f64,
    dst: Mixed<'_, D, Mem, Sc>,
    b: f64,
    src: Mixed<'_, D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    face_lincomb(sim, a, dst.faces, b, src.faces);
    if let (Some(sz), Some(dz)) = (src.z, dst.z) {
        field_lincomb_over(&sim.geom.interior, a, dz, b, sz);
    }
}

// dst = src over the interior faces and cells.
pub(super) fn mixed_copy_interior<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    src: Mixed<'_, D, Mem, Sc>,
    dst: Mixed<'_, D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let interior = &sim.geom.interior;
    for d in 0..D {
        field_copy_over(interior, &src.faces.b[d], &dst.faces.b[d]);
    }
    if let (Some(sz), Some(dz)) = (src.z, dst.z) {
        field_copy_over(interior, sz, dz);
    }
}

impl<'a, const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> Mixed<'a, D, Mem, Sc> {
    fn components(self) -> impl Iterator<Item = &'a Field<Sc, D, Mem>> {
        self.faces.b.iter().chain(self.z)
    }
}

/// the mixed inner product: each interior face of each orientation once (one entry per unique
/// face on a periodic domain) plus each interior cell once, all under the one uniform cell volume.
/// the products add exactly and the total rounds once.
fn mixed_dot<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    a: Mixed<'_, D, Mem, Sc>,
    b: Mixed<'_, D, Mem, Sc>,
    product: Mixed<'_, D, Mem, Sc>,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    mixed_dot_tiles(&[sim], &[a], &[b], &[product], &OwnHalo)
}

/// the mixed inner product over the tiles of one level: every store's interior faces and cells,
/// their products added exactly across the stores and the total rounded once
pub(super) fn mixed_dot_tiles<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    a: &[Mixed<'_, D, Mem, Sc>],
    b: &[Mixed<'_, D, Mem, Sc>],
    product: &[Mixed<'_, D, Mem, Sc>],
    halo: &dyn SlipHalo<D, DOF, Mem, Sc>,
) -> f64
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mut total = ExactSum::new();
    let kernel = KernelId::FieldProduct { ndim: D as u8 }.name();
    for (kk, sim) in stores.iter().enumerate() {
        let interior = &sim.geom.interior;
        let inputs = a[kk].components().zip(b[kk].components());
        // the face-only projection uses two slots on a plane. the mixed and 3D
        // solves use all three, with a distinct product field in each slot.
        let mut windows = [(&product[kk].faces.b[0], interior); 3];
        let mut count = 0;
        for ((left, right), output) in inputs.zip(product[kk].components()) {
            dispatch_fields_each::<Sc, Mem, D>(
                kernel, interior, &[left, right], &[output], &[], &[],
            );
            windows[count] = (output, interior);
            count += 1;
        }
        // all component products precede one device barrier per tile. the
        // integer partials retain cancellation across components and workers.
        for partial in field_sums_exact(&windows[..count]) {
            total.merge(&partial);
        }
    }
    halo.sum(total).value()
}

/// the mixed inner product of two solve vectors through the workspace scratch: `a` and `b` are
/// face groups with optional cell B_z members (both present on a 2.5D grid).
pub fn magnetic_slip_mixed_dot<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    a: &Face<D, Mem, Sc>,
    az: Option<&Field<Sc, D, Mem>>,
    b: &Face<D, Mem, Sc>,
    bz: Option<&Field<Sc, D, Mem>>,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    let ws = mhd.magnetic_slip.as_ref().expect("magnetic-slip workspace");
    let pz = ws.z.as_ref().map(|z| &z.product);
    mixed_dot(
        sim,
        Mixed { faces: a, z: az },
        Mixed { faces: b, z: bz },
        Mixed {
            faces: &ws.product,
            z: pz,
        },
    )
}

// regenerate the halo of a cell operand from the run's boundary rule, so the central differences of
// the current gather read the wrapped image of the interior the recurrence moved.
pub(super) fn cell_halo_fill<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    field: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let bc = crate::kernels::support::to_bc_array_scalar::<D>(&sim.boundaries);
    flag_ghost_fill::<D, DOF, Mem, Sc>(sim, field, bc);
}

/// apply the frozen slip operator L* = R* A(B*) R to a solve vector `p`, into `out`, through the
/// exact production chain with the coefficient frozen on production `bcell` (the predictor B*).
/// the faces of `p` become the production faces with their periodic images regenerated, the
/// two-pass slip operator fills the edge EMF, and the curl at dt = 1 gives the in-plane part as
/// `p - (p - C E)`. on a 2.5D grid the operand's cell B_z rides its own slot, its halo regenerated,
/// and the out-of-plane part is `p_z - (p_z - (R* F)_z)`. transiently mutates production
/// bface/efield; the caller restores them.
fn apply_operator_mixed<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    p: Mixed<'_, D, Mem, Sc>,
    out: Mixed<'_, D, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    apply_operator_tiles(&[sim], &SlipShape::of(sim), gamma, &[p], &[out], &OwnHalo);
}

/// `apply_operator_mixed` over the tiles of one level, the halos regenerated between the passes
pub(super) fn apply_operator_tiles<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    shape: &SlipShape,
    gamma: f64,
    p: &[Mixed<'_, D, Mem, Sc>],
    out: &[Mixed<'_, D, Mem, Sc>],
    halo: &dyn SlipHalo<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    for (k, sim) in stores.iter().enumerate() {
        restore_bface(*sim, p[k].faces);
    }
    halo.faces(stores);
    for sim in stores {
        zero_efield(*sim);
    }
    let mixed = shape.mixed;
    if mixed {
        let operands: Vec<&Field<Sc, D, Mem>> =
            p.iter().map(|p| p.z.expect("a 2.5D operand")).collect();
        halo.cells(stores, &operands);
        for (pk, ok) in p.iter().zip(out) {
            let (pz, oz) = (pk.z.expect("a 2.5D operand"), ok.z.expect("a 2.5D output"));
            field_copy_over(pz.domain(), pz, oz);
        }
    }
    let passes: Vec<SlipPass<'_, D, Mem, Sc>> = p
        .iter()
        .zip(out)
        .map(|(pk, ok)| SlipPass {
            bz: if mixed {
                Some((pk.z.expect("operand"), ok.z.expect("output")))
            } else {
                None
            },
            heat: None,
        })
        .collect();
    slip_emf_tiles(
        stores,
        shape,
        gamma,
        if mixed { 1.0 } else { 0.0 },
        &passes,
        false,
        halo,
    );
    for (k, sim) in stores.iter().enumerate() {
        ct_curl::<D, DOF, Mem, Sc>(*sim, 1.0);
        let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
        for d in 0..D {
            field_copy_over(&sim.geom.interior, &p[k].faces.b[d], &out[k].faces.b[d]);
            field_lincomb_over(
                &sim.geom.interior,
                1.0,
                &out[k].faces.b[d],
                -1.0,
                &mhd.bface[d],
            );
        }
        if let (Some(pz), Some(oz)) = (p[k].z, out[k].z) {
            field_lincomb_over(&sim.geom.interior, -1.0, oz, 1.0, pz);
        }
    }
}

/// apply the frozen slip operator L* to a face field `p`, into `out`, on a fully gridded chart.
pub fn magnetic_slip_apply_operator<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    has_energy: bool,
    p: &Face<D, Mem, Sc>,
    out: &Face<D, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let _ = has_energy;
    apply_operator_mixed(
        sim,
        gamma,
        Mixed { faces: p, z: None },
        Mixed {
            faces: out,
            z: None,
        },
    );
}

/// apply the frozen slip operator L* to a solve vector with an optional cell B_z member, into
/// `out` with its member; both members present on a 2.5D grid.
pub fn magnetic_slip_apply_operator_mixed<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    p: &Face<D, Mem, Sc>,
    pz: Option<&Field<Sc, D, Mem>>,
    out: &Face<D, Mem, Sc>,
    outz: Option<&Field<Sc, D, Mem>>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    apply_operator_mixed(
        sim,
        gamma,
        Mixed { faces: p, z: pz },
        Mixed {
            faces: out,
            z: outz,
        },
    );
}
