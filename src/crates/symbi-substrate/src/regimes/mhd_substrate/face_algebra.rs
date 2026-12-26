// =============================================================================
// face_algebra.rs
//
// operate on staggered face vectors and their cell interpolants.
//
// usage:
//   snapshot_bface(sim, dst);
// =============================================================================

use super::ghost::scalar_ghost_params;
use super::{Face, bcell_from_bface, exec_layout, field_layout};
use crate::kernels::support::GhostFillDriver;
use crate::regimes::substrate_kernels::dispatch_fields_each;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_aot::{Buf, KernelInvocation};
use symbi_carrier::Scalar;
use symbi_exec::engine::{field_sum_exact_on_host, resolve_baked};
use symbi_exec::exact_sum::ExactSum;
use symbi_grid::Field;
use symbi_grid::ghost::BcType;
use symbi_ir::KernelId;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

// =============================================================================
// device-native face and cell primitives of the solve. every operation below is a baked kernel
// dispatched through the memory-generic executor or the field reduction, so the Krylov vectors,
// the predictor state, and the commit's energy deposit stay in the memory space that holds the
// run; the conjugate-gradient recurrence reads scalars only.
// =============================================================================

/// the physical face set of component `d`: the lower face of every interior cell plus the closing
/// face of the last cell along `d`. the conjugate-gradient degrees of freedom are the interior
/// faces alone; the closing face is derived from them under a periodic wrap and is a boundary
/// value the solve leaves untouched otherwise.
pub(super) fn physical_faces<const D: usize>(interior: &Domain<D>, d: usize) -> Domain<D> {
    interior.extend(d, 0, 1)
}

/// dst = src over `domain`.
pub(super) fn field_copy_over<const D: usize, Mem, Sc>(
    domain: &Domain<D>,
    src: &Field<Sc, D, Mem>,
    dst: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::FieldCopy { ndim: D as u8 }.name(),
        domain,
        &[src],
        &[dst],
        &[],
        &[],
    );
}

/// dst = value over `domain`.
pub(super) fn field_fill_over<const D: usize, Mem, Sc>(
    domain: &Domain<D>,
    dst: &Field<Sc, D, Mem>,
    value: f64,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::FieldFill { ndim: D as u8 }.name(),
        domain,
        &[],
        &[dst],
        &[],
        &[Sc::from_f64(value)],
    );
}

/// dst = a * dst + b * src over `domain`, in place.
pub(super) fn field_lincomb_over<const D: usize, Mem, Sc>(
    domain: &Domain<D>,
    a: f64,
    dst: &Field<Sc, D, Mem>,
    b: f64,
    src: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::FieldLincomb { ndim: D as u8 }.name(),
        domain,
        &[src],
        &[dst],
        &[],
        &[Sc::from_f64(a), Sc::from_f64(b)],
    );
}

/// the face inner product over the interior faces (one entry per unique face per orientation on
/// a periodic domain): the pointwise product into the workspace scratch, every component's
/// products added into one exact sum, the same for every partition of the faces.
pub(super) fn face_dot<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    a: &Face<D, Mem, Sc>,
    b: &Face<D, Mem, Sc>,
    product: &Face<D, Mem, Sc>,
) -> ExactSum
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let interior = &sim.geom.interior;
    let mut s = ExactSum::new();
    for d in 0..D {
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::FieldProduct { ndim: D as u8 }.name(),
            interior,
            &[&a.b[d], &b.b[d]],
            &[&product.b[d]],
            &[],
            &[],
        );
        s.merge(&field_sum_exact_on_host(
            &product.b[d],
            interior,
            "magnetic-slip solve",
        ));
    }
    s
}

/// dst = a * dst + b * src over the interior faces of every component.
pub(super) fn face_lincomb<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    a: f64,
    dst: &Face<D, Mem, Sc>,
    b: f64,
    src: &Face<D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    for d in 0..D {
        field_lincomb_over(&sim.geom.interior, a, &dst.b[d], b, &src.b[d]);
    }
}

// copy every stored face of production bface (physical faces and halo alike) into `dst`, so a
// later restore from `dst` reproduces the production field bit for bit.
pub(super) fn snapshot_bface<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dst: &Face<D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    for d in 0..D {
        field_copy_over(mhd.bface[d].domain(), &mhd.bface[d], &dst.b[d]);
    }
}

// write every stored face of `src` into production bface.
pub(super) fn restore_bface<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    src: &Face<D, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    for d in 0..D {
        field_copy_over(mhd.bface[d].domain(), &src.b[d], &mhd.bface[d]);
    }
}

// dst = src over every stored face of every component.
pub(super) fn face_copy_all<const D: usize, Mem, Sc>(src: &Face<D, Mem, Sc>, dst: &Face<D, Mem, Sc>)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    for d in 0..D {
        field_copy_over(src.b[d].domain(), &src.b[d], &dst.b[d]);
    }
}

/// regenerate the derived storage of every production face component from its interior faces
/// along the run's periodic axes: the transverse halo and the closing face are each set to their
/// unique interior image under the wrap, so the slip cell pass gathers a current across the seam
/// that is the exact transpose of the edge scatter. faces on a non-periodic boundary are left as
/// they are: the closing face there is a boundary value the operator leaves untouched, and the
/// halo beyond it is read only where the shell mask vanishes.
pub(super) fn extend_bface_periodic<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    let mut bc = crate::kernels::support::to_bc_array_scalar::<D>(&sim.boundaries);
    for ax in 0..D {
        for side in 0..2 {
            if bc[ax][side] != BcType::Periodic {
                bc[ax][side] = BcType::Skip;
            }
        }
    }
    let name = format!("scalar_ghost_fill_{D}d");
    for d in 0..D {
        let field = &mhd.bface[d];
        let (flo, fext, _) = field_layout(field);
        // the face field's own domain is the allocated extent: the closing face and every halo
        // face lie outside the cell interior, and the wrap period is the interior cell count.
        GhostFillDriver::<D>::new(field.domain(), &sim.geom.interior, bc)
            .with_chart(sim.geom.coords, &sim.geom.interior)
            .drive_sweep(|region, p| {
                let (grid, dlo) = exec_layout(&region.domain);
                let (ints, scalars) = scalar_ghost_params::<D, Sc>(&name, p, 1.0);
                let inv = KernelInvocation {
                    buffers: vec![Buf {
                        handle: unsafe { symbi_exec::policy::bind_output(field) },
                        lo: &flo,
                        extent: &fext,
                    }],
                    grid: &grid,
                    dom_lo: &dlo,
                    ints: &ints,
                    scalars: &scalars,
                };
                let launch = resolve_baked::<Sc, Mem>(&name);
                launch(inv);
            });
    }
}

// production cell B = interp(bface) over the interior (the forward face average).
pub(super) fn interp_bcell<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let has_energy = sim.fields.cons.nrg_field().is_some();
    bcell_from_bface::<D, DOF, Mem, Sc>(sim, has_energy);
}

pub(super) fn zero_efield<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD fields");
    for d in 0..D {
        field_fill_over(mhd.efield[d].domain(), &mhd.efield[d], 0.0);
    }
}
